// SPDX-License-Identifier: Apache-2.0

//! Graph edges stored as plain rows, outside the CRDT engine.
//!
//! An edge insert keeps each edge as a row of the `__edges__{collection}`
//! CRDT collection, and every write to a CRDT collection prepares a copy of
//! that collection. A caller that does not sync edges and keeps no edge
//! properties, weights, parallel edges or history can store them here
//! instead: one key per edge in `Namespace::Graph`, no value.
//!
//! The write takes the same admission, edge gates and CSR passes as an edge
//! insert, and commits its rows with the checkpoint state in one batch. The
//! rebuild at open reads the rows back, so traversal answers the same for
//! both kinds of edge.

use nodedb_types::Namespace;
use nodedb_types::error::NodeDbResult;
use nodedb_types::id::{EdgeId, NodeId};

use crate::engine::fts::coordinator::TextMutationPermit;
use crate::engine::graph::checkpoint;
use crate::engine::graph::csr_unit::{CsrEdge, CsrPass};
use crate::engine::graph::history;
use crate::error::LiteError;
use crate::nodedb::{LockExt, NodeDbLite};
use crate::runtime::next_system_ordinal;
use crate::storage::engine::{StorageEngine, WriteOp};

use super::check::{check_edge_count, checked_edge_id};
use super::handles::EdgeUnitHandles;
use super::pending::PendingPasses;

/// Key prefix of every stored edge row. The node label rows of the same
/// namespace sit under `graph:label:`.
const STORED_EDGE_PREFIX: &[u8] = b"graph:edge:";

/// Keys read per page by [`read_stored_edges`].
const SCAN_PAGE: usize = 4096;

/// The key of stored edge `edge` in `collection`: the prefix, the collection,
/// a NUL, then the `EdgeId` display form.
fn stored_edge_key(collection: &str, edge: &EdgeId) -> Vec<u8> {
    let id = edge.to_string();
    let mut key = Vec::with_capacity(STORED_EDGE_PREFIX.len() + collection.len() + 1 + id.len());
    key.extend_from_slice(STORED_EDGE_PREFIX);
    key.extend_from_slice(collection.as_bytes());
    key.push(0);
    key.extend_from_slice(id.as_bytes());
    key
}

/// Every stored edge as `(collection, edge)`, read in pages of keys.
///
/// A key that names no collection or no edge id is logged and skipped.
pub(crate) async fn read_stored_edges<S: StorageEngine>(
    storage: &S,
) -> Result<Vec<(String, EdgeId)>, LiteError> {
    let mut edges = Vec::new();
    let mut start = STORED_EDGE_PREFIX.to_vec();
    loop {
        let keys = storage
            .scan_keys_range(Namespace::Graph, Some(&start), None, SCAN_PAGE)
            .await?;
        let Some(last) = keys.last() else {
            return Ok(edges);
        };
        // The next page starts just after this page's last key.
        start = last.clone();
        start.push(0);
        let full = keys.len() == SCAN_PAGE;
        for key in keys {
            let Some(rest) = key.strip_prefix(STORED_EDGE_PREFIX) else {
                return Ok(edges);
            };
            let parsed = rest.iter().position(|&b| b == 0).and_then(|nul| {
                let collection = std::str::from_utf8(&rest[..nul]).ok()?;
                let edge = std::str::from_utf8(&rest[nul + 1..]).ok()?.parse().ok()?;
                Some((collection.to_owned(), edge))
            });
            match parsed {
                Some(edge) => edges.push(edge),
                None => tracing::warn!(
                    key = %String::from_utf8_lossy(&key).escape_debug(),
                    "stored edge row names no collection or edge id; skipping it"
                ),
            }
        }
        if !full {
            return Ok(edges);
        }
    }
}

/// The deletes that remove every stored edge row of `collection`.
pub(crate) async fn stored_edge_deletes<S: StorageEngine>(
    storage: &S,
    collection: &str,
) -> Result<Vec<WriteOp>, LiteError> {
    let mut prefix = STORED_EDGE_PREFIX.to_vec();
    prefix.extend_from_slice(collection.as_bytes());
    prefix.push(0);
    crate::storage::prefix_deletes::deletes_under(storage, Namespace::Graph, &prefix).await
}

impl<S: StorageEngine> NodeDbLite<S> {
    /// Store `edges`, each `(src, label, dst)`, in `collection` as plain rows
    /// with no properties, as one unit. Storing an edge that exists changes
    /// nothing.
    ///
    /// A bitemporal collection is refused: stored edges keep no history.
    pub async fn graph_put_stored_edges(
        &self,
        collection: &str,
        edges: &[(&NodeId, &str, &NodeId)],
    ) -> NodeDbResult<()> {
        write_stored_edges(
            self.edge_unit_handles(),
            "graph_put_stored_edges",
            collection,
            edges,
            CsrPass::Add,
        )
        .await?;
        self.update_memory_stats_for(&[nodedb_mem::EngineId::Graph]);
        Ok(())
    }

    /// Remove the stored edge `(src, label, dst)` from `collection`. Removing
    /// an edge that is not stored changes nothing.
    pub async fn graph_delete_stored_edge(
        &self,
        collection: &str,
        src: &NodeId,
        label: &str,
        dst: &NodeId,
    ) -> NodeDbResult<()> {
        write_stored_edges(
            self.edge_unit_handles(),
            "graph_delete_stored_edge",
            collection,
            &[(src, label, dst)],
            CsrPass::Remove,
        )
        .await?;
        self.update_memory_stats_for(&[nodedb_mem::EngineId::Graph]);
        Ok(())
    }

    /// Every stored edge of `collection` as `(src, label, dst)`.
    pub async fn graph_stored_edge_rows(
        &self,
        collection: &str,
    ) -> NodeDbResult<Vec<(String, String, String)>> {
        Ok(read_stored_edges(self.storage.as_ref())
            .await?
            .into_iter()
            .filter(|(name, _)| name == collection)
            .map(|(_, edge)| {
                (
                    edge.src.as_str().to_owned(),
                    edge.label,
                    edge.dst.as_str().to_owned(),
                )
            })
            .collect())
    }
}

async fn write_stored_edges<S: StorageEngine>(
    handles: EdgeUnitHandles<'_, S>,
    statement: &str,
    collection: &str,
    edges: &[(&NodeId, &str, &NodeId)],
    pass: CsrPass,
) -> Result<(), LiteError> {
    check_edge_count(statement, edges.len())?;
    if edges.is_empty() {
        return Ok(());
    }
    let guard = handles.admission.admit_mutation().await?;
    let handles = EdgeUnitHandles {
        permit: Some(guard.permit()),
        ..handles
    };
    let result =
        write_stored_edges_admitted(handles, guard.permit(), statement, collection, edges, pass)
            .await;
    guard.finish(result)
}

async fn write_stored_edges_admitted<S: StorageEngine>(
    handles: EdgeUnitHandles<'_, S>,
    permit: &TextMutationPermit,
    statement: &str,
    collection: &str,
    edges: &[(&NodeId, &str, &NodeId)],
    pass: CsrPass,
) -> Result<(), LiteError> {
    if pass == CsrPass::Add {
        crate::nodedb::check_write_pressure(
            handles.governor,
            &[nodedb_mem::EngineId::Graph],
            statement,
        )?;
    }
    handles.admission.commits.check_available()?;
    // Held until the unit's commit resolves.
    let gates = handles.gates.lock_all(&[collection]).await;
    if history::is_bitemporal(handles.storage.as_ref(), collection).await? {
        return Err(LiteError::Unsupported {
            detail: format!(
                "{statement}: graph collection '{collection}' is bitemporal, and stored edges \
                 keep no history; write its edges with graph_insert_edges"
            ),
        });
    }
    let ordinal = next_system_ordinal(permit.ordinal_admission());

    let mut csr_edges = Vec::with_capacity(edges.len());
    // The checkpoint state commits with the rows, so an open after a crash
    // rebuilds the CSR from them.
    let mut writes = vec![checkpoint::incomplete_op()?];
    for &(src, label, dst) in edges {
        let edge = checked_edge_id(statement, src, dst, label, "")?;
        let key = stored_edge_key(collection, &edge);
        writes.push(match pass {
            CsrPass::Add => WriteOp::Put {
                ns: Namespace::Graph,
                key,
                value: Vec::new(),
            },
            CsrPass::Remove => WriteOp::Delete {
                ns: Namespace::Graph,
                key,
            },
        });
        csr_edges.push(CsrEdge {
            src: src.as_str().to_owned(),
            label: label.to_owned(),
            dst: dst.as_str().to_owned(),
            edge_id: String::new(),
            weight: 1.0,
        });
    }

    let mut steps = PendingPasses::new(
        handles.csr.clone(),
        handles.csr_published.clone(),
        handles.csr_state.clone(),
        handles.admission.clone(),
        gates,
        handles.graph_memory(),
    );
    steps.stage(collection, csr_edges, pass)?;
    steps.check()?;

    let csr_state = handles.csr_state.clone();
    super::publication::publish(handles, Vec::new(), writes, steps, ordinal).await?;
    // The batch stored the incomplete marker. A remove that found no CSR marks
    // nothing dirty, so the tracker owes the complete marker explicitly.
    csr_state.lock_or_recover().set_needs_complete(true);
    Ok(())
}
