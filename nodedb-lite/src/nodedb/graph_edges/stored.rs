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

/// The key of stored edge `id` in `collection`: the prefix, the collection,
/// a NUL, then `id`, the `EdgeId` display form.
fn stored_edge_key(collection: &str, id: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(STORED_EDGE_PREFIX.len() + collection.len() + 1 + id.len());
    key.extend_from_slice(STORED_EDGE_PREFIX);
    key.extend_from_slice(collection.as_bytes());
    key.push(0);
    key.extend_from_slice(id.as_bytes());
    key
}

/// The delete of stored edge `id` of `collection`. Deleting an edge that is
/// not stored changes nothing.
///
/// An edge can sit in both forms. An edge delete removes both, so the rebuild
/// at open finds neither.
pub(super) fn stored_edge_delete(collection: &str, id: &str) -> WriteOp {
    WriteOp::Delete {
        ns: Namespace::Graph,
        key: stored_edge_key(collection, id),
    }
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
        let id = checked_edge_id(statement, src, dst, label, "")?.to_string();
        writes.push(match pass {
            CsrPass::Add => WriteOp::Put {
                ns: Namespace::Graph,
                key: stored_edge_key(collection, &id),
                value: Vec::new(),
            },
            CsrPass::Remove => stored_edge_delete(collection, &id),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::pagedb_storage::PagedbStorageMem;
    use nodedb_client::NodeDbGraph;

    fn node(id: &str) -> NodeId {
        NodeId::from_validated(id.to_owned())
    }

    async fn open() -> std::sync::Arc<NodeDbLite<PagedbStorageMem>> {
        let storage = PagedbStorageMem::open_in_memory().await.unwrap();
        NodeDbLite::open(storage).await.unwrap()
    }

    /// A flush after stored edge writes leaves the checkpoints complete, so
    /// the next open restores the CSR and does not rebuild it. A later
    /// stored edge write marks them incomplete again.
    #[tokio::test]
    async fn a_flush_completes_the_checkpoints_and_a_later_write_reopens_them() {
        let db = open().await;
        let (a, b, c) = (node("a"), node("b"), node("c"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b)])
            .await
            .unwrap();
        assert!(!checkpoint::is_complete(db.storage.as_ref()).await.unwrap());
        db.flush().await.unwrap();
        assert!(checkpoint::is_complete(db.storage.as_ref()).await.unwrap());
        db.graph_put_stored_edges("g", &[(&a, "E", &c)])
            .await
            .unwrap();
        assert!(!checkpoint::is_complete(db.storage.as_ref()).await.unwrap());
    }

    /// A purge removes the stored rows, so a rebuild cannot bring the edges
    /// back.
    #[tokio::test]
    async fn a_purge_removes_the_stored_rows() {
        let db = open().await;
        let (a, b) = (node("a"), node("b"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b)])
            .await
            .unwrap();
        db.graph_put_stored_edges("other", &[(&a, "E", &b)])
            .await
            .unwrap();
        db.query_engine.purge_collection_local("g").await.unwrap();
        let left = read_stored_edges(db.storage.as_ref()).await.unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].0, "other");
        db.rebuild_graph_indices().await.unwrap();
        assert!(!db.csr.lock_or_recover().contains_key("g"));
        assert!(db.csr.lock_or_recover().contains_key("other"));
    }

    /// The edge count of the CSR checkpoint the store holds for `collection`.
    async fn checkpoint_edges(db: &NodeDbLite<PagedbStorageMem>, collection: &str) -> usize {
        let bytes = match db.storage.as_graph_segment_ext() {
            Some(ext) => ext
                .open_graph_segment(collection)
                .await
                .unwrap()
                .map(|bytes| bytes.to_vec()),
            None => db
                .storage
                .get(Namespace::Graph, format!("csr:{collection}").as_bytes())
                .await
                .unwrap()
                .map(|envelope| crate::storage::checksum::unwrap(&envelope).unwrap()),
        }
        .expect("the flush stored a CSR checkpoint");
        crate::engine::graph::index::CsrIndex::from_checkpoint(
            &bytes,
            crate::query::graph_ops::test_memory(),
        )
        .unwrap()
        .unwrap()
        .edge_count()
    }

    /// Stored edge writes move the tracker total exactly as the same CRDT
    /// edge writes do, so `total_mem_bytes` stays right.
    #[tokio::test]
    async fn stored_edge_writes_keep_the_tracker_total() {
        let stored = open().await;
        let crdt = open().await;
        let (a, b, c) = (node("a"), node("b"), node("c"));
        stored
            .graph_put_stored_edges("g", &[(&a, "E", &b), (&a, "E", &c)])
            .await
            .unwrap();
        for to in [&b, &c] {
            crdt.graph_insert_edge("g", &a, to, "E", None)
                .await
                .unwrap();
        }
        let total =
            |db: &NodeDbLite<PagedbStorageMem>| db.csr_state.lock_or_recover().total_mem_bytes();
        assert!(total(&stored) > 0);
        assert_eq!(total(&stored), total(&crdt));
        let before = total(&stored);

        stored
            .graph_delete_stored_edge("g", &a, "E", &b)
            .await
            .unwrap();
        let edge = EdgeId::try_first(a.clone(), b.clone(), "E").unwrap();
        crdt.graph_delete_edge("g", &edge).await.unwrap();
        assert!(total(&stored) < before);
        assert_eq!(total(&stored), total(&crdt));
        assert_eq!(
            total(&stored),
            stored.csr_state.lock_or_recover().collection_mem_bytes("g")
        );
    }

    /// A stored edge insert and delete mark the graph dirty, so a selective
    /// flush stores the CSR checkpoint each time.
    #[tokio::test]
    async fn stored_edge_writes_mark_the_graph_for_the_next_flush() {
        let db = open().await;
        let (a, b, c) = (node("a"), node("b"), node("c"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b)])
            .await
            .unwrap();
        db.flush().await.unwrap();
        assert!(!db.csr_state.lock_or_recover().is_dirty());
        assert_eq!(checkpoint_edges(&db, "g").await, 1);

        db.graph_put_stored_edges("g", &[(&a, "E", &c)])
            .await
            .unwrap();
        assert!(db.csr_state.lock_or_recover().is_dirty());
        db.flush().await.unwrap();
        assert!(!db.csr_state.lock_or_recover().is_dirty());
        assert_eq!(checkpoint_edges(&db, "g").await, 2);

        db.graph_delete_stored_edge("g", &a, "E", &b).await.unwrap();
        assert!(db.csr_state.lock_or_recover().is_dirty());
        db.flush().await.unwrap();
        assert!(!db.csr_state.lock_or_recover().is_dirty());
        assert_eq!(checkpoint_edges(&db, "g").await, 1);
        assert!(checkpoint::is_complete(db.storage.as_ref()).await.unwrap());
    }

    /// A delete of an edge that is not stored, in a collection with no CSR,
    /// still leaves the CSR checkpoint complete after the next flush.
    #[tokio::test]
    async fn a_remove_that_finds_no_csr_leaves_the_checkpoint_completable() {
        let db = open().await;
        let (a, b) = (node("a"), node("b"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b)])
            .await
            .unwrap();
        db.flush().await.unwrap();
        db.graph_delete_stored_edge("none", &a, "E", &b)
            .await
            .unwrap();
        assert!(!checkpoint::is_complete(db.storage.as_ref()).await.unwrap());
        db.flush().await.unwrap();
        assert!(checkpoint::is_complete(db.storage.as_ref()).await.unwrap());
    }

    /// A stored edge write recharges only the graph engine. A full recompute
    /// would replace the vector and CRDT charges set here.
    #[tokio::test]
    async fn stored_edge_writes_recharge_only_the_graph() {
        const SENTINEL: usize = 7_777;
        let db = open().await;
        let charge = |engine| {
            nodedb_mem::ScopedMemory::new(
                std::sync::Arc::clone(&db.governor),
                nodedb_types::DatabaseId::DEFAULT,
                nodedb_types::TenantId::new(0),
                engine,
            )
            .charge(SENTINEL)
        };
        *db.vector_mem_token.lock_or_recover() = Some(charge(nodedb_mem::EngineId::Vector));
        *db.crdt_mem_token.lock_or_recover() = Some(charge(nodedb_mem::EngineId::Crdt));
        let size = |slot: &std::sync::Mutex<Option<nodedb_mem::ReservationToken>>| {
            slot.lock_or_recover().as_ref().map(|token| token.size())
        };
        let (a, b) = (node("a"), node("b"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b)])
            .await
            .unwrap();
        let graph = db.csr_state.lock_or_recover().total_mem_bytes();
        assert!(graph > 0);
        assert_eq!(size(&db.graph_mem_token), Some(graph));
        assert_eq!(size(&db.vector_mem_token), Some(SENTINEL));
        assert_eq!(size(&db.crdt_mem_token), Some(SENTINEL));

        db.graph_delete_stored_edge("g", &a, "E", &b).await.unwrap();
        let graph = db.csr_state.lock_or_recover().total_mem_bytes();
        assert_eq!(size(&db.graph_mem_token), Some(graph));
        assert_eq!(size(&db.vector_mem_token), Some(SENTINEL));
        assert_eq!(size(&db.crdt_mem_token), Some(SENTINEL));
    }
}
