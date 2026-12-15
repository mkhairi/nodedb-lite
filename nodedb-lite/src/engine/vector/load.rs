// SPDX-License-Identifier: Apache-2.0

//! Restore one checked source index without modifying persisted records.

use crate::{
    engine::vector::{
        HnswIndex, IndexIdMap, IndexSpans, VectorIndexKey, durable::StoredVectorConfig,
    },
    error::LiteError,
    storage::engine::StorageEngine,
};
use nodedb_types::Namespace;

pub(crate) struct LoadedVectorIndex {
    pub index: HnswIndex,
    pub ids: IndexIdMap,
    pub spans: IndexSpans,
    pub config: StoredVectorConfig,
    pub from_checkpoint: bool,
}

pub(crate) async fn restore_index<S: StorageEngine>(
    storage: &S,
    key: &VectorIndexKey,
    config: StoredVectorConfig,
    allow_primary_without_head: bool,
) -> Result<Option<LoadedVectorIndex>, LiteError> {
    restore_index_with_budget(storage, key, config, allow_primary_without_head, None).await
}

pub(crate) async fn restore_index_with_budget<S: StorageEngine>(
    storage: &S,
    key: &VectorIndexKey,
    config: StoredVectorConfig,
    allow_primary_without_head: bool,
    budget: Option<usize>,
) -> Result<Option<LoadedVectorIndex>, LiteError> {
    if config.dim == 0 {
        return Ok(None);
    }
    let raw = key.checkpoint_key()?;
    let cached = match budget {
        Some(budget) => storage
            .scan_prefix_budgeted(Namespace::Vector, &raw, 1, budget)
            .await?
            .entries
            .into_iter()
            .find_map(|(key, value)| (key == raw).then_some(value)),
        None => storage.get(Namespace::Vector, &raw).await?,
    };
    if cached.is_none() && !allow_primary_without_head {
        return Ok(None);
    }
    let mut cache_error = None;
    let mut superseded = false;
    if let Some(envelope) = &cached {
        let graph = match crate::engine::vector::checkpoint::decode_checkpoint(&raw, envelope) {
            Ok(graph) => Some(graph),
            Err(error) => {
                cache_error = Some(error);
                None
            }
        };
        superseded = graph
            .as_ref()
            .is_some_and(|graph| checkpoint_superseded(&config, graph));
        let trailing = budget.is_none()
            && graph
                .as_ref()
                .is_some_and(|graph| checkpoint_trails(&config, graph));
        if let Some(graph) = graph
            && (graph.stamp == config.stamp() || trailing)
        {
            match HnswIndex::from_checkpoint(&graph.bytes) {
                // Replay compares and inserts f32 rows, so it takes no dtype conversion.
                Ok(Some(index))
                    if checkpoint_matches(&config, &index)
                        && (!trailing || index.dtype() == config.params.dtype) =>
                'restore: {
                    #[cfg(not(target_arch = "wasm32"))]
                    let mut index = index;
                    let (ids, spans) =
                        match checked_metadata(&raw, &index, graph.bindings, graph.spans) {
                            Ok(metadata) => metadata,
                            // A trailing checkpoint is a cache. Invalid metadata rebuilds from the rows.
                            Err(error) if trailing => {
                                cache_error = Some(error);
                                break 'restore;
                            }
                            Err(error) => return Err(error),
                        };
                    let inline = (0..index.len()).all(|node| {
                        u32::try_from(node)
                            .ok()
                            .and_then(|node| index.materialize_vector(node).ok())
                            .is_some_and(|vector| vector.len() == index.dim())
                    });
                    #[cfg(not(target_arch = "wasm32"))]
                    let mut ready = inline;
                    #[cfg(target_arch = "wasm32")]
                    let ready = inline;
                    #[cfg(not(target_arch = "wasm32"))]
                    if !ready && let Some(ext) = storage.as_vector_segment_ext() {
                        let name =
                            crate::engine::vector::checkpoint::backing_name(key, &graph.stamp)?;
                        match ext.open_vector_segment(&name).await {
                            Ok(Some(backing)) => {
                                match crate::engine::vector::segment::attach_verified(
                                    &mut index,
                                    backing,
                                    Some(&ids),
                                ) {
                                    Ok(()) => ready = true,
                                    Err(error) => cache_error = Some(error),
                                }
                            }
                            Ok(None) => {}
                            Err(error) => cache_error = Some(error),
                        }
                    }
                    if ready && trailing {
                        if let Some(loaded) =
                            replay_tail(storage, key, index, ids, spans, &config).await?
                        {
                            return Ok(Some(loaded));
                        }
                    } else if ready {
                        let from_checkpoint = index.dtype() == config.params.dtype;
                        let index = if !from_checkpoint {
                            crate::engine::vector::reconfigure::rebuild(
                                &index,
                                key,
                                config.dim,
                                config.params.clone(),
                            )?
                        } else {
                            index
                        };
                        return Ok(Some(LoadedVectorIndex {
                            index,
                            ids,
                            spans,
                            config,
                            from_checkpoint,
                        }));
                    }
                }
                Ok(_) => {}
                Err(error) => cache_error = Some(error.into()),
            }
        }
    }
    let mut rebuilt = match budget {
        Some(budget) => {
            crate::engine::vector::prepared_source::restore::rebuild_budgeted(
                storage, key, &config, budget,
            )
            .await?
        }
        None => {
            crate::engine::vector::durable::rebuild_index(
                storage,
                key,
                Some((config.dim, config.params.clone())),
            )
            .await?
        }
    };
    if rebuilt.is_none() {
        // A current checkpoint with live nodes and no source rows lost its rows.
        // A superseded checkpoint without rows belongs to an index the committed config emptied.
        if cached.is_some() && !superseded {
            return Err(cache_error.unwrap_or_else(|| {
                crate::engine::vector::durable::validate::invalid_saved(
                    &raw,
                    "cached graph cannot be recovered without its primary rows",
                )
            }));
        }
        rebuilt = Some((
            HnswIndex::new(config.dim, config.params.clone()),
            IndexIdMap::default(),
        ));
    }
    let Some((index, ids)) = rebuilt else {
        return Ok(None);
    };
    let mut config = config;
    config.graph_generation = nodedb_types::id_gen::uuid_v7();
    Ok(Some(LoadedVectorIndex {
        index,
        ids,
        spans: IndexSpans::default(),
        config,
        from_checkpoint: false,
    }))
}

/// The committed config replaces what `graph` holds, so the source rows alone define the index.
///
/// A later revision or another incarnation committed after the checkpoint.
/// A checkpoint without bindings holds no vector the rows could be missing.
fn checkpoint_superseded(
    config: &StoredVectorConfig,
    graph: &crate::engine::vector::checkpoint::StoredGraphCheckpoint,
) -> bool {
    graph.bindings.is_empty()
        || graph.stamp.incarnation != config.incarnation
        || graph.stamp.revision < config.revision
}

/// `graph` holds this incarnation at an earlier revision, so the committed rows replay onto it.
///
/// A checkpoint without bindings holds no node a replay could keep.
fn checkpoint_trails(
    config: &StoredVectorConfig,
    graph: &crate::engine::vector::checkpoint::StoredGraphCheckpoint,
) -> bool {
    !graph.bindings.is_empty()
        && graph.stamp.incarnation == config.incarnation
        && graph.stamp.revision < config.revision
}

/// Bring a trailing checkpoint level with the committed rows of `key`.
///
/// The rows are the truth, so the result serves what a rebuild from them serves.
/// A binding loses its node to a tombstone when its row is gone, its row holds
/// another vector, or its node is soft-deleted. Each row without a binding then
/// takes a new node, in row order, as a committed write does. The spans of the
/// documents this changes drop, so every cut reads them as it reads a rebuild.
/// The graph takes a new generation, as a rebuild does.
///
/// Returns `None` when `key` has no rows. The caller then restarts the index empty.
async fn replay_tail<S: StorageEngine>(
    storage: &S,
    key: &VectorIndexKey,
    mut index: HnswIndex,
    mut ids: IndexIdMap,
    spans: IndexSpans,
    config: &StoredVectorConfig,
) -> Result<Option<LoadedVectorIndex>, LiteError> {
    let rows = crate::engine::vector::durable::load_collection(storage, key).await?;
    if rows.is_empty() {
        return Ok(None);
    }
    let by_doc: std::collections::HashMap<&str, &[f32]> = rows
        .iter()
        .map(|(doc, vector)| (doc.as_str(), vector.as_slice()))
        .collect();
    let mut stale = Vec::new();
    for (doc, node) in ids.iter() {
        let current = match by_doc.get(doc) {
            Some(row) => !index.is_deleted(node) && same_bits(&index.vector_f32(node)?, row),
            None => false,
        };
        if !current {
            stale.push((doc.to_owned(), node));
        }
    }
    let mut changed = std::collections::HashSet::new();
    for (doc, node) in stale {
        ids.unbind_doc(&doc);
        index.delete(node);
        changed.insert(doc);
    }
    for (doc, vector) in rows {
        if ids.node(&doc).is_some() {
            continue;
        }
        nodedb_vector::error::check_dim(config.dim, vector.len())?;
        let node = u32::try_from(index.len()).map_err(|_| LiteError::Corrupted {
            detail: format!("vector index {key} exceeds node IDs; export and rebuild"),
        })?;
        index.insert(vector)?;
        ids.bind(&doc, node);
        changed.insert(doc);
    }
    let spans = if changed.is_empty() {
        spans
    } else {
        IndexSpans::from_entries(
            spans
                .to_entries()
                .into_iter()
                .filter(|(_, doc, _, _)| !changed.contains(doc))
                .collect(),
        )
    };
    let mut config = config.clone();
    config.graph_generation = nodedb_types::id_gen::uuid_v7();
    Ok(Some(LoadedVectorIndex {
        index,
        ids,
        spans,
        config,
        // The replayed graph matches no stored checkpoint, so the open leaves
        // it without a flushed stamp and the next flush stores it.
        from_checkpoint: false,
    }))
}

/// Whether two vectors hold the same bits, so a NaN element compares equal to itself.
fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn checkpoint_matches(config: &StoredVectorConfig, index: &HnswIndex) -> bool {
    // Checkpoints materialize every dtype as f32 while retaining exact node identities.
    let mut checkpoint_config = config.clone();
    checkpoint_config.params.dtype = index.dtype();
    checkpoint_config.matches_index(index)
}

fn checked_metadata(
    raw: &[u8],
    index: &HnswIndex,
    bindings: Vec<(String, u32)>,
    spans: Vec<crate::engine::vector::spans::PersistedSpan>,
) -> Result<(IndexIdMap, IndexSpans), LiteError> {
    let count = index.len();
    let mut docs = std::collections::HashSet::new();
    let mut nodes = std::collections::HashSet::new();
    let mut ids = IndexIdMap::default();
    for (doc, node) in bindings {
        if node as usize >= count || !docs.insert(doc.clone()) || !nodes.insert(node) {
            return Err(crate::engine::vector::durable::validate::invalid_saved(
                raw,
                "duplicate or out-of-range graph binding",
            ));
        }
        ids.bind(&doc, node);
    }
    for node in 0..count {
        let node = u32::try_from(node).map_err(|_| {
            crate::engine::vector::durable::validate::invalid_saved(
                raw,
                "graph node exceeds u32 identity",
            )
        })?;
        if !index.is_deleted(node) && !nodes.contains(&node) {
            return Err(crate::engine::vector::durable::validate::invalid_saved(
                raw,
                "live graph node has no document binding",
            ));
        }
    }
    let mut seen = std::collections::HashSet::new();
    for (node, _, from, to) in &spans {
        if *node as usize >= count || !seen.insert(*node) || to.is_some_and(|to| to < *from) {
            return Err(crate::engine::vector::durable::validate::invalid_saved(
                raw,
                "duplicate, out-of-range, or inverted graph span",
            ));
        }
    }
    Ok((ids, IndexSpans::from_entries(spans)))
}
