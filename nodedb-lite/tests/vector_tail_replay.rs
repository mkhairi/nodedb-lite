// SPDX-License-Identifier: Apache-2.0
//! An open restores a trailing HNSW checkpoint and replays the committed rows onto it.
//!
//! A vector write commits its row and an advanced config revision. Only a
//! flush writes the graph checkpoint. An exit between two flushes leaves the
//! checkpoint at an earlier revision of the same incarnation. The open then
//! restores that checkpoint and replays the rows written after it, instead of
//! inserting every row into a new graph.
//!
//! An unclean exit here follows the existing convention: no flush, then
//! `shutdown` and drop. `shutdown` writes no graph checkpoint.
//!
//! `health().engines.hnsw_total_vectors` counts graph nodes, tombstones
//! included. A replay keeps every node of the checkpoint. A full rebuild
//! inserts the live rows only. Each store plants one tombstone before its
//! flush, so the node count tells a replay from a rebuild.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use nodedb_client::{NodeDb, NodeDbGraph};
use nodedb_lite::engine::vector::DistanceMetric;
use nodedb_lite::engine::vector::distance::distance;
use nodedb_lite::{Encryption, LiteConfig, NodeDbLite, PagedbStorageDefault, StorageEngine};
use nodedb_types::Namespace;
use nodedb_types::document::Document;
use nodedb_types::graph::Direction;
use nodedb_types::id::NodeId;
use nodedb_types::text_search::TextSearchParams;
use nodedb_types::value::Value;

type Db = Arc<NodeDbLite<PagedbStorageDefault>>;

const COLLECTION: &str = "vectors";
const DIM: usize = 16;
/// A distance this small is a vector compared with itself.
const SELF: f32 = 1e-5;

fn config() -> LiteConfig {
    LiteConfig {
        auto_flush_ms: 0,
        auto_compact_ms: 0,
        sync_enabled: false,
        ..LiteConfig::default()
    }
}

async fn open(path: &Path) -> Db {
    NodeDbLite::open_at_path_with_config(path, Encryption::Plaintext, config())
        .await
        .expect("open db")
}

/// Stop without a flush, so the graph checkpoint keeps the revision of the last flush.
async fn exit_unflushed(db: Db) {
    db.shutdown().await;
    drop(db);
}

/// The stored graph checkpoints of the closed store at `path`.
async fn stored_graphs(path: &Path) -> Vec<(Vec<u8>, Vec<u8>)> {
    PagedbStorageDefault::open(path, Encryption::Plaintext)
        .await
        .expect("open storage")
        .scan_prefix(Namespace::Vector, b"hnsw:")
        .await
        .expect("scan graph checkpoints")
}

/// A deterministic vector per seed, from xorshift64*.
fn vector(seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            bits as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn id(i: u64) -> String {
    format!("v{i:05}")
}

/// `(graph nodes, live nodes)` of every resident HNSW index.
fn nodes(db: &Db) -> (usize, usize) {
    let engines = db.health().engines;
    (engines.hnsw_total_vectors, engines.hnsw_live_vectors)
}

async fn insert(db: &Db, id: &str, vector: &[f32]) {
    db.vector_insert(COLLECTION, id, vector, None)
        .await
        .expect("vector_insert");
}

async fn delete(db: &Db, id: &str) {
    db.vector_delete(COLLECTION, id)
        .await
        .expect("vector_delete");
}

async fn search(db: &Db, query: &[f32], k: usize) -> Vec<(String, f32)> {
    db.vector_search(COLLECTION, query, k, None, None)
        .await
        .expect("vector_search")
        .into_iter()
        .map(|hit| (hit.id, hit.distance))
        .collect()
}

/// Insert `count` vectors and delete the first, so a flush stores one tombstone.
/// Flush when `flush` is set. Returns the live rows.
async fn fill(db: &Db, count: u64, flush: bool) -> HashMap<String, Vec<f32>> {
    let mut rows = HashMap::new();
    for i in 0..count {
        let vector = vector(i);
        insert(db, &id(i), &vector).await;
        rows.insert(id(i), vector);
    }
    delete(db, &id(0)).await;
    rows.remove(&id(0));
    if flush {
        db.flush().await.expect("flush");
    }
    assert_eq!(nodes(db), (count as usize, count as usize - 1));
    rows
}

/// Every live row is the top hit for its own vector.
async fn assert_every_row_found(db: &Db, rows: &HashMap<String, Vec<f32>>) {
    for (id, vector) in rows {
        let hits = search(db, vector, 1).await;
        assert_eq!(
            hits.first().map(|hit| hit.0.as_str()),
            Some(id.as_str()),
            "row {id} is not the top hit for its own vector: {hits:?}"
        );
        assert!(
            hits[0].1 < SELF,
            "row {id} scores {} against itself",
            hits[0].1
        );
    }
}

/// `id` scores against `query` only as a vector other than `query`, if at all.
async fn assert_not_held(db: &Db, query: &[f32], id: &str, rows: usize) {
    let hits = search(db, query, rows + 1).await;
    if let Some(hit) = hits.iter().find(|hit| hit.0 == id) {
        assert!(
            hit.1 > 1e-3,
            "{id} still answers for a vector it no longer holds: {hits:?}"
        );
    }
}

/// One insert after the last flush replays onto the checkpoint.
#[tokio::test]
async fn one_insert_after_flush_replays_onto_the_checkpoint() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("one_insert.db");
    let db = open(&path).await;
    let mut rows = fill(&db, 50, true).await;
    let late = vector(1_000);
    insert(&db, "late", &late).await;
    rows.insert("late".into(), late.clone());
    exit_unflushed(db).await;
    let trailing = stored_graphs(&path).await;

    let db = open(&path).await;
    // A replay keeps the checkpoint's 50 nodes and inserts 1. A rebuild holds 50 live nodes.
    assert_eq!(
        nodes(&db),
        (51, 50),
        "the open rebuilt the graph instead of replaying one write"
    );
    let hits = search(&db, &late, 1).await;
    assert_eq!(hits[0].0, "late", "{hits:?}");
    assert!(hits[0].1 < SELF, "{hits:?}");
    assert_every_row_found(&db, &rows).await;
    db.flush().await.expect("flush");
    exit_unflushed(db).await;
    let flushed = stored_graphs(&path).await;
    assert_eq!(flushed.len(), 1);
    assert!(
        flushed != trailing,
        "the open replayed the graph, so the flush must store it"
    );

    // The flushed replay restores as it is, so the next flush has no graph to store.
    let db = open(&path).await;
    assert_eq!(nodes(&db), (51, 50));
    assert_every_row_found(&db, &rows).await;
    db.flush().await.expect("flush");
    exit_unflushed(db).await;
    assert!(
        stored_graphs(&path).await == flushed,
        "the open replayed or rebuilt the graph instead of restoring it"
    );
}

/// A delete and an overwrite after the last flush replay onto the checkpoint.
#[tokio::test]
async fn delete_and_overwrite_after_flush_replay_onto_the_checkpoint() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("delete_overwrite.db");
    let db = open(&path).await;
    let mut rows = fill(&db, 50, true).await;
    let gone = id(7);
    let gone_vector = rows[&gone].clone();
    delete(&db, &gone).await;
    rows.remove(&gone);
    let changed = id(9);
    let old = rows[&changed].clone();
    let new = vector(2_000);
    insert(&db, &changed, &new).await;
    rows.insert(changed.clone(), new.clone());
    exit_unflushed(db).await;

    let db = open(&path).await;
    // The replay tombstones the deleted node and the overwritten node, then
    // inserts the new vector: 51 nodes, 48 live. A rebuild holds 48 nodes.
    assert_eq!(
        nodes(&db),
        (51, 48),
        "the open rebuilt the graph instead of replaying the delete and the overwrite"
    );
    let hits = search(&db, &gone_vector, 60).await;
    assert!(
        hits.iter().all(|hit| hit.0 != gone),
        "deleted {gone} is returned: {hits:?}"
    );
    let hits = search(&db, &new, 1).await;
    assert_eq!(hits[0].0, changed, "{hits:?}");
    assert!(hits[0].1 < SELF, "{hits:?}");
    assert_not_held(&db, &old, &changed, rows.len()).await;
    assert_every_row_found(&db, &rows).await;
    db.shutdown().await;
}

/// An insert, a delete and a reinsert of one new id after the last flush replay as the last write.
#[tokio::test]
async fn reinserted_id_after_flush_replays_as_its_last_write() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("reinsert.db");
    let db = open(&path).await;
    let mut rows = fill(&db, 50, true).await;
    let first = vector(3_000);
    let last = vector(3_001);
    insert(&db, "again", &first).await;
    delete(&db, "again").await;
    insert(&db, "again", &last).await;
    rows.insert("again".into(), last.clone());
    exit_unflushed(db).await;

    let db = open(&path).await;
    // The checkpoint never bound "again", so the replay inserts its last vector once.
    assert_eq!(
        nodes(&db),
        (51, 50),
        "the open rebuilt the graph instead of replaying the reinsert"
    );
    let hits = search(&db, &last, 1).await;
    assert_eq!(hits[0].0, "again", "{hits:?}");
    assert!(hits[0].1 < SELF, "{hits:?}");
    assert_not_held(&db, &first, "again", rows.len()).await;
    assert_every_row_found(&db, &rows).await;
    db.shutdown().await;
}

/// Write a tenth of `count` new ids, delete a tenth, and overwrite a tenth.
/// Returns the number of nodes a replay inserts.
async fn mixed_tail(db: &Db, rows: &mut HashMap<String, Vec<f32>>, count: u64) -> usize {
    let tenth = count / 10;
    for i in 0..tenth {
        let vector = vector(10_000 + i);
        insert(db, &format!("n{i:05}"), &vector).await;
        rows.insert(format!("n{i:05}"), vector);
    }
    for i in 1..=tenth {
        delete(db, &id(i)).await;
        rows.remove(&id(i));
    }
    for i in tenth + 1..=2 * tenth {
        let vector = vector(20_000 + i);
        insert(db, &id(i), &vector).await;
        rows.insert(id(i), vector);
    }
    2 * tenth as usize
}

fn brute_force(rows: &HashMap<String, Vec<f32>>, query: &[f32], k: usize) -> Vec<String> {
    let mut scored: Vec<(f32, &String)> = rows
        .iter()
        .map(|(id, vector)| (distance(query, vector, DistanceMetric::Cosine), id))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(k)
        .map(|(_, id)| id.clone())
        .collect()
}

async fn top_ids(db: &Db, query: &[f32]) -> Vec<String> {
    search(db, query, 10)
        .await
        .into_iter()
        .map(|hit| hit.0)
        .collect()
}

fn recall(found: &[String], truth: &[String]) -> f64 {
    let truth: HashSet<&String> = truth.iter().collect();
    found.iter().filter(|id| truth.contains(id)).count() as f64 / truth.len() as f64
}

/// A replaying open serves the rows a rebuilding open serves.
///
/// The two graphs differ. A replay keeps the checkpoint's nodes in write
/// order, tombstones included, then appends the tail. A rebuild inserts the
/// live rows in key order into an empty graph, with a fresh layer generator.
/// HNSW search is approximate, so the two can return different top 10s
/// wherever the search beam (128) prunes. Exact equality therefore holds only
/// while the live rows fit in the beam: the search then visits every live
/// node. Above that size, each open is held to recall against a brute-force scan.
#[tokio::test]
async fn replay_serves_the_rows_a_rebuild_serves() {
    for (count, exhaustive) in [(100u64, true), (1_200, false)] {
        let directory = tempfile::tempdir().unwrap();
        let replayed = directory.path().join("replayed.db");
        let rebuilt = directory.path().join("rebuilt.db");

        let db = open(&replayed).await;
        let mut rows = fill(&db, count, true).await;
        let inserted = mixed_tail(&db, &mut rows, count).await;
        exit_unflushed(db).await;
        // The same writes without the flush leave no checkpoint, so its open rebuilds.
        let db = open(&rebuilt).await;
        let mut same = fill(&db, count, false).await;
        mixed_tail(&db, &mut same, count).await;
        exit_unflushed(db).await;
        assert_eq!(rows, same);

        let replay = open(&replayed).await;
        let rebuild = open(&rebuilt).await;
        let live = rows.len();
        assert_eq!(
            nodes(&replay),
            (count as usize + inserted, live),
            "count {count}: the open rebuilt the graph instead of replaying the tail"
        );
        assert_eq!(nodes(&rebuild), (live, live), "count {count}");
        let (mut replay_recall, mut rebuild_recall) = (0.0, 0.0);
        for q in 0..20 {
            let query = vector(50_000 + q);
            let truth = brute_force(&rows, &query, 10);
            let from_replay = top_ids(&replay, &query).await;
            let from_rebuild = top_ids(&rebuild, &query).await;
            for id in from_replay.iter().chain(&from_rebuild) {
                assert!(rows.contains_key(id), "count {count}: {id} has no row");
            }
            if exhaustive {
                assert_eq!(from_replay, from_rebuild, "count {count}, query {q}");
                assert_eq!(
                    recall(&from_replay, &truth),
                    1.0,
                    "count {count}, query {q}"
                );
            }
            replay_recall += recall(&from_replay, &truth) / 20.0;
            rebuild_recall += recall(&from_rebuild, &truth) / 20.0;
        }
        eprintln!(
            "count {count}: recall@10 replay {replay_recall:.3}, rebuild {rebuild_recall:.3}"
        );
        assert!(
            replay_recall >= 0.95,
            "count {count}: replay recall {replay_recall}"
        );
        assert!(
            rebuild_recall >= 0.95,
            "count {count}: rebuild recall {rebuild_recall}"
        );
        replay.shutdown().await;
        rebuild.shutdown().await;
    }
}

/// An open that rebuilt a graph leaves it dirty, so the next flush stores the rebuild.
#[tokio::test]
async fn rebuild_at_open_is_stored_by_the_next_flush() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("never_flushed.db");
    let db = open(&path).await;
    let rows = fill(&db, 50, false).await;
    exit_unflushed(db).await;
    assert!(stored_graphs(&path).await.is_empty());

    // No checkpoint exists, so the open rebuilds the graph from the rows.
    let db = open(&path).await;
    assert_eq!(nodes(&db), (49, 49));
    db.flush().await.expect("flush");
    exit_unflushed(db).await;
    let flushed = stored_graphs(&path).await;
    assert_eq!(flushed.len(), 1, "the flush stored no graph checkpoint");

    let db = open(&path).await;
    assert_every_row_found(&db, &rows).await;
    db.flush().await.expect("flush");
    exit_unflushed(db).await;
    assert!(
        stored_graphs(&path).await == flushed,
        "the open rebuilt the graph instead of restoring the checkpoint"
    );
}

async fn text_hits(db: &Db) -> Vec<String> {
    db.text_search(
        "docs",
        "",
        "replaytoken",
        10,
        TextSearchParams::default(),
        None,
    )
    .await
    .expect("text_search")
    .into_iter()
    .map(|hit| hit.id)
    .collect()
}

async fn out_edges(db: &Db, from: &NodeId) -> Vec<NodeId> {
    db.graph_traverse("g", from, 1, Direction::Out, None)
        .await
        .expect("graph_traverse")
        .edges
        .into_iter()
        .filter(|edge| &edge.from == from)
        .map(|edge| edge.to)
        .collect()
}

/// A text or graph index the open rebuilt reports dirty too, and the next flush stores it.
#[tokio::test]
async fn text_and_graph_rebuilds_at_open_are_stored_by_the_next_flush() {
    let directory = tempfile::tempdir().unwrap();

    let path = directory.path().join("text.db");
    let db = open(&path).await;
    let mut document = Document::new("t1");
    document.set("body", Value::String("replaytoken".into()));
    db.document_put("docs", document)
        .await
        .expect("document_put");
    exit_unflushed(db).await;
    let db = open(&path).await;
    assert!(
        db.is_dirty(),
        "the open rebuilt the text index, so a flush must store it"
    );
    assert_eq!(text_hits(&db).await, ["t1"]);
    db.flush().await.expect("flush");
    db.shutdown().await;
    drop(db);
    let db = open(&path).await;
    assert!(
        !db.is_dirty(),
        "the open restored the text checkpoint, so it rebuilt nothing"
    );
    assert_eq!(text_hits(&db).await, ["t1"]);
    db.shutdown().await;
    drop(db);

    let path = directory.path().join("graph.db");
    let from = NodeId::try_new("a").expect("node id");
    let to = NodeId::try_new("b").expect("node id");
    let db = open(&path).await;
    db.graph_put_stored_edges("g", &[(&from, "LINK", &to)])
        .await
        .expect("graph_put_stored_edges");
    exit_unflushed(db).await;
    let db = open(&path).await;
    assert!(
        db.is_dirty(),
        "the open rebuilt the graph index, so a flush must store it"
    );
    assert_eq!(out_edges(&db, &from).await, std::slice::from_ref(&to));
    db.flush().await.expect("flush");
    db.shutdown().await;
    drop(db);
    let db = open(&path).await;
    assert!(
        !db.is_dirty(),
        "the open restored the graph checkpoint, so it rebuilt nothing"
    );
    assert_eq!(out_edges(&db, &from).await, [to]);
    db.shutdown().await;
}

const HISTORY: &str = "hist";

/// Store `id` in the bitemporal collection with `vector` in its `emb` index.
async fn put_with_history(db: &Db, id: &str, vector: &[f32]) {
    let mut document = Document::new(id);
    document.set("tag", Value::String(id.into()));
    db.document_put(HISTORY, document)
        .await
        .expect("document_put");
    db.vector_insert_field(HISTORY, "emb", id, vector, None)
        .await
        .expect("vector_insert_field");
}

/// The ids a SQL vector search of the bitemporal collection returns, at `as_of`.
async fn history_ids(db: &Db, query: &[f32], as_of: &str) -> Vec<String> {
    let array = query
        .iter()
        .map(|value| format!("{value:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT id FROM {HISTORY} ORDER BY vector_distance(emb, ARRAY[{array}]) LIMIT 10 {as_of}"
    );
    db.execute_sql(&sql, &[])
        .await
        .unwrap_or_else(|error| panic!("SQL {sql:?}: {error}"))
        .rows
        .into_iter()
        .map(|row| match &row[0] {
            Value::String(id) => id.clone(),
            other => panic!("id column holds {other:?}"),
        })
        .collect()
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after the epoch")
        .as_millis() as i64
}

/// A millisecond cut with the writes before it and the writes after it apart.
async fn cut_between() -> i64 {
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let cut = now_ms();
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    cut
}

/// A document purged before an unclean exit stays purged after the replaying open.
///
/// The bitemporal collection keeps the ended span of a deleted vector, so the
/// flush after the delete stores it in the checkpoint with the tombstoned node.
/// `document_purge` erases the row, its history and its spans, then rewrites the
/// checkpoint. An unrelated write after the purge leaves that checkpoint
/// trailing, so the next open replays onto it.
#[tokio::test]
async fn purged_document_stays_purged_after_a_replaying_open() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("purged.db");
    let db = open(&path).await;
    db.execute_sql(
        &format!("CREATE COLLECTION {HISTORY} WITH (bitemporal=true)"),
        &[],
    )
    .await
    .expect("create");
    for (i, id) in ["keep", "x", "gone"].into_iter().enumerate() {
        put_with_history(&db, id, &vector(i as u64 + 1)).await;
    }
    let live_cut = cut_between().await;
    for id in ["x", "gone"] {
        db.vector_delete_field(HISTORY, "emb", id)
            .await
            .expect("vector_delete_field");
        db.document_delete(HISTORY, id).await.expect("delete");
    }
    db.flush().await.expect("flush");
    let at_live_cut = format!("AS OF SYSTEM TIME {live_cut}");
    let x = "x".to_string();
    let ids = history_ids(&db, &vector(2), &at_live_cut).await;
    assert!(
        ids.contains(&x),
        "a cut before the delete reads it: {ids:?}"
    );
    db.document_purge(HISTORY, "x").await.expect("purge");
    let ids = history_ids(&db, &vector(2), &at_live_cut).await;
    assert!(!ids.contains(&x), "{ids:?}");
    // The purge compacted. The ended span of `gone` keeps its node.
    assert_eq!(nodes(&db), (2, 1));
    put_with_history(&db, "late", &vector(4)).await;
    exit_unflushed(db).await;

    let db = open(&path).await;
    assert_eq!(
        nodes(&db),
        (3, 2),
        "the open rebuilt the graph instead of replaying the tail"
    );
    for as_of in ["", at_live_cut.as_str()] {
        let ids = history_ids(&db, &vector(2), as_of).await;
        assert!(!ids.contains(&x), "{as_of:?}: {ids:?}");
    }
    db.compact().await.expect("compact");
    db.flush().await.expect("flush");
    exit_unflushed(db).await;

    let db = open(&path).await;
    for as_of in ["", at_live_cut.as_str()] {
        let ids = history_ids(&db, &vector(2), as_of).await;
        assert!(!ids.contains(&x), "{as_of:?}: {ids:?}");
    }
    db.shutdown().await;
}

/// A vector a caller erases with `vector_delete` alone leaves the checkpoint
/// after a replaying open, a compaction and a flush.
///
/// The collection keeps no history, so the delete leaves a tombstoned node and
/// no span. The replay keeps the tombstone, and the compaction removes it.
#[tokio::test]
async fn deleted_vector_leaves_the_checkpoint_after_a_replaying_open() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deleted.db");
    let db = open(&path).await;
    let mut rows = fill(&db, 20, true).await;
    let late = vector(900);
    insert(&db, "late", &late).await;
    rows.insert("late".into(), late);
    exit_unflushed(db).await;

    let db = open(&path).await;
    assert_eq!(nodes(&db), (21, 20), "the open replayed the tail");
    assert_not_held(&db, &vector(0), &id(0), rows.len()).await;
    let outcome = db.compact().await.expect("compact");
    assert_eq!(outcome.vector_nodes_removed, 1);
    // A second tombstone tells a restore at the next open from a rebuild.
    delete(&db, &id(1)).await;
    rows.remove(&id(1));
    db.flush().await.expect("flush");
    exit_unflushed(db).await;

    // 21 nodes: the checkpoint keeps the erased node. 19: the open rebuilt it.
    let db = open(&path).await;
    assert_eq!(nodes(&db), (20, 19));
    assert_not_held(&db, &vector(0), &id(0), rows.len()).await;
    db.shutdown().await;
}
