// SPDX-License-Identifier: Apache-2.0
//! A committed vector write survives a close without flush on every collection kind.
//!
//! Each case flushes once, so a graph checkpoint exists, then commits more
//! writes and drops the handle without a flush. The reopen finds a checkpoint
//! whose stamp trails the committed config and replays the source rows onto it.

use super::vector_checkpoint_storage::ControlledStorage;
use crate::{
    LiteConfig, NodeDbLite,
    engine::vector::{VectorIndexKey, checkpoint},
    nodedb::LockExt,
    query::physical_visitor::LiteDataPlaneVisitor,
    storage::{engine::StorageEngine, vector_segment_ext::VectorSegmentExt},
};
use nodedb_client::NodeDb;
use nodedb_physical::{PhysicalTaskVisitor, physical_plan::VectorOp};
use nodedb_types::collection_config::{PartitionStrategy, PrimaryEngine, VectorPrimaryConfig};
use nodedb_types::document::Document;
use nodedb_types::{
    DatabaseId, Namespace, QualifiedCollection, Surrogate, Value, VectorQuantization,
    VectorStorageDtype,
};
use nodedb_vector::segment_backing::VectorSegmentBacking;
use std::collections::HashMap;
use std::sync::{Arc, atomic::Ordering};

async fn open(storage: &ControlledStorage) -> Arc<NodeDbLite<ControlledStorage>> {
    let config = LiteConfig {
        auto_flush_ms: 0,
        sync_enabled: false,
        ..LiteConfig::default()
    };
    NodeDbLite::open_with_config(storage.clone(), config)
        .await
        .unwrap()
}

/// Every hit id of a search over `collection`'s `field` index, sorted.
async fn ids(
    db: &NodeDbLite<ControlledStorage>,
    collection: &str,
    field: &str,
    query: &[f32],
) -> Vec<String> {
    let hits = if field.is_empty() {
        db.vector_search(collection, query, 10, None, None).await
    } else {
        db.vector_search_field(collection, field, query, 10, None)
            .await
    };
    let mut ids: Vec<String> = hits.unwrap().into_iter().map(|hit| hit.id).collect();
    ids.sort();
    ids
}

fn doc(id: &str) -> Document {
    let mut doc = Document::new(id);
    doc.set("body", Value::String(id.into()));
    doc
}

/// Insert, flush, then put through the document path and delete through the vector path.
async fn write_then_close(storage: &ControlledStorage, collection: &str) {
    let db = open(storage).await;
    if collection == "hist" {
        db.execute_sql("CREATE COLLECTION hist WITH (bitemporal=true)", &[])
            .await
            .unwrap();
    }
    db.vector_insert(collection, "a", &[1.0, 0.0], None)
        .await
        .unwrap();
    db.flush().await.unwrap();
    db.document_put_with_vector(collection, doc("b"), collection, "b", &[0.0, 1.0])
        .await
        .unwrap();
    db.vector_delete(collection, "a").await.unwrap();
    drop(db);
}

async fn reopen_searches_and_accepts_inserts(storage: &ControlledStorage, collection: &str) {
    let db = open(storage).await;
    assert_eq!(ids(&db, collection, "", &[0.0, 1.0]).await, vec!["b"]);
    let stored = db.document_get(collection, "b").await.unwrap();
    assert!(
        stored.is_some(),
        "document {collection}/b is missing after reopen"
    );
    db.vector_insert(collection, "c", &[1.0, 1.0], None)
        .await
        .unwrap();
    assert_eq!(ids(&db, collection, "", &[1.0, 1.0]).await, vec!["b", "c"]);
    db.shutdown().await;
}

#[tokio::test]
async fn crdt_collection_reopens_without_flush() {
    let storage = ControlledStorage::new().await;
    write_then_close(&storage, "plain").await;
    reopen_searches_and_accepts_inserts(&storage, "plain").await;
}

#[tokio::test]
async fn bitemporal_collection_reopens_without_flush() {
    let storage = ControlledStorage::new().await;
    write_then_close(&storage, "hist").await;
    reopen_searches_and_accepts_inserts(&storage, "hist").await;
}

/// A replaying open leaves the index in the vector dirty set with no flushed
/// stamp. The next flush stores a checkpoint at the committed stamp, and the
/// open after it restores that checkpoint, tombstone included, and replays nothing.
#[tokio::test]
async fn replayed_index_stays_dirty_until_a_flush_stores_it() {
    let storage = ControlledStorage::new().await;
    write_then_close(&storage, "plain").await;

    let db = open(&storage).await;
    let key = db
        .vector_state
        .hnsw_indices
        .lock_or_recover()
        .keys()
        .next()
        .cloned()
        .unwrap();
    let nodes = |db: &NodeDbLite<ControlledStorage>| {
        db.vector_state.hnsw_indices.lock_or_recover()[&key].len()
    };
    // The replay tombstones `a` and appends `b`. A rebuild would hold `b` only.
    assert_eq!(nodes(&db), 2);
    assert!(
        db.vector_state
            .dirty_keys()
            .iter()
            .any(|(dirty, _)| dirty == &key),
        "the replayed graph must be in the vector dirty set"
    );
    assert!(
        !db.vector_state
            .flushed_stamps
            .lock_or_recover()
            .contains_key(&key)
    );
    db.flush().await.unwrap();
    assert!(!db.vector_state.has_dirty());
    let committed = db.vector_state.index_configs.lock_or_recover()[&key].stamp();
    let raw = key.checkpoint_key().unwrap();
    let envelope = db
        .storage
        .get(Namespace::Vector, &raw)
        .await
        .unwrap()
        .expect("the flush stored a graph checkpoint");
    let stored = crate::engine::vector::checkpoint::decode_checkpoint(&raw, &envelope).unwrap();
    assert_eq!(stored.stamp, committed);
    drop(db);

    let db = open(&storage).await;
    assert_eq!(nodes(&db), 2);
    assert_eq!(
        db.vector_state.flushed_stamps.lock_or_recover().get(&key),
        Some(&committed),
        "the open must restore the stored checkpoint"
    );
    assert!(!db.vector_state.has_dirty());
    assert_eq!(ids(&db, "plain", "", &[0.0, 1.0]).await, vec!["b"]);
    db.shutdown().await;
}

/// The vector `purged_fixture` gives `x`.
const PURGED: [f32; 2] = [0.0, 1.0];

/// A bitemporal collection whose stored checkpoint holds the ended span and the
/// tombstoned node of the deleted document `x`.
async fn purged_fixture(
    storage: &ControlledStorage,
) -> (Arc<NodeDbLite<ControlledStorage>>, VectorIndexKey) {
    let db = open(storage).await;
    db.execute_sql("CREATE COLLECTION hist WITH (bitemporal=true)", &[])
        .await
        .unwrap();
    for (id, vector) in [("keep", [1.0, 0.0]), ("x", PURGED)] {
        db.vector_insert("hist", id, &vector, None).await.unwrap();
    }
    db.vector_delete("hist", "x").await.unwrap();
    db.flush().await.unwrap();
    let key = VectorIndexKey::new("hist", "");
    assert_eq!(live_spans_of(&db, &key, "x"), 1);
    let (spans, vectors) = stored_graph(storage, &key).await;
    assert!(spans.contains(&"x".to_string()) && vectors.contains(&PURGED.to_vec()));
    (db, key)
}

/// The spans `doc` holds in the live span map of `key`.
fn live_spans_of(db: &NodeDbLite<ControlledStorage>, key: &VectorIndexKey, doc: &str) -> usize {
    db.vector_state
        .node_spans
        .lock_or_recover()
        .index(key)
        .map(|spans| spans.to_entries())
        .unwrap_or_default()
        .iter()
        .filter(|(_, held, _, _)| held == doc)
        .count()
}

/// The documents with a span and every node's vector in the stored checkpoint of `key`.
async fn stored_graph(
    storage: &ControlledStorage,
    key: &VectorIndexKey,
) -> (Vec<String>, Vec<Vec<f32>>) {
    let raw = key.checkpoint_key().unwrap();
    let envelope = storage
        .get(Namespace::Vector, &raw)
        .await
        .unwrap()
        .expect("a stored graph checkpoint");
    let graph = checkpoint::decode_checkpoint(&raw, &envelope).unwrap();
    let backing = storage
        .open_vector_segment(&checkpoint::backing_name(key, &graph.stamp).unwrap())
        .await
        .unwrap()
        .expect("the segment of the stored graph checkpoint");
    let vectors = (0..backing.count() as u32)
        .map(|node| backing.get_vector(node).unwrap().to_vec())
        .collect();
    let spans = graph.spans.into_iter().map(|(_, doc, _, _)| doc).collect();
    (spans, vectors)
}

/// The store after the open, a compaction and a flush holds no trace of `x`.
async fn assert_x_leaves_the_checkpoint(db: &NodeDbLite<ControlledStorage>, key: &VectorIndexKey) {
    db.compact().await.unwrap();
    db.flush().await.unwrap();
    let (spans, vectors) = stored_graph(&db.storage, key).await;
    assert!(!spans.contains(&"x".to_string()), "{spans:?}");
    assert!(!vectors.contains(&PURGED.to_vec()), "{vectors:?}");
    assert!(vectors.contains(&vec![1.0, 0.0]), "{vectors:?}");
}

/// A completed purge rewrites the checkpoint without the purged document, so
/// the open that replays onto that checkpoint cannot bring it back.
#[tokio::test]
async fn completed_purge_leaves_nothing_for_a_replaying_open() {
    let storage = ControlledStorage::new().await;
    let (db, key) = purged_fixture(&storage).await;
    db.document_purge("hist", "x").await.unwrap();
    let (spans, vectors) = stored_graph(&storage, &key).await;
    assert!(!spans.contains(&"x".to_string()), "{spans:?}");
    assert!(!vectors.contains(&PURGED.to_vec()), "{vectors:?}");
    db.vector_insert("hist", "late", &[1.0, 1.0], None)
        .await
        .unwrap();
    drop(db);

    let db = open(&storage).await;
    assert_eq!(live_spans_of(&db, &key, "x"), 0);
    assert_x_leaves_the_checkpoint(&db, &key).await;
    db.shutdown().await;
}

/// A purge commits before it rewrites the checkpoint. When that rewrite does
/// not land, the checkpoint still holds the purged document. An open that
/// replays onto it must not bring back the span that keeps the node.
#[tokio::test]
async fn purge_without_its_checkpoint_rewrite_stays_purged_after_a_replaying_open() {
    let storage = ControlledStorage::new().await;
    let (db, key) = purged_fixture(&storage).await;
    storage.reject_graph.store(true, Ordering::SeqCst);
    db.document_purge("hist", "x")
        .await
        .expect_err("the checkpoint rewrite is refused");
    assert_eq!(live_spans_of(&db, &key, "x"), 0, "the purge committed");
    db.vector_insert("hist", "late", &[1.0, 1.0], None)
        .await
        .unwrap();
    drop(db);
    let (spans, vectors) = stored_graph(&storage, &key).await;
    assert!(spans.contains(&"x".to_string()) && vectors.contains(&PURGED.to_vec()));

    let db = open(&storage).await;
    // `keep`, the tombstone of `x` and `late`. A rebuild holds two nodes.
    assert_eq!(
        db.vector_state.hnsw_indices.lock_or_recover()[&key].len(),
        3,
        "the open rebuilt the graph, so it proves nothing about the replay"
    );
    assert_eq!(
        live_spans_of(&db, &key, "x"),
        0,
        "the replay brought back the span of a purged document"
    );
    assert_x_leaves_the_checkpoint(&db, &key).await;
    db.shutdown().await;
}

/// Declare `vp` vector-primary on `embedding`, as an inbound schema announcement does.
async fn declare_vector_primary(storage: &ControlledStorage) {
    let fields = vec![
        ("id".to_string(), "string".to_string()),
        ("embedding".to_string(), "vector".to_string()),
    ];
    let descriptor = nodedb_types::sync::wire::CollectionDescriptor {
        tenant_id: 0,
        database_id: DatabaseId::DEFAULT,
        name: "vp".into(),
        collection_type: nodedb_types::collection::CollectionType::document(),
        bitemporal: false,
        crdt: false,
        fields: fields.clone(),
        primary: PrimaryEngine::Vector,
        vector_primary: Some(VectorPrimaryConfig {
            vector_field: "embedding".into(),
            dim: 2,
            ..Default::default()
        }),
        partition_strategy: PartitionStrategy::CollectionHomed,
        declared_primary_key: vec!["id".into()],
        descriptor_version: 1,
        added_columns: Vec::new(),
    };
    let metadata = crate::nodedb::CollectionMeta {
        name: "vp".into(),
        collection_type: "document".into(),
        created_at_ms: 0,
        fields,
        config_json: None,
        descriptor_json: Some(sonic_rs::to_string(&descriptor).unwrap()),
        bitemporal: false,
        crdt: false,
        descriptor_version: 1,
        type_guards: Vec::new(),
    };
    storage
        .batch_write(&[crate::storage::engine::WriteOp::Put {
            ns: Namespace::Meta,
            key: b"collection:vp".to_vec(),
            value: sonic_rs::to_vec(&metadata).unwrap(),
        }])
        .await
        .unwrap();
}

async fn direct_insert(db: &NodeDbLite<ControlledStorage>, id: &str, vector: [f32; 2]) {
    let op = VectorOp::DirectInsert {
        collection: QualifiedCollection::new(DatabaseId::DEFAULT, "vp"),
        field: "embedding".into(),
        surrogate: Surrogate::ZERO,
        pk_bytes: id.as_bytes().to_vec(),
        vector: vector.to_vec(),
        payload: zerompk::to_msgpack_vec(&HashMap::from([(
            "id".to_string(),
            Value::String(id.into()),
        )]))
        .unwrap(),
        quantization: VectorQuantization::None,
        storage_dtype: VectorStorageDtype::F32,
        payload_indexes: Vec::new(),
        returning: None,
        rls_filters: Vec::new(),
    };
    LiteDataPlaneVisitor::new(&db.query_engine)
        .vector(&op)
        .unwrap()
        .await
        .unwrap();
}

#[tokio::test]
async fn vector_primary_collection_reopens_without_flush() {
    let storage = ControlledStorage::new().await;
    declare_vector_primary(&storage).await;
    let db = open(&storage).await;
    direct_insert(&db, "a", [1.0, 0.0]).await;
    direct_insert(&db, "b", [0.0, 1.0]).await;
    db.flush().await.unwrap();
    direct_insert(&db, "c", [1.0, 1.0]).await;
    drop(db);

    let db = open(&storage).await;
    assert_eq!(
        ids(&db, "vp", "embedding", &[1.0, 1.0]).await,
        vec!["a", "b", "c"]
    );
    direct_insert(&db, "d", [2.0, 1.0]).await;
    assert_eq!(
        ids(&db, "vp", "embedding", &[2.0, 1.0]).await,
        vec!["a", "b", "c", "d"]
    );
    db.shutdown().await;
}

#[tokio::test]
async fn truncated_collection_reopens_empty_without_flush() {
    let storage = ControlledStorage::new().await;
    let db = open(&storage).await;
    db.vector_insert("trunc", "a", &[1.0, 0.0], None)
        .await
        .unwrap();
    db.vector_insert("trunc", "b", &[0.0, 1.0], None)
        .await
        .unwrap();
    db.flush().await.unwrap();
    let op = VectorOp::DirectTruncate {
        collection: QualifiedCollection::new(DatabaseId::DEFAULT, "trunc"),
        field: String::new(),
        restart_identity: false,
    };
    LiteDataPlaneVisitor::new(&db.query_engine)
        .vector(&op)
        .unwrap()
        .await
        .unwrap();
    drop(db);

    let db = open(&storage).await;
    assert!(ids(&db, "trunc", "", &[1.0, 0.0]).await.is_empty());
    db.vector_insert("trunc", "new", &[1.0, 1.0], None)
        .await
        .unwrap();
    assert_eq!(ids(&db, "trunc", "", &[1.0, 1.0]).await, vec!["new"]);
    db.shutdown().await;
}

/// `vector_insert` then `vector_delete` with no flush at all, then a drop and a reopen.
async fn insert_delete_without_flush(collection: &str, bitemporal: bool) {
    let storage = ControlledStorage::new().await;
    let db = open(&storage).await;
    if bitemporal {
        db.execute_sql(
            &format!("CREATE COLLECTION {collection} WITH (bitemporal=true)"),
            &[],
        )
        .await
        .unwrap();
    }
    let mut metadata = Document::new("a");
    metadata.set("title", Value::String("kept".into()));
    db.vector_insert(collection, "a", &[1.0, 0.0], Some(metadata))
        .await
        .unwrap();
    db.vector_insert(collection, "b", &[0.0, 1.0], None)
        .await
        .unwrap();
    db.vector_insert(collection, "live", &[1.0, 1.0], None)
        .await
        .unwrap();
    db.vector_delete(collection, "a").await.unwrap();
    db.vector_delete(collection, "b").await.unwrap();
    drop(db);

    let db = open(&storage).await;
    assert_eq!(ids(&db, collection, "", &[1.0, 0.0]).await, vec!["live"]);
    // A row with document fields keeps them and loses only its vector fields.
    let kept = db
        .document_get(collection, "a")
        .await
        .unwrap()
        .expect("row a keeps its document fields");
    assert_eq!(kept.get("title"), Some(&Value::String("kept".into())));
    assert!(
        kept.get("embedding_dim").is_none(),
        "row a still names its vector"
    );
    // A row that held only its vector is gone.
    assert!(db.document_get(collection, "b").await.unwrap().is_none());
    assert!(db.crdt.lock_or_recover().read(collection, "b").is_none());
    db.vector_insert(collection, "c", &[0.5, 0.5], None)
        .await
        .unwrap();
    assert_eq!(
        ids(&db, collection, "", &[0.5, 0.5]).await,
        vec!["c", "live"]
    );
    db.shutdown().await;
}

#[tokio::test]
async fn vector_insert_and_delete_reopen_without_flush() {
    insert_delete_without_flush("pairs", false).await;
}

#[tokio::test]
async fn bitemporal_vector_insert_and_delete_reopen_without_flush() {
    insert_delete_without_flush("pairs_hist", true).await;
}

fn sql_insert(collection: &str, surrogate: u32, vector: [f32; 2]) -> VectorOp {
    VectorOp::Insert {
        collection: QualifiedCollection::new(DatabaseId::DEFAULT, collection),
        vector: vector.to_vec(),
        dim: 2,
        field_name: String::new(),
        surrogate: Surrogate::new(surrogate),
        pk_bytes: None,
        provenance: None,
    }
}

async fn run_vector_op(db: &NodeDbLite<ControlledStorage>, op: &VectorOp) {
    LiteDataPlaneVisitor::new(&db.query_engine)
        .vector(op)
        .unwrap()
        .await
        .unwrap();
}

#[tokio::test]
async fn sql_vector_writes_reopen_without_flush() {
    let storage = ControlledStorage::new().await;
    let db = open(&storage).await;
    run_vector_op(&db, &sql_insert("sqlvec", 1, [1.0, 0.0])).await;
    run_vector_op(&db, &sql_insert("sqlvec", 2, [0.0, 1.0])).await;
    run_vector_op(
        &db,
        &VectorOp::DeleteBySurrogate {
            collection: QualifiedCollection::new(DatabaseId::DEFAULT, "sqlvec"),
            surrogate: Some(Surrogate::new(1)),
            field_name: String::new(),
            provenance: None,
        },
    )
    .await;
    drop(db);

    let db = open(&storage).await;
    assert_eq!(ids(&db, "sqlvec", "", &[1.0, 0.0]).await, vec!["sur:2"]);
    // The deleted row held only its vector, so its detach removed the row.
    assert!(db.crdt.lock_or_recover().read("sqlvec", "sur:1").is_none());
    assert!(db.crdt.lock_or_recover().read("sqlvec", "sur:2").is_some());
    run_vector_op(&db, &sql_insert("sqlvec", 3, [1.0, 1.0])).await;
    assert_eq!(
        ids(&db, "sqlvec", "", &[1.0, 1.0]).await,
        vec!["sur:2", "sur:3"]
    );
    db.shutdown().await;
}

#[tokio::test]
async fn batch_ingest_reopens_without_flush() {
    let storage = ControlledStorage::new().await;
    let db = open(&storage).await;
    let items = [
        crate::BatchItem {
            doc_collection: "batch_docs",
            doc: doc("a"),
            vector_collection: "batch_vecs",
            id: "a",
            embedding: Some(&[1.0, 0.0]),
        },
        crate::BatchItem {
            doc_collection: "batch_docs",
            doc: doc("b"),
            vector_collection: "batch_vecs",
            id: "b",
            embedding: Some(&[0.0, 1.0]),
        },
        crate::BatchItem {
            doc_collection: "batch_docs",
            doc: doc("c"),
            vector_collection: "batch_vecs",
            id: "c",
            embedding: None,
        },
    ];
    db.document_put_with_vector_batch_impl(&items)
        .await
        .unwrap();
    drop(db);

    let db = open(&storage).await;
    for id in ["a", "b", "c"] {
        assert!(
            db.document_get("batch_docs", id).await.unwrap().is_some(),
            "document batch_docs/{id} is missing after reopen"
        );
    }
    assert_eq!(
        ids(&db, "batch_vecs", "", &[1.0, 1.0]).await,
        vec!["a", "b"]
    );
    db.vector_insert("batch_vecs", "d", &[2.0, 1.0], None)
        .await
        .unwrap();
    assert_eq!(
        ids(&db, "batch_vecs", "", &[2.0, 1.0]).await,
        vec!["a", "b", "d"]
    );
    db.shutdown().await;
}
