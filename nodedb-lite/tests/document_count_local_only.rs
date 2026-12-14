// SPDX-License-Identifier: Apache-2.0

//! `document_count` and `first_document_id` in local-only mode
//! (`sync_enabled == false`), before and after a flush and a reopen.

use nodedb_client::NodeDb;
use nodedb_lite::{Encryption, LiteConfig, NodeDbLite, PagedbStorageDefault};
use nodedb_types::document::Document;
use nodedb_types::value::Value;

async fn open(path: &std::path::Path) -> std::sync::Arc<NodeDbLite<PagedbStorageDefault>> {
    let storage = PagedbStorageDefault::open(path, Encryption::Plaintext)
        .await
        .expect("open storage");
    NodeDbLite::open_with_config(
        storage,
        LiteConfig {
            auto_flush_ms: 0,
            sync_enabled: false,
            ..LiteConfig::default()
        },
    )
    .await
    .expect("open db")
}

async fn put(db: &NodeDbLite<PagedbStorageDefault>, collection: &str, id: &str) {
    let mut document = Document::new(id);
    document.set("value", Value::String(id.to_owned()));
    db.document_put(collection, document).await.expect("put");
}

async fn delete(db: &NodeDbLite<PagedbStorageDefault>, collection: &str, id: &str) {
    db.document_delete(collection, id).await.expect("delete");
}

/// `(count, first id)` of `collection`, read through both accessors.
fn counts(db: &NodeDbLite<PagedbStorageDefault>, collection: &str) -> (usize, Option<String>) {
    (
        db.document_count(collection),
        db.first_document_id(collection),
    )
}

fn assert_counts(db: &NodeDbLite<PagedbStorageDefault>) {
    // Puts only: the lowest id, not the first one put.
    assert_eq!(counts(db, "puts"), (3, Some("a".into())));
    // A delete of a later id leaves the first id in place.
    assert_eq!(counts(db, "deleted"), (2, Some("a".into())));
    // A delete of the first id moves it to the next live id.
    assert_eq!(counts(db, "first_deleted"), (2, Some("b".into())));
    // Every row deleted.
    assert_eq!(counts(db, "emptied"), (0, None));
    // Never written.
    assert_eq!(counts(db, "absent"), (0, None));
}

#[tokio::test]
async fn count_and_first_id_hold_across_a_flush_and_a_reopen_in_local_only_mode() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("document_count_local_only.pagedb");
    {
        let db = open(&path).await;
        for collection in ["puts", "deleted", "first_deleted"] {
            for id in ["c", "a", "b"] {
                put(&db, collection, id).await;
            }
        }
        // Writing a row again does not count it twice.
        put(&db, "puts", "a").await;
        delete(&db, "deleted", "c").await;
        delete(&db, "first_deleted", "a").await;
        put(&db, "emptied", "x").await;
        delete(&db, "emptied", "x").await;
        // Local-only mode queues no delta.
        assert!(db.pending_crdt_deltas().expect("pending").is_empty());
        assert_counts(&db);
        db.flush().await.expect("flush");
        assert_counts(&db);
    }
    let db = open(&path).await;
    assert_counts(&db);
    // The restored IDs keep following writes.
    delete(&db, "puts", "a").await;
    put(&db, "emptied", "y").await;
    assert_eq!(counts(&db, "puts"), (2, Some("b".into())));
    assert_eq!(counts(&db, "emptied"), (1, Some("y".into())));
}
