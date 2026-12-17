// SPDX-License-Identifier: Apache-2.0

//! Writes that keep their text, and the stored checkpoint.
//!
//! Such a write leaves the checkpoint equal to the text of the stored rows, so
//! the next open takes it. A write that changes a text makes the next open rebuild.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use nodedb_client::NodeDb;
use nodedb_types::document::Document;
use nodedb_types::text_search::TextSearchParams;
use nodedb_types::value::Value;

use crate::engine::fts::checkpoint::checkpoint_compatible;
use crate::nodedb::{LockExt, TransactionOp};
use crate::{
    Encryption, LiteConfig, LiteSession, NodeDbLite, PagedbStorageDefault, PagedbStorageMem,
    StorageEngine,
};

/// Each kind of collection whose rows carry text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Documents,
    DocumentHistory,
    Strict,
    StrictHistory,
    Columnar,
}

pub(super) const KINDS: [Kind; 5] = [
    Kind::Documents,
    Kind::DocumentHistory,
    Kind::Strict,
    Kind::StrictHistory,
    Kind::Columnar,
];

impl Kind {
    pub(super) fn ddl(self) -> &'static str {
        match self {
            Self::Documents => "CREATE COLLECTION t",
            Self::DocumentHistory => "CREATE COLLECTION t WITH (bitemporal=true)",
            Self::Strict => {
                "CREATE COLLECTION t (id TEXT NOT NULL PRIMARY KEY, body TEXT, title TEXT, n INT) \
                 WITH storage = 'strict'"
            }
            Self::StrictHistory => {
                "CREATE COLLECTION t (id TEXT NOT NULL PRIMARY KEY, body TEXT, title TEXT, n INT) \
                 WITH (storage='strict', bitemporal=true)"
            }
            Self::Columnar => {
                "CREATE COLLECTION t (id TEXT PRIMARY KEY, body TEXT, title TEXT, n BIGINT) \
                 WITH (engine='columnar')"
            }
        }
    }

    /// Whether the stored rows keep the versions a past cut reads.
    pub(super) fn keeps_versions(self) -> bool {
        matches!(self, Self::DocumentHistory | Self::StrictHistory)
    }

    /// Whether an open takes the text of a complete checkpoint.
    fn reuses_checkpoint(self) -> bool {
        matches!(self, Self::Documents | Self::Columnar)
    }
}

fn config() -> LiteConfig {
    LiteConfig {
        auto_flush_ms: 0,
        sync_enabled: false,
        ..LiteConfig::default()
    }
}

pub(super) async fn open_mem() -> Arc<NodeDbLite<PagedbStorageMem>> {
    let storage = PagedbStorageMem::open_in_memory().await.unwrap();
    NodeDbLite::open_with_config(storage, config())
        .await
        .unwrap()
}

async fn open_disk(path: &Path) -> Arc<NodeDbLite<PagedbStorageDefault>> {
    NodeDbLite::open_at_path_with_config(path, Encryption::Plaintext, config())
        .await
        .unwrap()
}

pub(super) async fn sql<S: StorageEngine>(db: &NodeDbLite<S>, query: &str) -> Vec<Vec<Value>> {
    db.execute_sql(query, &[])
        .await
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows
}

pub(super) async fn run<S: StorageEngine>(session: &mut LiteSession<'_, S>, query: &str) {
    session
        .execute_sql(query, &[])
        .await
        .unwrap_or_else(|error| panic!("{query}: {error}"));
}

/// Whether the store holds a checkpoint a reopen takes as it is.
async fn complete<S: StorageEngine>(db: &NodeDbLite<S>) -> bool {
    let revisions = db
        .fts_state
        .manager
        .lock_or_recover()
        .declaration_revisions();
    checkpoint_compatible(&*db.storage, &revisions)
        .await
        .unwrap()
}

/// Whether the next flush of `db` writes text. After an open this holds when
/// the open rebuilt text.
pub(super) fn dirty<S: StorageEngine>(db: &NodeDbLite<S>) -> bool {
    let manager = db.fts_state.manager.lock_or_recover();
    let capture = manager.capture_selective_flush().unwrap();
    capture.is_some_and(|capture| !capture.ops.is_empty())
}

/// The row id a hit names. A columnar hit holds its id in hex, and a strict hit
/// holds the same between a prefix and a terminator. No id of a test is hex itself.
pub(super) fn row_id(hit: String) -> String {
    let key = hit
        .strip_prefix("ff534b04")
        .and_then(|key| key.strip_suffix("0001"));
    let hex = key.unwrap_or(&hit);
    let byte = |at| u8::from_str_radix(hex.get(at..at + 2)?, 16).ok();
    let decoded: Option<String> = (0..hex.len())
        .step_by(2)
        .map(|at| byte(at).map(char::from))
        .collect();
    decoded.unwrap_or(hit)
}

/// The ids and scores of the live hits of `word`, in id order.
pub(super) fn live_hits<S: StorageEngine>(
    db: &NodeDbLite<S>,
    field: &str,
    word: &str,
) -> BTreeMap<String, u32> {
    let manager = db.fts_state.manager.lock_or_recover();
    manager
        .search("t", field, word, 100, &TextSearchParams::default())
        .unwrap()
        .into_iter()
        .map(|hit| (row_id(hit.doc_id), hit.score.to_bits()))
        .collect()
}

pub(super) fn ids(hits: &BTreeMap<String, u32>) -> Vec<&str> {
    hits.keys().map(String::as_str).collect()
}

// ── The stored checkpoint ───────────────────────────────────────────────────

pub(super) async fn seed<S: StorageEngine>(db: &NodeDbLite<S>, kind: Kind) {
    sql(db, kind.ddl()).await;
    sql(
        db,
        "INSERT INTO t (id, body, title, n) VALUES \
         ('a', 'alpha beta alpha', 'one', 1), ('b', 'gamma', 'two', 1)",
    )
    .await;
}

#[tokio::test]
async fn an_equal_text_overwrite_keeps_the_checkpoint_for_the_next_open() {
    for kind in KINDS {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("equal.db");
        let db = open_disk(&path).await;
        seed(&db, kind).await;
        db.flush().await.unwrap();
        assert!(complete(&db).await, "{kind:?}");
        assert!(!dirty(&db), "{kind:?}");

        for n in 2..5 {
            let body = "alpha beta alpha";
            let update = format!("UPDATE t SET body = '{body}', n = {n} WHERE id = 'a'");
            sql(&db, &update).await;
        }
        assert!(complete(&db).await, "{kind:?}: the batch marked it");
        assert!(!dirty(&db), "{kind:?}: a step changed an index");
        let live = live_hits(&db, "body", "alpha");
        drop(db);

        let db = open_disk(&path).await;
        assert_eq!(!dirty(&db), kind.reuses_checkpoint(), "{kind:?}");
        assert_eq!(live_hits(&db, "body", "alpha"), live, "{kind:?}");
        assert_eq!(ids(&live), ["a"], "{kind:?}");
        let row = sql(&db, "SELECT n FROM t WHERE id = 'a'").await;
        assert_eq!(
            row,
            [[Value::Integer(4)]],
            "{kind:?}: the row of each write stays"
        );
        // The restored index knows the text it holds.
        db.flush().await.unwrap();
        sql(&db, "UPDATE t SET body = 'alpha beta alpha' WHERE id = 'a'").await;
        assert!(complete(&db).await, "{kind:?}");
        assert!(!dirty(&db), "{kind:?}");
    }
}

/// A statement that writes no text can mark the checkpoint incomplete. The next
/// flush after a write completes it, when that write keeps its text too.
#[tokio::test]
async fn an_equal_text_overwrite_completes_a_checkpoint_another_statement_marked() {
    for kind in KINDS {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("marked.db");
        let db = open_disk(&path).await;
        seed(&db, kind).await;
        db.flush().await.unwrap();
        sql(&db, "CREATE COLLECTION other").await;
        assert!(!complete(&db).await, "{kind:?}: the statement marks it");

        sql(
            &db,
            "UPDATE t SET body = 'alpha beta alpha', n = 2 WHERE id = 'a'",
        )
        .await;
        assert!(!complete(&db).await, "{kind:?}: only a flush completes it");
        db.flush().await.unwrap();
        assert!(complete(&db).await, "{kind:?}");
        drop(db);

        let db = open_disk(&path).await;
        assert_eq!(!dirty(&db), kind.reuses_checkpoint(), "{kind:?}");
        assert_eq!(ids(&live_hits(&db, "body", "alpha")), ["a"], "{kind:?}");
    }
}

/// The same holds for a write through the document API or a transaction.
#[tokio::test]
async fn an_equal_document_put_or_transaction_completes_a_marked_checkpoint() {
    for kind in [Kind::Documents, Kind::DocumentHistory] {
        for in_transaction in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("marked_put.db");
            let db = open_disk(&path).await;
            sql(&db, kind.ddl()).await;
            sql(&db, "CREATE SEARCH INDEX ON t() PER_FIELD false").await;
            db.document_put("t", equal_document(1)).await.unwrap();
            db.flush().await.unwrap();
            sql(&db, "CREATE COLLECTION other").await;
            assert!(!complete(&db).await, "{kind:?}: the statement marks it");

            if in_transaction {
                db.transaction(&[equal_put(2)]).await.unwrap();
            } else {
                db.document_put("t", equal_document(2)).await.unwrap();
            }
            db.flush().await.unwrap();
            assert!(complete(&db).await, "{kind:?} {in_transaction}");
            drop(db);

            let db = open_disk(&path).await;
            assert_eq!(!dirty(&db), kind.reuses_checkpoint(), "{kind:?}");
        }
    }
}

/// No flush completes the mark while the store distrusts its checkpoint, or
/// while a collection is suspended. One flush then leaves the store clean.
#[tokio::test]
async fn a_checkpoint_no_flush_can_complete_asks_for_no_second_flush() {
    for case in ["distrust first", "distrust after", "suspended"] {
        let db = open_mem().await;
        seed(&db, Kind::Documents).await;
        db.flush().await.unwrap();
        if case == "distrust first" {
            db.fts_state.distrust_checkpoint();
        }
        if case == "suspended" {
            let mut manager = db.fts_state.manager.lock_or_recover();
            manager.suspend_collection("other", "budget").unwrap();
            assert!(manager.has_degraded_collections());
        }
        let update = "UPDATE t SET body = 'alpha beta alpha', n = 2 WHERE id = 'a'";
        sql(&db, update).await;
        if case == "distrust after" {
            db.fts_state.distrust_checkpoint();
        }
        assert_eq!(db.fts_state.checkpoint_trusted(), case == "suspended");
        db.flush().await.unwrap();
        assert!(!db.is_dirty(), "{case}");
    }
}

fn equal_document(n: i64) -> Document {
    let mut document = Document::new("a");
    document.set("body", Value::String("alpha beta alpha".into()));
    document.set("n", Value::Integer(n));
    document
}

fn equal_put(n: i64) -> TransactionOp {
    TransactionOp::Put {
        collection: "t".into(),
        doc_id: "a".into(),
        fields: equal_document(n).fields,
    }
}

#[tokio::test]
async fn an_equal_document_put_or_transaction_keeps_the_checkpoint() {
    for kind in [Kind::Documents, Kind::DocumentHistory] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("equal_put.db");
        let db = open_disk(&path).await;
        sql(&db, kind.ddl()).await;
        sql(&db, "CREATE SEARCH INDEX ON t() PER_FIELD false").await;
        db.document_put("t", equal_document(1)).await.unwrap();
        db.flush().await.unwrap();
        db.document_put("t", equal_document(2)).await.unwrap();
        db.transaction(&[equal_put(3)]).await.unwrap();
        assert!(complete(&db).await, "{kind:?}");
        assert!(!dirty(&db), "{kind:?}");
        drop(db);

        let db = open_disk(&path).await;
        assert_eq!(!dirty(&db), kind.reuses_checkpoint(), "{kind:?}");
        assert_eq!(ids(&live_hits(&db, "", "alpha")), ["a"], "{kind:?}");
        let row = db.document_get("t", "a").await.unwrap().unwrap();
        assert_eq!(row.get("n"), Some(&Value::Integer(3)), "{kind:?}");
    }
}

#[tokio::test]
async fn a_changed_text_marks_the_checkpoint_and_the_next_open_rebuilds() {
    for kind in KINDS {
        for block in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("changed.db");
            let db = open_disk(&path).await;
            seed(&db, kind).await;
            db.flush().await.unwrap();

            if block {
                // One row keeps its text and one changes it, in one batch.
                let mut session = db.session();
                run(&mut session, "BEGIN").await;
                run(
                    &mut session,
                    "UPDATE t SET body = 'alpha beta alpha' WHERE id = 'a'",
                )
                .await;
                run(&mut session, "UPDATE t SET body = 'delta' WHERE id = 'b'").await;
                run(&mut session, "COMMIT").await;
            } else {
                sql(&db, "UPDATE t SET body = 'delta' WHERE id = 'b'").await;
            }
            assert!(!complete(&db).await, "{kind:?} block={block}");
            assert!(dirty(&db), "{kind:?} block={block}");
            drop(db);

            let db = open_disk(&path).await;
            assert!(dirty(&db), "{kind:?} block={block}: the open rebuilt");
            assert_eq!(ids(&live_hits(&db, "body", "delta")), ["b"], "{kind:?}");
            assert!(live_hits(&db, "body", "gamma").is_empty(), "{kind:?}");
            assert_eq!(ids(&live_hits(&db, "body", "alpha")), ["a"], "{kind:?}");
            db.flush().await.unwrap();
            assert!(complete(&db).await, "{kind:?} block={block}");
        }
    }
}
