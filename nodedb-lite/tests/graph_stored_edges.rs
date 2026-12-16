// SPDX-License-Identifier: Apache-2.0

//! Stored edges survive a reopen with and without a flush, and a deleted
//! stored edge stays deleted.

use std::sync::Arc;

use nodedb_client::NodeDbGraph;
use nodedb_lite::{Encryption, LiteConfig, NodeDbLite, PagedbStorageDefault, StorageEngine};
use nodedb_types::filter::EdgeFilter;
use nodedb_types::graph::Direction;
use nodedb_types::id::{EdgeId, NodeId};

fn node(id: &str) -> NodeId {
    NodeId::try_new(id).expect("node id")
}

async fn open(path: &std::path::Path) -> std::sync::Arc<NodeDbLite<PagedbStorageDefault>> {
    let storage = PagedbStorageDefault::open(path, Encryption::Plaintext)
        .await
        .expect("open storage");
    NodeDbLite::open(storage).await.expect("open db")
}

async fn out_of(db: &NodeDbLite<PagedbStorageDefault>, id: &str) -> Vec<String> {
    let sub = db
        .graph_traverse(
            "g",
            &node(id),
            1,
            Direction::Out,
            Some(&EdgeFilter::default()),
        )
        .await
        .expect("traverse");
    let mut out: Vec<String> = sub
        .edges
        .iter()
        .filter(|e| e.from.as_str() == id)
        .map(|e| e.to.as_str().to_owned())
        .collect();
    out.sort();
    out
}

#[tokio::test]
async fn stored_edges_survive_a_reopen_without_a_flush() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("stored_no_flush.pagedb");
    {
        let db = open(&path).await;
        let (a, b, c) = (node("a"), node("b"), node("c"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b), (&a, "E", &c)])
            .await
            .expect("put");
        // Storing an edge again changes nothing.
        db.graph_put_stored_edges("g", &[(&a, "E", &b)])
            .await
            .expect("put again");
        assert_eq!(out_of(&db, "a").await, vec!["b", "c"]);
    }
    let db = open(&path).await;
    assert_eq!(out_of(&db, "a").await, vec!["b", "c"]);
    assert_eq!(db.graph_stored_edge_rows("g").await.expect("rows").len(), 2);
}

#[tokio::test]
async fn stored_edges_survive_a_flush_and_a_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("stored_flush.pagedb");
    {
        let db = open(&path).await;
        let (a, b) = (node("a"), node("b"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b)])
            .await
            .expect("put");
        db.flush().await.expect("flush");
        // An edge stored after the flush is behind the CSR checkpoint.
        let c = node("c");
        db.graph_put_stored_edges("g", &[(&a, "E", &c)])
            .await
            .expect("put after flush");
        db.shutdown().await;
    }
    let db = open(&path).await;
    assert_eq!(out_of(&db, "a").await, vec!["b", "c"]);
}

#[tokio::test]
async fn a_deleted_stored_edge_stays_deleted_after_a_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("stored_delete.pagedb");
    {
        let db = open(&path).await;
        let (a, b, c) = (node("a"), node("b"), node("c"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b), (&a, "E", &c)])
            .await
            .expect("put");
        db.flush().await.expect("flush");
        db.graph_delete_stored_edge("g", &a, "E", &b)
            .await
            .expect("delete");
        // Removing an edge that is not stored changes nothing.
        db.graph_delete_stored_edge("g", &a, "E", &b)
            .await
            .expect("delete again");
        assert_eq!(out_of(&db, "a").await, vec!["c"]);
    }
    let db = open(&path).await;
    assert_eq!(out_of(&db, "a").await, vec!["c"]);
    assert_eq!(db.graph_stored_edge_rows("g").await.expect("rows").len(), 1);
}

/// A store whose config flushes only on request.
async fn open_storage(path: &std::path::Path) -> PagedbStorageDefault {
    PagedbStorageDefault::open(path, Encryption::Plaintext)
        .await
        .expect("open storage")
}

async fn open_quiet(storage: PagedbStorageDefault) -> Arc<NodeDbLite<PagedbStorageDefault>> {
    let config = LiteConfig {
        auto_flush_ms: 0,
        auto_compact_ms: 0,
        sync_enabled: false,
        ..LiteConfig::default()
    };
    NodeDbLite::open_with_config(storage, config)
        .await
        .expect("open db")
}

/// The stored CSR checkpoint of `g`.
async fn stored_csr(storage: &PagedbStorageDefault) -> Vec<u8> {
    storage
        .as_graph_segment_ext()
        .expect("graph segments")
        .open_graph_segment("g")
        .await
        .expect("read the CSR checkpoint")
        .expect("a stored CSR checkpoint")
        .to_vec()
}

/// Every public edge delete aimed at a stored edge removes its row, so the
/// rebuild at the next open does not bring the edge back.
///
/// The stored CSR checkpoint still holds the edge at that open, so only a
/// rebuild from the rows can serve the graph without it.
#[tokio::test]
async fn every_edge_delete_path_removes_the_stored_row() {
    let dir = tempfile::tempdir().expect("tempdir");
    let edge = EdgeId::try_first(node("a"), node("b"), "E").expect("edge id");
    let mut failures = Vec::new();
    for name in [
        "graph_delete_stored_edge",
        "graph_delete_edge",
        "graph_delete_edges",
        "transaction",
    ] {
        let path = dir.path().join(format!("{name}.pagedb"));
        let db = open_quiet(open_storage(&path).await).await;
        let (a, b, c) = (node("a"), node("b"), node("c"));
        db.graph_put_stored_edges("g", &[(&a, "E", &b), (&a, "E", &c)])
            .await
            .expect("put");
        db.flush().await.expect("flush");
        db.shutdown().await;
        drop(db);

        let storage = open_storage(&path).await;
        let checkpoint = stored_csr(&storage).await;
        let db = open_quiet(storage).await;
        assert_eq!(out_of(&db, "a").await, vec!["b", "c"], "{name}");
        match name {
            "graph_delete_stored_edge" => db
                .graph_delete_stored_edge("g", &a, "E", &b)
                .await
                .expect(name),
            "graph_delete_edge" => db.graph_delete_edge("g", &edge).await.expect(name),
            "graph_delete_edges" => {
                db.graph_delete_edges("g", std::slice::from_ref(&edge))
                    .await
                    .expect(name);
            }
            _ => {
                let mut tx = db.begin();
                tx.graph_delete_edge("g", &edge).await.expect(name);
                tx.commit().await.expect("commit");
            }
        }
        assert_eq!(out_of(&db, "a").await, vec!["c"], "{name}");
        let rows = db.graph_stored_edge_rows("g").await.expect("rows").len();
        db.shutdown().await;
        drop(db);

        let storage = open_storage(&path).await;
        assert!(
            stored_csr(&storage).await == checkpoint,
            "{name}: the exit rewrote the CSR checkpoint"
        );
        let db = open_quiet(storage).await;
        let after = out_of(&db, "a").await;
        db.shutdown().await;
        if rows != 1 || after != ["c"] {
            failures.push(format!(
                "{name}: {rows} stored rows, reopen serves {after:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
