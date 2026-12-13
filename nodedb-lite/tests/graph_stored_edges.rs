// SPDX-License-Identifier: Apache-2.0

//! Stored edges survive a reopen with and without a flush, and a deleted
//! stored edge stays deleted.

use nodedb_client::NodeDbGraph;
use nodedb_lite::{Encryption, NodeDbLite, PagedbStorageDefault};
use nodedb_types::filter::EdgeFilter;
use nodedb_types::graph::Direction;
use nodedb_types::id::NodeId;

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
