// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::sync::Arc;

use nodedb_client::NodeDbGraph;
use nodedb_lite::{NodeDbLite, PagedbStorageMem};
use nodedb_types::{graph::Direction, id::NodeId};

async fn open() -> Arc<NodeDbLite<PagedbStorageMem>> {
    NodeDbLite::open(PagedbStorageMem::open_in_memory().await.unwrap())
        .await
        .unwrap()
}

fn node(id: &str) -> NodeId {
    NodeId::try_new(id).unwrap()
}

/// `s -> h0, h1, h2`, each `h -> 4` leaves: 16 nodes in `graph`.
async fn fan(db: &NodeDbLite<PagedbStorageMem>) {
    for hub in 0..3 {
        let hub_id = format!("h{hub}");
        db.graph_insert_edge("graph", &node("s"), &node(&hub_id), "LINK", None)
            .await
            .unwrap();
        for leaf in 0..4 {
            db.graph_insert_edge(
                "graph",
                &node(&hub_id),
                &node(&format!("h{hub}l{leaf}")),
                "LINK",
                None,
            )
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn bounded_traverse_keeps_the_nearest_nodes_and_flags_the_cut() {
    let db = open().await;
    fan(&db).await;

    let (cut, truncated) = db
        .graph_traverse_bounded("graph", &node("s"), 2, Direction::Out, None, 5)
        .await
        .unwrap();
    assert!(truncated);
    assert_eq!(cut.nodes.len(), 5);
    assert_eq!(cut.nodes[0].id.as_str(), "s");
    let kept: HashSet<&str> = cut.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(!cut.edges.is_empty());
    for edge in &cut.edges {
        assert!(kept.contains(edge.from.as_str()), "{edge:?}");
        assert!(kept.contains(edge.to.as_str()), "{edge:?}");
    }

    let full = db
        .graph_traverse("graph", &node("s"), 2, Direction::Out, None)
        .await
        .unwrap();
    let (all, truncated) = db
        .graph_traverse_bounded("graph", &node("s"), 2, Direction::Out, None, 100)
        .await
        .unwrap();
    assert!(!truncated);
    assert_eq!(all, full);
    assert_eq!(all.nodes.len(), 16);
}

#[tokio::test]
async fn bounded_traverse_of_a_cold_collection_or_unknown_start_is_empty() {
    let db = open().await;
    let (cold, truncated) = db
        .graph_traverse_bounded("graph", &node("s"), 2, Direction::Out, None, 5)
        .await
        .unwrap();
    assert!(cold.nodes.is_empty() && cold.edges.is_empty());
    assert!(!truncated);

    fan(&db).await;
    let (unknown, truncated) = db
        .graph_traverse_bounded("graph", &node("nowhere"), 2, Direction::Out, None, 5)
        .await
        .unwrap();
    assert!(unknown.nodes.is_empty() && unknown.edges.is_empty());
    assert!(!truncated);
}
