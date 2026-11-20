// SPDX-License-Identifier: Apache-2.0

use super::*;

fn walk_params(start: &str, direction: Direction) -> WalkParams<'_> {
    WalkParams {
        collection: "graph",
        start,
        depth: 0,
        direction,
        filter: None,
        destination: None,
        max_nodes: None,
    }
}

#[test]
fn retained_edges_reject_count_and_byte_overflow() {
    let mut count = EdgeBudget {
        records: DEFAULT_MAX_VISITED - 1,
        ..EdgeBudget::default()
    };
    count.retain("graph", 0).unwrap();
    assert!(
        count
            .retain("graph", 0)
            .unwrap_err()
            .to_string()
            .contains("records")
    );
    let mut bytes = EdgeBudget::default();
    bytes.retain("graph", MAX_PROPERTY_BYTES).unwrap();
    assert!(
        bytes
            .retain("graph", 1)
            .unwrap_err()
            .to_string()
            .contains("identity and property bytes")
    );
    assert_eq!(bytes.records, 1);
    assert_eq!(bytes.bytes, MAX_PROPERTY_BYTES);
}
#[test]
fn adjacency_collection_bounds_dense_buffered_and_mixed_edges() {
    for compact_count in [0, 2, 3] {
        let mut csr = CsrIndex::new(crate::query::graph_ops::test_memory());
        for i in 0..3 {
            if i == compact_count && compact_count != 0 {
                csr.compact().unwrap();
            }
            csr.add_edge("root", "LINK", &format!("neighbor{i}"))
                .unwrap();
        }
        if compact_count == 3 {
            csr.compact().unwrap();
        }
        let cache = HashMap::new();
        let mut budget = EdgeBudget {
            max_records: 2,
            ..EdgeBudget::default()
        };
        let error = oriented_neighbors(
            &csr,
            "root",
            &HashSet::new(),
            &walk_params("root", Direction::Out),
            &cache,
            &mut budget,
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("records"));
        let mut bytes = EdgeBudget {
            max_bytes: 1,
            ..EdgeBudget::default()
        };
        assert!(
            oriented_neighbors(
                &csr,
                "root",
                &HashSet::new(),
                &walk_params("root", Direction::Out),
                &cache,
                &mut bytes,
                None,
            )
            .unwrap_err()
            .to_string()
            .contains("identity and property bytes")
        );
    }
}

#[test]
fn both_deduplicates_self_loops_before_charging_identity_budget() {
    let mut csr = CsrIndex::new(crate::query::graph_ops::test_memory());
    for (src, dst) in [("a", "b"), ("b", "a"), ("a", "a")] {
        csr.add_edge(src, "LINK", dst).unwrap();
    }
    let mut budget = EdgeBudget {
        max_records: 3,
        ..EdgeBudget::default()
    };
    let edges = oriented_neighbors(
        &csr,
        "a",
        &HashSet::new(),
        &walk_params("a", Direction::Both),
        &HashMap::new(),
        &mut budget,
        None,
    )
    .unwrap();
    assert_eq!(edges.len(), 3);
    assert_eq!(budget.records, 3);
    assert_eq!(budget.bytes, 18);
}
#[test]
fn boundary_adjacency_skips_undiscovered_nodes_before_cache_charging() {
    let mut csr = CsrIndex::new(crate::query::graph_ops::test_memory());
    for (src, dst) in [("a", "a"), ("a", "outside"), ("incoming", "a"), ("a", "b")] {
        csr.add_edge(src, "LINK", dst).unwrap();
    }
    let cache = HashMap::new();
    let discovered = HashSet::from(["a".to_owned()]);
    let mut zero = EdgeBudget {
        max_records: 1,
        max_bytes: 6,
        ..EdgeBudget::default()
    };
    let edges = oriented_neighbors(
        &csr,
        "a",
        &HashSet::new(),
        &walk_params("a", Direction::Both),
        &cache,
        &mut zero,
        Some(&discovered),
    )
    .unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].1, "a");
    assert_eq!(zero.records, 1);
    assert_eq!(zero.bytes, 6);
    let discovered = HashSet::from(["a".to_owned(), "b".to_owned()]);
    let mut boundary = EdgeBudget {
        max_records: 2,
        max_bytes: 12,
        ..EdgeBudget::default()
    };
    let edges = oriented_neighbors(
        &csr,
        "a",
        &HashSet::new(),
        &walk_params("a", Direction::Both),
        &cache,
        &mut boundary,
        Some(&discovered),
    )
    .unwrap();
    assert_eq!(edges.len(), 2);
    assert!(edges.iter().any(|(_, neighbor)| *neighbor == "b"));
    assert_eq!(boundary.records, 2);
    assert_eq!(boundary.bytes, 12);
}

/// `s -> h0, h1, h2`, each `h -> 4` leaves: 16 nodes, 15 edges, label `LINK`.
/// Compacts after `compact_after` edges when set, so the adjacency can sit in
/// the dense part, the buffer, or both.
fn fan_with(compact_after: Option<usize>) -> CsrIndex {
    let mut csr = CsrIndex::new(crate::query::graph_ops::test_memory());
    let mut edges = Vec::new();
    for hub in 0..3 {
        edges.push(("s".to_owned(), format!("h{hub}")));
    }
    for hub in 0..3 {
        for leaf in 0..4 {
            edges.push((format!("h{hub}"), format!("h{hub}l{leaf}")));
        }
    }
    for (added, (src, dst)) in edges.iter().enumerate() {
        csr.add_edge(src, "LINK", dst).unwrap();
        if compact_after == Some(added + 1) {
            csr.compact().unwrap();
        }
    }
    csr
}

fn fan() -> CsrIndex {
    fan_with(None)
}

fn capped(depth: u8, max_nodes: Option<usize>) -> WalkParams<'static> {
    WalkParams {
        collection: "graph",
        start: "s",
        depth,
        direction: Direction::Out,
        filter: None,
        destination: None,
        max_nodes,
    }
}

fn names(result: &WalkResult) -> Vec<&str> {
    result.nodes.iter().map(|(name, _)| name.as_str()).collect()
}

fn edge_pairs(result: &WalkResult) -> Vec<(String, String)> {
    result
        .edges
        .iter()
        .map(|edge| (edge.from.as_str().to_owned(), edge.to.as_str().to_owned()))
        .collect()
}

#[test]
fn node_cap_keeps_a_breadth_first_prefix_and_reports_the_cut() {
    let csr = fan();
    let crdt = CrdtEngine::new(1).unwrap();
    let sql = PropertyMap::new();
    let full = walk(&csr, &crdt, &sql, capped(2, None)).unwrap();
    assert_eq!(full.nodes.len(), 16);
    assert!(!full.truncated);
    let cut = walk(&csr, &crdt, &sql, capped(2, Some(5))).unwrap();
    assert_eq!(names(&cut), names(&full)[..5].to_vec());
    assert_eq!(names(&cut), ["s", "h0", "h1", "h2", "h0l0"]);
    assert!(cut.truncated);
    let kept: HashSet<&str> = names(&cut).into_iter().collect();
    let expected: Vec<(String, String)> = edge_pairs(&full)
        .into_iter()
        .filter(|(from, to)| kept.contains(from.as_str()) && kept.contains(to.as_str()))
        .collect();
    assert_eq!(edge_pairs(&cut), expected);
    assert_eq!(expected.len(), 4);
}

#[test]
fn node_cap_equal_to_the_reach_is_not_truncated() {
    let csr = fan();
    let crdt = CrdtEngine::new(1).unwrap();
    let sql = PropertyMap::new();
    let full = walk(&csr, &crdt, &sql, capped(2, None)).unwrap();
    for cap in [16, 17] {
        let walked = walk(&csr, &crdt, &sql, capped(2, Some(cap))).unwrap();
        assert_eq!(walked.nodes, full.nodes, "cap {cap}");
        assert_eq!(edge_pairs(&walked), edge_pairs(&full), "cap {cap}");
        assert!(!walked.truncated, "cap {cap}");
    }
    let one_hop = walk(&csr, &crdt, &sql, capped(1, Some(4))).unwrap();
    assert_eq!(names(&one_hop), ["s", "h0", "h1", "h2"]);
    assert!(!one_hop.truncated, "a depth cut alone is not a node cut");
}

#[test]
fn deeper_walk_at_the_same_cap_extends_the_shallower_node_list() {
    for compact_after in [None, Some(7), Some(15)] {
        let csr = fan_with(compact_after);
        let crdt = CrdtEngine::new(1).unwrap();
        let sql = PropertyMap::new();
        for cap in [1, 2, 5, 16] {
            for depth in 0..=3 {
                let shallow = walk(&csr, &crdt, &sql, capped(depth, Some(cap))).unwrap();
                let deep = walk(&csr, &crdt, &sql, capped(depth + 1, Some(cap))).unwrap();
                assert!(
                    deep.nodes.starts_with(&shallow.nodes),
                    "compact after {compact_after:?}, cap {cap}, depth {depth}: {:?} then {:?}",
                    shallow.nodes,
                    deep.nodes
                );
            }
        }
    }
}

#[test]
fn node_cap_stops_charging_the_budget_for_refused_neighbours() {
    let csr = fan();
    let crdt = CrdtEngine::new(1).unwrap();
    let sql = PropertyMap::new();
    let budget = || EdgeBudget {
        max_records: 8,
        ..EdgeBudget::default()
    };
    let error = walk_with(
        &csr,
        &crdt,
        &sql,
        capped(2, None),
        budget(),
        DEFAULT_MAX_VISITED,
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("records"), "{error}");
    let cut = walk_with(
        &csr,
        &crdt,
        &sql,
        capped(2, Some(3)),
        budget(),
        DEFAULT_MAX_VISITED,
    )
    .unwrap();
    assert_eq!(names(&cut), ["s", "h0", "h1"]);
    assert!(cut.truncated);
    assert_eq!(cut.edges.len(), 2);
}

#[test]
fn node_cap_skips_the_properties_of_neighbours_after_the_refusal() {
    // `s -> a, b, c`: the cap admits `a` and refuses `b`. Only `s -> c` carries
    // properties larger than the byte budget, so reading them fails the walk.
    let mut csr = CsrIndex::new(crate::query::graph_ops::test_memory());
    let mut sql = PropertyMap::new();
    for dst in ["a", "b", "c"] {
        csr.add_edge("s", "LINK", dst).unwrap();
    }
    sql.insert(
        ("s".to_owned(), "LINK".to_owned(), "c".to_owned()),
        Properties::from([(
            "blob".to_owned(),
            nodedb_types::Value::String("x".repeat(1024)),
        )]),
    );
    let crdt = CrdtEngine::new(1).unwrap();
    let budget = || EdgeBudget {
        max_bytes: 64,
        ..EdgeBudget::default()
    };
    let error = walk_with(
        &csr,
        &crdt,
        &sql,
        capped(1, None),
        budget(),
        DEFAULT_MAX_VISITED,
    )
    .err()
    .unwrap();
    assert!(
        error.to_string().contains("identity and property bytes"),
        "{error}"
    );
    let cut = walk_with(
        &csr,
        &crdt,
        &sql,
        capped(1, Some(2)),
        budget(),
        DEFAULT_MAX_VISITED,
    )
    .unwrap();
    assert_eq!(names(&cut), ["s", "a"]);
    assert!(cut.truncated);
    assert_eq!(
        edge_pairs(&cut),
        [("s".to_owned(), "a".to_owned())].to_vec()
    );
}

#[test]
fn node_cap_never_returns_the_visited_refusal() {
    let csr = fan();
    let crdt = CrdtEngine::new(1).unwrap();
    let sql = PropertyMap::new();
    let error = walk_with(&csr, &crdt, &sql, capped(2, None), EdgeBudget::default(), 4)
        .err()
        .unwrap();
    assert!(error.to_string().contains("exceeds 4 nodes"), "{error}");
    let cut = walk_with(
        &csr,
        &crdt,
        &sql,
        capped(2, Some(100)),
        EdgeBudget::default(),
        4,
    )
    .unwrap();
    assert_eq!(names(&cut), ["s", "h0", "h1", "h2"]);
    assert!(cut.truncated);
    let start_only = walk_with(
        &csr,
        &crdt,
        &sql,
        capped(2, Some(0)),
        EdgeBudget::default(),
        4,
    )
    .unwrap();
    assert_eq!(names(&start_only), ["s"]);
    assert!(start_only.truncated);
    assert!(start_only.edges.is_empty());
}

#[test]
fn a_refused_neighbour_behind_a_non_matching_edge_is_not_a_cut() {
    let mut csr = CsrIndex::new(crate::query::graph_ops::test_memory());
    let mut sql = PropertyMap::new();
    for (dst, score) in [("a", 9), ("b", 1)] {
        csr.add_edge("s", "LINK", dst).unwrap();
        sql.insert(
            ("s".to_owned(), "LINK".to_owned(), dst.to_owned()),
            Properties::from([("score".to_owned(), nodedb_types::Value::Integer(score))]),
        );
    }
    let crdt = CrdtEngine::new(1).unwrap();
    let filter = EdgeFilter {
        labels: Vec::new(),
        property_filters: vec![nodedb_types::filter::MetadataFilter::Gt {
            field: "score".into(),
            value: nodedb_types::Value::Float(5.0),
        }],
    };
    let filtered = WalkParams {
        filter: Some(&filter),
        ..capped(1, Some(2))
    };
    let walked = walk(&csr, &crdt, &sql, filtered).unwrap();
    assert_eq!(names(&walked), ["s", "a"]);
    assert!(!walked.truncated);
    let unfiltered = walk(&csr, &crdt, &sql, capped(1, Some(2))).unwrap();
    assert_eq!(names(&unfiltered), ["s", "a"]);
    assert!(
        unfiltered.truncated,
        "without the filter, b is a refused match"
    );
}
