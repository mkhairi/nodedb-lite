// SPDX-License-Identifier: Apache-2.0

//! A write whose text the index already holds leaves the index as it is.

use std::collections::HashMap;
use std::sync::Arc;

use nodedb_fts::backend::FtsHistoryRead;
use nodedb_mem::{EngineId, EngineLimits, GovernorConfig, MemoryGovernor};
use nodedb_types::{Value, text_search::TextSearchParams};

use super::prepared::PreparedCollectionMutation;
use super::{FtsCollectionManager, PreparedTextRow, TextPreparation, TextStamp, test_governor};
use crate::engine::fts::catalog::SearchDeclaration;

fn body(pairs: &[(&str, &str)]) -> Value {
    Value::Object(fields(pairs))
}

fn fields(pairs: &[(&str, &str)]) -> HashMap<String, Value> {
    pairs
        .iter()
        .map(|(field, text)| ((*field).to_owned(), Value::String((*text).to_owned())))
        .collect()
}

/// One row of a statement: its id, its body, and its geohash when it has one.
type Row<'a> = (&'a str, Option<Value>, Option<Option<&'a str>>);

fn stage(
    manager: &mut FtsCollectionManager,
    rows: &[Row<'_>],
    stamp: TextStamp,
    owns_system: bool,
) -> PreparedCollectionMutation {
    let rows: Vec<PreparedTextRow<'_>> = rows
        .iter()
        .map(|(id, body, geohash)| PreparedTextRow {
            id,
            body: body.as_ref(),
            stamp,
            geohash: *geohash,
        })
        .collect();
    manager
        .prepare_collection_versions("docs", &rows, owns_system)
        .unwrap()
        .0
}

fn write(manager: &mut FtsCollectionManager, id: &str, pairs: &[(&str, &str)], stamp: TextStamp) {
    let prepared = stage(manager, &[(id, Some(body(pairs)), None)], stamp, false);
    manager.publish_collection_documents(prepared).unwrap();
}

fn hits(manager: &FtsCollectionManager, field: &str, query: &str) -> Vec<String> {
    let mut ids: Vec<String> = manager
        .search("docs", field, query, 50, &TextSearchParams::default())
        .unwrap()
        .into_iter()
        .map(|hit| hit.doc_id)
        .collect();
    ids.sort();
    ids
}

/// Every ended version and every live start, as `(field, from, to)`. A live start ends at `i64::MAX`.
fn history(manager: &FtsCollectionManager) -> Vec<(String, i64, i64)> {
    let mut rows = Vec::new();
    for (key, index) in &manager.indices {
        index
            .backend()
            .scan_ended(&mut |row| rows.push((key.field().to_owned(), row.sys_from, row.sys_to)))
            .unwrap();
        index
            .backend()
            .scan_live(&mut |row| rows.push((key.field().to_owned(), row.sys_from, i64::MAX)))
            .unwrap();
    }
    rows.sort();
    rows
}

fn allocated(governor: &MemoryGovernor) -> usize {
    governor
        .snapshot()
        .into_iter()
        .find(|entry| entry.engine == EngineId::Fts)
        .unwrap()
        .allocated
}

const LIVE: i64 = i64::MAX;

fn rows(list: &[(&str, i64, i64)]) -> Vec<(String, i64, i64)> {
    list.iter()
        .map(|&(field, from, to)| (field.to_owned(), from, to))
        .collect()
}

#[test]
fn an_equal_text_overwrite_stages_nothing_and_charges_nothing() {
    for keep_history in [true, false] {
        let governor = test_governor();
        let mut manager = FtsCollectionManager::new(Arc::clone(&governor));
        let pairs = [("body", "alpha beta alpha"), ("title", "gamma")];
        write(&mut manager, "a", &pairs, TextStamp::new(10, keep_history));
        manager.clear_dirty_after_restore();
        let (epoch, used) = (manager.epoch, allocated(&governor));
        let before = history(&manager);
        for ordinal in 11..200 {
            let stamp = TextStamp::new(ordinal, keep_history);
            let (prepared, outbound) = manager
                .prepare_collection_documents_degradable(
                    "docs",
                    &[("a", Some(body(&pairs)))],
                    stamp,
                )
                .unwrap();
            assert!(!prepared.changes_checkpoint());
            assert_eq!(
                outbound,
                [(
                    "a".to_owned(),
                    vec![
                        ("body".to_owned(), "alpha beta alpha".to_owned()),
                        ("title".to_owned(), "gamma".to_owned()),
                    ]
                )],
                "Origin receives the text of every write"
            );
            let TextPreparation::Publish(prepared) = prepared else {
                panic!("the collection is not suspended");
            };
            assert!(prepared.steps.is_empty() && prepared.growth.is_empty());
            manager.publish_collection_documents(prepared).unwrap();
        }
        assert_eq!(allocated(&governor), used);
        assert_eq!(history(&manager), before);
        assert_eq!(manager.epoch, epoch);
        assert!(!manager.is_dirty());
        assert!(!manager.has_pending_purge(&|_| true));
        assert_eq!(hits(&manager, "", "gamma"), ["a"]);
    }
}

#[test]
fn a_field_that_changes_rewrites_its_own_index_only() {
    let mut manager = FtsCollectionManager::new(test_governor());
    write(
        &mut manager,
        "a",
        &[("body", "alpha"), ("title", "gamma")],
        TextStamp::kept(10),
    );
    write(
        &mut manager,
        "a",
        &[("body", "beta"), ("title", "gamma")],
        TextStamp::kept(20),
    );
    assert_eq!(
        history(&manager),
        rows(&[
            ("", 10, 20),
            ("", 20, LIVE),
            ("body", 10, 20),
            ("body", 20, LIVE),
            ("title", 10, LIVE),
        ])
    );
    assert_eq!(hits(&manager, "title", "gamma"), ["a"]);
    assert_eq!(hits(&manager, "body", "beta"), ["a"]);
    assert!(hits(&manager, "", "alpha").is_empty());
}

#[test]
fn a_geohash_and_a_field_skip_apart_from_each_other() {
    let mut manager = FtsCollectionManager::new(test_governor());
    let mut put = |text: &str, geohash: Option<&str>, ordinal: i64| {
        let row = ("a", Some(body(&[("body", text)])), Some(geohash));
        let prepared = stage(&mut manager, &[row], TextStamp::kept(ordinal), true);
        let steps = prepared.steps.len();
        manager.publish_collection_documents(prepared).unwrap();
        (steps, history(&manager))
    };
    assert_eq!(put("alpha", Some("u4pruy"), 10).0, 3);
    assert_eq!(put("alpha", Some("u4pruy"), 20).0, 0);
    let (steps, text_moved) = put("beta", Some("u4pruy"), 30);
    assert_eq!(steps, 2);
    assert!(text_moved.contains(&("_geohash".to_owned(), 10, LIVE)));
    let (steps, point_moved) = put("beta", Some("gbsuv7"), 40);
    assert_eq!(steps, 1);
    assert!(point_moved.contains(&("_geohash".to_owned(), 10, 40)));
    assert!(point_moved.contains(&("_geohash".to_owned(), 40, LIVE)));
    assert!(point_moved.contains(&("body".to_owned(), 30, LIVE)));
    // A row that loses its point ends its geohash text.
    let (steps, point_gone) = put("beta", None, 50);
    assert_eq!(steps, 1);
    assert!(point_gone.contains(&("_geohash".to_owned(), 40, 50)));
    assert!(!point_gone.contains(&("_geohash".to_owned(), 40, LIVE)));
    assert!(hits(&manager, "_geohash", "gbsuv7").is_empty());
    assert_eq!(hits(&manager, "body", "beta"), ["a"]);
}

#[test]
fn later_rows_of_a_statement_compare_with_the_text_staged_before_them() {
    let text = |text: &str| Some(body(&[("body", text)]));
    let mut manager = FtsCollectionManager::new(test_governor());
    write(&mut manager, "a", &[("body", "alpha")], TextStamp::kept(10));

    // Away and back: the last row differs from the text staged before it.
    let statement = [("a", text("beta"), None), ("a", text("alpha"), None)];
    let prepared = stage(&mut manager, &statement, TextStamp::kept(20), false);
    manager.publish_collection_documents(prepared).unwrap();
    assert_eq!(hits(&manager, "", "alpha"), ["a"]);
    assert!(hits(&manager, "", "beta").is_empty());

    // A delete and an insert of the same text indexes the text again.
    let statement = [("a", None, None), ("a", text("alpha"), None)];
    let prepared = stage(&mut manager, &statement, TextStamp::kept(30), false);
    assert!(!prepared.steps.is_empty());
    manager.publish_collection_documents(prepared).unwrap();
    assert_eq!(hits(&manager, "", "alpha"), ["a"]);

    // A repeated row stages its text once.
    let statement = [
        ("a", text("gamma"), None),
        ("a", text("gamma"), None),
        ("b", text("gamma"), None),
        ("b", text("gamma"), None),
    ];
    let prepared = stage(&mut manager, &statement, TextStamp::kept(40), false);
    assert_eq!(prepared.steps.len(), 4);
    manager.publish_collection_documents(prepared).unwrap();
    assert_eq!(hits(&manager, "", "gamma"), ["a", "b"]);
}

#[test]
fn a_changed_analyzer_rewrites_text_it_reads_differently() {
    let mut manager = FtsCollectionManager::new(test_governor());
    let pairs = [("body", "Datenbanken")];
    write(&mut manager, "a", &pairs, TextStamp::kept(10));
    manager.set_collection_analyzer("docs", "german").unwrap();
    write(&mut manager, "a", &pairs, TextStamp::kept(20));
    assert!(history(&manager).contains(&("body".to_owned(), 10, 20)));
    let strict = TextSearchParams {
        fuzzy: false,
        ..TextSearchParams::default()
    };
    let found = manager.search("docs", "body", "Datenbank", 10, &strict);
    assert_eq!(found.unwrap().len(), 1);

    // The same text under the same analyzer changes nothing.
    write(&mut manager, "a", &pairs, TextStamp::kept(30));
    assert!(history(&manager).contains(&("body".to_owned(), 20, LIVE)));
}

/// The fuzzy default picks how a query reads the postings. It changes no posting.
#[test]
fn a_changed_fuzzy_default_applies_to_text_no_write_replaced() {
    let mut manager = FtsCollectionManager::new(test_governor());
    let pairs = [("body", "database")];
    write(&mut manager, "a", &pairs, TextStamp::kept(10));
    for (ordinal, fuzzy) in [(20, true), (30, false)] {
        manager.set_collection_fuzzy("docs", fuzzy).unwrap();
        write(&mut manager, "a", &pairs, TextStamp::kept(ordinal));
        assert_eq!(hits(&manager, "", "databse").len(), usize::from(fuzzy));
        assert_eq!(hits(&manager, "", "database"), ["a"]);
    }
    let start = rows(&[("", 10, LIVE), ("body", 10, LIVE)]);
    assert_eq!(history(&manager), start);
}

#[test]
fn a_rebuild_under_a_new_declaration_indexes_every_row_again() {
    let mut manager = FtsCollectionManager::new(test_governor());
    let pairs = [("body", "alpha"), ("title", "gamma")];
    write(&mut manager, "a", &pairs, TextStamp::transient(10));
    let declaration = |fields: &[&str], per_field| SearchDeclaration {
        name: "fts_docs".into(),
        fields: fields.iter().map(|&field| field.to_owned()).collect(),
        analyzer: "standard".into(),
        fuzzy: false,
        per_field,
    };
    for (declared, whole, body_hits) in [
        (Some(declaration(&["body"], true)), 0, 1),
        (Some(declaration(&["title", "body"], false)), 1, 0),
        (None, 1, 1),
    ] {
        let record = manager.next_declaration_record("docs", &declared).unwrap();
        let mut candidate = manager.begin_replacement("docs", record).unwrap();
        let surrogate = manager.reserve_surrogate("docs", "a").unwrap();
        candidate
            .index_document_fields("a", surrogate, &fields(&pairs))
            .unwrap();
        manager.publish_replacement(candidate).unwrap();
        for ordinal in [20, 21] {
            assert_eq!(hits(&manager, "", "gamma").len(), whole, "{declared:?}");
            assert_eq!(hits(&manager, "", "alpha").len(), 1, "{declared:?}");
            assert_eq!(hits(&manager, "body", "alpha").len(), body_hits);
            write(&mut manager, "a", &pairs, TextStamp::transient(ordinal));
        }
    }
}

#[test]
fn a_purge_after_skipped_writes_leaves_no_text_and_no_history() {
    let governor = test_governor();
    let mut manager = FtsCollectionManager::new(Arc::clone(&governor));
    write(&mut manager, "b", &[("body", "alpha")], TextStamp::kept(5));
    let neighbor = (allocated(&governor), history(&manager));
    for (ordinal, text) in [(10, "alpha"), (20, "alpha"), (30, "beta"), (40, "beta")] {
        write(
            &mut manager,
            "a",
            &[("body", text)],
            TextStamp::kept(ordinal),
        );
    }
    assert!(history(&manager).contains(&("body".to_owned(), 10, 30)));
    let prepared = manager.purge_document("docs", "a").unwrap();
    manager.publish_collection_documents(prepared).unwrap();
    assert_eq!(history(&manager), neighbor.1);
    assert_eq!(allocated(&governor), neighbor.0);
    assert!(hits(&manager, "", "beta").is_empty());
    assert_eq!(hits(&manager, "", "alpha"), ["b"]);
    assert!(manager.lookup_surrogate("a").is_none());
}

#[test]
fn a_skipped_write_moves_no_release_of_an_ended_version() {
    for keep_history in [true, false] {
        let governor = test_governor();
        let mut manager = FtsCollectionManager::new(Arc::clone(&governor));
        let stamp = |ordinal| TextStamp::new(ordinal, keep_history);
        write(&mut manager, "a", &[("body", "alpha")], stamp(10));
        write(&mut manager, "a", &[("body", "beta")], stamp(20));
        let held = allocated(&governor);
        write(&mut manager, "a", &[("body", "beta")], stamp(30));
        assert_eq!(allocated(&governor), held);
        let horizon_of = |_: &str| keep_history.then_some(19);
        assert_eq!(manager.purge_versions_below(&horizon_of, 19).unwrap(), 0);
        assert!(history(&manager).contains(&("body".to_owned(), 10, 20)));
        let horizon_of = |_: &str| keep_history.then_some(20);
        assert_eq!(manager.purge_versions_below(&horizon_of, 20).unwrap(), 2);
        assert!(allocated(&governor) < held);
        assert_eq!(hits(&manager, "", "beta"), ["a"]);
    }
}

#[test]
fn an_unversioned_write_of_equal_text_keeps_the_start_of_the_live_version() {
    let mut manager = FtsCollectionManager::new(test_governor());
    let pairs = [("body", "alpha")];
    write(&mut manager, "a", &pairs, TextStamp::kept(10));
    manager.clear_dirty_after_restore();
    manager
        .index_document_fields("docs", "a", &fields(&pairs))
        .unwrap();
    assert!(!manager.is_dirty());
    assert_eq!(
        history(&manager),
        rows(&[("", 10, LIVE), ("body", 10, LIVE)])
    );
    manager
        .index_document_fields_at("docs", "a", &fields(&pairs), TextStamp::transient(20))
        .unwrap();
    assert!(!manager.is_dirty());
    manager
        .index_document_fields("docs", "a", &fields(&[("body", "beta")]))
        .unwrap();
    assert!(manager.is_dirty());
    assert_eq!(hits(&manager, "", "beta"), ["a"]);
}

/// The lease takes a statement's rows before its steps apply. A failed step
/// leaves the lease ahead of the postings, so no write trusts it.
#[test]
fn a_stale_collection_writes_its_text_again() {
    let mut manager = FtsCollectionManager::new(test_governor());
    write(&mut manager, "a", &[("body", "alpha")], TextStamp::kept(10));
    let row = ("a", Some(body(&[("body", "beta")])), None);
    let prepared = stage(&mut manager, &[row], TextStamp::kept(20), false);
    let whole = super::index_key("docs", "");
    let index = manager.indices.remove(&whole).unwrap();
    assert!(manager.publish_collection_documents(prepared).is_err());
    manager.indices.insert(whole, index);
    let prepared = manager.prepare_collection_documents(
        "docs",
        &[("a", Some(body(&[("body", "beta")])))],
        TextStamp::kept(30),
    );
    assert!(prepared.is_err(), "a stale collection refuses statements");
    manager
        .index_document_fields("docs", "a", &fields(&[("body", "beta")]))
        .unwrap();
    manager.stale.clear();
    assert_eq!(hits(&manager, "", "beta"), ["a"]);
    assert!(hits(&manager, "", "alpha").is_empty());
}

#[test]
fn a_suspended_collection_stays_suspended_and_marks_the_checkpoint() {
    let governor = Arc::new(
        MemoryGovernor::new(GovernorConfig {
            global_ceiling: 1024 * 1024,
            engine_limits: EngineLimits::uniform(16 * 1024),
        })
        .unwrap(),
    );
    let mut manager = FtsCollectionManager::new(governor);
    let pairs = [("body", "alpha")];
    write(&mut manager, "a", &pairs, TextStamp::kept(10));
    manager.suspend_collection("docs", "test budget").unwrap();
    let row = [("a", Some(body(&pairs)))];
    let (prepared, outbound) = manager
        .prepare_collection_documents_degradable("docs", &row, TextStamp::kept(20))
        .unwrap();
    assert!(matches!(prepared, TextPreparation::Suspend { .. }));
    assert!(prepared.changes_checkpoint());
    assert_eq!(outbound[0].1, [("body".to_owned(), "alpha".to_owned())]);
}

#[test]
fn a_collection_the_commit_clears_takes_no_text_for_its_own() {
    let mut manager = FtsCollectionManager::new(test_governor());
    let pairs = [("body", "alpha")];
    write(&mut manager, "a", &pairs, TextStamp::transient(10));
    manager.begin_clear("docs");
    let row = ("a", Some(body(&pairs)), None);
    let prepared = stage(&mut manager, &[row], TextStamp::transient(20), false);
    assert_eq!(prepared.steps.len(), 2);
    let stamp = TextStamp::transient(20);
    manager.end_collection_text("docs", stamp).unwrap();
    manager.end_clear("docs");
    manager.publish_collection_documents(prepared).unwrap();
    assert_eq!(hits(&manager, "", "alpha"), ["a"]);
}
