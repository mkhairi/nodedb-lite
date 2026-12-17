// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use nodedb_types::{Surrogate, Value};

use super::super::cost::{estimate_row, history_bytes_in, memtable_rows};
use super::super::{FtsIndexKey, RetainedIndex};
use super::RowText;
use crate::engine::fts::manager::{
    FtsCollectionManager, TextStamp, index_key, resident_index, test_governor,
};

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

fn row(text: &str) -> RowText {
    estimate_row(&index_key("docs", ""), &words(text)).unwrap()
}

#[test]
fn tokens_and_the_postings_they_produce_have_one_fingerprint() {
    let key = index_key("docs", "");
    let index = resident_index(test_governor());
    let texts = [
        "alpha",
        "alpha alpha alpha",
        "alpha beta alpha gamma beta alpha",
        "gamma beta alpha",
        "one two three four five six seven eight nine ten one two three",
    ];
    for (n, text) in texts.iter().enumerate() {
        index
            .index_analyzed_document(0, 0, key.scope(), Surrogate(n as u32 + 1), &words(text))
            .unwrap();
    }
    let rows = memtable_rows(&key, &index).unwrap();
    assert_eq!(rows.len(), texts.len());
    for (n, text) in texts.iter().enumerate() {
        assert_eq!(rows[&(n as u32 + 1)], row(text), "{text:?}");
    }
    let lease = RetainedIndex::restored(test_governor(), &key, &index).unwrap();
    for (n, text) in texts.iter().enumerate() {
        let tokens = words(text);
        for (other, _) in texts.iter().enumerate() {
            assert_eq!(
                lease
                    .holds_text(
                        &key,
                        &index,
                        Surrogate(other as u32 + 1),
                        row(text),
                        tokens.len()
                    )
                    .unwrap(),
                n == other,
                "text {n} against document {other}"
            );
        }
    }
}

#[test]
fn a_fingerprint_separates_order_frequency_and_term() {
    let texts = [
        "alpha beta",
        "beta alpha",
        "alpha beta beta",
        "alpha alpha beta",
        "alpha gamma",
        "alphabeta",
        "alpha",
    ];
    for (n, left) in texts.iter().enumerate() {
        for (m, right) in texts.iter().enumerate() {
            let same = row(left).fingerprint == row(right).fingerprint;
            assert_eq!(same, n == m, "{left:?} against {right:?}");
        }
    }
    assert_eq!(row(""), RowText::default());
}

#[test]
fn a_length_that_differs_from_the_tokens_holds_no_text() {
    let key = index_key("docs", "");
    let index = resident_index(test_governor());
    let tokens = words("alpha beta");
    index
        .index_analyzed_document(0, 0, key.scope(), Surrogate(1), &tokens)
        .unwrap();
    let lease = RetainedIndex::restored(test_governor(), &key, &index).unwrap();
    let text = row("alpha beta");
    let holds = |surrogate, length| {
        lease
            .holds_text(&key, &index, Surrogate(surrogate), text, length)
            .unwrap()
    };
    assert!(holds(1, 2));
    assert!(!holds(1, 3));
    assert!(!holds(2, 2));
}

/// The lease prices the history of each held text without a posting read. The
/// postings are the oracle.
#[test]
fn the_lease_prices_an_ended_text_as_its_postings_do() {
    let mut manager = FtsCollectionManager::new(test_governor());
    let fields = |text: String| HashMap::from([("body".to_owned(), Value::String(text))]);
    for n in 0..60usize {
        let text: Vec<String> = (0..=n % 17)
            .map(|word| format!("word{}", word * (n % 5 + 1) % 7))
            .collect();
        let stamp = TextStamp::kept(n as i64 + 1);
        manager
            .index_document_fields_at(
                "docs",
                &format!("d{}", n % 40),
                &fields(text.join(" ")),
                stamp,
            )
            .unwrap();
    }
    let check = |manager: &FtsCollectionManager, key: &FtsIndexKey| {
        let index = &manager.indices[key];
        let lease = &manager.retained[key];
        for surrogate in (1..=40).map(Surrogate) {
            let oracle = history_bytes_in(key, index, surrogate);
            assert!(oracle > 0);
            assert_eq!(lease.history_bytes(surrogate), Some(oracle));
        }
        assert_eq!(lease.history_bytes(Surrogate(41)), None);
        assert_eq!(lease.rows, memtable_rows(key, index).unwrap());
    };
    for field in ["", "body"] {
        let key = index_key("docs", field);
        check(&manager, &key);
        let restored =
            RetainedIndex::restored(Arc::clone(&manager.governor), &key, &manager.indices[&key])
                .unwrap();
        manager.retained.insert(key.clone(), restored);
        check(&manager, &key);
    }
}
