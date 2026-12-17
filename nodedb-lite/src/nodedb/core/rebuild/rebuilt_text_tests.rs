// SPDX-License-Identifier: Apache-2.0

//! The live text of every kind of collection, against an index rebuilt from its stored rows.
//!
//! The live index skips a write that keeps its text. Its hits, its scores and its
//! history at every past cut must equal those of the rebuild.

use std::collections::{BTreeMap, BTreeSet};

use nodedb_fts::backend::FtsHistoryRead;
use nodedb_types::Surrogate;
use nodedb_types::text_search::TextSearchParams;

use super::unchanged_text_tests::{
    KINDS, Kind, dirty, ids, live_hits, open_mem, row_id, run, seed, sql,
};
use crate::engine::fts::manager::CutScope;
use crate::engine::fts::ordinal_admission::OrdinalAdmission;
use crate::nodedb::LockExt;
use crate::{NodeDbLite, StorageEngine};

/// One block removes row `a` and writes it back with the text it had.
#[tokio::test]
async fn a_block_that_removes_a_row_and_writes_the_same_text_keeps_the_text() {
    for kind in KINDS {
        for removal in ["TRUNCATE t", "DELETE FROM t WHERE id = 'a'"] {
            let context = format!("{kind:?} {removal}");
            let db = open_mem().await;
            seed(&db, kind).await;
            let mut cuts = Vec::new();
            for _ in 0..2 {
                cuts.push(cut_now());
                let mut session = db.session();
                run(&mut session, "BEGIN").await;
                run(&mut session, removal).await;
                run(
                    &mut session,
                    "INSERT INTO t (id, body, title, n) VALUES ('a', 'alpha beta alpha', 'one', 1)",
                )
                .await;
                run(&mut session, "COMMIT").await;
                drop(session);
                for field in ["", "body"] {
                    assert_eq!(ids(&live_hits(&db, field, "alpha")), ["a"], "{context}");
                    let kept = usize::from(!removal.starts_with("TRUNCATE"));
                    assert_eq!(live_hits(&db, field, "gamma").len(), kept, "{context}");
                }
            }
            cuts.push(cut_now());
            compare_with_rebuild(&db, kind, &cuts, &context).await;

            // No collection stays marked as cleared after its block.
            db.flush().await.unwrap();
            sql(&db, "UPDATE t SET body = 'alpha beta alpha' WHERE id = 'a'").await;
            assert!(!dirty(&db), "{context}");
        }
    }
}

/// One block writes a text and removes its row. No cut reads that text.
#[tokio::test]
async fn a_text_one_block_writes_and_removes_leaves_no_version() {
    const WRITE: &str = "INSERT INTO t (id, body, title, n) VALUES ";
    let blocks = [
        vec!["UPDATE t SET body = 'delta' WHERE id = 'a'".to_owned()],
        vec![format!("{WRITE}('c', 'delta', 'two', 1)")],
        vec![
            "DELETE FROM t WHERE id = 'a'".to_owned(),
            format!("{WRITE}('a', 'delta', 'two', 1)"),
        ],
    ];
    for kind in KINDS {
        for (writes, id) in blocks.iter().zip(["a", "c", "a"]) {
            let context = format!("{kind:?} {writes:?}");
            let db = open_mem().await;
            seed(&db, kind).await;
            let before = cut_now();
            let mut session = db.session();
            run(&mut session, "BEGIN").await;
            for write in writes {
                run(&mut session, write).await;
            }
            run(&mut session, &format!("DELETE FROM t WHERE id = '{id}'")).await;
            run(&mut session, "COMMIT").await;
            drop(session);
            assert!(live_hits(&db, "", "delta").is_empty(), "{context}");
            compare_with_rebuild(&db, kind, &[before, cut_now()], &context).await;
        }
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }
}

const WORDS: [&str; 6] = ["alpha", "beta", "gamma", "delta", "kappa", "sigma"];

/// The text each live row holds: its body and its title.
type Rows = BTreeMap<String, (String, String)>;

fn random_text(random: &mut Random, longest: usize) -> String {
    let words: Vec<&str> = (0..random.below(longest) + 1)
        .map(|_| WORDS[random.below(WORDS.len())])
        .collect();
    words.join(" ")
}

fn literal(text: &str) -> String {
    if text.is_empty() {
        return "NULL".to_owned();
    }
    format!("'{text}'")
}

/// One random write over eight ids. About half of the overwrites keep both
/// texts, and a quarter keep one. A row that comes back often has its last
/// texts in `gone`. Some texts are NULL or empty.
fn random_write(random: &mut Random, rows: &mut Rows, gone: &mut Rows) -> String {
    let id = format!("r{}", random.below(8));
    let text = |random: &mut Random, longest| match random.below(8) {
        0 => String::new(),
        _ => random_text(random, longest),
    };
    let Some((body, title)) = rows.get(&id).cloned() else {
        let last = gone.remove(&id).filter(|_| random.below(2) == 0);
        let (body, title) = last.unwrap_or_else(|| (text(random, 6), text(random, 2)));
        rows.insert(id.clone(), (body.clone(), title.clone()));
        let (body, title) = (literal(&body), literal(&title));
        return format!("INSERT INTO t (id, body, title, n) VALUES ('{id}', {body}, {title}, 1)");
    };
    let choice = random.below(8);
    if choice == 0 {
        gone.extend(rows.remove_entry(&id));
        return format!("DELETE FROM t WHERE id = '{id}'");
    }
    let body = if choice <= 2 { text(random, 6) } else { body };
    let title = if choice == 3 { text(random, 2) } else { title };
    rows.insert(id.clone(), (body.clone(), title.clone()));
    let (body, title) = (literal(&body), literal(&title));
    format!("UPDATE t SET body = {body}, title = {title} WHERE id = '{id}'")
}

/// The text rows of every index: `(field, id, from, to)`. A live row ends at `i64::MAX`.
fn text_history<S: StorageEngine>(db: &NodeDbLite<S>) -> BTreeSet<(String, String, i64, i64)> {
    let manager = db.fts_state.manager.lock_or_recover();
    let (indices, id_to_surrogate, _) = manager.checkpoint_data();
    let names: BTreeMap<u32, &String> = id_to_surrogate.iter().map(|(id, s)| (*s, id)).collect();
    let name = |surrogate: Surrogate| names[&surrogate.0].clone();
    let mut rows = BTreeSet::new();
    for (key, index) in indices {
        let mut add = |surrogate, from, to| {
            rows.insert((key.field().to_owned(), name(surrogate), from, to));
        };
        let backend = index.backend();
        backend
            .scan_ended(&mut |row| add(row.surrogate, row.sys_from, row.sys_to))
            .unwrap();
        backend
            .scan_live(&mut |row| add(row.surrogate, row.sys_from, i64::MAX))
            .unwrap();
    }
    rows
}

/// The hits and scores of every word in every index at `cut`.
fn hits_at<S: StorageEngine>(db: &NodeDbLite<S>, cut: i64) -> Vec<BTreeMap<String, u32>> {
    let manager = db.fts_state.manager.lock_or_recover();
    let params = TextSearchParams::default();
    let scope = CutScope {
        params: &params,
        allowed: None,
        at: cut,
    };
    let mut all = Vec::new();
    for field in ["", "body", "title"] {
        for word in WORDS {
            all.push(
                manager
                    .search_at("t", field, word, 100, scope)
                    .unwrap()
                    .into_iter()
                    .map(|hit| (row_id(hit.doc_id), hit.score.to_bits()))
                    .collect(),
            );
        }
    }
    all
}

/// The ids every word must hit in every index when the collection holds `rows`.
fn expected(rows: &Rows) -> Vec<Vec<&str>> {
    let mut all = Vec::new();
    for field in ["", "body", "title"] {
        for word in WORDS {
            all.push(
                rows.iter()
                    .filter(|(_, (body, title))| {
                        let holds = |text: &str| text.split(' ').any(|held| held == word);
                        (field != "title" && holds(body)) || (field != "body" && holds(title))
                    })
                    .map(|(id, _)| id.as_str())
                    .collect(),
            );
        }
    }
    all
}

/// An ordinal between the writes before this call and the writes after it.
fn cut_now() -> i64 {
    crate::runtime::next_system_ordinal(OrdinalAdmission::for_tests())
}

/// Require the hits, the scores and the history of the live text to equal those of
/// a rebuild from the stored rows, at each of `cuts` the rows still hold.
async fn compare_with_rebuild<S: StorageEngine>(
    db: &NodeDbLite<S>,
    kind: Kind,
    cuts: &[i64],
    context: &str,
) {
    let cuts = match kind.keeps_versions() {
        true => cuts,
        false => &cuts[cuts.len() - 1..],
    };
    let live: Vec<_> = cuts.iter().map(|cut| hits_at(db, *cut)).collect();
    let history = text_history(db);

    db.rebuild_text_indices().await.unwrap();
    db.rebuild_authoritative_text_indices().await.unwrap();

    if kind.keeps_versions() {
        assert_eq!(text_history(db), history, "{context}");
    }
    for (cut, live) in cuts.iter().zip(&live) {
        assert_eq!(&hits_at(db, *cut), live, "{context} cut {cut}");
    }
}

#[tokio::test]
async fn a_random_sequence_gives_the_text_a_rebuild_gives() {
    for kind in KINDS {
        for seed in [11, 4242] {
            let mut random = Random(seed);
            let db = open_mem().await;
            sql(&db, kind.ddl()).await;
            let (mut rows, mut gone) = (Rows::new(), Rows::new());
            let mut states: Vec<(i64, Rows)> = Vec::new();
            // The second round writes over the index the first rebuild gave.
            for round in 0..2 {
                for _ in 0..60 {
                    let mut session = db.session();
                    if random.below(4) == 0 {
                        run(&mut session, "BEGIN").await;
                        if random.below(4) == 0 {
                            run(&mut session, "TRUNCATE t").await;
                            gone.append(&mut rows);
                        }
                        for _ in 0..random.below(4) + 1 {
                            let write = random_write(&mut random, &mut rows, &mut gone);
                            run(&mut session, &write).await;
                        }
                        run(&mut session, "COMMIT").await;
                    } else {
                        let write = random_write(&mut random, &mut rows, &mut gone);
                        run(&mut session, &write).await;
                    }
                    states.push((cut_now(), rows.clone()));
                }
                let context = format!("{kind:?} seed {seed} round {round}");
                let first = if kind.keeps_versions() {
                    0
                } else {
                    states.len() - 1
                };
                for (cut, rows) in &states[first..] {
                    let hits = hits_at(&db, *cut);
                    let found: Vec<Vec<&str>> = hits.iter().map(ids).collect();
                    assert_eq!(found, expected(rows), "{context} cut {cut}");
                }
                let cuts: Vec<i64> = states.iter().map(|(cut, _)| *cut).collect();
                compare_with_rebuild(&db, kind, &cuts, &context).await;
            }
        }
    }
}
