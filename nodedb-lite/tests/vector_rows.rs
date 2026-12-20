// SPDX-License-Identifier: Apache-2.0
//! `NodeDbLite::vector_rows` returns every durable vector with its exact bits.

use nodedb_client::NodeDb;
use nodedb_lite::{Encryption, NodeDbLite};

/// Eight floats per seed. The first four hold a negative zero, the smallest
/// subnormal, the smallest normal and a value with no exact binary form, so a
/// read that rounds or normalises any of them changes its bits.
fn v(seed: u32) -> Vec<f32> {
    let mut out = vec![-0.0, f32::from_bits(1), f32::MIN_POSITIVE, 0.1];
    out.extend((0..4).map(|i| (seed * 4 + i) as f32 * 1.25 - 3.0));
    out
}

/// Each float as its bit pattern: `-0.0 == 0.0` as floats, never as bits.
fn bits(rows: Vec<(String, Vec<f32>)>) -> Vec<(String, Vec<u32>)> {
    rows.into_iter()
        .map(|(id, vector)| (id, vector.iter().map(|x| x.to_bits()).collect()))
        .collect()
}

/// The rows `(id, seed)` stands for, in the form [`bits`] returns.
fn rows(entries: &[(&str, u32)]) -> Vec<(String, Vec<u32>)> {
    bits(
        entries
            .iter()
            .map(|(id, seed)| ((*id).to_string(), v(*seed)))
            .collect(),
    )
}

#[tokio::test]
async fn vector_rows_are_bit_exact_and_track_delete_across_reopen() {
    // `c1` after `b` is deleted, and the sibling collection `c10`.
    let kept = || rows(&[("a", 1), ("c", 0)]);
    let sibling = || rows(&[("x", 9)]);
    let dir = tempfile::tempdir().unwrap();
    {
        let db = NodeDbLite::open_at_path(dir.path(), Encryption::Plaintext)
            .await
            .unwrap();
        assert!(db.vector_rows("c1").await.unwrap().is_empty());

        for (seed, id) in ["c", "a", "b"].iter().enumerate() {
            db.vector_insert("c1", id, &v(seed as u32), None)
                .await
                .unwrap();
        }
        // A sibling sharing a name prefix with `c1`, and a named field of
        // `c1`: neither belongs to `c1`'s default index.
        db.vector_insert("c10", "x", &v(9), None).await.unwrap();
        db.vector_insert_field("c1", "emb", "y", &v(10), None)
            .await
            .unwrap();

        let all = rows(&[("a", 1), ("b", 2), ("c", 0)]);
        assert_eq!(bits(db.vector_rows("c1").await.unwrap()), all);
        assert_eq!(bits(db.vector_rows("c10").await.unwrap()), sibling());

        db.vector_delete("c1", "b").await.unwrap();
        assert_eq!(bits(db.vector_rows("c1").await.unwrap()), kept());

        db.flush().await.unwrap();
        db.shutdown().await;
    }
    let db = NodeDbLite::open_at_path(dir.path(), Encryption::Plaintext)
        .await
        .unwrap();
    assert_eq!(bits(db.vector_rows("c1").await.unwrap()), kept());
    assert_eq!(bits(db.vector_rows("c10").await.unwrap()), sibling());
}

#[tokio::test]
async fn vector_rows_hold_only_the_replacing_vector_after_a_reinsert() {
    let dir = tempfile::tempdir().unwrap();
    let db = NodeDbLite::open_at_path(dir.path(), Encryption::Plaintext)
        .await
        .unwrap();
    db.vector_insert("c1", "a", &v(1), None).await.unwrap();
    db.vector_insert("c1", "a", &v(5), None).await.unwrap();
    assert_eq!(bits(db.vector_rows("c1").await.unwrap()), rows(&[("a", 5)]));
}
