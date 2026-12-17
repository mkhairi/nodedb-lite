// SPDX-License-Identifier: Apache-2.0

//! What a live lease records of each document's text: its bytes and its fingerprint.
//!
//! A write whose tokens have the recorded fingerprint leaves the index as it
//! is. The check reads no posting, so its cost does not grow with the index.

use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::sync::LazyLock;

use nodedb_fts::backend::FtsBackend;
use nodedb_types::Surrogate;

use super::RetainedIndex;
use super::cost::with_ended_row;
use crate::engine::fts::manager::registry::fts_err;
use crate::engine::fts::{FtsIndexKey, LiteFtsIndex};
use crate::error::LiteError;

/// The hash keys of this process. Nothing stores a fingerprint, so none outlives them.
static KEYS: LazyLock<[RandomState; 2]> =
    LazyLock::new(|| [RandomState::new(), RandomState::new()]);

/// A 128-bit fingerprint of the analyzed text one document holds in one index.
///
/// It is the sum of one hash per distinct term over the term, its frequency
/// and its positions. A sum does not depend on the order of its terms, so a
/// pass over the postings gives the value the tokens of the text give.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::engine::fts::manager) struct TextFingerprint([u64; 2]);

impl TextFingerprint {
    pub(super) fn add(&mut self, term: &str, freq: u32, positions: &[u32]) {
        for (sum, keys) in self.0.iter_mut().zip(KEYS.iter()) {
            *sum = sum.wrapping_add(keys.hash_one((term, freq, positions)));
        }
    }
}

/// The text one document holds in one index. The default row holds no text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::engine::fts::manager) struct RowText {
    /// Estimated live bytes of the postings and the row metadata.
    pub(super) bytes: usize,
    pub(super) fingerprint: TextFingerprint,
}

impl RowText {
    /// Bytes the text adds to the history when it ends.
    pub(in crate::engine::fts::manager) fn history_bytes(self) -> usize {
        with_ended_row(self.bytes)
    }
}

/// The positions of each distinct term of `tokens`, as the index stores them.
pub(super) fn term_positions(tokens: &[String]) -> HashMap<&str, Vec<u32>> {
    let mut terms: HashMap<&str, Vec<u32>> = HashMap::with_capacity(tokens.len());
    for (position, token) in tokens.iter().enumerate() {
        terms
            .entry(token.as_str())
            .or_default()
            .push(position as u32);
    }
    terms
}

impl RetainedIndex {
    /// Whether `index`, the index this lease covers, already holds `text`, a
    /// text of `length` tokens, for `surrogate`. A document the lease has no
    /// row for holds none.
    pub(in crate::engine::fts::manager) fn holds_text(
        &self,
        key: &FtsIndexKey,
        index: &LiteFtsIndex,
        surrogate: Surrogate,
        text: RowText,
        length: usize,
    ) -> Result<bool, LiteError> {
        if self.rows.get(&surrogate.0) != Some(&text) {
            return Ok(false);
        }
        let held = index
            .backend()
            .read_doc_length(0, 0, key.scope(), surrogate)
            .map_err(|error| fts_err(key.collection(), error))?;
        Ok(held.is_some_and(|held| held as usize == length))
    }

    /// Bytes the text of `surrogate` adds to the history when it ends. `None`
    /// when the lease has no row for it.
    pub(in crate::engine::fts::manager) fn history_bytes(
        &self,
        surrogate: Surrogate,
    ) -> Option<usize> {
        self.rows.get(&surrogate.0).map(|row| row.history_bytes())
    }
}

#[cfg(test)]
#[path = "retained_row_tests.rs"]
mod tests;
