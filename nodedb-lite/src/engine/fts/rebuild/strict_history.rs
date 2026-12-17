// SPDX-License-Identifier: Apache-2.0

//! Replay strict row intervals into a private text replacement.

use std::collections::HashMap;

use nodedb_types::Surrogate;

use super::{PAGE_BYTES, PAGE_RECORDS};
use crate::engine::fts::{FtsState, manager::CollectionReplacement};
use crate::engine::index_integration::row_text_fields;
use crate::engine::strict::StrictEngine;
use crate::error::LiteError;
use crate::nodedb::lock_ext::LockExt;
use crate::storage::engine::StorageEngine;

pub(super) async fn replay_strict_versions<S: StorageEngine>(
    strict: &StrictEngine<S>,
    fts: &FtsState,
    collection: &str,
    candidate: &mut CollectionReplacement,
) -> Result<(), LiteError> {
    let schema = strict
        .schema(collection)
        .ok_or_else(|| LiteError::BadRequest {
            detail: format!("strict collection '{collection}' has no schema"),
        })?;
    // The end of a version waits for the next version of its row. A version that
    // starts where the last one ended replaces its text, as the update did, so
    // an unchanged text stays one live version. Versions arrive in time order.
    let mut ends: HashMap<u32, i64> = HashMap::new();
    let mut cursor = None;
    loop {
        let page = strict
            .text_versions_page(collection, cursor.as_deref(), PAGE_RECORDS, PAGE_BYTES)
            .await?;
        let Some(last_key) = page.last_key else {
            for (surrogate, end) in ends {
                candidate.remove_version(Surrogate(surrogate), end)?;
            }
            return Ok(());
        };
        for version in page.versions {
            // One commit wrote and removed this version, so no cut reads it.
            if version.system_to == version.system_from {
                continue;
            }
            let id = strict.storage_id_for_row(collection, &version.values)?;
            let surrogate = fts
                .manager
                .lock_or_recover()
                .reserve_surrogate(collection, &id)?;
            if let Some(end) = ends.remove(&surrogate.0)
                && end != version.system_from
            {
                candidate.remove_version(surrogate, end)?;
            }
            candidate.index_version(
                surrogate,
                &row_text_fields(&schema.columns, &version.values),
                version.system_from,
            )?;
            if version.system_to != i64::MAX {
                ends.insert(surrogate.0, version.system_to);
            }
        }
        cursor = Some(last_key);
    }
}
