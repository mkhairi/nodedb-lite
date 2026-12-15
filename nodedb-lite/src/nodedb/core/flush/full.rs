// SPDX-License-Identifier: Apache-2.0

//! `NodeDbLite::flush_full` — a flush that rewrites every derived artifact.

use nodedb_types::error::{NodeDbError, NodeDbResult};

use crate::error::LiteError;
use crate::nodedb::lock_ext::LockExt;
use crate::storage::engine::StorageEngine;

use super::super::types::NodeDbLite;

/// Flush passes `flush_full` runs before it reports the artifacts it could not commit.
const FLUSH_FULL_ATTEMPTS: usize = 3;

impl<S: StorageEngine> NodeDbLite<S> {
    /// [`flush`](Self::flush) for a caller that must not rely on dirty marks,
    /// such as the last flush before a clean-shutdown stamp.
    ///
    /// Every resident vector graph, CSR, R-tree, text index and sparse index
    /// is marked dirty first, so the flush rewrites each of them and its
    /// complete marker, changed or not. A mutation that missed its dirty mark
    /// still reaches disk.
    ///
    /// The exclusive admission is held through all three phases, as
    /// `flush_admitted` holds it, so Phase 3 never yields. `Ok` means every
    /// captured artifact committed. A pass whose epoch fence failed runs again
    /// for what stayed dirty. After `FLUSH_FULL_ATTEMPTS` passes this returns
    /// an error and leaves those artifacts dirty.
    pub async fn flush_full(&self) -> NodeDbResult<()> {
        let _flush_guard = self.flush_lock.lock().await;
        let permit = self.fts_state.admit_exclusive().await?;
        self.mark_all_artifacts_dirty();
        for _ in 0..FLUSH_FULL_ATTEMPTS {
            let Some(mut plan) = self.capture_flush_plan(&permit).await? else {
                return Ok(());
            };
            self.execute_flush_io(&mut plan).await?;
            if self.commit_flush_plan(plan, &permit).await? {
                return Ok(());
            }
        }
        Err(NodeDbError::from(LiteError::Storage {
            detail: format!(
                "flush_full: an artifact changed during each of {FLUSH_FULL_ATTEMPTS} flush \
                 passes under exclusive admission, so it stays dirty; stop the writer that \
                 bypasses admission, then flush again"
            ),
        }))
    }

    /// Mark every derived artifact dirty, whatever its last flush recorded.
    fn mark_all_artifacts_dirty(&self) {
        self.vector_state.mark_all_dirty();
        {
            let csr_map = self.csr.lock_or_recover();
            self.csr_state.lock_or_recover().mark_all_dirty(&csr_map);
        }
        self.spatial.lock_or_recover().mark_all_dirty();
        self.fts_state.manager.lock_or_recover().mark_all_dirty();
        self.sparse_state.manager.lock_or_recover().mark_all_dirty();
    }
}
