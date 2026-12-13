// SPDX-License-Identifier: Apache-2.0

//! Graph edge writes that apply as one unit: every edge lands, or none does.

mod block;
mod check;
mod delete;
mod gate;
mod handles;
#[cfg(test)]
pub(crate) mod history_fault;
mod insert;
mod labels;
mod pending;
mod publication;
mod remote;
mod stored;

pub(crate) use block::apply_block_passes;
pub(crate) use check::check_edge_count;
pub(crate) use delete::delete_edges;
pub(crate) use gate::{EdgeWriteGates, EdgeWriteGuard};
pub(crate) use handles::EdgeUnitHandles;
pub(crate) use insert::{EdgeInsert, insert_edges};
pub(crate) use labels::write_node_labels;
pub(crate) use remote::{check_remote_edge_key, remote_edge_prior};
pub(crate) use stored::{read_stored_edges, stored_edge_deletes};

#[cfg(test)]
mod prepared_block_tests;
#[cfg(test)]
mod prepared_tests;
