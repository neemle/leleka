//! Private fixed Qwen MTP pack binding; no draft execution or readiness from metadata.
//! Provenance: raw manifest 1ad281ed87ad9cd42f9c048e9c49172165ea714a600d15f1d80cd0a02db12328,
//! checkpoint de4b8e4d43b917e7706784d8bb445c9af86a3540; offline mtp_rt.py
//! 2d128e3a62f8f4810e1837cf4292d0e8473c80c384c2f2e10e2c9bfc4e94a531.
//! Converted norms contain 1+w already. Optional draft vocabulary remains unused.
#![allow(dead_code)]
use super::{BindingIdentity, InputBindingError, InputResult, ModelBinding};
use std::{fs::File, path::Path};

/// Windows: there is no unlinked-inode copy. The pinned file is opened read-only with a sharing mode that keeps every
/// writer out for as long as the handle lives, its length is checked and its SHA-256 is verified in place; that
/// handle is the owner (the Linux form verifies a private frozen copy instead). `owner_root` is not used.
#[cfg(target_os = "windows")]
mod backing;

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
mod backing;

#[cfg(test)]
mod tests;

mod pack_identity;
use pack_identity::descriptor;
pub(super) use pack_identity::pack_identity;
pub(crate) use pack_identity::pinned_dense_bytes;
pub(crate) use pack_identity::rt_dense_name;
pub(crate) use pack_identity::rt_dense_roles;
pub(crate) use pack_identity::rt_dense_shape;
mod mtp_weight_reads;
#[cfg(test)]
use mtp_weight_reads::validate_identity;
mod read_expert_rows;
#[cfg(test)]
use read_expert_rows::interleave_q2;
use read_expert_rows::read_exact_range;
use read_expert_rows::read_expert_rows;
use read_expert_rows::row_range;
use read_expert_rows::validate_numeric;

mod mtp_kind_types;
use mtp_kind_types::Dense;
use mtp_kind_types::Descriptor;
pub(crate) use mtp_kind_types::MtpExpertMatrix;
pub(crate) use mtp_kind_types::MtpExpertRef;
pub(crate) use mtp_kind_types::MtpKind;
pub(crate) use mtp_kind_types::MtpRole;
mod descriptors_types;
use descriptors_types::DESCRIPTORS;
mod dense_bytes_types;
use dense_bytes_types::DENSE_BYTES;
use dense_bytes_types::EXPERT_BLOB;
use dense_bytes_types::EXPERT_BYTES;
use dense_bytes_types::FILE_PINS;
use dense_bytes_types::INDEX_BYTES;
use dense_bytes_types::INDEX_LIMIT;
use dense_bytes_types::MAX_READ;
use dense_bytes_types::MAX_ROWS;
use dense_bytes_types::MtpIndex;
pub(crate) use dense_bytes_types::MtpRows;
pub(crate) use dense_bytes_types::MtpWeights;
