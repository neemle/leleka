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
mod windows_backing;
#[cfg(target_os = "windows")]
use windows_backing as backing;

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

mod pack_vocabulary;
use pack_vocabulary::Dense;
use pack_vocabulary::Descriptor;
pub(crate) use pack_vocabulary::MtpExpertMatrix;
pub(crate) use pack_vocabulary::MtpExpertRef;
pub(crate) use pack_vocabulary::MtpKind;
pub(crate) use pack_vocabulary::MtpRole;
mod tensor_table;
use tensor_table::DESCRIPTORS;
mod pack_pins;
use pack_pins::DENSE_BYTES;
use pack_pins::EXPERT_BLOB;
use pack_pins::EXPERT_BYTES;
use pack_pins::FILE_PINS;
use pack_pins::INDEX_BYTES;
use pack_pins::INDEX_LIMIT;
use pack_pins::MAX_READ;
use pack_pins::MAX_ROWS;
use pack_pins::MtpIndex;
pub(crate) use pack_pins::MtpRows;
pub(crate) use pack_pins::MtpWeights;
