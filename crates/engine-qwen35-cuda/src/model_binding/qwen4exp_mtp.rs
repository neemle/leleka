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
#[path = "qwen4exp_mtp/backing.rs"]
mod backing;

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
#[path = "qwen4exp_mtp/backing.rs"]
mod backing;

#[cfg(test)]
#[path = "qwen4exp_mtp/tests.rs"]
mod tests;

#[path = "qwen4exp_mtp/pack_identity_fn.rs"]
mod pack_identity_fn;
#[allow(unused_imports)]
use pack_identity_fn::descriptor;
#[allow(unused_imports)]
pub(super) use pack_identity_fn::pack_identity;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::pinned_dense_bytes;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::rt_dense_name;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::rt_dense_roles;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::rt_dense_shape;
#[path = "qwen4exp_mtp/mtp_weight_reads.rs"]
mod mtp_weight_reads;
#[allow(unused_imports)]
use mtp_weight_reads::validate_identity;
#[path = "qwen4exp_mtp/read_expert_rows_fn.rs"]
mod read_expert_rows_fn;
#[allow(unused_imports)]
use read_expert_rows_fn::allocate;
#[allow(unused_imports)]
use read_expert_rows_fn::interleave_q2;
#[allow(unused_imports)]
use read_expert_rows_fn::read_exact_range;
#[allow(unused_imports)]
use read_expert_rows_fn::read_expert_rows;
#[allow(unused_imports)]
use read_expert_rows_fn::row_range;
#[allow(unused_imports)]
use read_expert_rows_fn::validate_numeric;

#[path = "qwen4exp_mtp/mtp_kind_types.rs"]
mod mtp_kind_types;
#[allow(unused_imports)]
use mtp_kind_types::Dense;
#[allow(unused_imports)]
use mtp_kind_types::Descriptor;
#[allow(unused_imports)]
pub(crate) use mtp_kind_types::MtpExpertMatrix;
#[allow(unused_imports)]
pub(crate) use mtp_kind_types::MtpExpertRef;
#[allow(unused_imports)]
pub(crate) use mtp_kind_types::MtpKind;
#[allow(unused_imports)]
pub(crate) use mtp_kind_types::MtpRole;
#[path = "qwen4exp_mtp/descriptors_types.rs"]
mod descriptors_types;
#[allow(unused_imports)]
use descriptors_types::DESCRIPTORS;
#[path = "qwen4exp_mtp/dense_bytes_types.rs"]
mod dense_bytes_types;
#[allow(unused_imports)]
use dense_bytes_types::DENSE_BYTES;
#[allow(unused_imports)]
use dense_bytes_types::EXPERT_BLOB;
#[allow(unused_imports)]
use dense_bytes_types::EXPERT_BYTES;
#[allow(unused_imports)]
use dense_bytes_types::FILE_PINS;
#[allow(unused_imports)]
use dense_bytes_types::INDEX_BYTES;
#[allow(unused_imports)]
use dense_bytes_types::INDEX_LIMIT;
#[allow(unused_imports)]
use dense_bytes_types::MAX_READ;
#[allow(unused_imports)]
use dense_bytes_types::MAX_ROWS;
#[allow(unused_imports)]
use dense_bytes_types::MtpIndex;
#[allow(unused_imports)]
pub(crate) use dense_bytes_types::MtpRows;
#[allow(unused_imports)]
pub(crate) use dense_bytes_types::MtpWeights;
