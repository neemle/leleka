//! Host half of Original `MtpDrafter::load` (core/mtp.cpp:143-205) and the file
//! reads of `bind` (:380-415): the `tools/mtp_rt.py` runtime directory.
//!
//! Directory layout (engine/strata/tools/mtp_rt.py): `dense.txt` one line per
//! tensor `name kind rows cols offset bytes` (kind q8_0|bf16|f32), `dense.bin`
//! every indexed tensor 256-aligned, `experts.bin` 512 routed expert blobs,
//! optional `draft_vocab.bin` int32 token ids.
//!
//! This file owns bytes and arithmetic only: no CUDA object, no device pointer,
//! no readiness claim. Device placement is `original_mtp_loader`.
//!
//! Literal Original behaviour kept: the `getline` index loop (empty lines are
//! skipped, a short line is "malformed"); the first-match `f32/bf16/q8` lookup
//! by kind; the whole-file `dense.bin` read; the `experts.bin` chunk loop that
//! reads exactly `n_expert * BLOB` bytes and ignores trailing bytes; the nine
//! required q8_0 names checked only after both banks; `draft_vocab.bin` is
//! silently ignored when absent, shorter than 4 bytes or not a multiple of 4.
//!
//! Deliberate fail-closed differences (Original trusts the offline tool): the
//! index is bounded (64 KiB, 128 tensors) and ASCII; every extent must be
//! inside `dense.bin` with exact `rows * row_bytes` byte counts; duplicate names
//! and unknown kinds are refused; regular non-symlink files only; dense values
//! and expert scale halves must be finite; draft-vocab ids must lie inside the
//! vocabulary (the device gather would otherwise read out of bounds).

use crate::original_mtp_draft_vocab as dv;
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

pub(crate) const INDEX_LIMIT: u64 = 64 * 1024;
pub(crate) const MAX_TENSORS: usize = 128;
/// Bound for the whole-file `dense.bin` read. The shipped file is ~111 MiB.
pub(crate) const DENSE_LIMIT: u64 = 1 << 30;
pub(crate) const DRAFT_VOCAB_MAX_IDS: u64 = 262_144;
/// Scale halves of one expert blob start here (mtp_rt.py `blob_of`: codes then
/// f16 scales); the first 1,228,800 bytes are Q2_0 gate/up codes.
pub(crate) const EXPERT_SCALE_OFFSET: u64 = 1_228_800;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RtError {
    CannotOpenIndex { directory: String },
    IndexTooLarge,
    IndexNotAscii,
    MalformedLine(String),
    TooManyTensors,
    InvalidName(String),
    DuplicateTensor(String),
    UnknownKind(String),
    Geometry(String),
    OutOfRange(String),
    NonFinite(String),
    CannotReadDense,
    DenseTooLarge,
    CannotOpenExperts,
    ExpertsTruncated,
    ExpertSizeOverflow,
    MissingRequired(&'static str),
    DraftVocabTooLarge,
    DraftVocabOutOfRange,
    /// `LELEKA_DRAFT_VOCAB` named a file that is not an accepted subset (text already says which and why).
    DraftVocabSelection(String),
    Host,
}
type RtResult<T> = std::result::Result<T, RtError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginalMtpTensorKind {
    F32,
    Bf16,
    Q8_0,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorEntry {
    pub name: String,
    pub kind: OriginalMtpTensorKind,
    pub rows: u64,
    pub columns: u64,
    pub offset: u64,
    pub bytes: u64,
}

/// Parsed `dense.txt`; extents are not yet checked against `dense.bin`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DenseIndex {
    tensors: Vec<TensorEntry>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum StreamError<E> {
    Rt(RtError),
    Sink(E),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DraftVocab {
    /// Missing, unreadable, shorter than one id or not a multiple of 4 bytes.
    Absent,
    Subset(Vec<i32>),
}

#[cfg(test)]
pub(crate) mod fixtures {
    //! Synthetic RT directories. Names, kinds and 256-byte placement follow
    //! tools/mtp_rt.py and control-plane/src/mtp_pack.rs (REQUIRED/OPTIONAL);
    //! dimensions are scaled down so tests stay small.
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// (name, kind, rows, columns) with the real names and tiny shapes.
    pub(crate) const TENSORS: &[(&str, &str, u64, u64)] = &[
        ("fc_embedding.weight", "q8_0", 2, 64),
        ("fc_hidden.weight", "q8_0", 2, 64),
        ("self_attn.q_proj.weight", "q8_0", 3, 32),
        ("self_attn.k_proj.weight", "q8_0", 1, 32),
        ("self_attn.v_proj.weight", "q8_0", 1, 32),
        ("self_attn.o_proj.weight", "q8_0", 2, 96),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", 1, 64),
        ("mlp.shared_expert.up_proj.weight", "q8_0", 1, 64),
        ("mlp.shared_expert.down_proj.weight", "q8_0", 2, 32),
        (
            "attn_hyper_connection.block_inject_weight.weight",
            "bf16",
            4,
            8,
        ),
        ("mlp.gate.weight", "bf16", 5, 8),
        ("attn_hyper_connection.hc_norm.weight", "f32", 1, 16),
        ("self_attn.k_norm.weight", "f32", 1, 8),
    ];

    pub(crate) struct TempDir(pub PathBuf);
    impl TempDir {
        pub(crate) fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "leleka-mtp-rt-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) fn tensor_bytes(kind: &str, rows: u64, columns: u64) -> u64 {
        match kind {
            "q8_0" => rows * (columns / 32) * 34,
            "bf16" => rows * columns * 2,
            _ => rows * columns * 4,
        }
    }

    /// Returns `(dense.txt, dense.bin)` with deterministic finite payloads.
    pub(crate) fn dense() -> (String, Vec<u8>) {
        let mut text = String::new();
        let mut blob: Vec<u8> = Vec::new();
        for (index, (name, kind, rows, columns)) in TENSORS.iter().enumerate() {
            blob.resize(blob.len().div_ceil(256) * 256, 0);
            let bytes = tensor_bytes(kind, *rows, *columns);
            text.push_str(&format!(
                "{name} {kind} {rows} {columns} {} {bytes}\n",
                blob.len()
            ));
            let at = blob.len();
            blob.resize(at + bytes as usize, 0);
            for (i, b) in blob[at..].iter_mut().enumerate() {
                *b = (index * 7 + i) as u8;
            }
            // Keep every scale/exponent field finite: clear the top byte bits.
            match *kind {
                "f32" => blob[at..].chunks_exact_mut(4).for_each(|w| w[3] = 0x3f),
                "bf16" => blob[at..].chunks_exact_mut(2).for_each(|w| w[1] = 0x3f),
                _ => blob[at..].chunks_exact_mut(34).for_each(|w| w[1] = 0x3c),
            }
        }
        (text, blob)
    }

    /// `experts` expert blobs of `blob` bytes with finite scale halves.
    pub(crate) fn experts(experts: usize, blob: usize) -> Vec<u8> {
        let mut bytes = vec![0x11u8; experts * blob];
        for e in 0..experts {
            let scales = &mut bytes[e * blob + EXPERT_SCALE_OFFSET as usize..(e + 1) * blob];
            scales.chunks_exact_mut(2).for_each(|h| {
                h[0] = 0x00;
                h[1] = 0x3c;
            });
        }
        bytes
    }

    pub(crate) fn write(dir: &TempDir, name: &str, bytes: &[u8]) {
        fs::write(dir.0.join(name), bytes).unwrap();
    }
}

#[cfg(test)]
mod tests;

mod impl_rterror;
#[allow(unused_imports)]
use impl_rterror::digits;
#[allow(unused_imports)]
use impl_rterror::open_regular;
#[allow(unused_imports)]
use impl_rterror::zeroed;
mod read_index_fn;
#[allow(unused_imports)]
pub(crate) use read_index_fn::read_index;
#[allow(unused_imports)]
pub(crate) use read_index_fn::read_dense;
#[allow(unused_imports)]
pub(crate) use read_index_fn::expert_bank_bytes;
#[allow(unused_imports)]
pub(crate) use read_index_fn::expert_scales_finite;
#[allow(unused_imports)]
pub(crate) use read_index_fn::stream_experts;
#[allow(unused_imports)]
pub(crate) use read_index_fn::draft_vocab_path;
#[allow(unused_imports)]
pub(crate) use read_index_fn::observed_draft_vocab_bytes;
#[allow(unused_imports)]
pub(crate) use read_index_fn::observed_draft_vocab_bytes_with;
#[allow(unused_imports)]
use read_index_fn::observed_default_bytes;
#[allow(unused_imports)]
pub(crate) use read_index_fn::read_draft_vocab;
#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use read_index_fn::read_draft_vocab_with;
#[allow(unused_imports)]
pub(crate) use read_index_fn::read_selected_draft_vocab;
#[allow(unused_imports)]
use read_index_fn::read_default_draft_vocab;
#[allow(unused_imports)]
pub(crate) use read_index_fn::validate_subset;
