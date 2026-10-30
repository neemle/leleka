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

impl RtError {
    /// Original error text where `mtp.cpp` has one, otherwise an `mtp:` text in
    /// the same style. Never contains file contents beyond the offending line.
    pub(crate) fn message(&self) -> String {
        match self {
            Self::CannotOpenIndex { directory } => {
                format!("mtp: cannot open {directory}/dense.txt (run tools/mtp_rt.py)")
            }
            Self::MalformedLine(line) => format!("mtp: malformed dense.txt line: {line}"),
            Self::CannotReadDense => "mtp: cannot read dense.bin".into(),
            Self::CannotOpenExperts => "mtp: cannot open experts.bin".into(),
            Self::ExpertsTruncated => "mtp: experts.bin is truncated".into(),
            Self::MissingRequired(name) => format!("mtp: {name} is missing (q8_0)"),
            Self::IndexTooLarge => "mtp: dense.txt exceeds 64 KiB".into(),
            Self::IndexNotAscii => "mtp: dense.txt must be ASCII".into(),
            Self::TooManyTensors => "mtp: dense.txt lists more than 128 tensors".into(),
            Self::InvalidName(name) => format!("mtp: invalid tensor name in dense.txt: {name}"),
            Self::DuplicateTensor(name) => format!("mtp: duplicate tensor in dense.txt: {name}"),
            Self::UnknownKind(name) => format!("mtp: unsupported kind for tensor {name}"),
            Self::Geometry(name) => format!("mtp: inconsistent geometry for tensor {name}"),
            Self::OutOfRange(name) => format!("mtp: tensor {name} extends beyond dense.bin"),
            Self::NonFinite(name) => format!("mtp: non-finite values in {name}"),
            Self::DenseTooLarge => "mtp: dense.bin is too large".into(),
            Self::ExpertSizeOverflow => "mtp: the expert bank size overflows".into(),
            Self::DraftVocabTooLarge => "mtp: draft_vocab.bin is too large".into(),
            Self::DraftVocabOutOfRange => {
                "mtp: draft_vocab.bin holds an id outside the vocabulary".into()
            }
            Self::DraftVocabSelection(text) => format!("mtp: {text}"),
            Self::Host => "mtp: host allocation failed".into(),
        }
    }
}
type RtResult<T> = std::result::Result<T, RtError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginalMtpTensorKind {
    F32,
    Bf16,
    Q8_0,
}
impl OriginalMtpTensorKind {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "f32" => Some(Self::F32),
            "bf16" => Some(Self::Bf16),
            "q8_0" => Some(Self::Q8_0),
            _ => None,
        }
    }
    pub fn index_name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
        }
    }
    /// Bytes of one row of `columns` elements; q8_0 needs whole 32-blocks.
    pub(crate) fn row_bytes(self, columns: u64) -> Option<u64> {
        match self {
            Self::F32 => columns.checked_mul(4),
            Self::Bf16 => columns.checked_mul(2),
            Self::Q8_0 if columns % 32 == 0 => (columns / 32).checked_mul(34),
            Self::Q8_0 => None,
        }
    }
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

fn digits(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

impl DenseIndex {
    /// `std::getline` loop of mtp.cpp:157-166. An empty line is skipped; any
    /// other line must hold six fields (`is >> name kind rows cols off bytes`).
    pub(crate) fn parse(text: &str) -> RtResult<Self> {
        if !text.is_ascii() {
            return Err(RtError::IndexNotAscii);
        }
        let mut tensors: Vec<TensorEntry> = Vec::new();
        for line in text.split('\n') {
            if line.is_empty() {
                continue;
            }
            let malformed = || RtError::MalformedLine(line.chars().take(200).collect());
            let mut fields = line.split_ascii_whitespace();
            let (name, kind, rows, columns, offset, bytes) = (
                fields.next().ok_or_else(malformed)?,
                fields.next().ok_or_else(malformed)?,
                fields.next().ok_or_else(malformed)?,
                fields.next().ok_or_else(malformed)?,
                fields.next().ok_or_else(malformed)?,
                fields.next().ok_or_else(malformed)?,
            );
            // Original ignores trailing tokens; a fixed six-field format
            // leaves no legitimate producer for them.
            if fields.next().is_some() {
                return Err(malformed());
            }
            let numbers = [rows, columns, offset, bytes].map(digits);
            let [Some(rows), Some(columns), Some(offset), Some(bytes)] = numbers else {
                return Err(malformed());
            };
            if tensors.len() >= MAX_TENSORS {
                return Err(RtError::TooManyTensors);
            }
            if name.len() > 180
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._".contains(&b))
            {
                return Err(RtError::InvalidName(name.chars().take(64).collect()));
            }
            if tensors.iter().any(|t| t.name == name) {
                return Err(RtError::DuplicateTensor(name.to_owned()));
            }
            let kind = OriginalMtpTensorKind::parse(kind)
                .ok_or_else(|| RtError::UnknownKind(name.to_owned()))?;
            tensors.push(TensorEntry {
                name: name.to_owned(),
                kind,
                rows,
                columns,
                offset,
                bytes,
            });
        }
        Ok(Self { tensors })
    }

    pub(crate) fn tensors(&self) -> &[TensorEntry] {
        &self.tensors
    }

    /// Extent validation Original omits: shape/byte consistency and containment
    /// in the actual `dense.bin` length. Runs before any device allocation.
    pub(crate) fn validate_extents(&self, dense_bytes: u64) -> RtResult<()> {
        for t in &self.tensors {
            let row = t.kind.row_bytes(t.columns);
            if t.rows == 0
                || t.columns == 0
                || t.rows > i32::MAX as u64
                || t.columns > i32::MAX as u64
                || row.and_then(|row| row.checked_mul(t.rows)) != Some(t.bytes)
            {
                return Err(RtError::Geometry(t.name.clone()));
            }
            if t.offset
                .checked_add(t.bytes)
                .is_none_or(|end| end > dense_bytes)
            {
                return Err(RtError::OutOfRange(t.name.clone()));
            }
        }
        Ok(())
    }

    /// `f32()/bf16()/q8()` of mtp.cpp:131-141: first entry with this name AND
    /// this kind. Names are unique after `parse`, so "first" is the only one.
    pub(crate) fn find(&self, name: &str, kind: OriginalMtpTensorKind) -> Option<&TensorEntry> {
        self.tensors
            .iter()
            .find(|t| t.name == name && t.kind == kind)
    }

    /// The nine-name check of mtp.cpp:204-205, in source order. Callers run it
    /// only after both banks exist, as Original does.
    pub(crate) fn check_required(&self, required: &[&'static str]) -> RtResult<()> {
        for name in required {
            if self.find(name, OriginalMtpTensorKind::Q8_0).is_none() {
                return Err(RtError::MissingRequired(name));
            }
        }
        Ok(())
    }

    /// Slice of one tensor inside a validated `dense.bin` image.
    pub(crate) fn slice<'a>(&self, entry: &TensorEntry, dense: &'a [u8]) -> RtResult<&'a [u8]> {
        let start =
            usize::try_from(entry.offset).map_err(|_| RtError::OutOfRange(entry.name.clone()))?;
        let end = usize::try_from(entry.offset.saturating_add(entry.bytes))
            .map_err(|_| RtError::OutOfRange(entry.name.clone()))?;
        dense
            .get(start..end)
            .ok_or_else(|| RtError::OutOfRange(entry.name.clone()))
    }

    /// Finite admission of every indexed tensor (the runtime pack reader does
    /// the same): bf16/q8 scale exponent not all-ones, f32 finite.
    pub(crate) fn validate_finite(&self, dense: &[u8]) -> RtResult<()> {
        for t in &self.tensors {
            let bytes = self.slice(t, dense)?;
            let finite = match t.kind {
                OriginalMtpTensorKind::Bf16 => bytes
                    .chunks_exact(2)
                    .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 != 0x7f80),
                OriginalMtpTensorKind::F32 => bytes
                    .chunks_exact(4)
                    .all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite()),
                OriginalMtpTensorKind::Q8_0 => bytes
                    .chunks_exact(34)
                    .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00),
            };
            if !finite {
                return Err(RtError::NonFinite(t.name.clone()));
            }
        }
        Ok(())
    }
}

/// An opened regular file. Symlinked or special files are refused so a pack
/// directory cannot redirect a read (control-plane preflight does the same).
fn open_regular(path: &Path) -> Option<File> {
    let link = fs::symlink_metadata(path).ok()?;
    if link.file_type().is_symlink() || !link.is_file() {
        return None;
    }
    // The lstat above and this open are separate steps: on Linux the open itself
    // refuses a symlink swapped in between (O_NOFOLLOW) and cannot block on a
    // FIFO swapped in (O_NONBLOCK; a regular file is unaffected).
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .ok()?
    };
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let file = File::open(path).ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

fn zeroed(bytes: usize) -> RtResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(bytes).map_err(|_| RtError::Host)?;
    v.resize(bytes, 0);
    Ok(v)
}

pub(crate) fn read_index(directory: &Path) -> RtResult<DenseIndex> {
    let open = || RtError::CannotOpenIndex {
        directory: directory.display().to_string(),
    };
    let file = open_regular(&directory.join("dense.txt")).ok_or_else(open)?;
    if file.metadata().map_err(|_| open())?.len() > INDEX_LIMIT {
        return Err(RtError::IndexTooLarge);
    }
    let mut bytes = Vec::new();
    file.take(INDEX_LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| open())?;
    if bytes.len() as u64 > INDEX_LIMIT {
        return Err(RtError::IndexTooLarge);
    }
    DenseIndex::parse(std::str::from_utf8(&bytes).map_err(|_| RtError::IndexNotAscii)?)
}

/// Whole-file read (`read_file` of mtp.cpp:76-91): one allocation of the file
/// length and one read. Length comes from file metadata (64-bit, as the
/// seek/tell pair of the Original) and is bounded by `DENSE_LIMIT`.
pub(crate) fn read_dense(directory: &Path) -> RtResult<Vec<u8>> {
    let file = open_regular(&directory.join("dense.bin")).ok_or(RtError::CannotReadDense)?;
    let length = file.metadata().map_err(|_| RtError::CannotReadDense)?.len();
    if length > DENSE_LIMIT {
        return Err(RtError::DenseTooLarge);
    }
    let mut blob = zeroed(usize::try_from(length).map_err(|_| RtError::DenseTooLarge)?)?;
    let mut file = file;
    file.read_exact(&mut blob)
        .map_err(|_| RtError::CannotReadDense)?;
    Ok(blob)
}

/// `n_expert * BLOB` with checked arithmetic.
pub(crate) fn expert_bank_bytes(n_expert: u64, blob: u64) -> RtResult<u64> {
    n_expert
        .checked_mul(blob)
        .ok_or(RtError::ExpertSizeOverflow)
}

/// The absolute scale-half ranges of experts.bin inside `[offset, offset+len)`
/// must not hold an Inf/NaN f16. Offsets and lengths must be even.
pub(crate) fn expert_scales_finite(offset: u64, chunk: &[u8], blob: u64) -> bool {
    if blob <= EXPERT_SCALE_OFFSET || offset % 2 != 0 || chunk.len() % 2 != 0 || blob % 2 != 0 {
        return false;
    }
    let end = offset + chunk.len() as u64;
    let mut at = offset;
    while at < end {
        let within = at % blob;
        if within < EXPERT_SCALE_OFFSET {
            at += EXPERT_SCALE_OFFSET - within;
            continue;
        }
        let stop = (at - within + blob).min(end);
        let from = (at - offset) as usize;
        let to = (stop - offset) as usize;
        if chunk[from..to]
            .chunks_exact(2)
            .any(|h| u16::from_le_bytes([h[0], h[1]]) & 0x7c00 == 0x7c00)
        {
            return false;
        }
        at = stop;
    }
    true
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum StreamError<E> {
    Rt(RtError),
    Sink(E),
}

/// `experts.bin` chunk loop of mtp.cpp:171-184. Open first, let the caller
/// allocate (`before_read`), then read `bytes` in `chunk_bytes` pieces, each
/// handed to `sink(offset, data)`; trailing file bytes are ignored. The chunk
/// vector is allocated in full even when `bytes` is smaller, as in Original.
pub(crate) fn stream_experts<E>(
    directory: &Path,
    bytes: u64,
    chunk_bytes: usize,
    before_read: impl FnOnce() -> std::result::Result<(), E>,
    mut sink: impl FnMut(u64, &[u8]) -> std::result::Result<(), E>,
) -> std::result::Result<(), StreamError<E>> {
    let mut file = open_regular(&directory.join("experts.bin"))
        .ok_or(StreamError::Rt(RtError::CannotOpenExperts))?;
    before_read().map_err(StreamError::Sink)?;
    if chunk_bytes == 0 {
        return Err(StreamError::Rt(RtError::Host));
    }
    let mut chunk = zeroed(chunk_bytes).map_err(StreamError::Rt)?;
    let mut offset = 0u64;
    while offset < bytes {
        let n = (chunk.len() as u64).min(bytes - offset);
        let piece = &mut chunk[..n as usize];
        file.read_exact(piece)
            .map_err(|_| StreamError::Rt(RtError::ExpertsTruncated))?;
        sink(offset, piece).map_err(StreamError::Sink)?;
        offset += n;
    }
    Ok(())
}

pub(crate) fn draft_vocab_path(directory: &Path) -> PathBuf {
    directory.join("draft_vocab.bin")
}

/// `bind_bytes` probe (mtp.cpp:259-266): `fopen` succeeded -> `ftell` size. Follows `LELEKA_DRAFT_VOCAB` (opt-in, see
/// `original_mtp_draft_vocab`); a refused selection reports no size here and fails in [`read_draft_vocab`].
pub(crate) fn observed_draft_vocab_bytes(directory: &Path) -> Option<u64> {
    observed_draft_vocab_bytes_with(directory, &dv::Setting::from_environment())
}

pub(crate) fn observed_draft_vocab_bytes_with(directory: &Path, setting: &dv::Setting) -> Option<u64> {
    match setting {
        dv::Setting::Default => observed_default_bytes(directory),
        _ => dv::probe_bytes(directory, &dv::select(directory, setting).ok()?),
    }
}

fn observed_default_bytes(directory: &Path) -> Option<u64> {
    Some(
        open_regular(&draft_vocab_path(directory))?
            .metadata()
            .ok()?
            .len(),
    )
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DraftVocab {
    /// Missing, unreadable, shorter than one id or not a multiple of 4 bytes.
    Absent,
    Subset(Vec<i32>),
}

/// `bind` reads `draft_vocab.bin` (mtp.cpp:393-396). Original ignores a file
/// that is unreadable or malformed in size; a valid-size file is a subset.
/// `LELEKA_DRAFT_VOCAB` (opt-in) replaces that file by a checked upstream subset; one log line says which.
pub(crate) fn read_draft_vocab(directory: &Path) -> RtResult<DraftVocab> {
    let selection = dv::select(directory, &dv::Setting::from_environment())?;
    if let Some(line) = dv::describe(&selection) {
        eprintln!("{line}");
    }
    read_selected_draft_vocab(directory, &selection)
}

#[cfg(test)]
pub(crate) fn read_draft_vocab_with(directory: &Path, setting: &dv::Setting) -> RtResult<DraftVocab> {
    read_selected_draft_vocab(directory, &dv::select(directory, setting)?)
}

pub(crate) fn read_selected_draft_vocab(directory: &Path, selection: &dv::Selection) -> RtResult<DraftVocab> {
    if let Some(subset) = dv::subset(selection) {
        return Ok(subset);
    }
    read_default_draft_vocab(directory)
}

fn read_default_draft_vocab(directory: &Path) -> RtResult<DraftVocab> {
    let Some(mut file) = open_regular(&draft_vocab_path(directory)) else {
        return Ok(DraftVocab::Absent);
    };
    let Ok(length) = file.metadata().map(|m| m.len()) else {
        return Ok(DraftVocab::Absent);
    };
    if length < 4 || length % 4 != 0 {
        return Ok(DraftVocab::Absent);
    }
    if length / 4 > DRAFT_VOCAB_MAX_IDS {
        return Err(RtError::DraftVocabTooLarge);
    }
    let mut raw = zeroed(length as usize)?;
    if file.read_exact(&mut raw).is_err() {
        return Ok(DraftVocab::Absent);
    }
    Ok(DraftVocab::Subset(dv::ids_of(&raw)))
}

/// Every id must name a vocabulary row before the device gather reads it.
pub(crate) fn validate_subset(ids: &[i32], vocabulary: usize) -> RtResult<()> {
    if ids.is_empty()
        || vocabulary == 0
        || ids.iter().any(|&id| id < 0 || id as usize >= vocabulary)
    {
        return Err(RtError::DraftVocabOutOfRange);
    }
    Ok(())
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
mod tests {
    use super::fixtures::*;
    use super::*;

    const REQUIRED: &[&str] = &[
        "fc_embedding.weight",
        "fc_hidden.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
    ];

    #[test]
    fn parses_getline_loop_and_skips_empty_lines() {
        let (text, blob) = dense();
        let index = DenseIndex::parse(&format!("\n{text}\n\n")).unwrap();
        assert_eq!(index.tensors().len(), TENSORS.len());
        index.validate_extents(blob.len() as u64).unwrap();
        index.check_required(REQUIRED).unwrap();
        let q = index
            .find("self_attn.q_proj.weight", OriginalMtpTensorKind::Q8_0)
            .unwrap();
        assert_eq!((q.rows, q.columns, q.bytes), (3, 32, 102));
        assert_eq!(q.offset % 256, 0);
        // kind-specific lookup: a bf16 tensor is not a q8 one.
        assert!(
            index
                .find("mlp.gate.weight", OriginalMtpTensorKind::Q8_0)
                .is_none()
        );
        assert!(
            index
                .find("mlp.gate.weight", OriginalMtpTensorKind::Bf16)
                .is_some()
        );
        // CRLF and a missing final newline parse like std::getline + >>.
        let crlf = text.replace('\n', "\r\n");
        assert_eq!(
            DenseIndex::parse(&crlf).unwrap().tensors().len(),
            TENSORS.len()
        );
        assert_eq!(
            DenseIndex::parse(text.trim_end()).unwrap().tensors().len(),
            TENSORS.len()
        );
        assert_eq!(DenseIndex::parse("").unwrap().tensors().len(), 0);
    }

    #[test]
    fn malformed_index_lines_carry_the_original_message() {
        let (text, _) = dense();
        for bad in [
            "name q8_0 1 32 0\n".to_owned(),          // five fields
            "name q8_0 1 32 0 34 extra\n".to_owned(), // seven fields
            "name q8_0 x 32 0 34\n".to_owned(),
            "name q8_0 -1 32 0 34\n".to_owned(),
            "name q8_0 +1 32 0 34\n".to_owned(),
            " \n".to_owned(), // whitespace-only is not "empty"
            format!("{text}tail\n"),
        ] {
            let error = DenseIndex::parse(&bad).unwrap_err();
            assert!(
                matches!(error, RtError::MalformedLine(_)),
                "{bad:?} -> {error:?}"
            );
            assert!(
                error
                    .message()
                    .starts_with("mtp: malformed dense.txt line: ")
            );
        }
        assert_eq!(
            DenseIndex::parse("n é 1 1 0 1\n").unwrap_err(),
            RtError::IndexNotAscii
        );
        assert!(matches!(
            DenseIndex::parse("a.b-c q8_0 1 32 0 34\n"),
            Err(RtError::InvalidName(_))
        ));
        assert!(matches!(
            DenseIndex::parse("a q4 1 32 0 34\n"),
            Err(RtError::UnknownKind(_))
        ));
        assert!(matches!(
            DenseIndex::parse("a f32 1 4 0 16\na bf16 1 4 256 8\n"),
            Err(RtError::DuplicateTensor(_))
        ));
        let many: String = (0..=MAX_TENSORS)
            .map(|i| format!("t{i} f32 1 1 0 4\n"))
            .collect();
        assert_eq!(
            DenseIndex::parse(&many).unwrap_err(),
            RtError::TooManyTensors
        );
    }

    #[test]
    fn extent_validation_is_exact_and_bounded() {
        let (text, blob) = dense();
        let end = blob.len() as u64;
        let index = DenseIndex::parse(&text).unwrap();
        assert!(index.validate_extents(end - 1).is_err());
        index.validate_extents(end + 5).unwrap();
        for edit in [
            (
                "self_attn.q_proj.weight q8_0 3 32",
                "self_attn.q_proj.weight q8_0 3 31",
            ),
            (
                "self_attn.q_proj.weight q8_0 3 32",
                "self_attn.q_proj.weight q8_0 0 32",
            ),
            ("mlp.gate.weight bf16 5 8", "mlp.gate.weight bf16 6 8"),
            ("fc_hidden.weight q8_0 2 64", "fc_hidden.weight q8_0 2 32"),
            (
                "self_attn.k_norm.weight f32 1 8",
                "self_attn.k_norm.weight f32 2 8",
            ),
        ] {
            let broken = DenseIndex::parse(&text.replacen(edit.0, edit.1, 1)).unwrap();
            assert!(
                matches!(broken.validate_extents(end), Err(RtError::Geometry(_))),
                "{edit:?}"
            );
        }
        let beyond = DenseIndex::parse("x f32 1 4 4294967296 16\n").unwrap();
        assert!(matches!(
            beyond.validate_extents(end),
            Err(RtError::OutOfRange(_))
        ));
        let wrap = DenseIndex::parse("x f32 1 4 18446744073709551615 16\n").unwrap();
        assert!(matches!(
            wrap.validate_extents(end),
            Err(RtError::OutOfRange(_))
        ));
        let huge = DenseIndex::parse("x q8_0 4294967296 32 0 1\n").unwrap();
        assert!(matches!(
            huge.validate_extents(u64::MAX),
            Err(RtError::Geometry(_))
        ));
    }

    #[test]
    fn required_names_are_checked_in_source_order_by_kind() {
        let (text, _) = dense();
        for (i, name) in REQUIRED.iter().enumerate() {
            // dropping the line and retyping it as bf16 both make it "missing (q8_0)"
            let dropped: String = text
                .lines()
                .filter(|l| !l.starts_with(&format!("{name} ")))
                .map(|l| format!("{l}\n"))
                .collect();
            let retyped = text.replacen(&format!("{name} q8_0"), &format!("{name} bf16"), 1);
            for broken in [dropped, retyped] {
                let index = DenseIndex::parse(&broken).unwrap();
                let error = index.check_required(REQUIRED).unwrap_err();
                assert_eq!(error, RtError::MissingRequired(REQUIRED[i]));
                assert_eq!(error.message(), format!("mtp: {name} is missing (q8_0)"));
            }
        }
        // two missing: the FIRST in source order is reported.
        let two = DenseIndex::parse(
            &text
                .lines()
                .filter(|l| {
                    !l.starts_with("fc_hidden.weight ") && !l.starts_with("fc_embedding.weight ")
                })
                .map(|l| format!("{l}\n"))
                .collect::<String>(),
        )
        .unwrap();
        assert_eq!(
            two.check_required(REQUIRED).unwrap_err(),
            RtError::MissingRequired(REQUIRED[0])
        );
    }

    #[test]
    fn finite_admission_rejects_each_dtype() {
        let (text, blob) = dense();
        let index = DenseIndex::parse(&text).unwrap();
        index.validate_finite(&blob).unwrap();
        for (name, offset_in_tensor, bytes) in [
            ("fc_embedding.weight", 0usize, [0x00u8, 0x7c]), // q8 f16 scale = inf
            ("mlp.gate.weight", 2, [0x80, 0x7f]),            // bf16 inf
            ("attn_hyper_connection.hc_norm.weight", 4, [0x00, 0x80]), // f32 bytes below
        ] {
            let entry = index.tensors().iter().find(|t| t.name == name).unwrap();
            let mut broken = blob.clone();
            let at = entry.offset as usize + offset_in_tensor;
            if name.starts_with("attn_hyper") {
                broken[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            } else {
                broken[at..at + 2].copy_from_slice(&bytes);
            }
            assert_eq!(
                index.validate_finite(&broken).unwrap_err(),
                RtError::NonFinite(name.to_owned())
            );
        }
        assert!(matches!(
            index.validate_finite(&blob[..blob.len() - 1]),
            Err(RtError::OutOfRange(_))
        ));
    }

    #[test]
    fn index_and_dense_readers_follow_original_file_semantics() {
        let dir = TempDir::new("read");
        let (text, blob) = dense();
        let missing = read_index(&dir.0).unwrap_err();
        assert!(
            missing
                .message()
                .contains("/dense.txt (run tools/mtp_rt.py)")
        );
        write(&dir, "dense.txt", text.as_bytes());
        assert_eq!(read_index(&dir.0).unwrap().tensors().len(), TENSORS.len());
        assert_eq!(
            read_dense(&dir.0).unwrap_err().message(),
            "mtp: cannot read dense.bin"
        );
        write(&dir, "dense.bin", &blob);
        assert_eq!(read_dense(&dir.0).unwrap(), blob);
        write(&dir, "dense.bin", b"");
        assert!(read_dense(&dir.0).unwrap().is_empty()); // n == 0 succeeds like Original
        write(&dir, "dense.txt", &vec![b' '; INDEX_LIMIT as usize + 1]);
        assert_eq!(read_index(&dir.0).unwrap_err(), RtError::IndexTooLarge);
        write(&dir, "dense.txt", "é".as_bytes());
        assert_eq!(read_index(&dir.0).unwrap_err(), RtError::IndexNotAscii);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_and_non_regular_files_are_refused() {
        let dir = TempDir::new("link");
        let (text, blob) = dense();
        write(&dir, "real.bin", &blob);
        std::os::unix::fs::symlink(dir.0.join("real.bin"), dir.0.join("dense.bin")).unwrap();
        assert_eq!(read_dense(&dir.0).unwrap_err(), RtError::CannotReadDense);
        write(&dir, "real.txt", text.as_bytes());
        std::os::unix::fs::symlink(dir.0.join("real.txt"), dir.0.join("dense.txt")).unwrap();
        assert!(matches!(
            read_index(&dir.0),
            Err(RtError::CannotOpenIndex { .. })
        ));
        fs::create_dir(dir.0.join("experts.bin")).unwrap();
        let outcome = stream_experts::<()>(&dir.0, 4, 4, || Ok(()), |_, _| Ok(()));
        assert_eq!(outcome, Err(StreamError::Rt(RtError::CannotOpenExperts)));
    }

    #[test]
    fn expert_stream_matches_the_chunk_plan_and_ignores_trailing_bytes() {
        let dir = TempDir::new("experts");
        let blob = 1_382_400usize;
        let bank = experts(3, blob);
        let mut file = bank.clone();
        file.extend_from_slice(b"trailing bytes Original never reads");
        write(&dir, "experts.bin", &file);
        let total = bank.len() as u64;
        for chunk in [2usize << 20, 1 << 20, 4 << 20] {
            let mut seen = Vec::new();
            let mut stored = vec![0u8; bank.len()];
            let allocated = std::cell::Cell::new(false);
            stream_experts::<()>(
                &dir.0,
                total,
                chunk,
                || {
                    allocated.set(true);
                    Ok(())
                },
                |offset, data| {
                    assert!(allocated.get(), "allocation precedes the first read");
                    seen.push((offset, data.len() as u64));
                    stored[offset as usize..offset as usize + data.len()].copy_from_slice(data);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(stored, bank);
            let expected: Vec<_> = (0..total)
                .step_by(chunk)
                .map(|o| (o, (chunk as u64).min(total - o)))
                .collect();
            assert_eq!(seen, expected);
        }
    }

    #[test]
    fn expert_stream_error_paths_use_original_order_and_text() {
        let dir = TempDir::new("experts-err");
        // open failure happens before the caller may allocate
        let mut ran = false;
        let outcome = stream_experts::<()>(
            &dir.0,
            8,
            8,
            || {
                ran = true;
                Ok(())
            },
            |_, _| Ok(()),
        );
        assert_eq!(outcome, Err(StreamError::Rt(RtError::CannotOpenExperts)));
        assert!(!ran);
        write(&dir, "experts.bin", &[7u8; 20]);
        // allocation failure reported by the callback wins before any read
        let mut reads = 0;
        let outcome = stream_experts(
            &dir.0,
            20,
            8,
            || Err("alloc"),
            |_, _| {
                reads += 1;
                Ok(())
            },
        );
        assert_eq!(outcome, Err(StreamError::Sink("alloc")));
        assert_eq!(reads, 0);
        // truncated: 20 bytes present, 21 requested
        let mut chunks = 0;
        let outcome = stream_experts::<()>(
            &dir.0,
            21,
            8,
            || Ok(()),
            |_, _| {
                chunks += 1;
                Ok(())
            },
        );
        assert_eq!(outcome, Err(StreamError::Rt(RtError::ExpertsTruncated)));
        assert_eq!(chunks, 2); // two complete chunks were delivered before the short read
        assert_eq!(
            RtError::ExpertsTruncated.message(),
            "mtp: experts.bin is truncated"
        );
        // a sink failure stops the loop
        let outcome = stream_experts(
            &dir.0,
            20,
            8,
            || Ok(()),
            |o, _| if o == 8 { Err("h2d") } else { Ok(()) },
        );
        assert_eq!(outcome, Err(StreamError::Sink("h2d")));
        assert!(matches!(
            stream_experts::<()>(&dir.0, 20, 0, || Ok(()), |_, _| Ok(())),
            Err(StreamError::Rt(RtError::Host))
        ));
        assert_eq!(expert_bank_bytes(512, 1_382_400).unwrap(), 707_788_800);
        assert_eq!(
            expert_bank_bytes(u64::MAX, 2),
            Err(RtError::ExpertSizeOverflow)
        );
    }

    #[test]
    fn expert_scale_scan_handles_chunk_boundaries_inside_blobs() {
        let blob = 1_382_400u64;
        let bank = experts(2, blob as usize);
        for chunk in [1_000_000usize, 777_776, 1_382_400, 2_764_800] {
            let mut offset = 0usize;
            while offset < bank.len() {
                let end = (offset + chunk).min(bank.len());
                assert!(expert_scales_finite(
                    offset as u64,
                    &bank[offset..end],
                    blob
                ));
                offset = end;
            }
        }
        // an Inf scale half in the second blob is found from any chunking
        for chunk in [1_000_000usize, 777_776, 2_764_800] {
            let mut broken = bank.clone();
            let at = blob as usize + EXPERT_SCALE_OFFSET as usize + 1000;
            broken[at] = 0x00;
            broken[at + 1] = 0x7c;
            let mut found = false;
            let mut offset = 0usize;
            while offset < broken.len() {
                let end = (offset + chunk).min(broken.len());
                found |= !expert_scales_finite(offset as u64, &broken[offset..end], blob);
                offset = end;
            }
            assert!(found, "chunk {chunk}");
        }
        // an Inf in the Q2 code region is not a scale and is never examined
        let mut codes = bank.clone();
        codes[10] = 0x00;
        codes[11] = 0x7c;
        assert!(expert_scales_finite(0, &codes, blob));
        assert!(!expert_scales_finite(1, &bank[1..3], blob)); // odd offset refused
    }

    #[test]
    fn draft_vocab_follows_the_original_size_filter() {
        let dir = TempDir::new("vocab");
        assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default).unwrap(), DraftVocab::Absent);
        assert_eq!(observed_draft_vocab_bytes_with(&dir.0, &dv::Setting::Default), None);
        for bad in [&b""[..], &b"abc"[..], &b"abcdef"[..]] {
            write(&dir, "draft_vocab.bin", bad);
            assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default).unwrap(), DraftVocab::Absent);
            // the bind_bytes probe still sees the file size (the caller filters)
            assert_eq!(observed_draft_vocab_bytes_with(&dir.0, &dv::Setting::Default), Some(bad.len() as u64));
        }
        let ids = [5i32, 0, 9, 5];
        let raw: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        write(&dir, "draft_vocab.bin", &raw);
        assert_eq!(
            read_draft_vocab_with(&dir.0, &dv::Setting::Default).unwrap(),
            DraftVocab::Subset(ids.to_vec())
        );
        validate_subset(&ids, 10).unwrap();
        assert_eq!(validate_subset(&ids, 9), Err(RtError::DraftVocabOutOfRange));
        assert_eq!(
            validate_subset(&[-1], 10),
            Err(RtError::DraftVocabOutOfRange)
        );
        assert_eq!(validate_subset(&[], 10), Err(RtError::DraftVocabOutOfRange));
        write(
            &dir,
            "draft_vocab.bin",
            &vec![0u8; (DRAFT_VOCAB_MAX_IDS as usize + 1) * 4],
        );
        assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default), Err(RtError::DraftVocabTooLarge));
    }
}
