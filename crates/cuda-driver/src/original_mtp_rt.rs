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
mod tests;
