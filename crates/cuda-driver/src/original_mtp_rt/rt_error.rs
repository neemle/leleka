//! Parsing and error text of the MTP runtime pack index: RtError messages in the Original mtp.cpp wording, tensor kind
//! parsing and row sizes, the dense.txt parser with extent, required-name and finiteness checks, regular-file opening.

use super::{DenseIndex, File, MAX_TENSORS, OriginalMtpTensorKind, Path, RtError, RtResult, TensorEntry, fs};

impl RtError {
    /// Original error text where `mtp.cpp` has one, otherwise an `mtp:` text in
    /// the same style. Never contains file contents beyond the offending line.
    pub(crate) fn message(&self) -> String {
        match self {
            Self::CannotOpenIndex { .. }
            | Self::IndexTooLarge
            | Self::IndexNotAscii
            | Self::MalformedLine(_)
            | Self::TooManyTensors
            | Self::InvalidName(_)
            | Self::DuplicateTensor(_)
            | Self::UnknownKind(_) => self.index_message(),
            Self::Geometry(_)
            | Self::OutOfRange(_)
            | Self::NonFinite(_)
            | Self::CannotReadDense
            | Self::DenseTooLarge
            | Self::CannotOpenExperts
            | Self::ExpertsTruncated
            | Self::MissingRequired(_) => self.pack_message(),
            Self::ExpertSizeOverflow
            | Self::DraftVocabTooLarge
            | Self::DraftVocabOutOfRange
            | Self::DraftVocabSelection(_)
            | Self::Host => self.limit_message(),
        }
    }
    /// The errors of `dense.txt` itself (`message` routes only these here).
    fn index_message(&self) -> String {
        match self {
            Self::CannotOpenIndex { directory } => {
                format!("mtp: cannot open {directory}/dense.txt (run tools/mtp_rt.py)")
            }
            Self::MalformedLine(line) => format!("mtp: malformed dense.txt line: {line}"),
            Self::IndexTooLarge => "mtp: dense.txt exceeds 64 KiB".into(),
            Self::IndexNotAscii => "mtp: dense.txt must be ASCII".into(),
            Self::TooManyTensors => "mtp: dense.txt lists more than 128 tensors".into(),
            Self::InvalidName(name) => format!("mtp: invalid tensor name in dense.txt: {name}"),
            Self::DuplicateTensor(name) => format!("mtp: duplicate tensor in dense.txt: {name}"),
            Self::UnknownKind(name) => format!("mtp: unsupported kind for tensor {name}"),
            _ => unreachable!("RtError::message routes only dense.txt errors here"),
        }
    }
    /// The errors of the tensor payloads in `dense.bin` and `experts.bin` (`message` routes only these here).
    fn pack_message(&self) -> String {
        match self {
            Self::CannotReadDense => "mtp: cannot read dense.bin".into(),
            Self::CannotOpenExperts => "mtp: cannot open experts.bin".into(),
            Self::ExpertsTruncated => "mtp: experts.bin is truncated".into(),
            Self::MissingRequired(name) => format!("mtp: {name} is missing (q8_0)"),
            Self::Geometry(name) => format!("mtp: inconsistent geometry for tensor {name}"),
            Self::OutOfRange(name) => format!("mtp: tensor {name} extends beyond dense.bin"),
            Self::NonFinite(name) => format!("mtp: non-finite values in {name}"),
            Self::DenseTooLarge => "mtp: dense.bin is too large".into(),
            _ => unreachable!("RtError::message routes only pack errors here"),
        }
    }
    /// Size, draft-vocabulary and host errors (`message` routes only these here).
    fn limit_message(&self) -> String {
        match self {
            Self::ExpertSizeOverflow => "mtp: the expert bank size overflows".into(),
            Self::DraftVocabTooLarge => "mtp: draft_vocab.bin is too large".into(),
            Self::DraftVocabOutOfRange => "mtp: draft_vocab.bin holds an id outside the vocabulary".into(),
            Self::DraftVocabSelection(text) => format!("mtp: {text}"),
            Self::Host => "mtp: host allocation failed".into(),
            _ => unreachable!("RtError::message routes only limit errors here"),
        }
    }
}
impl OriginalMtpTensorKind {
    pub(super) fn parse(text: &str) -> Option<Self> {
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
            Self::Q8_0 if columns.is_multiple_of(32) => (columns / 32).checked_mul(34),
            Self::Q8_0 => None,
        }
    }
}

pub(super) fn digits(text: &str) -> Option<u64> {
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
            let entry = parse_line(line, &tensors)?;
            tensors.push(entry);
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
            if t.offset.checked_add(t.bytes).is_none_or(|end| end > dense_bytes) {
                return Err(RtError::OutOfRange(t.name.clone()));
            }
        }
        Ok(())
    }

    /// `f32()/bf16()/q8()` of mtp.cpp:131-141: first entry with this name AND
    /// this kind. Names are unique after `parse`, so "first" is the only one.
    pub(crate) fn find(&self, name: &str, kind: OriginalMtpTensorKind) -> Option<&TensorEntry> {
        self.tensors.iter().find(|t| t.name == name && t.kind == kind)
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
        let start = usize::try_from(entry.offset).map_err(|_| RtError::OutOfRange(entry.name.clone()))?;
        let end = usize::try_from(entry.offset.saturating_add(entry.bytes))
            .map_err(|_| RtError::OutOfRange(entry.name.clone()))?;
        dense.get(start..end).ok_or_else(|| RtError::OutOfRange(entry.name.clone()))
    }

    /// Finite admission of every indexed tensor (the runtime pack reader does
    /// the same): bf16/q8 scale exponent not all-ones, f32 finite.
    pub(crate) fn validate_finite(&self, dense: &[u8]) -> RtResult<()> {
        for t in &self.tensors {
            let bytes = self.slice(t, dense)?;
            let finite = match t.kind {
                OriginalMtpTensorKind::Bf16 => {
                    bytes.as_chunks::<2>().0.iter().all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 != 0x7f80)
                }
                OriginalMtpTensorKind::F32 => {
                    bytes.as_chunks::<4>().0.iter().all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite())
                }
                OriginalMtpTensorKind::Q8_0 => {
                    bytes.as_chunks::<34>().0.iter().all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00)
                }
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
pub(super) fn open_regular(path: &Path) -> Option<File> {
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
        fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path).ok()?
    };
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let file = File::open(path).ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

pub(super) fn zeroed(bytes: usize) -> RtResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(bytes).map_err(|_| RtError::Host)?;
    v.resize(bytes, 0);
    Ok(v)
}

fn split_fields(line: &str) -> RtResult<[&str; 6]> {
    let malformed = || RtError::MalformedLine(line.chars().take(200).collect());
    let mut fields = line.split_ascii_whitespace();
    let parsed = [
        fields.next().ok_or_else(malformed)?,
        fields.next().ok_or_else(malformed)?,
        fields.next().ok_or_else(malformed)?,
        fields.next().ok_or_else(malformed)?,
        fields.next().ok_or_else(malformed)?,
        fields.next().ok_or_else(malformed)?,
    ];
    // Original ignores trailing tokens; a fixed six-field format
    // leaves no legitimate producer for them.
    if fields.next().is_some() {
        return Err(malformed());
    }
    Ok(parsed)
}

/// One non-empty `dense.txt` line (`name kind rows cols off bytes`) after the `existing` entries.
fn parse_line(line: &str, existing: &[TensorEntry]) -> RtResult<TensorEntry> {
    let malformed = || RtError::MalformedLine(line.chars().take(200).collect());
    let [name, kind, rows, columns, offset, bytes] = split_fields(line)?;
    let numbers = [rows, columns, offset, bytes].map(digits);
    let [Some(rows), Some(columns), Some(offset), Some(bytes)] = numbers else {
        return Err(malformed());
    };
    if existing.len() >= MAX_TENSORS {
        return Err(RtError::TooManyTensors);
    }
    if name.len() > 180 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._".contains(&b)) {
        return Err(RtError::InvalidName(name.chars().take(64).collect()));
    }
    if existing.iter().any(|t| t.name == name) {
        return Err(RtError::DuplicateTensor(name.to_owned()));
    }
    let kind = OriginalMtpTensorKind::parse(kind).ok_or_else(|| RtError::UnknownKind(name.to_owned()))?;
    Ok(TensorEntry { name: name.to_owned(), kind, rows, columns, offset, bytes })
}
