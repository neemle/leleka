//! Renaming the two PLE partition names of an existing KAR archive, in place, and back.
//!
//! The pinned archive on the model volume still carries the partition names the conversion that produced it wrote
//! ([`PLE_PART_NAMES_LEGACY`]), while the reader asks for [`PLE_PART_NAMES`]. Repacking or copying a 55 GB archive is
//! not an option on a host whose disk must not receive bulk writes and must never hold the model twice, so this
//! rewrites the name bytes where they lie and recomputes what covers them.
//!
//! **What covers a name byte.** Exactly two fields of the archive do, both in the header:
//!
//! * `header[160..192]` — SHA-256 over the whole name table followed by the whole directory
//!   (`inspect_file::check_directory_digest`), so every name byte of every record is in it;
//! * `header[192..196]` — CRC-32 over `header[..192]` (`inspect_file::check_identity`), which contains that digest.
//!
//! Nothing else does: the per-record CRC-32 (`record[108]`) covers that record's payload section only, the per-record
//! digest (`record[128..160]`) is the digest of the tensor's source bytes, `header[128..160]` is the digest of the
//! virtual source, and the format has no trailer. So a rename writes 44 + 44 name bytes and 36 header bytes, and the
//! payload CRCs and every record digest stay exactly as they were.
//!
//! **What lives outside the file and changes with it.** The whole-archive SHA-256 the engine pins
//! (`KarPleProfileSpec::archive_sha256`) and the digest of the serve extents ([`crate::kar::digest_extents_with`],
//! whose first extent is the metadata `[0, payload_offset)` that holds the names). [`digests`] predicts both in one
//! pass over the file, so the pins can be committed before the file is touched.
//!
//! **Interrupted writes.** `apply` writes the name spans first and the header tail last, so an interruption leaves
//! either the old archive or the new names with a header that does not cover them. [`plan`] names that state
//! ([`ArchiveState::TornHeader`]) and the plan it produces finishes the rename; the opposite direction restores the
//! original bytes. A span interrupted in the middle ([`ArchiveState::TornName`]) is finished the same way when the
//! other span is intact, because the intact one says which partition the torn one was.

use super::{
    Extent, KarInspection, PLE_PART_NAMES, crc32, extents_digest_state, u16_at, u32_at, u64_at,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
};

/// The two partitions as the pinned archive carries them today: the same records, the same byte length as
/// [`PLE_PART_NAMES`], the tag between `#` and `-part-` spelled the way that conversion spelled it.
pub const PLE_PART_NAMES_LEGACY: [&str; 2] = [
    "per_layer_token_embd.weight#strata-part-001-of-002",
    "per_layer_token_embd.weight#strata-part-002-of-002",
];

const HEADER_BYTES: usize = 256;
const RECORD_BYTES: usize = 192;
/// The same bounded limits `inspect` puts on the metadata it is about to read. They are re-checked here because the
/// recovery path cannot run `inspect` before it writes.
const MAX_TENSORS: u32 = 100_000;
const MAX_NAMES: u64 = 64 * 1024 * 1024;

const OFF_DIRECTORY_OFFSET: usize = 24;
const OFF_TENSOR_COUNT: usize = 32;
const OFF_STRING_OFFSET: usize = 40;
const OFF_STRING_BYTES: usize = 48;
const OFF_PAYLOAD_OFFSET: usize = 56;
const OFF_ARCHIVE_BYTES: usize = 64;
/// SHA-256 over the name table then the directory: the field that covers every name byte.
const OFF_DIRECTORY_DIGEST: usize = 160;
/// CRC-32 over `header[..192]`, which contains that digest.
const OFF_HEADER_CRC: usize = 192;
/// The two header fields together: the bytes `apply` writes at [`OFF_DIRECTORY_DIGEST`].
const HEADER_TAIL_BYTES: usize = OFF_HEADER_CRC + 4 - OFF_DIRECTORY_DIGEST;

/// The PLE partition geometry the reader admits (`extents::part_from_record`): dims `[160, rows]`, group 32, top-down
/// nesting, and at least two bit-planes physically stored.
const PLE_ROW_WIDTH: u64 = 160;
const PLE_GROUP: u16 = 32;
/// The buffer of the single streaming pass.
const HASH_CHUNK: usize = 8 << 20;

/// Which spelling the archive is being moved to, and which it is being moved from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// [`PLE_PART_NAMES_LEGACY`] in the file, [`PLE_PART_NAMES`] as the result.
    OldToNew,
    /// [`PLE_PART_NAMES`] in the file, [`PLE_PART_NAMES_LEGACY`] as the result.
    NewToOld,
}

impl Direction {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "old-to-new" => Some(Self::OldToNew),
            "new-to-old" => Some(Self::NewToOld),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OldToNew => "old-to-new",
            Self::NewToOld => "new-to-old",
        }
    }
    /// The names this direction expects to find.
    pub fn from(self) -> &'static [&'static str; 2] {
        if self == Self::OldToNew { &PLE_PART_NAMES_LEGACY } else { &PLE_PART_NAMES }
    }
    /// The names this direction writes.
    pub fn to(self) -> &'static [&'static str; 2] {
        if self == Self::OldToNew { &PLE_PART_NAMES } else { &PLE_PART_NAMES_LEGACY }
    }
}

#[derive(Debug)]
pub enum RenameError {
    /// The file could not be read or written.
    Io(std::io::Error),
    /// Not a KAR archive this tool can read at all: magic, version, sizes, offsets, or metadata the format itself
    /// refuses.
    Format(String),
    /// A surprise: the tool refuses and writes nothing.
    Refused(String),
}

impl std::fmt::Display for RenameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O: {error}"),
            Self::Format(message) => write!(f, "format: {message}"),
            Self::Refused(message) => write!(f, "refused: {message}"),
        }
    }
}
impl std::error::Error for RenameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Io(error) = self { Some(error) } else { None }
    }
}
impl From<std::io::Error> for RenameError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// What state the archive is in, as [`plan`] found it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveState {
    /// Both partitions carry the names the direction starts from and the header covers them: the normal start.
    Ready,
    /// Both partitions already carry the names this direction would write: there is nothing to do here, and this is
    /// where the opposite direction starts.
    AlreadyRenamed,
    /// The two names are in one coherent configuration but `header[160..196]` does not cover them: an apply stopped
    /// between the name write and the header write.
    TornHeader,
    /// One name span holds neither the name it starts from nor the name it becomes: an apply stopped inside a span.
    /// The other span is intact and says which partition this one is.
    TornName,
}

/// One of the two name spans: where it lies, what it holds now, what it must hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamePatch {
    /// Index of the directory record that names this partition.
    pub record: usize,
    /// Which partition this is: 0 for `-001-of-002`, 1 for `-002-of-002`.
    pub part: usize,
    /// Absolute file offset of the name bytes, never the NUL that follows them.
    pub offset: u64,
    pub current: Vec<u8>,
    pub target: Vec<u8>,
}

/// A range of the file whose bytes change, and what they change to. Used to predict a digest without writing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub offset: u64,
    pub bytes: Vec<u8>,
}

/// What [`plan`] decided: the bytes to write, and what the fields that cover them become.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub direction: Direction,
    pub state: ArchiveState,
    pub archive_bytes: u64,
    pub tensor_count: u32,
    pub payload_offset: u64,
    pub string_offset: u64,
    pub string_bytes: u64,
    pub directory_offset: u64,
    pub directory_bytes: u64,
    pub names: [NamePatch; 2],
    pub header_digest_now: [u8; 32],
    pub header_digest_after: [u8; 32],
    pub header_crc_now: u32,
    pub header_crc_after: u32,
    /// The 36 bytes written at [`OFF_DIRECTORY_DIGEST`]: the new digest then the new CRC-32.
    pub header_tail: Vec<u8>,
    /// The serve read set, which a rename does not move. Empty for a torn archive, where `inspect` cannot run to
    /// derive it; the extents digests are then not predicted.
    pub extents: Vec<Extent>,
    /// Every changed range, in offset order: the two name spans and the header tail.
    pub regions: Vec<Region>,
}

/// What one pass over the file says the two outside digests are now and would become.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Digests {
    pub archive_now: [u8; 32],
    pub archive_after: [u8; 32],
    /// `None` when the plan carries no extents (a torn archive).
    pub extents_now: Option<[u8; 32]>,
    pub extents_after: Option<[u8; 32]>,
}
/// Where the name table, the directory and the payload lie, as the header states them.
#[derive(Clone, Copy)]
struct Frame {
    directory_offset: u64,
    tensor_count: u32,
    string_offset: u64,
    string_bytes: u64,
    payload_offset: u64,
    archive_bytes: u64,
    directory_bytes: u64,
}

/// One directory record as this tool needs it.
struct Record {
    index: usize,
    /// Offset of the name inside the name table.
    name_at: usize,
    name_len: usize,
    /// Lossy: a span interrupted mid-write can hold bytes that are not UTF-8.
    name: String,
    /// The PLE partition geometry the reader admits.
    partition: bool,
}

/// Read the archive and decide what the rename would write. This writes nothing.
///
/// A coherent archive is validated by the format's own reader ([`KarInspection::inspect`]) before anything is
/// planned; a torn one cannot pass it, so the bounded structural checks below run instead and the caller must accept
/// the recovery path explicitly.
pub fn plan(archive: &File, direction: Direction) -> Result<Plan, RenameError> {
    let file_bytes = archive.metadata()?.len();
    if file_bytes < HEADER_BYTES as u64 {
        return Err(RenameError::Refused(format!(
            "the file is {file_bytes} bytes, shorter than the {HEADER_BYTES}-byte KAR header"
        )));
    }
    let header = read_at(archive, 0, HEADER_BYTES)?;
    check_identity(&header)?;
    let frame = Frame::parse(&header, file_bytes)?;
    let names = read_at(archive, frame.string_offset, frame.string_bytes as usize)?;
    let directory = read_at(archive, frame.directory_offset, frame.directory_bytes as usize)?;
    let records = scan_records(&names, &directory)?;
    let (from, to) = (direction.from(), direction.to());
    check_spellings(from, to)?;
    let (record_of, name_state) = pick_partitions(&records, from, to)?;
    for record in &records {
        if record.index == record_of[0] || record.index == record_of[1] {
            continue;
        }
        if from.iter().chain(to.iter()).any(|name| *name == record.name) {
            return Err(RenameError::Refused(format!(
                "record {} carries the partition name {}, so renaming would make it a duplicate",
                record.index, record.name
            )));
        }
    }

    let digest_field: [u8; 32] = header[OFF_DIRECTORY_DIGEST..OFF_DIRECTORY_DIGEST + 32]
        .try_into()
        .expect("a 256-byte header holds 32 bytes at 160");
    let crc_field = u32_at(&header, OFF_HEADER_CRC);

    let mut new_names = names.clone();
    let mut start_names = names.clone();
    let mut patches = Vec::new();
    for part in 0..2 {
        let record = &records[record_of[part]];
        let target = to[part].as_bytes().to_vec();
        if record.name_len != target.len() {
            return Err(RenameError::Refused(format!(
                "record {} names a partition with {} bytes; {} are needed, so the name cannot be rewritten in place",
                record.index, record.name_len, target.len()
            )));
        }
        new_names[record.name_at..record.name_at + record.name_len].copy_from_slice(&target);
        start_names[record.name_at..record.name_at + record.name_len].copy_from_slice(from[part].as_bytes());
        patches.push(NamePatch {
            record: record.index,
            part,
            offset: frame.string_offset + record.name_at as u64,
            current: names[record.name_at..record.name_at + record.name_len].to_vec(),
            target,
        });
    }
    let names_pair: [NamePatch; 2] = patches
        .try_into()
        .map_err(|left: Vec<NamePatch>| RenameError::Refused(format!("built {} name patches, expected 2", left.len())))?;

    let digest_now = digest_of(&names, &directory);
    let digest_start = digest_of(&start_names, &directory);
    let digest_after = digest_of(&new_names, &directory);
    // What a coherent archive's two header fields would hold for a given name table. A torn archive must carry one of
    // those two pairs exactly: anything else means the difference from a coherent archive lies outside the two spans,
    // and nothing here can be allowed to overwrite it.
    let header_pair = |digest: [u8; 32]| -> ([u8; 32], u32) {
        let mut head = header[..OFF_DIRECTORY_DIGEST + 32].to_vec();
        head[OFF_DIRECTORY_DIGEST..OFF_DIRECTORY_DIGEST + 32].copy_from_slice(&digest);
        (digest, crc32(&head))
    };
    let header_covers = (digest_field, crc_field) == header_pair(digest_now);
    let coherent = (digest_field, crc_field) == header_pair(digest_start)
        || (digest_field, crc_field) == header_pair(digest_after);
    let crc_after = header_pair(digest_after).1;
    let mut header_tail = Vec::with_capacity(HEADER_TAIL_BYTES);
    header_tail.extend_from_slice(&digest_after);
    header_tail.extend_from_slice(&crc_after.to_le_bytes());

    let state = if header_covers {
        name_state
    } else if coherent {
        match name_state {
            ArchiveState::TornName => ArchiveState::TornName,
            _ => ArchiveState::TornHeader,
        }
    } else {
        return Err(RenameError::Refused(
            "the header does not cover the names in this file, and it is not the header of either naming this tool \
             knows: the difference lies outside the two partition spans, so this is not an interrupted rename"
                .into(),
        ));
    };
    let extents = if state == ArchiveState::TornHeader || state == ArchiveState::TornName {
        Vec::new()
    } else {
        let present = if state == ArchiveState::Ready { from } else { to };
        let inspection = KarInspection::inspect(archive.try_clone()?)
            .map_err(|error| RenameError::Format(format!("the reader refuses this archive: {error}")))?;
        cross_check(&inspection, &frame, &names_pair)?;
        inspection
            .serve_reads(present.as_slice())
            .map_err(|error| RenameError::Format(format!("the serve read set is not derivable: {error}")))?
            .extents
    };

    let mut regions: Vec<Region> = Vec::new();
    for patch in &names_pair {
        regions.push(Region { offset: patch.offset, bytes: patch.target.clone() });
    }
    regions.push(Region { offset: OFF_DIRECTORY_DIGEST as u64, bytes: header_tail.clone() });
    regions.sort_by_key(|region| region.offset);
    Ok(Plan {
        direction,
        state,
        archive_bytes: frame.archive_bytes,
        tensor_count: frame.tensor_count,
        payload_offset: frame.payload_offset,
        string_offset: frame.string_offset,
        string_bytes: frame.string_bytes,
        directory_offset: frame.directory_offset,
        directory_bytes: frame.directory_bytes,
        names: names_pair,
        header_digest_now: digest_field,
        header_digest_after: digest_after,
        header_crc_now: crc_field,
        header_crc_after: crc_after,
        header_tail,
        extents,
        regions,
    })
}

/// The magic, version and sizes every KAR reader checks before it trusts a header field.
fn check_identity(header: &[u8]) -> Result<(), RenameError> {
    if header[..8] != *b"KARCHIV2" || u32_at(header, 8) != 2 {
        return Err(RenameError::Format("unsupported KAR archive magic or version".into()));
    }
    if u32_at(header, 12) != 0x0403_0201
        || u32_at(header, 16) != HEADER_BYTES as u32
        || u32_at(header, 20) != RECORD_BYTES as u32
    {
        return Err(RenameError::Format("invalid KAR byte order or record size".into()));
    }
    Ok(())
}

impl Frame {
    fn parse(header: &[u8], file_bytes: u64) -> Result<Self, RenameError> {
        let tensor_count = u32_at(header, OFF_TENSOR_COUNT);
        let frame = Self {
            directory_offset: u64_at(header, OFF_DIRECTORY_OFFSET),
            tensor_count,
            string_offset: u64_at(header, OFF_STRING_OFFSET),
            string_bytes: u64_at(header, OFF_STRING_BYTES),
            payload_offset: u64_at(header, OFF_PAYLOAD_OFFSET),
            archive_bytes: u64_at(header, OFF_ARCHIVE_BYTES),
            directory_bytes: u64::from(tensor_count) * RECORD_BYTES as u64,
        };
        frame.check(file_bytes)
    }

    /// The same offsets and bounds `inspect` puts on the metadata, re-checked here because the recovery path reads
    /// them before the reader can.
    fn check(&self, file_bytes: u64) -> Result<Self, RenameError> {
        let overflow = || RenameError::Format("KAR metadata offset overflow".into());
        let directory_end = self.directory_offset.checked_add(self.directory_bytes).ok_or_else(overflow)?;
        let string_end = self.string_offset.checked_add(self.string_bytes).ok_or_else(overflow)?;
        if self.archive_bytes != file_bytes || self.archive_bytes < HEADER_BYTES as u64 {
            return Err(RenameError::Refused(format!(
                "the header says {} bytes and the file is {file_bytes}",
                self.archive_bytes
            )));
        }
        if self.tensor_count == 0
            || self.tensor_count > MAX_TENSORS
            || self.string_bytes > MAX_NAMES
            || self.directory_bytes > MAX_NAMES
        {
            return Err(RenameError::Format("KAR metadata exceeds bounded inspector limits".into()));
        }
        if !self.directory_offset.is_multiple_of(64)
            || !self.string_offset.is_multiple_of(64)
            || !self.payload_offset.is_multiple_of(256)
            || self.directory_offset < HEADER_BYTES as u64
            || directory_end > self.string_offset
            || string_end > self.payload_offset
            || self.payload_offset > self.archive_bytes
        {
            return Err(RenameError::Format("invalid KAR metadata offsets or alignment".into()));
        }
        Ok(*self)
    }
}

/// Every directory record: its name span and whether it has the PLE partition geometry.
fn scan_records(names: &[u8], directory: &[u8]) -> Result<Vec<Record>, RenameError> {
    let (records, rest) = directory.as_chunks::<RECORD_BYTES>();
    if !rest.is_empty() {
        return Err(RenameError::Format("KAR directory length overflow".into()));
    }
    let mut out: Vec<Record> = Vec::new();
    for (index, record) in records.iter().enumerate() {
        let name_at = u32_at(record, 0) as usize;
        let name_len = u16_at(record, 4) as usize;
        let name_end = name_at
            .checked_add(name_len)
            .ok_or_else(|| RenameError::Format("KAR name offset overflow".into()))?;
        if name_end >= names.len() || names[name_end] != 0 {
            return Err(RenameError::Format("invalid KAR tensor name bounds".into()));
        }
        let name = String::from_utf8_lossy(&names[name_at..name_end]).into_owned();
        if out.iter().any(|seen: &Record| seen.name == name) {
            return Err(RenameError::Refused(format!("duplicate KAR tensor name {}", name)));
        }
        out.push(Record { index, name_at, name_len, name, partition: is_partition(record) });
    }
    Ok(out)
}

/// The PLE partition geometry, as [`super::extents::part_from_record`] admits it.
fn is_partition(record: &[u8]) -> bool {
    record[6] == 2
        && record[7] == 0
        && u64_at(record, 8) == PLE_ROW_WIDTH
        && u64_at(record, 16) > 1
        && record[42] >= 2
        && record[43] <= 2
        && record[44] >= 2
        && record[45] == 0
        && u16_at(record, 46) == PLE_GROUP
}

/// The two partition records indexed by which partition they are (0 for -001-of-002), and what state the two
/// names are in.
fn pick_partitions(
    records: &[Record],
    from: &[&str; 2],
    to: &[&str; 2],
) -> Result<([usize; 2], ArchiveState), RenameError> {
    let parts: Vec<&Record> = records.iter().filter(|record| record.partition).collect();
    if parts.len() != 2 {
        return Err(RenameError::Refused(format!(
            "expected exactly two PLE partition records, found {}",
            parts.len()
        )));
    }
    let mut found: [Option<(usize, bool)>; 2] = [None, None];
    for (slot, record) in parts.iter().enumerate() {
        if let Some(part) = from.iter().position(|name| *name == record.name) {
            found[slot] = Some((part, false));
        } else if let Some(part) = to.iter().position(|name| *name == record.name) {
            found[slot] = Some((part, true));
        }
    }
    let known: Vec<(usize, usize, bool)> = found
        .iter()
        .enumerate()
        .filter_map(|(slot, hit)| hit.map(|(part, target)| (slot, part, target)))
        .collect();
    match known.len() {
        2 => {
            let (slot_a, part_a, target_a) = known[0];
            let (slot_b, part_b, target_b) = known[1];
            if part_a == part_b || target_a != target_b {
                return Err(RenameError::Refused(format!(
                    "the two partitions carry {} and {}; expected both to hold the same spelling",
                    parts[slot_a].name, parts[slot_b].name
                )));
            }
            let state = if target_a { ArchiveState::AlreadyRenamed } else { ArchiveState::Ready };
            let mut record_of = [usize::MAX; 2];
            record_of[part_a] = parts[slot_a].index;
            record_of[part_b] = parts[slot_b].index;
            Ok((record_of, state))
        }
        1 => {
            let (slot, part, _) = known[0];
            let mut record_of = [usize::MAX; 2];
            record_of[part] = parts[slot].index;
            record_of[1 - part] = parts[1 - slot].index;
            Ok((record_of, ArchiveState::TornName))
        }
        _ => Err(RenameError::Refused(format!(
            "neither partition name is one this tool knows ({} and {}); it will not guess which is which",
            parts[0].name, parts[1].name
        ))),
    }
}

/// Both spellings must be the same byte length, or an in-place rename is impossible.
fn check_spellings(from: &[&str; 2], to: &[&str; 2]) -> Result<(), RenameError> {
    let length = from[0].len();
    if from[1].len() != length || to[0].len() != length || to[1].len() != length {
        return Err(RenameError::Refused(
            "the two spellings are not the same byte length, so the names cannot be rewritten in place".into(),
        ));
    }
    if from[0] == to[0] || from[1] == to[1] {
        return Err(RenameError::Refused("the direction names the same spelling on both sides".into()));
    }
    Ok(())
}

/// The plan is built from the raw header; confirm the format's own reader agrees with what was parsed, and that the
/// records picked here as partitions are the ones the reader names.
fn cross_check(
    inspection: &KarInspection,
    frame: &Frame,
    patches: &[NamePatch; 2],
) -> Result<(), RenameError> {
    let summary = inspection.summary();
    if summary.archive_bytes != frame.archive_bytes
        || summary.tensor_count != frame.tensor_count
        || inspection.payload_offset() != frame.payload_offset
    {
        return Err(RenameError::Format("the reader and the raw header disagree about this archive".into()));
    }
    let sources = inspection.tensor_sources();
    for patch in patches {
        let source =
            sources.get(patch.record).ok_or_else(|| RenameError::Format("the reader has no such record".into()))?;
        if source.name.as_bytes() != patch.current {
            return Err(RenameError::Format(format!(
                "record {} is named {} by the reader and {} here",
                patch.record,
                source.name,
                String::from_utf8_lossy(&patch.current)
            )));
        }
    }
    Ok(())
}

/// `header[160..192]`: SHA-256 over the name table then the directory.
fn digest_of(names: &[u8], directory: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(names);
    hash.update(directory);
    hash.finalize().into()
}

fn read_at(archive: &File, offset: u64, length: usize) -> Result<Vec<u8>, RenameError> {
    let mut file = archive.try_clone()?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buffer = vec![0u8; length];
    file.read_exact(&mut buffer)?;
    Ok(buffer)
}
/// One pass over the file in bounded buffers: the SHA-256 it has now, the SHA-256 it would have with `plan` applied,
/// and the same pair for the digest of the serve extents ([`super::digest_extents_with`], whose first extent is the
/// metadata that holds the names). Nothing is written.
pub fn digests(
    archive: &File,
    plan: &Plan,
    mut progress: impl FnMut(u64),
) -> Result<Digests, RenameError> {
    let mut file = archive.try_clone()?;
    file.seek(SeekFrom::Start(0))?;
    let mut buffer = vec![0u8; HASH_CHUNK];
    let mut archive_now = Sha256::new();
    let mut archive_after = Sha256::new();
    let with_extents = !plan.extents.is_empty();
    let mut extents_now = with_extents.then(|| extents_digest_state(&plan.extents));
    let mut extents_after = with_extents.then(|| extents_digest_state(&plan.extents));
    let mut offset = 0u64;
    let mut cursor_now = 0usize;
    let mut cursor_after = 0usize;
    loop {
        let read = fill(&mut file, &mut buffer)?;
        if read == 0 {
            break;
        }
        archive_now.update(&buffer[..read]);
        if let Some(hash) = extents_now.as_mut() {
            feed_extents(hash, &plan.extents, &mut cursor_now, offset, read, &buffer[..read]);
        }
        let saved = overlay(&mut buffer[..read], offset, &plan.regions);
        archive_after.update(&buffer[..read]);
        if let Some(hash) = extents_after.as_mut() {
            feed_extents(hash, &plan.extents, &mut cursor_after, offset, read, &buffer[..read]);
        }
        restore(&mut buffer[..read], &saved);
        progress(read as u64);
        offset += read as u64;
    }
    if offset != plan.archive_bytes {
        return Err(RenameError::Refused(format!(
            "the file read as {offset} bytes but the plan was built for {}",
            plan.archive_bytes
        )));
    }
    Ok(Digests {
        archive_now: archive_now.finalize().into(),
        archive_after: archive_after.finalize().into(),
        extents_now: extents_now.map(|hash| hash.finalize().into()),
        extents_after: extents_after.map(|hash| hash.finalize().into()),
    })
}

/// SHA-256 of the whole file in bounded buffers: what the engine's pin has to become, measured after a write.
pub fn archive_sha256(archive: &File, mut progress: impl FnMut(u64)) -> Result<[u8; 32], RenameError> {
    let mut file = archive.try_clone()?;
    file.seek(SeekFrom::Start(0))?;
    let mut buffer = vec![0u8; HASH_CHUNK];
    let mut hash = Sha256::new();
    loop {
        let read = fill(&mut file, &mut buffer)?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
        progress(read as u64);
    }
    Ok(hash.finalize().into())
}

/// Write the plan: the two name spans first, then the header tail, so an interruption leaves one of the states
/// [`plan`] names rather than a file whose names and header were both half changed. Syncs, then reads every changed
/// byte back.
pub fn apply(archive: &File, plan: &Plan) -> Result<(), RenameError> {
    for patch in &plan.names {
        write_at(archive, patch.offset, &patch.target)?;
    }
    write_at(archive, OFF_DIRECTORY_DIGEST as u64, &plan.header_tail)?;
    archive.sync_all()?;
    for patch in &plan.names {
        let got = read_at(archive, patch.offset, patch.target.len())?;
        if got != patch.target {
            return Err(RenameError::Refused(format!(
                "the name bytes at {} read back as {}, not {}",
                patch.offset,
                String::from_utf8_lossy(&got),
                String::from_utf8_lossy(&patch.target)
            )));
        }
    }
    let got = read_at(archive, OFF_DIRECTORY_DIGEST as u64, HEADER_TAIL_BYTES)?;
    if got != plan.header_tail {
        return Err(RenameError::Refused(format!(
            "the header tail at {OFF_DIRECTORY_DIGEST} read back as {}, not {}",
            hex(&got),
            hex(&plan.header_tail)
        )));
    }
    Ok(())
}

/// Prove the current reader accepts the result: `inspect`, which checks the header CRC-32 and the directory digest
/// over the names that are now in the file; the two names where the plan put them; the header tail; and, when asked,
/// every payload CRC-32 of the archive.
pub fn verify_after(archive: &File, plan: &Plan, payloads: bool) -> Result<(), RenameError> {
    let mut inspection = KarInspection::inspect(archive.try_clone()?)
        .map_err(|error| RenameError::Format(format!("the reader still refuses the archive: {error}")))?;
    let names: Vec<String> =
        inspection.tensor_sources().iter().map(|source| source.name.clone()).collect();
    for patch in &plan.names {
        let name = names
            .get(patch.record)
            .ok_or_else(|| RenameError::Format("the directory changed size".into()))?;
        if name.as_bytes() != patch.target {
            return Err(RenameError::Refused(format!(
                "record {} holds {name}, not {}",
                patch.record,
                String::from_utf8_lossy(&patch.target)
            )));
        }
    }
    let header = read_at(archive, 0, HEADER_BYTES)?;
    if header[OFF_DIRECTORY_DIGEST..OFF_DIRECTORY_DIGEST + 32] != plan.header_digest_after {
        return Err(RenameError::Refused("the directory digest is not the one planned".into()));
    }
    if u32_at(&header, OFF_HEADER_CRC) != plan.header_crc_after {
        return Err(RenameError::Refused("the header CRC-32 is not the one planned".into()));
    }
    if payloads {
        inspection
            .verify_payloads()
            .map_err(|error| RenameError::Format(format!("a payload CRC-32 no longer matches: {error}")))?;
    }
    Ok(())
}

/// Read as much of the buffer as the file has left, in one window of the streaming pass.
fn fill(file: &mut File, buffer: &mut [u8]) -> Result<usize, RenameError> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(filled)
}

/// Lay the plan's changed bytes over this window and return what they replaced.
fn overlay(buffer: &mut [u8], base: u64, regions: &[Region]) -> Vec<(usize, Vec<u8>)> {
    let end = base + buffer.len() as u64;
    let mut saved = Vec::new();
    for region in regions {
        let region_end = region.offset + region.bytes.len() as u64;
        if region_end <= base || region.offset >= end {
            continue;
        }
        let from = (region.offset.max(base) - base) as usize;
        let to = (region_end.min(end) - base) as usize;
        let skip = (region.offset.max(base) - region.offset) as usize;
        saved.push((from, buffer[from..to].to_vec()));
        buffer[from..to].copy_from_slice(&region.bytes[skip..skip + (to - from)]);
    }
    saved
}

fn restore(buffer: &mut [u8], saved: &[(usize, Vec<u8>)]) {
    for (at, bytes) in saved {
        buffer[*at..*at + bytes.len()].copy_from_slice(bytes);
    }
}

/// Feed the bytes of every extent that falls in this window. The extents are sorted and disjoint and the file is read
/// in increasing offset order, so the bytes reach the hash in the order [`super::digest_extents_with`] reads them.
fn feed_extents(
    hash: &mut Sha256,
    extents: &[Extent],
    cursor: &mut usize,
    base: u64,
    len: usize,
    buffer: &[u8],
) {
    let end = base + len as u64;
    while *cursor < extents.len() {
        let extent = extents[*cursor];
        if extent.offset >= end {
            break;
        }
        if extent.end() <= base {
            *cursor += 1;
            continue;
        }
        let from = (extent.offset.max(base) - base) as usize;
        let to = (extent.end().min(end) - base) as usize;
        hash.update(&buffer[from..to]);
        if extent.end() <= end {
            *cursor += 1;
        } else {
            break;
        }
    }
}

fn write_at(archive: &File, offset: u64, bytes: &[u8]) -> Result<(), RenameError> {
    let mut file = archive.try_clone()?;
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(bytes)?;
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
#[path = "../../tests/kar_rename_parts.rs"]
mod tests;