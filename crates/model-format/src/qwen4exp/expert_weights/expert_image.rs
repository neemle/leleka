//! The anonymous memory file that holds the served expert bank: a GGUF image of the expert tensors alone, built once
//! from the weight files (and, where none are given, copied from shard 0) by all cores, one expert at a time.

use super::q8_expert::{self, Residual};
use super::{ExpertStageCodec, ExpertTensorFiles, ExpertWeightsReport, ServedExpertForm, trellis_block, trellis_rows};
use crate::qwen4exp::{BindingError, Qwen4ExpArtifact, ResolvedTensor, TensorRole, VerifiedGgufFile};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};

const ALIGNMENT: u64 = 32;

/// One expert tensor of the image: where it goes and what it is made from.
struct Slot {
    role: TensorRole,
    name: String,
    kind: u32,
    dimensions: Vec<u64>,
    experts: usize,
    /// Bytes of one expert as served.
    expert_bytes: usize,
    /// Offset in the data section.
    offset: u64,
    source: Source,
}

enum Source {
    /// The bytes of shard 0 from this absolute offset.
    Shard(u64),
    /// The stage files, summed to Q8_0; `blocks` blocks of 256 weights per expert.
    Stages { files: Vec<(ExpertStageCodec, File)>, blocks: usize },
    /// One trellis stage file, served as its own codes in rows of `blocks_per_row` blocks.
    Rows { file: File, blocks: usize, blocks_per_row: usize },
}

/// Kind, bytes of one expert as served and source of one tensor.
type Origin = (u32, usize, Source);

impl Slot {
    fn bytes(&self) -> u64 {
        self.expert_bytes as u64 * self.experts as u64
    }
}

type Entries = Vec<(TensorRole, ResolvedTensor)>;

fn refuse(what: impl Into<String>) -> BindingError {
    BindingError::Io(what.into().into())
}

pub(super) fn build(
    artifact: &Qwen4ExpArtifact,
    files: &[ExpertTensorFiles],
    form: ServedExpertForm,
) -> Result<(VerifiedGgufFile, ExpertWeightsReport, Entries), BindingError> {
    let slots = plan(artifact, files, form)?;
    let header = header(&slots);
    let data_start = header.len() as u64;
    let total = slots.last().map_or(data_start, |last| data_start + align(last.offset + last.bytes()));
    let image = reserve(total, &header)?;
    let shard = artifact.shards[0].duplicate_descriptor().map_err(BindingError::Io)?;
    let residual = fill(&slots, &shard, &image, data_start).map_err(io_refusal)?;
    let digest: [u8; 32] = Sha256::digest(&header).into();
    let entries = entries(&slots, data_start, total);
    let report = report(&slots, residual);
    let image = VerifiedGgufFile::from_generated(image, digest).map_err(BindingError::Io)?;
    Ok((image, report, entries))
}

/// An anonymous file of `total` bytes that starts with `header`; refused when the memory does not hold it.
fn reserve(total: u64, header: &[u8]) -> Result<File, BindingError> {
    if !crate::qwen4exp::expert_source_bank::bank_fits(total) {
        return Err(refuse(format!("the expert bank of {total} bytes does not fit the available memory")));
    }
    let image = anonymous_file().map_err(io_refusal)?;
    image.set_len(total).map_err(io_refusal)?;
    write_at(&image, header, 0).map_err(io_refusal)?;
    Ok(image)
}

fn entries(slots: &[Slot], data_start: u64, file_size: u64) -> Entries {
    slots.iter().enumerate().map(|(number, slot)| (slot.role, resolved(slot, number, data_start, file_size))).collect()
}

fn report(slots: &[Slot], residual: Residual) -> ExpertWeightsReport {
    let replaced = slots.iter().filter(|slot| !matches!(slot.source, Source::Shard(_))).count();
    ExpertWeightsReport {
        replaced,
        copied: slots.len() - replaced,
        bytes: slots.iter().map(Slot::bytes).sum(),
        requantisation_error: if residual.norm > 0.0 { (residual.error / residual.norm).sqrt() } else { 0.0 },
    }
}

fn io_refusal(error: io::Error) -> BindingError {
    BindingError::Io(Box::new(error))
}

fn align(value: u64) -> u64 {
    value.next_multiple_of(ALIGNMENT)
}

fn resolved(slot: &Slot, number: usize, data_start: u64, file_size: u64) -> ResolvedTensor {
    ResolvedTensor {
        shard: 0,
        tensor_number: number,
        name: slot.name.clone(),
        kind: slot.kind,
        dimensions: slot.dimensions.clone(),
        absolute_start: data_start + slot.offset,
        byte_length: slot.bytes(),
        file_size,
    }
}

/// Every routed-expert tensor of the trunk, with its source.
fn plan(
    artifact: &Qwen4ExpArtifact,
    files: &[ExpertTensorFiles],
    form: ServedExpertForm,
) -> Result<Vec<Slot>, BindingError> {
    let roles = artifact.routed_expert_roles()?;
    let mut used = 0usize;
    let mut slots = Vec::with_capacity(roles.len());
    for layer_roles in roles.as_chunks::<3>().0 {
        used += plan_layer(artifact, (files, form), layer_roles, &mut slots)?;
    }
    if used != files.len() || used == 0 {
        return Err(refuse("expert weight files name a tensor the model has no routed bank for, or none at all"));
    }
    Ok(slots)
}

/// Appends the tensors of one layer and returns how many come from weight files: all of them or none.
fn plan_layer(
    artifact: &Qwen4ExpArtifact,
    (files, form): (&[ExpertTensorFiles], ServedExpertForm),
    roles: &[TensorRole],
    slots: &mut Vec<Slot>,
) -> Result<usize, BindingError> {
    let mut replaced = 0usize;
    for &role in roles {
        let given = find(files, role)?;
        replaced += usize::from(given.is_some());
        let offset = slots.last().map_or(0, |last| align(last.offset + last.bytes()));
        slots.push(slot(artifact.tensor(role)?, (role, offset), given.map(|files| (files, form)))?);
    }
    if replaced != 0 && replaced != roles.len() {
        return Err(refuse("expert weight files must cover gate, up and down of a layer together"));
    }
    Ok(replaced)
}

fn find(files: &[ExpertTensorFiles], role: TensorRole) -> Result<Option<&ExpertTensorFiles>, BindingError> {
    let mut found = files.iter().filter(|f| role == TensorRole::Layer { layer: f.layer, role: f.role });
    let first = found.next();
    if found.next().is_some() {
        return Err(refuse("expert weight files name one tensor twice"));
    }
    Ok(first)
}

fn slot(
    tensor: &ResolvedTensor,
    (role, offset): (TensorRole, u64),
    given: Option<(&ExpertTensorFiles, ServedExpertForm)>,
) -> Result<Slot, BindingError> {
    let &[columns, rows, experts] = tensor.dimensions.as_slice() else {
        return Err(BindingError::Geometry("expert_weights_dimensions"));
    };
    let experts = usize::try_from(experts).map_err(|_| BindingError::Geometry("expert_weights_dimensions"))?;
    let (kind, expert_bytes, source) = match given {
        None => shard_origin(tensor, experts)?,
        Some((given, form)) => stage_origin(tensor, given, (rows, columns), (experts, form))?,
    };
    let (name, dimensions) = (tensor.name.clone(), tensor.dimensions.clone());
    Ok(Slot { role, name, kind, dimensions, experts, expert_bytes, offset, source })
}

fn shard_origin(tensor: &ResolvedTensor, experts: usize) -> Result<Origin, BindingError> {
    let bytes = usize::try_from(tensor.byte_length).map_err(|_| BindingError::Geometry("bytes"))?;
    Ok((tensor.kind, bytes / experts.max(1), Source::Shard(tensor.absolute_start)))
}

fn stage_origin(
    tensor: &ResolvedTensor,
    given: &ExpertTensorFiles,
    (rows, columns): (u64, u64),
    (experts, form): (usize, ServedExpertForm),
) -> Result<Origin, BindingError> {
    if columns % q8_expert::BLOCK_WEIGHTS as u64 != 0 || given.stages.is_empty() {
        return Err(BindingError::Geometry("expert_weights_block"));
    }
    if (given.rows, given.columns) != (rows, columns) {
        return Err(refuse(format!(
            "{}: the files declare experts of {} x {}, the model has {rows} x {columns}",
            tensor.name, given.rows, given.columns
        )));
    }
    let blocks_per_row = columns / q8_expert::BLOCK_WEIGHTS as u64;
    let blocks =
        usize::try_from(rows * blocks_per_row).map_err(|_| BindingError::Geometry("expert_weights_dimensions"))?;
    let (expert_bytes, source) = match form {
        ServedExpertForm::Q8 => summed_origin(given, experts, blocks)?,
        ServedExpertForm::Trellis => rows_origin(given, experts, (blocks, blocks_per_row as usize))?,
    };
    Ok((form.kind(), expert_bytes, source))
}

fn summed_origin(given: &ExpertTensorFiles, experts: usize, blocks: usize) -> Result<(usize, Source), BindingError> {
    let mut files = Vec::with_capacity(given.stages.len());
    for stage in &given.stages {
        files.push((stage.codec, open_stage(stage, experts, blocks)?));
    }
    Ok((q8_expert::served_bytes(blocks), Source::Stages { files, blocks }))
}

/// Trellis rows keep the codes as they are, so there is no sum: one trellis stage, and rows of an even number of
/// blocks, which keeps every row a multiple of four bytes for the kernels.
fn rows_origin(
    given: &ExpertTensorFiles,
    experts: usize,
    (blocks, blocks_per_row): (usize, usize),
) -> Result<(usize, Source), BindingError> {
    let [stage] = given.stages.as_slice() else {
        return Err(refuse("the trellis form serves one stage a tensor"));
    };
    if stage.codec != ExpertStageCodec::Trellis || !blocks_per_row.is_multiple_of(2) {
        return Err(refuse("the trellis form needs a trellis stage and an even number of blocks a row"));
    }
    let file = open_stage(stage, experts, blocks)?;
    Ok((blocks * super::TRELLIS_BLOCK_BYTES, Source::Rows { file, blocks, blocks_per_row }))
}

/// A stage file holds exactly the experts of its tensor.
fn open_stage(stage: &super::ExpertStageFile, experts: usize, blocks: usize) -> Result<File, BindingError> {
    let file = File::open(&stage.path).map_err(|error| refuse(format!("{}: {error}", stage.path.display())))?;
    let length = file.metadata().map_err(io_refusal)?.len();
    let wanted = (experts * stage.codec.expert_bytes(blocks)) as u64;
    if length != wanted {
        return Err(refuse(format!("{}: {length} bytes, expected {wanted}", stage.path.display())));
    }
    Ok(file)
}

/// The GGUF v3 header of the image, padded to the data section.
fn header(slots: &[Slot]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((slots.len() as u64).to_le_bytes());
    out.extend(0u64.to_le_bytes());
    for slot in slots {
        out.extend((slot.name.len() as u64).to_le_bytes());
        out.extend(slot.name.as_bytes());
        out.extend((slot.dimensions.len() as u32).to_le_bytes());
        slot.dimensions.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(slot.kind.to_le_bytes());
        out.extend(slot.offset.to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(ALIGNMENT as usize), 0);
    out
}

/// What the workers of one fill share.
struct Fill<'a> {
    slots: &'a [Slot],
    shard: &'a File,
    image: &'a File,
    data_start: u64,
    levels: [i8; 256],
}

impl Fill<'_> {
    /// Writes expert `expert` of slot `slot` into the image.
    fn expert(&self, (slot, expert): (usize, usize), residual: &mut Residual) -> io::Result<()> {
        let slot = &self.slots[slot];
        let inside = (expert * slot.expert_bytes) as u64;
        let mut out = vec![0u8; slot.expert_bytes];
        match &slot.source {
            Source::Shard(start) => read_at(self.shard, &mut out, start + inside)?,
            Source::Stages { files, blocks } => {
                let stages = read_stages(files, *blocks, expert)?;
                q8_expert::convert(&stages, *blocks, &self.levels, &mut out, residual);
            }
            Source::Rows { file, blocks, blocks_per_row } => {
                let mut stage = vec![0u8; ExpertStageCodec::Trellis.expert_bytes(*blocks)];
                read_at(file, &mut stage, (expert * out.len()) as u64)?;
                trellis_rows(&stage, *blocks_per_row, &mut out);
            }
        }
        write_at(self.image, &out, self.data_start + slot.offset + inside)
    }
}

/// The bytes of one expert in every stage file.
fn read_stages(
    files: &[(ExpertStageCodec, File)],
    blocks: usize,
    expert: usize,
) -> io::Result<Vec<(ExpertStageCodec, Vec<u8>)>> {
    let read = |(codec, file): &(ExpertStageCodec, File)| {
        let mut bytes = vec![0u8; codec.expert_bytes(blocks)];
        let offset = (expert * bytes.len()) as u64;
        read_at(file, &mut bytes, offset).map(|()| (*codec, bytes))
    };
    files.iter().map(read).collect()
}

/// Writes every expert of every slot, one (slot, expert) unit at a time on every core.
fn fill(slots: &[Slot], shard: &File, image: &File, data_start: u64) -> io::Result<Residual> {
    let units: Vec<(usize, usize)> =
        slots.iter().enumerate().flat_map(|(s, slot)| (0..slot.experts).map(move |e| (s, e))).collect();
    let next = AtomicUsize::new(0);
    let shared = Fill { slots, shard, image, data_start, levels: trellis_block::gaussian_levels() };
    let worker = || -> io::Result<Residual> {
        let mut residual = Residual::default();
        while let Some(&unit) = units.get(next.fetch_add(1, Ordering::Relaxed)) {
            shared.expert(unit, &mut residual)?;
        }
        Ok(residual)
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(worker)).collect();
        handles.into_iter().try_fold(Residual::default(), |total, handle| {
            let part = handle.join().map_err(|_| io::Error::other("expert bank worker panicked"))??;
            Ok(Residual { error: total.error + part.error, norm: total.norm + part.norm })
        })
    })
}

#[cfg(target_os = "linux")]
fn anonymous_file() -> io::Result<File> {
    let descriptor = rustix::fs::memfd_create("leleka-expert-bank", rustix::fs::MemfdFlags::CLOEXEC)?;
    Ok(File::from(descriptor))
}

#[cfg(not(target_os = "linux"))]
fn anonymous_file() -> io::Result<File> {
    Err(io::Error::other("expert weight files are served on Linux only"))
}

#[cfg(unix)]
fn read_at(file: &File, bytes: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, bytes, offset)
}

#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, offset)
}

#[cfg(not(unix))]
fn read_at(_: &File, _: &mut [u8], _: u64) -> io::Result<()> {
    Err(io::Error::other("expert weight files are served on Linux only"))
}

#[cfg(not(unix))]
fn write_at(_: &File, _: &[u8], _: u64) -> io::Result<()> {
    Err(io::Error::other("expert weight files are served on Linux only"))
}
