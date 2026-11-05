//! Isolated, unadmitted upstream MMQ experiment. No serving dispatcher selects it.
use super::*;
#[path = "mmq_original_weights.rs"]
mod original_weights;
use std::ffi::CStr;

/// Explicit numerical profiles; none is selected by serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmqProfile {
    CompleteTiles,
    OriginalStreamK,
    OriginalAdaptive,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmqFormat {
    Iq3XxsGateUp,
    Iq2SGateUp,
    Iq4NlDown,
    Q2Down,
    Iq3SGateUp,
    Iq4XsGateUp,
    Iq4NlGateUp,
}
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub rows: u32,
    pub columns: u32,
    pub qk: u32,
    pub block_bytes: usize,
    pub raw_weight: usize,
    pub weight: usize,
    pub input: usize,
    pub packed: usize,
    pub payload: usize,
    pub output: usize,
    pub shared: u32,
    pub padded_columns: u32,
    pub tokens: u32,
    pub tile: Tile,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tile {
    J8,
    J16,
    J24,
    J32,
    J40,
    J48,
    J64,
}
type TileFunctions = [[ffi::FunctionHandle; 7]; 4];
pub(crate) const QUANT_ENTRY: &CStr =
    c"_Z17quantize_mmq_q8_1IL18mmq_q8_1_ds_layout0ELb0EEvPKfPKiPvllllliii";
// ROOT replaces these None pins only with actual compiled, read-back PTX.
// The marker files have no entry and cannot be admitted as executable artifacts.
const ORIGINAL_FORMATS_MUL_PIN: Option<(usize, [u8; 32])> = Some((
    2072449,
    [
        41, 217, 45, 234, 20, 9, 149, 134, 197, 124, 151, 10, 54, 70, 167, 142, 99, 26, 73, 154,
        113, 87, 213, 106, 160, 226, 10, 193, 224, 180, 1, 54,
    ],
));
const ORIGINAL_FORMATS_FIXUP_PIN: Option<(usize, [u8; 32])> = Some((
    309893,
    [
        166, 106, 133, 108, 228, 151, 130, 32, 187, 176, 18, 87, 243, 52, 228, 72, 70, 206, 179,
        77, 93, 195, 6, 223, 190, 186, 149, 101, 126, 5, 11, 243,
    ],
));
type MmqObservation = (Box<[f32]>, Box<[u8]>);

/// Owns five immutable modules borrowing one live Context. Explicitly experimental.
pub struct MmqExperiment<'ctx> {
    context: &'ctx Context<'ctx>,
    modules: [Option<ffi::ModuleHandle>; 5],
    functions: Option<TileFunctions>,
    fixups: Option<TileFunctions>,
    quantizer: Option<ffi::FunctionHandle>,
    sms: u32,
    original_modules: [Option<ffi::ModuleHandle>; 2],
    original_functions: Option<[[ffi::FunctionHandle; 7]; 2]>,
    original_fixups: Option<[[ffi::FunctionHandle; 7]; 2]>,
}
/// Exact whole padded weights, constructed only by a checked byte-copy producer.
pub struct MmqWeights<'ctx> {
    context: &'ctx Context<'ctx>,
    format: MmqFormat,
    buffer: Option<DeviceBuffer<'ctx>>,
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "mmq_numeric_gpu.rs"]
mod mmq_numeric_gpu_tests;

#[path = "mmq_resident.rs"]
pub(crate) mod resident;

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
mod triplet_upload_installed {
    use super::*;

    fn packed(format: MmqFormat, negative_zero: bool, salt: usize) -> Result<Vec<u8>> {
        let layout = format.layout(1)?;
        let mut raw = bytes(layout.raw_weight)?;
        for (index, block) in raw.chunks_exact_mut(layout.block_bytes).enumerate() {
            for (offset, value) in block.iter_mut().enumerate().skip(2) {
                *value = (index
                    .wrapping_mul(17)
                    .wrapping_add(offset * 29)
                    .wrapping_add(salt)
                    & 255) as u8;
            }
            let scale = if negative_zero && index % 3 == 0 {
                0x8000u16
            } else {
                0x1c00
            };
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        Ok(raw)
    }
    fn read(owner: &MmqWeights<'_>) -> Result<Vec<u8>> {
        let mut out = bytes(owner.allocated_bytes())?;
        owner.native_buffer()?.copy_to(&mut out)?;
        Ok(out)
    }
    fn close_all(owners: [MmqWeights<'_>; 3]) -> Result<()> {
        let mut result = Ok(());
        for owner in owners.into_iter().rev() {
            let closed = owner.close();
            if result.is_ok() {
                result = closed;
            }
        }
        result
    }

    #[test]
    #[ignore = "Root-only closed triplet upload transport proof"]
    fn original_three_uploads_first_triplet_exact_padding_refusals_cleanup() {
        assert_eq!(
            std::env::var("LELEKA_STRA172_RUN_MMQ_TRIPLET").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().expect("installed driver");
        let device = driver.device(0).expect("device0");
        let context = device
            .create_context(16 * 1024 * 1024)
            .expect("bounded context");
        let mut mismatch = false;
        let operation: Result<(usize, usize)> = (|| {
            let mut compared = 0;
            let mut guards = 0;
            for (formats, signed_zero) in [
                (
                    [
                        MmqFormat::Iq3XxsGateUp,
                        MmqFormat::Iq3XxsGateUp,
                        MmqFormat::Iq4NlDown,
                    ],
                    false,
                ),
                (
                    [
                        MmqFormat::Iq2SGateUp,
                        MmqFormat::Iq2SGateUp,
                        MmqFormat::Q2Down,
                    ],
                    true,
                ),
            ] {
                let sources = [
                    packed(formats[0], signed_zero, 0)?,
                    packed(formats[1], signed_zero, 83)?,
                    packed(formats[2], signed_zero, 167)?,
                ];
                let raw = [
                    sources[0].as_slice(),
                    sources[1].as_slice(),
                    sources[2].as_slice(),
                ];
                // The original independently completed producer runs FIRST.
                let mut original = Vec::new();
                original
                    .try_reserve_exact(3)
                    .map_err(|_| Error::HostAllocation)?;
                for (format, source) in formats.into_iter().zip(raw) {
                    original.push(context.mmq_weights(format, source)?);
                }
                let references = [
                    read(&original[0])?,
                    read(&original[1])?,
                    read(&original[2])?,
                ];
                let mut original_cleanup = Ok(());
                for owner in original.into_iter().rev() {
                    let closed = owner.close();
                    if original_cleanup.is_ok() {
                        original_cleanup = closed;
                    }
                }
                original_cleanup?;
                let candidate = context.mmq_weight_triplet(formats, raw)?;
                let comparison: Result<()> = (|| {
                    for (index, owner) in candidate.iter().enumerate() {
                        let actual = read(owner)?;
                        mismatch |= actual != references[index];
                        compared += actual.len();
                        // Independent extent expectation includes actual Down padding.
                        mismatch |= actual[..sources[index].len()] != sources[index];
                        mismatch |= actual[sources[index].len()..].iter().any(|b| *b != 0);
                    }
                    Ok(())
                })();
                let cleanup = close_all(candidate);
                combine(comparison, cleanup)?;
                let baseline = context.allocated_bytes();
                let mut late = sources[2].clone();
                let block = formats[2].layout(1)?.block_bytes;
                let last = late.len() - block;
                late[last..last + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
                mismatch |= !matches!(
                    context.mmq_weight_triplet(formats, [raw[0], raw[1], &late]),
                    Err(Error::InvalidQ8Activation)
                );
                mismatch |= context.allocated_bytes() != baseline;
                guards += 1;
                mismatch |= !matches!(
                    context
                        .mmq_weight_triplet(formats, [raw[0], raw[1], &raw[2][..raw[2].len() - 1]]),
                    Err(Error::InvalidProjectionShape)
                );
                mismatch |= context.allocated_bytes() != baseline;
                guards += 1;
                mismatch |= !matches!(
                    context.mmq_weight_triplet([formats[2], formats[1], formats[2]], raw),
                    Err(Error::InvalidProjectionShape)
                );
                mismatch |= context.allocated_bytes() != baseline;
                guards += 1;
                let charged: usize = formats
                    .into_iter()
                    .map(|f| f.layout(1).map(|l| l.weight))
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .sum();
                let small = device.create_context(charged - 1)?;
                mismatch |= !matches!(
                    small.mmq_weight_triplet(formats, raw),
                    Err(Error::BudgetExceeded)
                );
                let small_allocated = small.allocated_bytes();
                small.close()?;
                mismatch |= small_allocated != 0;
                guards += 1;
                // All prior source refusals must allow a genuine valid upload.
                close_all(context.mmq_weight_triplet(formats, raw)?)?;
            }
            Ok((compared, guards))
        })();
        let allocated = context.allocated_bytes();
        let closed = context.close();
        let (compared, guards) = combine(operation, closed).expect("closed transport proof");
        assert_eq!(allocated, 0);
        assert!(!mismatch, "padded bytes/refusal admission differ");
        assert_eq!(guards, 8);
        assert_eq!(compared, 3_686_724);
        println!(
            "MMQ_TRIPLET compared_bytes={compared} guards={guards} allocated={allocated} exact=true"
        );
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "owned_gate_up_upload_gpu.rs"]
mod owned_gate_up_upload_gpu;

mod impl_tile;
mod asset_fn;
#[allow(unused_imports)]
pub(crate) use asset_fn::asset;
#[allow(unused_imports)]
use asset_fn::original_formats_asset;
#[allow(unused_imports)]
use asset_fn::bytes;
#[allow(unused_imports)]
use asset_fn::finite_f32;
mod impl_context;
mod release_triplet_fn;
#[allow(unused_imports)]
use release_triplet_fn::release_triplet;
mod impl_mmqexperiment;
mod impl_drop_for_mmqexperiment;
