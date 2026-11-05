//! Fixed lossless byte transport. Runtime, not this driver, authenticates page provenance.
use super::*;
use crate::qwen_ffi::{self, Operation};

const CELLS: usize = 2051;
const LAYERS: usize = 12;
const CELL: usize = 1024;
const PACKED: usize = CELLS * CELL;
const CACHE: usize = LAYERS * PACKED;
const MAP: usize = CELLS * 4;
const SIZES: [usize; 8] = [CACHE, CACHE, PACKED, PACKED, PACKED, PACKED, MAP, MAP];
const TOTAL: usize = 58_822_680;
const RESERVE: usize = 128 * 1024 * 1024;
const PTX: &[u8] = concat!(include_str!("qsa_selected_kv.ptx"), "\0").as_bytes();
// Root replaces these ONLY after real offline NVCC output is pinned in a new derivative.
const PTX_SHA: Option<[u8; 32]> = Some([
    79, 42, 210, 4, 16, 155, 221, 151, 74, 124, 150, 93, 8, 217, 6, 74, 245, 39, 86, 177, 246, 252,
    21, 2, 127, 71, 125, 226, 253, 136, 63, 146,
]);
const PTX_BYTES: Option<usize> = Some(3842);

/// Eight fixed allocations, exclusive current-generation products, no public raw carrier.
pub struct QsaSelectedKvWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 8],
    modules: [Option<ffi::ModuleHandle>; 2],
    functions: Option<[ffi::FunctionHandle; 3]>,
    initialized: Vec<bool>,
    generation: u64,
    failed: Cell<bool>,
}

pub struct QsaSelectedKvProducts<'lease, 'ctx> {
    workspace: &'lease mut QsaSelectedKvWorkspace<'ctx>,
    width: u32,
    generation: u64,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod selected_kv_installed {
    use super::*;
    struct RestoreHandle<'a, 'ctx> {
        buffer: &'a mut DeviceBuffer<'ctx>,
        previous: Option<ffi::BufferHandle>,
    }
    impl Drop for RestoreHandle<'_, '_> {
        fn drop(&mut self) {
            self.buffer.handle = self.previous;
        }
    }
    fn packed(order: &[usize], seed: usize) -> Vec<u8> {
        order
            .iter()
            .flat_map(|&cell| {
                (0..512).flat_map(move |i| {
                    let bits = match (i + cell + seed) % 5 {
                        0 => 0x8000u16,
                        1 => 0x0000,
                        2 => 0x3000,
                        3 => 0xb000,
                        _ => 0x3400,
                    };
                    bits.to_le_bytes()
                })
            })
            .collect()
    }
    fn upload<'ctx>(context: &'ctx Context<'ctx>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
        let mut buffer = context.allocate(bytes.len())?;
        if let Err(error) = buffer.copy_from(bytes) {
            return combine(Err(error), buffer.release());
        }
        Ok(buffer)
    }
    fn read(buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<Vec<u8>> {
        let mut output = vec![0; bytes];
        buffer.copy_to(&mut output)?;
        Ok(output)
    }
    #[test]
    #[ignore = "Root only; exact new asset, one lossless changed transport proof"]
    fn original_first_selected_kv_bytes_attention_reorder_refusals_cleanup() {
        if std::env::var("LELEKA_STRA172_RUN_QSA_SELECTED_KV").as_deref() != Ok("yes") {
            return;
        }
        let driver = Driver::load().expect("actual CUDA library");
        let device = driver.device(0).expect("actual device");
        let context = device
            .create_context(256 * 1024 * 1024)
            .expect("bounded actual context");
        let mut buffers = Vec::new();
        let mut workspace = None;
        let mut differences = 0usize;
        let mut compared = 0usize;
        let mut guards = 0usize;
        let operation: Result<()> = (|| {
            let query: Vec<u8> = (0..6144)
                .flat_map(|i| {
                    if i % 3 == 0 {
                        0.125f32.to_le_bytes()
                    } else {
                        (-0.125f32).to_le_bytes()
                    }
                })
                .collect();
            buffers.push(upload(&context, &query)?);
            buffers.push(context.allocate(24576)?);
            buffers.push(context.allocate(24576)?);
            let small = device.create_context(TOTAL + RESERVE - 1)?;
            let refused = small.qsa_selected_kv_workspace();
            if !matches!(refused, Err(Error::BudgetExceeded)) {
                return Err(Error::InvalidDriverValue("QSA budget guard"));
            }
            drop(refused);
            let small_allocated = small.allocated_bytes();
            small.close()?;
            if small_allocated != 0 {
                return Err(Error::InvalidDriverValue("QSA refused budget allocation"));
            }
            guards += 1;
            // Original attention FIRST, exact independently packed full-cell order.
            for (layer, misses, selected, seed) in [
                (0u32, vec![0u32, 17, 2050], vec![2050u32, 0, 17], 0usize),
                (0, vec![], vec![17, 2050, 0], 0),
                (0, vec![17], vec![17, 0, 2050], 1),
                (11, vec![0, 17, 2050], vec![0, 17, 2050], 2),
            ] {
                let ids: Vec<usize> = selected.iter().map(|n| *n as usize).collect();
                let mut keys = packed(&ids, 0);
                let mut values = packed(&ids, 0);
                for (j, &slot) in selected.iter().enumerate() {
                    let old_seed = if layer == 11 {
                        2
                    } else if slot == 17 && seed == 1 {
                        1
                    } else {
                        0
                    };
                    keys[j * CELL..(j + 1) * CELL]
                        .copy_from_slice(&packed(&[slot as usize], old_seed));
                    values[j * CELL..(j + 1) * CELL]
                        .copy_from_slice(&packed(&[slot as usize], old_seed + 7));
                }
                let key = upload(&context, &keys)?;
                let value = upload(&context, &values)?;
                let (query_owner, output_owner) = buffers.split_at_mut(1);
                let reference = context.qsa_attend(
                    &query_owner[0],
                    &key,
                    &value,
                    &mut output_owner[0],
                    selected.len() as u32,
                );
                let cleanup = combine(key.release(), value.release());
                combine(reference, cleanup)?;
                let expected = read(&buffers[1], 24576)?;
                if workspace.is_none() {
                    workspace = Some(context.qsa_selected_kv_workspace()?);
                }
                let owner = workspace.as_mut().ok_or(Error::ContextPoisoned)?;
                let miss_ids: Vec<usize> = misses.iter().map(|n| *n as usize).collect();
                let (miss_k, miss_v) = (packed(&miss_ids, seed), packed(&miss_ids, seed + 7));
                let products = owner.prepare(layer, &misses, &miss_k, &miss_v, &selected)?;
                let h = products.workspace.handles()?;
                for (index, expected) in [(2, &keys), (3, &values)] {
                    let mut actual = vec![0; expected.len()];
                    let prefix = h[index].checked_subspan(PACKED, 0, actual.len())?;
                    let guard = context.enter()?;
                    let copy = context.driver.api.copy_to(prefix, &mut actual);
                    let sync = context.driver.api.synchronize();
                    let pop = guard.finish();
                    if sync.is_err() || pop.is_err() {
                        context.poisoned.set(true);
                        std::mem::forget(actual);
                        return combine(combine(copy, sync), pop);
                    }
                    combine(combine(copy, sync), pop)?;
                    differences += actual.iter().zip(expected).filter(|(a, b)| a != b).count();
                    compared += expected.len();
                }
                // Actual independent query/output owners, no forged product factory.
                let (left, right) = buffers.split_at_mut(2);
                products.attend(&left[0], &mut right[0])?;
                let prior_output = read(&right[0], 24576)?;
                let mut wrong = context.allocate(4)?;
                let refused = products.attend(&left[0], &mut wrong);
                let release = wrong.release();
                if !matches!(refused, Err(Error::InvalidQwenShape)) {
                    return Err(Error::InvalidDriverValue("QSA shape guard"));
                }
                release?;
                guards += 1;
                {
                    let previous = right[0].handle;
                    let alias = RestoreHandle {
                        buffer: &mut right[0],
                        previous,
                    };
                    alias.buffer.handle = left[0].handle;
                    if !matches!(
                        products.attend(&left[0], &mut *alias.buffer),
                        Err(Error::OutputAliasesInput)
                    ) {
                        return Err(Error::InvalidDriverValue("QSA alias guard"));
                    }
                    guards += 1;
                }
                let foreign = device.create_context(1024 * 1024)?;
                let foreign_query = upload(&foreign, &query)?;
                let refusal = products.attend(&foreign_query, &mut right[0]);
                let released = foreign_query.release();
                let allocated = foreign.allocated_bytes();
                let closed = foreign.close();
                if !matches!(refusal, Err(Error::ContextMismatch)) || allocated != 0 {
                    return Err(Error::InvalidDriverValue("QSA foreign guard"));
                }
                released?;
                closed?;
                guards += 1;
                let actual = read(&right[0], 24576)?;
                if actual != prior_output {
                    return Err(Error::InvalidDriverValue("QSA refused output mutation"));
                }
                if expected
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .chain(actual.as_chunks::<4>().0.iter())
                    .any(|b| !f32::from_le_bytes(*b).is_finite())
                {
                    return Err(Error::InvalidDriverValue("QSA full output finite"));
                }
                differences += actual
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(expected.as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                compared += 6144;
                drop(products);
                let generation = owner.generation;
                let charged = context.allocated_bytes();
                for refused in [
                    owner.prepare(12, &[], &[], &[], &[0]).is_err(),
                    owner.prepare(layer, &[], &[], &[], &[0, 0]).is_err(),
                    owner
                        .prepare(layer, &[0, 0], &vec![0; 2048], &vec![0; 2048], &[0])
                        .is_err(),
                    owner.prepare(layer, &[], &[], &[], &[2051]).is_err(),
                    owner.prepare(layer, &[], &[], &[], &[18]).is_err(),
                    owner
                        .prepare(layer, &[0], &vec![0; 1023], &vec![0; 1023], &[0])
                        .is_err(),
                ] {
                    if !refused {
                        return Err(Error::InvalidDriverValue("QSA guard accepted"));
                    }
                    guards += 1;
                }
                let mut nonfinite = vec![0; 1024];
                nonfinite[510..512].copy_from_slice(&0x7e00u16.to_le_bytes());
                if owner
                    .prepare(layer, &[0], &nonfinite, &vec![0; 1024], &[0])
                    .is_ok()
                {
                    return Err(Error::InvalidDriverValue("QSA nonfinite accepted"));
                }
                guards += 1;
                if owner.generation != generation
                    || context.allocated_bytes() != charged
                    || owner.is_failed()
                {
                    return Err(Error::InvalidDriverValue("QSA prewrite mutation"));
                }
            }
            // Max-width phase runs AFTER all uninitialized-slot refusals above.
            // Original full-width attention FIRST with independent reverse order.
            let misses: Vec<u32> = (0..2051u32).collect();
            let selected: Vec<u32> = misses.iter().copied().rev().collect();
            let selected_ids: Vec<usize> = selected.iter().map(|n| *n as usize).collect();
            let missing_ids: Vec<usize> = misses.iter().map(|n| *n as usize).collect();
            // Each max-width cell has a unique finite first-halfword witness.
            let max_packed = |order: &[usize], seed: u16| -> Vec<u8> {
                order
                    .iter()
                    .flat_map(|&cell| {
                        (0..512).flat_map(move |lane| {
                            let bits = (0x2000u16 + cell as u16 + seed)
                                | if lane % 2 == 0 { 0 } else { 0x8000 };
                            bits.to_le_bytes()
                        })
                    })
                    .collect()
            };
            let keys = max_packed(&selected_ids, 3);
            let values = max_packed(&selected_ids, 10);
            let key = upload(&context, &keys)?;
            let value = upload(&context, &values)?;
            let (query_owner, output_owner) = buffers.split_at_mut(1);
            let reference =
                context.qsa_attend(&query_owner[0], &key, &value, &mut output_owner[0], 2051);
            let released = combine(key.release(), value.release());
            combine(reference, released)?;
            let expected_output = read(&buffers[1], 24576)?;
            let owner = workspace.as_mut().ok_or(Error::ContextPoisoned)?;
            let generation = owner.generation;
            let products = owner.prepare(
                11,
                &misses,
                &max_packed(&missing_ids, 3),
                &max_packed(&missing_ids, 10),
                &selected,
            )?;
            if products.width() != 2051 || products.generation() != generation + 1 {
                return Err(Error::InvalidDriverValue("QSA max-width witness"));
            }
            let handles = products.workspace.handles()?;
            for (index, expected) in [(2, &keys), (3, &values)] {
                let mut actual = vec![0; expected.len()];
                let prefix = handles[index].checked_subspan(PACKED, 0, actual.len())?;
                let guard = context.enter()?;
                let copy = context.driver.api.copy_to(prefix, &mut actual);
                let sync = context.driver.api.synchronize();
                let pop = guard.finish();
                if sync.is_err() || pop.is_err() {
                    context.poisoned.set(true);
                    std::mem::forget(actual);
                    return combine(combine(copy, sync), pop);
                }
                combine(combine(copy, sync), pop)?;
                differences += actual.iter().zip(expected).filter(|(a, b)| a != b).count();
                compared += expected.len();
            }
            let (query_owner, output_owner) = buffers.split_at_mut(2);
            products.attend(&query_owner[0], &mut output_owner[0])?;
            let actual_output = read(&output_owner[0], 24576)?;
            if expected_output
                .as_chunks::<4>()
                .0
                .iter()
                .chain(actual_output.as_chunks::<4>().0.iter())
                .any(|b| !f32::from_le_bytes(*b).is_finite())
            {
                return Err(Error::InvalidDriverValue("QSA max-width finite output"));
            }
            differences += actual_output
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected_output.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            compared += 6144;
            drop(products);
            Ok(())
        })();
        let mut cleanup = workspace
            .take()
            .map_or(Ok(()), QsaSelectedKvWorkspace::close);
        drop(workspace);
        for buffer in buffers.drain(..) {
            cleanup = combine(cleanup, buffer.release());
        }
        drop(buffers);
        let sync = context.synchronize();
        let allocated = context.allocated_bytes();
        let closed = context.close();
        operation.expect("new transport operation");
        cleanup.expect("all owner cleanup");
        sync.expect("final sync");
        closed.expect("context close");
        assert_eq!(allocated, 0);
        assert_eq!(differences, 0);
        println!(
            "QSA_SELECTED_KV_COMPLETE compared_bytes_and_f32_words={compared} different=0 guards={guards} allocated=0"
        );
    }
}

mod asset_fn;
#[allow(unused_imports)]
pub(crate) use asset_fn::asset;
mod impl_qsaselectedkvworkspace;
mod impl_drop_for_qsaselectedkvworkspace;
#[allow(unused_imports)]
use impl_drop_for_qsaselectedkvworkspace::owned_bytes;
#[allow(unused_imports)]
use impl_drop_for_qsaselectedkvworkspace::slot_bytes;
