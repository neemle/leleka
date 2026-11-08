//! The Root-only actual-GPU proof of the lossless selected-KV transport (moved out of `qsa_selected_kv.rs` by
//! STRA-338; the test id `selected_kv_installed::original_first_selected_kv_bytes_attention_reorder_refusals_cleanup`
//! is unchanged).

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
/// Each max-width cell has a unique finite first-halfword witness.
fn max_packed(order: &[usize], seed: u16) -> Vec<u8> {
    order
        .iter()
        .flat_map(|&cell| {
            (0..512).flat_map(move |lane| {
                let bits = (0x2000u16 + cell as u16 + seed) | if lane % 2 == 0 { 0 } else { 0x8000 };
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

/// What the proof counts: compared bytes and f32 words, differences among them, and refusals that held.
#[derive(Default)]
struct Tally {
    differences: usize,
    compared: usize,
    guards: usize,
}

/// The actual device and context, and the query every phase attends.
struct Env<'a> {
    device: &'a Device<'a>,
    context: &'a Context<'a>,
    query: Vec<u8>,
}

/// The owners the proof keeps across its phases; `finish` releases them.
struct Proof<'a> {
    env: Env<'a>,
    buffers: Vec<DeviceBuffer<'a>>,
    workspace: Option<QsaSelectedKvWorkspace<'a>>,
    tally: Tally,
}

impl<'a> Proof<'a> {
    fn new(device: &'a Device<'a>, context: &'a Context<'a>) -> Self {
        let query: Vec<u8> = (0..6144)
            .flat_map(|i| if i % 3 == 0 { 0.125f32.to_le_bytes() } else { (-0.125f32).to_le_bytes() })
            .collect();
        Self { env: Env { device, context, query }, buffers: Vec::new(), workspace: None, tally: Tally::default() }
    }

    fn run(&mut self) -> Result<()> {
        self.setup_buffers()?;
        self.refuse_small_budget()?;
        // Original attention FIRST, exact independently packed full-cell order.
        for (layer, misses, selected, seed) in [
            (0u32, vec![0u32, 17, 2050], vec![2050u32, 0, 17], 0usize),
            (0, vec![], vec![17, 2050, 0], 0),
            (0, vec![17], vec![17, 0, 2050], 1),
            (11, vec![0, 17, 2050], vec![0, 17, 2050], 2),
        ] {
            self.run_case(layer, (&misses, &selected), seed)?;
        }
        // Max-width phase runs AFTER all uninitialized-slot refusals above.
        self.run_max_width()
    }

    fn setup_buffers(&mut self) -> Result<()> {
        self.buffers.push(upload(self.env.context, &self.env.query)?);
        self.buffers.push(self.env.context.allocate(24576)?);
        self.buffers.push(self.env.context.allocate(24576)?);
        Ok(())
    }

    fn refuse_small_budget(&mut self) -> Result<()> {
        let small = self.env.device.create_context(TOTAL + RESERVE - 1)?;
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
        self.tally.guards += 1;
        Ok(())
    }

    /// The original attention over `keys` and `values` (`width` cells) into the reference output, which is read back.
    fn reference_output(&mut self, images: (&[u8], &[u8]), width: u32) -> Result<Vec<u8>> {
        let key = upload(self.env.context, images.0)?;
        let value = upload(self.env.context, images.1)?;
        let (query_owner, output_owner) = self.buffers.split_at_mut(1);
        let reference = self.env.context.qsa_attend(
            &query_owner[0],
            crate::QsaPackedKv { key: &key, value: &value },
            &mut output_owner[0],
            width,
        );
        let cleanup = combine(key.release(), value.release());
        combine(reference, cleanup)?;
        read(&self.buffers[1], 24576)
    }

    fn run_case(&mut self, layer: u32, slots: (&[u32], &[u32]), seed: usize) -> Result<()> {
        let (misses, selected) = slots;
        let (keys, values) = case_images(layer, selected, seed);
        let expected = self.reference_output((&keys, &values), selected.len() as u32)?;
        if self.workspace.is_none() {
            self.workspace = Some(self.env.context.qsa_selected_kv_workspace()?);
        }
        let owner = self.workspace.as_mut().ok_or(Error::ContextPoisoned)?;
        let miss_ids: Vec<usize> = misses.iter().map(|n| *n as usize).collect();
        let (miss_k, miss_v) = (packed(&miss_ids, seed), packed(&miss_ids, seed + 7));
        let products = owner.prepare(layer, QsaKvMisses { slots: misses, keys: &miss_k, values: &miss_v }, selected)?;
        compare_prefixes(self.env.context, &products, (&keys, &values), &mut self.tally)?;
        let prior_output = attend_and_refuse(&self.env, &products, &mut self.buffers, &mut self.tally)?;
        check_output_unchanged(&self.buffers[2], (&prior_output, &expected), &mut self.tally)?;
        drop(products);
        refuse_bad_prepares(self.env.context, owner, layer, &mut self.tally)
    }

    fn run_max_width(&mut self) -> Result<()> {
        // Original full-width attention FIRST with independent reverse order.
        let misses: Vec<u32> = (0..2051u32).collect();
        let selected: Vec<u32> = misses.iter().copied().rev().collect();
        let selected_ids: Vec<usize> = selected.iter().map(|n| *n as usize).collect();
        let missing_ids: Vec<usize> = misses.iter().map(|n| *n as usize).collect();
        let keys = max_packed(&selected_ids, 3);
        let values = max_packed(&selected_ids, 10);
        let expected_output = self.reference_output((&keys, &values), 2051)?;
        let owner = self.workspace.as_mut().ok_or(Error::ContextPoisoned)?;
        let generation = owner.generation;
        let (miss_keys, miss_values) = (max_packed(&missing_ids, 3), max_packed(&missing_ids, 10));
        let products =
            owner.prepare(11, QsaKvMisses { slots: &misses, keys: &miss_keys, values: &miss_values }, &selected)?;
        if products.width() != 2051 || products.generation() != generation + 1 {
            return Err(Error::InvalidDriverValue("QSA max-width witness"));
        }
        compare_prefixes(self.env.context, &products, (&keys, &values), &mut self.tally)?;
        let (query_owner, output_owner) = self.buffers.split_at_mut(2);
        products.attend(&query_owner[0], &mut output_owner[0])?;
        let actual_output = read(&output_owner[0], 24576)?;
        tally_output(&expected_output, &actual_output, "QSA max-width finite output", &mut self.tally)?;
        drop(products);
        Ok(())
    }

    /// Close the workspace, release every buffer, and hand back the cleanup result with the counts.
    fn finish(mut self) -> (Result<()>, Tally) {
        let mut cleanup = self.workspace.take().map_or(Ok(()), QsaSelectedKvWorkspace::close);
        for buffer in self.buffers.drain(..) {
            cleanup = combine(cleanup, buffer.release());
        }
        (cleanup, self.tally)
    }
}

/// The key and value images of the selected slots in selection order, each cell packed by the seed it was uploaded
/// with.
fn case_images(layer: u32, selected: &[u32], seed: usize) -> (Vec<u8>, Vec<u8>) {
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
        keys[j * CELL..(j + 1) * CELL].copy_from_slice(&packed(&[slot as usize], old_seed));
        values[j * CELL..(j + 1) * CELL].copy_from_slice(&packed(&[slot as usize], old_seed + 7));
    }
    (keys, values)
}

/// The prefix of the key (2) and value (3) stages equals the uploaded images byte for byte.
fn compare_prefixes(
    context: &Context<'_>,
    products: &QsaSelectedKvProducts<'_, '_>,
    images: (&[u8], &[u8]),
    tally: &mut Tally,
) -> Result<()> {
    let h = products.workspace.handles()?;
    for (index, expected) in [(2, images.0), (3, images.1)] {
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
        tally.differences += actual.iter().zip(expected).filter(|(a, b)| a != b).count();
        tally.compared += expected.len();
    }
    Ok(())
}

/// Attend with the actual independent query/output owners (no forged product factory), then show that a wrong shape,
/// an aliased output and a foreign-context query are refused. Returns the output as it stood before the refusals.
fn attend_and_refuse(
    env: &Env<'_>,
    products: &QsaSelectedKvProducts<'_, '_>,
    buffers: &mut [DeviceBuffer<'_>],
    tally: &mut Tally,
) -> Result<Vec<u8>> {
    let (left, right) = buffers.split_at_mut(2);
    products.attend(&left[0], &mut right[0])?;
    let prior_output = read(&right[0], 24576)?;
    refuse_wrong_shape(env.context, products, &left[0], tally)?;
    refuse_alias(products, (&left[0], &mut right[0]), tally)?;
    refuse_foreign(env, products, &mut right[0], tally)?;
    Ok(prior_output)
}

fn refuse_wrong_shape(
    context: &Context<'_>,
    products: &QsaSelectedKvProducts<'_, '_>,
    query: &DeviceBuffer<'_>,
    tally: &mut Tally,
) -> Result<()> {
    let mut wrong = context.allocate(4)?;
    let refused = products.attend(query, &mut wrong);
    let release = wrong.release();
    if !matches!(refused, Err(Error::InvalidQwenShape)) {
        return Err(Error::InvalidDriverValue("QSA shape guard"));
    }
    release?;
    tally.guards += 1;
    Ok(())
}

fn refuse_alias(
    products: &QsaSelectedKvProducts<'_, '_>,
    io: (&DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    tally: &mut Tally,
) -> Result<()> {
    let (query, output) = io;
    let previous = output.handle;
    let alias = RestoreHandle { buffer: output, previous };
    alias.buffer.handle = query.handle;
    if !matches!(products.attend(query, &mut *alias.buffer), Err(Error::OutputAliasesInput)) {
        return Err(Error::InvalidDriverValue("QSA alias guard"));
    }
    tally.guards += 1;
    Ok(())
}

fn refuse_foreign(
    env: &Env<'_>,
    products: &QsaSelectedKvProducts<'_, '_>,
    output: &mut DeviceBuffer<'_>,
    tally: &mut Tally,
) -> Result<()> {
    let foreign = env.device.create_context(1024 * 1024)?;
    let foreign_query = upload(&foreign, &env.query)?;
    let refusal = products.attend(&foreign_query, output);
    let released = foreign_query.release();
    let allocated = foreign.allocated_bytes();
    let closed = foreign.close();
    if !matches!(refusal, Err(Error::ContextMismatch)) || allocated != 0 {
        return Err(Error::InvalidDriverValue("QSA foreign guard"));
    }
    released?;
    closed?;
    tally.guards += 1;
    Ok(())
}

/// The output after the refusals is the output before them, and every word of it is finite and counted.
fn check_output_unchanged(output: &DeviceBuffer<'_>, outputs: (&[u8], &[u8]), tally: &mut Tally) -> Result<()> {
    let (prior_output, expected) = outputs;
    let actual = read(output, 24576)?;
    if actual != prior_output {
        return Err(Error::InvalidDriverValue("QSA refused output mutation"));
    }
    tally_output(expected, &actual, "QSA full output finite", tally)
}

/// Every output word is finite; count the words that differ from the reference and the words compared.
fn tally_output(expected: &[u8], actual: &[u8], finite_error: &'static str, tally: &mut Tally) -> Result<()> {
    let (expected_words, actual_words) = (expected.as_chunks::<4>().0, actual.as_chunks::<4>().0);
    if expected_words.iter().chain(actual_words.iter()).any(|b| !f32::from_le_bytes(*b).is_finite()) {
        return Err(Error::InvalidDriverValue(finite_error));
    }
    tally.differences += actual_words.iter().zip(expected_words).filter(|(a, b)| a != b).count();
    tally.compared += 6144;
    Ok(())
}

/// Bad requests are refused before any write: the generation, the charge and the failed flag stay as they were.
fn refuse_bad_prepares(
    context: &Context<'_>,
    owner: &mut QsaSelectedKvWorkspace<'_>,
    layer: u32,
    tally: &mut Tally,
) -> Result<()> {
    let generation = owner.generation;
    let charged = context.allocated_bytes();
    for refused in [
        owner.prepare(12, QsaKvMisses::default(), &[0]).is_err(),
        owner.prepare(layer, QsaKvMisses::default(), &[0, 0]).is_err(),
        owner.prepare(layer, QsaKvMisses { slots: &[0, 0], keys: &[0; 2048], values: &[0; 2048] }, &[0]).is_err(),
        owner.prepare(layer, QsaKvMisses::default(), &[2051]).is_err(),
        owner.prepare(layer, QsaKvMisses::default(), &[18]).is_err(),
        owner.prepare(layer, QsaKvMisses { slots: &[0], keys: &[0; 1023], values: &[0; 1023] }, &[0]).is_err(),
    ] {
        if !refused {
            return Err(Error::InvalidDriverValue("QSA guard accepted"));
        }
        tally.guards += 1;
    }
    refuse_nonfinite_prepare(owner, layer, tally)?;
    if owner.generation != generation || context.allocated_bytes() != charged || owner.is_failed() {
        return Err(Error::InvalidDriverValue("QSA prewrite mutation"));
    }
    Ok(())
}

fn refuse_nonfinite_prepare(owner: &mut QsaSelectedKvWorkspace<'_>, layer: u32, tally: &mut Tally) -> Result<()> {
    let mut nonfinite = vec![0; 1024];
    nonfinite[510..512].copy_from_slice(&0x7e00u16.to_le_bytes());
    if owner.prepare(layer, QsaKvMisses { slots: &[0], keys: &nonfinite, values: &[0; 1024] }, &[0]).is_ok() {
        return Err(Error::InvalidDriverValue("QSA nonfinite accepted"));
    }
    tally.guards += 1;
    Ok(())
}

#[test]
#[ignore = "Root only; exact new asset, one lossless changed transport proof"]
fn original_first_selected_kv_bytes_attention_reorder_refusals_cleanup() {
    if std::env::var("LELEKA_STRA172_RUN_QSA_SELECTED_KV").as_deref() != Ok("yes") {
        return;
    }
    let driver = Driver::load().expect("actual CUDA library");
    let device = driver.device(0).expect("actual device");
    let context = device.create_context(256 * 1024 * 1024).expect("bounded actual context");
    let mut proof = Proof::new(&device, &context);
    let operation = proof.run();
    let (cleanup, tally) = proof.finish();
    let sync = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = context.close();
    operation.expect("new transport operation");
    cleanup.expect("all owner cleanup");
    sync.expect("final sync");
    closed.expect("context close");
    assert_eq!(allocated, 0);
    assert_eq!(tally.differences, 0);
    let (compared, guards) = (tally.compared, tally.guards);
    println!(
        "QSA_SELECTED_KV_COMPLETE compared_bytes_and_f32_words={compared} different=0 guards={guards} allocated=0"
    );
}
