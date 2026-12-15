//! Root-only GPU test of the whole-product GDN step boundary: the candidate step over whole Q/K/H/gate/beta
//! owners must equal the old marshalled step bit for bit, keep unused tails intact and refuse bad shapes and aliases.

use super::*;
use crate::{Device, Driver, GdnGates, GdnQkv, GdnStepProducts, GdnStepResult};
/// The expected output of the last pattern with the qk and h inputs it ran on.
type LastPattern = ([Vec<u8>; 2], Vec<u8>, Vec<u8>);
fn encode(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}
fn read_pair(next: &DeviceBuffer<'_>, output: &DeviceBuffer<'_>) -> Result<[Vec<u8>; 2]> {
    let mut state = vec![0; 3145728];
    let mut readout = vec![0; 24576];
    next.copy_to(&mut state)?;
    output.copy_to(&mut readout)?;
    Ok([state, readout])
}
fn count_difference(expected: &[Vec<u8>; 2], actual: &[Vec<u8>; 2]) -> u64 {
    expected
        .iter()
        .zip(actual)
        .map(|(x, y)| {
            x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0.iter()).filter(|(a, b)| a != b).count() as u64
        })
        .sum()
}
/// Allocate one buffer per size, in order; a failure drops the ones allocated so far.
fn allocate_all<'a, const N: usize>(context: &'a Context<'_>, sizes: [usize; N]) -> Result<[DeviceBuffer<'a>; N]> {
    let mut buffers = Vec::with_capacity(N);
    for size in sizes {
        buffers.push(context.allocate(size)?);
    }
    buffers.try_into().map_err(|_| Error::InvalidQwenShape)
}
fn signed_zero(i: usize) -> f32 {
    if i.is_multiple_of(2) { 0.0f32 } else { -0.0f32 }
}
/// The host inputs of one pattern: the state, the Q/K and H products, the gate and beta.
struct Host {
    state: Vec<u8>,
    qk: Vec<u8>,
    h: Vec<u8>,
    gate: Vec<u8>,
    beta: Vec<u8>,
}
impl Host {
    fn pattern(pattern: usize) -> Self {
        let state = encode(
            (0..786432usize).map(|i| if pattern == 0 { signed_zero(i) } else { ((i % 13) as f32 - 6.0) / 1024.0 }),
        );
        let qk = encode((0..10240usize).map(|i| {
            if i >= 4096 {
                17.0f32 + (i % 7) as f32
            } else if pattern == 0 {
                signed_zero(i)
            } else {
                ((i % 11) as f32 - 5.0) / 64.0
            }
        }));
        let h = encode((0..10240usize).map(|i| {
            if i < 4096 {
                -23.0f32 - (i % 9) as f32
            } else if pattern == 0 {
                signed_zero(i)
            } else {
                ((i % 29) as f32 - 14.0) / 32.0
            }
        }));
        let gate = encode((0..48usize).map(|i| -0.0625f32 * (1 + (i % 5)) as f32));
        let beta = encode((0..48usize).map(|i| 0.125f32 + (i % 7) as f32 / 16.0));
        Self { state, qk, h, gate, beta }
    }
}
fn has_nonfinite(pair: &[Vec<u8>; 2]) -> bool {
    pair.iter().any(|bytes| bytes.as_chunks::<4>().0.iter().any(|b| !f32::from_le_bytes(*b).is_finite()))
}
/// The operands of the boundary and the tally of its checks.
struct Rig<'a> {
    inputs: [DeviceBuffer<'a>; 5],
    uploaded: [DeviceBuffer<'a>; 5],
    outputs: [DeviceBuffer<'a>; 4],
    mismatches: u64,
    guards: u32,
}
impl<'a> Rig<'a> {
    fn allocate(context: &'a Context<'_>) -> Result<Self> {
        let inputs = allocate_all(context, [3145728, 40960, 40960, 192, 192])?;
        let uploaded = allocate_all(context, [8192, 8192, 24576, 192, 192])?;
        let outputs = allocate_all(context, [3145728, 24576, 3145728, 24576])?;
        Ok(Self { inputs, uploaded, outputs, mismatches: 0, guards: 0 })
    }
    /// Independent OLD marshaling FIRST from canonical host
    /// slices, not candidate handles or fitted expected math.
    fn old_expected(&mut self, context: &Context<'_>, host: &Host) -> Result<[Vec<u8>; 2]> {
        self.inputs[0].copy_from(&host.state)?;
        self.uploaded[0].copy_from(&host.qk[..8192])?;
        self.uploaded[1].copy_from(&host.qk[8192..16384])?;
        self.uploaded[2].copy_from(&host.h[16384..])?;
        self.uploaded[3].copy_from(&host.gate)?;
        self.uploaded[4].copy_from(&host.beta)?;
        let [next, output, _, _] = &mut self.outputs;
        let [u0, u1, u2, u3, u4] = &self.uploaded;
        let result = GdnStepResult { next_state: next, output };
        context.gdn_step_f32(
            &self.inputs[0],
            GdnQkv { q: u0, k: u1, v: u2 },
            GdnGates { gate: u3, beta: u4 },
            result,
        )?;
        read_pair(&self.outputs[0], &self.outputs[1])
    }
    /// The candidate step from the whole product owners.
    fn products_step(&mut self, context: &Context<'_>) -> Result<()> {
        let [_, _, next, output] = &mut self.outputs;
        let [i0, i1, i2, i3, i4] = &self.inputs;
        let products = GdnStepProducts { qk_normalized: i1, conv_activated: i2 };
        context.gdn_step_from_products_f32(
            i0,
            products,
            GdnGates { gate: i3, beta: i4 },
            GdnStepResult { next_state: next, output },
        )
    }
    fn candidate(&mut self, context: &Context<'_>, host: &Host) -> Result<[Vec<u8>; 2]> {
        self.inputs[1].copy_from(&host.qk)?;
        self.inputs[2].copy_from(&host.h)?;
        self.inputs[3].copy_from(&host.gate)?;
        self.inputs[4].copy_from(&host.beta)?;
        self.products_step(context)?;
        read_pair(&self.outputs[2], &self.outputs[3])
    }
    /// Two patterns, each against the old step; the expected output and products of the last one.
    fn patterns(&mut self, context: &Context<'_>) -> Result<LastPattern> {
        let mut last = None;
        for pattern in 0..2usize {
            let host = Host::pattern(pattern);
            let expected = self.old_expected(context, &host)?;
            self.mismatches += u64::from(has_nonfinite(&expected));
            let actual = self.candidate(context, &host)?;
            self.mismatches += count_difference(&expected, &actual);
            last = Some((expected, host.qk, host.h));
        }
        last.ok_or(Error::InvalidQwenShape)
    }
    /// Only unused portions are poisoned. The same original old
    /// expected output proves exact fixed subrange association.
    fn poisoned_tails(&mut self, context: &Context<'_>, last: LastPattern) -> Result<()> {
        let (expected, mut qk, mut h) = last;
        for bytes in qk[16384..].as_chunks_mut::<4>().0.iter_mut() {
            bytes.copy_from_slice(&f32::NAN.to_le_bytes());
        }
        for bytes in h[..16384].as_chunks_mut::<4>().0.iter_mut() {
            bytes.copy_from_slice(&f32::INFINITY.to_le_bytes());
        }
        self.inputs[1].copy_from(&qk)?;
        self.inputs[2].copy_from(&h)?;
        self.products_step(context)?;
        self.mismatches += count_difference(&expected, &read_pair(&self.outputs[2], &self.outputs[3])?);
        Ok(())
    }
    /// New whole-owner admission must reject both full shape gaps
    /// before writing either next-state or readout candidate.
    fn shape_gaps(&mut self, context: &Context<'_>) -> Result<()> {
        let bad = context.allocate(40956)?;
        let operation = self.refuse_shape(context, &bad);
        combine(operation, bad.release())?;
        self.guards += 2;
        Ok(())
    }
    fn refuse_shape(&mut self, context: &Context<'_>, bad: &DeviceBuffer<'_>) -> Result<()> {
        let [_, _, next, output] = &mut self.outputs;
        let [i0, i1, i2, i3, i4] = &self.inputs;
        let gates = GdnGates { gate: i3, beta: i4 };
        let bad_qk = GdnStepProducts { qk_normalized: bad, conv_activated: i2 };
        let result = GdnStepResult { next_state: next, output };
        if context.gdn_step_from_products_f32(i0, bad_qk, gates, result) != Err(Error::InvalidQwenShape) {
            self.mismatches += 1;
        }
        let bad_h = GdnStepProducts { qk_normalized: i1, conv_activated: bad };
        let result = GdnStepResult { next_state: next, output };
        if context.gdn_step_from_products_f32(i0, bad_h, gates, result) != Err(Error::InvalidQwenShape) {
            self.mismatches += 1;
        }
        Ok(())
    }
    fn foreign_context(&mut self, context: &Context<'_>, device: &Device<'_>) -> Result<()> {
        let foreign_context = device.create_context(1024 * 1024)?;
        let foreign = foreign_context.allocate(40960)?;
        let operation = self.refuse_foreign(context, &foreign);
        let operation = combine(operation, foreign.release());
        combine(operation, foreign_context.close())?;
        self.guards += 1;
        Ok(())
    }
    fn refuse_foreign(&mut self, context: &Context<'_>, foreign: &DeviceBuffer<'_>) -> Result<()> {
        let [_, _, next, output] = &mut self.outputs;
        let [i0, _, i2, i3, i4] = &self.inputs;
        let products = GdnStepProducts { qk_normalized: foreign, conv_activated: i2 };
        let result = GdnStepResult { next_state: next, output };
        let refused = context.gdn_step_from_products_f32(i0, products, GdnGates { gate: i3, beta: i4 }, result);
        if refused != Err(Error::ContextMismatch) {
            self.mismatches += 1;
        }
        Ok(())
    }
    /// Safe public mutable references cannot express state==next.
    /// Test the SAME private whole-owner admission with duplicated
    /// actual immutable owner refs; no forged buffer or launch.
    fn alias_guard(&mut self, context: &Context<'_>) {
        let mut whole = Operation::GdnStep.layout();
        whole.bytes = [3145728, 40960, 40960, 192, 192, 3145728, 24576, 0, 0];
        whole.align = [4; 9];
        whole.count = 7;
        whole.outputs = 0b1100000;
        let [i0, i1, i2, i3, i4] = &self.inputs;
        let request = Admission {
            operation: Operation::GdnStep,
            layout: Ok(whole),
            asset: qwen_ffi::asset(Operation::GdnStep),
            epsilon: 0.0,
            in_place: false,
        };
        let alias = admission(context, &[i0, i1, i2, i3, i4, i0, &self.outputs[3]], request);
        self.mismatches += u64::from(!matches!(alias, Err(Error::OutputAliasesInput)));
        self.guards += 1;
    }
    fn run_checks(&mut self, context: &Context<'_>, device: &Device<'_>) -> Result<()> {
        let last = self.patterns(context)?;
        self.poisoned_tails(context, last)?;
        let before = read_pair(&self.outputs[2], &self.outputs[3])?;
        self.shape_gaps(context)?;
        self.foreign_context(context, device)?;
        self.alias_guard(context);
        self.mismatches += u64::from(read_pair(&self.outputs[2], &self.outputs[3])? != before);
        Ok(())
    }
}
/// Allocate the operands, run every check and attempt every owned release even after any primary refusal.
fn with_rig(context: &Context<'_>, device: &Device<'_>) -> Result<(u64, u32)> {
    let mut rig = Rig::allocate(context)?;
    let operation = rig.run_checks(context, device);
    let (mismatches, guards) = (rig.mismatches, rig.guards);
    let mut cleanup = Ok(());
    for buffer in rig.outputs.into_iter().chain(rig.uploaded).chain(rig.inputs) {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup).map(|()| (mismatches, guards))
}
#[test]
#[ignore = "Root-only new GDN whole-product transport boundary"]
fn original_first_gdn_full_products_exact_and_whole_owner_guards() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_PRODUCTS").as_deref(), Ok("yes"));
    let driver = Driver::load().expect("installed driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(24 * 1024 * 1024).expect("bounded context");
    let result = with_rig(&context, &device);
    let allocated = context.allocated_bytes();
    let result = combine(result, context.close());
    let (mismatches, guards) = result.expect("completed changed GDN boundary and cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(mismatches, 0);
    assert_eq!(guards, 4);
    eprintln!(
        "GDN_PRODUCTS PASS finite_words=1585152 unused_tail_words=792576 exact_words=2377728 old_first=true \
         next_state_and_readout=true guards={guards} allocated0=true"
    );
}
