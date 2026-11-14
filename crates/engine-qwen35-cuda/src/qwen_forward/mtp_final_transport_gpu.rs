//! Independent original re-upload chain versus invocation-local final transport.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    Bf16ProjectionShape, Candidate, Cell, Context, DeviceBuffer, Error, FINAL_PEAK, Finite, Inputs, Rc, Result, Role,
    Transport, at, compose, download, driver_error,
};
#[cfg(test)]
use super::{Observations, compose_observed};
use crate::qwen_forward::qsa_index::{upload, upload_bytes};
use leleka_cuda_driver::{Device, Driver};

fn bf16(rows: usize, columns: usize, seed: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|r| {
            (0..columns).flat_map(move |c| {
                let x = ((r + 3 * c + seed) % 17) as f32 / 4096. - 8. / 4096.;
                ((x.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
fn source(n: usize, modulus: usize, center: f32, divisor: f32, zero: bool) -> Vec<f32> {
    (0..n)
        .map(
            |i| {
                if zero {
                    if i.is_multiple_of(2) { -0. } else { 0. }
                } else {
                    ((i % modulus) as f32 - center) / divisor
                }
            },
        )
        .collect()
}
fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word {i}");
    }
}
fn original(ctx: &Context<'_>, matrices: [&DeviceBuffer<'_>; 3], inputs: Inputs<'_>) -> Vec<Box<[f32]>> {
    // Qualified original kernels with the original host readback/re-upload at
    // every boundary. This never calls the candidate transport or host math.
    let mut trace = vec![original_residual(ctx, inputs)];
    trace.push(original_normalized(ctx, matrices[0], &trace[0]));
    trace.push(original_down(ctx, matrices[1], &trace[1]));
    trace.push(original_activated(ctx, &trace[2]));
    trace.push(original_gates(ctx, matrices[2], &trace[3]));
    let (products, mixed) = original_final(ctx, &trace[1], &trace[4]);
    trace.push(products);
    trace.push(mixed);
    trace
}
fn original_residual(ctx: &Context<'_>, inputs: Inputs<'_>) -> Box<[f32]> {
    let streams = upload(ctx, inputs.streams).unwrap();
    let block = upload(ctx, inputs.block).unwrap();
    let inject = upload(ctx, inputs.inject).unwrap();
    let mut residual = ctx.allocate(40960).unwrap();
    ctx.gr_inject_residual_f32(&streams, &block, &inject, &mut residual).unwrap();
    let trace = download(&residual, 10240).unwrap();
    for b in [residual, inject, block, streams] {
        b.release().unwrap();
    }
    trace
}
fn original_normalized(ctx: &Context<'_>, matrix: &DeviceBuffer<'_>, residual: &[f32]) -> Box<[f32]> {
    let residual = upload(ctx, residual).unwrap();
    let mut normalized = ctx.allocate(40960).unwrap();
    ctx.gr_norm_f32(&residual, matrix, 1e-6, &mut normalized).unwrap();
    let trace = download(&normalized, 10240).unwrap();
    for b in [normalized, residual] {
        b.release().unwrap();
    }
    trace
}
fn original_down(ctx: &Context<'_>, matrix: &DeviceBuffer<'_>, normalized: &[f32]) -> Box<[f32]> {
    let normalized = upload(ctx, normalized).unwrap();
    let mut down = ctx.allocate(1280).unwrap();
    ctx.bf16_f32(matrix, &normalized, &mut down, Bf16ProjectionShape { rows: 320, columns: 10240 }).unwrap();
    let trace = download(&down, 320).unwrap();
    for b in [down, normalized] {
        b.release().unwrap();
    }
    trace
}
fn original_activated(ctx: &Context<'_>, down: &[f32]) -> Box<[f32]> {
    let down = upload(ctx, down).unwrap();
    let mut activated = ctx.allocate(1280).unwrap();
    ctx.gr_down_silu_hc_f32(&down, &mut activated).unwrap();
    let trace = download(&activated, 320).unwrap();
    for b in [activated, down] {
        b.release().unwrap();
    }
    trace
}
fn original_gates(ctx: &Context<'_>, matrix: &DeviceBuffer<'_>, activated: &[f32]) -> Box<[f32]> {
    let activated = upload(ctx, activated).unwrap();
    let mut gates = ctx.allocate(40960).unwrap();
    ctx.bf16_f32(matrix, &activated, &mut gates, Bf16ProjectionShape { rows: 10240, columns: 320 }).unwrap();
    let trace = download(&gates, 10240).unwrap();
    for b in [gates, activated] {
        b.release().unwrap();
    }
    trace
}
fn original_final(ctx: &Context<'_>, normalized: &[f32], gates: &[f32]) -> (Box<[f32]>, Box<[f32]>) {
    let normalized = upload(ctx, normalized).unwrap();
    let gates = upload(ctx, gates).unwrap();
    let mut products = ctx.allocate(40960).unwrap();
    let mut mixed = ctx.allocate(10240).unwrap();
    ctx.gr_gate_mean_final_unfused_f32(&normalized, &gates, &mut products, &mut mixed).unwrap();
    let traces = (download(&products, 10240).unwrap(), download(&mixed, 2560).unwrap());
    for b in [mixed, products, gates, normalized] {
        b.release().unwrap();
    }
    traces
}
fn owned_residual(transport: &mut Transport<'_>) -> Finite {
    transport.upload(Role::Streams, &[0.125; 10240]).unwrap();
    transport.upload(Role::Block, &[0.25; 2560]).unwrap();
    transport.upload(Role::Inject, &[1.; 4]).unwrap();
    let ctx = transport.context;
    transport
        .produce(Role::Residual, |v, out| {
            ctx.gr_inject_residual_f32(at(v, Role::Streams)?, at(v, Role::Block)?, at(v, Role::Inject)?, out)
                .map_err(driver_error)
        })
        .unwrap()
}

/// The three resident weight buffers and their host copies, shared by the proof phases.
struct Rig<'a, 'd> {
    ctx: &'a Context<'d>,
    gamma: Vec<f32>,
    norm: DeviceBuffer<'a>,
    down_bytes: Vec<u8>,
    down: DeviceBuffer<'a>,
    up_bytes: Vec<u8>,
    up: DeviceBuffer<'a>,
    charged: usize,
}
impl<'a, 'd> Rig<'a, 'd> {
    fn new(ctx: &'a Context<'d>) -> Self {
        let gamma = vec![1.; 10240];
        let down_bytes = bf16(320, 10240, 0);
        let up_bytes = bf16(10240, 320, 1);
        let norm = upload(ctx, &gamma).unwrap();
        let down = upload_bytes(ctx, &down_bytes).unwrap();
        let up = upload_bytes(ctx, &up_bytes).unwrap();
        let charged = ctx.allocated_bytes();
        assert_eq!(charged, 13_148_160);
        Self { ctx, gamma, norm, down_bytes, down, up_bytes, up, charged }
    }
    fn compose_with(&self, norm: &DeviceBuffer<'_>, gamma: &[f32], inputs: Inputs<'_>) -> Result<Candidate> {
        compose(self.ctx, [norm, &self.down, &self.up], gamma, inputs, Rc::new(Cell::new(false)))
    }
    fn assert_uncharged(&self) {
        assert_eq!(self.ctx.allocated_bytes(), self.charged);
    }
    fn exact_run(&self, zero: bool) {
        let streams = source(10240, 19, 9., 64., zero);
        let block = source(2560, 13, 6., 128., zero);
        let inject = [0.25, -0.5, 0.75, 1.];
        let snapshot: Vec<_> = streams.iter().chain(&block).chain(&inject).map(|x| x.to_bits()).collect();
        let mats = [&self.norm, &self.down, &self.up];
        let expected = original(self.ctx, mats, Inputs { streams: &streams, block: &block, inject: &inject });
        self.assert_uncharged();
        let failed = Rc::new(Cell::new(false));
        let inputs = Inputs { streams: &streams, block: &block, inject: &inject };
        let (actual, trace) = compose_observed(self.ctx, mats, &self.gamma, inputs, failed.clone()).unwrap();
        assert_trace_exact(&trace, &expected);
        exact(&actual.streams, &expected[0]);
        exact(&actual.mixed, &expected[6]);
        assert_eq!(streams.iter().chain(&block).chain(&inject).map(|x| x.to_bits()).collect::<Vec<_>>(), snapshot);
        assert!(!failed.get());
        self.assert_uncharged();
        println!("MTP_FINAL zero={zero} trace_words=44160 returned_words=12800 exact=true");
    }
    fn rejects_short(&self, streams: &[f32], block: &[f32], inject: &[f32; 4]) {
        for short in 0..4 {
            let result = self.compose_with(
                &self.norm,
                if short == 3 { &self.gamma[..10239] } else { &self.gamma },
                Inputs {
                    streams: if short == 0 { &streams[..10239] } else { streams },
                    block: if short == 1 { &block[..2559] } else { block },
                    inject: if short == 2 { &inject[..3] } else { inject },
                },
            );
            assert!(matches!(result, Err(Error::InvalidDimension)));
            self.assert_uncharged();
        }
    }
    fn rejects_nonfinite(&self, streams: &[f32], block: &[f32], inject: &[f32; 4]) {
        for raw in [0x7fc00001, 0x7f800000, 0xff800000] {
            let mut malformed = streams.to_vec();
            malformed[10239] = f32::from_bits(raw);
            let result = self.compose_with(&self.norm, &self.gamma, Inputs { streams: &malformed, block, inject });
            assert!(matches!(result, Err(Error::NonFinite)));
            self.assert_uncharged();
        }
    }
    fn rejects_late_up(&mut self, streams: &[f32], block: &[f32], inject: &[f32; 4]) {
        // Genuine late final-Up nonfinite producer, not an arbitrary ready tensor.
        let last = self.up_bytes.len() - 2;
        let saved: [u8; 2] = self.up_bytes[last..].try_into().unwrap();
        self.up_bytes[last..].copy_from_slice(&0x7fc1u16.to_le_bytes());
        self.up.copy_from(&self.up_bytes).unwrap();
        let result = self.compose_with(&self.norm, &self.gamma, Inputs { streams, block, inject });
        assert!(matches!(result, Err(Error::NonFinite)));
        self.assert_uncharged();
        self.up_bytes[last..].copy_from_slice(&saved);
        self.up.copy_from(&self.up_bytes).unwrap();
    }
    fn rejects_foreign(&self, device: &Device<'_>, streams: &[f32], block: &[f32], inject: &[f32; 4]) {
        let foreign = device.create_context(160 * 1024 * 1024).unwrap();
        let foreign_norm = upload(&foreign, &self.gamma).unwrap();
        let result = self.compose_with(&foreign_norm, &self.gamma, Inputs { streams, block, inject });
        assert!(matches!(result, Err(Error::IdentityMismatch)));
        self.assert_uncharged();
        foreign_norm.release().unwrap();
        assert_eq!(foreign.allocated_bytes(), 0);
        foreign.close().unwrap();
    }
    fn ownership_fences(&self, streams: &[f32]) {
        let ctx = self.ctx;
        let mut first = Transport::new(ctx, Rc::new(Cell::new(false))).unwrap();
        let finite = owned_residual(&mut first);
        assert_eq!(first.validate(&finite, Role::Normalized), Err(Error::IdentityMismatch));
        let second = Transport::new(ctx, Rc::new(Cell::new(false))).unwrap();
        assert_eq!(second.validate(&finite, Role::Residual), Err(Error::IdentityMismatch));
        second.finish(Ok(())).unwrap();
        assert_eq!(first.upload(Role::Residual, &[0.; 10240]), Err(Error::IdentityMismatch));
        assert_eq!(first.upload(Role::Streams, streams), Err(Error::IdentityMismatch));
        first.release(Role::Residual).unwrap();
        assert_eq!(first.validate(&finite, Role::Residual), Err(Error::IdentityMismatch));
        assert_eq!(first.finish::<()>(Err(Error::NonFinite)), Err(Error::NonFinite));
        self.assert_uncharged();
        // Drop with a real allocated input is a genuine abort cleanup; manual
        // sticky state tests policy only and never simulates a driver fault.
        {
            let mut t = Transport::new(ctx, Rc::new(Cell::new(false))).unwrap();
            t.upload(Role::Streams, streams).unwrap();
        }
        self.assert_uncharged();
    }
    fn sticky_policy(&self, device: &Device<'_>) {
        let sticky = Rc::new(Cell::new(true));
        assert!(matches!(Transport::new(self.ctx, sticky.clone()), Err(Error::CudaExecution)));
        assert!(sticky.get());
        let tiny = device.create_context(FINAL_PEAK - 1).unwrap();
        assert!(matches!(Transport::new(&tiny, Rc::new(Cell::new(false))), Err(Error::InputAllocation)));
        assert_eq!(tiny.allocated_bytes(), 0);
        tiny.close().unwrap();
    }
    fn finish(self) {
        let mut copy = vec![0; self.down_bytes.len()];
        self.down.copy_to(&mut copy).unwrap();
        assert_eq!(copy, self.down_bytes);
        copy.resize(self.up_bytes.len(), 0);
        self.up.copy_to(&mut copy).unwrap();
        assert_eq!(copy, self.up_bytes);
        exact(&download(&self.norm, 10240).unwrap(), &self.gamma);
        let Self { ctx, norm, down, up, .. } = self;
        for b in [up, down, norm] {
            b.release().unwrap();
        }
        assert_eq!(ctx.allocated_bytes(), 0);
    }
}
fn assert_trace_exact(trace: &Observations, expected: &[Box<[f32]>]) {
    assert_eq!(trace.len(), 7);
    let roles =
        [Role::Residual, Role::Normalized, Role::Down, Role::Activated, Role::Gates, Role::Products, Role::Mixed];
    for ((role, values), (wanted_role, wanted)) in trace.iter().zip(roles.iter().zip(expected)) {
        assert_eq!(role, wanted_role);
        exact(values, wanted);
    }
}

#[test]
#[ignore = "root schedules one new retained MTP final component proof"]
fn retained_final_matches_original_reuploads_and_fences_invocation_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(160 * 1024 * 1024).unwrap();
    let mut rig = Rig::new(&ctx);
    rig.exact_run(false);
    rig.exact_run(true);
    let streams = vec![0.125; 10240];
    let block = vec![0.25; 2560];
    let inject = [1.; 4];
    rig.rejects_short(&streams, &block, &inject);
    rig.rejects_nonfinite(&streams, &block, &inject);
    rig.rejects_late_up(&streams, &block, &inject);
    rig.rejects_foreign(&device, &streams, &block, &inject);
    rig.ownership_fences(&streams);
    rig.sticky_policy(&device);
    rig.finish();
    ctx.close().unwrap();
    println!("MTP_FINAL total_exact_words=113920 guards=16 aborts=2 cleanup=0 sticky_policy_only=true");
}
