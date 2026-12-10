//! Independent exact old-transfer versus retained GDN chain component proof.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::mirror::{MirrorNext, MirrorReadout};
use super::super::{
    GateHostOperands, GdnOwner, GdnPrior, GdnStateMirror, OutNormScale, RecurrenceOperands, convolve, gates,
    normalize_qk, out_norm, recur, release, upload,
};
use super::{
    BindingIdentity, Cell, Chain, Context, DeviceBuffer, Error, GdnMatrixKind, Product, Rc, Role, TokenLayer, allocate,
    download,
};
use crate::qwen_forward::contract::{Dimension, LayerId, Position, TokenId};
use leleka_cuda_driver::{Bf16ProjectionShape, Driver};

fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
    }
}
fn matrix(rows: usize, columns: usize, seed: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|row| {
            (0..columns).flat_map(move |column| {
                let v = (((row + 3 * column + seed) % 11) as f32 - 5.) / 4096.;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
fn upload_bytes<'ctx>(ctx: &'ctx Context<'ctx>, bytes: &[u8]) -> DeviceBuffer<'ctx> {
    let mut b = ctx.allocate(bytes.len()).unwrap();
    b.copy_from(bytes).unwrap();
    b
}
fn original_projection(ctx: &Context<'_>, weights: &DeviceBuffer<'_>, input: &[f32], rows: usize) -> Box<[f32]> {
    let x = upload(ctx, input).unwrap();
    let mut y = allocate(ctx, rows).unwrap();
    ctx.bf16_f32(weights, &x, &mut y, Bf16ProjectionShape { rows, columns: input.len() }).unwrap();
    let result = download(&y, rows).unwrap();
    release([x, y]).unwrap();
    result
}
fn pair_projection<'ctx>(
    chain: &mut Chain<'ctx>,
    source: &DeviceBuffer<'_>,
    input: &[f32],
    role: Role,
    seed: usize,
) -> (Product, Box<[f32]>) {
    let ctx = chain.context;
    let shape = crate::qwen_forward::gdn::GdnShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims());
    let bytes = matrix(role.count(shape), 2560, seed);
    let weights = upload_bytes(ctx, &bytes);
    let expected = original_projection(ctx, &weights, input, role.count(shape));
    let product = chain.project(&weights, GdnMatrixKind::Bf16, source, role).unwrap();
    exact(product.values(), &expected);
    let mut after = vec![0; bytes.len()];
    weights.copy_to(&mut after).unwrap();
    assert_eq!(after, bytes);
    weights.release().unwrap();
    (product, expected)
}
fn identity(layer: u64, position: u64) -> TokenLayer {
    TokenLayer::new(
        TokenId::new(0, Dimension::new(248320).unwrap()).unwrap(),
        Position::new(position, crate::qwen_forward::contract::trained_dimension()).unwrap(),
        LayerId::new(layer, Dimension::new(48).unwrap()).unwrap(),
    )
}

// Everything one finite case (zero or ramp input) shares between its phases.
struct Case<'c> {
    ctx: &'c Context<'c>,
    foreign: &'c Context<'c>,
    binding: BindingIdentity,
    failed: Rc<Cell<bool>>,
    zero: bool,
    _owner: GdnOwner,
    prior: GdnPrior,
    mirror: GdnStateMirror<'c>,
    chain: Chain<'c>,
    input: Vec<f32>,
    input_bytes: Vec<u8>,
    source: DeviceBuffer<'c>,
    history: Vec<f32>,
    params: Params<'c>,
}
// The convolution, step and norm parameters, each as host values and a device copy.
struct Params<'c> {
    conv: Vec<f32>,
    conv_buffer: DeviceBuffer<'c>,
    dt: [f32; 48],
    a: [f32; 48],
    dt_buffer: DeviceBuffer<'c>,
    a_buffer: DeviceBuffer<'c>,
    gamma: [f32; 128],
    gamma_buffer: DeviceBuffer<'c>,
}
impl<'c> Params<'c> {
    fn new(ctx: &'c Context<'c>) -> Self {
        let conv: Vec<f32> = (0..4 * 10_240).map(|i| [0.25, 0.5, -0.25, 0.125][i % 4]).collect();
        let conv_buffer = upload(ctx, &conv).unwrap();
        let (dt, a, gamma) = ([-2.; 48], [1.; 48], [1.; 128]);
        let dt_buffer = upload(ctx, &dt).unwrap();
        let a_buffer = upload(ctx, &a).unwrap();
        let gamma_buffer = upload(ctx, &gamma).unwrap();
        Self { conv, conv_buffer, dt, a, dt_buffer, a_buffer, gamma, gamma_buffer }
    }
}
// Signed zeros for the zero case, else the ramp.
fn zero_or_ramp(count: usize, zero: bool, ramp: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..count).map(|i| if zero { if i % 2 == 0 { -0. } else { 0. } } else { ramp(i) }).collect()
}
// The products of the pre-recurrence chain with the independent oracles they were compared to.
struct Forward {
    qkv: Product,
    history_product: Product,
    expected_conv: (Box<[f32]>, Box<[f32]>),
    expected_qk: Box<[f32]>,
    expected_gates: (Box<[f32]>, Box<[f32]>),
}

impl<'c> Case<'c> {
    fn new(
        (ctx, foreign): (&'c Context<'c>, &'c Context<'c>),
        (binding, failed): (&BindingIdentity, &Rc<Cell<bool>>),
        zero: bool,
    ) -> Self {
        let owner = GdnOwner::new();
        let prior = GdnPrior::zero(binding.clone(), &owner, identity(0, 0).layer()).unwrap();
        let mirror = GdnStateMirror::new(binding.clone(), 0, ctx, failed.clone()).unwrap();
        let chain = Chain::new(ctx, binding.clone(), identity(0, 0), failed.clone()).unwrap();
        let input = zero_or_ramp(2560, zero, |i| ((i % 17) as f32 - 8.) / 128.);
        let source = upload(ctx, &input).unwrap();
        let history = zero_or_ramp(30_720, zero, |i| ((i % 13) as f32 - 6.) / 256.);
        let params = Params::new(ctx);
        Self {
            ctx,
            foreign,
            binding: binding.clone(),
            failed: failed.clone(),
            zero,
            _owner: owner,
            prior,
            mirror,
            chain,
            input_bytes: input.iter().flat_map(|v| v.to_le_bytes()).collect(),
            input,
            source,
            history,
            params,
        }
    }

    fn forward(&mut self) -> Forward {
        let ctx = self.ctx;
        let (qkv, expected_qkv) = pair_projection(&mut self.chain, &self.source, &self.input, Role::Qkv, 0);
        let expected_conv = convolve(ctx, &self.history, &expected_qkv, &self.params.conv, None).unwrap();
        let history_product = self.chain.upload(Role::History, &self.history).unwrap();
        let (next_history, h) = self.chain.convolve(&history_product, &qkv, &self.params.conv_buffer).unwrap();
        exact(next_history.values(), &expected_conv.0);
        exact(h.values(), &expected_conv.1);
        let expected_qk = normalize_qk(ctx, &expected_conv.1, 1e-6).unwrap();
        let qk = self.chain.normalize_qk(&h, 1e-6).unwrap();
        exact(qk.values(), &expected_qk);
        let (alpha, expected_alpha) = pair_projection(&mut self.chain, &self.source, &self.input, Role::Alpha, 1);
        let (beta_raw, expected_beta_raw) =
            pair_projection(&mut self.chain, &self.source, &self.input, Role::BetaRaw, 2);
        let gate_host = GateHostOperands {
            alpha: &expected_alpha,
            beta: &expected_beta_raw,
            dt: &self.params.dt,
            a: &self.params.a,
        };
        let expected_gates = gates(ctx, gate_host, None).unwrap();
        let (gate, beta) = self.chain.gates(&alpha, &beta_raw, &self.params.dt_buffer, &self.params.a_buffer).unwrap();
        exact(gate.values(), &expected_gates.0);
        exact(beta.values(), &expected_gates.1);
        Forward { qkv, history_product, expected_conv, expected_qk, expected_gates }
    }

    // Wrong role, wrong context/binding/layer and a poisoned convolution weight are refused without a leak.
    fn forward_guards(&mut self, fw: &Forward) {
        let (ctx, binding) = (self.ctx, &self.binding);
        assert_eq!(self.chain.buffer(&fw.qkv, Role::Z).err(), Some(Error::IdentityMismatch));
        assert_eq!(self.chain.validate(self.foreign, binding, identity(0, 0)), Err(Error::IdentityMismatch));
        assert_eq!(
            self.chain.validate(ctx, &BindingIdentity::test_identity(), identity(0, 0)),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(self.chain.validate(ctx, binding, identity(0, 1)), Err(Error::IdentityMismatch));
        let charge = ctx.allocated_bytes();
        let mut bad_conv = self.params.conv.clone();
        bad_conv[4 * 10_240 - 1] = f32::from_bits(0x7fc00001);
        let bad = upload_bytes(ctx, &bad_conv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(self.chain.convolve(&fw.history_product, &fw.qkv, &bad).err(), Some(Error::NonFinite));
        bad.release().unwrap();
        assert_eq!(ctx.allocated_bytes(), charge);
        assert!(!self.failed.get());
    }

    fn recurrence_oracle(&self, fw: &Forward) -> (Box<[f32]>, Box<[f32]>) {
        let operands = RecurrenceOperands {
            q: &fw.expected_qk[..2048],
            k: &fw.expected_qk[2048..4096],
            v: &fw.expected_conv.1[4096..],
            gate: &fw.expected_gates.0,
            beta: &fw.expected_gates.1,
        };
        recur(self.ctx, self.prior.values(), operands).unwrap()
    }

    // The retained recurrence candidate for `scope`, from the actual recurrence kernel.
    fn compute_retained(&mut self, fw: &Forward, scope: Rc<()>) -> (MirrorReadout<'c>, MirrorNext<'c>) {
        self.mirror
            .compute_retained(
                &self.prior,
                identity(0, 0),
                scope,
                [
                    &fw.expected_qk[..2048],
                    &fw.expected_qk[2048..4096],
                    &fw.expected_conv.1[4096..],
                    &fw.expected_gates.0,
                    &fw.expected_gates.1,
                ],
            )
            .unwrap()
    }

    // Mandatory drain changes epoch and removes every pre-recurrence buffer; a recurrence output with a different
    // step-local epoch cannot enter this chain, and refusal must free its actual readout buffer.
    fn drain_and_foreign_scope(&mut self, fw: &Forward) {
        self.chain.drain().unwrap();
        if !self.zero {
            assert_eq!(self.chain.buffer(&fw.qkv, Role::Qkv).err(), Some(Error::IdentityMismatch));
        }
        if !self.zero {
            let charge = self.ctx.allocated_bytes();
            let (foreign_scope, discarded_next) = self.compute_retained(fw, Rc::new(()));
            assert_eq!(self.chain.import_readout(foreign_scope, &self.prior).err(), Some(Error::IdentityMismatch));
            self.mirror.discard(discarded_next).unwrap();
            assert_eq!(self.ctx.allocated_bytes(), charge);
            assert!(!self.failed.get());
        }
    }

    fn normalized(&mut self, readout: &Product, expected_recur: &(Box<[f32]>, Box<[f32]>)) -> (Product, Box<[f32]>) {
        let (z, expected_z) = pair_projection(&mut self.chain, &self.source, &self.input, Role::Z, 3);
        let scale = OutNormScale { gamma: &self.params.gamma, resident: None, epsilon: 1e-6 };
        let expected_normalized = out_norm(self.ctx, &expected_recur.1, &expected_z, scale).unwrap();
        let normalized = self.chain.out_norm(readout, &z, &self.params.gamma_buffer, 1e-6).unwrap();
        exact(normalized.values(), &expected_normalized);
        (normalized, expected_normalized)
    }

    // The Out projection leaves its weights untouched and refuses a poisoned weight without a leak.
    fn out_projection(&mut self, normalized: &Product, expected_normalized: &[f32]) {
        let ctx = self.ctx;
        let out_bytes = matrix(2560, 6_144, 4);
        let mut weights = upload_bytes(ctx, &out_bytes);
        let expected_out = original_projection(ctx, &weights, expected_normalized, 2560);
        let actual_out = self.chain.project_out(&weights, GdnMatrixKind::Bf16, normalized).unwrap();
        exact(actual_out.values(), &expected_out);
        let mut immutable = vec![0; out_bytes.len()];
        weights.copy_to(&mut immutable).unwrap();
        assert_eq!(immutable, out_bytes);
        if !self.zero {
            let charge = ctx.allocated_bytes();
            let end = immutable.len();
            immutable[end - 2..].copy_from_slice(&0x7fc1u16.to_le_bytes());
            weights.copy_from(&immutable).unwrap();
            assert_eq!(self.chain.project_out(&weights, GdnMatrixKind::Bf16, normalized).err(), Some(Error::NonFinite));
            assert_eq!(ctx.allocated_bytes(), charge);
            assert!(!self.failed.get());
        }
        weights.release().unwrap();
    }

    // Publish the candidate, check the committed prior and release every owner of the case.
    fn publish_and_close(mut self, next: MirrorNext<'c>, fw: &Forward, expected_recur: &(Box<[f32]>, Box<[f32]>)) {
        let pending = self.mirror.publish(next, identity(0, 0), fw.expected_conv.0.clone()).unwrap();
        let committed = pending.into_prior();
        exact(committed.values(), &expected_recur.0);
        exact(committed.history(), &fw.expected_conv.0);
        assert!(self.prior.values().iter().all(|v| v.to_bits() == 0));
        let mut unchanged_input = vec![0; self.input_bytes.len()];
        self.source.copy_to(&mut unchanged_input).unwrap();
        assert_eq!(unchanged_input, self.input_bytes);
        release([
            self.source,
            self.params.conv_buffer,
            self.params.dt_buffer,
            self.params.a_buffer,
            self.params.gamma_buffer,
        ])
        .unwrap();
        self.chain.finish().unwrap();
        self.mirror.close().unwrap();
        assert_eq!(self.ctx.allocated_bytes(), 0);
        assert!(!self.failed.get());
        println!("GDN_CHAIN PAIR zero={} exact_intermediate_and_state_words=899776", self.zero);
    }
}

fn run_case(contexts: (&Context<'_>, &Context<'_>), tags: (&BindingIdentity, &Rc<Cell<bool>>), zero: bool) {
    let mut case = Case::new(contexts, tags, zero);
    let fw = case.forward();
    if !zero {
        case.forward_guards(&fw);
    }
    let expected_recur = case.recurrence_oracle(&fw);
    case.drain_and_foreign_scope(&fw);
    let scope = case.chain.scope_key();
    let (carrier, next) = case.compute_retained(&fw, scope);
    let readout = case.chain.import_readout(carrier, &case.prior).unwrap();
    exact(readout.values(), &expected_recur.1);
    let (normalized, expected_normalized) = case.normalized(&readout, &expected_recur);
    case.out_projection(&normalized, &expected_normalized);
    case.publish_and_close(next, &fw, &expected_recur);
}

#[test]
#[ignore = "root schedules one changed retained GDN projection/convolution/QK/readout/Z/outnorm/Out proof"]
fn retained_gdn_chain_matches_legacy_intermediates_and_fences_products() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(208 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Identity tag only, never a ModelBinding.
    let failed = Rc::new(Cell::new(false));
    let foreign = device.create_context(208 * 1024 * 1024).unwrap();
    for zero in [false, true] {
        run_case((&ctx, &foreign), (&binding, &failed), zero);
    }
    sticky_failure_guards(&ctx, &foreign, (binding, failed));
    ctx.synchronize().unwrap();
    ctx.close().unwrap();
    foreign.close().unwrap();
    println!("GDN_CHAIN COMPLETE finite_cases=2 exact_words=1799552 guard_refusals=16 allocated=0");
}

// Constructor and upload refusals, then the explicit shared failure policy and its sticky abandoned-chain cleanup.
fn sticky_failure_guards(
    ctx: &Context<'_>,
    foreign: &Context<'_>,
    (binding, failed): (BindingIdentity, Rc<Cell<bool>>),
) {
    let mut chain = Chain::new(ctx, binding.clone(), identity(0, 0), failed.clone()).unwrap();
    assert_eq!(Chain::new(ctx, binding.clone(), identity(3, 0), failed.clone()).err(), Some(Error::InvalidLayer));
    assert_eq!(chain.upload(Role::Readout, &vec![0.; 6_144]).err(), Some(Error::IdentityMismatch));
    assert_eq!(chain.upload(Role::Input, &[0.; 2559]).err(), Some(Error::InvalidDimension));
    let mut bad = vec![0.; 2560];
    bad[2559] = f32::NAN;
    assert_eq!(chain.upload(Role::Input, &bad).err(), Some(Error::NonFinite));
    let input = chain.upload(Role::Input, &[0.; 2560]).unwrap();
    let other = Chain::new(ctx, binding.clone(), identity(0, 0), failed.clone()).unwrap();
    assert_eq!(other.buffer(&input, Role::Input).err(), Some(Error::IdentityMismatch));
    other.finish().unwrap();
    let charge = ctx.allocated_bytes();
    failed.set(true); // Explicit shared policy, not injected CUDA failure.
    assert_eq!(chain.buffer(&input, Role::Input).err(), Some(Error::CudaExecution));
    assert_eq!(chain.upload(Role::Input, &[0.; 2560]).err(), Some(Error::CudaExecution));
    assert_eq!(Chain::new(ctx, binding, identity(0, 0), failed.clone()).err(), Some(Error::CudaExecution));
    assert_eq!(ctx.allocated_bytes(), charge);
    drop(chain); // Sticky abandoned-chain cleanup must free all actual owners.
    assert!(failed.get());
    assert_eq!(ctx.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
}
