//! Changed queued GDN chain proof. Every comparison runs the independent
//! scalar oracles (`convolve`, `normalize_qk`, `gates`, `recur`, `out_norm`,
//! original projections) FIRST. Synthetic Context and tag identity only: this
//! is not a Binding, Session, row or model certificate.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{
    GateHostOperands, OutNormScale, RecurrenceOperands, STATE_ELEMENTS, convolve, gates, normalize_qk, out_norm, recur,
    release, upload,
};
use super::{
    BindingIdentity, CHANNELS, Cell, Chain, Context, DeviceBuffer, DeviceOperand, Error, GdnMatrixKind, GdnRowQueue,
    HISTORY_ELEMENTS, QkScratch, QkvInput, QueueInputs, QueuedRow, Rc, Result, Role, TokenLayer, VALUES, allocate,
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
fn identity(layer: u64, position: u64) -> TokenLayer {
    TokenLayer::new(
        TokenId::new(0, Dimension::new(248320).unwrap()).unwrap(),
        Position::new(position, crate::qwen_forward::contract::position_dimension()).unwrap(),
        LayerId::new(layer, Dimension::new(48).unwrap()).unwrap(),
    )
}
fn pattern(count: usize, salt: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count).map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset).collect()
}

struct Weights<'ctx> {
    qkv: DeviceBuffer<'ctx>,
    alpha: DeviceBuffer<'ctx>,
    beta: DeviceBuffer<'ctx>,
    z: DeviceBuffer<'ctx>,
    out: DeviceBuffer<'ctx>,
    conv: DeviceBuffer<'ctx>,
    conv_host: Vec<f32>,
    dt: DeviceBuffer<'ctx>,
    a: DeviceBuffer<'ctx>,
    gamma: DeviceBuffer<'ctx>,
}

impl<'ctx> Weights<'ctx> {
    fn upload(ctx: &'ctx Context<'ctx>, host: &HostParams) -> Self {
        let conv_host: Vec<f32> = (0..4 * CHANNELS).map(|i| [0.25, 0.5, -0.25, 0.125][i % 4]).collect();
        Self {
            qkv: upload_bytes(ctx, &matrix(CHANNELS, 2560, 0)),
            alpha: upload_bytes(ctx, &matrix(48, 2560, 1)),
            beta: upload_bytes(ctx, &matrix(48, 2560, 2)),
            z: upload_bytes(ctx, &matrix(VALUES, 2560, 3)),
            out: upload_bytes(ctx, &matrix(2560, VALUES, 4)),
            conv: upload(ctx, &conv_host).unwrap(),
            conv_host,
            dt: upload(ctx, &host.dt).unwrap(),
            a: upload(ctx, &host.a).unwrap(),
            gamma: upload(ctx, &host.gamma).unwrap(),
        }
    }
    fn release(self) {
        for buffer in [self.qkv, self.alpha, self.beta, self.z, self.out, self.conv, self.dt, self.a, self.gamma] {
            buffer.release().unwrap();
        }
    }
}

// What every row shares: the context and tags, the resident weights, the single QK slot and the single queue.
struct Rig<'ctx> {
    ctx: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    failed: Rc<Cell<bool>>,
    weights: Weights<'ctx>,
    host: HostParams,
    scratch: Rc<QkScratch<'ctx>>,
    queue: GdnRowQueue<'ctx>,
    base_charge: usize,
}
struct HostParams {
    dt: [f32; 48],
    a: [f32; 48],
    gamma: [f32; 128],
}
#[derive(Default)]
struct Tally {
    compared_words: usize,
    refusals: usize,
}
// The row-local host inputs and device buffers.
struct RowData<'ctx> {
    input: Vec<f32>,
    history: Vec<f32>,
    state_values: Vec<f32>,
    source: DeviceBuffer<'ctx>,
    state: DeviceBuffer<'ctx>,
    next_state: DeviceBuffer<'ctx>,
    bad: Option<DeviceBuffer<'ctx>>,
}
// The independent scalar oracle products of a clean row: next history, next state, normalized readout, Out.
type Expected = (Box<[f32]>, Box<[f32]>, Box<[f32]>, Box<[f32]>);

impl<'ctx> RowData<'ctx> {
    fn release(self) {
        let Self { source, state, next_state, bad, .. } = self;
        if let Some(buffer) = bad {
            buffer.release().unwrap();
        }
        release([source, state, next_state]).unwrap();
    }

    fn build(
        ctx: &'ctx Context<'ctx>,
        weights: &Weights<'ctx>,
        (salt, bad_conv, bad_state): (usize, bool, bool),
    ) -> Self {
        let input = pattern(2560, salt, 17, 1. / 128., 0.0625);
        let history = pattern(HISTORY_ELEMENTS, salt, 13, 1. / 256., 0.0234);
        let state_values = pattern(STATE_ELEMENTS, salt, 19, 1. / 512., 0.0175);
        let source = upload(ctx, &input).unwrap();
        let state_host = {
            let mut state = state_values.clone();
            if bad_state {
                state[STATE_ELEMENTS - 1] = f32::from_bits(0x7fc0_0001);
            }
            state
        };
        let state = upload_bytes(ctx, &state_host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let next_state = allocate(ctx, STATE_ELEMENTS).unwrap();
        // Poisoned convolution weights stay a private buffer for this row.
        let bad = bad_conv.then(|| {
            let mut host = weights.conv_host.clone();
            host[4 * CHANNELS - 1] = f32::from_bits(0x7fc0_0001);
            upload_bytes(ctx, &host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        });
        Self { input, history, state_values, source, state, next_state, bad }
    }
}

impl<'ctx> Rig<'ctx> {
    // The shared device owners, for their final release.
    fn into_owners(self) -> (Weights<'ctx>, Rc<QkScratch<'ctx>>, GdnRowQueue<'ctx>) {
        (self.weights, self.scratch, self.queue)
    }

    // Independent scalar oracles first (only for a clean row).
    fn expected(&self, data: &RowData<'ctx>) -> Expected {
        let (ctx, weights, input) = (self.ctx, &self.weights, &data.input);
        let qkv = original_projection(ctx, &weights.qkv, input, CHANNELS);
        let alpha = original_projection(ctx, &weights.alpha, input, 48);
        let beta_raw = original_projection(ctx, &weights.beta, input, 48);
        let z = original_projection(ctx, &weights.z, input, VALUES);
        let conv = convolve(ctx, &data.history, &qkv, &weights.conv_host, None).unwrap();
        let qk = normalize_qk(ctx, &conv.1, 1e-6).unwrap();
        let gate_host = GateHostOperands { alpha: &alpha, beta: &beta_raw, dt: &self.host.dt, a: &self.host.a };
        let gate_beta = gates(ctx, gate_host, None).unwrap();
        let operands = RecurrenceOperands {
            q: &qk[..2048],
            k: &qk[2048..4096],
            v: &conv.1[4096..],
            gate: &gate_beta.0,
            beta: &gate_beta.1,
        };
        let step = recur(ctx, &data.state_values, operands).unwrap();
        let readout = step.1.clone();
        let scale = OutNormScale { gamma: &self.host.gamma, resident: None, epsilon: 1e-6 };
        let normalized = out_norm(ctx, &readout, &z, scale).unwrap();
        let out = original_projection(ctx, &weights.out, &normalized, 2560);
        (conv.0, step.0, normalized, out)
    }

    // One row on the shared queue and QK slot; compares with the oracles or checks the refusal.
    fn run_row(&mut self, tally: &mut Tally, (salt, bad_conv, bad_state): (usize, bool, bool)) {
        let data = RowData::build(self.ctx, &self.weights, (salt, bad_conv, bad_state));
        let expected = (!bad_conv && !bad_state).then(|| self.expected(&data));
        let mut chain = self.new_chain();
        let outcome = self.queue_row(&mut chain, &data);
        match (outcome, expected) {
            (Ok(row), Some(expected)) => self.compare_row(&mut chain, (row, expected), &data, tally),
            (Err(error), None) => {
                // Completed numerical refusal: exactly the scalar chain's
                // NonFinite, nothing published, shared failure flag untouched.
                assert_eq!(error, Error::NonFinite);
                assert!(!self.failed.get());
                tally.refusals += 1;
            }
            (outcome, _) => panic!("queued row diverged from the scalar chain: {:?}", outcome.err()),
        }
        // A product minted by ANOTHER chain is never accepted by this one.
        if salt == 0 {
            self.foreign_product_guard(&chain, &data);
        }
        // Without the retained QK slot a chain cannot run the queue.
        if salt == 1 {
            self.bare_chain_guard(&data);
        }
        chain.finish().unwrap();
        // Every refusal and every success returns all row-local allocations.
        data.release();
        assert_eq!(self.ctx.allocated_bytes(), self.base_charge);
        assert!(!self.failed.get());
    }

    fn new_chain(&self) -> Chain<'ctx> {
        let mut chain = Chain::new(self.ctx, self.binding.clone(), identity(0, 0), self.failed.clone()).unwrap();
        chain.set_qk_workspace(self.scratch.clone()).unwrap();
        chain
    }

    fn queue_row(&mut self, chain: &mut Chain<'ctx>, data: &RowData<'ctx>) -> Result<QueuedRow> {
        let source = &data.source;
        let qkv = chain.project(&self.weights.qkv, GdnMatrixKind::Bf16, source, Role::Qkv).unwrap();
        let history_product = chain.upload(Role::History, &data.history).unwrap();
        let alpha = chain.project_device(&self.weights.alpha, GdnMatrixKind::Bf16, source, Role::Alpha).unwrap();
        let beta_raw = chain.project_device(&self.weights.beta, GdnMatrixKind::Bf16, source, Role::BetaRaw).unwrap();
        let z = chain.project_device(&self.weights.z, GdnMatrixKind::Bf16, source, Role::Z).unwrap();
        self.role_guards(chain, &alpha, source);
        let conv_buffer = data.bad.as_ref().unwrap_or(&self.weights.conv);
        chain.run_row_queue(
            &mut self.queue,
            QueueInputs {
                history: &history_product,
                qkv: QkvInput::Host(&qkv),
                alpha: &alpha,
                beta_raw: &beta_raw,
                z: &z,
                conv_weights: conv_buffer,
                dt: &self.weights.dt,
                a: &self.weights.a,
                gamma: &self.weights.gamma,
                state: &data.state,
                next_state: &data.next_state,
                epsilon: 1e-6,
            },
        )
    }

    // The three device-only products refuse a wrong role and a roleless use.
    fn role_guards(&self, chain: &mut Chain<'ctx>, alpha: &DeviceOperand, source: &DeviceBuffer<'ctx>) {
        assert_eq!(chain.operand_buffer(alpha, Role::Z).err(), Some(Error::IdentityMismatch));
        assert_eq!(
            chain.project_device(&self.weights.qkv, GdnMatrixKind::Bf16, source, Role::Qkv).err(),
            Some(Error::IdentityMismatch)
        );
    }

    fn compare_row(
        &self,
        chain: &mut Chain<'ctx>,
        (row, (history_next, state_next, normalized, out)): (QueuedRow, Expected),
        data: &RowData<'ctx>,
        tally: &mut Tally,
    ) {
        exact(row.next_history.values(), &history_next);
        let device_normalized =
            download(chain.device_buffer(&row.normalized, Role::Normalized).unwrap(), VALUES).unwrap();
        exact(&device_normalized, &normalized);
        exact(&download(&data.next_state, STATE_ELEMENTS).unwrap(), &state_next);
        let actual_out = chain.project_out_device(&self.weights.out, GdnMatrixKind::Bf16, &row.normalized).unwrap();
        exact(actual_out.values(), &out);
        tally.compared_words += HISTORY_ELEMENTS + VALUES + STATE_ELEMENTS + 2560;
        // A mandatory drain invalidates every old capability.
        chain.drain().unwrap();
        assert_eq!(chain.device_buffer(&row.normalized, Role::Normalized).err(), Some(Error::IdentityMismatch));
    }

    fn foreign_product_guard(&self, chain: &Chain<'ctx>, data: &RowData<'ctx>) {
        let mut other = Chain::new(self.ctx, self.binding.clone(), identity(0, 0), self.failed.clone()).unwrap();
        let foreign =
            other.project_device(&self.weights.alpha, GdnMatrixKind::Bf16, &data.source, Role::Alpha).unwrap();
        assert_eq!(chain.operand_buffer(&foreign, Role::Alpha).err(), Some(Error::IdentityMismatch));
        other.finish().unwrap();
    }

    fn bare_chain_guard(&mut self, data: &RowData<'ctx>) {
        let source = &data.source;
        let mut bare = Chain::new(self.ctx, self.binding.clone(), identity(0, 0), self.failed.clone()).unwrap();
        let bare_history = bare.upload(Role::History, &data.history).unwrap();
        let bare_qkv = bare.project(&self.weights.qkv, GdnMatrixKind::Bf16, source, Role::Qkv).unwrap();
        let bare_alpha = bare.project_device(&self.weights.alpha, GdnMatrixKind::Bf16, source, Role::Alpha).unwrap();
        let bare_beta = bare.project_device(&self.weights.beta, GdnMatrixKind::Bf16, source, Role::BetaRaw).unwrap();
        let bare_z = bare.project_device(&self.weights.z, GdnMatrixKind::Bf16, source, Role::Z).unwrap();
        let refused = bare
            .run_row_queue(
                &mut self.queue,
                QueueInputs {
                    history: &bare_history,
                    qkv: QkvInput::Host(&bare_qkv),
                    alpha: &bare_alpha,
                    beta_raw: &bare_beta,
                    z: &bare_z,
                    conv_weights: &self.weights.conv,
                    dt: &self.weights.dt,
                    a: &self.weights.a,
                    gamma: &self.weights.gamma,
                    state: &data.state,
                    next_state: &data.next_state,
                    epsilon: 1e-6,
                },
            )
            .err();
        assert_eq!(refused, Some(Error::IdentityMismatch));
        bare.finish().unwrap();
    }
}

#[test]
#[ignore = "root schedules one changed queued GDN chain proof: exact oracle equality, refusal, cleanup"]
fn queued_gdn_chain_matches_scalar_oracles_refuses_and_cleans_up() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(256 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Identity tag only, never a ModelBinding.
    let failed = Rc::new(Cell::new(false));
    let host = HostParams { dt: [-2.; 48], a: [1.; 48], gamma: [1.; 128] };
    let weights = Weights::upload(&ctx, &host);
    let scratch = Rc::new(QkScratch::new(binding.clone(), &ctx, failed.clone()).unwrap());
    let queue = ctx.gdn_row_queue().unwrap();
    let base_charge = ctx.allocated_bytes();
    let mut rig = Rig { ctx: &ctx, binding, failed, weights, host, scratch, queue, base_charge };
    let mut tally = Tally::default();

    // Clean rows, then refusal rows, all on ONE queue and ONE QK slot.
    for row in [(0usize, false, false), (1, false, false), (2, true, false), (3, false, true), (4, false, false)] {
        rig.run_row(&mut tally, row);
    }
    let (weights, scratch, queue) = rig.into_owners();
    queue.close().unwrap();
    QkScratch::close(scratch).unwrap();
    let Tally { compared_words, refusals } = tally;
    println!("GDN_ROW_QUEUE_CHAIN compared_words={compared_words} refusals={refusals} allocated_after_rows=resident");
    // Fixed weights and the QK workspace slot are released last.
    weights.release();
    ctx.synchronize().unwrap();
    ctx.close().unwrap();
}
