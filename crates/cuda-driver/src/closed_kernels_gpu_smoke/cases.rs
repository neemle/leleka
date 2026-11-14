//! The cases of the closed-program smokes: one short FlashAttention case and one replayed S-form GEMV golden case.

use super::{
    ClosedKernels, Codebook, Context, DeviceBuffer, FlashStepBuffers, Kernel, Rng, SForm, SGemvBuffers, SGemvDims,
    download, f16_bits, f32s, flash, json_bytes, json_f32, sg, upload, zero_kv,
};

const CAPACITY: usize = 256;

fn half_bytes(h: &[u16]) -> Vec<u8> {
    h.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn json_f32_bytes(v: &serde_json::Value) -> Vec<u8> {
    f32_bytes(&json_f32(v))
}

/// Random inputs of one short FlashAttention case of `width` cells, with or without the additive mask.
pub(super) struct FlashCase {
    q: Vec<f32>,
    k: Vec<u16>,
    v: Vec<u16>,
    mask: Vec<u16>,
    width: usize,
    with_mask: bool,
}

impl FlashCase {
    pub(super) fn random(width: usize, with_mask: bool) -> Self {
        let mut rng = Rng(0xf1a5_0000 + width as u64 * 2 + u64::from(with_mask));
        let q = (0..24 * 256).map(|_| 0.8 * rng.normal()).collect();
        let k = (0..CAPACITY * 512).map(|_| f16_bits(rng.normal())).collect();
        let v = (0..CAPACITY * 512).map(|_| f16_bits(rng.normal())).collect();
        let mask = (0..256).map(|c| f16_bits(if with_mask { ((c * 7) % 5) as f32 * -0.5 } else { 0.0 })).collect();
        Self { q, k, v, mask, width, with_mask }
    }

    /// The device's status word and output floats for this case.
    pub(super) fn run<'c>(&self, ctx: &'c Context<'c>, gpu: &ClosedKernels<'c>) -> (i32, Vec<f32>) {
        let width = self.width as i32;
        let step = [width - 1, width, width / 4, width];
        let (q_b, k_b, v_b) =
            (upload(ctx, &f32_bytes(&self.q)), upload(ctx, &half_bytes(&self.k)), upload(ctx, &half_bytes(&self.v)));
        let step_b = upload(ctx, &step.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        let mask_b = upload(ctx, &half_bytes(&self.mask));
        let mut out_b = upload(ctx, &vec![0xffu8; 24 * 256 * 4]);
        let mut status_b = upload(ctx, &(-1i32).to_le_bytes());
        let mask = self.with_mask.then_some(&mask_b);
        let buffers =
            FlashStepBuffers { q: &q_b, k: &k_b, v: &v_b, step: &step_b, mask, out: &mut out_b, status: &mut status_b };
        gpu.native_flash_attn_short(buffers, CAPACITY as i64, 2051, 256).unwrap();
        let status = i32::from_le_bytes(download(&status_b, 4)[..4].try_into().unwrap());
        (status, f32s(&download(&out_b, 24 * 256 * 4)))
    }

    /// The worst error of `out` relative to the largest reference magnitude of its head, over all heads.
    pub(super) fn worst_error(&self, out: &[f32]) -> f64 {
        (0..24).fold(0f64, |worst, head| worst.max(self.head_error(out, head)))
    }

    /// The worst error of one head against the fp64 reference, relative to its largest reference magnitude.
    fn head_error(&self, out: &[f32], head: usize) -> f64 {
        let h2f = |b: u16| sg::f16_to_f32(b);
        let (width, kv) = (self.width, head / 12);
        let cells = |x: &[u16]| -> Vec<Vec<f32>> {
            (0..width).map(|c| (0..256).map(|d| h2f(x[(c * 2 + kv) * 256 + d])).collect()).collect()
        };
        let (kk, vv) = (cells(&self.k), cells(&self.v));
        let m: Vec<f32> = (0..width).map(|c| h2f(self.mask[c])).collect();
        let q = &self.q[head * 256..(head + 1) * 256];
        let want = flash::reference_head(q, &kk, &vv, self.with_mask.then_some(&m[..]));
        let magnitude = want.iter().fold(1e-6f64, |a, w| a.max(f64::from(w.abs())));
        (0..256).fold(0f64, |worst, d| worst.max(f64::from((out[head * 256 + d] - want[d]).abs()) / magnitude))
    }
}

/// An invalid step record is refused on the device: status 1 and a NaN output.
pub(super) fn assert_invalid_step_refused<'c>(ctx: &'c Context<'c>, gpu: &ClosedKernels<'c>) {
    let zeros = vec![0u8; 24 * 256 * 4];
    let (q_b, kv_b) = (upload(ctx, &zeros), upload(ctx, &vec![0u8; 256 * 1024]));
    let step_b = upload(ctx, &[0u8; 16]);
    let (mut out_b, mut status_b) = (upload(ctx, &zeros), upload(ctx, &0i32.to_le_bytes()));
    let zero_v = zero_kv(ctx);
    let buffers = FlashStepBuffers {
        q: &q_b,
        k: &kv_b,
        v: &zero_v,
        step: &step_b,
        mask: None,
        out: &mut out_b,
        status: &mut status_b,
    };
    gpu.native_flash_attn_short(buffers, 256, 2051, 256).unwrap();
    assert_eq!(i32::from_le_bytes(download(&status_b, 4)[..4].try_into().unwrap()), flash::STATUS_UNSUPPORTED_STEP);
    assert!(f32s(&download(&out_b, 24 * 256 * 4)).iter().all(|x| x.is_nan()));
}

fn golden_form(case: &serde_json::Value) -> SForm {
    SForm {
        code_bits: case["bits"].as_i64().unwrap() as i32,
        code_bias: case["bias"].as_i64().unwrap() as i32,
        group_elems: case["group"].as_i64().unwrap() as i32,
        codebook: if case["codebook"].as_i64().unwrap() == 1 { Codebook::Iq4Nl } else { Codebook::Affine },
        has_offset: case["has_offset"].as_i64().unwrap() == 1,
        act_kind: 0,
    }
}

/// One golden case of the S-form GEMVs replayed on the device, with the worst relative error of its launches.
pub(super) struct Replay<'a, 'c> {
    ctx: &'c Context<'c>,
    gpu: &'a ClosedKernels<'c>,
    name: &'a str,
    form: SForm,
    n_in: i64,
    n_out: i64,
    exact: bool,
    codes: DeviceBuffer<'c>,
    scales: DeviceBuffer<'c>,
    offset: Option<DeviceBuffer<'c>>,
    pub(super) worst: f64,
    pub(super) launches: usize,
}

impl<'a, 'c> Replay<'a, 'c> {
    pub(super) fn new(ctx: &'c Context<'c>, gpu: &'a ClosedKernels<'c>, case: &'a serde_json::Value) -> Self {
        let name = case["name"].as_str().unwrap();
        let form = golden_form(case);
        let (n_in, n_out) = (case["n_in"].as_i64().unwrap(), case["n_out"].as_i64().unwrap());
        let exact = case["exact"].as_i64().unwrap() == 1;
        let codes = upload(ctx, &json_bytes(&case["codes"]));
        let scales = upload(ctx, &json_f32_bytes(&case["scales"]));
        let offset = form.has_offset.then(|| upload(ctx, &json_f32_bytes(&case["offset"])));
        Self { ctx, gpu, name, form, n_in, n_out, exact, codes, scales, offset, worst: 0.0, launches: 0 }
    }

    /// Launches the planned kernel on activation `x` and compares with `want`: bit for bit when the case is exact.
    fn check(&mut self, what: &str, plan: sg::Plan, x: &DeviceBuffer<'_>, want: &[f32]) {
        let (n_in, n_out) = (self.n_in, self.n_out);
        let dims = SGemvDims { n_in, n_out };
        let mut y = upload(self.ctx, &vec![0xffu8; n_out as usize * 4]);
        let s2 = matches!(plan.kernel, Kernel::S2Gemv | Kernel::S2GemvQuads | Kernel::S2GemvQ8);
        if self.form.code_bits == 2 && s2 {
            let buffers = SGemvBuffers { x, codes: &self.codes, scales: &self.scales, offset: None, y: &mut y };
            self.gpu.s2_gemv(&plan, dims, buffers).unwrap();
        } else {
            let offset = self.offset.as_ref();
            let buffers = SGemvBuffers { x, codes: &self.codes, scales: &self.scales, offset, y: &mut y };
            self.gpu.s_gemv(&plan, &self.form, dims, buffers).unwrap();
        }
        let got = f32s(&download(&y, n_out as usize * 4));
        let magnitude = want.iter().fold(1e-6f64, |a, w| a.max(f64::from(w.abs())));
        for (o, (g, w)) in got.iter().zip(want).enumerate() {
            if self.exact {
                assert_eq!(g.to_bits(), w.to_bits(), "{} {what} row {o}", self.name);
            }
            self.worst = self.worst.max(f64::from((g - w).abs()) / magnitude);
        }
        self.launches += 1;
    }

    /// The fp16-activation launches, then the split launches over the case's `block_q8_K` / `block_q8_0` activations.
    pub(super) fn run(&mut self, case: &serde_json::Value) {
        let x16: Vec<u8> =
            case["x"].as_array().unwrap().iter().flat_map(|v| (v.as_u64().unwrap() as u16).to_le_bytes()).collect();
        let (x16_b, q8k, q80) = (upload(self.ctx, &x16), json_bytes(&case["q8k"]), json_bytes(&case["q80"]));
        let (n_in, n_out, offset_present) = (self.n_in, self.n_out, self.form.has_offset);
        let y_fp16 = json_f32(&case["y_fp16"]);
        if self.exact {
            let plan = sg::plan_s_gemv(n_in, n_out, &self.form, offset_present).unwrap().unwrap();
            self.check("s_gemv", plan, &x16_b, &y_fp16);
        }
        let plan = sg::plan_s_gemv_split(n_in, n_out, &self.form, 64, offset_present).unwrap().unwrap();
        self.check("s_gemv_split64", plan, &x16_b, &y_fp16);
        if self.form.code_bits != 2 && !q8k.is_empty() {
            let b = upload(self.ctx, &q8k);
            let plan = sg::plan_s_gemv_q8k_split(n_in, n_out, &self.form).unwrap().unwrap();
            self.check("q8k_split", plan, &b, &json_f32(&case["y_q8k"]));
        }
        if self.form.code_bits != 2 && !q80.is_empty() {
            let b = upload(self.ctx, &q80);
            let plan = sg::plan_s_gemv_q8_0_split(n_in, n_out, &self.form).unwrap().unwrap();
            self.check("q8_0_split", plan, &b, &json_f32(&case["y_q80"]));
        }
    }
}
