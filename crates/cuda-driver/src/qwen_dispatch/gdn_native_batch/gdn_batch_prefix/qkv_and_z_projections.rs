//! Early stages of the batched GDN prefill program: the QKV, Z and alpha/beta projections, the gates kernel,
//! the causal convolution plus SiLU (serial or tiled by chunk length) and the Q/K L2 normalization.

use super::native_projection::{NativeProjection, ProjectionOperands};
use super::{
    C, CONV_TILE, Command, DeviceBuffer, F16, F32, GDN_BATCH_EPSILON, GdnBatchPrefix, GdnBatchStage, GdnNativeFormat,
    GemmShape, HISTORY_WORDS, HV, Kernel, N, Result, Role, Step, ZV, ffi, linear,
};

impl<'lease, 'ctx> GdnBatchPrefix<'lease, 'ctx> {
    /// Native `attn_qkv` projection: dequantize to FP16, `Y[T,10240] = X . W^T`
    /// with `X` = the FP16 image of `mixed`; then the QKV scan.
    pub fn project_qkv(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        qkv: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Qkv)?;
            let bytes = self.tokens * C * F32;
            let projection = NativeProjection { format, rows: C, depth: N, output_bytes: bytes };
            let operands = ProjectionOperands {
                weights: (Role::QkvW, weights),
                scratch,
                activation: Role::MixedH,
                output: (Role::Qkv, qkv),
            };
            self.project_native(projection, operands)?;
            self.scan(GdnBatchStage::Qkv, Role::Qkv)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Native `attn_gate` (Z) projection, `Y[T,6144]`; then the Z scan.
    pub fn project_z(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        z: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Z)?;
            let bytes = self.tokens * ZV * F32;
            let projection = NativeProjection { format, rows: ZV, depth: N, output_bytes: bytes };
            let operands = ProjectionOperands {
                weights: (Role::ZW, weights),
                scratch,
                activation: Role::MixedH,
                output: (Role::Z, z),
            };
            self.project_native(projection, operands)?;
            self.scan(GdnBatchStage::Z, Role::Z)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// BF16 `ssm_alpha` then `ssm_beta` into the interleaved `ab` `[T][96]`
    /// (`alpha` at column 0, raw `beta` at column 48), each as the original
    /// does: the hi image with `beta = 0`, then, when the lo image was given,
    /// the lo image accumulated with `beta = 1`. Then the Ab scan.
    pub fn project_alpha_beta(
        &mut self,
        alpha_weights: &'lease DeviceBuffer<'lease>,
        beta_weights: &'lease DeviceBuffer<'lease>,
        ab: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Ab)?;
            let t = self.tokens;
            self.bind(Role::AlphaW, alpha_weights, HV * N * F16, false)?;
            self.bind(Role::BetaW, beta_weights, HV * N * F16, false)?;
            self.bind(Role::Ab, ab, t * 2 * HV * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            for (weights, y_offset) in [(alpha_weights, 0), (beta_weights, HV)] {
                self.push_ab_gemm(weights, y_offset, ab, (x, lo));
            }
            self.scan(GdnBatchStage::Ab, Role::Ab)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// One BF16 projection into the interleaved `ab`: the hi image with `beta = 0`, then, when given, the lo image
    /// accumulated with `beta = 1`.
    fn push_ab_gemm(
        &mut self,
        weights: &'lease DeviceBuffer<'lease>,
        y_offset: usize,
        ab: &'lease DeviceBuffer<'lease>,
        images: (&'lease DeviceBuffer<'lease>, Option<&'lease DeviceBuffer<'lease>>),
    ) {
        let t = self.tokens;
        let shape = |beta| GemmShape { tokens: t, rows: HV, depth: N, ldy: 2 * HV, y_offset, beta };
        let (x, lo) = images;
        self.commands.push(Command::Gemm { gemm: self.gemm, bf16: true, x, w: weights, y: ab, shape: shape(0.0) });
        if let Some(lo) = lo {
            self.commands.push(Command::Gemm {
                gemm: self.gemm,
                bf16: true,
                x: lo,
                w: weights,
                y: ab,
                shape: shape(1.0),
            });
        }
    }

    // ---------------------------------------------------------------- GDN kernels
    /// `gdn_gates`: `gate` and sigmoid `beta` `[T][48]` from `ab`; two scans.
    pub fn gates(
        &mut self,
        dt: &'lease DeviceBuffer<'lease>,
        ssm_a: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
        beta: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Gates)?;
            let t = self.tokens;
            let arguments = self.gate_arguments(dt, ssm_a, gate, beta)?;
            self.push_kernel(Kernel::Gates, linear(t * HV)?, &arguments)?;
            self.scan(GdnBatchStage::Gate, Role::Gate)?;
            self.scan(GdnBatchStage::Beta, Role::Beta)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Binds the gate operands; returns the kernel arguments in order.
    fn gate_arguments(
        &mut self,
        dt: &'lease DeviceBuffer<'lease>,
        ssm_a: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
        beta: &'lease DeviceBuffer<'lease>,
    ) -> Result<[ffi::KernelArg; 6]> {
        let t = self.tokens;
        let ab = self.handle(Role::Ab)?;
        let dt_h = self.bind(Role::Dt, dt, HV * F32, false)?;
        let a_h = self.bind(Role::SsmA, ssm_a, HV * F32, false)?;
        let gate_h = self.bind(Role::Gate, gate, t * HV * F32, false)?;
        let beta_h = self.bind(Role::Beta, beta, t * HV * F32, false)?;
        Ok([
            ffi::KernelArg::Pointer(ab),
            ffi::KernelArg::Pointer(dt_h),
            ffi::KernelArg::Pointer(a_h),
            ffi::KernelArg::Pointer(gate_h),
            ffi::KernelArg::Pointer(beta_h),
            ffi::KernelArg::I64(t as i64),
        ])
    }
    /// `gdn_conv`: the 4-tap causal convolution + SiLU over the chunk into `h`
    /// `[T][10240]`, and the history after the chunk into `next_history`
    /// (`history` stays untouched). Chunks of at most 64 rows use the serial
    /// walk, longer ones the tiled kernel plus the history kernel, exactly as
    /// the original launcher selects.
    pub fn conv(
        &mut self,
        history: &'lease DeviceBuffer<'lease>,
        conv_weights: &'lease DeviceBuffer<'lease>,
        next_history: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Conv)?;
            let handles = self.bind_conv(history, conv_weights, next_history, h)?;
            if self.tokens <= CONV_TILE {
                self.push_conv_serial(handles)?;
            } else {
                self.push_conv_tiled(handles)?;
            }
            self.scan(GdnBatchStage::ConvH, Role::H)?;
            self.scan(GdnBatchStage::NextHistory, Role::NextHistory)?;
            self.fetch = Some(handles[3]);
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Binds the convolution operands; returns `[qkv, history, weights, next_history, h]`.
    fn bind_conv(
        &mut self,
        history: &'lease DeviceBuffer<'lease>,
        conv_weights: &'lease DeviceBuffer<'lease>,
        next_history: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
    ) -> Result<[ffi::BufferHandle; 5]> {
        let t = self.tokens;
        let qkv = self.handle(Role::Qkv)?;
        let hist = self.bind(Role::History, history, HISTORY_WORDS * F32, false)?;
        let w = self.bind(Role::ConvW, conv_weights, C * 4 * F32, false)?;
        let next = self.bind(Role::NextHistory, next_history, HISTORY_WORDS * F32, false)?;
        let h_h = self.bind(Role::H, h, t * C * F32, false)?;
        Ok([qkv, hist, w, next, h_h])
    }
    /// Chunks of at most `CONV_TILE` rows: the serial walk.
    fn push_conv_serial(&mut self, [qkv, hist, w, next, h_h]: [ffi::BufferHandle; 5]) -> Result<()> {
        let t_arg = ffi::KernelArg::I64(self.tokens as i64);
        self.push_kernel(
            Kernel::Conv,
            ([(C / 128) as u32, 1, 1], [128, 1, 1]),
            &[
                ffi::KernelArg::Pointer(hist),
                ffi::KernelArg::Pointer(next),
                ffi::KernelArg::Pointer(qkv),
                ffi::KernelArg::Pointer(w),
                ffi::KernelArg::Pointer(h_h),
                t_arg,
            ],
        )
    }
    /// Longer chunks: the tiled kernel plus the history kernel.
    fn push_conv_tiled(&mut self, [qkv, hist, w, next, h_h]: [ffi::BufferHandle; 5]) -> Result<()> {
        let t = self.tokens;
        let t_arg = ffi::KernelArg::I64(t as i64);
        self.push_kernel(
            Kernel::ConvTiled,
            ([(C / 128) as u32, t.div_ceil(CONV_TILE) as u32, 1], [128, 1, 1]),
            &[
                ffi::KernelArg::Pointer(hist),
                ffi::KernelArg::Pointer(qkv),
                ffi::KernelArg::Pointer(w),
                ffi::KernelArg::Pointer(h_h),
                t_arg,
            ],
        )?;
        self.push_kernel(
            Kernel::ConvHist,
            ([(C / 128) as u32, 1, 1], [128, 1, 1]),
            &[ffi::KernelArg::Pointer(next), ffi::KernelArg::Pointer(hist), ffi::KernelArg::Pointer(qkv), t_arg],
        )
    }
    /// `gdn_l2`: in-place L2 normalization of the 32 Q/K heads of every row of
    /// `h` (the original's `rsqrtf(ss + eps)` with `eps = 1e-6`); then the scan.
    pub fn l2(&mut self) -> Result<()> {
        let result = (|| {
            self.ready(Step::L2)?;
            let h = self.handle(Role::H)?;
            self.push_kernel(
                Kernel::L2,
                ([32, self.tokens as u32, 1], [128, 1, 1]),
                &[ffi::KernelArg::Pointer(h), ffi::KernelArg::F32(GDN_BATCH_EPSILON)],
            )?;
            self.scan(GdnBatchStage::Qk, Role::H)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
}
