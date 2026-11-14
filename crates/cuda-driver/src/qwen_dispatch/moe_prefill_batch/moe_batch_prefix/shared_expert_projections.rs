//! Shared-expert stages of the MoE batch prefix: native dequantize-then-GEMM projections (gate, up, down), the SwiGLU
//! pair, the shared scalar gate, and the optional combine kernel, each followed by its finite scan.

use super::{
    Command, DeviceBuffer, Error, F16, F32, FF, GdnNativeFormat, GemmShape, MoeBatchPrefix, MoeBatchStage, MoeKernel,
    N, Result, Role, Step, ffi, format_index, linear,
};

/// The shape of one native projection: the GGUF `format`, the matrix `rows` x `depth` and the byte size of the f32
/// output.
#[derive(Clone, Copy)]
pub(in super::super) struct NativeProjection {
    pub(in super::super) format: GdnNativeFormat,
    pub(in super::super) rows: usize,
    pub(in super::super) depth: usize,
    pub(in super::super) output_bytes: usize,
}

/// The operands of one native projection: the weights, the FP16 scratch, the activation role and the output.
pub(in super::super) struct ProjectionOperands<'lease> {
    pub(in super::super) weights: (Role, &'lease DeviceBuffer<'lease>),
    pub(in super::super) scratch: &'lease DeviceBuffer<'lease>,
    pub(in super::super) activation: Role,
    pub(in super::super) output: (Role, &'lease DeviceBuffer<'lease>),
}

impl<'lease, 'ctx> MoeBatchPrefix<'lease, 'ctx> {
    // ---------------------------------------------------------------- shared expert
    /// Dequantize the exact GGUF matrix to FP16 scratch (one thread per 32-value group) and enqueue
    /// `Y[t][rows] = X . W^T` through the adapter.
    pub(in super::super) fn project_native(
        &mut self,
        projection: NativeProjection,
        operands: ProjectionOperands<'lease>,
    ) -> Result<()> {
        let NativeProjection { format, rows, depth, output_bytes } = projection;
        let ProjectionOperands { weights, scratch, activation, output } = operands;
        let t = self.tokens;
        let matrix = format.matrix_bytes(rows, depth)?;
        let half_bytes = rows * depth * F16;
        let blocks = self.bind(weights.0, weights.1, matrix, false)?;
        let scratch_handle = self.bind(Role::Scratch, scratch, half_bytes, true)?;
        self.bind(output.0, output.1, output_bytes, false)?;
        self.push_dequant(format, (blocks, scratch_handle), (rows, depth))?;
        let x = self.buffer_ref(activation)?;
        self.commands.push(Command::Gemm {
            gemm: self.gemm,
            bf16: false,
            x,
            w: scratch,
            y: output.1,
            shape: GemmShape { tokens: t, rows, depth, ldy: rows, y_offset: 0, beta: 0.0 },
        });
        Ok(())
    }
    fn push_dequant(
        &mut self,
        format: GdnNativeFormat,
        (blocks, scratch_handle): (ffi::BufferHandle, ffi::BufferHandle),
        (rows, depth): (usize, usize),
    ) -> Result<()> {
        let groups_per_row = depth / 32;
        let function = self.batch.functions.as_ref().ok_or(Error::ContextPoisoned)?.dequant[format_index(format)];
        self.push_function(
            function,
            linear(rows * groups_per_row)?,
            &[
                ffi::KernelArg::Pointer(blocks),
                ffi::KernelArg::I64(format.matrix_bytes(1, depth)? as i64),
                ffi::KernelArg::I64(0),
                ffi::KernelArg::I64(rows as i64),
                ffi::KernelArg::I64(groups_per_row as i64),
                ffi::KernelArg::Pointer(scratch_handle),
            ],
        )
    }
    /// `ffn_gate_shexp`: native dequant + FP16 GEMM from `mixed_h` into `sgate[t][640]`; then its scan.
    pub fn shared_gate(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        sgate: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Gate)?;
            let bytes = self.tokens * FF * F32;
            let projection = NativeProjection { format, rows: FF, depth: N, output_bytes: bytes };
            let operands = ProjectionOperands {
                weights: (Role::GateW, weights),
                scratch,
                activation: Role::MixedH,
                output: (Role::SGate, sgate),
            };
            self.project_native(projection, operands)?;
            self.scan(MoeBatchStage::SGate, Role::SGate)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `ffn_up_shexp`: the same into `sup[t][640]`; then its scan.
    pub fn shared_up(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        sup: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Up)?;
            let bytes = self.tokens * FF * F32;
            let projection = NativeProjection { format, rows: FF, depth: N, output_bytes: bytes };
            let operands = ProjectionOperands {
                weights: (Role::UpW, weights),
                scratch,
                activation: Role::MixedH,
                output: (Role::SUp, sup),
            };
            self.project_native(projection, operands)?;
            self.scan(MoeBatchStage::SUp, Role::SUp)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `swiglu_pair`: `H[t][640] = hf_sat(silu(sgate) * sup)` as FP16; then its scan.
    pub fn swiglu(&mut self, sh_h: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::Swiglu)?;
            let t = self.tokens;
            let gate = self.handle(Role::SGate)?;
            let up = self.handle(Role::SUp)?;
            let h = self.bind(Role::ShH, sh_h, t * FF * F16, false)?;
            self.push_kernel(
                MoeKernel::SwigluPair,
                linear(t * FF)?,
                &[
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(up),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(MoeBatchStage::ShH, Role::ShH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `ffn_down_shexp`: native dequant + FP16 GEMM from the FP16 H into `shared[t][2560]`; then its scan.
    pub fn shared_down(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        shared: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Down)?;
            let bytes = self.tokens * N * F32;
            let projection = NativeProjection { format, rows: N, depth: FF, output_bytes: bytes };
            let operands = ProjectionOperands {
                weights: (Role::DownW, weights),
                scratch,
                activation: Role::ShH,
                output: (Role::Shared, shared),
            };
            self.project_native(projection, operands)?;
            self.scan(MoeBatchStage::Shared, Role::Shared)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Shared scalar gate: BF16 `sg[t] = mixed_bf . wgi` with `N = 1` (hi pass `beta = 0`, then the lo pass with
    /// `beta = 1` when given); then its scan. `scalar_w` is the exact BF16 `[2560]` vector.
    pub fn shared_scalar(
        &mut self,
        scalar_w: &'lease DeviceBuffer<'lease>,
        sg: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Scalar)?;
            let t = self.tokens;
            self.bind(Role::ScalarW, scalar_w, N * F16, false)?;
            self.bind(Role::Sg, sg, t * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            let shape = |beta| GemmShape { tokens: t, rows: 1, depth: N, ldy: 1, y_offset: 0, beta };
            self.commands.push(Command::Gemm { gemm: self.gemm, bf16: true, x, w: scalar_w, y: sg, shape: shape(0.0) });
            if let Some(lo) = lo {
                self.commands.push(Command::Gemm {
                    gemm: self.gemm,
                    bf16: true,
                    x: lo,
                    w: scalar_w,
                    y: sg,
                    shape: shape(1.0),
                });
            }
            self.scan(MoeBatchStage::Sg, Role::Sg)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- combine (optional)
    /// `moe_combine`: `bo[t][d] = sum_k fmaf(w[t][k], Dm[slot[t][k]][d]) + shared[t][d] * sigmoid(sg[t])`. `dm` is
    /// the exact `[10 * t][2560]` f32 routed-down matrix, `slot` the HOST row map `[t][10]`: it must be a permutation
    /// of `0..10 * t` (the original's expert-sorted slot assignment) and is checked here, then copied into the
    /// owner's private device map, so the combine can never read outside `dm`. `bo` is the output. Optional: a window
    /// may finish without it.
    pub fn combine(
        &mut self,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = if self.combine_only { Err(Error::InvalidQwenShape) } else { self.combine_body(dm, slot, bo) };
        self.latch(result)
    }
}
