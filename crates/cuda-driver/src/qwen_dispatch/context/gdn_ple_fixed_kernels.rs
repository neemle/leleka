//! Context entry points for the fixed Qwen kernels of QSA (block top-k, attend, gate), MoE (SwiGLU, shared scalar,
//! combine), PLE and GDN steps; thin typed wrappers that hand their buffers to qwen_call.

use super::fixed_operands::{GdnConvResult, GdnGates, GdnQkv, GdnStepResult, PleConvResult, QsaPackedKv};
use super::{Context, DeviceBuffer, Operation, Result};

impl Context<'_> {
    /// Closed QSA block topk; unqualified assets refuse before mutation.
    pub fn qsa_block_topk(&self, scores: &DeviceBuffer<'_>, ids: &mut DeviceBuffer<'_>, position: u32) -> Result<()> {
        self.qsa_call(Operation::QsaBlockTopk, &[scores, ids], position)
    }

    /// Closed QSA attend; unqualified assets refuse before mutation.
    pub fn qsa_attend(
        &self,
        query: &DeviceBuffer<'_>,
        packed_kv: QsaPackedKv<'_, '_>,
        output: &mut DeviceBuffer<'_>,
        width: u32,
    ) -> Result<()> {
        let QsaPackedKv { key, value } = packed_kv;
        self.qsa_call(Operation::QsaAttend, &[query, key, value, &*output], width)
    }

    /// Closed QSA gate f32; unqualified assets refuse before mutation.
    pub fn qsa_gate_f32(
        &self,
        attention: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaGate, &[attention, gate, output], 0.0, false)
    }

    /// Native quantized-expert SwiGLU on two fixed 640-value F32 vectors.
    pub fn moe_swiglu_f32(
        &self,
        gate: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MoeSwiglu, &[gate, up, output], 0.0, false)
    }

    /// Original BF16-rounded activation and DOUBLE shared scalar reduction.
    pub fn moe_shared_scalar_f32_bf16(
        &self,
        input: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MoeSharedScalar, &[input, weights, output], 0.0, false)
    }

    /// Scale one shared 2560-value vector by its completed scalar gate.
    pub fn moe_shared_scale_f32(
        &self,
        input: &DeviceBuffer<'_>,
        scalar: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MoeSharedScale, &[input, scalar, output], 0.0, false)
    }

    /// Original ordered DOUBLE reduction of ten routed outputs plus shared.
    /// All buffers store F32; only the fixed kernel's accumulator is F64.
    pub fn moe_combine_f64(
        &self,
        parts: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        shared: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MoeCombine, &[parts, weights, shared, output], 0.0, false)
    }

    /// Fixed PLE value projection: BF16-rounded activation, source double sum.
    pub fn ple_value_bf16_f32(
        &self,
        embedding: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleValue, &[embedding, weights, output], 0.0, false)
    }

    /// Complete fixed PLE Value projection; forty CTAs preserve each serial row sum.
    pub fn ple_value_full_bf16_f32(
        &self,
        embedding: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleValueFull, &[embedding, weights, output], 0.0, false)
    }

    /// Four PLE streams with the source's ordinary CUDA normalization profile.
    pub fn ple_grouped_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleNorm, &[input, gamma, output], 0.0, false)
    }

    pub fn ple_signed_gate_f32(
        &self,
        key: &DeviceBuffer<'_>,
        query: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleGate, &[key, query, output], 0.0, false)
    }

    pub fn ple_broadcast_f32(
        &self,
        value: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleBroadcast, &[value, gate, output], 0.0, false)
    }

    /// Nine row-fastest history entries per channel; candidate outputs disjoint.
    pub fn ple_conv_history_f32(
        &self,
        prior: &DeviceBuffer<'_>,
        normalized: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        result: PleConvResult<'_, '_, '_>,
    ) -> Result<()> {
        let PleConvResult { output, next_history } = result;
        self.qwen_call(Operation::PleConv, &[prior, normalized, weights, &*output, &*next_history], 0.0, false)
    }

    pub fn ple_residual_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        gated: &DeviceBuffer<'_>,
        convolution: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleResidual, &[residual, gated, convolution, output], 0.0, false)
    }

    /// Fixed decomposed GDN convolution over10240 channels and three prior taps.
    pub fn gdn_conv_silu_f32(
        &self,
        history: &DeviceBuffer<'_>,
        input: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        result: GdnConvResult<'_, '_, '_, '_>,
    ) -> Result<()> {
        let GdnConvResult { next_history, raw, activated } = result;
        let operands = [history, input, weights, &*next_history, &*raw, &*activated];
        self.qwen_call(Operation::GdnConv, &operands, 0.0, false)
    }
    /// Normalizes32 Q/K rows. Only the first4096 F32 values are written.
    pub fn gdn_qk_l2_f32(&self, h: &DeviceBuffer<'_>, normalized: &mut DeviceBuffer<'_>, epsilon: f32) -> Result<()> {
        self.qwen_call(Operation::GdnQk, &[h, normalized], epsilon, false)
    }
    pub fn gdn_beta_sigmoid_f32(&self, beta: &DeviceBuffer<'_>, output: &mut DeviceBuffer<'_>) -> Result<()> {
        self.qwen_call(Operation::GdnBeta, &[beta, output], 0.0, false)
    }
    pub fn gdn_gate_softplus_f32(
        &self,
        alpha: &DeviceBuffer<'_>,
        dt: &DeviceBuffer<'_>,
        a: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::GdnGate, &[alpha, dt, a, output], 0.0, false)
    }
    /// Fixed state[(row*48+head)*128+column]; outputs are disjoint candidates.
    pub fn gdn_step_f32(
        &self,
        state: &DeviceBuffer<'_>,
        qkv: GdnQkv<'_, '_>,
        gates: GdnGates<'_, '_>,
        result: GdnStepResult<'_, '_, '_>,
    ) -> Result<()> {
        let GdnQkv { q, k, v } = qkv;
        let GdnGates { gate, beta } = gates;
        let GdnStepResult { next_state, output } = result;
        let operands = [state, q, k, v, gate, beta, &*next_state, &*output];
        self.qwen_call(Operation::GdnStep, &operands, 0.0, false)
    }
}
