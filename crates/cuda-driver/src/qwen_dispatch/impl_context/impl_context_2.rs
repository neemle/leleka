//! Moved out of the parent module by STRA-338: impl Context.

#[allow(unused_imports)]
use super::fixed_operands::{
    MtpGrMlpOutputs, MtpGrMlpResidual, MtpGrProducts, MtpGrWeights, MtpQuantizedInput, MtpS2SelectedExpert,
    MtpS2TileWeights,
};
use super::*;

impl Context<'_> {
    /// Source-defined fixed 2560-value embedding RMS normalization. The
    /// producer validates finite semantic output after completed dispatch.
    pub fn mtp_gr_attention_down(
        &self,
        r: &DeviceBuffer<'_>,
        weights: MtpGrWeights<'_, '_>,
        products: &mut MtpGrProducts<'_, '_>,
    ) -> Result<()> {
        let MtpGrWeights { norm, down, inject, .. } = weights;
        let MtpGrProducts { low_rank, rms_scales, injection_scores } = products;
        let operands = [r, norm, down, inject, &**low_rank, &**rms_scales, &**injection_scores];
        self.qwen_call(Operation::MtpGrAttentionDown, &operands, 0.0, false)
    }

    /// The GR attention up pass: mixes the residual streams through the up projection of the low-rank rows.
    pub fn mtp_gr_attention_up(
        &self,
        r: &DeviceBuffer<'_>,
        weights: MtpGrWeights<'_, '_>,
        products: &MtpGrProducts<'_, '_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let MtpGrWeights { norm, up, .. } = weights;
        let operands = [r, norm, up, &*products.low_rank, &*products.rms_scales, &*mixed];
        self.qwen_call(Operation::MtpGrAttentionUp, &operands, 0.0, false)
    }

    /// The GR MLP down pass: applies the previous block to the residual streams and projects them to the low-rank
    /// rows.
    pub fn mtp_gr_mlp_down(
        &self,
        residual: MtpGrMlpResidual<'_, '_>,
        weights: MtpGrWeights<'_, '_>,
        products: &mut MtpGrProducts<'_, '_>,
    ) -> Result<()> {
        let MtpGrMlpResidual { streams, previous_block_output, previous_injection } = residual;
        let MtpGrWeights { norm, down, inject, .. } = weights;
        let MtpGrProducts { low_rank, rms_scales, injection_scores } = products;
        let operands = [
            streams,
            previous_block_output,
            previous_injection,
            norm,
            down,
            inject,
            &**low_rank,
            &**rms_scales,
            &**injection_scores,
        ];
        self.qwen_call(Operation::MtpGrMlpDown, &operands, 0.0, false)
    }

    /// The GR MLP up pass: writes the updated residual streams and the mixed row from the low-rank rows.
    pub fn mtp_gr_mlp_up(
        &self,
        residual: MtpGrMlpResidual<'_, '_>,
        weights: MtpGrWeights<'_, '_>,
        products: &MtpGrProducts<'_, '_>,
        outputs: &mut MtpGrMlpOutputs<'_, '_, '_>,
    ) -> Result<()> {
        let MtpGrMlpResidual { streams, previous_block_output, previous_injection } = residual;
        let MtpGrWeights { norm, up, .. } = weights;
        let operands = [
            streams,
            previous_block_output,
            previous_injection,
            norm,
            up,
            &*products.low_rank,
            &*products.rms_scales,
            &*outputs.residual_out,
            &*outputs.mixed,
        ];
        self.qwen_call(Operation::MtpGrMlpUp, &operands, 0.0, false)
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_quantize_scaled_2560(
        &self,
        input: &DeviceBuffer<'_>,
        q: &mut DeviceBuffer<'_>,
        scales: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpQuant2560, &[input, q, scales], 0.0, false)
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_quantize_scaled_640(
        &self,
        input: &DeviceBuffer<'_>,
        q: &mut DeviceBuffer<'_>,
        scales: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpQuant640, &[input, q, scales], 0.0, false)
    }

    /// One S2 gate-up tile of the quantized expert `weights` applied to the quantized `input`.
    pub fn mtp_s2_gate_up_tile(
        &self,
        weights: MtpS2TileWeights<'_, '_>,
        input: MtpQuantizedInput<'_, '_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let operands = [weights.codes, weights.half_scales, input.values, input.scales, &*out];
        self.qwen_call(Operation::MtpS2GateUp, &operands, 0.0, false)
    }

    /// One S2 down tile of the quantized expert `weights` applied to the quantized `input`.
    pub fn mtp_s2_down_tile(
        &self,
        weights: MtpS2TileWeights<'_, '_>,
        input: MtpQuantizedInput<'_, '_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let operands = [weights.codes, weights.half_scales, input.values, input.scales, &*out];
        self.qwen_call(Operation::MtpS2Down, &operands, 0.0, false)
    }

    /// Original512-expert S2 bank; exactly640 gate then640 up results.
    /// No row/plane slices or caller geometry are exposed.
    pub fn mtp_s2_gate_up_full(
        &self,
        expert: MtpS2SelectedExpert<'_, '_>,
        input: MtpQuantizedInput<'_, '_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2GateUpFull, expert, input, out)
    }

    /// Original512-expert S2 bank; exactly2560 down results.
    pub fn mtp_s2_down_full(
        &self,
        expert: MtpS2SelectedExpert<'_, '_>,
        input: MtpQuantizedInput<'_, '_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2DownFull, expert, input, out)
    }

    /// The two closed S2 full-bank ABIs (gate-up and down), no caller geometry.
    pub(in super::super) fn mtp_s2_full_call(
        &self,
        operation: Operation,
        selected: MtpS2SelectedExpert<'_, '_>,
        input: MtpQuantizedInput<'_, '_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let MtpS2SelectedExpert { bank, expert } = selected;
        let MtpQuantizedInput { values: q, scales: xscales } = input;
        let layout = qwen_ffi::mtp_s2_full_layout(operation, expert)?;
        let (asset, layout, handles) = admission(
            self,
            &[bank, q, xscales, out],
            Admission {
                operation,
                layout: Ok(layout),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        execute(self, &self.qwen_kernels, asset, Arguments::with_layout(operation, layout, handles, 0.0))
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_swiglu_640(&self, gateup: &DeviceBuffer<'_>, out: &mut DeviceBuffer<'_>) -> Result<()> {
        self.qwen_call(Operation::MtpS2Swiglu, &[gateup, out], 0.0, false)
    }
    pub fn mtp_embedding_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpEmbeddingNorm, &[input, gamma, output], 0.0, false)
    }
    /// Normalize all four hidden streams together over exactly 10240 values.
    pub fn mtp_hidden_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpHiddenNorm, &[input, gamma, output], 0.0, false)
    }
    /// Add the normalized embedding independently to each hidden stream.
    pub fn mtp_broadcast_f32(
        &self,
        hidden: &DeviceBuffer<'_>,
        embedding: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpBroadcast, &[hidden, embedding, output], 0.0, false)
    }
}
