//! Moved out of the parent module by STRA-338: impl Context.

#[allow(unused_imports)]
use super::*;



impl Context<'_> {
    /// Source-defined fixed 2560-value embedding RMS normalization. The
    /// producer validates finite semantic output after completed dispatch.
    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_attention_down(
        &self,
        r: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        down: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        lo: &mut DeviceBuffer<'_>,
        rs: &mut DeviceBuffer<'_>,
        injout: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrAttentionDown,
            &[r, norm, down, inject, lo, rs, injout],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_attention_up(
        &self,
        r: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        lo: &DeviceBuffer<'_>,
        rs: &DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrAttentionUp,
            &[r, norm, up, lo, rs, mixed],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_mlp_down(
        &self,
        r: &DeviceBuffer<'_>,
        bo: &DeviceBuffer<'_>,
        inj: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        down: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        lo: &mut DeviceBuffer<'_>,
        rs: &mut DeviceBuffer<'_>,
        injout: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrMlpDown,
            &[r, bo, inj, norm, down, inject, lo, rs, injout],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_mlp_up(
        &self,
        r: &DeviceBuffer<'_>,
        bo: &DeviceBuffer<'_>,
        inj: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        lo: &DeviceBuffer<'_>,
        rs: &DeviceBuffer<'_>,
        rout: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrMlpUp,
            &[r, bo, inj, norm, up, lo, rs, rout, mixed],
            0.0,
            false,
        )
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

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_s2_gate_up_tile(
        &self,
        codes: &DeviceBuffer<'_>,
        halfscales: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpS2GateUp,
            &[codes, halfscales, q, xscales, out],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_s2_down_tile(
        &self,
        codes: &DeviceBuffer<'_>,
        halfscales: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpS2Down,
            &[codes, halfscales, q, xscales, out],
            0.0,
            false,
        )
    }

    /// Original512-expert S2 bank; exactly640 gate then640 up results.
    /// No row/plane slices or caller geometry are exposed.
    pub fn mtp_s2_gate_up_full(
        &self,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2GateUpFull, bank, expert, q, xscales, out)
    }

    /// Original512-expert S2 bank; exactly2560 down results.
    pub fn mtp_s2_down_full(
        &self,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2DownFull, bank, expert, q, xscales, out)
    }

    #[allow(clippy::too_many_arguments)] // Two closed source ABIs, no caller geometry.
    pub(in super::super) fn mtp_s2_full_call(
        &self,
        operation: Operation,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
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
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, 0.0),
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_swiglu_640(
        &self,
        gateup: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpS2Swiglu, &[gateup, out], 0.0, false)
    }
    pub fn mtp_embedding_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpEmbeddingNorm,
            &[input, gamma, output],
            0.0,
            false,
        )
    }
    /// Normalize all four hidden streams together over exactly 10240 values.
    pub fn mtp_hidden_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpHiddenNorm,
            &[input, gamma, output],
            0.0,
            false,
        )
    }
    /// Add the normalized embedding independently to each hidden stream.
    pub fn mtp_broadcast_f32(
        &self,
        hidden: &DeviceBuffer<'_>,
        embedding: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpBroadcast,
            &[hidden, embedding, output],
            0.0,
            false,
        )
    }
}
