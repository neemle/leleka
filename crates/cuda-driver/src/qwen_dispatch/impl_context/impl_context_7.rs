//! Moved out of the parent module by STRA-338: impl Context (7).

#[allow(unused_imports)]
use super::*;



impl Context<'_> {
    /// Layer GR: separate products and ascending stream fused accumulation.
    /// xn/gates/products are F32[4,2560], mixed is F32[2560].
    pub fn gr_gate_mean_layer_fused_f32(
        &self,
        xn: &DeviceBuffer<'_>,
        gates: &DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::LayerGate,
            &[xn, gates, products, mixed],
            0.0,
            false,
        )
    }
    /// Final GR: the qualified unfused product/add order, without injection.
    /// xn/gates/products are F32[4,2560], mixed is F32[2560].
    pub fn gr_gate_mean_final_unfused_f32(
        &self,
        xn: &DeviceBuffer<'_>,
        gates: &DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::FinalGate,
            &[xn, gates, products, mixed],
            0.0,
            false,
        )
    }
    /// Inject shared block_out[2560] with four scalar inject values into a
    /// separate residual[4,2560] output. All values/storage are F32.
    pub fn gr_inject_residual_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        block_out: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectResidual,
            &[residual, block_out, inject, output],
            0.0,
            false,
        )
    }
    /// Same-element in-place variant of the exact same fixed injection slot.
    /// The mutable buffer is both R and R_out; no partial alias is admitted.
    pub fn gr_inject_residual_in_place_f32(
        &self,
        residual: &mut DeviceBuffer<'_>,
        block_out: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectResidual,
            &[residual, block_out, inject, residual],
            0.0,
            true,
        )
    }
}
