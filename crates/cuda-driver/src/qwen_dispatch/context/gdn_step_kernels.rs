//! Context entry points for the fixed GDN step, GDN output norm, top-10 expert router and BF16 projection kernels.
//! Also holds the shared qwen_call admission-and-launch helper and the unload of the Qwen kernel set.

use super::fixed_operands::{GdnGates, GdnOutNormInput, GdnStepProducts, GdnStepResult};
use super::{
    Admission, Arguments, Asset, Context, DeviceBuffer, Error, Operation, Result, admission, execute, ffi, qwen_ffi,
    ranges_layout, unload,
};

impl Context<'_> {
    /// The unchanged recurrence consumes fixed Q/K/V ranges of completed
    /// producer allocations. No general buffer view or range is exposed.
    pub fn gdn_step_from_products_f32(
        &self,
        state: &DeviceBuffer<'_>,
        products: GdnStepProducts<'_, '_>,
        gates: GdnGates<'_, '_>,
        result: GdnStepResult<'_, '_, '_>,
    ) -> Result<()> {
        let GdnStepProducts { qk_normalized: qk, conv_activated: h } = products;
        let GdnGates { gate, beta } = gates;
        let GdnStepResult { next_state, output } = result;
        let original = Operation::GdnStep.layout();
        let (asset, owners) = self.admit_gdn_step([state, qk, h, gate, beta, &*next_state, &*output])?;
        let q = owners[1].checked_subspan(40960, 0, 8192)?;
        let k = owners[1].checked_subspan(40960, 8192, 8192)?;
        let v = owners[2].checked_subspan(40960, 16384, 24576)?;
        let handles = [owners[0], q, k, v, owners[3], owners[4], owners[5], owners[6], owners[0]];
        ranges_layout(Operation::GdnStep, original, handles, original.bytes, false)?;
        // Same asset, eight-operand ABI, geometry and completed execution as
        // the original separate-input method. Runtime retains full finite
        // producer checks and authenticated row ownership before this call.
        execute(self, &self.qwen_kernels, asset, Arguments::with_layout(Operation::GdnStep, original, handles, 0.0))
    }
    /// Admit the WHOLE real allocations, including aliases outside the
    /// consumed ranges, before deriving any private pointer operands.
    fn admit_gdn_step(&self, buffers: [&DeviceBuffer<'_>; 7]) -> Result<(&Asset, [ffi::BufferHandle; 9])> {
        let mut whole = Operation::GdnStep.layout();
        whole.bytes = [3145728, 40960, 40960, 192, 192, 3145728, 24576, 0, 0];
        whole.align = [4; 9];
        whole.count = 7;
        whole.outputs = 0b1100000;
        let request = Admission {
            operation: Operation::GdnStep,
            layout: Ok(whole),
            asset: qwen_ffi::asset(Operation::GdnStep),
            epsilon: 0.0,
            in_place: false,
        };
        let (asset, _, owners) = admission(self, &buffers, request)?;
        Ok((asset, owners))
    }
    /// The GDN output norm of the readout gated by `z`, scaled by `gamma`.
    pub fn gdn_out_norm_f32(
        &self,
        input: GdnOutNormInput<'_, '_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<()> {
        let GdnOutNormInput { readout, z } = input;
        self.qwen_call(Operation::GdnOutNorm, &[readout, z, gamma, &*output], epsilon, false)
    }
    /// One fixed512-expert/top10 router. Exact whole buffers are logits2048B,
    /// IDs40B and weights40B; each is aligned4 and owned by this Context.
    /// The typed producer validates finite logits before upload and validates
    /// IDs/weights after readback. Driver success attests completion only.
    pub fn qwen_route_top10(
        &self,
        logits: &DeviceBuffer<'_>,
        ids: &mut DeviceBuffer<'_>,
        weights: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::RouteTop10, &[logits, ids, weights], 0.0, false)
    }
    /// BF16 weights × unchanged F32 vector, using the native adaptive MMVF
    /// schedule. All raw weight/activation bit patterns remain admissible.
    /// The output is publishable only after a successful completed return.
    pub fn bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        shape: crate::Bf16ProjectionShape,
    ) -> Result<()> {
        let (asset, layout, handles) =
            admission(
                self,
                &[weights, activation, output],
                Admission {
                    operation: Operation::Bf16,
                    layout: qwen_ffi::bf16_layout(shape.rows, shape.columns),
                    asset: qwen_ffi::asset(Operation::Bf16),
                    epsilon: 0.0,
                    in_place: false,
                },
            )
            .map_err(|error| {
                if error == Error::InvalidQwenShape { Error::InvalidBf16ProjectionShape } else { error }
            })?;
        let arguments = Arguments::with_layout(Operation::Bf16, layout, handles, 0.0);
        execute(self, &self.qwen_kernels, asset, arguments)
    }
    pub(in super::super) fn qwen_call(
        &self,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        epsilon: f32,
        in_place: bool,
    ) -> Result<()> {
        let (asset, layout, handles) = admission(
            self,
            buffers,
            Admission {
                operation,
                layout: Ok(operation.layout()),
                asset: qwen_ffi::asset(operation),
                epsilon,
                in_place,
            },
        )?;
        execute(self, &self.qwen_kernels, asset, Arguments::with_layout(operation, layout, handles, epsilon))
    }
    pub(in super::super::super) fn unload_qwen_kernels(&self) -> Result<()> {
        unload(self, &self.qwen_kernels)
    }
}
