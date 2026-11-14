//! Entry point of one shared-expert tail run: admits the inputs, drains the queue under the context guard.
//! Numeric flags are arbitrated after the final drain, so the workspace stays a bounded queue, not an operator API.

use super::shared_phases::SharedStaging;
use super::{DeviceBuffer, Error, Result, SharedExpertWeights, SharedExpertWorkspace, SharedTailCompletion};

impl<'ctx> SharedExpertWorkspace<'ctx> {
    /// Bounded completed queue, never a general asynchronous/operator API.
    /// Numeric flags are arbitrated in the original producer order after the final drain.
    pub fn compose<'lease>(
        &'lease mut self,
        activation: &'lease DeviceBuffer<'lease>,
        weights: SharedExpertWeights<'lease, 'lease>,
        packed: &'lease DeviceBuffer<'lease>,
        route_weights: &[f32; 10],
    ) -> Result<SharedTailCompletion<'lease, 'ctx>> {
        let handles = self.handles()?;
        let inputs = self.inputs(activation, &weights, packed, handles)?;
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        self.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let st = SharedStaging::new(route_weights)?;
        let mut commands = self.shared_commands((activation, packed), &weights, (&handles, &inputs))?;
        let guard = self.enter_for_drain()?;
        let mut st = st;
        let operation = self.drain_shared(&handles, &mut commands, &mut st);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        let st = self.settle_shared([operation, sync, pop], (commands, st))?;
        self.finish_shared(st, generation, (weights, activation, packed))
    }
}
