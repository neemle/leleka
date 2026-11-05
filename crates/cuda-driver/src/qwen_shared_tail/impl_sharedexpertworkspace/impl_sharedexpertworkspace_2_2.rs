//! Moved out of the parent module by STRA-338: impl SharedExpertWorkspace (2).

#[allow(unused_imports)]
use super::*;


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
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let kernels = self.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut route = staging(40)?;
        for (value, out) in route_weights.iter().zip(route.as_chunks_mut::<4>().0) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        let mut status_staging = staging(48)?;
        let mut scalar_staging = staging(4)?;
        let mut final_staging = staging(10240)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(2560)
            .map_err(|_| Error::HostAllocation)?;
        values.resize(2560, 0.0);
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(20)
            .map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Guard(
            kernels.guard[0],
            12,
            ffi::MmqResidentArguments::zero(handles[9], 12),
        ));
        let statuses = status_spans(handles[9])?;
        append_projection(
            &mut commands,
            kernels.gu[weights.gu_kind[0].index()],
            [inputs[1], inputs[0], handles[0]],
            handles[7],
            statuses[0],
            640,
            2560,
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[0],
            statuses[1],
            640,
        );
        append_projection(
            &mut commands,
            kernels.gu[weights.gu_kind[1].index()],
            [inputs[2], inputs[0], handles[1]],
            handles[7],
            statuses[2],
            640,
            2560,
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[1],
            statuses[3],
            640,
        );
        self.append_qwen(
            &mut commands,
            kernels.qwen[0],
            Operation::MoeSwiglu,
            &[self.buffer(0)?, self.buffer(1)?, self.buffer(2)?],
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[2],
            statuses[4],
            640,
        );
        append_projection(
            &mut commands,
            kernels.down[weights.down_kind.index()],
            [inputs[3], handles[2], handles[3]],
            handles[8],
            statuses[5],
            2560,
            640,
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[3],
            statuses[6],
            2560,
        );
        self.append_qwen(
            &mut commands,
            kernels.qwen[1],
            Operation::MoeSharedScalar,
            &[activation, weights.scalar, self.buffer(4)?],
        )?;
        append_finite(&mut commands, kernels.guard[1], handles[4], statuses[7], 1);
        self.append_qwen(
            &mut commands,
            kernels.qwen[2],
            Operation::MoeSharedScale,
            &[self.buffer(3)?, self.buffer(4)?, self.buffer(5)?],
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[5],
            statuses[8],
            2560,
        );
        append_finite(
            &mut commands,
            kernels.guard[1],
            inputs[5],
            statuses[9],
            25600,
        );
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[10],
            statuses[10],
            10,
        );
        self.append_qwen(
            &mut commands,
            kernels.qwen[3],
            Operation::MoeCombine,
            &[packed, self.buffer(10)?, self.buffer(5)?, self.buffer(6)?],
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[6],
            statuses[11],
            2560,
        );
        // All exact shapes/ranges/aliases/assets and owned staging precede the first write.
        let guard = match self.context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.failed = true;
                self.context.poisoned.set(true);
                return Err(error);
            }
        };
        let mut operation = self.context.driver.api.copy_from(handles[10], &route);
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(self.context);
        }
        // These are blocking cuMemcpyDtoH calls, in one final drain phase, not async DMA.
        if operation.is_ok() {
            operation = self
                .context
                .driver
                .api
                .copy_to(handles[9], &mut status_staging);
        }
        if operation.is_ok() {
            operation = self
                .context
                .driver
                .api
                .copy_to(handles[4], &mut scalar_staging);
        }
        if operation.is_ok() {
            operation = self
                .context
                .driver
                .api
                .copy_to(handles[6], &mut final_staging);
        }
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((
                commands,
                route,
                status_staging,
                scalar_staging,
                final_staging,
                values,
            ));
            return combine(combine(operation, sync), pop).map(|()| unreachable!("failed drain"));
        }
        combine(combine(operation, sync), pop)?;
        let mut result = [0u32; 12];
        for (out, bytes) in result.iter_mut().zip(status_staging.as_chunks::<4>().0) {
            *out = u32::from_le_bytes(*bytes);
        }
        if result.iter().enumerate().any(|(i, status)| {
            let permitted = if matches!(i, 0 | 2 | 5) { 3 } else { 1 };
            status & !permitted != 0
        }) {
            self.failed = true;
            self.context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("shared-tail numeric witness"));
        }
        let scalar = f32::from_le_bytes(scalar_staging.as_chunks::<4>().0[0]);
        let refusal = first_refusal(result, scalar);
        for (value, bytes) in values.iter_mut().zip(final_staging.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        self.generation = generation;
        Ok(SharedTailCompletion {
            workspace: self,
            _weights: weights,
            _activation: activation,
            _packed: packed,
            statuses: result,
            scalar,
            refusal,
            values: values.into_boxed_slice(),
            generation,
        })
    }
}
