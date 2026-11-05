//! Moved out of the parent module by STRA-338: impl GdnRowPrefix (3).

#[allow(unused_imports)]
use super::*;



impl<'lease, 'ctx> GdnRowPrefix<'lease, 'ctx> {

    pub(in super::super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.queue.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let mut fetched = staging(if write_fetch { HISTORY_BYTES } else { 0 })?;
        if !self.commands.is_empty() {
            let zero = self
                .queue
                .kernels
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .zero;
            let mut reset = ffi::MmqResidentArguments::zero(status, SLOTS as u32);
            let context = self.queue.context;
            let guard = context.enter().inspect_err(|_| {
                self.queue.failed = true;
                context.poisoned.set(true);
            })?;
            let mut operation =
                context
                    .driver
                    .api
                    .launch_mmq_resident(zero, SLOTS as u32, &mut reset);
            for command in &mut self.commands {
                if operation.is_err() {
                    break;
                }
                operation = command.launch(context);
            }
            if operation.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && write_fetch {
                let source = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(source, &mut fetched);
            }
            let sync = context.driver.api.synchronize();
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.queue.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging
                // owner and every borrowed buffer; Context poison forbids reuse.
                std::mem::forget((reset, self.commands, self.held, statuses, fetched));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain GDN row drain"));
            }
            combine(combine(operation, sync), pop)?;
        }
        let (_, refusal) = match decode_statuses(&statuses, self.checks) {
            Ok(decoded) => decoded,
            Err(error) => {
                self.queue.failed = true;
                self.queue.context.poisoned.set(true);
                return Err(error);
            }
        };
        let next_history = if write_fetch && refusal.is_none() {
            let mut values = Vec::new();
            values
                .try_reserve_exact(HISTORY_BYTES / 4)
                .map_err(|_| Error::HostAllocation)?;
            values.extend(
                fetched
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
            Some(values.into_boxed_slice())
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            next_history,
        })
    }
}
