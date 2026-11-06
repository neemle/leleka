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
            let fenced = self.fenced(status, &mut statuses, &mut fetched, write_fetch)?;
            if fenced.uncertain {
                // Completion is uncertain: retain every actual argument/staging
                // owner and every borrowed buffer; Context poison forbids reuse.
                std::mem::forget((fenced.reset, self.commands, self.held, statuses, fetched));
                return fenced.outcome.map(|()| unreachable!("uncertain GDN row drain"));
            }
            fenced.outcome?;
        }
        let (_, refusal) = match decode_statuses(&statuses, self.checks) {
            Ok(decoded) => decoded,
            Err(error) => {
                self.queue.failed = true;
                self.queue.context.poisoned.set(true);
                return Err(error);
            }
        };
        let next_history = if write_fetch && refusal.is_none() { Some(history_words(&fetched)?) } else { None };
        Ok(Drained { refusal, deferred: self.refusal, next_history })
    }
    /// Resets the status words, launches every command, reads the words (and the history) back and
    /// synchronizes, all inside one context entry.
    fn fenced(
        &mut self,
        status: ffi::BufferHandle,
        statuses: &mut [u8],
        fetched: &mut [u8],
        write_fetch: bool,
    ) -> Result<Fenced> {
        let zero = self.queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.zero;
        let mut reset = ffi::MmqResidentArguments::zero(status, SLOTS as u32);
        let context = self.queue.context;
        let guard = context.enter().inspect_err(|_| {
            self.queue.failed = true;
            context.poisoned.set(true);
        })?;
        let api = &context.driver.api;
        let operation = api.launch_mmq_resident(zero, SLOTS as u32, &mut reset);
        let mut operation = self.launch_commands(operation);
        if operation.is_ok() {
            operation = api.copy_to(status, statuses);
        }
        if operation.is_ok() && write_fetch {
            let source = self.fetch.ok_or(Error::InvalidQwenShape)?;
            operation = api.copy_to(source, fetched);
        }
        let sync = api.synchronize();
        let pop = guard.finish();
        Ok(self.settle(reset, [operation, sync, pop]))
    }
    /// Launches the commands in order until one fails; `operation` is the outcome so far.
    fn launch_commands(&mut self, mut operation: Result<()>) -> Result<()> {
        let context = self.queue.context;
        for command in &mut self.commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(context);
        }
        operation
    }
    /// Latches the queue and poisons the context on any failure; a failed fence or pop leaves completion uncertain.
    fn settle(&mut self, reset: ffi::MmqResidentArguments, [operation, sync, pop]: [Result<()>; 3]) -> Fenced {
        let failed = operation.is_err() || sync.is_err() || pop.is_err();
        let uncertain = sync.is_err() || pop.is_err();
        let outcome = combine(combine(operation, sync), pop);
        if failed {
            self.queue.failed = true;
            self.queue.context.poisoned.set(true);
        }
        Fenced { reset, outcome, uncertain }
    }
}

/// The result of one fenced drain: the reset arguments (to be retained when uncertain), the combined outcome
/// and whether completion is uncertain.
struct Fenced {
    reset: ffi::MmqResidentArguments,
    outcome: Result<()>,
    uncertain: bool,
}

/// The canonical next history as words, in the order fetched.
fn history_words(fetched: &[u8]) -> Result<Box<[f32]>> {
    let mut values = Vec::new();
    values.try_reserve_exact(HISTORY_BYTES / 4).map_err(|_| Error::HostAllocation)?;
    values.extend(fetched.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)));
    Ok(values.into_boxed_slice())
}
