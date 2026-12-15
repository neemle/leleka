//! Owner-thread confined asynchronous byte transport, not a source/finite/slot
//! certificate. Runtime alone maps these physical owners to genuine G/U/D roles.
use crate::{Context, DeviceBuffer, Error, Result, api, combine};
use std::rc::Rc;

pub const MAX_ASYNC_COPY_PAIRS: usize = 6;
pub type OwnedCopyPairs<'ctx> = [Option<(DeviceBuffer<'ctx>, Vec<u8>)>; MAX_ASYNC_COPY_PAIRS];

/// Actual registered staging and destination owners. No buffer is exposed while
/// pending; moving the owner cannot move a Vec allocation or a CUDA allocation.
pub struct PendingOwnedCopy<'ctx> {
    context: &'ctx Context<'ctx>,
    pairs: OwnedCopyPairs<'ctx>,
    count: usize,
    api: Option<Rc<api::AsyncApi>>,
    stream: Option<api::Stream>,
    event: Option<api::Event>,
    registered: [bool; MAX_ASYNC_COPY_PAIRS],
    attempted: bool,
    recorded: bool,
    completed: bool,
}
/// Only a real successful query/wait followed by cleanup can create this owner.
/// Completion proves copied bytes only, never their source, role or finiteness.
pub struct CompletedOwnedCopy<'ctx> {
    pairs: OwnedCopyPairs<'ctx>,
    count: usize,
}
pub enum OwnedCopyPoll<'ctx> {
    Pending(PendingOwnedCopy<'ctx>),
    Complete(CompletedOwnedCopy<'ctx>),
}
impl<'ctx> CompletedOwnedCopy<'ctx> {
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Consume the opaque receipt; all actual owners retain original order.
    pub fn into_pairs(self) -> OwnedCopyPairs<'ctx> {
        self.pairs
    }
}

fn admit_count_and_capacities(capacities: &[(usize, usize)], budget: usize) -> Result<()> {
    if !(1..=MAX_ASYNC_COPY_PAIRS).contains(&capacities.len()) {
        return Err(Error::InvalidSize);
    }
    let mut total = 0usize;
    for &(len, capacity) in capacities {
        crate::valid_size(len)?;
        if capacity < len {
            return Err(Error::InvalidSize);
        }
        total = total.checked_add(capacity).ok_or(Error::BudgetExceeded)?;
    }
    if total > budget {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
fn close_input_pairs(pairs: Vec<(DeviceBuffer<'_>, Vec<u8>)>) -> Result<()> {
    let mut result = Ok(());
    for (destination, source) in pairs {
        result = combine(result, destination.release());
        drop(source);
    }
    result
}
/// Unregisters every still-registered source (clearing its flag on success); failures fold in order.
fn unregister_sources(
    api: &api::AsyncApi,
    pairs: &mut OwnedCopyPairs<'_>,
    registered: &mut [bool; MAX_ASYNC_COPY_PAIRS],
    count: usize,
) -> Result<()> {
    let mut result = Ok(());
    for i in 0..count {
        if registered[i] {
            let (_, source) = pairs[i].as_mut().expect("registered owner retained");
            let release = api.unregister(source);
            if release.is_ok() {
                registered[i] = false;
            }
            result = combine(result, release);
        }
    }
    result
}
/// Destroys the event then the stream (dropping each handle on success); failures fold into `result` in order.
fn destroy_handles(
    api: &api::AsyncApi,
    event: &mut Option<api::Event>,
    stream: &mut Option<api::Stream>,
    mut result: Result<()>,
) -> Result<()> {
    if let Some(handle) = *event {
        let release = api.destroy_event(handle);
        if release.is_ok() {
            *event = None;
        }
        result = combine(result, release);
    }
    if let Some(handle) = *stream {
        let release = api.destroy_stream(handle);
        if release.is_ok() {
            *stream = None;
        }
        result = combine(result, release);
    }
    result
}
impl Context<'_> {
    /// Start a bounded whole-owner batch on its own NON_BLOCKING stream.
    /// The complete owned host capacities must fit this Context's byte budget;
    /// callers additionally charge their actual host and slot policy budgets.
    /// Host registration failure is an error, never pageable-copy fallback.
    pub fn copy_owned_batch_async<'ctx>(
        &'ctx self,
        pairs: Vec<(DeviceBuffer<'ctx>, Vec<u8>)>,
    ) -> Result<PendingOwnedCopy<'ctx>> {
        let admitted = self.admit_owned_pairs(&pairs);
        if let Err(primary) = admitted {
            return combine(Err(primary), close_input_pairs(pairs));
        }
        // Resolve all optional ABI symbols before any stream/register/copy.
        let api = match api::AsyncApi::load() {
            Ok(api) => Rc::new(api),
            Err(primary) => return combine(Err(primary), close_input_pairs(pairs)),
        };
        let mut pending = PendingOwnedCopy::new(self, pairs, api);
        let guard = self.enter()?;
        let launch = pending.enqueue();
        let result = combine(launch, guard.finish());
        if let Err(primary) = result {
            return pending.launch_failed(primary);
        }
        Ok(pending)
    }
    fn admit_owned_pairs(&self, pairs: &[(DeviceBuffer<'_>, Vec<u8>)]) -> Result<()> {
        if !(1..=MAX_ASYNC_COPY_PAIRS).contains(&pairs.len()) {
            return Err(Error::InvalidSize);
        }
        let mut capacities = [(0usize, 0usize); MAX_ASYNC_COPY_PAIRS];
        for (i, capacity) in capacities.iter_mut().take(pairs.len()).enumerate() {
            *capacity = self.admit_owned_pair(pairs, i)?;
        }
        admit_count_and_capacities(&capacities[..pairs.len()], self.budget)?;
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    /// Checks pair `i` against this context and the pairs before it; returns its `(len, capacity)`.
    fn admit_owned_pair(&self, pairs: &[(DeviceBuffer<'_>, Vec<u8>)], i: usize) -> Result<(usize, usize)> {
        let (destination, source) = &pairs[i];
        if !std::ptr::eq(destination.context, self) {
            return Err(Error::ContextMismatch);
        }
        if destination.bytes != source.len() {
            return Err(Error::ShapeMismatch { expected: destination.bytes, actual: source.len() });
        }
        let handle = destination.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_extent(destination.bytes)?;
        for (prior, _) in &pairs[..i] {
            let prior_handle = prior.handle.ok_or(Error::ContextPoisoned)?;
            if handle.overlaps(destination.bytes, prior_handle, prior.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok((source.len(), source.capacity()))
    }
}
impl<'ctx> PendingOwnedCopy<'ctx> {
    fn new(context: &'ctx Context<'ctx>, pairs: Vec<(DeviceBuffer<'ctx>, Vec<u8>)>, api: Rc<api::AsyncApi>) -> Self {
        let count = pairs.len();
        let mut pending = PendingOwnedCopy {
            context,
            pairs: std::array::from_fn(|_| None),
            count,
            api: Some(api),
            stream: None,
            event: None,
            registered: [false; MAX_ASYNC_COPY_PAIRS],
            attempted: false,
            recorded: false,
            completed: false,
        };
        for (i, pair) in pairs.into_iter().enumerate() {
            pending.pairs[i] = Some(pair);
        }
        pending
    }
    fn launch_failed<T>(&mut self, primary: Error) -> Result<T> {
        // Any native failure may report older asynchronous work. No pending
        // bytes or registrations are reclaimable under uncertain completion.
        if self.attempted || self.context.is_poisoned() {
            self.context.poisoned.set(true);
            self.retain_uncertain();
            return Err(primary);
        }
        // No copy has been attempted: release every successful partial
        // registration/event/stream, preserving the initial native error.
        let cleanup = self.drain_and_close();
        combine(Err(primary), cleanup)
    }
    /// Marks the context poisoned and retains every owner; hands the error back.
    fn poison_and_retain(&mut self, error: Error) -> Error {
        self.context.poisoned.set(true);
        self.retain_uncertain();
        error
    }
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    fn enqueue(&mut self) -> Result<()> {
        let api = self.api.as_ref().expect("private live ABI");
        self.stream = Some(api.create_stream()?);
        self.event = Some(api.create_event()?);
        for i in 0..self.count {
            let (_, source) = self.pairs[i].as_mut().expect("admitted whole pair");
            api.register(source)?;
            self.registered[i] = true;
        }
        let stream = self.stream.expect("actual created stream");
        for i in 0..self.count {
            let (destination, source) = self.pairs[i].as_ref().expect("admitted whole pair");
            self.attempted = true;
            api.copy(destination.handle.expect("admitted live allocation").qwen_address(), source, stream)?;
        }
        api.record(self.event.expect("actual created event"), stream)?;
        self.recorded = true;
        Ok(())
    }
    fn observe(&mut self, wait: bool) -> Result<bool> {
        if self.completed {
            return Ok(true);
        }
        if !self.recorded || self.context.is_poisoned() {
            // A copy that was attempted and is not known complete may still be reading the
            // registered host Vec and writing the destination. Under poison nothing can be
            // waited for, so every owner, registration, stream/event handle and the ABI are
            // retained (not dropped) before the primary error is returned; `drain_and_close`
            // and `Drop` then see an emptied owner and return without freeing anything.
            if self.attempted {
                self.retain_uncertain();
            }
            return Err(Error::ContextPoisoned);
        }
        let guard = self.context.enter().map_err(|primary| self.poison_and_retain(primary))?;
        let api = self.api.as_ref().expect("private live ABI");
        let event = self.event.expect("actual recorded event");
        let observed = if wait { api.wait(event).map(|()| true) } else { api.query(event) };
        let observed = combine(observed, guard.finish());
        match observed {
            Ok(true) => {
                self.completed = true;
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(primary) => Err(self.poison_and_retain(primary)),
        }
    }
    /// Poll actual CUDA event; the caller receives this same pending owner when
    /// NOT_READY, and cannot publish/read its destinations in that branch.
    pub fn poll(mut self) -> Result<OwnedCopyPoll<'ctx>> {
        if self.observe(false)? {
            self.complete().map(OwnedCopyPoll::Complete)
        } else {
            Ok(OwnedCopyPoll::Pending(self))
        }
    }
    pub fn wait(mut self) -> Result<CompletedOwnedCopy<'ctx>> {
        self.observe(true)?;
        self.complete()
    }
    fn complete(mut self) -> Result<CompletedOwnedCopy<'ctx>> {
        if !self.completed {
            return Err(Error::ContextPoisoned);
        }
        self.cleanup_transport()?;
        let pairs = std::mem::replace(&mut self.pairs, std::array::from_fn(|_| None));
        Ok(CompletedOwnedCopy { pairs, count: self.count })
    }
    /// Cancellation/draining discards the unpublished destinations only after
    /// genuine completion; first failure is preserved with all cleanup attempts.
    pub fn close(mut self) -> Result<()> {
        self.drain_and_close()
    }
    fn cleanup_transport(&mut self) -> Result<()> {
        if self.api.is_none() {
            return Ok(());
        }
        if self.context.is_poisoned() {
            self.retain_uncertain();
            return Err(Error::ContextPoisoned);
        }
        let guard = self.context.enter().map_err(|error| self.poison_and_retain(error))?;
        let api = self.api.as_ref().expect("private live ABI");
        // Completed work no longer references host storage. Still attempt every
        // unregister/destroy on partial cleanup failure, retaining failed owners.
        let mut result = unregister_sources(api, &mut self.pairs, &mut self.registered, self.count);
        result = destroy_handles(api, &mut self.event, &mut self.stream, result);
        result = combine(result, guard.finish());
        if result.is_err() {
            self.context.poisoned.set(true);
            self.retain_uncertain();
        } else {
            self.api.take();
        }
        result
    }
    fn retain_uncertain(&mut self) {
        for pair in &mut self.pairs {
            if let Some(pair) = pair.take() {
                std::mem::forget(pair);
            }
        }
        if let Some(api) = self.api.take() {
            std::mem::forget(api);
        }
        // These opaque handles have no automatic destructors. On uncertain
        // completion keep the original ABI loaded too, as existing driver does.
        let stream = self.stream.take();
        let event = self.event.take();
        if stream.is_some() || event.is_some() || self.attempted {
            std::mem::forget(Rc::clone(&self.context.driver.api));
        }
        self.registered.fill(false);
        self.recorded = false;
    }
    fn drain_and_close(&mut self) -> Result<()> {
        if self.api.is_none() {
            return Ok(());
        }
        if self.attempted && !self.completed {
            self.observe(true)?;
        }
        let transport = self.cleanup_transport();
        let mut release = Ok(());
        for pair in &mut self.pairs {
            if let Some((destination, source)) = pair.take() {
                release = combine(release, destination.release());
                drop(source);
            }
        }
        combine(transport, release)
    }
}
impl Drop for PendingOwnedCopy<'_> {
    fn drop(&mut self) {
        let _ = self.drain_and_close();
    }
}

#[cfg(test)]
mod gpu;
