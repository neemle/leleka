//! `LELEKA_PREFILL_DEFER_GUARDS` (default on, `=0` restores the immediate guards; claude/schedule): deferred guard
//! status for the prompt producer's `run`.
//!
//! Today every `OriginalPromptDevice::run` (the hyper-connection reads and injections: about 560 per 8192-token
//! chunk) zeroes its status words with a synchronous upload, runs its kernels, drains the whole context, reads the
//! words back and refuses on the first set one: three host synchronizations and two transfers per call, each one a
//! hole in the GPU queue and a latecomer in the H2D copy FIFO. Deferred mode keeps the same words, the same kernels
//! and the same refusal, but moves the *host's look* at them:
//!   1. the words are zeroed by a stream-ordered memset (no upload, no wait);
//!   2. after the kernels the words are copied by a stream-ordered DtoH into a pinned slot and an event is recorded
//!   behind the copy;
//!   3. every other stream (and the legacy default stream) is ordered after that event on the device, which replaces
//!   the context
//!      drain that used to order the next producer after this one (the host does not wait);
//!   4. the slot is evaluated by `resolve`, in order, with the unchanged evaluation (`evaluate`): when the ring of 64
//!   slots is full, and
//!      at the points where results leave the device (final-row reads, preview/finish of the phase, row-lease
//!      teardown).
//! A failing slot poisons the context exactly like the immediate check does (every later driver call refuses with
//! `ContextPoisoned`) and returns the same error class and label as the immediate path would have, only later: work
//! enqueued after the failing run has executed on its output, but nothing of it is observable (no row is read back,
//! no phase is sealed, no session state is published) before `resolve`.
use crate::Error;
use crate::Result;

/// The evaluation of one status readback, shared by the immediate and the deferred path: any word above 1 is an
/// unknown status; then the first set word in the producer's order (`stride == 10`: PLE, row first then stage order;
/// otherwise GR, stage first over all rows).
pub(crate) fn evaluate(readback: &[u8], stride: usize, order: &[usize], labels: &[&'static str]) -> Result<()> {
    for word in readback.as_chunks::<4>().0 {
        if u32::from_le_bytes(*word) > 1 {
            return Err(Error::InvalidDriverValue("Original prompt status"));
        }
    }
    if stride == 10 {
        for row in readback.chunks_exact(stride * 4) {
            for &stage in order {
                refuse_if_set(row, stage, labels)?;
            }
        }
    } else {
        for &stage in order {
            for row in readback.chunks_exact(stride * 4) {
                refuse_if_set(row, stage, labels)?;
            }
        }
    }
    Ok(())
}

/// Refuses with the stage's label when the status word of `stage` in `row` is set.
fn refuse_if_set(row: &[u8], stage: usize, labels: &[&'static str]) -> Result<()> {
    let word = u32::from_le_bytes(row[stage * 4..stage * 4 + 4].try_into().map_err(|_| Error::InvalidQwenShape)?);
    if word != 0 {
        return Err(Error::NonFiniteMmqOutput(labels[stage]));
    }
    Ok(())
}

/// Read once: the switch. Off by default (experimental mode).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::settings::var("LELEKA_PREFILL_DEFER_GUARDS").map_or(true, |v| v != "0"))
}

/// One deferred check: the status words (`bytes` of them at `status`), their `stride`, the streams to order after the
/// readback and the labels of the guards.
#[derive(Clone, Copy)]
pub(crate) struct DeferredStatusCheck<'a> {
    pub(crate) status: crate::ffi::BufferHandle,
    pub(crate) bytes: usize,
    pub(crate) stride: usize,
    pub(crate) order: &'a [usize],
    pub(crate) labels: &'a [&'static str],
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod device {
    use super::evaluate;
    use crate::ffi::{
        BufferHandle,
        deferred_status::{Api, HostBuffer},
    };
    use crate::{Context, Error, Result};
    use std::cell::RefCell;
    use std::collections::VecDeque;

    const SLOTS: usize = 64;

    struct Check {
        slot: usize,
        bytes: usize,
        stride: usize,
        order: Vec<usize>,
        labels: Vec<&'static str>,
    }
    struct Slot {
        host: HostBuffer,
        event: usize,
    }
    struct State {
        api: Api,
        context: usize,
        slots: Vec<Slot>,
        live: VecDeque<Check>,
        head: usize,
    }
    thread_local! {
        // The contexts are single-thread owners (Rc), so one state per thread, bound to the context that created it.
        static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    fn open(context: &Context<'_>, slot_bytes: usize) -> Result<State> {
        let api = Api::load()?;
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            slots.push(Slot { host: api.host_buffer(slot_bytes)?, event: api.event()? });
        }
        Ok(State { api, context: std::ptr::from_ref(context) as usize, slots, live: VecDeque::new(), head: 0 })
    }

    /// Wait for the oldest live check and evaluate it. The first failure poisons the context; every other live copy
    /// is still waited for.
    fn resolve_oldest(context: &Context<'_>, st: &mut State) -> Result<()> {
        let Some(check) = st.live.pop_front() else { return Ok(()) };
        let slot = &st.slots[check.slot];
        st.api.wait_host(slot.event)?;
        let verdict = slot.host.view(check.bytes).and_then(|b| evaluate(b, check.stride, &check.order, &check.labels));
        if verdict.is_err() {
            context.poisoned.set(true);
            while let Some(rest) = st.live.pop_front() {
                let _ = st.api.wait_host(st.slots[rest.slot].event);
            }
        }
        verdict
    }

    /// Step 2 of a deferred run: copy the words into the slot, record its event, order every other stream after it.
    fn queue_readback(st: &State, slot_index: usize, status: BufferHandle, bytes: usize, stream: usize) -> Result<()> {
        let slot = &st.slots[slot_index];
        st.api.read_async(&slot.host, status, bytes, stream)?;
        st.api.record(slot.event, stream)?;
        for other in crate::compute_drain::streams_except(stream) {
            st.api.wait_stream(other, slot.event)?;
        }
        Ok(())
    }

    /// Step 1 of a deferred run: zero the status words, stream ordered.
    pub(crate) fn begin(
        context: &Context<'_>,
        status: BufferHandle,
        bytes: usize,
        stream: usize,
        slot_bytes: usize,
    ) -> Result<()> {
        STATE.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard
                .as_ref()
                .is_some_and(|s| s.context != std::ptr::from_ref(context) as usize || s.slots[0].host.bytes() < bytes)
            {
                if guard.as_ref().is_some_and(|s| !s.live.is_empty()) {
                    return Err(Error::ContextMismatch);
                }
                *guard = None;
            }
            if guard.is_none() {
                *guard = Some(open(context, slot_bytes.max(bytes))?);
            }
            let st = guard.as_mut().ok_or(Error::ContextPoisoned)?;
            st.api.zero_async(status, bytes, stream)
        })
    }

    /// Steps 2-3: copy the words out behind the kernels, record the event, order every other stream after it,
    /// remember the check.
    pub(crate) fn finish(context: &Context<'_>, stream: usize, spec: super::DeferredStatusCheck<'_>) -> Result<()> {
        let super::DeferredStatusCheck { status, bytes, stride, order, labels } = spec;
        STATE.with(|cell| {
            let mut guard = cell.borrow_mut();
            let st = guard.as_mut().ok_or(Error::ContextPoisoned)?;
            if st.live.len() == SLOTS {
                resolve_oldest(context, st)?;
            }
            let slot_index = st.head % SLOTS;
            st.head += 1;
            queue_readback(st, slot_index, status, bytes, stream)?;
            st.live.push_back(Check {
                slot: slot_index,
                bytes,
                stride,
                order: order.to_vec(),
                labels: labels.to_vec(),
            });
            Ok(())
        })
    }

    /// Evaluate everything outstanding, in order. Enters the context itself.
    pub(crate) fn resolve(context: &Context<'_>) -> Result<()> {
        STATE.with(|cell| {
            let mut guard = cell.borrow_mut();
            let Some(st) = guard.as_mut() else { return Ok(()) };
            if st.live.is_empty() {
                return Ok(());
            }
            if st.context != std::ptr::from_ref(context) as usize {
                return Err(Error::ContextMismatch);
            }
            let entered = context.enter()?;
            let mut result = Ok(());
            while !st.live.is_empty() {
                let r = resolve_oldest(context, st);
                if result.is_ok() {
                    result = r;
                }
            }
            let popped = entered.finish();
            result.and(popped.map(|_| ()))
        })
    }

    pub(crate) fn pending() -> usize {
        STATE.with(|cell| cell.borrow().as_ref().map_or(0, |s| s.live.len()))
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use device::{begin, finish, resolve};
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use device::pending;

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
mod unsupported {
    use crate::ffi::BufferHandle;
    use crate::{Context, Error, Result};
    pub(crate) fn begin(_: &Context<'_>, _: BufferHandle, _: usize, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn finish(_: &Context<'_>, _: usize, _: super::DeferredStatusCheck<'_>) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn resolve(_: &Context<'_>) -> Result<()> {
        Ok(())
    }
    pub(crate) fn pending() -> usize {
        0
    }
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) use unsupported::{begin, finish, pending, resolve};

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "deferred_status_gpu.rs"]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;
    fn words(rows: &[&[u32]]) -> Vec<u8> {
        rows.iter().flat_map(|r| r.iter().flat_map(|w| w.to_le_bytes())).collect()
    }
    #[test]
    fn evaluate_reports_the_first_set_stage_in_the_producers_order() {
        let labels = ["a", "b", "c", "d"];
        // GR (stride 4): stage first over all rows; order [2, 0, 1, 3]; row 1 sets stage 0 and row 2 sets stage 2
        let b = words(&[&[0, 0, 0, 0], &[1, 0, 0, 0], &[0, 0, 1, 0]]);
        assert!(matches!(evaluate(&b, 4, &[2, 0, 1, 3], &labels), Err(Error::NonFiniteMmqOutput("c"))));
        assert!(matches!(evaluate(&b, 4, &[0, 1, 2, 3], &labels), Err(Error::NonFiniteMmqOutput("a"))));
        assert!(evaluate(&words(&[&[0; 4], &[0; 4]]), 4, &[0, 1, 2, 3], &labels).is_ok());
    }
    #[test]
    fn evaluate_orders_ple_rows_before_stages_and_refuses_unknown_words() {
        let labels = ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"];
        let mut r0 = [0u32; 10];
        let mut r1 = [0u32; 10];
        r0[5] = 1;
        r1[2] = 1;
        let b = words(&[&r0, &r1]);
        // PLE: row 0 is examined before row 1 whatever the stage order
        assert!(matches!(evaluate(&b, 10, &[2, 5], &labels), Err(Error::NonFiniteMmqOutput("s5"))));
        // an unknown status (2) beats a set flag that comes earlier
        r0[0] = 2;
        let b = words(&[&r0, &r1]);
        assert!(matches!(evaluate(&b, 10, &[2, 5], &labels), Err(Error::InvalidDriverValue(_))));
    }
}
