//! Original CUDA scheduling owners. Capture resources are real owned/borrowed
//! producers, retained through every replay and through uncertain retirement.
//! No public raw stream, graph, event, kernel address or readiness constructor.
#[path = "original_gpu_schedule_ffi.rs"]
mod abi;
use crate::{Context, Error, Result, combine};
use std::{
    cell::Cell,
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalStreamKind {
    BlockingCapture,
    NonBlocking,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalEventKind {
    Timing,
    Completion,
}
/// Concrete Original call-site policies: session graphs do not explicitly upload;
/// MTP and verifier window graphs upload+sync; the verifier commit does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalCapturePolicy {
    Session,
    VerifierWindow,
    VerifierCommit,
    Mtp,
    Registry,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalWait {
    Complete,
    TimedOut,
}
/// Implemented only by actual closed driver producer banks. Arbitrary public
/// host floats, pointer tables or caller readiness bits cannot mint this trait.
pub(crate) mod resources {
    pub trait Sealed {}
}
pub trait OriginalGraphResources: resources::Sealed {
    fn validate_context(&self, context: &Context<'_>) -> Result<()>;
    fn validate_replay_context(&self, context: &Context<'_>) -> Result<()> {
        self.validate_context(context)
    }
}

#[path = "mtp_original_full_graph.rs"]
mod mtp_full_graph;
/// `CUDA_ERROR_OUT_OF_MEMORY` of the driver API. Not sticky: the context is intact after it.
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
struct Stream<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Rc<abi::Api>,
    handle: Cell<Option<usize>>,
    capture: Cell<bool>,
    failed: Cell<bool>,
    sequence: Cell<u64>,
}
/// Rc is private and only genuine dependencies can retain the actual stream.
pub struct OriginalGpuStream<'ctx> {
    inner: Rc<Stream<'ctx>>,
}
/// Minted only after actual cuStreamSynchronize succeeds on this same stream.
pub struct OriginalStreamDrained<'ctx> {
    stream: Rc<Stream<'ctx>>,
    sequence: u64,
}
/// Exists only during real ThreadLocal capture. Private typed producers use the
/// actual stream handle; public callers cannot insert arbitrary kernel pointers.
pub struct OriginalCapture<'s, 'ctx> {
    stream: &'s Stream<'ctx>,
    /// claude/decode-sm120-switches (SIDE_MIXER): two side streams with their fork / join events, created before the
    /// capture begins when `set_side_streams_wanted(true)` asked for them (a verifier window with the switch on),
    /// destroyed once the capture has ended.
    side: Option<SideStreams>,
    /// While set, `stream_handle` hands out this side stream instead of the capture stream: the producers launch there.
    target: Cell<Option<usize>>,
}
#[derive(Clone, Copy)]
struct SideStreams {
    streams: [usize; 2],
    fork: [usize; 2],
    join: [usize; 2],
}
static SIDE_STREAMS_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// One actual event. Re-records are only on its same real source stream, exactly
/// as Original stage copied/used/adapt/commit events; waits retain both streams.
pub struct OriginalGpuEvent<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Rc<abi::Api>,
    handle: Option<usize>,
    kind: OriginalEventKind,
    source: Option<Rc<Stream<'ctx>>>,
    waiters: [Option<Rc<Stream<'ctx>>>; 8],
    recorded: bool,
    sequence: u64,
}
/// Keeps actual fixed-address device/mapped-host/modules/ABI resource owner R.
/// Changing replay inputs changes their DATA only, never captured kernel arguments.
pub struct OriginalGpuGraph<'ctx, R: OriginalGraphResources> {
    context: &'ctx Context<'ctx>,
    api: Rc<abi::Api>,
    graph: Option<usize>,
    exec: Option<usize>,
    done: Option<usize>,
    resources: Option<R>,
    last: Option<Rc<Stream<'ctx>>>,
    launched: bool,
    nodes: Option<usize>,
    policy: OriginalCapturePolicy,
    last_sequence: u64,
}
/// Actual submitted work exclusively borrows its graph/resources until query or
/// sync observes completion. Dropping an unfinished flight attempts a real drain.
pub struct OriginalGraphFlight<'g, 'ctx, R: OriginalGraphResources> {
    graph: &'g mut OriginalGpuGraph<'ctx, R>,
    active: bool,
}

/// Literal graph identities, with Original layer/token/window/coupled separation. `MtpChain` is a chain step
/// recorded without the flag resets (`LELEKA_DRAFT_CHAIN_PIPELINE`, greedy drafts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalGraphKey {
    LayerPre(u8),
    LayerPost(u8),
    LayerPreA(u8),
    LayerPreB(u8),
    LayerPrefix { layer: u8, stages: u8 },
    Token,
    VerifyWindow(u8),
    VerifyCommit,
    MtpPrefill { rows: u8, device_inputs: bool },
    MtpRound { rows: u8, coupled: bool },
    MtpStep { step: u8, coupled: bool },
    MtpChain { step: u8 },
    Registry { qsa: bool, tokens: u32 },
}
/// Fixed upfront capacity, capture-once/replay-many: a hit never calls either
/// resource preparation or the body. No insertion can realloc captured owners.
pub struct OriginalGraphRegistry<'ctx, R: OriginalGraphResources> {
    context: &'ctx Context<'ctx>,
    entries: Vec<(OriginalGraphKey, OriginalGpuGraph<'ctx, R>)>,
    capacity: usize,
    captures: u64,
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "original_gpu_head_bridge.rs"]
mod native_head_bridge;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "original_gpu_verify_bridge.rs"]
mod verifier_bridge;

/// Operator timing of `capture_owned` (host ms spent capturing, then instantiating + uploading), summed per thread
/// since the last `take`; read by the serve profile.
pub mod capture_timing {
    use std::cell::Cell;
    thread_local! { static SUMS: Cell<[f64; 3]> = const { Cell::new([0.0; 3]) }; }
    pub(crate) fn add(slot: usize, ms: f64) {
        SUMS.with(|s| {
            let mut v = s.get();
            v[slot] += ms;
            s.set(v);
        });
    }
    /// (capture ms, instantiate + upload ms, verifier window module loading ms) since the last call.
    pub fn take() -> (f64, f64, f64) {
        let v = SUMS.with(|s| s.replace([0.0; 3]));
        (v[0], v[1], v[2])
    }
}

#[cfg(test)]
mod oom_tests {
    use super::*;

    const OOM: Error = Error::Driver { operation: "cuGraphInstantiateWithFlags", code: CUDA_ERROR_OUT_OF_MEMORY };

    #[test]
    fn an_instantiate_out_of_memory_does_not_poison_the_context_but_every_other_failure_does() {
        let failed: Result<usize> = Err(OOM);
        // `call` (nothing recoverable): any error poisons, as it always did
        assert!(poisons(&failed, false, |_| false));
        // the instantiate step: the out-of-memory refusal leaves the context usable ...
        assert!(!poisons(&failed, false, is_graph_out_of_memory));
        // ... unless the context pop failed too, or the error is not that refusal
        assert!(poisons(&failed, true, is_graph_out_of_memory));
        for other in [
            Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 1 },
            Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 700 },
            Error::Driver { operation: "cuStreamSynchronize", code: CUDA_ERROR_OUT_OF_MEMORY },
            Error::Multiple { primary: Box::new(OOM), secondary: Box::new(Error::ContextPoisoned) },
        ] {
            assert!(poisons::<usize>(&Err(other.clone()), false, is_graph_out_of_memory), "{other:?}");
        }
        assert!(!poisons(&Ok(1usize), false, is_graph_out_of_memory));
        assert!(poisons(&Ok(1usize), true, is_graph_out_of_memory));
    }

    #[test]
    fn only_the_graph_calls_count_as_a_recoverable_out_of_memory() {
        assert!(is_graph_out_of_memory(&OOM));
        assert!(is_graph_out_of_memory(&Error::Driver { operation: "cuGraphUpload", code: 2 }));
        assert!(!is_graph_out_of_memory(&Error::Driver { operation: "cuGraphLaunch", code: 2 }));
        assert!(!is_graph_out_of_memory(&Error::Driver { operation: "cuGraphUpload", code: 999 }));
        assert!(!is_graph_out_of_memory(&Error::HostAllocation));
    }
}

mod transport;
#[allow(unused_imports)]
use transport::call;
#[allow(unused_imports)]
use transport::call_unless;
#[allow(unused_imports)]
use transport::healthy;
#[allow(unused_imports)]
use transport::injected_window_oom;
#[allow(unused_imports)]
pub(crate) use transport::is_graph_out_of_memory;
#[allow(unused_imports)]
use transport::poison;
#[allow(unused_imports)]
use transport::poisons;
#[allow(unused_imports)]
use transport::transport;
mod original_gpu_stream;
mod set_side_streams_wanted;
#[allow(unused_imports)]
use set_side_streams_wanted::drop_side;
#[allow(unused_imports)]
use set_side_streams_wanted::make_side;
#[allow(unused_imports)]
pub(crate) use set_side_streams_wanted::set_side_streams_wanted;
mod original_gpu_graph;
mod original_graph_key;
