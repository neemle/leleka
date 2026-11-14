//! ONE authentic changed MTP boundary. Root schedules this ignored entry only.
//! Full heads/state stay private; output contains counts and predicates only.
use super::{
    DenseWeightCache, Dimension, DraftHeadOwners, Error, KarPleCache, KnownNext, ModelBinding, MoeWeightCache,
    MtpDecoder, MtpInput, MtpSession, MtpWindowError, MtpWindowRequest, MtpWindowSpec, OutputStage, Position,
    PrefillStepProduct, QwenForward, QwenSession, ReadyMtpChunk, Result, StepSessions, TargetStepProduct, TokenId,
    VerificationChunk, VerificationSource, WindowCaches, WindowOwners, mtp,
};
use crate::model_binding::qwen4exp_kar_ple::InheritedKarArchive;
use crate::qwen_forward::contract::Stage;
use crate::qwen_forward::session::ResetReplaySnapshot;
use leleka_cuda_driver::Driver;
use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
use std::{
    cell::RefCell,
    env,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    path::PathBuf,
    rc::Rc,
};

const VOCAB: usize = 248320;
const TRANSACTION_CAP: usize = 512 * 1024 * 1024;
const SNAPSHOT_CAP: usize = 2 * 1024 * 1024 * 1024;
// Conservatively charge complete payloads even when immutable Rc pages share.
const ROW_CAP: usize = 36 * (786432 + 30720) * 4
    + 9 * 10240 * 4
    + 12 * (8 * 2048 * 2 + (128 + 384 + 128) * 4)
    + VOCAB * 4
    + 10240 * 4
    + 65536;
const SHARD0: &str = "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3";
const SHARD1: &str = "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113";

struct RowObservation {
    token: TokenId,
    position: Position,
    head: Option<TokenId>,
    logits: Box<[u32]>,
    residual: Box<[u32]>,
    state: Option<ResetReplaySnapshot>,
}
struct Collector {
    rows: Vec<RowObservation>,
    count: usize,
}
thread_local! { static COLLECTOR: RefCell<Option<Collector>> = const { RefCell::new(None) }; }
struct Collection;

// Actual caller boundary only: inert unless the ONE fixture arms it.
thread_local! {
    static POSTCOMMIT_CANCEL: RefCell<Option<Rc<std::cell::Cell<bool>>>> = const { RefCell::new(None) };
}
struct PostcommitCancellation(Rc<std::cell::Cell<bool>>);

struct Expected {
    token: TokenId,
    head: TokenId,
    logits: Box<[u32]>,
    residual: Box<[u32]>,
    state: ResetReplaySnapshot,
}

#[derive(Default)]
struct Report {
    predicates: Vec<bool>,
    words: usize,
    guards: usize,
}

fn open_binding() -> (ModelBinding, InheritedKarArchive) {
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").expect("sealed FD missing").parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    let shard0 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0).unwrap();
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).unwrap();
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).unwrap();
    let inherited = InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE")).unwrap();
    let binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .unwrap();
    (binding, inherited)
}

/// What the teardown of the loaded stages established; the context itself is closed by the caller afterwards.
struct Teardown {
    disabled: Result<()>,
    cache_closed: Option<Result<()>>,
    dense_closed: Result<()>,
    sync: std::result::Result<(), leleka_cuda_driver::Error>,
    allocated: usize,
}

fn teardown(
    context: &Rc<leleka_cuda_driver::Context<'_>>,
    output: OutputStage<'_, '_>,
    kar: KarPleCache<'_>,
    (cache, dense): (Option<MoeWeightCache<'_>>, DenseWeightCache<'_>),
) -> Teardown {
    COLLECTOR.with(|s| {
        s.borrow_mut().take();
    });
    POSTCOMMIT_CANCEL.with(|s| {
        s.borrow_mut().take();
    });
    let drained = output.test_reset_replay_take_logits();
    drop(drained);
    let disabled = output.test_reset_replay_record(false);
    let mut cache = cache;
    let cache_closed = cache.take().map(MoeWeightCache::close);
    drop(cache);
    let dense_closed = dense.close();
    drop(kar);
    drop(output);
    let sync = context.synchronize();
    let allocated = context.allocated_bytes();
    Teardown { disabled, cache_closed, dense_closed, sync, allocated }
}

fn print_report(report: &Report) {
    eprintln!(
        "MTP_BATCH_OBSERVATION compared_head_residual_words={} predicates={} guards={} allocated_bytes=0 \
         context_closed=true speed_claim=false",
        report.words,
        report.predicates.len(),
        report.guards
    );
    assert!(report.predicates.iter().all(|p| *p), "authentic changed MTP numerical/transaction predicate failed");
    eprintln!("MTP_BATCH_COMPLETE exact=true allocated_bytes=0 context_closed=true speed_claim=false");
}

#[test]
#[ignore = "Root-only exact pinned binding/one load/changed GPU boundary; no live overlap"]
fn authentic_scalar_first_mtp_batch_prefix_rejection_cancel_and_cleanup() {
    assert!(env::var("LELEKA_STRA169_RUN_MTP_BATCH_NUMERIC").is_ok_and(|v| v == "yes"));
    let (binding, inherited) = open_binding();
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(28 * 1024 * 1024 * 1024).unwrap());
    let output = OutputStage::load(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    let mut cache = Some(MoeWeightCache::new(&binding, context.as_ref()).unwrap());
    let dense = DenseWeightCache::new(&binding, context.as_ref()).unwrap();
    let numerical = catch_unwind(AssertUnwindSafe(|| {
        check_loaded(Shared { binding: &binding, output: &output, dense: &dense, kar: &mut kar }, &context, &mut cache)
    }));
    let down = teardown(&context, output, kar, (cache, dense));
    let closed = Rc::try_unwrap(context).ok().map(|c| c.close());
    drop(binding);
    drop(inherited);
    let report = match numerical {
        Ok(r) => r,
        Err(primary) => resume_unwind(primary),
    };
    assert!(down.disabled.is_ok() && matches!(down.cache_closed, Some(Ok(()))) && down.dense_closed.is_ok());
    assert!(down.sync.is_ok() && down.allocated == 0 && matches!(closed, Some(Ok(()))));
    print_report(&report);
}
mod collection;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use collection::after_joint_publish;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use collection::collect_head;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use collection::collect_row;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use collection::collecting;
#[allow(unused_imports)]
use collection::different_token;
#[allow(unused_imports)]
use collection::observe;
#[allow(unused_imports)]
use collection::path;
#[allow(unused_imports)]
use collection::row_matches;
mod check_loaded;
#[allow(unused_imports)]
use check_loaded::{Shared, check_loaded};
