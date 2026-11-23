//! The loaded real owners the single-load GPU proofs share: the pinned binding over the inherited sealed archive,
//! the device owners built on one bounded Context, a phase run on a fresh target owner, and the teardown whose
//! results are asserted only after every attempt was made. Opening and scheduling stay with each proof.
#[cfg(feature = "preview-path")]
use super::{DenseWeightCache, KarPleCache, MoeWeightCache, OutputStage, QwenSession};
use super::{
    InheritedKarArchive, ModelBinding, PathBuf, Qwen4ExpArtifact, Rc, SHARD0, SHARD1, Tokenizer, VerifiedGgufFile,
};
use std::{
    env,
    panic::{AssertUnwindSafe, catch_unwind},
};

pub(in super::super) const DEVICE_BUDGET: usize = 28 * 1024 * 1024 * 1024;

/// Each proof names its own input-path error text.
pub(in super::super) type RequiredPath = fn(&str) -> PathBuf;

pub(in super::super) fn require_opt_in(flag: &str) {
    assert!(env::var(flag).is_ok_and(|value| value == "yes"), "explicit prefix GPU proof opt-in required");
}

fn kar_descriptor() -> u32 {
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid inherited sealed archive descriptor");
    assert!((3..=1048576).contains(&fd));
    fd
}

fn verified_artifact(required_path: RequiredPath) -> Qwen4ExpArtifact {
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned prefix shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned prefix shard1 verification failed");
    Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned prefix artifact binding failed")
}

fn bind_inherited(
    artifact: Qwen4ExpArtifact,
    fd: u32,
    required_path: RequiredPath,
) -> (ModelBinding, InheritedKarArchive) {
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("pinned inherited sealed KAR admission failed");
    let binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
        &leleka_model_format::verify_stamp::VerifyPolicy::default(),
    )
    .expect("actual pinned KAR+MTP binding failed");
    (binding, inherited)
}

/// The pinned binding over the inherited sealed archive.
pub(in super::super) fn bind_pinned(required_path: RequiredPath) -> (ModelBinding, InheritedKarArchive) {
    let fd = kar_descriptor();
    let artifact = verified_artifact(required_path);
    bind_inherited(artifact, fd, required_path)
}

/// The pinned binding with the verified tokenizer and EOS of the same artifact.
pub(in super::super) struct PinnedTokenizer {
    pub(in super::super) binding: ModelBinding,
    pub(in super::super) inherited: InheritedKarArchive,
    pub(in super::super) tokenizer: Tokenizer,
    pub(in super::super) eos: u32,
}

pub(in super::super) fn bind_pinned_with_tokenizer(required_path: RequiredPath) -> PinnedTokenizer {
    let fd = kar_descriptor();
    let artifact = verified_artifact(required_path);
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .expect("verified prefix tokenizer construction failed");
    let eos = *metadata.special_ids.get("tokenizer.ggml.eos_token_id").expect("verified prefix EOS absent");
    let (binding, inherited) = bind_inherited(artifact, fd, required_path);
    PinnedTokenizer { binding, inherited, tokenizer, eos }
}

/// The refusal text of the plain MoE/MTP cache constructors.
pub(in super::super) const MOE_REFUSAL: &str = "actual MoE/MTP device cache unavailable";

/// The MoE/MTP cache constructor of a proof with the text its refusal reports.
pub(in super::super) type MoeCtor<'ctx> = (
    fn(
        &ModelBinding,
        &'ctx leleka_cuda_driver::Context<'ctx>,
    ) -> crate::qwen_forward::contract::Result<MoeWeightCache<'ctx>>,
    &'static str,
);

/// The device owners of one proof, all on the same bounded Context.
pub(in super::super) struct Owners<'ctx> {
    pub(in super::super) output: OutputStage<'ctx, 'ctx>,
    pub(in super::super) kar: KarPleCache<'ctx>,
    pub(in super::super) moe: MoeWeightCache<'ctx>,
    pub(in super::super) dense: DenseWeightCache<'ctx>,
}

impl<'ctx> Owners<'ctx> {
    pub(in super::super) fn load(
        binding: &ModelBinding,
        context: &'ctx leleka_cuda_driver::Context<'ctx>,
        (new_moe, moe_refusal): MoeCtor<'ctx>,
    ) -> Self {
        let output = OutputStage::load(binding, context).expect("resident prefix output head unavailable");
        let kar = KarPleCache::new(context, binding.kar_ple_binding().expect("actual KAR binding absent"))
            .expect("actual KAR device cache unavailable");
        let moe = new_moe(binding, context).expect(moe_refusal);
        let dense = DenseWeightCache::new(binding, context).expect("actual dense device cache unavailable");
        Owners { output, kar, moe, dense }
    }

    /// Run a `test_*_on_loaded` phase on a genuine fresh target owner, catching a numerical panic.
    pub(in super::super) fn run<R>(
        &mut self,
        binding: &ModelBinding,
        context: &Rc<leleka_cuda_driver::Context<'ctx>>,
        test: impl FnOnce(
            &ModelBinding,
            &mut QwenSession<'ctx>,
            &OutputStage<'ctx, 'ctx>,
            &mut KarPleCache<'ctx>,
            &mut MoeWeightCache<'ctx>,
            &DenseWeightCache<'ctx>,
        ) -> R,
    ) -> std::thread::Result<R> {
        fresh_owner_phase(binding, context, |chunk| {
            test(binding, chunk, &self.output, &mut self.kar, &mut self.moe, &self.dense)
        })
    }

    /// Attempt teardown even after a numerical assertion: no new device work, no poison reset, no current live
    /// runtime/process is involved. `disable_capture` also detaches the capture observation from the output head.
    pub(in super::super) fn close(self, disable_capture: bool) -> Teardown {
        let Owners { output, kar, moe, dense } = self;
        let observation_disabled = !disable_capture || crate::qwen_forward::oracle_capture::disable(&output).is_ok();
        let moe_closed = moe.close().is_ok();
        let dense_closed = dense.close().is_ok();
        drop(kar);
        drop(output);
        Teardown { observation_disabled, moe_closed, dense_closed, synchronized: false, allocated: 0, closed: false }
    }
}

/// What the teardown attempts reported; asserted only after every attempt was made.
pub(in super::super) struct Teardown {
    observation_disabled: bool,
    moe_closed: bool,
    dense_closed: bool,
    synchronized: bool,
    allocated: usize,
    closed: bool,
}

impl Teardown {
    /// Synchronize, count what is still allocated and close the Context when nothing else holds it.
    pub(in super::super) fn close_context(&mut self, context: Rc<leleka_cuda_driver::Context<'_>>) {
        (self.synchronized, self.allocated, self.closed) = close_context_flags(context);
    }

    pub(in super::super) fn assert_clean(&self) {
        assert!(self.observation_disabled, "final capture observation cleanup failed");
        assert!(self.moe_closed, "prefix MoE/MTP teardown failed");
        assert!(self.dense_closed, "prefix dense teardown failed");
        assert!(self.synchronized, "prefix final synchronization failed");
        assert_eq!(self.allocated, 0, "prefix proof retained owned device buffers");
        assert!(self.closed, "prefix Context teardown failed");
    }
}

/// Synchronize, count what is still allocated and close the Context when nothing else holds it:
/// (synchronized, allocated bytes, Context closed).
pub(in super::super) fn close_context_flags(context: Rc<leleka_cuda_driver::Context<'_>>) -> (bool, usize, bool) {
    let synchronized = context.synchronize().is_ok();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(context) => context.close().is_ok(),
        Err(context) => {
            drop(context);
            false
        }
    };
    (synchronized, allocated, closed)
}

/// Run one phase on a genuine fresh target owner of the admitted binding/context, catching a numerical panic.
pub(in super::super) fn fresh_owner_phase<'driver, R>(
    binding: &ModelBinding,
    context: &Rc<leleka_cuda_driver::Context<'driver>>,
    phase: impl FnOnce(&mut QwenSession<'driver>) -> R,
) -> std::thread::Result<R> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut chunk = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
        let report = phase(&mut chunk);
        drop(chunk);
        report
    }))
}

/// A phase's report, or its panic resumed once every teardown attempt has been made.
pub(in super::super) fn unwrap_phase<T, E: std::fmt::Debug>(
    phase: std::thread::Result<Result<T, E>>,
    refusal: &str,
) -> T {
    match phase {
        Ok(report) => report.expect(refusal),
        Err(primary) => std::panic::resume_unwind(primary),
    }
}
