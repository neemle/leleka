//! The inventory scenario: the allocation inventory and the load ledger at idle, after a long request and with the
//! prefix cache full.
use super::{
    Admission, Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError,
    BackendIdentity, CacheCounts, Census, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode,
    EvaluationMeasurement, EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent,
    GenerationRequest, GenerationSink, GenerationStream, GenerationTerminal, Governor, HostProc, InferenceMode,
    InheritedKarArchive, InputBindingError, KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig,
    LOAD_CONFIG_VERSION, Level, LoadedModel, MeasurementFailure, Mem, ModelBinding, ModelDescriptor, Mutex, Ordering,
    OriginalServeChoice, OriginalServeMode, OriginalServeOptions, OriginalServeStack, PathBuf, PrefixBudget,
    PrefixCacheOptions, PrefixConfig, PrefixTail, Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc, Receiver,
    RecentIds, RequestShape, RuntimeConfig, ServeError, ServeRequest, Sha256, StackConfig, SupportedModelTuple,
    SyncSender, SystemClock, Tokenizer, Tolerances, Usage, VerifiedGgufFile, WindowWitness, guard, inventory, list,
    number, print_report,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};

/// The number after `key` in a prefix metrics line.
fn metric(line: &str, key: &str) -> Option<u64> {
    line.split(key).nth(1).and_then(|s| s.split_whitespace().next()).and_then(|s| s.parse::<u64>().ok())
}
impl Mem<'_, '_> {
    pub(super) fn inventory(&mut self) {
        for target in list("LELEKA_MEM_TOKENS", "180000") {
            self.long_request(target);
        }
        self.fill_prefix_cache();
        self.governor.sample_now();
        print_report("prefix-full");
        self.census_line("prefix-full");
    }
    fn long_request(&mut self, target: usize) {
        let prompt = self.prompt_for("<|im_start|>user\nSummarise.\n", 1, target);
        let started = std::time::Instant::now();
        match self.serve(&prompt, 8, None, None) {
            Ok((out, prompt_ms, decode_ms, reused)) => eprintln!(
                "MEM-REQ tokens={} prompt_ms={prompt_ms:.0} decode_ms={decode_ms:.0} reused={reused} out={} \
                 wall_s={:.1}",
                prompt.len(),
                out.len(),
                started.elapsed().as_secs_f64()
            ),
            Err(e) => self.failed.push(format!("{target}: {e:?}")),
        }
        self.governor.sample_now();
        self.guard("after a long request");
        print_report(&format!("after-{target}"));
        self.census_line(&format!("after-{target}"));
    }
    /// Fills the prefix cache: distinct sessions until the store is at its budget.
    fn fill_prefix_cache(&mut self) {
        let fill = number("LELEKA_MEM_FILL_TOKENS", 20_000);
        for i in 0..number("LELEKA_MEM_FILL_MAX", 80) {
            if !self.fill_session(i, fill) {
                break;
            }
        }
    }
    /// One more session; false when the fill is over (a failure or the store is full).
    fn fill_session(&mut self, i: usize, fill: usize) -> bool {
        let prompt = self.prompt(&format!("<|im_start|>user\nSession {i}.\n"), (i % 2) as u8, fill);
        if let Err(e) = self.serve(&prompt, 4, None, None) {
            self.failed.push(format!("fill {i}: {e:?}"));
            return false;
        }
        self.guard("filling the prefix cache");
        let line = self.stack.prefix_metrics().unwrap_or_default();
        if i % 4 == 0 {
            eprintln!("MEM-FILL i={i} {line}");
        }
        let used = metric(&line, "used_mib=").unwrap_or(0);
        let budget = metric(&line, "budget_mib=").unwrap_or(u64::MAX);
        if used * 100 >= budget * 97 {
            eprintln!("MEM-FILL full at i={i}: {line}");
            return false;
        }
        true
    }
}
