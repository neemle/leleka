//! Defines `GpuProbe`, `Run`.
//! Split out of `original_serve` to keep its files under the line limit.

use super::super::{
    ActiveGuard, BackendError, Command, DeferredTail, ErrorCode, FinishReason, GENERATION_TIMEOUT, GenerationEvent,
    GenerationFailure, GenerationSink, GenerationTerminal, LoadPhase, LoadedModel, ModelBinding, QUEUE, Reply, Shared,
    Tokenizer, Usage, Utf8Pending, clock_seed, emit_event, emit_terminal, exhausted, invalid, load_failure,
    prepare_prompt, request_sampler, unavailable,
};
use super::{OriginalServeOptions, PREFIX_SUMMARY, PrefixTail, context_fits};

type GpuProbe = Box<dyn Fn() -> Option<leleka_memory::telemetry::GpuSample> + Send + Sync>;
use crate::qwen_forward::{
    contract::Error as ForwardError,
    original_serve_engine::ServeStop,
    original_serve_request::{Admission, ServeDevice, ServeError, ServeRequest},
    original_serve_stack::{OriginalServeStack, StackConfig},
    original_serve_verifier::ServeFailure,
};
use leleka_backend_api::GenerationRequest;
use std::{
    path::PathBuf,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::Duration,
};
use {
    crate::idle_sweep::IdleSweep,
    leleka_obs::time::{Clock, SystemClock},
};

/// Everything the Original owner loop needs from `serve_load` once the context exists.
pub(in super::super) struct Run<'a, 'd> {
    pub(in super::super) context_tokens: u32,
    pub(in super::super) rx: &'a Receiver<Command>,
    pub(in super::super) shared: &'a Shared,
    pub(in super::super) binding: ModelBinding,
    pub(in super::super) context: Rc<leleka_cuda_driver::Context<'d>>,
    pub(in super::super) tokenizer: Tokenizer,
    pub(in super::super) eos: u32,
    pub(in super::super) loaded: LoadedModel,
    pub(in super::super) reply: &'a Reply<LoadedModel>,
    pub(in super::super) options: &'a OriginalServeOptions,
    /// The model files, for the start-up report only (size and mtime are read; the content never is).
    pub(in super::super) model_files: Vec<PathBuf>,
    pub(in super::super) clock: SystemClock,
    pub(in super::super) gpu_ordinal: u32, // for the telemetry sampler (NVML indexes the same physical order)
}

/// Host memory a reconfigure needs beside the soft floor: the reopened stack's pinned K/V (3.1 GiB at 262,144 cells),
/// rings and pools.
const RECONFIGURE_HEADROOM_BYTES: u64 = 4 << 30;

/// Number of checkpoint heads a pool summary carries.
const PREFIX_SUMMARY_HEADS: usize = 512;

/// The expert tier's counters after the previous request, to turn the stack-lifetime figures into a request's share.
static PREVIOUS_TIER: std::sync::Mutex<Option<leleka_memory::telemetry::TierCounters>> = std::sync::Mutex::new(None);

#[cfg(test)]
mod capture_tests {
    use super::*;

    #[test]
    fn a_captured_request_is_json_with_the_ids_and_one_line_per_request_in_the_id_files() {
        let dir = std::env::temp_dir().join(format!("leleka-capture-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let request = GenerationRequest {
            request_id: "r".into(),
            prompt: String::new(),
            max_output_tokens: 64,
            temperature_milli: 0,
            sampling: Default::default(),
        };
        capture_request(&dir, CapturedIds { prompt: &[1, 2, 3], generated: &[7, 8] }, &request, 2, 1);
        capture_request(&dir, CapturedIds { prompt: &[1, 2, 3, 7, 8, 9], generated: &[5] }, &request, 1, 4);
        let names: Vec<String> =
            std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        let first = names.iter().filter(|n| n.starts_with("req-")).min().cloned().unwrap();
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join(&first)).unwrap()).unwrap();
        assert_eq!(doc["prompt_ids"], serde_json::json!([1, 2, 3]));
        assert_eq!(doc["generated_ids"], serde_json::json!([7, 8]));
        assert_eq!(doc["max_new"], 64);
        assert!(doc["top_k"].is_null());
        let prompts = std::fs::read_to_string(dir.join("prompts.ids")).unwrap();
        assert_eq!(prompts.lines().count(), 2);
        assert!(prompts.lines().any(|l| l == "1,2,3,7,8,9"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[path = "runner/stack_config_and_reports.rs"]
mod stack_config_and_reports;
#[allow(unused_imports)]
use stack_config_and_reports::CapturedIds;
#[allow(unused_imports)]
use stack_config_and_reports::PhaseDurations;
#[allow(unused_imports)]
use stack_config_and_reports::admission_error;
#[allow(unused_imports)]
use stack_config_and_reports::capture_request;
#[allow(unused_imports)]
use stack_config_and_reports::gpu_probe;
#[allow(unused_imports)]
use stack_config_and_reports::log_request_end;
#[allow(unused_imports)]
use stack_config_and_reports::meta_facts;
#[allow(unused_imports)]
use stack_config_and_reports::open_error;
#[allow(unused_imports)]
use stack_config_and_reports::publish_prefix_summary;
#[allow(unused_imports)]
use stack_config_and_reports::stack_config;
#[path = "runner/request_generation.rs"]
mod request_generation;
#[allow(unused_imports)]
pub(in super::super) use request_generation::generate;
#[allow(unused_imports)]
pub(in super::super) use request_generation::{ClientLink, RequestToServe, TokenVocabulary};
#[path = "runner/owner_run_steps.rs"]
mod owner_run_steps;
#[allow(unused_imports)]
use owner_run_steps::{
    GenerateEnv, RecordedModel, abandon_stack, close_context, close_stack, open_run_stack, publish_open,
    serve_generate, sweep_idle,
};
#[path = "runner/command_loop.rs"]
mod command_loop;
#[allow(unused_imports)]
use command_loop::{LoopCtx, announce, answer_unload, command_loop};
#[path = "runner/reconfigure_command.rs"]
mod reconfigure_command;
#[allow(unused_imports)]
use reconfigure_command::{Live, ReopenEnv, reconfigure};
#[path = "runner/owner_run.rs"]
mod owner_run;
#[allow(unused_imports)]
pub(in super::super) use owner_run::run;
