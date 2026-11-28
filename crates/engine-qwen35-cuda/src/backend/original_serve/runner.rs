//! The state of the Original owner loop: `Run` (everything `serve_load` hands the loop once the context exists) and the
//! GPU telemetry probe port the host injects. The loop's steps live in the `runner/` files.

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
    /// The engine's memory services (the governor the load installed).
    pub(in super::super) memory: &'a leleka_memory::MemoryServices,
    pub(in super::super) clock: SystemClock,
    pub(in super::super) gpu_ordinal: u32, // for the telemetry sampler (NVML indexes the same physical order)
    /// The expert tier's counters after the previous request; the owner loop keeps them for its life.
    pub(in super::super) last_tier: std::cell::RefCell<Option<leleka_memory::telemetry::TierCounters>>,
}

/// Host memory a reconfigure needs beside the soft floor: the reopened stack's pinned K/V (3.1 GiB at 262,144 cells),
/// rings and pools.
const RECONFIGURE_HEADROOM_BYTES: u64 = 4 << 30;

/// Number of checkpoint heads a pool summary carries.
const PREFIX_SUMMARY_HEADS: usize = 512;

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

mod stack_reports;
use stack_reports::CapturedIds;
use stack_reports::PhaseDurations;
use stack_reports::admission_error;
use stack_reports::capture_request;
use stack_reports::gpu_probe;
use stack_reports::log_request_end;
use stack_reports::meta_facts;
use stack_reports::open_error;
use stack_reports::publish_prefix_summary;
use stack_reports::stack_config;
use stack_reports::tier_shares_since_previous;
mod request_generation;
pub(in super::super) use request_generation::generate;
pub(in super::super) use request_generation::{ClientLink, RequestToServe, TokenVocabulary};
mod owner_run_steps;
use owner_run_steps::{
    GenerateEnv, RecordedModel, abandon_stack, close_context, close_stack, open_run_stack, publish_open,
    serve_generate, sweep_idle,
};
mod command_loop;
use command_loop::{LoopCtx, announce, answer_unload, command_loop};
mod reconfigure_command;
use reconfigure_command::{Live, ReopenEnv, reconfigure};
mod owner_run;
pub(in super::super) use owner_run::run;
