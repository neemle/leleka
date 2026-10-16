//! The real engine: the gpt-oss decoder behind the [`Decoder`] trait.

use crate::serve::Decoder;
use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, PrefillAccelerator, State};
use leleka_tokenizer::gguf_bpe::GgufBpe;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub struct GptOssEngine {
    model: Model,
    state: State,
    context: usize,
    /// Optional prefill on other hardware, used when at least `accelerate_from` prompt tokens need
    /// computing. The CPU worker itself has none; the GPU worker installs one.
    accelerator: Option<Box<dyn PrefillAccelerator + Send>>,
    accelerate_from: usize,
    /// EXPERIMENTAL: exact speculative decoding from prompt lookup (see `leleka_gptoss::speculate`).
    speculate: bool,
}

impl GptOssEngine {
    /// Switch exact prompt-lookup speculative decoding on or off (off by default).
    pub fn set_speculation(&mut self, on: bool) {
        self.speculate = on;
    }

    /// Run long prefills (at least `min_tokens` tokens to compute) on `accelerator`. If it fails, the
    /// request is redone on the CPU and the accelerator is dropped for the rest of the session.
    pub fn set_accelerator(
        &mut self,
        accelerator: Box<dyn PrefillAccelerator + Send>,
        min_tokens: usize,
    ) {
        self.accelerator = Some(accelerator);
        self.accelerate_from = min_tokens;
    }
}

/// What loading found out, for the log and the stop tokens.
pub struct Loaded {
    pub engine: GptOssEngine,
    /// Tokens that end a generation: the end-of-generation markers of the Harmony format.
    pub stop_tokens: Vec<u32>,
}

pub struct LoadOptions<'a> {
    pub model: &'a Path,
    pub threads: usize,
    pub context: usize,
    /// Read every page of the model file once at startup, so the first requests do not page it in.
    pub warm: bool,
}

pub fn load(options: &LoadOptions) -> Result<Loaded, String> {
    let size = std::fs::metadata(options.model)
        .map_err(|e| format!("cannot read the model file: {e}"))?
        .len();
    let file = File::open(options.model).map_err(|e| format!("cannot open the model file: {e}"))?;
    let gguf = Gguf::read(BufReader::with_capacity(1 << 20, file), size)
        .map_err(|e| format!("invalid GGUF: {e}"))?;
    let tokenizer = GgufBpe::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let mut stop_tokens = Vec::new();
    for marker in ["<|return|>", "<|call|>", "<|endoftext|>"] {
        if let Some(id) = tokenizer.token_id(marker) {
            stop_tokens.push(id);
        }
    }
    if let Some(eos) = tokenizer.eos
        && !stop_tokens.contains(&eos)
    {
        stop_tokens.push(eos);
    }
    if stop_tokens.is_empty() {
        return Err("the vocabulary has no end-of-generation token".into());
    }
    let mapping = Mapping::open(options.model).map_err(|e| format!("cannot map the model: {e}"))?;
    if options.warm {
        let started = Instant::now();
        let checksum = mapping.touch_pages();
        eprintln!(
            "leleka-cpu-worker: read {} bytes of the model in {:.1} s (checksum {checksum})",
            mapping.len(),
            started.elapsed().as_secs_f64()
        );
    }
    let dispatch = Dispatch::from_env().map_err(|e| format!("kernel level: {e}"))?;
    let model = Model::load(Arc::new(mapping), &gguf, dispatch, options.threads)
        .map_err(|e| e.to_string())?;
    let context = options.context.min(model.config.context_length);
    let state = State::new(&model.config, context);
    eprintln!(
        "leleka-cpu-worker: gpt-oss loaded; kernels {}, {} threads, context {context}, stop tokens {stop_tokens:?}",
        dispatch.isa(),
        model.threads()
    );
    Ok(Loaded {
        engine: GptOssEngine {
            model,
            state,
            context,
            accelerator: None,
            accelerate_from: usize::MAX,
            speculate: false,
        },
        stop_tokens,
    })
}

impl Decoder for GptOssEngine {
    fn max_context(&self) -> usize {
        self.context
    }

    fn prefill(
        &mut self,
        prompt: &[u32],
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Option<usize>, String> {
        if let Some(accelerator) = self.accelerator.as_mut() {
            match self.model.prefill_reuse_accelerated(
                &mut self.state,
                prompt,
                accelerator.as_mut(),
                self.accelerate_from,
                progress,
            ) {
                Ok(done) => return Ok(done.map(|r| r.reused)),
                Err(e) => {
                    eprintln!(
                        "leleka-cpu-worker: accelerated prefill failed ({e}); redoing it on the CPU and disabling the accelerator"
                    );
                    self.accelerator = None;
                }
            }
        }
        self.model
            .prefill_reuse_with(&mut self.state, prompt, progress)
            .map(|r| r.map(|r| r.reused))
            .map_err(|e| e.to_string())
    }

    fn logits(&self) -> &[f32] {
        &self.state.logits
    }

    fn advance(&mut self, token: u32) -> Result<(), String> {
        let position = self.state.cached_tokens().len();
        self.model
            .forward(&mut self.state, token, position)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn speculating(&self) -> bool {
        self.speculate
    }

    fn cached_len(&self) -> usize {
        self.state.cached_tokens().len()
    }

    fn advance_many(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        let position = self.state.cached_tokens().len();
        self.model
            .logits_after_each(&mut self.state, tokens, position)
            .map_err(|e| e.to_string())
    }

    fn truncate(&mut self, len: usize) {
        self.state.truncate(len);
    }
}
