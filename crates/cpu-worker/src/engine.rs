//! The real engine: the gpt-oss decoder behind the [`Decoder`] trait.

use crate::serve::Decoder;
use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};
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
}
