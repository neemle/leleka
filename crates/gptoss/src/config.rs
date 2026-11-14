//! The model configuration read from the GGUF metadata.

#[allow(unused_imports)]
use super::*;

/// Hyper-parameters read from the GGUF metadata.
#[derive(Clone, Debug)]
pub struct Config {
    pub blocks: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff: usize,
    pub sliding_window: usize,
    pub rms_eps: f32,
    pub yarn: ops::Yarn,
    pub vocab: usize,
    pub context_length: usize,
}

/// EXPERIMENTAL and lossy: `LELEKA_EXPERIMENTAL_EXPERTS_USED=N` routes every token to N experts instead of the
/// model's own count (fewer expert bytes per decoded token). Off unless set; not covered by any quality gate.
pub(super) fn experimental_experts_used(model_value: usize) -> usize {
    let Some(n) = crate::settings::var("LELEKA_EXPERIMENTAL_EXPERTS_USED")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (1..model_value).contains(n))
    else {
        return model_value;
    };
    eprintln!("leleka-gptoss: EXPERIMENTAL lossy mode: {n} experts per token instead of {model_value}");
    n
}

/// Typed reads of the `<arch>.<key>` metadata of a gpt-oss GGUF.
struct Keys<'a> {
    g: &'a Gguf,
    arch: &'a str,
}

impl Keys<'_> {
    fn u(&self, key: &str) -> Result<usize, ModelError> {
        let arch = self.arch;
        self.g
            .get_u64(&format!("{arch}.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| ModelError::Missing(format!("{arch}.{key}")))
    }

    fn f(&self, key: &str) -> Result<f32, ModelError> {
        let arch = self.arch;
        match self.g.get(&format!("{arch}.{key}")) {
            Some(leleka_gguf::Value::F32(v)) => Ok(*v),
            _ => Err(ModelError::Missing(format!("{arch}.{key}"))),
        }
    }

    /// Several integer keys, read in order.
    fn us<const N: usize>(&self, keys: [&str; N]) -> Result<[usize; N], ModelError> {
        let mut values = [0usize; N];
        for (value, key) in values.iter_mut().zip(keys) {
            *value = self.u(key)?;
        }
        Ok(values)
    }

    /// Block count, embedding width, head counts and expert count, read in order.
    fn core_dims(&self) -> Result<[usize; 5], ModelError> {
        self.us([
            "block_count",
            "embedding_length",
            "attention.head_count",
            "attention.head_count_kv",
            "expert_count",
        ])
    }

    /// The RoPE scaling must be YaRN; returns (head dimension, vocabulary size) after the checks that guard them.
    fn head_dim_and_vocab(&self) -> Result<(usize, usize), ModelError> {
        let arch = self.arch;
        if self.g.get_str(&format!("{arch}.rope.scaling.type")) != Some("yarn") {
            return Err(ModelError::Unsupported("rope scaling other than yarn".into()));
        }
        let head_dim = self.u("attention.key_length")?;
        if self.u("attention.value_length")? != head_dim {
            return Err(ModelError::Unsupported("key and value lengths differ".into()));
        }
        let vocab = self
            .g
            .tensor("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .ok_or_else(|| ModelError::Missing("token_embd.weight".into()))?;
        Ok((head_dim, vocab))
    }

    /// The RMS-norm epsilon and the YaRN rope.
    fn norm_and_rope(&self) -> Result<(f32, ops::Yarn), ModelError> {
        let rms_eps = self.f("attention.layer_norm_rms_epsilon")?;
        let yarn = ops::Yarn::gpt_oss(
            self.f("rope.freq_base")?,
            self.f("rope.scaling.factor")?,
            self.u("rope.scaling.original_context_length")? as u32,
        );
        Ok((rms_eps, yarn))
    }
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, ModelError> {
        let arch = g
            .get_str("general.architecture")
            .ok_or_else(|| ModelError::Missing("general.architecture".into()))?;
        if arch != "gpt-oss" {
            return Err(ModelError::Unsupported(format!("architecture {arch:?}")));
        }
        let k = Keys { g, arch };
        let (head_dim, vocab) = k.head_dim_and_vocab()?;
        let [blocks, n_embd, n_head, n_head_kv, n_expert] = k.core_dims()?;
        let n_expert_used = experimental_experts_used(k.u("expert_used_count")?);
        let [n_ff, sliding_window] = k.us(["expert_feed_forward_length", "attention.sliding_window"])?;
        let (rms_eps, yarn) = k.norm_and_rope()?;
        Ok(Self {
            blocks,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_expert,
            n_expert_used,
            n_ff,
            sliding_window,
            rms_eps,
            yarn,
            vocab,
            context_length: k.u("context_length")?,
        })
    }

    pub fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Even layers use the sliding window; odd layers attend to everything (llama.cpp's pattern 2).
    pub fn is_sliding(&self, layer: usize) -> bool {
        layer.is_multiple_of(2)
    }
}
