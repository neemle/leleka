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
    let Some(n) = std::env::var("LELEKA_EXPERIMENTAL_EXPERTS_USED")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (1..model_value).contains(n))
    else {
        return model_value;
    };
    eprintln!("leleka-gptoss: EXPERIMENTAL lossy mode: {n} experts per token instead of {model_value}");
    n
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, ModelError> {
        let arch = g
            .get_str("general.architecture")
            .ok_or_else(|| ModelError::Missing("general.architecture".into()))?;
        if arch != "gpt-oss" {
            return Err(ModelError::Unsupported(format!("architecture {arch:?}")));
        }
        let u = |key: &str| -> Result<usize, ModelError> {
            g.get_u64(&format!("{arch}.{key}"))
                .map(|v| v as usize)
                .ok_or_else(|| ModelError::Missing(format!("{arch}.{key}")))
        };
        let f = |key: &str| -> Result<f32, ModelError> {
            match g.get(&format!("{arch}.{key}")) {
                Some(leleka_gguf::Value::F32(v)) => Ok(*v),
                _ => Err(ModelError::Missing(format!("{arch}.{key}"))),
            }
        };
        if g.get_str(&format!("{arch}.rope.scaling.type")) != Some("yarn") {
            return Err(ModelError::Unsupported("rope scaling other than yarn".into()));
        }
        let head_dim = u("attention.key_length")?;
        if u("attention.value_length")? != head_dim {
            return Err(ModelError::Unsupported("key and value lengths differ".into()));
        }
        let vocab = g
            .tensor("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .ok_or_else(|| ModelError::Missing("token_embd.weight".into()))?;
        Ok(Self {
            blocks: u("block_count")?,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim,
            n_expert: u("expert_count")?,
            n_expert_used: experimental_experts_used(u("expert_used_count")?),
            n_ff: u("expert_feed_forward_length")?,
            sliding_window: u("attention.sliding_window")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            yarn: ops::Yarn::gpt_oss(
                f("rope.freq_base")?,
                f("rope.scaling.factor")?,
                u("rope.scaling.original_context_length")? as u32,
            ),
            vocab,
            context_length: u("context_length")?,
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
