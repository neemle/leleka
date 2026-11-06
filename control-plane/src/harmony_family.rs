//! The gpt-oss model family: its tokenizer. The decoder that turns Harmony output into output events is
//! `leleka_gateway_domain::output::HarmonyDecoder` (see there for the format it reads).

use std::path::Path;
use std::sync::Arc;

use leleka_gateway_domain::output::{
    AtEndDecoder, AtEndPlan, HarmonyDecoder, LiveDecoder, LivePlan,
};
use leleka_harmony::SENTINELS;
use leleka_tokenizer::gguf_bpe::GgufBpe;

use crate::codec::{Family, Sampler, SamplingLimit, TextCodec};

/// Tokens that end the visible output of a generation.
const TERMINAL_MARKERS: [&str; 3] = ["<|return|>", "<|call|>", "<|endoftext|>"];

pub struct GptOssCodec {
    bpe: Arc<GgufBpe>,
    terminal: Vec<u32>,
    /// Sentinel character and the special token it stands for (see `leleka_harmony::SENTINELS`).
    markers: Vec<(char, u32)>,
}

impl GptOssCodec {
    pub fn new(bpe: GgufBpe) -> Result<Self, String> {
        let terminal: Vec<u32> = TERMINAL_MARKERS
            .iter()
            .filter_map(|marker| bpe.token_id(marker))
            .collect();
        if terminal.is_empty() {
            return Err("the vocabulary has no end-of-generation token".into());
        }
        let markers = SENTINELS
            .iter()
            .map(|(character, marker)| {
                bpe.token_id(marker)
                    .map(|id| (*character, id))
                    .ok_or_else(|| format!("the vocabulary lacks {marker}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            bpe: Arc::new(bpe),
            terminal,
            markers,
        })
    }

    /// Read the tokenizer from the vocabulary stored in a GGUF file.
    pub fn from_gguf(path: &Path) -> Result<Self, String> {
        let size = std::fs::metadata(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?
            .len();
        let file = std::fs::File::open(path)
            .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let gguf = leleka_gguf::Gguf::read(std::io::BufReader::with_capacity(1 << 20, file), size)
            .map_err(|e| format!("invalid GGUF {}: {e}", path.display()))?;
        Self::new(GgufBpe::from_gguf(&gguf).map_err(|e| e.to_string())?)
    }
}

impl TextCodec for GptOssCodec {
    fn family(&self) -> Family {
        Family::GptOss
    }

    /// With `parse_special`, only the sentinel characters the Harmony renderer writes for its markers
    /// become special tokens; marker-looking text from the client stays ordinary text.
    fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, String> {
        if !parse_special {
            return Ok(self.bpe.encode(text, false));
        }
        let mut ids = Vec::new();
        let mut segment = String::new();
        for c in text.chars() {
            if let Some((_, id)) = self.markers.iter().find(|(s, _)| *s == c) {
                ids.extend(self.bpe.encode(&segment, false));
                segment.clear();
                ids.push(*id);
            } else {
                segment.push(c);
            }
        }
        ids.extend(self.bpe.encode(&segment, false));
        Ok(ids)
    }

    fn always_reasons(&self) -> bool {
        true
    }

    /// The worker's `GEN` line takes temperature, top_p and seed only.
    fn sampling_limit(&self) -> Option<SamplingLimit> {
        Some(SamplingLimit {
            unsupported: &[
                Sampler::TopK,
                Sampler::MinP,
                Sampler::RepetitionPenalty,
                Sampler::FrequencyPenalty,
                Sampler::PresencePenalty,
            ],
            message: "the gpt-oss family supports temperature, top_p and seed only",
        })
    }

    fn live_decoder<'a>(&self, plan: LivePlan<'a>) -> LiveDecoder<'a> {
        LiveDecoder::harmony(HarmonyDecoder::new(self.bpe.clone()), plan)
    }

    fn at_end_decoder(&self, plan: AtEndPlan) -> AtEndDecoder {
        AtEndDecoder::harmony(HarmonyDecoder::new(self.bpe.clone()), plan)
    }

    fn terminal_ids(&self) -> Vec<u32> {
        self.terminal.clone()
    }
}

#[cfg(test)]
mod tests;
