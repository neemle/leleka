//! Per-stage wall-clock breakdown of the batched Original prefill, gated by `LELEKA_BRINGUP_TRACE`.
//!
//! Every stage is a host span; one `PREFILL-PROFILE` line per published chunk sums the spans of that chunk
//! (milliseconds, inclusive: nested spans such as `moe.ring` inside `moe` are also counted by their parent).
//! Host spans attribute queued GPU work to whichever later span waits for it. With
//! `LELEKA_PREFILL_PROFILE_SYNC` also set, the device is drained at the end of every span, so each stage
//! carries its own GPU time (the drains themselves cost a little; use it for attribution, not for totals).
//! Disabled, a span is one cached flag test and no clock read.
use std::cell::RefCell;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Stage {
    /// Host input staging of every row (token embedding, KAR/PLE inputs).
    Input,
    /// Token embedding rows of the input staging (KAR path).
    InputEmbedding,
    /// PLE rows of the input staging (KAR gather, KAR path).
    InputPle,
    /// Row source keys and the initial R/PLE upload.
    Initialize,
    /// Row source keys and their finite checks.
    InitSources,
    /// Initial R/PLE staging and upload.
    InitUpload,
    /// Layer-one PLE application and its history.
    Ple,
    /// Chronological per-row session validation of every phase.
    Validate,
    /// GR read before the mixer (attention role).
    AttnRead,
    /// GDN mixer (projections, conv, recurrence, out) incl. the following GR injection.
    Gdn,
    /// GDN layer state staging: the chunk owner's prior upload, scratch and finite guard.
    GdnStateIn,
    /// GDN projections, conv, recurrence and output of the chunk.
    GdnCompute,
    /// GDN end state download, mirror adoption and journal staging.
    GdnStateOut,
    /// QSA mixer (index, selection, attention, KV) incl. the following GR injection.
    Qsa,
    /// GR read before the FFN.
    FfnRead,
    /// Routed + shared MoE incl. the following GR injection.
    Moe,
    /// Router, shared expert, the routed-ID download and grouping.
    MoePrepare,
    /// Host resolution of the routed experts' registered source spans.
    MoeSpans,
    /// Expert DMA ring and grouped MMQ (both stream drains).
    MoeRing,
    /// Weighted combine of the routed products.
    MoeFinish,
    /// GR injection after a mixer or the MoE.
    Inject,
    /// Final conditioning row and the known-next sample.
    Final,
    /// MTP draft-KV recording of the chunk.
    DraftKv,
    /// Arena release after the preview.
    FinishPreview,
    /// Session/draft publication of the chunk.
    Publish,
    /// Expert-cache slot loan for the chunk's arena (expert tier only).
    Lend,
}
const STAGES: [Stage; 26] = [
    Stage::Input,
    Stage::InputEmbedding,
    Stage::InputPle,
    Stage::Initialize,
    Stage::InitSources,
    Stage::InitUpload,
    Stage::Ple,
    Stage::Validate,
    Stage::AttnRead,
    Stage::Gdn,
    Stage::GdnStateIn,
    Stage::GdnCompute,
    Stage::GdnStateOut,
    Stage::Qsa,
    Stage::FfnRead,
    Stage::Moe,
    Stage::MoePrepare,
    Stage::MoeSpans,
    Stage::MoeRing,
    Stage::MoeFinish,
    Stage::Inject,
    Stage::Final,
    Stage::DraftKv,
    Stage::FinishPreview,
    Stage::Publish,
    Stage::Lend,
];
impl Stage {
    fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::InputEmbedding => "input.embedding",
            Self::InputPle => "input.ple",
            Self::Initialize => "init",
            Self::InitSources => "init.sources",
            Self::InitUpload => "init.upload",
            Self::Ple => "ple",
            Self::Validate => "validate",
            Self::AttnRead => "attn_read",
            Self::Gdn => "gdn",
            Self::GdnStateIn => "gdn.state_in",
            Self::GdnCompute => "gdn.compute",
            Self::GdnStateOut => "gdn.state_out",
            Self::Qsa => "qsa",
            Self::FfnRead => "ffn_read",
            Self::Moe => "moe",
            Self::MoePrepare => "moe.prepare",
            Self::MoeSpans => "moe.spans",
            Self::MoeRing => "moe.ring",
            Self::MoeFinish => "moe.finish",
            Self::Inject => "inject",
            Self::Final => "final",
            Self::DraftKv => "draft_kv",
            Self::FinishPreview => "finish_preview",
            Self::Publish => "publish",
            Self::Lend => "lend",
        }
    }
    fn index(self) -> usize {
        STAGES.iter().position(|s| *s == self).unwrap_or(0)
    }
}

thread_local! {
    static ACC: RefCell<[Duration; STAGES.len()]> = const { RefCell::new([Duration::ZERO; STAGES.len()]) };
    static CHUNK: RefCell<Option<Instant>> = const { RefCell::new(None) };
}

pub(crate) fn enabled() -> bool {
    crate::bringup_trace_enabled()
}
fn sync_enabled() -> bool {
    enabled() && crate::settings::process().diagnostics.prefill_profile_sync
}

/// Something the span can drain at its end in the synchronized attribution mode.
pub(crate) trait Drain {
    fn drain(&self);
}
impl Drain for leleka_cuda_driver::Context<'_> {
    fn drain(&self) {
        let _ = self.synchronize();
    }
}

/// One timed stage; the elapsed time is added when it drops.
pub(crate) struct Span<'a> {
    stage: Stage,
    start: Option<Instant>,
    drain: Option<&'a dyn Drain>,
}
/// A span over `stage`; `drain` is synchronized at its end when `LELEKA_PREFILL_PROFILE_SYNC` is set.
pub(crate) fn span<'a>(stage: Stage, drain: Option<&'a dyn Drain>) -> Span<'a> {
    if !enabled() {
        return Span { stage, start: None, drain: None };
    }
    Span { stage, start: Some(Instant::now()), drain: if sync_enabled() { drain } else { None } }
}
impl Drop for Span<'_> {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        if let Some(drain) = self.drain {
            drain.drain();
        }
        let elapsed = start.elapsed();
        let index = self.stage.index();
        ACC.with(|acc| acc.borrow_mut()[index] += elapsed);
    }
}

/// Mark the start of a chunk (resets the accumulators).
pub(crate) fn begin_chunk() {
    if !enabled() {
        return;
    }
    ACC.with(|acc| *acc.borrow_mut() = [Duration::ZERO; STAGES.len()]);
    CHUNK.with(|c| *c.borrow_mut() = Some(Instant::now()));
}

/// The top-level spans of a chunk (the nested moe.* and inject spans are excluded).
const TOP_LEVEL: [Stage; 14] = [
    Stage::Input,
    Stage::Initialize,
    Stage::Ple,
    Stage::Validate,
    Stage::AttnRead,
    Stage::Gdn,
    Stage::Qsa,
    Stage::FfnRead,
    Stage::Moe,
    Stage::Final,
    Stage::DraftKv,
    Stage::FinishPreview,
    Stage::Publish,
    Stage::Lend,
];

/// Print the chunk's breakdown (`tokens` rows, starting at `first`) and reset.
pub(crate) fn end_chunk(first: u64, tokens: usize) {
    if !enabled() {
        return;
    }
    let Some(started) = CHUNK.with(|c| c.borrow_mut().take()) else { return };
    let total = started.elapsed();
    let acc = ACC.with(|acc| std::mem::replace(&mut *acc.borrow_mut(), [Duration::ZERO; STAGES.len()]));
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let mut line = format!(
        "PREFILL-PROFILE first={first} tokens={tokens} total_ms={:.1} tok_s={:.0} sync={}",
        ms(total),
        tokens as f64 / total.as_secs_f64().max(1e-9),
        u8::from(sync_enabled())
    );
    for stage in STAGES {
        let value = acc[stage.index()];
        if value > Duration::ZERO {
            line.push_str(&format!(" {}={:.1}", stage.name(), ms(value)));
        }
    }
    let covered: Duration = TOP_LEVEL.iter().map(|s| acc[s.index()]).sum();
    // Time of the chunk outside every top-level span.
    line.push_str(&format!(" other={:.1}", ms(total.saturating_sub(covered))));
    eprintln!("{line}");
    let commands = leleka_cuda_driver::command_profile::take_report();
    if !commands.is_empty() {
        eprintln!("PREFILL-COMMANDS first={first} {commands}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stage_indices_are_distinct() {
        for (i, s) in STAGES.iter().enumerate() {
            assert_eq!(s.index(), i);
        }
    }
}
