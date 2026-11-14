//! NPU-assisted prefill of the gpt-oss decoder (experimental).
//!
//! The prompt goes through all layers layer after layer, as in the GPU prefill, but here the matrix products
//! (attention projections and the experts) are sent to the NPU service process (`leleka-npu-service`, the NPU
//! runtime) through a shared region, and everything else runs on the CPU in this process: normalisation, RoPE,
//! attention over a half-precision cache, the router, the expert activation, the weighted combine. The layer's
//! keys and values land in the CPU decoder's cache, which then decodes as usual.
//!
//! Numerics differ from the CPU decoder on purpose: the NPU multiplies half-precision activations (no 8-bit
//! activation quantisation) by the exactly expanded weights and accumulates in float, so results agree to
//! half-precision accuracy rather than bit for bit. This path is *experimental* until its quality gate passes.

pub mod client;
mod half;
mod par;
mod settings;

use client::{Client, ProductRegions, Layout, Region, ServiceConfig, Spec, ServiceTensor};
use leleka_cpu_kernels::Dispatch;
use leleka_gptoss::{
    LayerCache, LayerView, Model, ModelError, PrefillAccelerator, PrefillJob, PrefillSpan, SWIGLU_ALPHA,
    SWIGLU_LIMIT, State, ops,
};
use std::time::{Duration, Instant};

/// Rows per batch of prompt tokens unless changed (the service has graphs for up to 4096 rows).
pub const DEFAULT_BATCH: usize = 2048;
const MAX_ROWS: usize = 4096;

/// Where the time of the last prefill went.
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub tokens: usize,
    /// Waiting for the service (includes its weight expansion and the copies through the shared region).
    pub npu: Duration,
    pub attention: Duration,
    /// The rest of the CPU work (norms, RoPE, router, activation, conversions).
    pub other: Duration,
    /// `other` by step: norm and upload, projections to caches, attention upload, residual and router,
    /// residual add, expert gather, expert activation, expert combine.
    pub parts: [Duration; 8],
    pub total: Duration,
}

impl Timings {
    /// Nothing measured yet for a prefill of `tokens` tokens.
    fn starting(tokens: usize) -> Self {
        Self {
            tokens,
            ..Self::default()
        }
    }

    fn part(&mut self, i: usize, d: Duration) {
        self.other += d;
        self.parts[i] += d;
    }

    pub fn report(&self) -> String {
        let s = |d: Duration| d.as_secs_f64();
        format!(
            "{} tokens in {:.2} s: npu {:.2} | cpu attention {:.2} | cpu other {:.2} (norm+upload {:.2}, qkv to caches \
                {:.2}, attention upload {:.2}, residual+router {:.2}, residual add {:.2}, expert gather {:.2}, expert \
                activation {:.2}, expert combine {:.2})",
            self.tokens,
            s(self.total),
            s(self.npu),
            s(self.attention),
            s(self.other),
            s(self.parts[0]),
            s(self.parts[1]),
            s(self.parts[2]),
            s(self.parts[3]),
            s(self.parts[4]),
            s(self.parts[5]),
            s(self.parts[6]),
            s(self.parts[7])
        )
    }
}

/// Reports the memory that can be used without paging (the OS's "available" figure).
pub type MemoryProbe = Box<dyn Fn() -> Option<u64> + Send>;

pub struct NpuPrefill {
    client: Client,
    batch: usize,
    timings: Timings,
    /// A second service on another device whose results every product is compared with (debugging).
    shadow: Option<Client>,
    memory_probe: Option<MemoryProbe>,
    /// Round the activations through the CPU decoder's Q8_0 quantisation before the device sees them.
    quantize_activations: bool,
    dispatch: Dispatch,
    /// Scale shifts reported for the last product written to a region (by offset), applied when it is read.
    shifts: std::collections::HashMap<usize, Vec<u8>>,
}

/// A run of consecutive entries that all go to one expert (at most `MAX_ROWS` of them).
struct Chunk {
    ex: usize,
    start: usize,
    rows: usize,
}

fn fail(e: impl std::fmt::Display) -> ModelError {
    ModelError::Invalid(format!("NPU prefill: {e}"))
}

#[cfg(test)]
mod tests;

mod construction_and_estimates;
mod service_transfers;
mod prefill_batch;
mod prefill_part_pass;
mod expert_pass;
mod accelerator;
use accelerator::{halves_of, scale_columns};
