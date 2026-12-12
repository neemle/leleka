//! Makes the serving context of a backend: the single place the runtime's context bound, the driver's cell-linear
//! buffer sizes and the RoPE constants of the rotating kernels are set from.
//!
//! The decision is [`leleka_context::context_policy::resolve_context`]; this module turns it into the
//! `ServingContext` value the backend start (the composition root) hands down: to the model binding and to every
//! CUDA `Context` the backend creates. The default (1 slot, trained context) is `ServingContext::trained()`, exactly
//! the pinned 262144 runtime.

use leleka_context::{
    context_policy::{ContextRequest, EffectiveContext, PolicyError, resolve_context},
    memory_plan::KvFormat,
    rope_scaling::{RopeScaling, RopeScalingType, TRAINED_CONTEXT},
};
use leleka_cuda_driver::{Error as DriverError, ServingContext};

/// Why an effective context cannot be served by this runtime.
#[derive(Clone, Debug, PartialEq)]
pub enum ServingError {
    /// The runtime serves one sequence at a time (`max_concurrent_generations: 1`).
    Slots(u64),
    /// The Rust runtime stores KV in `u16` host pages and has no VRAM-resident format selector yet; only the
    /// INT8 KV the Original uses for the native QSA stack is wired.
    KvFormat(&'static str),
    /// `context_policy::resolve_context` refused (rope rules, size ceiling or the memory planner).
    Policy(PolicyError),
    Driver(DriverError),
}

impl std::fmt::Display for ServingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Slots(n) => write!(f, "the native runtime serves one slot, not {n}"),
            Self::KvFormat(k) => write!(f, "KV format {k} is not wired in the native runtime"),
            Self::Policy(e) => write!(f, "{e}"),
            Self::Driver(e) => write!(f, "serving context rejected by the driver: {e:?}"),
        }
    }
}

impl std::error::Error for ServingError {}

/// Whether `ctx` is past the trained context (and so needs scaled RoPE and re-sized buffers).
pub fn is_extended(ctx: &EffectiveContext) -> bool {
    ctx.ctx_per_slot > TRAINED_CONTEXT
}

/// The serving context of `ctx`.
///
/// A trained-size, unscaled, single-slot context is the trained default. Anything else is a configured context; if
/// the embedded PTX or frozen assets cannot serve it, the first affected launch refuses (no silent fallback).
pub fn serving_context_of(ctx: &EffectiveContext) -> Result<ServingContext, ServingError> {
    if ctx.slots != 1 {
        return Err(ServingError::Slots(ctx.slots));
    }
    if ctx.kv_format != KvFormat::Int8 {
        return Err(ServingError::KvFormat(ctx.kv_format.name()));
    }
    if !is_extended(ctx) && ctx.rope.kind == RopeScalingType::None {
        return Ok(ServingContext::trained());
    }
    let cells = usize::try_from(ctx.ctx_per_slot).map_err(|_| ServingError::Driver(DriverError::InvalidSize))?;
    ServingContext::new(cells, &ctx.rope).map_err(ServingError::Driver)
}

/// The smallest session that is sized. The draft K/V streams through a 32,768-cell window and has no owner for a
/// session that fits inside it, so a shorter context is served in a session of twice the window.
const SMALLEST_SERVED_CELLS: usize = 65_536;

/// Admit the operator's `context_tokens` for one backend start and return the serving context it serves:
///
/// - `262144`: the trained context, so the default behaviour is exactly the pinned runtime's.
/// - smaller: the cell count is `context_tokens` rounded up to a whole KV page, never under
///   [`SMALLEST_SERVED_CELLS`], unscaled RoPE: the KV session, the page tables and the prompt staging pool shrink with
///   it and the VRAM they free goes to the routed experts.
/// - larger: the cell count is `context_tokens` rounded up to a whole KV page (4 cells); the rope method and
///   factor follow `setup.py` (YaRN, factor = cells / 262144); the Original's memory planner (`plan.hpp`
///   arithmetic, INT8 KV, `gpu_budget_bytes` as the pool) must close for the context, then the effective
///   context is the serving context. The planner is the Original's admission rule and is conservative here: this
///   runtime keeps KV in pinned host memory, which the driver additionally checks against `MemAvailable`.
pub fn admit_context_tokens(context_tokens: u32, gpu_budget_bytes: u64) -> Result<ServingContext, ServingError> {
    let tokens = context_tokens as usize;
    let cells = tokens.next_multiple_of(leleka_context::geometry::PAGE_CELLS);
    if tokens == TRAINED_CONTEXT as usize {
        return Ok(ServingContext::trained());
    }
    if tokens == 0 {
        return Err(ServingError::Driver(DriverError::InvalidSize));
    }
    if tokens < TRAINED_CONTEXT as usize {
        let served = cells.max(SMALLEST_SERVED_CELLS);
        return ServingContext::new(served, &RopeScaling::default()).map_err(ServingError::Driver);
    }
    let request = ContextRequest::new(1, cells as u64, KvFormat::Int8, gpu_budget_bytes);
    serving_context_of(&resolve_context(&request).map_err(ServingError::Policy)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_context_is_the_trained_serving_context() {
        assert_eq!(admit_context_tokens(262_144, 1), Ok(ServingContext::trained()));
    }

    #[test]
    fn a_smaller_context_is_served_with_its_own_cell_count() {
        for (tokens, cells) in
            [(131_072u32, 131_072usize), (70_001, 70_004), (65_536, 65_536), (32_768, 65_536), (1, 65_536)]
        {
            let serving = admit_context_tokens(tokens, 1).unwrap();
            assert_eq!(serving.geometry.cells(), cells, "{tokens}");
            assert!(!serving.rope_is_scaled(), "{tokens}");
        }
        assert!(matches!(admit_context_tokens(0, 1), Err(ServingError::Driver(_))));
    }

    #[test]
    fn extended_context_that_the_planner_rejects_is_refused() {
        // 1x512K INT8 needs 6.96e9 B of pool: a 1 GB budget cannot close.
        let e = admit_context_tokens(524_288, 1_000_000_000).unwrap_err();
        assert!(matches!(e, ServingError::Policy(ref p) if p.is_planner_rejection()), "{e}");
        // above the charter ceiling
        assert!(matches!(
            admit_context_tokens(524_289, u64::MAX / 2),
            Err(ServingError::Policy(PolicyError::ContextTooLarge { .. }))
        ));
    }

    #[test]
    fn slots_and_kv_format_are_refused() {
        let mut req = ContextRequest::new(2, 262_144, KvFormat::Int8, 32 << 30);
        let two = resolve_context(&req).unwrap();
        assert_eq!(serving_context_of(&two), Err(ServingError::Slots(2)));
        req.slots = 1;
        req.kv_format = KvFormat::Q4_0;
        let q4 = resolve_context(&req).unwrap();
        assert_eq!(serving_context_of(&q4), Err(ServingError::KvFormat("q4_0")));
        let _ = RopeScaling::default();
    }
}
