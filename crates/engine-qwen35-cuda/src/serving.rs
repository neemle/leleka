//! Applies a resolved serving context to the process: the single place the runtime's context bound,
//! the driver's cell-linear buffer sizes and the RoPE constants of the rotating kernels are set from.
//!
//! The decision is [`leleka_context::context_policy::resolve_context`]; this module only installs it.
//! Installing is once per process and must precede the first CUDA context user (see
//! `leleka_cuda_driver::configure_serving_context`). The default (1 slot, trained context) installs nothing
//! and leaves the process exactly as the pinned 262144 runtime was.

use leleka_context::{
    context_policy::{ContextRequest, EffectiveContext, PolicyError, resolve_context},
    memory_plan::KvFormat,
    rope_scaling::{RopeScalingType, TRAINED_CONTEXT},
};
use leleka_cuda_driver::Error as DriverError;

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
    /// The process already serves a different context geometry; it is fixed once per process.
    ProcessGeometry {
        configured: usize,
        requested: usize,
    },
    Driver(DriverError),
}

impl std::fmt::Display for ServingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Slots(n) => write!(f, "the native runtime serves one slot, not {n}"),
            Self::KvFormat(k) => write!(f, "KV format {k} is not wired in the native runtime"),
            Self::Policy(e) => write!(f, "{e}"),
            Self::ProcessGeometry { configured, requested } => {
                write!(f, "the process already serves a {configured}-cell context and cannot serve {requested}")
            }
            Self::Driver(e) => write!(f, "serving context rejected by the driver: {e:?}"),
        }
    }
}

impl std::error::Error for ServingError {}

/// Whether `ctx` is past the trained context (and so needs scaled RoPE and re-sized buffers).
pub fn is_extended(ctx: &EffectiveContext) -> bool {
    ctx.ctx_per_slot > TRAINED_CONTEXT
}

/// Install `ctx` for this process.
///
/// A trained-size, unscaled, single-slot context installs nothing. Anything else configures the driver; if
/// the embedded PTX or frozen assets cannot serve it, the first affected launch refuses (no silent fallback).
pub fn apply_effective_context(ctx: &EffectiveContext) -> Result<(), ServingError> {
    if ctx.slots != 1 {
        return Err(ServingError::Slots(ctx.slots));
    }
    if ctx.kv_format != KvFormat::Int8 {
        return Err(ServingError::KvFormat(ctx.kv_format.name()));
    }
    if !is_extended(ctx) && ctx.rope.kind == RopeScalingType::None {
        return Ok(());
    }
    let cells = usize::try_from(ctx.ctx_per_slot).map_err(|_| ServingError::Driver(DriverError::InvalidSize))?;
    leleka_cuda_driver::configure_serving_context(cells, &ctx.rope).map_err(ServingError::Driver)
}

/// Admit the operator's `context_tokens` for this process (called once per backend start).
///
/// - `<= 262144`: nothing is configured and the process must still be at the trained geometry, so the
///   default behaviour is exactly the pinned runtime's.
/// - larger: the cell count is `context_tokens` rounded up to a whole KV page (4 cells); the rope method and
///   factor follow `setup.py` (YaRN, factor = cells / 262144); the Original's memory planner (`plan.hpp`
///   arithmetic, INT8 KV, `gpu_budget_bytes` as the pool) must close for the context, then the effective
///   context is installed. The planner is the Original's admission rule and is conservative here: this
///   runtime keeps KV in pinned host memory, which the driver additionally checks against `MemAvailable`.
pub fn admit_context_tokens(context_tokens: u32, gpu_budget_bytes: u64) -> Result<(), ServingError> {
    let trained = TRAINED_CONTEXT as usize;
    let configured = leleka_cuda_driver::serving_context().geometry.cells();
    let tokens = context_tokens as usize;
    if tokens <= trained {
        return if configured == trained {
            Ok(())
        } else {
            Err(ServingError::ProcessGeometry { configured, requested: trained })
        };
    }
    let cells = tokens.next_multiple_of(leleka_context::geometry::PAGE_CELLS);
    let request = ContextRequest::new(1, cells as u64, KvFormat::Int8, gpu_budget_bytes);
    let effective = resolve_context(&request).map_err(ServingError::Policy)?;
    if configured != trained && configured != cells {
        return Err(ServingError::ProcessGeometry { configured, requested: cells });
    }
    apply_effective_context(&effective)
}

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_context::rope_scaling::RopeScaling;

    #[test]
    fn default_context_installs_nothing_and_matches_the_trained_geometry() {
        assert_eq!(admit_context_tokens(262_144, 1), Ok(()));
        assert_eq!(admit_context_tokens(1, 1), Ok(()));
        assert_eq!(crate::qwen_forward::contract::serving_cells(), 262_144);
        assert_eq!(crate::qwen_forward::contract::position_dimension().get(), 262_144);
    }

    #[test]
    fn extended_context_that_the_planner_rejects_is_refused_before_any_install() {
        // 1x512K INT8 needs 6.96e9 B of pool: a 1 GB budget cannot close, nothing is configured.
        let e = admit_context_tokens(524_288, 1_000_000_000).unwrap_err();
        assert!(matches!(e, ServingError::Policy(ref p) if p.is_planner_rejection()), "{e}");
        assert_eq!(leleka_cuda_driver::serving_context().geometry.cells(), 262_144);
        // above the charter ceiling
        assert!(matches!(
            admit_context_tokens(524_289, u64::MAX / 2),
            Err(ServingError::Policy(PolicyError::ContextTooLarge { .. }))
        ));
    }

    #[test]
    fn slots_and_kv_format_are_refused_without_touching_the_driver() {
        let mut req = ContextRequest::new(2, 262_144, KvFormat::Int8, 32 << 30);
        let two = resolve_context(&req).unwrap();
        assert_eq!(apply_effective_context(&two), Err(ServingError::Slots(2)));
        req.slots = 1;
        req.kv_format = KvFormat::Q4_0;
        let q4 = resolve_context(&req).unwrap();
        assert_eq!(apply_effective_context(&q4), Err(ServingError::KvFormat("q4_0")));
        let _ = RopeScaling::default();
    }
}
