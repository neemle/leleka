//! Pure KAR level selection for the CUDA expert/dense decode path.
//!
//! Given the NESTED records of an already verified base archive, an optional
//! higher-precision overlay archive, and a per-tensor-class level policy, this
//! module resolves for one tensor exactly which archive supplies it, at which
//! runtime level (2..=5), which archive byte ranges the stager must copy for a
//! bounded window or expert matrix, the resulting device launch geometry, and
//! the scratch bytes it costs against a budget.
//!
//! It performs no I/O, owns no CUDA state and verifies nothing about archive
//! contents: archive identity, payload CRCs and overlay provenance (see
//! `strata-next model resolve-kar-overlay`) are the loader's responsibility
//! and must have succeeded before records are handed in. An overlay replaces a
//! base record by name; it is never an additive residual.
//!
//! Nothing here claims a speed or quality outcome; levels are policy inputs
//! and lower tensor error alone does not pass the model-quality gate.

use crate::kar::{KarInspection, KarNestedRecord};
use crate::kar_kernel_model::{self as model, KernelModelError, MAX_LEVEL, MAX_TOKENS, MIN_LEVEL, RowPlan, WindowPlan};
use std::{collections::BTreeMap, fmt};

/// Bytes of the device status word.
pub const STATUS_BYTES: u64 = 4;

/// Granularity `cuMemAlloc` budgets are accounted at here (a conservative
/// planning constant, not a measured allocator property).
pub const SCRATCH_ALIGN: u64 = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KarLevelsError {
    Policy(&'static str),
    UnknownTensor(String),
    /// The kernel-model planner refused the window (level/dial/range/layout).
    Window {
        tensor: String,
        reason: KernelModelError,
    },
    Overlay(&'static str),
    Budget {
        needed: u64,
        available: u64,
    },
    /// An archive range could not be read (truncated, changed or unreadable).
    Read,
    HostAllocation,
    /// Expert map or packet layout violation.
    Layout(&'static str),
    /// The CPU reference saw a device-style status or a non-finite value.
    NonFinite,
}
type Result<T> = std::result::Result<T, KarLevelsError>;

// ------------------------------------------------------------------ classes

/// Tensor classes a level policy distinguishes. Classification is by the
/// GGUF-style tensor name suffix and is deliberately coarse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TensorClass {
    RoutedExpert,
    SharedExpert,
    DenseFfn,
    Attention,
    Embedding,
    Output,
    Other,
}

/// A level per class with a fallback. Every level is bounded to 2..=5 at
/// construction, so an unrepresentable policy cannot exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassLevels {
    default: u8,
    per_class: [Option<u8>; 7],
}

/// Levels for tensors served from the base archive and from the overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelPolicy {
    pub base: ClassLevels,
    pub overlay: ClassLevels,
}

// ----------------------------------------------------------------- archives

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArchiveSlot {
    Base,
    Overlay,
}

/// NESTED records of one archive the loader has already verified.
pub struct ArchiveView {
    sha256: [u8; 32],
    archive_bytes: u64,
    records: BTreeMap<String, KarNestedRecord>,
}

// ----------------------------------------------------------------- selector

pub struct KarLevelSelector {
    base: ArchiveView,
    overlay: Option<ArchiveView>,
    policy: LevelPolicy,
}

/// One resolved tensor: archive, level and record. Cheap to copy around.
#[derive(Clone, Copy)]
pub struct Selection<'a> {
    pub class: TensorClass,
    pub slot: ArchiveSlot,
    pub level: u8,
    pub record: &'a KarNestedRecord,
}

/// Everything needed to stage and launch one decode window. The driver
/// derives its own `DecodeGeometry` from `plan.params`; the runtime checks the
/// two for equality before any launch.
#[derive(Clone, Debug)]
pub struct GpuWindow {
    pub slot: ArchiveSlot,
    pub plan: WindowPlan,
}

/// `[tokens][columns]` input times `[rows][columns]` weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowShape {
    pub columns: u32,
    pub rows: u32,
    pub tokens: u32,
}

/// A whole-row window plus the multiply shape and its extra buffers.
#[derive(Clone, Debug)]
pub struct GpuRows {
    pub window: GpuWindow,
    pub shape: RowShape,
}

// ------------------------------------------------------------------- budget

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchBytes {
    /// Sum of the raw buffer sizes.
    pub raw: u64,
    /// Sum with each buffer rounded up to `SCRATCH_ALIGN`.
    pub aligned: u64,
}

/// Simple additive scratch ledger. Reuse across sequential windows is modeled
/// by `peak`, concurrent use by reserving each window.
#[derive(Debug)]
pub struct ScratchBudget {
    limit: u64,
    reserved: u64,
}

#[cfg(test)]
#[path = "../tests/kar_levels/mod.rs"]
mod tests;

#[cfg(test)]
#[path = "weight_source/kar_levels_tests.rs"]
mod weight_source_tests;

// -------------------------------------------------- expert map and staging

pub const EXPERT_ROLES: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

/// Read access to an archive's bytes: the retained verified descriptor in
/// production, an in-memory image in tests.
pub trait RangeSource {
    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> std::result::Result<(), KarError>;
}
use crate::kar::KarError;

mod kar_levels_error_display_error;
#[allow(unused_imports)]
pub use kar_levels_error_display_error::*;
mod selection;
#[allow(unused_imports)]
pub use selection::*;
mod expert_scratch;
#[allow(unused_imports)]
pub use expert_scratch::*;
