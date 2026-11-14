//! Plain types that describe one QSA prompt attention launch: the kernel plan (module, entries, shared bytes), the
//! launch target, the device addresses the three passes use, and the Runner signature; the logic lives in submodules.

use super::{
    Arg, Arguments, Context, DeviceBuffer, DeviceCaps, Error, LaunchGeometry, Module, NativeBatchWorkspace,
    PoolPresence, PromptAttnKernel, QWEN_SELECTION, QsaAttendedKv, QsaAttentionInputs, QsaPromptAttention,
    QsaPromptAttentionCompletion, QsaPromptStage, Result, SelectSwitches, Shapes, VARIANT_ENTRIES, checked, combine,
    guard_grid, select,
};

/// `kernel` as the module, the entries (guard, attention, output guard) and the dynamic shared bytes it launches.
pub(super) struct KernelPlan {
    pub(super) variants: bool,
    pub(super) guard_ix: usize,
    pub(super) attn_ix: usize,
    pub(super) scan_ix: usize,
    pub(super) shared: u32,
}

/// The module (default or variants) and the entry index inside it that one kernel launch runs.
#[derive(Clone, Copy)]
pub(super) struct KernelEntry {
    pub(super) is_variants_module: bool,
    pub(super) index: usize,
}

impl KernelPlan {
    /// The launch target of entry `index` of this plan's module.
    pub(super) fn entry(&self, index: usize) -> KernelEntry {
        KernelEntry { is_variants_module: self.variants, index }
    }
}

/// What the three passes address: `addrs` = Q, IDs, steps, output, status; the pools, their table and the cache end.
pub(super) struct AttnPasses {
    pub(super) addrs: [u64; 5],
    pub(super) pools: [u64; 4],
    pub(super) table: u64,
    pub(super) end: usize,
    pub(super) t: usize,
}

/// `run_in` or `run_resident`: they differ in their validation and in the failure bookkeeping.
pub(super) type Runner<'ctx> = fn(
    &mut QsaPromptAttention<'ctx>,
    KernelEntry,
    &mut NativeBatchWorkspace<'ctx>,
    LaunchGeometry,
    Arguments,
) -> Result<()>;

mod attention_passes;
mod prompt_attention_owner;
mod reject_mutual_alias;
pub(super) use reject_mutual_alias::admit_budget;
use reject_mutual_alias::reject_mutual_alias;
