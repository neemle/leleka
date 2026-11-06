//! Moved out of the parent module by STRA-338: impl QsaPromptAttention.

#[allow(unused_imports)]
use super::*;

/// `kernel` as the module, the entries (guard, attention, output guard) and the dynamic shared bytes it launches.
pub(super) struct KernelPlan {
    pub(super) variants: bool,
    pub(super) guard_ix: usize,
    pub(super) attn_ix: usize,
    pub(super) scan_ix: usize,
    pub(super) shared: u32,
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
    bool,
    &mut NativeBatchWorkspace<'ctx>,
    usize,
    [u32; 3],
    u32,
    u32,
    Arguments,
) -> Result<()>;

mod impl_qsapromptattention_2;
mod impl_qsapromptattention_2_2;
mod reject_mutual_alias_fn;
#[allow(unused_imports)]
pub(super) use reject_mutual_alias_fn::admit_budget;
#[allow(unused_imports)]
use reject_mutual_alias_fn::reject_mutual_alias;
