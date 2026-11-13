//! The stack's fields a decode works on, borrowed one by one and grouped by who reads or writes them (STRA-338 size4).
//! The stack's own layout is flat and the verifier window resources of an assembly borrow its caches for the whole
//! phase, so the phases cannot be `&mut self` methods of the stack; each phase is a method of this view instead.

use super::{
    Context, CpuExpertPool, DecodeResources, DenseWeightCache, DeviceRef, Error, ExpertBlobSizes, GraphReuse,
    KarPleCache, ModelBinding, MoeWeightCache, OriginalExpertCache, OriginalMtpFullPolicy, OriginalNativeOutput,
    OriginalNativePenaltyHistory, OriginalPromptExecutor, OriginalServeSettings, OriginalServeStack,
    OriginalSpecController, OriginalVerifyExpertFormats, QwenSession, ResidencyState, RopeConstants, ServeConversation,
    StackConfig, StackPoint, TtftMarks,
};
use crate::qwen_forward::moe_weight_cache::SharedKeys;
use crate::qwen_forward::session::original_prompt::draft::OriginalDraftSession;

/// The model, the context, the cell budget and the shared-expert key table of the phase.
pub(super) struct Ids<'s, 'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) max_cells: usize,
    pub(super) shared: &'s SharedKeys,
}

/// The weights the verifier window reads in place for the phase.
pub(super) struct Reads<'s, 'ctx> {
    pub(super) dense: &'s DenseWeightCache<'ctx>,
    pub(super) moe: &'s MoeWeightCache<'ctx>,
    pub(super) formats: &'s OriginalVerifyExpertFormats,
    pub(super) ple_scratch: &'s DeviceRef<'ctx>,
}

/// The constants the verifier window reads.
pub(super) struct Consts<'s, 'ctx> {
    pub(super) output: &'s OriginalNativeOutput<'ctx>,
    pub(super) rope: &'s RopeConstants,
    pub(super) blobs: &'s ExpertBlobSizes,
}

/// The physical owners the host works on.
pub(super) struct Owners<'s, 'ctx> {
    pub(super) session: &'s mut QwenSession<'ctx>,
    pub(super) draft: &'s mut OriginalDraftSession<'ctx>,
    pub(super) executor: &'s mut OriginalPromptExecutor<'ctx>,
}

/// The rest of what the host borrows: the penalty history, the KAR cache and the drafter's policy.
pub(super) struct Extra<'s, 'ctx> {
    pub(super) history: &'s mut OriginalNativePenaltyHistory<'ctx>,
    pub(super) kar: Option<&'s mut KarPleCache<'ctx>>,
    pub(super) policy: &'s OriginalMtpFullPolicy,
}

/// The expert tier: the VRAM cache, the CPU pool behind it and the residency state.
pub(super) struct Tier<'s, 'a, 'ctx> {
    pub(super) expert_cache: &'s mut Option<OriginalExpertCache<'ctx>>,
    pub(super) pool: &'s mut CpuExpertPool<'a>,
    pub(super) residency: &'s mut ResidencyState,
}

/// The deferred refill of the lent slots.
pub(super) struct Refill<'s> {
    pub(super) pending: &'s mut bool,
    pub(super) due: &'s mut bool,
}

/// The serving configuration and the live settings and controller.
pub(super) struct Policy<'s> {
    pub(super) config: &'s StackConfig,
    pub(super) settings: &'s mut OriginalServeSettings,
    pub(super) controller: &'s mut OriginalSpecController,
}

/// The window policies other than the live one, and the widest window the verifier is built for.
pub(super) struct Arms<'s> {
    pub(super) parked: &'s mut Vec<(String, OriginalServeSettings, OriginalSpecController)>,
    pub(super) verifier_max_t: &'s mut usize,
}

/// The request's book-keeping: the conversation cache, the settled tail, the marks and the stack's broken flag.
pub(super) struct Book<'s, 'ctx> {
    pub(super) conversation: &'s mut Option<ServeConversation<StackPoint<'ctx>>>,
    pub(super) tail_consumed: &'s mut Option<Vec<i32>>,
    pub(super) marks: &'s mut TtftMarks,
    pub(super) broken: &'s mut Option<Error>,
    pub(super) arm_label: &'s str,
    pub(super) prefix_live: bool,
}

/// What `OriginalServeStack::decode_phase` works on, borrowed from the stack field by field.
pub(super) struct DecodeView<'s, 'a, 'ctx> {
    pub(super) ids: Ids<'s, 'a, 'ctx>,
    pub(super) reads: Reads<'s, 'ctx>,
    pub(super) consts: Consts<'s, 'ctx>,
    pub(super) owners: Owners<'s, 'ctx>,
    pub(super) extra: Extra<'s, 'ctx>,
    pub(super) tier: Tier<'s, 'a, 'ctx>,
    pub(super) refill: Refill<'s>,
    pub(super) policy: Policy<'s>,
    pub(super) arms: Arms<'s>,
    pub(super) book: Book<'s, 'ctx>,
    pub(super) ple_history: &'s DeviceRef<'ctx>,
    /// The kept decode graphs (empty and switched off unless `LELEKA_DECODE_GRAPH_REUSE`).
    pub(super) held: &'s mut GraphReuse<DecodeResources<'ctx>>,
}

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Borrow the fields of a decode, each by itself. `shared` is the shared-expert key table the stage loaded.
    pub(super) fn decode_view<'s>(&'s mut self, shared: &'s SharedKeys) -> DecodeView<'s, 'a, 'ctx> {
        let (policy, state, tier) = (&mut self.policy, &mut self.state, &mut self.tier);
        DecodeView {
            ids: Ids { binding: self.binding, context: self.context, max_cells: policy.max_cells, shared },
            reads: Reads {
                dense: &self.dense,
                moe: &self.moe,
                formats: &policy.formats,
                ple_scratch: &self.ple_scratch,
            },
            consts: Consts { output: &self.output, rope: &policy.rope, blobs: &policy.blobs },
            owners: Owners { session: &mut self.session, draft: &mut self.draft, executor: &mut self.executor },
            extra: Extra { history: &mut self.history, kar: self.kar.as_mut(), policy: &policy.full_policy },
            tier: Tier { expert_cache: &mut self.expert_cache, pool: &mut self.pool, residency: &mut tier.residency },
            refill: Refill { pending: &mut state.refill_pending, due: &mut state.refill_due },
            policy: Policy { config: &self.config, settings: &mut policy.settings, controller: &mut policy.controller },
            arms: Arms { parked: &mut policy.parked, verifier_max_t: &mut policy.verifier_max_t },
            book: Book {
                conversation: &mut self.conversation,
                tail_consumed: &mut state.tail_consumed,
                marks: &mut state.marks,
                broken: &mut state.broken,
                arm_label: &policy.arm_label,
                prefix_live: self.prefix.is_some(),
            },
            ple_history: &self.ple_history,
            held: &mut self.held,
        }
    }
}
