//! Genuine layer-major Original prompt transaction. Initial embeddings are
//! host inputs; the R payload then stays in one affine device arena. End-only
//! state is never relabelled as an earlier causal row or scalar transaction.
use super::super::dense_weight_cache::DenseWeightCache;
use super::super::prompt_device_rows::PromptWeights;
use super::super::qsa_index::prompt_device::resident_device::{
    ParkedLayerSpan, ParkedPrefix, ResidentQsaLayer, ResidentQsaOwners, ResidentQsaPrior, ResidentQsaSeal, SpanExport,
};
use super::{
    BindingIdentity, BoundLayerKind, Context, Dimension, Error, FiniteLogits, GdnOwner, GdnPending, GdnPrior, GrRole,
    InjectedResidual, InputReady, LayerId, ModelBinding, PleOwner, PlePending, PlePrior, Position, QsaIndexPrior,
    QsaOwner, QsaPending, QwenSession, QwenStepTxn, Rc, Result, STATE_CAPACITY, Stage, TargetStepOrigin, ThreadId,
    TokenId, TokenLayer, chunk,
};
use std::cell::{Cell, RefCell};
pub(in crate::qwen_forward) mod draft;
mod prompt_txn_owners;
pub(in crate::qwen_forward) use prompt_txn_owners::{DraftRollback, PromptPublication};

/// Actual tokenized request owner. Known-next conditioning IDs are read from
/// this same immutable input, never from a sampled or caller-labelled token.
pub(in crate::qwen_forward) struct OriginalPromptInput {
    binding: BindingIdentity,
    tokens: Box<[TokenId]>,
}

/// Actual resident checkpoints are separate from legacy host QSA snapshots.
/// The immutable index tail/dead checkpoint and mapped positional bounds keep
/// their real owners; restoration must also touch all twelve physical layers.
pub(in crate::qwen_forward) struct OriginalSessionCheckpoint<'driver> {
    origin: TargetStepOrigin,
    predecessors: [i32; 2],
    ple: Option<PlePrior>,
    gdn: [Option<GdnPrior>; STATE_CAPACITY],
    qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
}

/// A session point that belongs to no lineage (prefix cache, `docs/prefix-cache.md`): the position, the recurrent
/// and PLE host priors (immutable images, shared by reference) and, per resident QSA layer, the bytes of its index
/// checkpoint tail. The K/V cells and pooled index rows below the position are parked separately as
/// [`ParkedBlock`]s, because they are shared by every point of the same token prefix.
pub(in crate::qwen_forward) struct ParkedSession {
    position: u64,
    predecessors: [i32; 2],
    ple: Option<PlePrior>,
    gdn: [Option<GdnPrior>; STATE_CAPACITY],
    tails: [Option<Vec<u8>>; STATE_CAPACITY],
}
/// A parked session point and the blocks that hold the cells below its position.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ParkedPoint<'a> {
    pub(in crate::qwen_forward) session: &'a ParkedSession,
    pub(in crate::qwen_forward) blocks: &'a [&'a ParkedBlock],
}
/// The cells `first_token .. first_token + tokens` of every resident QSA layer, as plain bytes.
pub(in crate::qwen_forward) struct ParkedBlock {
    first_token: usize,
    tokens: usize,
    layers: [Option<ParkedLayerSpan>; STATE_CAPACITY],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DevicePhase {
    Staging,
    Ready(GrRole),
    Read(GrRole),
    Final,
    Published,
}

/// Shared only by authentic source rows and their physical producer products.
/// Mutations are private and follow completed upload/read/injection boundaries.
pub(in crate::qwen_forward) struct OriginalPromptPhase {
    binding: BindingIdentity,
    source: Rc<OriginalPromptInput>,
    origin: TargetStepOrigin,
    owner: Rc<()>,
    phase: Cell<DevicePhase>,
    ple_required: bool,
    ple_done: Cell<bool>,
    failed: Cell<bool>,
    rows: usize,
    first: u64,
    end: u64,
}
#[derive(Clone)]
pub(in crate::qwen_forward) struct OriginalPromptRowKey {
    phase: Rc<OriginalPromptPhase>,
    index: usize,
    token: TokenId,
    position: Position,
}

pub(in crate::qwen_forward) struct OriginalPromptTxn<'session, 'driver> {
    session: &'session mut QwenSession<'driver>,
    phase: Rc<OriginalPromptPhase>,
    tokens: Vec<TokenId>,
    inputs: Vec<Rc<InputReady>>,
    predecessors: [i32; 2],
    next_ple: RefCell<Option<PlePrior>>,
    ple_prior: RefCell<Option<PlePrior>>,
    gdn_priors: RefCell<[Option<GdnPrior>; STATE_CAPACITY]>,
    next_gdn: RefCell<[Option<GdnPrior>; STATE_CAPACITY]>,
    next_qsa: RefCell<[Option<ResidentQsaSeal<'driver>>; STATE_CAPACITY]>,
    gdn_completed: Cell<u64>,
    qsa_completed: Cell<u64>,
}

mod original_prompt_input;
mod original_prompt_phase;
mod original_prompt_txn;
