//! Root-only, model-free GPU proof of the short-prompt (scalar) draft K/V prefill the serve stack falls back to when
//! the MMQ prefill reports `RegionTooSmall` (prompts under 64 rows). Weights are uninitialised stand-ins of the exact
//! sizes; nothing is compared numerically. Enable with `LELEKA_MTP_SCALAR_SHORT_GPU=yes`.
use super::*;
use crate::original_prefill_arena::OriginalPrefillArena;
use crate::{Driver, FullForwardHead, NativeHeadDispatch, PrefillKvStage, PrefillLayoutOptions};
use std::rc::Rc;

const ENABLE: &str = "LELEKA_MTP_SCALAR_SHORT_GPU";

fn options(capacity: usize) -> PrefillLayoutOptions {
    let cells = 262_144usize;
    PrefillLayoutOptions {
        model: crate::FLASH_NEXT.geometry.dims(),
        capacity,
        n_expert: 512,
        qsa_heads: 24,
        qsa_selection: 2051,
        qsa_max_blocks: cells / 4 + 2,
        mmq_any: true,
        mmq_fallback: false,
        mmq_gu_max: 1_408_000,
        mmq_down_max: 921_600,
        max_expert_blob: 2_329_600,
        pinned_share: 1.0,
        stream_all_min: 1024,
        ring_override: None,
        gr_unfused: false,
        bf16x2: false,
        bf16x2_hc: false,
        kv_stage: PrefillKvStage::Int8 { rows: cells * 2, head_dim: 256, without_key: false },
        kv_stage_own: false,
    }
}

/// Role extents of the scalar prefix bank (eleven model owners).
const SCALAR_EXTENTS: [usize; 11] = [
    10240,
    2560 * 80 * 34,
    40960,
    2560 * 80 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    512 * 80 * 34,
    512 * 80 * 34,
    1024,
    4 * 10240 * 2,
];

/// Role extents of the full bank (fifteen model owners).
const FULL_EXTENTS: [usize; 15] = [
    12288 * 80 * 34,
    1024,
    2560 * 192 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    4 * 10240 * 2,
    512 * 2560 * 2,
    640 * 80 * 34,
    640 * 80 * 34,
    2560 * 20 * 34,
    5120,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
];

fn alloc<'c>(context: &'c Context<'c>, n: usize) -> Rc<DeviceBuffer<'c>> {
    context.allocate(n).map(Rc::new).expect("alloc")
}

/// The scalar prefix bank and the prefix view the full bank is built on.
fn scalar_prefix<'c>(
    context: &'c Context<'c>,
    vocab: usize,
) -> (Rc<OriginalMtpRetainedScalarWeights<'c>>, Rc<OriginalMtpRetainedPrefix<'c>>) {
    let roles: [Rc<DeviceBuffer>; 11] = SCALAR_EXTENTS.map(|n| alloc(context, n));
    let table = alloc(context, 1100 * vocab);
    let descriptor = OriginalMtpEmbedding::native(&table, 21, 1100, vocab).expect("embedding");
    let scalar_bank = Rc::new(
        OriginalMtpRetainedScalarWeights::retain(context, roles, Rc::clone(&table), &descriptor).expect("scalar bank"),
    );
    let prefix = Rc::new(OriginalMtpRetainedPrefix::from_scalar(Rc::clone(&scalar_bank)).expect("prefix"));
    (scalar_bank, prefix)
}

fn full_weights<'c>(
    context: &'c Context<'c>,
    prefix: Rc<OriginalMtpRetainedPrefix<'c>>,
    vocab: usize,
) -> Rc<OriginalMtpRetainedFullWeights<'c>> {
    let full_roles: [Rc<DeviceBuffer>; 15] = FULL_EXTENTS.map(|n| alloc(context, n));
    Rc::new(
        OriginalMtpRetainedFullWeights::retain(
            context,
            prefix,
            full_roles,
            alloc(context, 512 * 1_382_400),
            FullForwardHead {
                weights: alloc(context, 1100 * vocab),
                kind: 21,
                rows: vocab,
                id_vocabulary: vocab,
                subset: None,
                dispatch: NativeHeadDispatch::default(),
            },
        )
        .expect("full bank"),
    )
}

fn outcome_label(outcome: &DraftKvOutcome) -> &'static str {
    match outcome {
        DraftKvOutcome::Completed(_) => "completed",
        DraftKvOutcome::Skipped => "skipped",
        DraftKvOutcome::Cancelled => "cancelled",
        DraftKvOutcome::Fallback(_) => "fallback",
    }
}

/// Everything the proof drives: the paired ring, the drafter with its own scalar owner, and a standalone one.
struct Rig<'c> {
    scalar_bank: Rc<OriginalMtpRetainedScalarWeights<'c>>,
    _weights: Rc<OriginalMtpRetainedFullWeights<'c>>,
    ring: MtpOriginalInt8<'c>,
    drafter: OriginalMtpDrafter<'c>,
    standalone: OriginalMtpScalarPrefill<'c>,
    policy: OriginalMtpScalarPolicy,
    workspace: NativeBatchWorkspace<'c>,
    arena: OriginalPrefillArena<'c, 'c>,
}

impl<'c> Rig<'c> {
    fn new(context: &'c Context<'c>) -> Self {
        let (max_t, capacity, vocab) = (6usize, 1024usize, 248_320usize);
        let (scalar_bank, prefix) = scalar_prefix(context, vocab);
        let weights = full_weights(context, prefix, vocab);
        let (ring, scalar_shared, full) = context
            .original_mtp_shared_layout_with_ring(Rc::clone(&weights), max_t, capacity, false)
            .expect("shared layout");
        let drafter = OriginalMtpDrafter::new(full, scalar_shared).expect("drafter");
        let standalone = context.original_mtp_scalar_prefill(max_t, capacity).expect("standalone scalar owner");
        let policy = OriginalMtpScalarPolicy {
            gr: OriginalMtpGrVariant::Plain,
            per_group_sync: false,
            kv: DraftKvPolicy::original_int8(1e7f32.powf(-2.0 / 64.0)),
        };
        let workspace = context.native_batch_workspace().expect("workspace");
        let arena = context.original_prefill_arena(options(capacity)).expect("arena");
        Self { scalar_bank, _weights: weights, ring, drafter, standalone, policy, workspace, arena }
    }

    /// The pre-fix wiring: a standalone owner against the paired ring. True when it is refused.
    fn standalone_refused(&mut self, n: usize, tokens: &[i32]) -> bool {
        // both owners start from the empty ring each time
        let prior = self.ring.empty_snapshot().expect("empty snapshot");
        self.ring.restore(&mut self.workspace, &prior).expect("ring reset");
        let rows = self.arena.begin_rows(n).expect("rows");
        let mut residual = OriginalDeviceResidual::for_probe(rows);
        let mut cancelled = || false;
        let mut run = RecordRun { workspace: &mut self.workspace, ring: &mut self.ring, cancelled: &mut cancelled };
        let rows = PrefillRows { tokens, cell0: 0, first_needed: 0 };
        let sources =
            ScalarDraftKvSources { prior: &prior, retained: Rc::clone(&self.scalar_bank), policy: &self.policy };
        let old = self.standalone.record(&mut residual, &mut run, rows, sources);
        eprintln!("PREFLIGHT short n={n} standalone scalar owner: {:?}", old.as_ref().map(|_| "ok"));
        matches!(old, Err(Error::InvalidQwenShape))
    }

    /// The fixed wiring: the drafter's own scalar owner must complete the prefill.
    fn drafter_completes(&mut self, n: usize, tokens: &[i32]) {
        let rows = self.arena.begin_rows(n).expect("rows");
        let mut residual = OriginalDeviceResidual::for_probe(rows);
        let prior = self.ring.empty_snapshot().expect("empty snapshot");
        self.ring.restore(&mut self.workspace, &prior).expect("ring reset");
        let mut cancelled = || false;
        let mut run = RecordRun { workspace: &mut self.workspace, ring: &mut self.ring, cancelled: &mut cancelled };
        let rows = PrefillRows { tokens, cell0: 0, first_needed: 0 };
        let sources =
            ScalarDraftKvSources { prior: &prior, retained: Rc::clone(&self.scalar_bank), policy: &self.policy };
        let outcome = self
            .drafter
            .record_scalar_prefill(&mut residual, &mut run, rows, sources)
            .unwrap_or_else(|e| panic!("n={n}: the drafter's own scalar owner refused: {e:?}"));
        eprintln!("PREFLIGHT short n={n} drafter scalar owner: {}", outcome_label(&outcome));
        assert!(matches!(outcome, DraftKvOutcome::Completed(_)), "n={n}");
    }

    fn finish(self) {
        let Self { arena, standalone, drafter, ring, .. } = self;
        drop(arena);
        standalone.close().expect("standalone close");
        drafter.close().expect("drafter close");
        ring.close().expect("ring close");
    }
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn short_prompts_record_on_the_drafters_own_scalar_owner_not_on_a_standalone_one() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let mut rig = Rig::new(&context);
    let mut standalone_refused = 0;
    for n in [19usize, 56, 63, 2, 64] {
        let tokens: Vec<i32> = (0..n as i32).map(|i| 1000 + i).collect();
        if rig.standalone_refused(n, &tokens) {
            standalone_refused += 1;
        }
        rig.drafter_completes(n, &tokens);
    }
    eprintln!("PREFLIGHT standalone owner refused {standalone_refused} of 5 prompts");
    rig.finish();
}
