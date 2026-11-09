//! The replay of the recorded graphs of the synthetic verifier: the host plays the all-CPU expert pool (zeros) and
//! the empty GPU plan. This runs every captured kernel with its real launch parameters (shared-memory attributes,
//! grids, the doorbell/ring spin kernels). A stuck window ends after the 20 s doorbell timeout.
use super::*;

/// (window rows, sampler, rows kept by the commit, draft after the commit)
type Item = (usize, Option<SamplerPath>, usize, bool);

/// The state of the replay of one request.
struct Replay<'ctx> {
    position: usize,
    publish_ws: NativeBatchWorkspace<'ctx>,
    history: DeviceBuffer<'ctx>,
    ring_prior: Option<MtpInt8Snapshot>,
    last_checkpoint: Option<OriginalQsaIndexCheckpoint<'ctx>>,
    last_prefix: Option<OriginalQsaMappedPrefix>,
}
/// Sampler parameters of a greedy window, or of the sampled one (every sampler path).
fn sampler_params(sampled: bool) -> SamplerParams {
    let mut params = SamplerParams::default();
    params.greedy = !sampled;
    params.temperature = if sampled { 0.7 } else { 0.0 };
    params.seed = 1;
    if sampled {
        params.top_k = 20;
        params.top_p = 0.95;
        params.min_keep = 1;
        params.penalty_last_n = 64;
        params.penalty_repeat = 1.1;
    }
    params
}
/// The windows of a request: greedy t=1,2,max_t, then SAMPLED (penalties, every sampler path) t=3.
/// Round shape of the serve loop: a T=1 window + draft, then a full T=max_t window that accepts `a+1` rows (a cycles
/// through PROBE_ACCEPTED_ROWS per request) + draft with the ring still anchored at the previous speculative snapshot.
fn plan(request: usize, max_t: usize) -> Vec<Item> {
    let rows_list = env_list("PROBE_ACCEPTED_ROWS", "0,1,2,3,4,5");
    let a = rows_list[request % rows_list.len().max(1)] as usize % max_t;
    vec![
        (1, None, 1, true),
        (max_t, None, a + 1, true),
        (2, None, 2, false),
        (3, Some(SamplerPath::Split), 3, false),
        (2, Some(SamplerPath::OneBlock), 2, false),
        (2, Some(SamplerPath::Old), 2, false),
    ]
}
fn full_policy() -> OriginalMtpFullPolicy {
    OriginalMtpFullPolicy {
        native_router: true,
        legacy_router_mode: 0,
        native_shared_scalar: true,
        native_combine: true,
        old_grouped_s2: false,
        native_final_gr: true,
        fp32_final_gr: false,
        gr: OriginalMtpGrVariant::Plain,
        kv: DraftKvPolicy::original_int8(1e7f32.powf(-2.0 / 64.0)),
        coupled_j: None,
        chain_pipeline: false,
        check_merge: false,
    }
}
impl<'ctx> Replay<'ctx> {
    fn start(context: &'ctx Context<'ctx>) -> Option<Replay<'ctx>> {
        let publish_ws = step!("native_batch_workspace (publish)", context.native_batch_workspace())?;
        // the penalty-history stage of the stack: 8 rows x 4096 ids, -1 where unavailable
        let mut history = step!("alloc penalty history", context.allocate(4096 * 8 * 4))?;
        let _ = step!("penalty history init", history.copy_from(&vec![0xffu8; 4096 * 8 * 4]));
        Some(Replay { position: 0, publish_ws, history, ring_prior: None, last_checkpoint: None, last_prefix: None })
    }
    fn sampling(&self, sampled: Option<SamplerPath>) -> NativeHeadSampling<'_, 'ctx> {
        NativeHeadSampling {
            position: self.position as u64,
            params: sampler_params(sampled.is_some()),
            history: sampled.map(|_| &self.history),
            history_len: if sampled.is_some() { 64 } else { 0 },
            path: sampled.unwrap_or(SamplerPath::Split),
            enabled: sampled.is_some(),
        }
    }
    /// Runs one window; its selection and the completed window (None when that read failed). None ends the replay.
    fn run_window(
        &mut self,
        verifier: &mut Verifier<'_, 'ctx>,
        t: usize,
        sampled: Option<SamplerPath>,
    ) -> Option<(NativeHeadSelection, Option<OriginalVerifyWindow<'ctx>>)> {
        let tokens: Vec<i32> = (0..t).map(|i| 100 + i as i32).collect();
        let ple = vec![0.0f32; t * 2560];
        let (position, sampling) = (self.position, self.sampling(sampled));
        let started = std::time::Instant::now();
        let mut groups_seen = 0usize;
        let window_tokens = OriginalVerifyWindowTokens { tokens: &tokens, position, ple: Some(&ple) };
        let result = verifier.run(window_tokens, sampling, |_rows, sink, _copy| {
            groups_seen += 1;
            sink.with_output(|out| {
                out.fill(0.0);
                Ok(())
            })
        });
        let window = step!(
            format!(
                "verifier.run(t={t}, position={position}, sampler={sampled:?}) in {:?}, {groups_seen} pool groups",
                started.elapsed()
            ),
            result
        )?;
        eprintln!("PREFLIGHT window t={t} sampled ids {:?}", window.selection.ids());
        let completed = step!("verifier.completed_window", verifier.completed_window());
        Some((window.selection, completed))
    }
    /// The reads `OriginalServeHost::publish_committed` / `settle_state` make after a commit.
    fn reads<'w>(&mut self, verifier: &mut Verifier<'w, 'ctx>, qsa_journal: &Rc<OriginalVerifyQsaJournal<'w, 'ctx>>) {
        let _ = step!("verifier.accepted_tokens", verifier.accepted_tokens().map(|a| a.len()));
        let publish_ws = &mut self.publish_ws;
        self.last_checkpoint = step!(
            "with_committed_qsa(0).checkpoint",
            verifier.with_committed_qsa(0, |index| index.checkpoint(publish_ws))
        );
        self.last_prefix = step!("qsa_journal.committed_mapped_prefix(0)", qsa_journal.committed_mapped_prefix(0));
        let _ = step!(
            "with_committed_gdn(0)",
            verifier.with_committed_gdn(0, |values, history| Ok((values.len(), history.len())))
        );
    }
    /// The draft session restores a stored checkpoint and uses that very snapshot as `prior`.
    fn draft_prior(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        reset_snapshot: &mut Option<MtpInt8Snapshot>,
    ) -> Option<MtpInt8Snapshot> {
        match (self.ring_prior.take(), reset_snapshot.take()) {
            (Some(speculative), _) => Some(speculative),
            (None, Some(restored)) => Some(restored),
            (None, None) => step!("ring.empty_snapshot", ring.empty_snapshot()),
        }
    }
    /// `OriginalServeHost::draft_committed`: the MTP drafter over the completed window (first call records its graphs).
    fn draft(
        &mut self,
        mtp: &mut Option<Mtp<'ctx>>,
        reset_snapshot: &mut Option<MtpInt8Snapshot>,
        (selection, completed): (NativeHeadSelection, Option<OriginalVerifyWindow<'ctx>>),
        (t, keep): (usize, usize),
    ) {
        let (Some((ring, actor)), Some(done)) = (mtp.as_mut(), completed) else { return };
        actor.set_prompt_len(1);
        actor.set_max_drafts(3);
        let Some(prior) = self.draft_prior(ring, reset_snapshot) else { return };
        let started = std::time::Instant::now();
        eprintln!(
            "PREFLIGHT draft: window t={t} position={} accepted_row={} ring_prior_end={}",
            self.position,
            keep - 1,
            prior.next_position()
        );
        let window = leleka_cuda_driver::AcceptedWindow { window: done, selection, accepted_row: keep - 1 };
        let target = leleka_cuda_driver::DraftTarget { ring, prior: &prior, policy: &full_policy() };
        let drafted = actor.draft_from_verifier(target, window, 0.0);
        if let Some(d) =
            step!(format!("actor.draft_from_verifier(t={t}, a={}) in {:?}", keep - 1, started.elapsed()), drafted)
        {
            let snapshot = d.final_snapshot();
            eprintln!("PREFLIGHT   drafted ids {:?}, ring snapshot end {}", d.ids(), snapshot.next_position());
            self.ring_prior = Some(snapshot.clone());
        }
        let _ = step!("actor.idle", actor.idle());
    }
}
impl<'a, 'ctx> Rig<'a, 'ctx> {
    /// Replays the recorded graphs over zero weights; the QSA checkpoint and prefix the request ends with.
    /// `None` ends the probe.
    pub(super) fn replay<'w>(
        &self,
        request: usize,
        verifier: &mut Verifier<'w, 'ctx>,
        drafting: Drafting<'_, 'ctx>,
        qsa_journal: &Rc<OriginalVerifyQsaJournal<'w, 'ctx>>,
    ) -> Option<Kept<'ctx>> {
        let Drafting { mtp, reset_snapshot } = drafting;
        let mut replay = Replay::start(self.context)?;
        for (t, sampled, keep, draft_after) in plan(request, self.max_t) {
            let Some(window) = replay.run_window(verifier, t, sampled) else { break };
            // alternate the synchronous and the asynchronous (event) commit; the next run / read joins the event
            let async_commit = t == 2;
            let commit = verifier.commit(keep, async_commit);
            if step!(format!("verifier.commit(keep={keep}, async={async_commit})"), commit).is_none() {
                break;
            }
            replay.reads(verifier, qsa_journal);
            if draft_after {
                replay.draft(mtp, reset_snapshot, window, (t, keep));
            }
            replay.position += keep;
        }
        Some((replay.last_checkpoint, replay.last_prefix))
    }
}
