//! The synthetic verifier probe: window graphs and the commit graph recorded over uninitialised weights, then
//! replayed request by request over the same MTP drafter.

#[allow(unused_imports)]
use super::*;
use std::rc::Rc;
use weights::Weights;

#[path = "synthetic_verifier/replay.rs"]
mod replay;
#[path = "synthetic_verifier/weights.rs"]
mod weights;
#[path = "synthetic_verifier/window.rs"]
mod window;

/// The drafter of the serve stack: the draft ring and its actor.
type Mtp<'ctx> = (MtpOriginalInt8<'ctx>, OriginalMtpActor<'ctx>);
/// A verifier over the window resources of one request.
type Verifier<'w, 'ctx> = OriginalVerifier<'ctx, OriginalVerifyWindowResources<'w, 'ctx>>;
/// The QSA index checkpoint and the mapped prefix a request ends with.
type Kept<'ctx> = (Option<OriginalQsaIndexCheckpoint<'ctx>>, Option<OriginalQsaMappedPrefix>);

/// The twelve resident QSA indices and the twelve mapped journals.
type Owners<'ctx> = ([OriginalQsaResidentIndex<'ctx>; 12], [OriginalQsaMappedJournal<'ctx>; 12]);

fn rope<'a, 'ctx>() -> OriginalVerifyRope<'a, 'ctx> {
    OriginalVerifyRope {
        theta_scale: 1e7f32.powf(-2.0 / 64.0),
        freq_scale: 1.0,
        corr_low: 0.0,
        corr_high: 0.0,
        ext_factor: 0.0,
        magnitude: 1.0,
        positions: None,
        angles: None,
    }
}

/// The sizes of one synthetic verifier: window width, cells, vocabulary and the kinds of the head and the embedding.
pub(super) struct Sizes {
    pub(super) max_t: usize,
    pub(super) cells: usize,
    pub(super) vocab: usize,
    pub(super) head_kind: u32,
    pub(super) embed_kind: u32,
}
/// The drafter state a request replay may update: the MTP drafter and the ring snapshot of the last reset.
pub(super) struct Drafting<'a, 'ctx> {
    pub(super) mtp: &'a mut Option<Mtp<'ctx>>,
    pub(super) reset_snapshot: &'a mut Option<MtpInt8Snapshot>,
}
/// What a request leaves for `take_apart`: the QSA journal and the checkpoint and mapped prefix its replay ended with.
struct QsaRequestEnd<'w, 'ctx> {
    journal: Rc<OriginalVerifyQsaJournal<'w, 'ctx>>,
    kept: Kept<'ctx>,
}
/// The expert formats, geometry and layout, and the head and embedding rows.
struct Parts<'ctx> {
    formats: OriginalVerifyExpertFormats,
    g: OriginalVerifyGeometry,
    layout: OriginalVerifyExpertLayout,
    head: OriginalNativeHead<'ctx>,
    embed: OriginalNativeEmbed<'ctx>,
}
/// The fixed parts of the synthetic verifier and its weights.
struct Rig<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    proj: &'a [u32],
    shared: &'a [u32],
    max_t: usize,
    parts: Parts<'ctx>,
    w: Weights<'ctx>,
}
impl<'ctx> Parts<'ctx> {
    fn build(context: &'ctx Context<'ctx>, fmt: (u32, u32), sizes: &Sizes) -> Option<Parts<'ctx>> {
        let formats =
            step!("OriginalVerifyExpertFormats::new", OriginalVerifyExpertFormats::new([fmt; 48], 2560, 640))?;
        let blob = step!("formats.blob_bytes(0)", formats.blob_bytes(0))?;
        eprintln!("PREFLIGHT expert fmt gate/up={} down={} blob_bytes={blob}", fmt.0, fmt.1);
        let g = geometry(sizes.max_t, sizes.cells, blob);
        let layout = step!("OriginalVerifyExpertLayout::new", OriginalVerifyExpertLayout::new([blob; 48], blob))?;
        let size = |k: u32, n_in: usize, n_out: usize| native_head_row_bytes(k, n_in).map(|r| r * n_out);
        // ---- head rows and embedding rows
        let head_bytes = step!("head bytes", size(sizes.head_kind, 2560, sizes.vocab))?;
        let payload = vec![0u8; head_bytes];
        let head_payload =
            NativeHeadPayload { kind: sizes.head_kind, columns: 2560, vocabulary: sizes.vocab, bytes: &payload };
        let head =
            step!("original_native_head", context.original_native_head(head_payload, NativeHeadDispatch::default()))?;
        let embed_bytes = step!("embed bytes", size(sizes.embed_kind, 2560, sizes.vocab))?;
        let payload = vec![0u8; embed_bytes];
        let embed = step!(
            "original_native_embed",
            context.original_native_embed(sizes.embed_kind, 2560, sizes.vocab, &payload)
        )?;
        Some(Parts { formats, g, layout, head, embed })
    }
}
/// The MTP drafter over the same head allocation (the serve stack lends `OriginalNativeOutput::mtp_head`); the
/// outer `None` ends the probe, the inner one is a probe without a drafter.
fn drafter<'ctx>(
    context: &'ctx Context<'ctx>,
    head: &OriginalNativeHead<'ctx>,
    sizes: &Sizes,
) -> Option<Option<Mtp<'ctx>>> {
    if std::env::var("PROBE_DRAFT").map_or(true, |v| v != "0") {
        let head_weights = step!("head.retain_weights", head.retain_weights())?;
        Some(synthetic_mtp(
            context,
            Some(head_weights),
            sizes.head_kind,
            MtpShape {
                max_t: env_usize("PROBE_MTP_MAX_T", 6),
                capacity: env_usize("PROBE_CAPACITY", 1024),
                vocab: sizes.vocab,
                coupled: false,
            },
        ))
    } else {
        Some(None)
    }
}
/// One synthetic verifier assembly: the window graphs T=1..=max_t and the commit graph are RECORDED
/// (`OriginalVerifier::record_all`) over uninitialised correctly sized weights of the given ggml kinds. This is
/// `original_serve_verifier::assemble` without the model: every sealed window module is loaded and every launch is
/// admitted (entry names, grids, shared sizes) exactly as in the serve path. Nothing is replayed.
pub(super) fn synthetic_verifier<'ctx>(
    context: &'ctx Context<'ctx>,
    proj: &[u32],
    shared: &[u32],
    fmt: (u32, u32),
    sizes: Sizes,
) {
    let max_t = sizes.max_t;
    let Some(parts) = Parts::build(context, fmt, &sizes) else { return };
    let Some(mtp) = drafter(context, &parts.head, &sizes) else { return };
    let Some(w) = Weights::allocate(context, proj, shared) else { return };
    Rig { context, proj, shared, max_t, parts, w }.requests(mtp);
}
impl<'a, 'ctx> Rig<'a, 'ctx> {
    /// The stack assembles a NEW verifier per request (bank, graphs, QSA journal) over the same MTP drafter; run
    /// PROBE_REQUESTS of them.
    fn requests(&self, mut mtp: Option<Mtp<'ctx>>) {
        let requests = env_usize("PROBE_REQUESTS", 6);
        let mut reset_snapshot = None;
        for request in 0..requests {
            eprintln!("PREFLIGHT ---- request {request}");
            if request > 0 {
                // the stack resets the draft ring to the empty prompt between requests
                if let Some((ring, _)) = mtp.as_mut() {
                    let Some(empty) = self.reset_ring(ring) else { return };
                    reset_snapshot = Some(empty);
                }
            }
            if self.request(request, &mut mtp, &mut reset_snapshot).is_none() {
                return;
            }
        }
        if let Some((ring, actor)) = mtp {
            let _ = step!("mtp actor.close", actor.close());
            let _ = step!("mtp ring.close", ring.close());
        }
    }
    /// Restores the draft ring to the empty prompt; returns that snapshot.
    fn reset_ring(&self, ring: &mut MtpOriginalInt8<'ctx>) -> Option<MtpInt8Snapshot> {
        let mut ws = step!("native_batch_workspace (ring reset)", self.context.native_batch_workspace())?;
        let empty = step!("ring.empty_snapshot (reset)", ring.empty_snapshot())?;
        let _ = step!("ring.restore(empty)", ring.restore(&mut ws, &empty));
        Some(empty)
    }
    /// The twelve resident QSA indices and mapped journals, prepared on `batch_ws`.
    fn qsa_owners(&self, batch_ws: &mut NativeBatchWorkspace<'ctx>) -> Option<Owners<'ctx>> {
        let context = self.context;
        let mut indices = Vec::new();
        let mut mapped = Vec::new();
        for _ in 0..12 {
            indices.push(step!("original_qsa_resident_index", context.original_qsa_resident_index())?);
            let mut journal = step!(
                "qsa_prompt_kv.into_original_mapped_journal",
                context.qsa_prompt_kv().and_then(|k| k.into_original_mapped_journal())
            )?;
            // the prompt path initialises the streamed-KV resolver lazily (append_resident_arena); a prompt of ONE
            // token never runs it, so the serve assembly calls `ensure_resolver` (epoch-preserving) before the capture.
            if std::env::var_os("PROBE_SKIP_RESOLVER_RESET").is_none() {
                let _ = step!("mapped_journal.ensure_resolver(workspace)", journal.ensure_resolver(batch_ws))?;
            }
            mapped.push(journal);
        }
        Some((indices.try_into().ok().expect("12"), mapped.try_into().ok().expect("12")))
    }
    /// The twelve QSA owners as one journal over the mapped prefixes, with the workspace they were prepared on.
    fn qsa_journal<'w>(&'w self) -> Option<(Rc<OriginalVerifyQsaJournal<'w, 'ctx>>, NativeBatchWorkspace<'ctx>)> {
        let mut batch_ws = step!("native_batch_workspace", self.context.native_batch_workspace())?;
        let (indices, mapped) = self.qsa_owners(&mut batch_ws)?;
        let gamma: [&DeviceBuffer<'ctx>; 12] = std::array::from_fn(|i| &self.w.gamma[i]);
        let journal = step!(
            "OriginalVerifyQsaJournal::new",
            OriginalVerifyQsaJournal::new(self.context, indices, mapped, gamma, rope())
        )?;
        Some((journal, batch_ws))
    }
    /// The canonical GDN states over zeros.
    fn canonical(&self) -> Option<OriginalVerifyCanonicalGdn<'ctx>> {
        let states = vec![0.0f32; 128 * 48 * 128];
        let histories = vec![0.0f32; 10240 * 3];
        step!(
            "original_verify_canonical_gdn",
            self.context.original_verify_canonical_gdn(
                std::array::from_fn(|_| states.as_slice()),
                std::array::from_fn(|_| histories.as_slice())
            )
        )
    }
    /// A verifier over the sealed window modules, with the device and mapped bytes of its bank.
    fn new_verifier<'w>(&'w self) -> Option<Verifier<'w, 'ctx>> {
        let context = self.context;
        let before_verifier = context.allocated_bytes();
        let verifier = step!(
            "OriginalVerifier::new",
            OriginalVerifier::<OriginalVerifyWindowResources<'_, 'ctx>>::new(context, self.parts.g)
        )?;
        eprintln!(
            "PREFLIGHT verifier bank device={}MiB mapped_host={}MiB (context allocated {}MiB -> {}MiB)",
            context.allocated_bytes().saturating_sub(before_verifier) >> 20,
            verifier.bank().map(|b| b.mapped_bytes()).unwrap_or(0) >> 20,
            before_verifier >> 20,
            context.allocated_bytes() >> 20
        );
        Some(verifier)
    }
    /// One request: a new verifier over the weights, its graphs recorded and replayed, then taken apart.
    fn request(
        &self,
        request: usize,
        mtp: &mut Option<Mtp<'ctx>>,
        reset_snapshot: &mut Option<MtpInt8Snapshot>,
    ) -> Option<()> {
        // ---- QSA owners, canonical GDN, verifier
        let (qsa_journal, _batch_ws) = self.qsa_journal()?;
        let mut canonical = self.canonical()?;
        let mut verifier = self.new_verifier()?;
        let windows = self.windows(&verifier, &mut canonical, &qsa_journal)?;
        let recorded = self.record(&mut verifier, windows);
        let kept = if recorded && std::env::var("PROBE_REPLAY").map_or(true, |v| v != "0") {
            self.replay(request, &mut verifier, Drafting { mtp: &mut *mtp, reset_snapshot }, &qsa_journal)?
        } else {
            (None, None)
        };
        self.take_apart(request, verifier, mtp, QsaRequestEnd { journal: qsa_journal, kept })
    }
    /// Records the window graphs T=1..=max_t and the commit graph; whether that worked.
    fn record<'w>(
        &self,
        verifier: &mut Verifier<'w, 'ctx>,
        mut windows: Vec<Option<OriginalVerifyWindowResources<'w, 'ctx>>>,
    ) -> bool {
        let max_t = self.max_t;
        let commit = windows.pop().flatten().expect("commit aggregate");
        let started = std::time::Instant::now();
        let recorded = verifier.record_all(
            OriginalVerifyWindowPolicy::mode17(),
            |t| windows.get_mut(t - 1).and_then(Option::take).ok_or(Error::InvalidQwenShape),
            commit,
        );
        eprintln!("PREFLIGHT after record_all: context allocated {}MiB", self.context.allocated_bytes() >> 20);
        let recorded_ok = recorded.is_ok();
        let _ = step!(format!("record_all (T=1..{max_t} + commit) in {:?}", started.elapsed()), recorded);
        recorded_ok
    }
    /// `disassemble`: closing the verifier must succeed after a request that drafted, or the stack is marked
    /// broken; then `recover` + `adopt_qsa_owners`: the journal gives the twelve owners back and each is rolled
    /// back to the session's witness.
    fn take_apart<'w>(
        &self,
        request: usize,
        verifier: Verifier<'w, 'ctx>,
        mtp: &mut Option<Mtp<'ctx>>,
        qsa: QsaRequestEnd<'w, 'ctx>,
    ) -> Option<()> {
        let QsaRequestEnd { journal: qsa_journal, kept: (last_checkpoint, last_prefix) } = qsa;
        if std::env::var_os("PROBE_NO_RELEASE").is_none() {
            if let Some((_, actor)) = mtp.as_mut() {
                let _ = step!(
                    format!("actor.release_verifier_bindings (request {request})"),
                    actor.release_verifier_bindings()
                );
            }
        }
        let _ = step!(format!("verifier.close (request {request})"), verifier.close());
        let owners = step!(
            format!("OriginalVerifyQsaJournal::into_owners (request {request})"),
            OriginalVerifyQsaJournal::into_owners(qsa_journal)
        );
        match owners {
            Some(owners) => self.adopt(owners, last_checkpoint, last_prefix),
            None => Some(()),
        }
    }
    /// `adopt_qsa_owners`: each owner is rolled back to the session's witness.
    fn adopt(
        &self,
        (mut indices, mut mapped): Owners<'ctx>,
        last_checkpoint: Option<OriginalQsaIndexCheckpoint<'ctx>>,
        last_prefix: Option<OriginalQsaMappedPrefix>,
    ) -> Option<()> {
        if let (Some(cp), Some(prefix)) = (last_checkpoint, last_prefix) {
            let mut ws = step!("native_batch_workspace (adopt)", self.context.native_batch_workspace())?;
            let _ = step!("owner index.restore(checkpoint)", indices[0].restore(&mut ws, &cp));
            let _ = step!("owner kv.rollback(prefix)", mapped[0].rollback(&mut ws, &prefix));
        }
        drop((indices, mapped));
        Some(())
    }
}
