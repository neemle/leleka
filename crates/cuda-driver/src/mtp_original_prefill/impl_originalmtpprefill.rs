//! Moved out of the parent module by STRA-338: impl OriginalMtpPrefill.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpPrefill<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let assets = [
            include_bytes!("../mtp_original_prefill.ptx").as_slice(),
            include_bytes!("../mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("../mtp_original_prefill_quant.ptx").as_slice(),
            include_bytes!("../mtp_original_prefill_mmq.ptx").as_slice(),
            include_bytes!("../mtp_original_prefill_fixup.ptx").as_slice(),
        ];
        if assets
            .iter()
            .any(|a| a.windows(8).any(|w| w == b"UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let mut owner = Self {
            context,
            modules: std::array::from_fn(|_| None),
            status: None,
            tmp: None,
            sms: 0,
            shared_limit: 0,
            failed: false,
        };
        let result = (|| {
            let g = context.enter()?;
            let load = (|| {
                owner.modules[0] = Some(Mod::load(assets[0], ENTRIES)?);
                owner.modules[1] = Some(Mod::load(assets[1], &[c"mtp_prefill_native_embedding"])?);
                owner.modules[2] = Some(Mod::load(assets[2], &[c"mtp_prefill_q8"])?);
                owner.modules[3] = Some(Mod::load(assets[3], symbols::PROJECT)?);
                owner.modules[4] = Some(Mod::load(assets[4], symbols::FIXUP)?);
                let (sms, limit) = owner.module(0)?.info()?;
                crate::arch_ptx::latch_stream_k_policy();
                owner.sms = sms;
                owner.shared_limit = limit;
                Ok(())
            })();
            let pop = g.finish();
            if pop.is_err()
                || load.as_ref().is_err_and(|e| {
                    matches!(e, Error::Driver { .. } | Error::InvalidDriverValue(_))
                })
            {
                owner.poison();
            }
            combine(load, pop)?;
            let charge = owner
                .sms
                .checked_mul(128 * 128 * 4)
                .and_then(|n| n.checked_add(FLAG_WORDS * 4))
                .ok_or(Error::BudgetExceeded)?;
            let required = charge
                .checked_add(RESERVE_BYTES)
                .ok_or(Error::BudgetExceeded)?;
            if context
                .allocated_bytes()
                .checked_add(required)
                .is_none_or(|n| n > context.budget_bytes())
                || context.memory_info()?.0 < required
            {
                return Err(Error::BudgetExceeded);
            }
            owner.status = Some(context.allocate(FLAG_WORDS * 4)?);
            owner.tmp = Some(context.allocate(charge - FLAG_WORDS * 4)?);
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len)
            + self.tmp.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn poison(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }
    pub(super) fn module(&self, i: usize) -> Result<&Mod> {
        self.modules
            .get(i)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    pub(super) fn status(&self, i: usize) -> Result<BufferHandle> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, i * 4, 4)
    }
    pub(super) fn kernel(
        cmds: &mut Vec<Cmd>,
        asset: usize,
        index: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: Vec<A>,
    ) -> Result<()> {
        cmds.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        cmds.push(Cmd::Kernel {
            asset,
            index,
            grid,
            block,
            shared,
            args: Args::new(args)?,
        });
        Ok(())
    }
    pub(super) fn finite(&self, cmds: &mut Vec<Cmd>, data: u64, words: usize, stage: usize) -> Result<()> {
        Self::kernel(
            cmds,
            0,
            8,
            [(words.div_ceil(256)) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                A::U64(data),
                A::I32(words as i32),
                A::U64(self.status(stage)?.qwen_address()),
            ],
        )
    }
    pub(super) fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        w: &NativeBatchWorkspace<'_>,
        b: &DeviceBuffer<'_>,
        bytes: usize,
    ) -> Result<BufferHandle> {
        if b.bytes != bytes || !std::ptr::eq(b.context, self.context) {
            return Err(Error::InvalidProjectionShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 2)?;
        w.reject_alias(h, bytes)?;
        let (region, n) = rows.draft_kv_region()?;
        let (r, rn) = rows.common_span(OriginalPromptSpan::R)?;
        for (a, len) in [
            (region, n),
            (r, rn),
            (
                self.status
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?
                    .handle
                    .ok_or(Error::ContextPoisoned)?,
                FLAG_WORDS * 4,
            ),
            (
                self.tmp
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?
                    .handle
                    .ok_or(Error::ContextPoisoned)?,
                self.sms * 128 * 128 * 4,
            ),
        ] {
            if h.overlaps(bytes, a, len) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &self,
        cmds: &mut Vec<Cmd>,
        r: &Region,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        out: usize,
        bound_slot: usize,
        stage: usize,
    ) -> Result<()> {
        if rows == 0 || rows > r.b * 4 || !matches!(out, 512 | 2560) {
            return Err(Error::InvalidProjectionShape);
        }
        let mut best = None;
        let mut ntx = usize::MAX;
        for (i, j) in WIDTHS.into_iter().enumerate() {
            if ntx <= 1 {
                break;
            }
            let shared = 128 * 76 * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024;
            if shared > self.shared_limit as usize {
                continue;
            }
            if rows.div_ceil(j) < ntx {
                best = Some((i, j, shared));
                ntx = rows.div_ceil(j);
            }
        }
        let (index, j, shared) = best.ok_or(Error::UnsupportedProjection)?;
        let tiles = (out / 128) * ntx;
        let efficiency = 100 * tiles / (self.sms * tiles.div_ceil(self.sms));
        let grid = if efficiency >= 90 || crate::arch_ptx::stream_k_off() { tiles } else { self.sms };
        let fix = !tiles.is_multiple_of(grid);
        if tiles.checked_mul(80).is_none_or(|n| n >= 1 << 30) {
            return Err(Error::InvalidProjectionShape);
        }
        let xq = r.address(17, q8_bytes(rows)?)?;
        let ids = r.address(18, rows * 4)?;
        let bound = r
            .handle(19, 16)?
            .checked_subspan(16, bound_slot * 8, 8)?
            .qwen_address();
        Self::kernel(
            cmds,
            2,
            0,
            [rows as u32, 5, 1],
            [128, 1, 1],
            0,
            vec![
                A::U64(x),
                A::U64(0),
                A::U64(xq),
                A::I64(2560),
                A::I64(2560),
                A::I64((rows * 2560) as i64),
                A::I64((rows * 2560) as i64),
                A::I64(2560),
                A::I32(rows as i32),
                A::I32(1),
                A::I32(1),
            ],
        )?;
        // Original D4 data includes a fixed128-block tail. Initialize that exact
        // tail before a literal vendor kernel can speculatively load it.
        Self::kernel(
            cmds,
            0,
            11,
            [72, 1, 1],
            [256, 1, 1],
            0,
            vec![
                A::U64(xq + (rows * 20 * 144) as u64),
                A::I32((128 * 144) as i32),
            ],
        )?;
        Self::kernel(
            cmds,
            0,
            16,
            [(rows * 20).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                A::U64(xq),
                A::I32((rows * 20) as i32),
                A::U64(self.status(stage)?.qwen_address()),
            ],
        )?;
        let tmp = if fix {
            self.tmp
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .handle
                .ok_or(Error::ContextPoisoned)?
                .qwen_address()
        } else {
            0
        };
        let fd = fastdiv;
        Self::kernel(
            cmds,
            3,
            index,
            [grid as u32, 1, 1],
            [32, 8, 1],
            shared as u32,
            vec![
                A::U64(w),
                A::U64(xq),
                A::U64(ids),
                A::U64(bound),
                A::U64(y),
                A::U64(tmp),
                A::U64(0),
                A::U3(fd(80)),
                A::I32(out as i32),
                A::I32(rows as i32),
                A::I32(80),
                A::I32(rows as i32),
                A::I32(out as i32),
                A::U3(fd(1)),
                A::U3(fd(1)),
                A::I32((out * 80) as i32),
                A::I32(0),
                A::I32(0),
                A::U3(fd(1)),
                A::U3(fd(1)),
                A::I32(0),
                A::I32(0),
                A::I32(0),
                A::U3(fd(ntx as u32)),
            ],
        )?;
        if fix {
            Self::kernel(
                cmds,
                4,
                index,
                [grid as u32, 4, 1],
                [32, 4, 1],
                0,
                vec![
                    A::U64(ids),
                    A::U64(bound),
                    A::U64(y),
                    A::U64(tmp),
                    A::U3(fd(80)),
                    A::I32(out as i32),
                    A::I32(rows as i32),
                    A::I32(out as i32),
                    A::U3(fd(1)),
                    A::I32(0),
                    A::U3(fd(1)),
                    A::I32(0),
                    A::U3(fd(ntx as u32)),
                ],
            )?;
        }
        Ok(())
    }
    pub(super) fn run(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        w: &mut NativeBatchWorkspace<'ctx>,
        mut cmds: Vec<Cmd>,
        staging: Vec<(BufferHandle, Vec<u8>)>,
    ) -> Result<()> {
        let mut readback = zero_bytes(FLAG_WORDS * 4)?;
        let zero = zero_bytes(FLAG_WORDS * 4)?;
        let status = self
            .status
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?;
        status.validate_projection_extent(FLAG_WORDS * 4, 4)?;
        for i in 0..5 {
            self.module(i)?;
        }
        let blas = w.blas()?;
        let g = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.poison();
                rows.mark_failed();
                w.mark_failed();
                return Err(e);
            }
        };
        let mut operation = self.context.driver.api.copy_from(status, &zero);
        if operation.is_ok() {
            for (dst, bytes) in &staging {
                if let Err(e) = self.context.driver.api.copy_from(*dst, bytes) {
                    operation = Err(e);
                    break;
                }
            }
        }
        if operation.is_ok() {
            operation = self.context.driver.api.synchronize();
        }
        if operation.is_ok() {
            for c in &mut cmds {
                let r = match c {
                    Cmd::Kernel {
                        asset,
                        index,
                        grid,
                        block,
                        shared,
                        args,
                    } => self.modules[*asset]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.launch(*index, *grid, *block, *shared, blas.stream(), args)
                        }),
                    Cmd::Copy { dst, src, bytes } => self.modules[0]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.copy(*dst, *src, *bytes, blas.stream())
                        }),
                    Cmd::Gemm {
                        x,
                        w,
                        y,
                        rows,
                        n,
                        k,
                        alpha,
                        beta,
                    } => blas.gemm_bf16(*x, *w, *y, *rows, *n, *k, alpha, beta),
                };
                if let Err(e) = r {
                    operation = Err(e);
                    break;
                }
            }
        }
        let stream = blas.synchronize();
        if operation.is_ok() && stream.is_ok() {
            operation = self.context.driver.api.copy_to(status, &mut readback);
        }
        let device = self.context.driver.api.synchronize();
        let pop = g.finish();
        if operation.is_err() || stream.is_err() || device.is_err() || pop.is_err() {
            self.poison();
            rows.mark_failed();
            w.mark_failed();
        }
        if stream.is_err() || device.is_err() || pop.is_err() {
            std::mem::forget((cmds, staging, zero, readback));
            self.context.retain_driver();
            return combine(combine(combine(operation, stream), device), pop);
        }
        combine(combine(combine(operation, stream), device), pop)?;
        for word in readback.chunks_exact(4) {
            if u32::from_le_bytes(word.try_into().map_err(|_| Error::InvalidSize)?) > 1 {
                self.poison();
                return Err(Error::InvalidDriverValue("draft prefill status"));
            }
        }
        for (stage, word) in readback.chunks_exact(4).enumerate() {
            if u32::from_le_bytes(word.try_into().map_err(|_| Error::InvalidSize)?) != 0 {
                return Err(Error::NonFiniteMmqOutput(match stage {
                    0 => "MTP embedding",
                    1 => "MTP embedding norm",
                    2 => "MTP FC embedding",
                    3 => "MTP hidden norm",
                    4 => "MTP FC hidden",
                    5 => "MTP broadcast",
                    6 => "MTP GR normalized",
                    7 => "MTP GR down",
                    8 => "MTP GR SiLU",
                    9 => "MTP GR up",
                    10 => "MTP GR mixed",
                    11 => "MTP K",
                    12 => "MTP V",
                    13 => "MTP K norm",
                    14 => "MTP K Rope",
                    _ => "MTP INT8 encoded",
                }));
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &[i32],
        cell0: usize,
        first_needed: usize,
        weights: OriginalMtpPrefillWeights<'_, '_>,
        embedding: OriginalMtpEmbedding<'_, '_>,
        policy: &DraftKvPolicy,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        if policy.disabled {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::Disabled));
        }
        if tokens.is_empty() {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::Empty));
        }
        if policy.mode != 0 || policy.hybrid || policy.rotated || policy.q4 {
            return Ok(DraftKvOutcome::Fallback(
                DraftKvFallback::UnsupportedStorage,
            ));
        }
        if policy.alternate_f16 {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::AlternateF16));
        }
        if policy.rope_table_enabled || policy.multimodal_positions {
            return Ok(DraftKvOutcome::Fallback(
                DraftKvFallback::UnsupportedRopeTable,
            ));
        }
        if [
            policy.theta_scale,
            policy.freq_scale,
            policy.corr_low,
            policy.corr_high,
            policy.ext_factor,
            policy.mscale,
        ]
        .iter()
        .any(|x| !x.is_finite())
            || policy.theta_scale <= 0.0
            || policy.freq_scale <= 0.0
            || policy.mscale <= 0.0
        {
            return Err(Error::InvalidProjectionShape);
        }
        ring.validate_snapshot(prior)?;
        workspace.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        if self.is_failed()
            || !residual.context_matches(self.context)
            || tokens.len() != residual.rows()
            || tokens.len() > 8192
            || cell0
                .checked_add(tokens.len())
                .is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
        {
            return Err(Error::InvalidProjectionShape);
        }
        if tokens
            .iter()
            .any(|t| *t < 0 || *t as usize >= embedding.vocab())
        {
            return Err(Error::InvalidProjectionShape);
        }
        let r0 = first_needed.saturating_sub(cell0);
        if r0 >= tokens.len() {
            return Ok(DraftKvOutcome::Skipped);
        }
        let rows = residual.lease_mut();
        let (region, region_bytes) = rows.draft_kv_region()?;
        let Some(r) = Region::new(region, region_bytes, tokens.len(), r0)? else {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::RegionTooSmall));
        };
        crate::bringup_trace!("DBG prefill.record: region ok b={} tokens={} r0={r0}", r.b, tokens.len());
        if !WIDTHS.into_iter().any(|j| {
            128 * 76 * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024 <= self.shared_limit as usize
        }) {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::NoQ8Tile));
        }
        let weight_refs = [
            weights.embedding_norm,
            weights.embedding_fc,
            weights.hidden_norm,
            weights.hidden_fc,
            weights.gr_norm,
            weights.gr_down,
            weights.gr_up,
            weights.key,
            weights.value,
            weights.key_norm,
        ];
        let extents = [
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
        ];
        let mut wh = [region; 10];
        for i in 0..10 {
            wh[i] = self.weight(rows, workspace, weight_refs[i], extents[i]).map_err(|e| { crate::bringup_trace!("DBG prefill.record: weight {i} err {e:?}"); e })?;
        }
        crate::bringup_trace!("DBG prefill.record: 10 weights staged");
        let eh = self.weight(rows, workspace, embedding.table, embedding.table.bytes).map_err(|e| { crate::bringup_trace!("DBG prefill.record: embedding table err {e:?}"); e })?;
        crate::bringup_trace!("DBG prefill.record: embedding table staged");
        for (i, a) in weight_refs.iter().enumerate() {
            for b in weight_refs.iter().take(i) {
                let ah = a.handle.ok_or_else(|| { crate::bringup_trace!("DBG prefill.record: weight_ref a.handle is None (i={i})"); Error::ContextPoisoned })?;
                let bh = b.handle.ok_or_else(|| { crate::bringup_trace!("DBG prefill.record: weight_ref b.handle is None (i={i})"); Error::ContextPoisoned })?;
                if ah.overlaps(a.bytes, bh, b.bytes)
                    && !(ah.qwen_address() == bh.qwen_address() && a.bytes == b.bytes)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for b in weight_refs {
            let h = b.handle.ok_or_else(|| { crate::bringup_trace!("DBG prefill.record: weight b.handle is None (embedding overlap)"); Error::ContextPoisoned })?;
            if eh.overlaps(embedding.table.bytes, h, b.bytes)
                && !(eh.qwen_address() == h.qwen_address() && embedding.table.bytes == b.bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
        }
        // Actual input residual lies outside the region being overwritten.
        let (rh, rbytes) = rows.common_span(OriginalPromptSpan::R).map_err(|e| { crate::bringup_trace!("DBG prefill.record: common_span(R) err {e:?}"); e })?;
        crate::bringup_trace!("DBG prefill.record: weights vs embedding overlap ok, R span ok");
        if rh.overlaps(rbytes, region, region_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        // The serve ring is built from prepared spans of the drafter's shared region, so buffers 0..5 are not
        // separately owned DeviceBuffers; compare by address (ring.address works for both layouts).
        for i in 0..5 {
            let hv = ring.address(i)?;
            let n = ring.sizes[i];
            let ov = |o: u64, on: usize| hv < o.saturating_add(on as u64) && o < hv.saturating_add(n as u64);
            if ov(region.qwen_address(), region_bytes)
                || ov(rh.qwen_address(), rbytes)
                || wh.iter().zip(extents).any(|(w, n2)| ov(w.qwen_address(), n2))
                || ov(eh.qwen_address(), embedding.table.bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
        }
        crate::bringup_trace!("DBG prefill.record: overlap checks ok");
        let generation = ring
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let end = cell0 + tokens.len();
        let first = cell0 + r0;
        let first_page = first / 4;
        let page_count = end.div_ceil(4);
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(page_count)
            .map_err(|_| Error::HostAllocation)?;
        let mut changed = Vec::new();
        changed
            .try_reserve_exact(page_count - first_page)
            .map_err(|_| Error::HostAllocation)?;
        for p in 0..page_count {
            if p < first_page {
                if let Some(page) = prior.0.pages.get(p) {
                    pages.push(page.clone());
                    continue;
                }
            }
            let mut runs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                runs[i] = zero_bytes(n)?;
            }
            if p < first_page {
                pages.push(Rc::new(Page {
                    runs: runs.map(Vec::into_boxed_slice),
                }));
            } else {
                changed.push(runs);
            }
        }
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        // Genuine idle dependency before this stream can mutate the real drafter KV.
        crate::bringup_trace!("DBG prefill.record: pages ready, ring.execute(idle)");
        ring.execute(workspace, Vec::new()).map_err(|e| { crate::bringup_trace!("DBG prefill.record: ring.execute err {e:?}"); e })?; // genuine global + shared drafter stream idle, even identical snapshot
        ring.restore(workspace, prior).map_err(|e| { crate::bringup_trace!("DBG prefill.record: ring.restore err {e:?}"); e })?;
        crate::bringup_trace!("DBG prefill.record: ring restored");
        ring.current = None;
        for b0 in (r0..tokens.len()).step_by(r.b) {
            let nb = r.b.min(tokens.len() - b0);
            let c0 = cell0 + b0;
            crate::bringup_trace!("DBG prefill.record: block b0={b0} nb={nb} c0={c0}");
            if cancelled() {
                return Ok(DraftKvOutcome::Cancelled);
            }
            let mut commands = Vec::new();
            commands
                .try_reserve_exact(80)
                .map_err(|_| Error::HostAllocation)?;
            let mut tk = zero_bytes(nb * 4)?;
            for (dst, t) in tk.chunks_exact_mut(4).zip(&tokens[b0..b0 + nb]) {
                dst.copy_from_slice(&t.to_le_bytes());
            }
            let mut bounds = zero_bytes(16)?;
            for (dst, v) in bounds
                .chunks_exact_mut(4)
                .zip([0, nb as i32, 0, (nb * 4) as i32])
            {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            Self::kernel(
                &mut commands,
                0,
                9,
                [(nb * 4).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![A::U64(r.address(18, nb * 16)?), A::I32((nb * 4) as i32)],
            )?;
            let emb = r.address(0, nb * 10240)?;
            let tok = r.address(16, nb * 4)?;
            match embedding.kind {
                EmbeddingKind::Native {
                    kind, row_bytes, ..
                } => Self::kernel(
                    &mut commands,
                    1,
                    0,
                    [10, nb as u32, 1],
                    [32, 1, 1],
                    0,
                    vec![
                        A::I32(kind),
                        A::U64(eh.qwen_address()),
                        A::U64(row_bytes as u64),
                        A::U64(tok),
                        A::I64(2560),
                        A::U64(emb),
                    ],
                )?,
                EmbeddingKind::Compressed {
                    bits,
                    bias,
                    group,
                    codes,
                    scales,
                    offsets,
                    ..
                } => Self::kernel(
                    &mut commands,
                    0,
                    5,
                    [10, nb as u32, 1],
                    [256, 1, 1],
                    0,
                    vec![
                        A::U64(eh.qwen_address()),
                        A::U64(eh.qwen_address() + codes as u64),
                        A::U64(if offsets {
                            eh.qwen_address() + (codes + scales) as u64
                        } else {
                            0
                        }),
                        A::U64(tok),
                        A::I64(2560),
                        A::I32(bits),
                        A::I32(bias),
                        A::I32(group as i32),
                        A::U64((2560 / (8 / bits)) as u64),
                        A::U64((2560 / group) as u64),
                        A::U64(emb),
                    ],
                )?,
            }
            self.finite(&mut commands, emb, nb * 2560, 0)?;
            Self::kernel(
                &mut commands,
                0,
                0,
                [nb as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(emb),
                    A::U64(wh[0].qwen_address()),
                    A::I64(2560),
                    A::I64(2560),
                    A::F32(1e-6),
                ],
            )?;
            self.finite(&mut commands, emb, nb * 2560, 1)?;
            let e2 = r.address(1, nb * 10240)?;
            self.project(
                &mut commands,
                &r,
                emb,
                wh[1].qwen_address(),
                e2,
                nb,
                2560,
                0,
                2,
            )?;
            self.finite(&mut commands, e2, nb * 2560, 2)?;
            let hn = r.address(3, nb * 40960)?;
            let h2 = r.address(4, nb * 40960)?;
            commands.push(Cmd::Copy {
                dst: hn,
                src: rh
                    .checked_subspan(rbytes, b0 * 40960, nb * 40960)?
                    .qwen_address(),
                bytes: nb * 40960,
            });
            Self::kernel(
                &mut commands,
                0,
                0,
                [nb as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(hn),
                    A::U64(wh[2].qwen_address()),
                    A::I64(10240),
                    A::I64(10240),
                    A::F32(1e-6),
                ],
            )?;
            self.finite(&mut commands, hn, nb * 10240, 3)?;
            self.project(
                &mut commands,
                &r,
                hn,
                wh[3].qwen_address(),
                h2,
                nb * 4,
                2560,
                1,
                4,
            )?;
            self.finite(&mut commands, h2, nb * 10240, 4)?;
            let rm = r.address(5, nb * 40960)?;
            let gated = r.address(6, nb * 40960)?;
            let xn = r.address(8, nb * 20480)?;
            let lo = r.address(9, nb * 1280)?;
            let lo16 = r.address(10, nb * 640)?;
            let grs = r.address(11, nb * 16)?;
            let mixed = r.address(12, nb * 10240)?;
            let mixedh = r.address(13, nb * 5120)?;
            Self::kernel(
                &mut commands,
                0,
                4,
                [40, nb as u32, 1],
                [256, 1, 1],
                0,
                vec![A::U64(h2), A::U64(e2), A::U64(rm), A::I64(2560), A::I32(4)],
            )?;
            self.finite(&mut commands, rm, nb * 10240, 5)?;
            Self::kernel(
                &mut commands,
                0,
                1,
                [(nb * 4) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(rm),
                    A::U64(wh[4].qwen_address()),
                    A::F32(1e-6),
                    A::U64(grs),
                    A::U64(xn),
                    A::U64(0),
                ],
            )?;
            self.finite(&mut commands, grs, nb * 4, 6)?;
            Self::kernel(
                &mut commands,
                0,
                12,
                [(nb * 10240).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(rm),
                    A::U64(grs),
                    A::U64(wh[4].qwen_address()),
                    A::U64(self.status(6)?.qwen_address()),
                    A::I64(nb as i64),
                ],
            )?;
            Self::kernel(
                &mut commands,
                0,
                14,
                [(nb * 10240).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(xn),
                    A::I32((nb * 10240) as i32),
                    A::U64(self.status(6)?.qwen_address()),
                ],
            )?;
            commands.push(Cmd::Gemm {
                x: r.handle(8, nb * 20480)?,
                w: wh[5],
                y: r.handle(9, nb * 1280)?,
                rows: nb as i32,
                n: 320,
                k: 10240,
                alpha: 1.0,
                beta: 0.0,
            });
            self.finite(&mut commands, lo, nb * 320, 7)?;
            Self::kernel(
                &mut commands,
                0,
                2,
                [(nb * 320).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(lo),
                    A::U64(lo16),
                    A::U64(0),
                    A::I64((nb * 320) as i64),
                ],
            )?;
            Self::kernel(
                &mut commands,
                0,
                13,
                [(nb * 320).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(lo),
                    A::U64(self.status(8)?.qwen_address()),
                    A::I64(nb as i64),
                ],
            )?;
            Self::kernel(
                &mut commands,
                0,
                14,
                [(nb * 320).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(lo16),
                    A::I32((nb * 320) as i32),
                    A::U64(self.status(8)?.qwen_address()),
                ],
            )?;
            commands.push(Cmd::Gemm {
                x: r.handle(10, nb * 640)?,
                w: wh[6],
                y: r.handle(6, nb * 40960)?,
                rows: nb as i32,
                n: 10240,
                k: 320,
                alpha: 1.0,
                beta: 0.0,
            });
            self.finite(&mut commands, gated, nb * 10240, 9)?;
            Self::kernel(
                &mut commands,
                0,
                3,
                [(nb * 2560).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(rm),
                    A::U64(grs),
                    A::U64(wh[4].qwen_address()),
                    A::U64(gated),
                    A::U64(mixed),
                    A::U64(0),
                    A::I64(nb as i64),
                    A::U64(mixedh),
                    A::U64(0),
                ],
            )?;
            Self::kernel(
                &mut commands,
                0,
                15,
                [(nb * 10240).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(rm),
                    A::U64(grs),
                    A::U64(wh[4].qwen_address()),
                    A::U64(gated),
                    A::U64(self.status(10)?.qwen_address()),
                    A::I64(nb as i64),
                ],
            )?;
            self.finite(&mut commands, mixed, nb * 2560, 10)?;
            let kc = r.address(14, nb * 2048)?;
            let vc = r.address(15, nb * 2048)?;
            self.project(
                &mut commands,
                &r,
                mixed,
                wh[7].qwen_address(),
                kc,
                nb,
                512,
                0,
                11,
            )?;
            self.finite(&mut commands, kc, nb * 512, 11)?;
            self.project(
                &mut commands,
                &r,
                mixed,
                wh[8].qwen_address(),
                vc,
                nb,
                512,
                0,
                12,
            )?;
            self.finite(&mut commands, vc, nb * 512, 12)?;
            Self::kernel(
                &mut commands,
                0,
                0,
                [(nb * 2) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(kc),
                    A::U64(wh[9].qwen_address()),
                    A::I64(256),
                    A::I64(256),
                    A::F32(1e-6),
                ],
            )?;
            self.finite(&mut commands, kc, nb * 512, 13)?;
            Self::kernel(
                &mut commands,
                0,
                6,
                [(nb * 2) as u32, 1, 1],
                [32, 1, 1],
                0,
                vec![
                    A::U64(kc),
                    A::I64(2),
                    A::I64(256),
                    A::I64(512),
                    A::I64(c0 as i64),
                    A::F32(policy.theta_scale),
                    A::F32(policy.freq_scale),
                    A::F32(policy.corr_low),
                    A::F32(policy.corr_high),
                    A::F32(policy.ext_factor),
                    A::F32(policy.mscale),
                    A::U64(0),
                    A::Words3([0; 3]),
                ],
            )?;
            self.finite(&mut commands, kc, nb * 512, 14)?;
            self.run(
                rows,
                workspace,
                commands,
                vec![(r.handle(16, nb * 4)?, tk), (r.handle(19, 16)?, bounds)],
            )?;
            if cancelled() {
                return Ok(DraftKvOutcome::Cancelled);
            }
            let mapped = ring.mapped()?;
            let mut host = [0u64; 8];
            for (i, n) in HOST_RUNS.into_iter().enumerate() {
                host[i + 2] = mapped.address(HOST_OFFSETS[i], n)?;
            }
            let mut append = Vec::new();
            append
                .try_reserve_exact(2)
                .map_err(|_| Error::HostAllocation)?;
            Self::kernel(
                &mut append,
                0,
                7,
                [nb as u32, 2, 8],
                [64, 1, 1],
                0,
                vec![
                    A::U64(kc),
                    A::U64(vc),
                    A::I64(c0 as i64),
                    A::U64(ring.address(4)?),
                    A::I64(4),
                    A::U64(0),
                    A::U64(0),
                    A::U64(ring.address(0)?),
                    A::U64(ring.address(1)?),
                    A::U64(ring.address(2)?),
                    A::U64(ring.address(3)?),
                    A::Words8(host),
                    A::Words8([0; 8]),
                ],
            )?;
            Self::kernel(
                &mut append,
                0,
                10,
                [64, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    A::U64(ring.address(2)?),
                    A::U64(ring.address(3)?),
                    A::U64(ring.address(4)?),
                    A::I64(c0 as i64),
                    A::I32(nb as i32),
                    A::U64(self.status(15)?.qwen_address()),
                ],
            )?;
            self.run(rows, workspace, append, Vec::new())?;
            if cancelled() {
                return Ok(DraftKvOutcome::Cancelled);
            }
        }
        let mapped = ring.mapped()?;
        for (p, runs) in changed.iter_mut().enumerate() {
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                mapped.read_into(HOST_OFFSETS[i] + (first_page + p) * n, &mut runs[i])?;
            }
        }
        drop(mapped);
        for runs in changed {
            pages.push(Rc::new(Page {
                runs: runs.map(Vec::into_boxed_slice),
            }));
        }
        let snapshot = MtpInt8Snapshot(Rc::new(Snapshot {
            origin: ring.origin.clone(),
            pages: Pages::from_vec(pages),
            end,
            checked: std::cell::Cell::new(false),
        }));
        ring.current = Some(snapshot.clone());
        ring.generation = generation;
        Ok(DraftKvOutcome::Completed(CompletedDraftKv {
            snapshot,
            first_materialized: first,
            end,
            generation,
        }))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut first = Ok(());
        for module in &mut self.modules {
            if let Some(m) = module.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(m);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(m.close(), g.finish()),
                        Err(e) => {
                            self.context.poison();
                            std::mem::forget(m);
                            Err(e)
                        }
                    }
                };
                if r.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                first = combine(first, r);
            }
        }
        for b in [&mut self.status, &mut self.tmp] {
            if let Some(b) = b.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                first = combine(first, r);
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        first
    }
}
