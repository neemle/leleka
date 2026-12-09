//! Journal captures of the verify window: the ladder diagnostic, PLE history snapshots, and the finite scan over the
//! head logits (post-drain or as graph nodes); also the verify resource bundle and the journal accessors.

use super::{
    Arg, Command, Context, DeviceBuffer, Error, OriginalCapture, OriginalGraphResources, OriginalVerifyBank,
    OriginalVerifyGdnJournal, OriginalVerifyGeometry, OriginalVerifyGraphResources, OriginalVerifyResources, Rc,
    Result, admit, combine, command, finite_verdict, handle, poison, resources, transport, zero,
};

impl<'ctx> OriginalVerifyGdnJournal<'ctx> {
    /// Retain the actual PLE history after each chronological row, before its
    /// subsequent overwrite. Only the actual producer's capture calls this.
    /// Bring-up diagnostic (LELEKA_TRACE_LADDER): copy rows `[begin,end)` of the residual R into frame `frame` of the
    /// `dbg_ladder` region (frame = 2*layer + half). A no-op when the region was not laid out.
    pub fn capture_ladder(
        &self,
        capture: &mut OriginalCapture<'_, 'ctx>,
        frame: usize,
        begin: usize,
        end: usize,
    ) -> Result<()> {
        if self.physical.layout.span("dbg_ladder").is_err() {
            return Ok(());
        }
        let g = self.physical.layout.geometry;
        let row = g.hc * g.n;
        if frame >= 96 || end > g.max_t || begin >= end {
            return Err(Error::InvalidQwenShape);
        }
        let mut commands = Vec::new();
        for t in begin..end {
            commands.push(command(
                "verify_copy_from_mapped_kernel",
                [64, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::Address(self.physical.span("dbg_ladder", (frame * g.max_t + t) * row * 4, row * 4)?),
                    Arg::Address(self.physical.span("R", t * row * 4, row * 4)?),
                    Arg::I64((row / 4) as i64),
                ],
            )?);
        }
        self.submit(capture, commands)
    }
    pub fn capture_ple_snapshot(&self, capture: &mut OriginalCapture<'_, 'ctx>, row: usize) -> Result<()> {
        let g = self.physical.layout.geometry;
        if row >= g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let history = self.ple.as_ref().ok_or(Error::InvalidQwenShape)?;
        let words = g.ple_history_words();
        let src = admit(self.physical.context, history, words * 4)?;
        self.submit(
            capture,
            vec![command(
                "verify_copy_from_mapped_kernel",
                [64, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::Address(self.physical.span("hist_snap", row * words * 4, words * 4)?),
                    Arg::Address(src),
                    Arg::I64((words / 4) as i64),
                ],
            )?],
        )
    }
    /// Post-drain integer exponent scan over the ACTUAL whole head output. This
    /// is an integration finite gate, never an id-as-finite certificate. The four
    /// byte status reuses retired hit_count scratch; no active kernel can alias it.
    pub(crate) fn validate_completed_logits(
        &self,
        stream: &mut crate::OriginalGpuStream<'ctx>,
        logits: &DeviceBuffer<'ctx>,
        rows: usize,
    ) -> Result<()> {
        let _span_validate = crate::host_profile::span("head.validate_logits");
        self.validate_context(self.physical.context)?;
        stream.validate_context(self.physical.context)?;
        let (commands, status) = self.logits_scan_commands(logits, rows)?;
        self.run_logits_scan(stream, commands)?;
        self.check_scan_status(status)
    }
    /// The clear and scan commands over the whole head output, and the four byte status they write.
    fn logits_scan_commands(
        &self,
        logits: &DeviceBuffer<'ctx>,
        rows: usize,
    ) -> Result<(Vec<Command>, crate::ffi::BufferHandle)> {
        let (operands, status) = self.logits_scan_operands(logits, rows)?;
        Ok((finite_verdict::scan_commands(operands)?, status))
    }
    /// The admitted logits, their word count and the status word (retired `hit_count` scratch) of the finite scan.
    fn logits_scan_operands(
        &self,
        logits: &DeviceBuffer<'ctx>,
        rows: usize,
    ) -> Result<(finite_verdict::ScanOperands, crate::ffi::BufferHandle)> {
        let g = self.physical.layout.geometry;
        if !(1..=g.max_t).contains(&rows) {
            return Err(Error::InvalidQwenShape);
        }
        let words = rows.checked_mul(g.vocabulary).ok_or(Error::InvalidSize)?;
        let src = admit(self.physical.context, logits, words.checked_mul(4).ok_or(Error::InvalidSize)?)?;
        self.check_logits_unaliased(logits)?;
        let status = self.span("hit_count", 0, 4)?;
        let operands = finite_verdict::ScanOperands { logits: src, words: words as u64, status: status.qwen_address() };
        Ok((operands, status))
    }
    /// `LELEKA_SM120_ACCEPT_ON_DEVICE`: record the same scan as the last nodes of the window graph, followed by the
    /// store of its status into the host-mapped verdict word `verdict` (a device address of the head rows' mapped
    /// block). The graph then carries the verdict; `validate_completed_logits` is not called for it.
    pub(crate) fn capture_finite_verdict(
        &self,
        capture: &mut OriginalCapture<'_, 'ctx>,
        logits: &DeviceBuffer<'ctx>,
        (rows, verdict): (usize, u64),
    ) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let (operands, _status) = self.logits_scan_operands(logits, rows)?;
        self.submit(capture, finite_verdict::tail_commands(operands, verdict)?)
    }
    /// The head output does not overlap the verifier arena.
    fn check_logits_unaliased(&self, logits: &DeviceBuffer<'ctx>) -> Result<()> {
        let arena = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        if handle(logits)?.overlaps(logits.len(), handle(arena)?, arena.len()) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    /// Admits and launches the scan on `stream` and drains it; a failed drain poisons the context and retains the
    /// commands.
    fn run_logits_scan(&self, stream: &mut crate::OriginalGpuStream<'ctx>, mut commands: Vec<Command>) -> Result<()> {
        let module = self.physical.module.as_ref().ok_or(Error::ContextPoisoned)?;
        for c in &commands {
            module.admit(c)?;
        }
        let span_vs = crate::host_profile::span("head.validate_stream");
        let launched = stream.with_enqueue(|h| {
            for c in &mut commands {
                module.launch(h, c)?;
            }
            Ok(())
        });
        let sync = stream.synchronize();
        drop(span_vs);
        if sync.is_err() {
            self.physical.failed.set(true);
            poison(self.physical.context);
            std::mem::forget(commands);
        }
        combine(launched, sync)
    }
    /// Reads the status word back; any nonzero value is a non-finite logit.
    fn check_scan_status(&self, status: crate::ffi::BufferHandle) -> Result<()> {
        let span_vc = crate::host_profile::span("head.validate_ctx_copy");
        let mut bytes = zero(4)?;
        let guard = self.physical.context.enter()?;
        let copy = self.physical.context.driver.api.copy_to(status, &mut bytes);
        let sync = self.physical.context.driver.api.synchronize();
        let pop = guard.finish();
        drop(span_vc);
        if copy.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            self.physical.failed.set(true);
            poison(self.physical.context);
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop);
        }
        combine(combine(copy, sync), pop)?;
        if u32::from_le_bytes(bytes[..4].try_into().map_err(|_| Error::InvalidSize)?) != 0 {
            return Err(Error::NonFiniteMmqOutput("Original Verifier full logits"));
        }
        Ok(())
    }
    /// Actual original PLE history image; selected accepted row, never final-image
    /// metadata relabel. Borrowed destination must survive the graph aggregate.
    pub fn capture_ple_commit(&self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        let history = self.ple.as_ref().ok_or(Error::InvalidQwenShape)?;
        let words = self.physical.layout.geometry.ple_history_words();
        let bytes = words * 4;
        let dst = admit(self.physical.context, history, bytes)?;
        let arena = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        if handle(history)?.overlaps(bytes, handle(arena)?, arena.len()) {
            return Err(Error::OutputAliasesInput);
        }
        self.submit(
            capture,
            vec![command(
                "verify_copy_indexed_kernel",
                [64, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::Address(dst),
                    Arg::Address(self.physical.span("hist_snap", 0, self.physical.layout.geometry.max_t * bytes)?),
                    Arg::I64(words as i64),
                    Arg::Address(self.physical.span("commit", 4, 4)?),
                    Arg::I64(words as i64),
                ],
            )?],
        )
    }
    /// Closed driver sibling producers resolve physical slices through the actual
    /// bank owner, not by constructing false whole DeviceBuffers around aliases.
    pub(crate) fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<crate::ffi::BufferHandle> {
        let s = self.physical.layout.span(name)?;
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|e| e > s.bytes) {
            return Err(Error::InvalidSize);
        }
        let b = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        handle(b)?.checked_subspan(b.len(), s.offset + offset, bytes)
    }
}
impl<'ctx> OriginalVerifyResources<'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        journal: OriginalVerifyGdnJournal<'ctx>,
        qsa: Rc<crate::OriginalVerifyQsaJournal<'ctx>>,
        head: crate::OriginalNativeHeadRows<'ctx>,
    ) -> Result<Self> {
        journal.validate_context(context)?;
        qsa.validate_context(context)?;
        head.validate_context(context)?;
        Ok(Self { context, journal, qsa, head })
    }
}
impl resources::Sealed for OriginalVerifyResources<'_> {}
impl OriginalGraphResources for OriginalVerifyResources<'_> {
    fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::ContextMismatch);
        }
        self.journal.validate_context(context)?;
        self.qsa.validate_context(context)?;
        self.head.validate_context(context)
    }
}
impl<'ctx> OriginalVerifyGraphResources<'ctx> for OriginalVerifyResources<'ctx> {
    fn verifier_qsa(&self) -> &crate::OriginalVerifyQsaJournal<'ctx> {
        self.qsa.as_ref()
    }
    fn verifier_journal(&self) -> &OriginalVerifyGdnJournal<'ctx> {
        &self.journal
    }
}
impl<'ctx> crate::OriginalNativeHeadGraphResources<'ctx> for OriginalVerifyResources<'ctx> {
    fn native_head_rows(&self) -> Result<&crate::OriginalNativeHeadRows<'ctx>> {
        Ok(&self.head)
    }
    fn native_head_rows_mut(&mut self) -> Result<&mut crate::OriginalNativeHeadRows<'ctx>> {
        Ok(&mut self.head)
    }
}

impl OriginalVerifyGdnJournal<'_> {
    pub(crate) fn has_ple(&self) -> bool {
        self.ple.is_some()
    }
    pub(crate) fn ple_history_address(&self) -> Result<Option<u64>> {
        self.ple.as_ref().map(|b| Ok(handle(b)?.qwen_address())).transpose()
    }
    pub(crate) fn canonical_identity(&self) -> usize {
        Rc::as_ptr(&self.canonical) as usize
    }
    pub(crate) fn geometry(&self) -> OriginalVerifyGeometry {
        self.physical.layout.geometry
    }
    pub fn validate_bank(&self, bank: &OriginalVerifyBank<'_>) -> Result<()> {
        if !Rc::ptr_eq(&self.physical, &bank.physical) {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_context(self.physical.context)
    }
}
