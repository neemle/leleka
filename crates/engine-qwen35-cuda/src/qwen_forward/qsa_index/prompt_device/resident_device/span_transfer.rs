//! Moving a resident QSA layer's state: export of a prefix span and tail for the prefix cache, import of a parked
//! prefix, the one-way handoff of the index and mapped K/V owners to the native verifier (and back), and the seal
//! and publication types that make a completed window canonical.

use super::resident_qsa_layer::rehome;
use super::{
    Context, DenseWeightCache, DeviceBuffer, Error, LayerId, ModelBinding, NativeBatchWorkspace, OriginalDeviceBlock,
    OriginalQsaMappedJournal, OriginalQsaResidentAppendTarget, OriginalQsaResidentIndex, ParkedLayerSpan, ParkedPrefix,
    QsaMatrixRole, QsaNativeKind, QsaNativeWeight, QsaResident, QwenSession, Rc, ResidentCompleteDevices,
    ResidentQsaCompleted, ResidentQsaLayer, ResidentQsaOwners, ResidentQsaPrior, ResidentQsaPublication,
    ResidentQsaRow, ResidentQsaSeal, ResidentQsaSelection, Result, SpanExport, TokenLayer, device_error, native_out,
};

impl<'ctx> ResidentQsaLayer<'ctx> {
    /// Bytes of the cells `first..first + tokens` of this layer as a prefix-cache span (host K/V pages and pooled index
    /// rows). `first` and `tokens` are multiples of four and lie below the layer's end.
    pub(in crate::qwen_forward) fn export_span(
        &self,
        first: usize,
        tokens: usize,
        mode: SpanExport,
    ) -> Result<ParkedLayerSpan> {
        // `tokens` is a multiple of four for a grid block; a request-end checkpoint ends anywhere: whole pages cover
        // its cells, and only the complete 4-cell rows of the index image are copied (the checkpoint's tail carries
        // the partial one)
        if !first.is_multiple_of(4) || tokens == 0 || first + tokens > self.current.next_position() as usize {
            return Err(Error::InvalidPosition);
        }
        let kv = self.export_kv(first, tokens, mode)?;
        let index = self.export_index(first, tokens, mode)?;
        Ok(ParkedLayerSpan { first_token: first, tokens, kv, index })
    }
    /// The host K/V pages of the cells `first..first + tokens`: whole pages, up to the one holding the last cell.
    fn export_kv(&self, first: usize, tokens: usize, mode: SpanExport) -> Result<Vec<u8>> {
        let _p = crate::qwen_forward::original_serve_profile::span("prefix.export_kv");
        let (pages, mut kv) = ((first + tokens).div_ceil(4) - first / 4, Vec::new());
        match mode {
            SpanExport::Checked => self.kv.export_pages(first / 4, pages, &mut kv),
            SpanExport::Drained => self.kv.export_pages_fast(first / 4, pages, &mut kv),
        }
        .map_err(device_error)?;
        Ok(kv)
    }
    /// The pooled index rows of the complete 4-cell rows in `first..first + tokens` (none: an empty vector).
    fn export_index(&self, first: usize, tokens: usize, mode: SpanExport) -> Result<Vec<u8>> {
        let (rows, mut index) = ((first + tokens) / 4 - first / 4, Vec::new());
        if rows > 0 {
            let _p = crate::qwen_forward::original_serve_profile::span("prefix.export_index");
            match mode {
                SpanExport::Checked => self.index.export_rows(first / 4, rows, &mut index),
                SpanExport::Drained => self.index.export_rows_fast(first / 4, rows, &mut index),
            }
            .map_err(device_error)?;
        }
        Ok(index)
    }
    /// The tail of the layer's index checkpoint at its current end (what `import` needs besides the spans).
    pub(in crate::qwen_forward) fn export_tail(&self) -> Result<Vec<u8>> {
        self.index.export_tail(&self.current.0.index).map_err(device_error)
    }
    /// Install a parked prefix ending at `end`: write the spans, then re-mint the layer's index checkpoint and mapped
    /// prefix from this layer's own lineage. Both physical halves are attempted; the first failure is returned.
    pub(in crate::qwen_forward) fn import(
        &mut self,
        owners: ResidentQsaOwners<'_, '_, 'ctx>,
        prefix: ParkedPrefix<'_>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaPrior<'ctx>> {
        let ResidentQsaOwners { binding, cache, session } = owners;
        let ParkedPrefix { tail, spans, end } = prefix;
        cache.validate(binding)?;
        let origin = session.target_origin()?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        if !std::ptr::eq(context, self.context) || !self.current.0.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let (index_spans, kv_spans) = span_views(spans);
        let index = {
            let _p = crate::qwen_forward::original_serve_profile::span("prefix.layer_index");
            self.index.import(ws, &index_spans, tail, end).map_err(device_error)
        };
        let kv = {
            let _p = crate::qwen_forward::original_serve_profile::span("prefix.layer_kv");
            self.kv.import_pages(ws, &kv_spans, end).map_err(device_error)
        };
        let (index, kv) = (index?, kv?);
        self.current = rehome(&self.current.0, origin, (index, kv));
        Ok(self.current.clone())
    }
    /// One-way handoff into the native verifier.  It moves the same resident
    /// index and mapped K/V owners used by the prompt executor; it never clones
    /// a checkpoint or recreates state from a final image.  The returned prior
    /// remains the session lineage witness for the exact transferred prefix.
    pub(in crate::qwen_forward) fn check_handoff(&self) -> Result<()> {
        self.index.validate_context(self.context).map_err(device_error)?;
        self.index.validate_checkpoint(&self.current.0.index).map_err(device_error)?;
        self.kv.validate_prefix(&self.current.0.kv).map_err(device_error)?;
        if self.index.next_position() != self.current.0.index.next_position()
            || self.kv.next_position() != self.current.0.kv.next_position()
            || self.index.next_position() != self.kv.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn into_verifier_owners(
        self,
    ) -> Result<(OriginalQsaResidentIndex<'ctx>, OriginalQsaMappedJournal<'ctx>, ResidentQsaPrior<'ctx>)> {
        self.check_handoff()?;
        Ok((self.index, self.kv, self.current))
    }
    /// The reverse of `into_verifier_owners`, after the verifier graphs have all been closed and the journal's
    /// owners recovered: the prompt executor takes the SAME physical index and mapped K/V back at the session's
    /// current lineage `current`. The physical owners are always rolled back to `current` (a no-op copy when the
    /// last window committed; the repair when a window was abandoned mid-flight), so a layer never re-enters
    /// the prompt path at a position the session does not hold.
    pub(in crate::qwen_forward) fn from_verifier_owners(
        owners: ResidentQsaOwners<'_, '_, 'ctx>,
        index: OriginalQsaResidentIndex<'ctx>,
        kv: OriginalQsaMappedJournal<'ctx>,
        current: ResidentQsaPrior<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Self> {
        let ResidentQsaOwners { binding, cache, session } = owners;
        cache.validate(binding)?;
        let origin = session.target_origin()?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        current.validate_for_session(binding, session, current.layer(), origin.next_position())?;
        index.validate_context(context).map_err(device_error)?;
        kv.validate_context(context).map_err(device_error)?;
        let mut layer = Self { context, index, kv, current: current.clone() };
        layer.restore(owners, &current, ws)?;
        Ok(layer)
    }
    pub(in crate::qwen_forward) fn close(self) -> Result<()> {
        let index = self.index.close().map_err(device_error);
        let kv = self.kv.close().map_err(device_error);
        index?;
        kv
    }
}
impl<'ctx> ResidentQsaPublication<'_, 'ctx> {
    pub(in crate::qwen_forward) fn publish_validated(self) -> ResidentQsaPrior<'ctx> {
        self.layer.current = self.seal.next;
        self.layer.current.clone()
    }
}
impl<'ctx> ResidentQsaSeal<'ctx> {
    pub(in crate::qwen_forward) fn next_prior(&self) -> ResidentQsaPrior<'ctx> {
        self.next.clone()
    }
    pub(in crate::qwen_forward) fn previous_matches(&self, prior: &ResidentQsaPrior<'ctx>) -> bool {
        self.previous.same_prior(prior)
    }

    pub(in crate::qwen_forward) fn validate_for(
        &self,
        owners: ResidentQsaOwners<'_, '_, 'ctx>,
        layer: LayerId,
        first: u64,
        accepted: usize,
    ) -> Result<()> {
        let ResidentQsaOwners { binding, cache, session } = owners;
        self.next.0.origin.validate_projection_branch(session)?;
        cache.validate(binding)?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        self.check_identity(binding, (context, entry), (layer, first, accepted))
    }
    fn check_identity(
        &self,
        binding: &ModelBinding,
        (context, entry): (&Context<'_>, &QsaResident),
        (layer, first, accepted): (LayerId, u64, usize),
    ) -> Result<()> {
        if !self.next.0.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.next.0.provider)
            || layer != self.next.layer()
            || first != self.previous.next_position()
            || accepted != self.accepted
            || first.checked_add(accepted as u64) != Some(self.end())
            || self.next.0.index.next_position() != self.next.0.kv.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn end(&self) -> u64 {
        self.next.next_position()
    }
    pub(in crate::qwen_forward) fn accepted(&self) -> usize {
        self.accepted
    }
    pub(in crate::qwen_forward) fn layer(&self) -> LayerId {
        self.next.layer()
    }
}
impl<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>
    ResidentQsaSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>
{
    pub(in crate::qwen_forward) fn abort(self, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<()> {
        self.selected.abort(ws, self.kv, &self.prior.0.kv).map_err(device_error)
    }
    pub(in crate::qwen_forward) fn complete(
        self,
        owners: ResidentQsaOwners<'_, '_, 'ctx>,
        devices: ResidentCompleteDevices<'_, 'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, ResidentQsaCompleted<'index, 'weights, 'ctx>)> {
        let ResidentQsaOwners { binding: model, cache, session } = owners;
        let ResidentCompleteDevices { workspace: ws, stage, attention } = devices;
        let (ctx, out, kind) = self.check_inputs(model, cache, session)?;
        let Self { binding, origin, context, layer, prior, provider, identities, selected, kv } = self;
        let target = OriginalQsaResidentAppendTarget { kv, stage, prior: &prior.0.kv };
        let (block, index, appended) =
            selected.complete(ws, target, attention, QsaNativeWeight { buffer: out, kind }).map_err(device_error)?;
        origin.validate(session)?;
        cache.validate(model)?;
        cache.retained_context(model, ctx)?;
        let done =
            ResidentQsaCompleted { binding, origin, context, layer, prior, provider, identities, index, kv, appended };
        Ok((block, done))
    }
    /// The guards before the device completes: origin, binding, context and weights lineage, and the `Out` matrix.
    fn check_inputs<'c>(
        &self,
        binding: &ModelBinding,
        cache: &'c DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
    ) -> Result<(&'ctx Context<'ctx>, &'c DeviceBuffer<'ctx>, QsaNativeKind)> {
        self.origin.validate(session)?;
        cache.validate(binding)?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        self.check_identity(binding, context, entry)?;
        let (out, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
        Ok((context, out, native_out(kind)?))
    }
    fn check_identity(&self, binding: &ModelBinding, context: &Context<'_>, entry: &QsaResident) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
impl ResidentQsaRow<'_, '_> {
    pub(in crate::qwen_forward) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in crate::qwen_forward) fn end(&self) -> usize {
        self.kv.next_position()
    }
}

type SpanViews<'a> = Vec<(usize, &'a [u8])>;
/// The index and K/V byte views of parked spans, keyed by their first four-cell row.
fn span_views<'a>(spans: &[&'a ParkedLayerSpan]) -> (SpanViews<'a>, SpanViews<'a>) {
    let index = spans.iter().filter(|s| !s.index.is_empty()).map(|s| (s.first_token / 4, &s.index[..])).collect();
    (index, spans.iter().map(|s| (s.first_token / 4, &s.kv[..])).collect())
}
