//! Gather and project steps of the stream-all group Producer: validates the prompt rows, formats and member
//! spans, gathers one expert into the group bank and enqueues its projection, refusing aliased buffers.

use super::{
    BOUNDS, Command, Context, D, Error, FORMATS, GU, H, HQ, IDENTITY, OriginalGpuStream,
    OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember, Producer, ROW_IDS, Result,
    TMP, WD, WG, X, XQ, ffi,
};

impl<'ctx> OriginalStreamAllGroupProducer<'ctx> for Producer<'_, '_, 'ctx> {
    fn validate(
        &self,
        context: &Context<'ctx>,
        rows: &crate::OriginalPromptRows<'_, '_, 'ctx>,
        layer: u8,
    ) -> Result<()> {
        let p = &*self.layer;
        p.workspace.check()?;
        if self.rejects_context(context, rows, layer) || self.rejects_state(rows) {
            return Err(Error::InvalidProjectionShape);
        }
        self.check_spans(rows)?;
        self.check_formats()
    }
    fn gather(
        &mut self,
        member: &OriginalStreamAllMember<'_, 'ctx>,
        slot: usize,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        if !self.admits_member(member, slot) {
            return Err(Error::InvalidProjectionShape);
        }
        let sizes = self.gather_sizes()?;
        let raw = Self::gather_raw(member, sizes)?;
        let (wh, dh) = self.gather_targets(slot, sizes)?;
        self.check_gather_aliases(&raw, wh, dh, sizes)?;
        let f = self.layer.bank()?.gather.ok_or(Error::ContextPoisoned)?;
        self.transport.enqueue(
            Command::Gather(
                f,
                (sizes.amount / 16) as u32,
                ffi::MmqOriginalGatherArguments::new(raw, wh, dh, sizes.gu, sizes.down),
            ),
            stream,
        )?;
        let p = &mut *self.layer;
        p.formats = Some(self.formats);
        p.staged += 1;
        Ok(())
    }
    fn project(
        &mut self,
        group: &OriginalStreamAllGatheredGroup<'_>,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let p = &mut *self.layer;
        if group.first() != p.next
            || group.experts() != &self.experts[p.next..p.next + p.staged]
            || p.staged == 0
            || p.staged != (p.counts.len() - p.next).min(16)
        {
            return Err(Error::InvalidProjectionShape);
        }
        p.enqueue_global_group(&mut self.transport, stream, self.formats)?;
        p.next += p.staged;
        p.staged = 0;
        p.formats = None;
        Ok(())
    }
}
/// Byte sizes of one gathered expert: gate and up (`gu` each), down, and the total copied.
#[derive(Clone, Copy)]
struct GatherSizes {
    gu: usize,
    down: usize,
    amount: usize,
}
impl<'ctx> Producer<'_, '_, 'ctx> {
    fn rejects_context(
        &self,
        context: &Context<'ctx>,
        rows: &crate::OriginalPromptRows<'_, '_, 'ctx>,
        layer: u8,
    ) -> bool {
        let p = &*self.layer;
        !std::ptr::eq(context, p.workspace.context)
            || !std::ptr::eq(context, rows.context())
            || rows.is_failed()
            || layer != self.layer_id
    }
    fn rejects_state(&self, rows: &crate::OriginalPromptRows<'_, '_, 'ctx>) -> bool {
        let p = &*self.layer;
        rows.rows() as u32 != p.total / crate::mmq::resident::original_group::GroupWidths::active().used()
            || p.next != 0
            || p.staged != 0
            || p.completed
            || p.formats.is_some()
            || p.arena.is_none()
            || self.experts.len() != p.counts.len()
    }
    fn check_spans(&self, rows: &crate::OriginalPromptRows<'_, '_, 'ctx>) -> Result<()> {
        let p = &*self.layer;
        for index in 0..TMP {
            let (a, n) = p.span(index)?;
            let (b, m) = rows_group_span(rows, index)?;
            if n != m || a.qwen_address() != b.qwen_address() {
                return Err(Error::ContextMismatch);
            }
        }
        Ok(())
    }
    fn check_formats(&self) -> Result<()> {
        if self.formats[0] != self.formats[1]
            || self.formats[0].is_down()
            || !self.formats[2].is_down()
        {
            return Err(Error::UnsupportedProjection);
        }
        Ok(())
    }
    fn admits_member(&self, member: &OriginalStreamAllMember<'_, 'ctx>, slot: usize) -> bool {
        let p = &*self.layer;
        std::ptr::eq(member.context(), p.workspace.context)
            && slot == p.staged
            && !p.completed
            && p.next + p.staged < self.experts.len()
            && member.expert() == self.experts[p.next + p.staged]
            && slot < 16
    }
    fn gather_sizes(&self) -> Result<GatherSizes> {
        let gu = self.formats[0].layout(1)?.raw_weight;
        let down = self.formats[2].layout(1)?.raw_weight;
        let amount = gu.checked_mul(2).and_then(|n| n.checked_add(down)).ok_or(Error::InvalidSize)?;
        Ok(GatherSizes { gu, down, amount })
    }
    fn gather_raw(member: &OriginalStreamAllMember<'_, 'ctx>, sizes: GatherSizes) -> Result<[ffi::BufferHandle; 3]> {
        let GatherSizes { gu, down, amount } = sizes;
        let (blob, extent) = member.checked_blob()?;
        if extent < amount {
            return Err(Error::InvalidSize);
        }
        Ok([
            blob.checked_subspan(extent, 0, gu)?,
            blob.checked_subspan(extent, gu, gu)?,
            blob.checked_subspan(extent, gu * 2, down)?,
        ])
    }
    fn gather_targets(&self, slot: usize, sizes: GatherSizes) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let GatherSizes { gu, down, .. } = sizes;
        let p = &*self.layer;
        let wh = p.handle(WG, slot * gu * 2, gu * 2, 16)?;
        let dh = p.handle(WD, slot * down, down, 16)?;
        if wh.overlaps(gu * 2, dh, down) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((wh, dh))
    }
    fn check_gather_aliases(
        &self,
        raw: &[ffi::BufferHandle; 3],
        wh: ffi::BufferHandle,
        dh: ffi::BufferHandle,
        sizes: GatherSizes,
    ) -> Result<()> {
        let GatherSizes { gu, down, .. } = sizes;
        let p = &*self.layer;
        for (i, h) in raw.iter().enumerate() {
            let n = if i < 2 { gu } else { down };
            h.validate_projection_extent(n, 16)?;
            p.reject_arena_alias(*h, n)?;
            if h.overlaps(n, wh, gu * 2) || h.overlaps(n, dh, down) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
}
pub(super) fn rows_group_span(
    rows: &crate::OriginalPromptRows<'_, '_, '_>,
    index: usize,
) -> Result<(ffi::BufferHandle, usize)> {
    match index {
        X => rows.common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed),
        ROW_IDS | GU | H | HQ | XQ | D => moe_group_span(rows, index),
        _ => common_group_span(rows, index),
    }
}
fn moe_group_span(rows: &crate::OriginalPromptRows<'_, '_, '_>, index: usize) -> Result<(ffi::BufferHandle, usize)> {
    use crate::PrefillPhase as P;
    match index {
        ROW_IDS => rows.span(P::Moe, "src_dev"),
        GU => rows.span(P::Moe, "GU"),
        H => rows.span(P::Moe, "H"),
        HQ => rows.span(P::Moe, "Hq"),
        XQ => rows.span(P::Moe, "Xq"),
        D => rows.span(P::Moe, "Dm"),
        _ => Err(Error::InvalidProjectionShape),
    }
}
fn common_group_span(rows: &crate::OriginalPromptRows<'_, '_, '_>, index: usize) -> Result<(ffi::BufferHandle, usize)> {
    use crate::PrefillPhase as P;
    match index {
        IDENTITY => rows.span(P::Common, "ids_identity"),
        BOUNDS => rows.span(P::Common, "bounds_dev"),
        WG => rows.span(P::Common, "grp_gu"),
        WD => rows.span(P::Common, "grp_d"),
        _ => Err(Error::InvalidProjectionShape),
    }
}
