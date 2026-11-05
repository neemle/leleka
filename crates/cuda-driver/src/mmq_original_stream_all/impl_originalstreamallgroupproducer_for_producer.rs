//! Moved out of the parent module by STRA-338: impl OriginalStreamAllGroupProducer_for_Producer, fn rows_group_span.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalStreamAllGroupProducer<'ctx> for Producer<'_, '_, 'ctx> {
    fn validate(
        &self,
        context: &Context<'ctx>,
        rows: &crate::OriginalPromptRows<'_, '_, 'ctx>,
        layer: u8,
    ) -> Result<()> {
        let p = &*self.layer;
        p.workspace.check()?;
        if !std::ptr::eq(context, p.workspace.context)
            || !std::ptr::eq(context, rows.context())
            || rows.is_failed()
            || layer != self.layer_id
            || rows.rows() as u32 != p.total / 10
            || p.next != 0
            || p.staged != 0
            || p.completed
            || p.formats.is_some()
            || p.arena.is_none()
            || self.experts.len() != p.counts.len()
        {
            return Err(Error::InvalidProjectionShape);
        }
        for index in 0..TMP {
            let (a, n) = p.span(index)?;
            let (b, m) = rows_group_span(rows, index)?;
            if n != m || a.qwen_address() != b.qwen_address() {
                return Err(Error::ContextMismatch);
            }
        }
        if self.formats[0] != self.formats[1]
            || !FORMATS[..5].contains(&self.formats[0])
            || !FORMATS[5..].contains(&self.formats[2])
        {
            return Err(Error::UnsupportedProjection);
        }
        Ok(())
    }
    fn gather(
        &mut self,
        member: &OriginalStreamAllMember<'_, 'ctx>,
        slot: usize,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let p = &mut *self.layer;
        if !std::ptr::eq(member.context(), p.workspace.context)
            || slot != p.staged
            || p.completed
            || p.next + p.staged >= self.experts.len()
            || member.expert() != self.experts[p.next + p.staged]
            || slot >= 16
        {
            return Err(Error::InvalidProjectionShape);
        }
        let gu = self.formats[0].layout(1)?.raw_weight;
        let down = self.formats[2].layout(1)?.raw_weight;
        let amount = gu
            .checked_mul(2)
            .and_then(|n| n.checked_add(down))
            .ok_or(Error::InvalidSize)?;
        let (blob, extent) = member.checked_blob()?;
        if extent < amount {
            return Err(Error::InvalidSize);
        }
        let raw = [
            blob.checked_subspan(extent, 0, gu)?,
            blob.checked_subspan(extent, gu, gu)?,
            blob.checked_subspan(extent, gu * 2, down)?,
        ];
        let wh = p.handle(WG, slot * gu * 2, gu * 2, 16)?;
        let dh = p.handle(WD, slot * down, down, 16)?;
        if wh.overlaps(gu * 2, dh, down) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, h) in raw.iter().enumerate() {
            let n = if i < 2 { gu } else { down };
            h.validate_projection_extent(n, 16)?;
            p.reject_arena_alias(*h, n)?;
            if h.overlaps(n, wh, gu * 2) || h.overlaps(n, dh, down) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let f = p.bank()?.gather.ok_or(Error::ContextPoisoned)?;
        self.transport.enqueue(
            Command::Gather(
                f,
                (amount / 16) as u32,
                ffi::MmqOriginalGatherArguments::new(raw, wh, dh, gu, down),
            ),
            stream,
        )?;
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
pub(super) fn rows_group_span(
    rows: &crate::OriginalPromptRows<'_, '_, '_>,
    index: usize,
) -> Result<(ffi::BufferHandle, usize)> {
    use crate::PrefillPhase as P;
    match index {
        X => rows.common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed),
        ROW_IDS => rows.span(P::Moe, "src_dev"),
        IDENTITY => rows.span(P::Common, "ids_identity"),
        BOUNDS => rows.span(P::Common, "bounds_dev"),
        WG => rows.span(P::Common, "grp_gu"),
        WD => rows.span(P::Common, "grp_d"),
        GU => rows.span(P::Moe, "GU"),
        H => rows.span(P::Moe, "H"),
        HQ => rows.span(P::Moe, "Hq"),
        XQ => rows.span(P::Moe, "Xq"),
        D => rows.span(P::Moe, "Dm"),
        _ => Err(Error::InvalidProjectionShape),
    }
}
