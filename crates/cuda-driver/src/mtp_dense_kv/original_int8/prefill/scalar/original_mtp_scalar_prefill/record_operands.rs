//! Operands of `OriginalMtpScalarPrefill::record_impl` (STRA-338): the call, the staged weights and the addresses of
//! one group of rows.

use super::{
    BufferHandle, MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, OriginalMtpEmbedding,
    OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, OriginalPromptRows, Page, Rc,
    Result, ScalarCommand, physical_layout::POS_ROW_BYTES,
};

/// What the caller of `record_impl` supplies besides the buffers.
pub(in super::super) struct ScalarCall<'a> {
    pub(in super::super) prior: &'a MtpInt8Snapshot,
    pub(in super::super) tokens: &'a [i32],
    pub(in super::super) cell0: usize,
    pub(in super::super) first_needed: usize,
    pub(in super::super) policy: &'a OriginalMtpScalarPolicy,
}

/// The weights, embedding table and prompt residual after the alias admission.
pub(in super::super) struct ScalarStaged {
    pub(in super::super) wh: [BufferHandle; 11],
    pub(in super::super) eh: BufferHandle,
    pub(in super::super) rh: BufferHandle,
    pub(in super::super) rbytes: usize,
}

/// The scratch addresses of one group of `t` rows.
#[derive(Clone, Copy)]
pub(in super::super) struct GroupIo {
    pub(in super::super) rin: u64,
    pub(in super::super) emb: u64,
    pub(in super::super) en: u64,
    pub(in super::super) e2: u64,
    pub(in super::super) hn: u64,
    pub(in super::super) h2: u64,
    pub(in super::super) r: u64,
    pub(in super::super) mixed: u64,
    pub(in super::super) tok: u64,
    pub(in super::super) step: u64,
    pub(in super::super) pos: u64,
}

/// Everything the capture of one group reads.
pub(in super::super) struct Cap<'a, 'ctx> {
    pub(in super::super) io: GroupIo,
    pub(in super::super) wh: &'a [BufferHandle; 11],
    pub(in super::super) eh: BufferHandle,
    pub(in super::super) t: usize,
    pub(in super::super) policy: &'a OriginalMtpScalarPolicy,
    pub(in super::super) ring: &'a MtpOriginalInt8<'ctx>,
    pub(in super::super) embedding: &'a OriginalMtpEmbedding<'a, 'ctx>,
}

/// The staged weights, the retained weights and the embedding table every group of a prompt is recorded from.
#[derive(Clone, Copy)]
pub(in super::super) struct ScalarOperands<'a, 'ctx> {
    pub(in super::super) staged: &'a ScalarStaged,
    pub(in super::super) retained: &'a Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    pub(in super::super) embedding: &'a OriginalMtpEmbedding<'a, 'ctx>,
}

/// Everything the groups of one prompt read: the call, the operands and the handle of the staged prompt records.
#[derive(Clone, Copy)]
pub(in super::super) struct ScalarGroupSources<'a, 'ctx> {
    pub(in super::super) call: &'a ScalarCall<'a>,
    pub(in super::super) operands: ScalarOperands<'a, 'ctx>,
    pub(in super::super) records: BufferHandle,
}

/// Where one group of up to `max_t` prompt rows lies: its index, its first row and its row count.
#[derive(Clone, Copy)]
pub(in super::super) struct GroupSpan {
    pub(in super::super) index: usize,
    pub(in super::super) first_row: usize,
    pub(in super::super) row_count: usize,
}

/// The prompt pages prepared before the groups ran and the cell range they publish once the stream is drained.
pub(in super::super) struct PagePublication {
    pub(in super::super) pages: Vec<Rc<Page>>,
    pub(in super::super) changed: Vec<[Vec<u8>; 4]>,
    pub(in super::super) first_page: usize,
    pub(in super::super) first: usize,
    pub(in super::super) end: usize,
    pub(in super::super) generation: u64,
}

/// The owners a buffer supplied from outside must not alias: the prompt rows, the batch workspace and the draft ring.
#[derive(Clone, Copy)]
pub(in super::super) struct ExternalOwners<'a, 'arena, 'loan, 'ctx> {
    pub(in super::super) rows: &'a OriginalPromptRows<'arena, 'loan, 'ctx>,
    pub(in super::super) workspace: &'a NativeBatchWorkspace<'ctx>,
    pub(in super::super) ring: &'a MtpOriginalInt8<'ctx>,
}

/// The rows of one GR launch: their count, the eleven weight handles and the address of the normalised input.
#[derive(Clone, Copy)]
pub(in super::super) struct GrRows<'a> {
    pub(in super::super) row_count: usize,
    pub(in super::super) weights: &'a [BufferHandle; 11],
    pub(in super::super) normalised: u64,
}

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    /// The addresses of several scratch slots, resolved in the order given.
    pub(in super::super) fn addresses<const N: usize>(&self, specs: [(usize, usize); N]) -> Result<[u64; N]> {
        let mut out = [0; N];
        for (k, (i, n)) in specs.into_iter().enumerate() {
            out[k] = self.address(i, n)?;
        }
        Ok(out)
    }
    pub(in super::super) fn group_io(&self, t: usize) -> Result<GroupIo> {
        let (n4, hw4) = (4 * self.shape.n, 4 * self.shape.hc_width());
        let [rin, emb, en, e2, hn, h2, r, mixed, tok, step, pos] = self.addresses([
            (0, t * hw4),
            (2, t * n4),
            (3, t * n4),
            (4, t * n4),
            (5, t * hw4),
            (6, t * hw4),
            (1, t * hw4),
            (11, t * n4),
            (12, t * 4),
            (13, t * 16),
            (14, t * POS_ROW_BYTES),
        ])?;
        Ok(GroupIo { rin, emb, en, e2, hn, h2, r, mixed, tok, step, pos })
    }
    /// The four copies that stage the token, step and position records and the residual into the group's scratch.
    pub(in super::super) fn group_copies(
        &self,
        io: &GroupIo,
        rec_h: BufferHandle,
        residual: (BufferHandle, usize),
        at: (usize, usize, usize),
    ) -> Result<[ScalarCommand; 4]> {
        let (n, c, t) = at;
        let rec = rec_h.qwen_address();
        let row = 4 * self.shape.hc_width();
        let rin = residual.0.checked_subspan(residual.1, c * row, t * row)?.qwen_address();
        let pos_words = POS_ROW_BYTES / 4;
        Ok([
            (io.tok, rec + (c * 4) as u64, t * 4),
            (io.step, rec + ((n + c * 4) * 4) as u64, t * 16),
            (io.pos, rec + ((n * 5 + c * pos_words) * 4) as u64, t * POS_ROW_BYTES),
            (io.rin, rin, t * row),
        ]
        .map(|(dst, src, bytes)| ScalarCommand::Copy { dst, src, bytes }))
    }
}
