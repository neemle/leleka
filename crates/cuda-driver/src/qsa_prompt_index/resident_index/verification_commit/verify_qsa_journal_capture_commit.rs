//! Capture of the QSA index appends of a verifier window (row by row, or fused over all layers for the commit)
//! and the host-side publish of mapped K/V prefixes from the append receipts.

use super::original_verify_qsa_journal::{check_armed_window, image_addresses};
use super::{
    Arg, Command, Error, NativeBatchWorkspace, OriginalCapture, OriginalQsaMappedAppend, OriginalQsaMappedJournal,
    OriginalQsaResidentIndex, OriginalVerifyBank, OriginalVerifyGdnJournal, OriginalVerifyQsaJournal,
    POSITION_ROW_BYTES, Result, whole,
};

/// QSA layers of the sealed `draft_commit_qsa.ptx` (`QSA_LAYERS` of `draft_commit_qsa.cu`): the shape of Flash-Next.
const FUSED_COMMIT_LAYERS: usize = leleka_model_profile::FLASH_NEXT.geometry.dims().qsa_layers();

impl<'ctx> OriginalVerifyQsaJournal<'ctx> {
    /// EXACT Original commit: restore prewindow tail, append all maxT raw rows
    /// using accepted positions or -1. No batched-prompt rounding substitution.
    pub fn capture_commit_layer(
        &self,
        journal: &OriginalVerifyGdnJournal<'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
    ) -> Result<()> {
        self.validate_context(journal.context())?;
        if layer >= self.layers() {
            return Err(Error::InvalidQwenShape);
        }
        let i = self.index(layer)?;
        let t = journal.geometry().max_t;
        journal.submit(
            capture,
            vec![Command::new(
                "verify_copy_from_mapped_kernel",
                [1, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    Arg::Address(i.h(1, 0, 1536)?.qwen_address()),
                    Arg::Address(journal.address("tail_snap", layer * 1536, 1536)?),
                    Arg::I64(96),
                ],
            )?],
        )?;
        drop(i);
        self.capture_append(journal, capture, LayerRows { layer, rows: 0..t }, true)
    }
    /// draft-round (`LELEKA_DRAFT_FUSED_COMMIT=on`): every layer's `capture_commit_layer` (tail restore + all
    /// `max_t` row appends) in ONE launch (`draft_commit_qsa_layers`, one block per layer, rows in order). Only the
    /// analytic RoPE variant (`verify_qsa_append_analytic`) is fused: with retained angle tables it returns `Ok(false)`
    /// and records nothing. So does a model whose QSA layer count is not the one the sealed kernel was compiled for.
    pub(crate) fn capture_commit_fused(
        &self,
        journal: &OriginalVerifyGdnJournal<'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
    ) -> Result<bool> {
        self.validate_context(journal.context())?;
        if !self.fused_commit_applies() {
            return Ok(false);
        }
        let t = journal.geometry().max_t;
        if t == 0 || t > 8 {
            return Err(Error::InvalidQwenShape);
        }
        let layers = self.fused_layers()?;
        let io = fused_io(journal, t, self.layers())?;
        let words = self.fused_words(&layers, io, (t, journal.geometry().max_cells))?;
        journal.submit_launches(
            capture,
            vec![crate::original_verify::kernels::Launch::new(
                &crate::original_verify::draft::DRAFT_COMMIT_QSA,
                crate::original_verify::draft::E_QSA,
                crate::original_verify::kernels::LaunchExtent::new([self.layers() as u32, 1, 1], [128, 4, 1], 0),
                vec![crate::original_verify::kernels::A::Words(words)],
            )?],
        )?;
        Ok(true)
    }
    /// Whether the sealed fused commit kernel fits this journal: the analytic RoPE variant, the compiled layer count.
    fn fused_commit_applies(&self) -> bool {
        self.rope.angles.is_none() && self.layers() == FUSED_COMMIT_LAYERS
    }
    /// Per layer: the tail, `dead`, pooled-key and block-position addresses of its index image, and its norm weight.
    fn fused_layers(&self) -> Result<[Vec<u64>; 5]> {
        let mut layers: [Vec<u64>; 5] = std::array::from_fn(|_| Vec::with_capacity(self.layers()));
        for layer in 0..self.layers() {
            let i = self.index(layer)?;
            let [tail, dead, pooled, block_pos] = image_addresses(&i)?;
            let gamma = whole(self.context, &self.gamma[layer], 512)?;
            for (table, address) in layers.iter_mut().zip([tail, dead, pooled, block_pos, gamma]) {
                table.push(address);
            }
        }
        Ok(layers)
    }
    /// The launch words: the layer tables, the journal addresses, the positions, the sizes and the packed RoPE
    /// constants.
    fn fused_words(&self, layers: &[Vec<u64>; 5], io: [u64; 3], (t, max_cells): (usize, usize)) -> Result<Vec<u64>> {
        let r = &self.rope;
        let positions = self.positions_address()?;
        let pack = |a: f32, b: f32| (a.to_bits() as u64) | ((b.to_bits() as u64) << 32);
        let mut words: Vec<u64> = Vec::with_capacity(5 * self.layers() + 7 + 4);
        for v in layers {
            words.extend_from_slice(v)
        }
        words.extend_from_slice(&[io[0], io[1], io[2], positions, t as u64, max_cells as u64, 0]);
        words.extend_from_slice(&[
            pack(1e-6, r.theta_scale),
            pack(r.freq_scale, r.corr_low),
            pack(r.corr_high, r.ext_factor),
            pack(r.magnitude, 0.0),
        ]);
        Ok(words)
    }
    /// The device address of the retained positions table, or 0 without one.
    fn positions_address(&self) -> Result<u64> {
        Ok(self
            .rope
            .positions
            .as_ref()
            .map(|b| whole(self.context, b, self.context.serving_geometry().cells() * POSITION_ROW_BYTES))
            .transpose()?
            .unwrap_or(0))
    }
    /// Original provisional index append, row by row on the SAME captured stream.
    /// Caller records the tail snapshot before the first group's append.
    pub fn capture_append_rows(
        &self,
        journal: &OriginalVerifyGdnJournal<'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<()> {
        self.capture_append(journal, capture, LayerRows { layer, rows }, false)
    }
    /// Records the row appends of `target` (`commit`: the steps come from the accepted-position words).
    pub(super) fn capture_append(
        &self,
        journal: &OriginalVerifyGdnJournal<'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
        target: LayerRows,
        commit: bool,
    ) -> Result<()> {
        let LayerRows { layer, rows: std::ops::Range { start: begin, end } } = target;
        self.validate_context(journal.context())?;
        let t = journal.geometry().max_t;
        if layer >= self.layers() || begin >= end || end > t {
            return Err(Error::InvalidQwenShape);
        }
        let i = self.index(layer)?;
        let gamma = whole(self.context, &self.gamma[layer], 512)?;
        let commands = self.append_commands(journal, &i, (layer * t, begin..end), (commit, gamma))?;
        journal.submit_qsa(capture, commands)
    }
    /// One append command per row of the layer.
    fn append_commands(
        &self,
        journal: &OriginalVerifyGdnJournal<'ctx>,
        i: &OriginalQsaResidentIndex<'ctx>,
        (layer_rows, rows): (usize, std::ops::Range<usize>),
        (commit, gamma): (bool, u64),
    ) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(rows.len()).map_err(|_| Error::HostAllocation)?;
        let plan = self.append_plan(gamma, commit)?;
        for row in rows {
            commands.push(self.append_command(&plan, journal, i, (layer_rows + row, row))?);
        }
        Ok(commands)
    }
    /// The kernel variant (analytic or table RoPE) and the fixed addresses of every row append of a layer.
    fn append_plan(&self, gamma: u64, is_commit: bool) -> Result<AppendPlan> {
        let (name, cos, sin, max_pos) = match &self.rope.angles {
            Some((c, s, n)) => (
                "verify_qsa_append_table",
                whole(self.context, c, *n * 128)?,
                whole(self.context, s, *n * 128)?,
                *n as i32,
            ),
            None => ("verify_qsa_append_analytic", 0, 0, 0),
        };
        let positions = self.positions_address()?;
        Ok(AppendPlan { name, gamma, positions, cos, sin, max_pos, is_commit })
    }
    fn append_command(
        &self,
        plan: &AppendPlan,
        journal: &OriginalVerifyGdnJournal<'ctx>,
        i: &OriginalQsaResidentIndex<'ctx>,
        (raw_row, row): (usize, usize),
    ) -> Result<Command> {
        let raw = journal.address("idx_raw_L", raw_row * 512, 512)?;
        let step = if plan.is_commit {
            journal.address("commit", (2 + row) * 4, 4)?
        } else {
            journal.address("step", row * 16, 4)?
        };
        let [tail, dead, pooled, block_pos] = image_addresses(i)?;
        let addresses = AppendAddresses { raw, step, tail, dead, pooled, block_pos };
        let max_cells = journal.geometry().max_cells as i32;
        Command::new(plan.name, [1, 1, 1], [256, 1, 1], 0, self.append_args(plan, &addresses, max_cells))
    }
    fn append_args(&self, plan: &AppendPlan, a: &AppendAddresses, max_cells: i32) -> Vec<Arg> {
        let r = &self.rope;
        vec![
            Arg::Address(a.raw),
            Arg::Address(a.step),
            Arg::I32(0),
            Arg::Address(plan.gamma),
            Arg::F32(1e-6),
            Arg::Address(a.tail),
            Arg::Address(a.dead),
            Arg::Address(a.pooled),
            Arg::Address(a.block_pos),
            Arg::I32(max_cells),
            Arg::F32(r.theta_scale),
            Arg::F32(r.freq_scale),
            Arg::F32(r.corr_low),
            Arg::F32(r.corr_high),
            Arg::F32(r.ext_factor),
            Arg::F32(r.magnitude),
            Arg::Address(plan.positions),
            Arg::Address(plan.cos),
            Arg::Address(plan.sin),
            Arg::I32(plan.max_pos),
        ]
    }
    /// Publish the K/V half of a verifier window only from the append receipts
    /// produced by the full resident QSA sequence.  This is deliberately a
    /// separate, consuming phase: an indexer graph cannot advance K/V coverage.
    pub(crate) fn commit_mapped_prefixes(
        &self,
        bank: &OriginalVerifyBank<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        appended: Vec<OriginalQsaMappedAppend>,
    ) -> Result<()> {
        self.validate_context(self.context)?;
        workspace.validate_context(self.context)?;
        let keep = self.check_appended(bank, &appended)?;
        for (layer, a) in appended.into_iter().enumerate() {
            let result = self.kv_mut(layer)?.accept_prefix(workspace, &a, keep);
            if let Err(e) = result {
                self.failed.set(true);
                return Err(e);
            }
        }
        Ok(())
    }
    /// The append receipts must be those of the armed window, and each journal must accept its final prefix. Returns
    /// the number of rows to keep.
    fn check_appended(
        &self,
        bank: &OriginalVerifyBank<'ctx>,
        appended: &[OriginalQsaMappedAppend],
    ) -> Result<usize> {
        let live = self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let staged = bank.staged_window()?;
        let keep = bank.staged_keep()?;
        check_armed_window(&live, staged, keep)?;
        if appended.len() != self.layers() {
            return Err(Error::InvalidQwenShape);
        }
        for (layer, a) in appended.iter().enumerate() {
            Self::check_receipt(&*self.kv(layer)?, a, (staged.1, staged.2))?;
        }
        Ok(keep)
    }
    /// A receipt covers exactly the staged window, and its journal accepts the final prefix.
    fn check_receipt(
        m: &OriginalQsaMappedJournal<'ctx>,
        a: &OriginalQsaMappedAppend,
        (position, rows): (usize, usize),
    ) -> Result<()> {
        if a.first_position() != position
            || a.rows() != rows
            || a.final_prefix().next_position() != position.checked_add(rows).ok_or(Error::InvalidSize)?
        {
            return Err(Error::InvalidQwenShape);
        }
        m.validate_prefix(a.final_prefix())
    }
}
/// The journal addresses of the fused commit: the raw index rows, the tail snapshots and the commit table. Their
/// layer and row strides are affine, so the far ends are checked against the first.
fn fused_io(journal: &OriginalVerifyGdnJournal<'_>, t: usize, layers: usize) -> Result<[u64; 3]> {
    let raw = journal.address("idx_raw_L", 0, 512)?;
    let snap = journal.address("tail_snap", 0, 1536)?;
    let commit = journal.address("commit", 0, (t + 2) * 4)?;
    let last_row = ((layers - 1) * t + t - 1) * 512;
    let last_snap = (layers - 1) * 1536;
    if journal.address("idx_raw_L", last_row, 512)? != raw + last_row as u64
        || journal.address("tail_snap", last_snap, 1536)? != snap + last_snap as u64
        || journal.address("commit", (2 + t - 1) * 4, 4)? != commit + ((2 + t - 1) * 4) as u64
    {
        return Err(Error::InvalidQwenShape);
    }
    Ok([raw, snap, commit])
}
/// The kernel and the addresses shared by every row append of one layer.
struct AppendPlan {
    name: &'static str,
    gamma: u64,
    positions: u64,
    cos: u64,
    sin: u64,
    max_pos: i32,
    /// Whether the steps come from the accepted-position words of the commit instead of the window step rows.
    is_commit: bool,
}
/// The rows `rows` of one layer whose index appends a capture records.
pub(super) struct LayerRows {
    layer: usize,
    rows: std::ops::Range<usize>,
}
/// The addresses one row append binds.
struct AppendAddresses {
    raw: u64,
    step: u64,
    tail: u64,
    dead: u64,
    pooled: u64,
    block_pos: u64,
}
