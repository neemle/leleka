//! GDN layer stage (convolution, alpha/beta, recurrence) and the commit graph of the journal: per-layer commit and
//! the fused all-layer commit launch, with the affine-span checks the fused form relies on.

use super::{
    Arg, Command, EPS, Error, OriginalCapture, OriginalGdnShape, OriginalGraphResources, OriginalVerifyGdnJournal,
    OriginalVerifyGdnStage, Result, admit, chain, command, draft, kernels,
};

impl<'ctx> OriginalVerifyGdnJournal<'ctx> {
    /// Exact batch convolution, BF16 MMVF alpha/beta, and recurrence. Canonical
    /// state/history are READ ONLY; retained qkv/h/gate/beta banks span all linear layers.
    pub fn capture_layer_stage(
        &self,
        stage: OriginalVerifyGdnStage,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let op = self.stage_operands(layer, rows.start, rows.end)?;
        let mut commands = self.stage_commands(&op)?;
        if chain::flags().ab && matches!(stage, OriginalVerifyGdnStage::AlphaBeta) {
            return self.submit_launches(capture, vec![self.stage_ab_launch(&op)?]);
        }
        self.submit(capture, single_command(commands.swap_remove(stage as usize))?)
    }
    /// The range check and the arena spans one layer stage works on.
    pub(super) fn stage_operands(&self, layer: usize, begin: usize, end: usize) -> Result<StageOperands> {
        let g = self.physical.layout.geometry;
        if layer >= g.gdn_layers() || begin >= end || end > g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let qkv = self.physical.span("qkv_L", layer * g.max_t * g.channels * 4, g.max_t * g.channels * 4)?;
        let h = self.physical.span("h_L", layer * g.max_t * g.channels * 4, g.max_t * g.channels * 4)?;
        let gate = self.physical.span("gate_L", layer * g.max_t * g.value_heads * 4, g.max_t * g.value_heads * 4)?;
        let beta = self.physical.span("beta_L", layer * g.max_t * g.value_heads * 4, g.max_t * g.value_heads * 4)?;
        Ok(StageOperands { layer, begin, end, qkv, h, gate, beta })
    }
    fn stage_commands(&self, op: &StageOperands) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        commands.push(self.stage_conv_command(op)?);
        commands.push(self.stage_ab_command(op)?);
        commands.push(self.stage_step_norm_command(op)?);
        Ok(commands)
    }
    /// The sizes of this journal's recurrent layers.
    pub(super) fn shape(&self) -> OriginalGdnShape {
        self.canonical.shape
    }
    fn stage_conv_command(&self, op: &StageOperands) -> Result<Command> {
        let (s, w) = (self.shape(), &self.weights[op.layer]);
        command(
            "verify_gdn_conv_l2_multi_kernel",
            [s.conv_blocks(), (op.end - op.begin) as u32, 1],
            [128, 1, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, true)?),
                Arg::Address(op.qkv),
                Arg::Address(admit(self.physical.context, &w.conv, s.weight_bytes()[0])?),
                Arg::Address(op.h),
                Arg::I32(s.channels as i32),
                // the q and k blocks, which are L2-normalised
                Arg::I32(2 * s.key_heads as i32),
                Arg::F32(EPS),
                Arg::I32(op.begin as i32),
            ],
        )
    }
    fn stage_ab_command(&self, op: &StageOperands) -> Result<Command> {
        let s = self.shape();
        let n = op.end - op.begin;
        command(
            "verify_gdn_ab_multi_kernel",
            [s.gate_blocks(), 1, 1],
            [256, 1, 1],
            self.gate_arguments(op)?
                .into_iter()
                .map(Arg::Address)
                .chain([Arg::I32(s.n as i32), Arg::I32(s.value_heads as i32), Arg::I32(n as i32)])
                .collect(),
        )
    }
    /// The seven pointer operands of the alpha/beta projection: the mixed rows, the four weights, gate and beta.
    fn gate_arguments(&self, op: &StageOperands) -> Result<[u64; 7]> {
        let (g, c, w) = (self.physical.layout.geometry, self.physical.context, &self.weights[op.layer]);
        let [_, alpha, beta, dt, a, _] = self.shape().weight_bytes();
        let rows = op.end - op.begin;
        let first_row = (op.begin * g.value_heads * 4) as u64;
        Ok([
            self.physical.span("mixed", op.begin * g.n * 4, rows * g.n * 4)?,
            admit(c, &w.alpha, alpha)?,
            admit(c, &w.beta, beta)?,
            admit(c, &w.dt, dt)?,
            admit(c, &w.a, a)?,
            op.gate + first_row,
            op.beta + first_row,
        ])
    }
    fn stage_step_norm_command(&self, op: &StageOperands) -> Result<Command> {
        let (g, s, w) = (self.physical.layout.geometry, self.shape(), &self.weights[op.layer]);
        let rows = g.max_t * s.value_width() * 4;
        command(
            "verify_gdn_step_norm_multi_kernel",
            [s.value_heads as u32, 1, 1],
            [128, 4, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, false)?),
                Arg::Address(op.h),
                Arg::I32(s.channels as i32),
                Arg::Address(op.gate),
                Arg::Address(op.beta),
                Arg::Address(self.physical.span("z", 0, rows)?),
                Arg::Address(admit(self.physical.context, &w.norm, s.weight_bytes()[5])?),
                Arg::F32(EPS),
                Arg::Address(self.physical.span("y", 0, rows)?),
                Arg::I32(s.key_heads as i32),
                Arg::I32(s.value_heads as i32),
                Arg::I32(op.end as i32),
                Arg::Address(0),
                Arg::I32(op.begin as i32),
            ],
        )
    }
    /// The fused chain-kernel form of the alpha/beta stage.
    fn stage_ab_launch(&self, op: &StageOperands) -> Result<kernels::Launch> {
        let s = self.shape();
        let n = op.end - op.begin;
        let sizes = [s.n as i32, s.value_heads as i32, n as i32].map(kernels::A::I32);
        kernels::Launch::new(
            &chain::CHAIN,
            chain::E_GDN_AB,
            // one warp a row: alpha then beta of every value head
            kernels::LaunchExtent::new([2 * s.value_heads as u32, 1, 1], [32, 1, 1], 0),
            self.gate_arguments(op)?.map(kernels::A::P).into_iter().chain(sizes).collect(),
        )
    }
    /// First node of the literal commit graph: accepted count/row/positions.
    pub fn capture_commit_begin(&self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let g = self.physical.layout.geometry;
        self.submit(
            capture,
            vec![command(
                "verify_copy_i32_from_mapped_kernel",
                [1, 1, 1],
                [128, 1, 1],
                vec![
                    Arg::Address(self.physical.span("commit", 0, (g.max_t + 2) * 4)?),
                    Arg::Address(self.physical.mapped_address(3, 0, (g.max_t + 2) * 4)?),
                    Arg::I32((g.max_t + 2) as i32),
                ],
            )?],
        )
    }
    /// Exactly one actual GDN layer at its original place among all layers.
    /// QSA layers are committed by the retained QSA journal between these calls.
    pub fn capture_commit_layer(&self, capture: &mut OriginalCapture<'_, 'ctx>, i: usize) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let g = self.physical.layout.geometry;
        let commit = self.physical.span("commit", 0, (g.max_t + 2) * 4)?;
        let op = self.stage_operands(i, 0, g.max_t)?;
        self.submit(capture, vec![self.commit_conv_command(&op, commit)?, self.commit_step_command(&op, commit)?])
    }
    fn commit_conv_command(&self, op: &StageOperands, commit: u64) -> Result<Command> {
        command(
            "verify_gdn_conv_commit_kernel",
            [self.shape().commit_blocks(), 1, 1],
            [256, 1, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, true)?),
                Arg::Address(op.qkv),
                Arg::I32(self.shape().channels as i32),
                Arg::Address(commit),
            ],
        )
    }
    fn commit_step_command(&self, op: &StageOperands, commit: u64) -> Result<Command> {
        let (g, s) = (self.physical.layout.geometry, self.shape());
        let rows = g.max_t * s.value_width() * 4;
        command(
            "verify_gdn_step_norm_multi_kernel",
            [s.value_heads as u32, 1, 1],
            [128, 4, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, false)?),
                Arg::Address(op.h),
                Arg::I32(s.channels as i32),
                Arg::Address(op.gate),
                Arg::Address(op.beta),
                Arg::Address(self.physical.span("z", 0, rows)?),
                Arg::Address(admit(self.physical.context, &self.weights[op.layer].norm, s.weight_bytes()[5])?),
                Arg::F32(EPS),
                Arg::Address(self.physical.span("y_dummy", 0, rows)?),
                Arg::I32(s.key_heads as i32),
                Arg::I32(s.value_heads as i32),
                Arg::I32(g.max_t as i32),
                Arg::Address(commit),
                Arg::I32(0),
            ],
        )
    }
    /// Load the sealed `draft_commit.ptx` module before the commit graph is captured (module loading is not
    /// capturable).
    pub(crate) fn load_draft_commit_asset(&self) -> Result<()> {
        self.physical.ensure_window_assets(&[&draft::DRAFT_COMMIT, &draft::DRAFT_COMMIT_QSA])
    }
    /// draft-round (`LELEKA_DRAFT_FUSED_COMMIT=on`): the linear layers' conv history commit and recurrence replay of
    /// `capture_commit_layer` in ONE launch (`draft_commit_gdn_layers`: grid (value heads + conv blocks, layers)).
    /// The per-layer operands are affine in the layer (checked against the per-layer spans below).
    pub(crate) fn capture_commit_gdn_fused(&self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let spans = self.fused_spans(self.physical.layout.geometry.max_t)?;
        self.check_fused_affine(&spans)?;
        self.submit_launches(capture, vec![spans.launch(self.shape())?])
    }
    fn fused_spans(&self, t: usize) -> Result<FusedSpans> {
        let commit = self.physical.span("commit", 0, (t + 2) * 4)?;
        let state0 = self.canonical.span(0, false)?;
        let hist0 = self.canonical.span(0, true)?;
        let rows = t * self.shape().channels * 4;
        let small = t * self.shape().value_heads * 4;
        let qkv = self.physical.span("qkv_L", 0, rows)?;
        let h = self.physical.span("h_L", 0, rows)?;
        let gate = self.physical.span("gate_L", 0, small)?;
        let beta = self.physical.span("beta_L", 0, small)?;
        Ok(FusedSpans { t, commit, state0, hist0, qkv, h, gate, beta, rows, small })
    }
    /// Layer i of every operand is base + i * stride (the per-layer spans `capture_commit_layer` binds).
    fn check_fused_affine(&self, spans: &FusedSpans) -> Result<()> {
        let layers = self.shape().layers;
        for i in [1usize, layers / 2 - 1, layers - 1] {
            if !self.layer_is_affine(i, spans)? {
                return Err(Error::InvalidQwenShape);
            }
        }
        if spans.hist0 < spans.state0 || (spans.hist0 - spans.state0) as usize != self.shape().state_words() * 4 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}

impl FusedSpans {
    fn launch(&self, shape: OriginalGdnShape) -> Result<kernels::Launch> {
        kernels::Launch::new(
            &draft::DRAFT_COMMIT,
            draft::E_GDN,
            kernels::LaunchExtent::new(shape.fused_commit_grid(), [128, 4, 1], 0),
            vec![kernels::A::Words(vec![
                self.state0,
                shape.layer_bytes() as u64,
                (shape.state_words() * 4) as u64,
                self.qkv,
                self.h,
                self.gate,
                self.beta,
                self.commit,
                self.t as u64,
            ])],
        )
    }
}

/// The arena spans and range of one GDN layer stage.
pub(super) struct StageOperands {
    pub(super) layer: usize,
    pub(super) begin: usize,
    pub(super) end: usize,
    pub(super) qkv: u64,
    pub(super) h: u64,
    pub(super) gate: u64,
    pub(super) beta: u64,
}

/// The base spans of the fused commit: layer `i` of every operand is `base + i * stride`.
struct FusedSpans {
    t: usize,
    commit: u64,
    state0: u64,
    hist0: u64,
    qkv: u64,
    h: u64,
    gate: u64,
    beta: u64,
    rows: usize,
    small: usize,
}

impl<'ctx> OriginalVerifyGdnJournal<'ctx> {
    /// Whether layer `i`'s per-layer spans are affine in the layer, as the fused commit assumes.
    fn layer_is_affine(&self, i: usize, sp: &FusedSpans) -> Result<bool> {
        Ok(self.canonical_affine(i, sp)? && self.window_affine(i, sp)?)
    }
    fn canonical_affine(&self, i: usize, sp: &FusedSpans) -> Result<bool> {
        let stride = (i * self.shape().layer_bytes()) as u64;
        Ok(self.canonical.span(i, false)? == sp.state0 + stride && self.canonical.span(i, true)? == sp.hist0 + stride)
    }
    fn window_affine(&self, i: usize, sp: &FusedSpans) -> Result<bool> {
        Ok(self.physical.span("qkv_L", i * sp.rows, sp.rows)? == sp.qkv + (i * sp.rows) as u64
            && self.physical.span("h_L", i * sp.rows, sp.rows)? == sp.h + (i * sp.rows) as u64
            && self.physical.span("gate_L", i * sp.small, sp.small)? == sp.gate + (i * sp.small) as u64
            && self.physical.span("beta_L", i * sp.small, sp.small)? == sp.beta + (i * sp.small) as u64)
    }
}

/// One command in a fresh vector (allocation failure is an error, not an abort).
fn single_command(command: Command) -> Result<Vec<Command>> {
    let mut selected = Vec::new();
    selected.try_reserve_exact(1).map_err(|_| Error::HostAllocation)?;
    selected.push(command);
    Ok(selected)
}
