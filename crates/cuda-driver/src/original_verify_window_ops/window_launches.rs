//! The launches and plan words of `OriginalVerifyWindowOps`: the GDN side stream, embedding, the plan and its group
//! offsets, the journal and submit.
//! Apart from `window_ops_kernels_and_pcie_plan.rs`, which implements the `WindowOps` kernels.

use super::{
    Arg, Command, Error, Launch, OriginalVerifyGdnJournal, OriginalVerifyGeometry, OriginalVerifyWindowOps, PlanLayout,
    Planner, Projection, Result, Rows, command, gdn_index, handle,
};

impl<'ctx> OriginalVerifyWindowOps<'_, '_, 'ctx> {
    /// SIDE_MIXER (upstream `STRATA_SIDE_MIXER=2`, GDN part): the GDN gates and the gate projection run on side
    /// streams of the window's graph. Not in a split window (two row groups), as upstream.
    pub(super) fn side_gdn(&self) -> bool {
        self.policy.side.gdn && self.groups == 1 && self.capture.has_side()
    }
    /// The branch of one GDN layer. The gates (`gdn_alpha_beta`) read only the mixed activations, the gate projection
    /// only their q8_1 blocks; both are complete before the qkv projection starts, and the qkv projection, the conv
    /// and the recurrence's other inputs do not touch their outputs, so they fork right here and join before the
    /// recurrence.
    pub(super) fn issue_gdn_side(&mut self, layer: usize, rows: Rows) -> Result<()> {
        let g = gdn_index(layer).ok_or(Error::InvalidQwenShape)?;
        self.capture.side_fork(0)?;
        self.gdn_alpha_beta_kernel(g, rows)?;
        self.capture.side_end(0)?;
        self.capture.side_fork(1)?;
        self.plan_launch(|p| p.mmvq(layer, Projection::GdnGate, rows))?;
        self.capture.side_end(1)
    }
    /// The first half of `embed`: the verifier's staged tokens are copied (device to device, in capture order) into
    /// the embedding rows' own staged token bank before the gather.
    pub(super) fn embed_stage_tokens(&mut self) -> Result<()> {
        let t = self.t;
        let tokens = handle(self.resources.embed.tokens_mut()?)?.qwen_address();
        let source = self.journal().address("tok", 0, t * 4)?;
        // The embedding rows read their own staged token bank; the verifier's staged tokens are
        // copied (device to device, in capture order) into it before the gather.
        self.submit(vec![command(
            "verify_copy_i32_from_mapped_kernel",
            [1, 1, 1],
            [128, 1, 1],
            vec![Arg::Address(tokens), Arg::Address(source), Arg::I32(t as i32)],
        )?])
    }
    /// The second half of `embed`: the embedded row is broadcast over the hyper-connection streams of `R`.
    pub(super) fn embed_broadcast(&mut self) -> Result<()> {
        let g = self.geometry();
        let t = self.t;
        let embedded = handle(self.resources.embed.output_device()?)?.qwen_address();
        let residual = self.journal().address("R", 0, t * g.hc * g.n * 4)?;
        self.submit(vec![command(
            "verify_broadcast_streams_kernel",
            [(g.n * g.hc).div_ceil(256) as u32, t as u32, 1],
            [256, 1, 1],
            vec![Arg::Address(embedded), Arg::Address(residual), Arg::I64(g.n as i64), Arg::I32(g.hc as i32)],
        )?])
    }
    pub(super) fn geometry(&self) -> OriginalVerifyGeometry {
        self.resources.base.journal.geometry()
    }
    pub(super) fn plan(&self) -> PlanLayout {
        let g = self.geometry();
        PlanLayout::new(g.max_t * g.k)
    }
    /// Byte offset of one group's device plan copy inside the "plan" span.
    pub(super) fn plan_group_offset(&self, group: usize) -> usize {
        group * self.plan().device_stride() * 4
    }
    pub(super) fn journal(&self) -> &OriginalVerifyGdnJournal<'ctx> {
        &self.resources.base.journal
    }
    pub(super) fn submit(&mut self, commands: Vec<Command>) -> Result<()> {
        self.resources.base.journal.submit(self.capture, commands)
    }
    /// Record planned launches of any sealed asset on the capture stream, in order.
    pub(super) fn launch(&mut self, launches: Vec<Launch>) -> Result<()> {
        self.resources.base.journal.submit_launches(self.capture, launches)
    }
    /// The pure planner over this graph's arena, policy and weight bindings.
    pub(super) fn planner(&self) -> Result<Planner<'_>> {
        let cfg = self
            .resources
            .gr_cfg
            .ok_or(Error::InvalidDriverValue("Original verifier window: resources were not prepared before capture"))?;
        let planner = Planner::new(&self.resources.base.journal, self.geometry(), self.policy, cfg, &*self.resources);
        Ok(planner.with_combine_head(self.combine_head))
    }
    /// Plan with the planner, then record the launches.
    pub(super) fn plan_launch(&mut self, plan: impl FnOnce(&Planner<'_>) -> Result<Vec<Launch>>) -> Result<()> {
        let launches = {
            let planner = self.planner()?;
            plan(&planner)?
        };
        self.launch(launches)
    }
    /// Address of a word inside the group's device plan block (`words` int32 units).
    pub(super) fn plan_word(&self, group: usize, word: usize) -> Result<u64> {
        let layout = self.plan();
        if group >= self.groups || word >= layout.words {
            return Err(Error::InvalidQwenShape);
        }
        self.journal().address("plan", self.plan_group_offset(group) + word * 4, 4)
    }
    pub(super) fn mapped_flag(&self, index: usize) -> Result<u64> {
        self.journal().physical.mapped_address(index, 0, 4)
    }
    pub(super) fn wait_flag(&mut self, flag: usize, ring: u32) -> Result<()> {
        let address = self.mapped_flag(flag)?;
        self.submit(vec![command(
            "verify_wait_flag_ge_kernel",
            [1, 1, 1],
            [1, 1, 1],
            vec![Arg::Address(address), Arg::I32(ring as i32)],
        )?])
    }
}
