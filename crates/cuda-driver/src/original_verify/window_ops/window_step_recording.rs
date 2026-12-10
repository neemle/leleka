//! The WindowOps implementation that turns each window step (embed, GR, projections, GDN, QSA, router, experts, PCIe
//! staging, combine, head) into recorded launches, plus the finite-verdict capture and PCIe fetch helpers.

use super::side_qsa_branches::QsaSideLayer;
use super::{
    A, Arg, Command, Error, ExpertTier, HcHalf, Launch, LaunchExtent, OriginalVerifyGraphResources,
    OriginalVerifyWindowOps, Projection, QuantSource, Result, Rows, WindowOps, chain, command, handle, moe,
    staging_blobs_per_group,
};

impl WindowOps for OriginalVerifyWindowOps<'_, '_, '_> {
    fn embed(&mut self) -> Result<()> {
        self.embed_stage_tokens()?;
        self.resources.embed.capture(self.capture)?;
        self.embed_broadcast()
    }
    fn layers(&self) -> usize {
        self.resources.base.journal.geometry().layers
    }
    fn stamp(&mut self, layer: usize, stage: usize) -> Result<()> {
        self.resources.base.journal.capture_stamp(self.capture, layer, stage)
    }
    fn ple_layer1(&mut self, rows: Rows) -> Result<()> {
        let per_row = {
            let planner = self.planner()?;
            planner.ple_layer1(rows)?
        };
        // Each row's history snapshot (`copy_from_mapped(hist_snap_ + t*HS, ss.ple.hist, HS)`) follows that row.
        for (row, launches) in per_row {
            self.launch(launches)?;
            self.resources.base.journal.capture_ple_snapshot(self.capture, row)?;
        }
        Ok(())
    }
    fn hc_read(&mut self, layer: usize, half: HcHalf, apply: bool, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.hc_read(layer, half, apply, rows))?;
        let frame = layer * 2 + usize::from(half == HcHalf::Ffn);
        self.resources.base.journal.capture_ladder(self.capture, frame, rows.begin, rows.end)
    }
    fn quantize_q8_1(&mut self, _layer: usize, source: QuantSource, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.quantize_q8_1(source, rows))
    }
    fn mmvq(&mut self, layer: usize, projection: Projection, rows: Rows) -> Result<()> {
        if self.side_qsa() && matches!(projection, Projection::QsaQ) {
            return Ok(()); // issued on side stream 1 by `issue_qsa_side`
        }
        if self.side_gdn() {
            match projection {
                // SIDE_MIXER: the gates and the gate projection of this GDN layer are issued here, beside the qkv
                // projection and the conv
                Projection::GdnQkv => self.issue_gdn_side(layer, rows)?,
                // ... and are not issued again where the literal order has them
                Projection::GdnGate => return Ok(()),
                _ => {}
            }
        }
        self.plan_launch(|p| p.mmvq(layer, projection, rows))
    }
    fn gdn_conv(&mut self, layer: usize, rows: Rows) -> Result<()> {
        self.gdn_conv_stage(layer, rows)
    }
    fn gdn_alpha_beta(&mut self, layer: usize, rows: Rows) -> Result<()> {
        self.gdn_alpha_beta_stage(layer, rows)
    }
    fn gdn_recurrence(&mut self, layer: usize, rows: Rows) -> Result<()> {
        self.gdn_recurrence_stage(layer, rows)
    }
    fn qsa_index_k(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        if self.side_qsa() {
            // SIDE_MIXER, QSA part: the indexer chain and the query chain of this layer are issued here, beside the
            // K/V projections
            return self.issue_qsa_side(QsaSideLayer { q, rows, batched });
        }
        self.plan_launch(|p| p.qsa_index_k(q, rows, batched))
    }
    fn qsa_k_norm_rope(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.qsa_k_norm_rope(q, rows, batched))
    }
    fn qsa_tail_snapshot(&mut self, layer: usize) -> Result<()> {
        if self.side_qsa() {
            return Ok(()); // issued on side stream 0 by `issue_qsa_side`
        }
        if self.fused_index_image(layer)?.is_some() {
            return Ok(()); // the snapshot is the first step of the fused indexer launch of `qsa_indexer_append`
        }
        let base = &self.resources.base;
        base.qsa.capture_tail_snapshot(&base.journal, self.capture, layer)
    }
    fn qsa_kv_append(&mut self, q: usize, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.qsa_kv_append(q, rows))
    }
    fn qsa_indexer_append(&mut self, layer: usize, rows: Rows) -> Result<()> {
        if self.side_qsa() {
            return Ok(()); // issued on side stream 0 by `issue_qsa_side`
        }
        if let Some(image) = self.fused_index_image(layer)? {
            return self.issue_index_rows(layer, rows, image);
        }
        let base = &self.resources.base;
        base.qsa.capture_append_rows(&base.journal, self.capture, layer, rows.begin..rows.end)
    }
    fn qsa_q_path(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        if self.side_qsa() {
            return Ok(()); // issued on side stream 1 by `issue_qsa_side`
        }
        self.plan_launch(|p| p.qsa_q_path(q, rows, batched))
    }
    fn qsa_index_q_path(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        if self.side_qsa() {
            return Ok(()); // issued on side stream 0 by `issue_qsa_side`
        }
        self.plan_launch(|p| p.qsa_index_q_path(q, rows, batched))
    }
    fn qsa_block_scores_topk(&mut self, q: usize, rows: Rows) -> Result<()> {
        if self.side_qsa() {
            return Ok(()); // issued on side stream 0 by `issue_qsa_side`
        }
        self.plan_launch(|p| p.qsa_block_scores_topk(q, rows))
    }
    fn qsa_kv_resolve(&mut self, q: usize, rows: Rows) -> Result<()> {
        if self.side_qsa() {
            self.capture.side_join(0)?; // the resolve reads the blocks the indexer chain selected
        }
        self.plan_launch(|p| p.qsa_kv_resolve(q, rows))
    }
    fn qsa_decode_attention(&mut self, q: usize, rows: Rows) -> Result<()> {
        if self.side_qsa() {
            self.capture.side_join(1)?; // the attention reads the query the query chain produced
        }
        self.plan_launch(|p| p.qsa_decode_attention(q, rows))
    }
    fn qsa_gate(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.qsa_gate(q, rows, batched))
    }
    fn router(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.router(layer, rows, batched))
    }
    fn doorbell(&mut self, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_doorbell(self.capture, rows.begin, rows.end)
    }
    fn shared_expert(&mut self, layer: usize, rows: Rows, dec_batch: bool) -> Result<()> {
        if self.side_shared() {
            return self.issue_shared_expert_side(layer, rows, dec_batch);
        }
        self.plan_launch(|p| p.shared_expert(layer, rows, dec_batch))
    }
    fn quantize_expert_input(&mut self, _layer: usize, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.quantize_expert_input(rows))
    }
    fn wait_plan(&mut self, ring: u32, rows: Rows) -> Result<()> {
        if chain::flags().glue {
            return self.wait_plan_glue(ring, rows);
        }
        self.wait_flag(11, ring)?;
        // The pool's GPU plan, copied from mapped host memory into this group's device block.
        let words = self.plan().words;
        let (device, mapped) = self.plan_copy_addresses(rows)?;
        self.submit(vec![command(
            "verify_copy_i32_from_mapped_kernel",
            [1, 1, 1],
            [128, 1, 1],
            vec![Arg::Address(device), Arg::Address(mapped), Arg::I32(words as i32)],
        )?])
    }
    fn expert_groups(&mut self, layer: usize, rows: Rows, tier: ExpertTier) -> Result<()> {
        self.plan_launch(|p| p.expert_groups(layer, rows, tier))
    }
    fn wait_copies(&mut self, ring: u32) -> Result<()> {
        self.wait_flag(12, ring)
    }
    fn pcie_stage(&mut self, layer: usize, rows: Rows) -> Result<()> {
        // verify.cpp `fetch_blobs` + `rebase_ptrs` over the port's three-span source: `ptr2[3 q + r]` holds the device
        // alias of span r (gate, up, down) of PCIe group q (`publish_gpu_plan`, pcie mode 2); the copy fills staging
        // slot q with gate|up|down exactly as the DMA path does, then `ptr2[q]` is pointed at the slot.
        let g = self.geometry();
        let layout = self.plan();
        let [gate, up, down] = self.resources.experts.role_bytes(layer)?;
        let stride = gate + up + down;
        let per = staging_blobs_per_group(self.groups, g.staging_blobs);
        if stride > g.max_expert_blob || 3 * per > g.max_t * g.k {
            return Err(Error::InvalidQwenShape);
        }
        let stage_offset = rows.group * per * g.max_expert_blob;
        let stage = self.journal().address("staging", stage_offset, per * g.max_expert_blob)?;
        let source = self.plan_word(rows.group, layout.ptr2)?;
        let count = self.plan_word(rows.group, layout.counts + 2)?;
        let fetch = pcie_fetch_launch(source, count, stage, [gate, up, down])?;
        self.launch(vec![fetch])?;
        self.submit(vec![pcie_rebase_command(source, count, stage, stride)?])
    }
    fn wait_cpu(&mut self, ring: u32) -> Result<()> {
        if self.policy.ffn.wait_m_rows {
            return self.ffn_defer_wait_m(ring);
        }
        self.wait_flag(10, ring)
    }
    fn copy_cpu_rows(&mut self, rows: Rows, only_cpu_hits: bool) -> Result<()> {
        if self.policy.ffn.wait_m_rows {
            return self.ffn_wait_rows(rows, only_cpu_hits);
        }
        let g = self.geometry();
        let n = rows.len();
        let first = rows.begin * g.k * g.n * 4;
        let bytes = n * g.k * g.n * 4;
        let parts = self.journal().address("parts", first, bytes)?;
        let mapped = self.journal().physical.mapped_address(13, first, bytes)?;
        if only_cpu_hits && chain::flags().glue {
            return self.copy_hit_rows_glue(rows, parts, mapped);
        }
        let command = if only_cpu_hits {
            self.copy_hit_rows_command(rows, parts, mapped)?
        } else {
            let n4 = bytes / 16;
            let (grid, args) = (
                [n4.div_ceil(256).min(64) as u32, 1, 1],
                vec![Arg::Address(parts), Arg::Address(mapped), Arg::I64(n4 as i64)],
            );
            command("verify_copy_from_mapped_kernel", grid, [256, 1, 1], args)?
        };
        self.submit(vec![command])
    }
    fn hit_add(&mut self, rows: Rows) -> Result<()> {
        if self.policy.ffn.hits_in_combine {
            return Ok(()); // folded into the combine (`ffn_hits_combine`)
        }
        self.plan_launch(|p| p.hit_add(rows))
    }
    fn combine(&mut self, _layer: usize, rows: Rows, batched: bool) -> Result<()> {
        if self.side_shared() {
            self.capture.side_join(0)?; // the combine adds the shared expert's rows
        }
        if self.policy.ffn.hits_in_combine {
            return self.ffn_hits_combine(rows, batched);
        }
        self.plan_launch(|p| p.combine(rows, batched))
    }
    fn final_write(&mut self, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.final_write(rows))
    }
    fn head(&mut self, rows: usize) -> Result<()> {
        // Per token `lm_head_mix` into the head rows' `mixed` buffer, then the head owner's captured tail:
        // quantize ALL T, native MMVQ ALL T, greedy argmax (`capture_head_greedy`).
        let mixed = handle(self.resources.base.head.mixed_mut()?)?.qwen_address();
        self.plan_launch(|p| p.head_mix(mixed, rows))?;
        self.resources.base.head.capture_head_greedy(self.capture)?;
        self.capture_finite_verdict()
    }
}

impl OriginalVerifyWindowOps<'_, '_, '_> {
    /// `LELEKA_SM120_ACCEPT_ON_DEVICE`: after the greedy pick, the finite scan of the logits and the store of its
    /// verdict into the head rows' mapped word, as the last nodes of the graph (vanilla's order, `verify.cpp:2380`).
    /// Recorded only when `resolve_sm120_switches` marked the head rows of this graph; the literal graph records
    /// nothing here and the scan then runs after the drain. Nothing before the pick changes.
    fn capture_finite_verdict(&mut self) -> Result<()> {
        let head = &self.resources.base.head;
        if !head.finite_verdict_in_graph() {
            return Ok(());
        }
        let (rows, verdict) = (head.rows(), head.finite_verdict_address()?);
        let logits = head.completed_logits()?;
        self.resources.verifier_journal().capture_finite_verdict(self.capture, logits, (rows, verdict))
    }

    /// Device block and mapped source of this group's GPU plan words.
    fn plan_copy_addresses(&self, rows: Rows) -> Result<(u64, u64)> {
        let layout = self.plan();
        let device = self.journal().address("plan", self.plan_group_offset(rows.group), layout.words * 4)?;
        let mapped =
            self.journal().physical.mapped_address(14, rows.group * layout.mapped_stride() * 4, layout.words * 4)?;
        Ok((device, mapped))
    }

    /// Wait flag A and the plan block copy in one launch (chain_window.cu).
    fn wait_plan_glue(&mut self, ring: u32, rows: Rows) -> Result<()> {
        let words = self.plan().words;
        let flag = self.mapped_flag(11)?;
        let (device, mapped) = self.plan_copy_addresses(rows)?;
        let args = vec![A::P(flag), A::I32(ring as i32), A::P(device), A::P(mapped), A::I32(words as i32)];
        self.launch(vec![Launch::new(
            &chain::CHAIN,
            chain::E_WAIT_COPY_I32,
            LaunchExtent::new([1, 1, 1], [704, 1, 1], 0),
            args,
        )?])
    }

    /// The CPU-hit rows copied back with the plan's hit list, in the chain glue launch.
    fn copy_hit_rows_glue(&mut self, rows: Rows, parts: u64, mapped: u64) -> Result<()> {
        let g = self.geometry();
        let layout = self.plan();
        let hit_rows = self.plan_word(rows.group, layout.dst)?;
        let count = self.plan_word(rows.group, layout.counts + 1)?;
        let args = vec![A::P(parts), A::P(mapped), A::I64((g.n / 4) as i64), A::P(hit_rows), A::P(count)];
        let grid = [(rows.len() * g.k) as u32, 1, 1];
        self.launch(vec![Launch::new(
            &chain::CHAIN,
            chain::E_COPY_ROWS,
            LaunchExtent::new(grid, [128, 1, 1], 0),
            args,
        )?])
    }

    /// The CPU-hit rows copied back with the plan's hit list, as a plain kernel command.
    fn copy_hit_rows_command(&self, rows: Rows, parts: u64, mapped: u64) -> Result<Command> {
        let g = self.geometry();
        let layout = self.plan();
        command(
            "verify_copy_rows_from_mapped_kernel",
            [(rows.len() * g.k) as u32, 1, 1],
            [128, 1, 1],
            vec![
                Arg::Address(parts),
                Arg::Address(mapped),
                Arg::I64((g.n / 4) as i64),
                Arg::Address(self.plan_word(rows.group, layout.dst)?),
                Arg::Address(self.plan_word(rows.group, layout.counts + 1)?),
            ],
        )
    }
}

/// verify.cpp `fetch_blobs`: the span copy filling staging slot q with gate|up|down (the fast kernel when sealed).
fn pcie_fetch_launch(source: u64, count: u64, stage: u64, [gate, up, down]: [usize; 3]) -> Result<Launch> {
    let words = |bytes: usize| A::I64((bytes / 16) as i64);
    let (spec, entry, grid, block) = match moe::pcie_fast_kernel() {
        Some((entry, grid, block)) => (&moe::PCIE_FAST, entry, grid, block),
        None => (&moe::PCIE, "verify_fetch_spans_kernel", [48 * 8, 1, 1], [256, 1, 1]),
    };
    Launch::new(
        spec,
        entry,
        LaunchExtent::new(grid, block, 0),
        vec![A::P(source), A::P(count), A::P(stage), words(gate), words(up), words(down)],
    )
}

/// verify.cpp `rebase_ptrs`: `ptr2[q]` pointed at staging slot q.
fn pcie_rebase_command(source: u64, count: u64, stage: u64, stride: usize) -> Result<Command> {
    let args = vec![Arg::Address(source), Arg::Address(count), Arg::U64(stage), Arg::I64(stride as i64)];
    command("verify_rebase_ptrs_kernel", [1, 1, 1], [128, 1, 1], args)
}
