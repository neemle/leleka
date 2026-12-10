//! The routed experts of the draft step: the selection of the experts' weight rows, the grouped gate/up products with
//! their activation and requantization, and the grouped down products. Every extent follows the served model's shape.

use super::{Error, F, FullCommand, LaunchShape, OriginalMtpFullForward, OriginalMtpFullPolicy, Result, push};

impl OriginalMtpFullForward<'_> {
    pub(super) fn plan_experts(
        &self,
        v: &mut Vec<FullCommand>,
        mixed: u64,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let s = *self.shape();
        let [a7, a8, a10, a12, a13, a14, a15, a16] = self.slots([7, 8, 10, 12, 13, 14, 15, 16])?;
        self.plan_expert_select(v, [a7, a8, a10, a12, a13, a14])?;
        push(
            v,
            1,
            0,
            LaunchShape::new([1, 1, 1], [128, 1, 1], 0),
            vec![F::U64(mixed), F::U64(a15), F::U64(a16), F::I64((s.n / 32) as i64)],
        )?;
        self.plan_s2(v, policy, [a8, a10, a12, a13, a14, a15, a16])?;
        self.plan_expert_down(v, policy, [a8, a12, a13, a14])
    }
    /// The selection of the routed experts' weight rows from the bank: where each selected expert's blob starts.
    fn plan_expert_select(&self, v: &mut Vec<FullCommand>, slots: [u64; 6]) -> Result<()> {
        let s = *self.shape();
        let expert = self.inner.weights.experts.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        let [a7, a8, a10, a12, a13, a14] = slots;
        let used = s.experts_used as i32;
        let select = vec![
            F::U64(a7),
            F::I32(used),
            F::I32(used),
            F::U64(expert),
            F::I64(s.expert_blob_bytes() as i64),
            F::U64(a12),
            F::U64(a13),
            F::U64(a14),
            F::U64(a8),
            F::U64(a10),
        ];
        push(v, 0, 0, LaunchShape::new([1, 1, 1], [128, 1, 1], 0), select)
    }
    /// The grouped S2 matrix products of the selected experts and their requantization.
    fn plan_s2(&self, v: &mut Vec<FullCommand>, policy: &OriginalMtpFullPolicy, a: [u64; 7]) -> Result<()> {
        let [_, a10, a12, a13, a14, a15, a16] = a;
        let (s, x) = (*self.shape(), self.extents());
        let s2 = self.slot(17)?;
        let index = if policy.old_grouped_s2 { 1 } else { 2 };
        let args = vec![
            F::U64(a12),
            F::U64(a13),
            F::U64(a14),
            F::U64(a10),
            F::U64(a15),
            F::U64(a16),
            F::U64(s2),
            F::I32(s.experts_used as i32),
        ];
        // 32 gate or up rows per block, one block row per selected expert.
        let grid = LaunchShape::new([x.gate_up_blocks as u32, s.experts_used as u32, 1], [256, 1, 1], 0);
        push(v, 0, index, grid, args)?;
        self.finite_tail(v, s2, x.gate_up_values, 14)?;
        self.plan_s2_activation(v, s2)
    }
    /// The activation of the gate and up rows and the requantization of the hidden rows the down kernel reads.
    fn plan_s2_activation(&self, v: &mut Vec<FullCommand>, s2: u64) -> Result<()> {
        let x = self.extents();
        let (hidden, blocks) = (x.hidden_values, x.hidden_blocks);
        let activation = LaunchShape::new([hidden.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0);
        push(v, 0, 3, activation, vec![F::U64(s2), F::I64(hidden as i64)])?;
        self.finite_tail(v, s2, hidden, 15)?;
        let (hiddenq, hscale) = (s2 + x.hidden_quantised_at as u64, s2 + x.hidden_scales_at as u64);
        let requant = vec![F::U64(s2), F::U64(hiddenq), F::U64(hscale), F::I64(blocks as i64)];
        push(v, 1, 0, LaunchShape::new([blocks.div_ceil(128) as u32, 1, 1], [128, 1, 1], 0), requant)
    }
    fn plan_expert_down(&self, v: &mut Vec<FullCommand>, policy: &OriginalMtpFullPolicy, a: [u64; 4]) -> Result<()> {
        let [a8, a12, a13, a14] = a;
        let (s, x) = (*self.shape(), self.extents());
        let s2 = self.slot(17)?;
        let (hiddenq, hscale) = (s2 + x.hidden_quantised_at as u64, s2 + x.hidden_scales_at as u64);
        let a9 = self.slot(9)?;
        let index = if policy.old_grouped_s2 { 4 } else { 5 };
        let args = vec![F::U64(a12), F::U64(a13), F::U64(a14), F::U64(a8), F::U64(hiddenq), F::U64(hscale), F::U64(a9)];
        let grid = LaunchShape::new([x.down_blocks as u32, s.experts_used as u32, 1], [256, 1, 1], 0);
        push(v, 0, index, grid, args)?;
        self.finite_tail(v, a9, s.experts_used * s.n, 16)
    }
}
