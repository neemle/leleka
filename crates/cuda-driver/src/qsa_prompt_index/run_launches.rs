//! STRA-338 size: the launch builders of `QsaPromptIndexWorkspace::run`, one function per phase.

use super::run_phases::{Commands, RunPlan, push_launch};
use super::{A, CAP, Launch, QsaPromptIndexWorkspace, Result, ffi, max_blocks};

struct ScoreTile {
    count: usize,
    reach: usize,
    iq: ffi::BufferHandle,
    steps: ffi::BufferHandle,
    ids: ffi::BufferHandle,
}

pub(super) fn push_scan(
    commands: &mut Commands,
    plan: &RunPlan,
    buf: ffi::BufferHandle,
    count: usize,
    which: u32,
) -> Result<()> {
    push_launch(
        commands,
        &plan.serving,
        Launch::Scan(count as u32),
        vec![A::Address(buf), A::I64(count as i64), A::Address(plan.status), A::U32(which)],
    )
}

pub(super) fn push_norm_rope(
    commands: &mut Commands,
    plan: &RunPlan,
    bufs: (ffi::BufferHandle, ffi::BufferHandle),
    shape: (u32, i32, i64),
) -> Result<()> {
    match plan.positions {
        Some(positions) => push_decode_norm_rope(commands, plan, positions, bufs, shape),
        None => push_prompt_norm_rope(commands, plan, bufs, shape),
    }
}

fn push_decode_norm_rope(
    commands: &mut Commands,
    plan: &RunPlan,
    positions: ffi::BufferHandle,
    (buf, gamma): (ffi::BufferHandle, ffi::BufferHandle),
    (heads, dim, _): (u32, i32, i64),
) -> Result<()> {
    let rms = vec![A::Address(buf), A::Address(gamma), A::Address(buf), A::I32(dim), A::F32(1e-6)];
    push_launch(commands, &plan.serving, Launch::DecodeRms(heads), rms)?;
    let rope = vec![
        A::Address(buf),
        A::Address(buf),
        A::I32(heads as i32),
        A::I32(dim),
        A::F32(plan.theta),
        A::Address(positions),
    ];
    push_launch(commands, &plan.serving, Launch::DecodeRope(heads), rope)
}

fn push_prompt_norm_rope(
    commands: &mut Commands,
    plan: &RunPlan,
    (buf, gamma): (ffi::BufferHandle, ffi::BufferHandle),
    (heads, dim, stride): (u32, i32, i64),
) -> Result<()> {
    let rms = vec![A::Address(buf), A::Address(gamma), A::I64(dim as i64), A::I64(dim as i64), A::F32(1e-6)];
    push_launch(commands, &plan.serving, Launch::Rms(plan.t * heads), rms)?;
    let rope = vec![
        A::Address(buf),
        A::I64(heads as i64),
        A::I64(dim as i64),
        A::I64(stride),
        A::I64(plan.p0 as i64),
        A::F32(plan.theta),
    ];
    push_launch(commands, &plan.serving, Launch::Rope(plan.t * heads), rope)
}

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    pub(super) fn push_pool(
        &self,
        commands: &mut Commands,
        plan: &RunPlan,
        gamma: ffi::BufferHandle,
        out4: ffi::BufferHandle,
    ) -> Result<()> {
        if plan.decode {
            self.push_pool_decode(commands, plan, gamma, out4)?;
        } else {
            self.push_pool_prompt(commands, plan, gamma)?;
        }
        let nb = (plan.p0 as usize + plan.t as usize) / 4;
        for (h, count) in [(plan.pooled, (nb + 1) * 128), (plan.tail, 384), (plan.dead, 128)] {
            push_scan(commands, plan, h, count, 3)?;
        }
        Ok(())
    }

    fn push_pool_decode(
        &self,
        commands: &mut Commands,
        plan: &RunPlan,
        gamma: ffi::BufferHandle,
        out4: ffi::BufferHandle,
    ) -> Result<()> {
        let args = vec![
            A::Address(plan.raw),
            A::Address(out4),
            A::I32(0),
            A::Address(gamma),
            A::F32(1e-6),
            A::Address(plan.tail),
            A::Address(plan.dead),
            A::Address(plan.pooled),
            A::Address(self.handle(3, 4)?),
            A::I32(plan.serving.geometry.cells() as i32),
            A::F32(plan.theta),
        ];
        push_launch(commands, &plan.serving, Launch::DecodeAppend, args)
    }

    fn push_pool_prompt(&self, commands: &mut Commands, plan: &RunPlan, gamma: ffi::BufferHandle) -> Result<()> {
        let (t, p0) = (plan.t, plan.p0);
        let p = p0 as usize;
        let end = p + t as usize;
        if p == 0 {
            push_pool_first(commands, plan, gamma)?;
        }
        let first = if p <= 3 { 0 } else { (p - 3).div_ceil(4) };
        let hi = if end - 1 >= 3 { Some((end - 4) / 4) } else { None };
        if let Some(hi) = hi.filter(|hi| *hi >= first) {
            self.push_pool_blocks(commands, plan, gamma, (first, hi))?;
        }
        let tail = vec![A::Address(plan.raw), A::I64(t as i64), A::I64(p0 as i64), A::Address(plan.tail)];
        push_launch(commands, &plan.serving, Launch::Tail, tail)
    }

    fn push_pool_blocks(
        &self,
        commands: &mut Commands,
        plan: &RunPlan,
        gamma: ffi::BufferHandle,
        (first, hi): (usize, usize),
    ) -> Result<()> {
        let args = vec![
            A::Address(plan.raw),
            A::I64(plan.t as i64),
            A::I64(plan.p0 as i64),
            A::I32(0),
            A::Address(gamma),
            A::F32(1e-6),
            A::Address(plan.tail),
            A::Address(plan.dead),
            A::Address(plan.pooled),
            A::Address(self.handle(3, 4)?),
            A::I64(first as i64),
            A::I64(hi as i64),
            A::F32(plan.theta),
        ];
        push_launch(commands, &plan.serving, Launch::Blocks((hi - first + 1) as u32), args)
    }

    pub(super) fn push_scores(
        &self,
        commands: &mut Commands,
        plan: &RunPlan,
        out: [ffi::BufferHandle; 5],
    ) -> Result<()> {
        let n = plan.t as usize;
        // Original prompt selection reuses one 256-row score tile. Every
        // offset is checked against the actual whole producer allocation.
        let tile_rows = if plan.decode { 1 } else { n.min(256) };
        let scores = self.handle(9, tile_rows * max_blocks(plan.serving.geometry) * 4)?;
        for first_row in (0..n).step_by(256) {
            let count = (n - first_row).min(256);
            let tile = ScoreTile {
                count,
                reach: (plan.p0 as usize + first_row + count) / 4 + 1,
                iq: plan.iq.checked_subspan(n * 512 * 4, first_row * 512 * 4, count * 512 * 4)?,
                steps: out[4].checked_subspan(n * 16, first_row * 16, count * 16)?,
                ids: out[3].checked_subspan(n * CAP * 4, first_row * CAP * 4, count * CAP * 4)?,
            };
            push_tile_scores(commands, plan, scores, &tile)?;
            push_tile_select(commands, plan, scores, &tile)?;
        }
        Ok(())
    }
}
fn push_pool_first(commands: &mut Commands, plan: &RunPlan, gamma: ffi::BufferHandle) -> Result<()> {
    let args = vec![
        A::Address(plan.raw),
        A::Address(gamma),
        A::F32(1e-6),
        A::Address(plan.dead),
        A::Address(plan.pooled),
        A::F32(plan.theta),
    ];
    push_launch(commands, &plan.serving, Launch::First, args)
}

fn push_tile_scores(
    commands: &mut Commands,
    plan: &RunPlan,
    scores: ffi::BufferHandle,
    tile: &ScoreTile,
) -> Result<()> {
    if plan.decode {
        let args = vec![
            A::Address(plan.pooled),
            A::Address(plan.dead),
            A::Address(tile.iq),
            A::Address(tile.steps),
            A::I32(1),
            A::I64(max_blocks(plan.serving.geometry) as i64),
            A::Address(scores),
        ];
        return push_launch(commands, &plan.serving, Launch::DecodeScores, args);
    }
    push_tile_tc(commands, plan, scores, tile)?;
    let tail = vec![
        A::Address(plan.dead),
        A::Address(tile.iq),
        A::Address(tile.steps),
        A::I64(max_blocks(plan.serving.geometry) as i64),
        A::Address(scores),
    ];
    push_launch(commands, &plan.serving, Launch::ScoreTail(tile.count as u32), tail)
}

fn push_tile_tc(commands: &mut Commands, plan: &RunPlan, scores: ffi::BufferHandle, tile: &ScoreTile) -> Result<()> {
    let tc = vec![
        A::Address(plan.pooled),
        A::Address(tile.iq),
        A::Address(tile.steps),
        A::I64(tile.count as i64),
        A::I64(max_blocks(plan.serving.geometry) as i64),
        A::I64(tile.reach as i64),
        A::Address(scores),
    ];
    push_launch(commands, &plan.serving, Launch::Tc { t: tile.count as u32, reach: tile.reach as u32 }, tc)
}

fn push_tile_select(
    commands: &mut Commands,
    plan: &RunPlan,
    scores: ffi::BufferHandle,
    tile: &ScoreTile,
) -> Result<()> {
    let scan = vec![
        A::Address(scores),
        A::Address(tile.steps),
        A::I32(tile.count as i32),
        A::I64(max_blocks(plan.serving.geometry) as i64),
        A::Address(plan.status),
        A::U32(4),
    ];
    push_launch(
        commands,
        &plan.serving,
        Launch::ScoreScan((tile.count * max_blocks(plan.serving.geometry)) as u32),
        scan,
    )?;
    let topk = vec![
        A::Address(scores),
        A::Address(tile.steps),
        A::I64(max_blocks(plan.serving.geometry) as i64),
        A::I64(CAP as i64),
        A::Address(tile.ids),
    ];
    push_launch(commands, &plan.serving, Launch::Topk(tile.count as u32), topk)
}
