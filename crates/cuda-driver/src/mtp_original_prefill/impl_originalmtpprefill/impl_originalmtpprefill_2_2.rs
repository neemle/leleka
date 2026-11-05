//! Moved out of the parent module by STRA-338: impl OriginalMtpPrefill (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpPrefill<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn project(
        &self,
        cmds: &mut Vec<Cmd>,
        r: &Region,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        out: usize,
        bound_slot: usize,
        stage: usize,
    ) -> Result<()> {
        if rows == 0 || rows > r.b * 4 || !matches!(out, 512 | 2560) {
            return Err(Error::InvalidProjectionShape);
        }
        let mut best = None;
        let mut ntx = usize::MAX;
        for (i, j) in WIDTHS.into_iter().enumerate() {
            if ntx <= 1 {
                break;
            }
            let shared = 128 * 76 * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024;
            if shared > self.shared_limit as usize {
                continue;
            }
            if rows.div_ceil(j) < ntx {
                best = Some((i, j, shared));
                ntx = rows.div_ceil(j);
            }
        }
        let (index, j, shared) = best.ok_or(Error::UnsupportedProjection)?;
        let tiles = (out / 128) * ntx;
        let efficiency = 100 * tiles / (self.sms * tiles.div_ceil(self.sms));
        let grid = if efficiency >= 90 || crate::arch_ptx::stream_k_off() { tiles } else { self.sms };
        let fix = !tiles.is_multiple_of(grid);
        if tiles.checked_mul(80).is_none_or(|n| n >= 1 << 30) {
            return Err(Error::InvalidProjectionShape);
        }
        let xq = r.address(17, q8_bytes(rows)?)?;
        let ids = r.address(18, rows * 4)?;
        let bound = r
            .handle(19, 16)?
            .checked_subspan(16, bound_slot * 8, 8)?
            .qwen_address();
        Self::kernel(
            cmds,
            2,
            0,
            [rows as u32, 5, 1],
            [128, 1, 1],
            0,
            vec![
                A::U64(x),
                A::U64(0),
                A::U64(xq),
                A::I64(2560),
                A::I64(2560),
                A::I64((rows * 2560) as i64),
                A::I64((rows * 2560) as i64),
                A::I64(2560),
                A::I32(rows as i32),
                A::I32(1),
                A::I32(1),
            ],
        )?;
        // Original D4 data includes a fixed128-block tail. Initialize that exact
        // tail before a literal vendor kernel can speculatively load it.
        Self::kernel(
            cmds,
            0,
            11,
            [72, 1, 1],
            [256, 1, 1],
            0,
            vec![
                A::U64(xq + (rows * 20 * 144) as u64),
                A::I32((128 * 144) as i32),
            ],
        )?;
        Self::kernel(
            cmds,
            0,
            16,
            [(rows * 20).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                A::U64(xq),
                A::I32((rows * 20) as i32),
                A::U64(self.status(stage)?.qwen_address()),
            ],
        )?;
        let tmp = if fix {
            self.tmp
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .handle
                .ok_or(Error::ContextPoisoned)?
                .qwen_address()
        } else {
            0
        };
        let fd = fastdiv;
        Self::kernel(
            cmds,
            3,
            index,
            [grid as u32, 1, 1],
            [32, 8, 1],
            shared as u32,
            vec![
                A::U64(w),
                A::U64(xq),
                A::U64(ids),
                A::U64(bound),
                A::U64(y),
                A::U64(tmp),
                A::U64(0),
                A::U3(fd(80)),
                A::I32(out as i32),
                A::I32(rows as i32),
                A::I32(80),
                A::I32(rows as i32),
                A::I32(out as i32),
                A::U3(fd(1)),
                A::U3(fd(1)),
                A::I32((out * 80) as i32),
                A::I32(0),
                A::I32(0),
                A::U3(fd(1)),
                A::U3(fd(1)),
                A::I32(0),
                A::I32(0),
                A::I32(0),
                A::U3(fd(ntx as u32)),
            ],
        )?;
        if fix {
            Self::kernel(
                cmds,
                4,
                index,
                [grid as u32, 4, 1],
                [32, 4, 1],
                0,
                vec![
                    A::U64(ids),
                    A::U64(bound),
                    A::U64(y),
                    A::U64(tmp),
                    A::U3(fd(80)),
                    A::I32(out as i32),
                    A::I32(rows as i32),
                    A::I32(out as i32),
                    A::U3(fd(1)),
                    A::I32(0),
                    A::U3(fd(1)),
                    A::I32(0),
                    A::U3(fd(ntx as u32)),
                ],
            )?;
        }
        Ok(())
    }
}
