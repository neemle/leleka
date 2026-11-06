//! Per-row and closing commands of `OriginalMtpFullForward::prefix_commands`, split out by STRA-338 (size).

use super::prefix_parts::PrefixAddrs;
#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Per-row K norm, K rope, and the literal step append kernel on the actual private step record.
    pub(super) fn prefix_row_commands(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        (kv, wh, kc, vc, row): (&DraftKvPolicy, &[BufferHandle; 11], u64, u64, usize),
    ) -> Result<()> {
        let group = 0usize;
        let k = kc + (row * 2048) as u64;
        OriginalMtpScalarPrefill::kernel(
            cmds,
            2,
            9,
            [2, 1, 1],
            [256, 1, 1],
            0,
            vec![Arg::U64(k), Arg::U64(wh[9].qwen_address()), Arg::U64(k), Arg::I32(256), Arg::F32(1e-6)],
        )?;
        scalar.finite(cmds, k, 512, group, 12)?;
        Self::prefix_row_rope(cmds, kv, k, a.pos + (row * 96) as u64)?;
        scalar.finite(cmds, k, 512, group, 13)?;
        Self::prefix_step_append(cmds, ring, (a.step + (row * 16) as u64, k, vc + (row * 2048) as u64))
    }

    fn prefix_step_append(
        cmds: &mut Vec<ScalarCommand>,
        ring: &MtpOriginalInt8<'ctx>,
        (step, k, v): (u64, u64, u64),
    ) -> Result<()> {
        let mut host = [0u64; 8];
        host[2..6].copy_from_slice(&ring.host_addresses()?);
        // Literal step append kernel and actual private step record, not batched prompt arithmetic.
        OriginalMtpScalarPrefill::kernel(
            cmds,
            5,
            0,
            [2, 4, 2],
            [64, 1, 1],
            0,
            vec![
                Arg::U64(ring.address(0)?),
                Arg::U64(ring.address(1)?),
                Arg::U64(ring.address(2)?),
                Arg::U64(ring.address(3)?),
                Arg::U64(ring.address(4)?),
                Arg::U64(step),
                Arg::U64(k),
                Arg::U64(v),
                Arg::I32(2),
                Arg::I32(256),
                Arg::I32(4),
                Arg::U64(host[2]),
                Arg::U64(host[3]),
                Arg::U64(host[4]),
                Arg::U64(host[5]),
            ],
        )
    }

    fn prefix_row_rope(cmds: &mut Vec<ScalarCommand>, kv: &DraftKvPolicy, k: u64, position: u64) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            3,
            1,
            [4, 2, 1],
            [32, 1, 1],
            0,
            vec![
                Arg::U64(k),
                Arg::U64(k),
                Arg::I32(2),
                Arg::I32(256),
                Arg::I32(64),
                Arg::F32(kv.theta_scale),
                Arg::F32(kv.freq_scale),
                Arg::F32(kv.corr_low),
                Arg::F32(kv.corr_high),
                Arg::F32(kv.ext_factor),
                Arg::F32(kv.mscale),
                Arg::U64(position),
                Arg::U64(0),
                Arg::Words3([0; 3]),
            ],
        )
    }

    /// Final step-record kernel that publishes the `t` appended rows.
    pub(super) fn prefix_publish_steps(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        (step, t): (u64, usize),
    ) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            3,
            3,
            [64, 1, 1],
            [256, 1, 1],
            0,
            vec![
                Arg::U64(ring.address(2)?),
                Arg::U64(ring.address(3)?),
                Arg::U64(ring.address(4)?),
                Arg::U64(step),
                Arg::I32(t as i32),
                Arg::U64(scalar.flag(0, 14)?),
            ],
        )
    }
}
