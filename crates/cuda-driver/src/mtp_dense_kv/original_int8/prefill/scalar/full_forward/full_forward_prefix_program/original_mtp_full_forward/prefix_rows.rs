//! Embedding lookup, per-row and closing commands of `OriginalMtpFullForward::prefix_commands` (STRA-338 size).

use super::prefix_parts::PrefixAddrs;
use super::{
    Arg, BufferHandle, DraftKvPolicy, EmbeddingKind, Error, LaunchShape, MtpOriginalInt8, OriginalMtpEmbedding,
    OriginalMtpFullForward, OriginalMtpScalarPrefill, Result, ScalarCommand,
};
use super::{DraftShape, POS_ROW_BYTES};

impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Embedding row lookup of the `t` token ids into `emb`, for a device-resident embedding table.
    pub(super) fn prefix_embedding_lookup(
        cmds: &mut Vec<ScalarCommand>,
        embedding: OriginalMtpEmbedding<'_, 'ctx>,
        a: &PrefixAddrs,
        t: usize,
    ) -> Result<()> {
        let eh = embedding.table.handle.ok_or(Error::ContextPoisoned)?;
        let n = embedding.width();
        match embedding.kind {
            EmbeddingKind::Native { kind, row_bytes, .. } => {
                Self::prefix_lookup_native(cmds, a, (eh.qwen_address(), kind, row_bytes), (t, n))
            }
            EmbeddingKind::Compressed { bits, bias, group, codes, scales, offsets, .. } => {
                let layout = (eh.qwen_address(), codes, if offsets { Some(scales) } else { None });
                Self::prefix_lookup_compressed(cmds, a, (layout, bits, bias, group), (t, n))
            }
        }
    }

    fn prefix_lookup_native(
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        (table, kind, row_bytes): (u64, i32, usize),
        (t, n): (usize, usize),
    ) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            1,
            0,
            LaunchShape::new([(n / 256) as u32, t as u32, 1], [32, 1, 1], 0),
            vec![
                Arg::I32(kind),
                Arg::U64(table),
                Arg::U64(row_bytes as u64),
                Arg::U64(a.tok),
                Arg::I64(n as i64),
                Arg::U64(a.emb),
            ],
        )
    }

    /// `layout` is `(table address, code bytes, scale bytes when offsets follow)`; `n` values per row.
    fn prefix_lookup_compressed(
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        ((table, codes, offsets), bits, bias, group): ((u64, usize, Option<usize>), i32, i32, usize),
        (t, n): (usize, usize),
    ) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            0,
            5,
            LaunchShape::new([(n / 256) as u32, t as u32, 1], [256, 1, 1], 0),
            vec![
                Arg::U64(table),
                Arg::U64(table + codes as u64),
                Arg::U64(if let Some(scales) = offsets { table + (codes + scales) as u64 } else { 0 }),
                Arg::U64(a.tok),
                Arg::I64(n as i64),
                Arg::I32(bits),
                Arg::I32(bias),
                Arg::I32(group as i32),
                Arg::U64((n / (8 / bits as usize)) as u64),
                Arg::U64((n / group) as u64),
                Arg::U64(a.emb),
            ],
        )
    }

    /// K/V projection, the per-row commands and the closing step publication.
    pub(super) fn prefix_tail(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        (kv, wh, q, t): (&DraftKvPolicy, &[BufferHandle; 11], u64, usize),
    ) -> Result<()> {
        let (kc, vc) = Self::prefix_kv_projection(scalar, ring, cmds, a, (wh, q, t))?;
        for row in 0..t {
            Self::prefix_row_commands(scalar, ring, cmds, a, (kv, wh, kc, vc, row))?;
        }
        Self::prefix_publish_steps(scalar, ring, cmds, (a.step, t))
    }

    /// Per-row K norm, K rope, and the literal step append kernel on the actual private step record.
    pub(super) fn prefix_row_commands(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        (kv, wh, kc, vc, row): (&DraftKvPolicy, &[BufferHandle; 11], u64, u64, usize),
    ) -> Result<()> {
        let shape = &scalar.shape;
        let (kv_heads, head_dim, kv_width) = (shape.kv_heads, shape.head_dim, shape.kv_width());
        let k = kc + (row * kv_width * 4) as u64;
        OriginalMtpScalarPrefill::kernel(
            cmds,
            2,
            9,
            LaunchShape::new([kv_heads as u32, 1, 1], [256, 1, 1], 0),
            vec![Arg::U64(k), Arg::U64(wh[9].qwen_address()), Arg::U64(k), Arg::I32(head_dim as i32), Arg::F32(1e-6)],
        )?;
        scalar.finite(cmds, k, kv_width, 12)?;
        Self::prefix_row_rope(cmds, shape, kv, (k, a.pos + (row * POS_ROW_BYTES) as u64))?;
        scalar.finite(cmds, k, kv_width, 13)?;
        let step = (a.step + (row * 16) as u64, k, vc + (row * kv_width * 4) as u64);
        Self::prefix_step_append(cmds, ring, shape, step)
    }

    fn prefix_step_append(
        cmds: &mut Vec<ScalarCommand>,
        ring: &MtpOriginalInt8<'ctx>,
        shape: &DraftShape,
        (step, k, v): (u64, u64, u64),
    ) -> Result<()> {
        let host = ring.host_addresses()?;
        // Literal step append kernel and actual private step record, not batched prompt arithmetic.
        let mut values = Vec::with_capacity(15);
        for i in 0..5 {
            values.push(Arg::U64(ring.address(i)?));
        }
        let (kv_heads, head_dim) = (shape.kv_heads as i32, shape.head_dim as i32);
        values.extend([Arg::U64(step), Arg::U64(k), Arg::U64(v), Arg::I32(kv_heads), Arg::I32(head_dim), Arg::I32(4)]);
        values.extend(host.map(Arg::U64));
        let grid = LaunchShape::new([kv_heads as u32, 4, 2], [64, 1, 1], 0);
        OriginalMtpScalarPrefill::kernel(cmds, 5, 0, grid, values)
    }

    fn prefix_row_rope(
        cmds: &mut Vec<ScalarCommand>,
        shape: &DraftShape,
        kv: &DraftKvPolicy,
        (k, position): (u64, u64),
    ) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            3,
            1,
            LaunchShape::new([4, shape.kv_heads as u32, 1], [32, 1, 1], 0),
            vec![
                Arg::U64(k),
                Arg::U64(k),
                Arg::I32(shape.kv_heads as i32),
                Arg::I32(shape.head_dim as i32),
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
            LaunchShape::new([64, 1, 1], [256, 1, 1], 0),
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
