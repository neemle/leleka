//! Moved out of the parent module by STRA-338: fn qsa_price, fn qsa_carve, fn session_bytes.

#[allow(unused_imports)]
use super::*;

pub(super) fn qsa_price(
    g: OriginalSessionGeometry,
    cells: usize,
    p: OriginalSessionKvPolicy,
    rope: bool,
) -> Result<QsaPrice> {
    // Literal layer.cpp498..519 kv_plan: negative ring_cells forces full
    // residence, positive chooses the drafter ring (mode2), zero chooses the
    // main clock-resident tier (mode1). OFF decisions are startup snapshots.
    let pages = cells.div_ceil(4);
    let mut slots = pages;
    let mut mode = 0;
    let mut pooled_rows = add(cells / 4, 2)?;
    if p.resident_cells > 0 && p.ring_cells >= 0 && !(if p.ring_cells > 0 { p.ring_off } else { p.main_off }) {
        if p.ring_cells > 0 {
            let ring = (p.ring_cells as usize).div_ceil(4);
            if ring < pages {
                slots = ring;
                mode = 2;
                pooled_rows = 2;
            }
        } else {
            let resident = p.resident_cells.max(20480).div_ceil(4);
            if resident < pages {
                slots = resident;
                mode = 1;
            }
        }
    }
    let rows = product(&[slots, 4, g.kv_heads])?;
    let q4 = mul(g.head_dim / 32, 18)?;
    let q8cell = mul(g.kv_heads, add(mul(g.head_dim, 2)?, mul(g.head_dim / 64, 4)?)?)?;
    // Preserve kv_pool_bytes decision priority, including without_key before
    // hybrid/Q4. Unsupported combinations remain an init dependency, not recast.
    let pool = if p.without_key {
        add(mul(mul(slots, 4)?, q8cell)? / 2, 64)?
    } else if p.hybrid && p.ring_cells <= 0 {
        add(sum(&[mul(rows, g.head_dim)?, product(&[rows, g.head_dim / 64, 2])?, mul(rows, q4)?])?, 64)?
    } else if p.q4 {
        add(product(&[slots, 4, g.kv_heads, q4, 2])?, 64)?
    } else if p.int8 || p.hybrid {
        add(product(&[slots, 4, q8cell])?, 64)?
    } else {
        product(&[slots, g.kv_heads, 4, g.head_dim, 4])?
    };
    let mut n = add(pool, 64)?;
    n = add(n, mul(pages, 4)?)?;
    if mode == 1 {
        n = add(n, add(add(mul(slots, 20)?, 64)?, 96)?)?;
    }
    for b in [product(&[3, g.index_dim, 4])?, mul(g.index_dim, 4)?, product(&[pooled_rows, g.index_dim, 4])?, 16] {
        n = add(n, b)?;
    }
    if rope {
        n = add(n, product(&[cells, 32, 4, 2])?)?;
    }
    n = sum(&[n, 16, 16, mul(g.heads, 4)?])?;
    Ok(QsaPrice { mode, pages, slots, pooled_rows, charge: add(align(n, 16)?, 256)? })
}
pub(super) fn qsa_carve(
    g: OriginalSessionGeometry,
    cells: usize,
    p: OriginalSessionKvPolicy,
    ordinal: usize,
    arena: OriginalSessionSpan,
    price: &QsaPrice,
    share: Option<(OriginalSessionSpan, OriginalSessionSpan)>,
) -> Result<OriginalSessionQsaLayout> {
    let mut c = Cursor { base: arena.offset, used: 0 };
    let mut regions = Vec::new();
    regions.try_reserve_exact(28).map_err(|_| Error::HostAllocation)?;
    let mut take = |name, n| -> Result<OriginalSessionSpan> {
        let s = c.take(n, 16)?;
        regions.push((name, s));
        Ok(s)
    };
    let rows = product(&[price.slots, g.kv_heads, 4])?;
    let codes = mul(rows, g.head_dim)?;
    let scales = product(&[rows, g.head_dim / 64, 2])?;
    let q4 = product(&[rows, g.head_dim / 32, 18])?;
    let hybrid = p.hybrid && p.ring_cells <= 0;
    let int8 = p.int8 && !p.q4 && !hybrid;
    let q4_mode = p.q4 && !hybrid;
    if hybrid {
        take("k_q", codes)?;
        take("k_scale", scales)?;
        take("v_q4", q4)?;
    } else if q4_mode {
        take("k_q4", q4)?;
        take("v_q4", q4)?;
    } else if int8 {
        if !p.without_key {
            take("k_q", codes)?;
        }
        take("v_q", codes)?;
        if !p.without_key {
            take("k_scale", scales)?;
        }
        take("v_scale", scales)?;
    } else {
        take("k_pool", mul(codes, 2)?)?;
        take("v_pool", mul(codes, 2)?)?;
    }
    take("page_table", mul(price.pages, 4)?)?;
    if price.mode == 1 {
        for n in ["slot_block", "slot_stamp", "slot_ref", "miss_block", "miss_slot"] {
            take(n, mul(price.slots, 4)?)?;
        }
        take("ctl", 64)?;
    }
    take("idx_tail", product(&[3, g.index_dim, 4])?)?;
    take("idx_dead", mul(g.index_dim, 4)?)?;
    take("idx_pooled", product(&[price.pooled_rows, g.index_dim, 4])?)?;
    take("idx_block_pos", 4)?;
    let (cos, sin) = if let Some(s) = share {
        s
    } else {
        (take("cos", product(&[cells, 32, 4])?)?, take("sin", product(&[cells, 32, 4])?)?)
    };
    take("step", 16)?;
    take("attention_status", 4)?;
    take("pos_dev", mul(g.heads, 4)?)?;
    drop(take);
    if c.used > arena.bytes {
        return Err(Error::InvalidSize);
    }
    let host_kv_bytes = if price.mode == 0 {
        0
    } else {
        let block = if q4_mode {
            product(&[4, g.kv_heads, g.head_dim / 32, 18, 2])?
        } else if int8 {
            product(&[4, g.kv_heads, add(mul(g.head_dim, 2)?, mul(g.head_dim / 64, 4)?)?])?
        } else {
            product(&[4, g.kv_heads, g.head_dim, 4])?
        };
        add(mul(price.pages, block)?, 1024)?
    };
    Ok(OriginalSessionQsaLayout {
        ordinal,
        arena,
        mode: price.mode,
        pages: price.pages,
        slots: price.slots,
        pooled_rows: price.pooled_rows,
        regions,
        cos,
        sin,
        host_step_bytes: 20,
        host_position_bytes: mul(g.heads, 4)?,
        host_kv_bytes,
        kv_int8: int8,
        kv_q4: q4_mode,
        kv_hybrid: hybrid,
        kv_rotate: q4_mode || (int8 && p.int8_rotate),
        owns_rope: false,
    })
}

/// Pure session_bytes, independent of QSA host initialization and pointer carve.
/// Exact Original clamp/count/sum/align256+4096 sequence on valid geometries.
pub(crate) fn session_bytes(
    g: OriginalSessionGeometry,
    cells: usize,
    k: usize,
    lo: i64,
    hi: i64,
    p: OriginalSessionKvPolicy,
) -> Result<usize> {
    g.validate()?;
    if cells == 0 || cells > i32::MAX as usize || k == 0 || k > 64 {
        return Err(Error::InvalidQwenShape);
    }
    let lo = usize::try_from(lo.max(0)).map_err(|_| Error::InvalidSize)?;
    let hi = if hi < 0 || hi as u64 > g.n_layers as u64 { g.n_layers } else { hi as usize };
    if lo > hi {
        return Err(Error::InvalidQwenShape);
    }
    let i = g.qsa_interval.max(1);
    let qr = hi / i - lo / i;
    let all_q = g.n_layers / g.qsa_interval;
    let qn = qr.max(usize::from(all_q > 0));
    let gn = (hi - lo).saturating_sub(qr);
    let qbytes = if all_q == 0 {
        0
    } else {
        add(qsa_price(g, cells, p, true)?.charge, mul(qn - 1, qsa_price(g, cells, p, false)?.charge)?)?
    };
    add(
        align(
            sum(&[
                sum16(&g.gdn_parts()?)?,
                mul(gn, g.state_bytes()?)?,
                qbytes,
                g.qsa_scratch_charge(cells)?,
                sum16(&g.moe_parts(k)?)?,
                g.block_charge()?,
                product(&[PLE_HIST, PLE_DIM, 4])?,
            ])?,
            ALIGN,
        )?,
        4096,
    )
}
