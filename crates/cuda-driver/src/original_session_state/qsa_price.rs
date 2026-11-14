//! Pricing and carving of QSA session state: K/V placement tier (drafter ring, clock-resident, full), pool and table
//! sizes, the region-by-region carve of one state, and the pure total session_bytes of the Original sequence.

use super::{
    ALIGN, Cursor, Error, OriginalSessionGeometry, OriginalSessionKvPolicy, OriginalSessionQsaLayout,
    OriginalSessionShape, OriginalSessionSpan, PLE_DIM, PLE_HIST, QsaPrice, Result, add, align, mul, product, sum,
    sum16,
};

pub(super) fn qsa_price(
    g: OriginalSessionGeometry,
    cells: usize,
    p: OriginalSessionKvPolicy,
    rope: bool,
) -> Result<QsaPrice> {
    let pages = cells.div_ceil(4);
    let (slots, mode, pooled_rows) = kv_placement(cells, p, pages)?;
    let pool = PoolSizes::new(g, slots)?.select(p)?;
    let n = base_state_bytes(pool, (pages, slots, mode))?;
    let n = tables_and_tail(g, (cells, rope), pooled_rows, n)?;
    Ok(QsaPrice { mode, pages, slots, pooled_rows, charge: add(align(n, 16)?, 256)? })
}

/// `(slots, mode, pooled_rows)`. Literal layer.cpp498..519 kv_plan: negative ring_cells forces full
/// residence, positive chooses the drafter ring (mode2), zero chooses the
/// main clock-resident tier (mode1). OFF decisions are startup snapshots.
fn kv_placement(cells: usize, p: OriginalSessionKvPolicy, pages: usize) -> Result<(usize, u8, usize)> {
    let full = (pages, 0, add(cells / 4, 2)?);
    if p.resident_cells > 0 && p.ring_cells >= 0 && !tier_off(p) {
        return Ok(smaller_tier(p, pages, full.2).unwrap_or(full));
    }
    Ok(full)
}

fn tier_off(p: OriginalSessionKvPolicy) -> bool {
    if p.ring_cells > 0 { p.ring_off } else { p.main_off }
}

/// The drafter ring or the clock-resident tier when it needs fewer slots than the pages.
fn smaller_tier(p: OriginalSessionKvPolicy, pages: usize, pooled_rows: usize) -> Option<(usize, u8, usize)> {
    if p.ring_cells > 0 {
        let ring = (p.ring_cells as usize).div_ceil(4);
        (ring < pages).then_some((ring, 2, 2))
    } else {
        let resident = p.resident_cells.max(20480).div_ceil(4);
        (resident < pages).then_some((resident, 1, pooled_rows))
    }
}

/// The byte sizes the K/V pool formulas share.
struct PoolSizes {
    slots: usize,
    kv_heads: usize,
    head_dim: usize,
    rows: usize,
    q4: usize,
    q8cell: usize,
}

impl PoolSizes {
    fn new(g: OriginalSessionGeometry, slots: usize) -> Result<Self> {
        let rows = product(&[slots, 4, g.kv_heads])?;
        let q4 = mul(g.head_dim / 32, 18)?;
        let q8cell = mul(g.kv_heads, add(mul(g.head_dim, 2)?, mul(g.head_dim / 64, 4)?)?)?;
        Ok(Self { slots, kv_heads: g.kv_heads, head_dim: g.head_dim, rows, q4, q8cell })
    }
    /// Preserve kv_pool_bytes decision priority, including without_key before
    /// hybrid/Q4. Unsupported combinations remain an init dependency, not recast.
    fn select(&self, p: OriginalSessionKvPolicy) -> Result<usize> {
        if p.without_key {
            self.without_key()
        } else if p.hybrid && p.ring_cells <= 0 {
            self.hybrid()
        } else if p.q4 {
            add(product(&[self.slots, 4, self.kv_heads, self.q4, 2])?, 64)
        } else if p.int8 || p.hybrid {
            add(product(&[self.slots, 4, self.q8cell])?, 64)
        } else {
            product(&[self.slots, self.kv_heads, 4, self.head_dim, 4])
        }
    }
    fn without_key(&self) -> Result<usize> {
        add(mul(mul(self.slots, 4)?, self.q8cell)? / 2, 64)
    }
    fn hybrid(&self) -> Result<usize> {
        let codes = mul(self.rows, self.head_dim)?;
        let scales = product(&[self.rows, self.head_dim / 64, 2])?;
        add(sum(&[codes, scales, mul(self.rows, self.q4)?])?, 64)
    }
}

/// The pool, the page table and (mode 1) the streaming map. `shape` is `(pages, slots, mode)`.
fn base_state_bytes(pool: usize, shape: (usize, usize, u8)) -> Result<usize> {
    let (pages, slots, mode) = shape;
    let mut n = add(pool, 64)?;
    n = add(n, mul(pages, 4)?)?;
    if mode == 1 {
        n = add(n, add(add(mul(slots, 20)?, 64)?, 96)?)?;
    }
    Ok(n)
}

/// The indexer regions, the optional RoPE tables and the step / status / position tail on top of `n`.
fn tables_and_tail(
    g: OriginalSessionGeometry,
    (cells, rope): (usize, bool),
    pooled_rows: usize,
    n: usize,
) -> Result<usize> {
    let mut n = n;
    for b in [product(&[3, g.index_dim, 4])?, mul(g.index_dim, 4)?, product(&[pooled_rows, g.index_dim, 4])?, 16] {
        n = add(n, b)?;
    }
    if rope {
        n = add(n, product(&[cells, 32, 4, 2])?)?;
    }
    sum(&[n, 16, 16, mul(g.heads, 4)?])
}

/// The regions of one QSA state in carve order, in an arena that starts at `arena.offset`.
struct Carver {
    c: Cursor,
    regions: Vec<(&'static str, OriginalSessionSpan)>,
}

/// Which K/V representation the policy selects for a state.
#[derive(Clone, Copy)]
struct KvFlags {
    hybrid: bool,
    int8: bool,
    q4_mode: bool,
}

/// Element counts of the K/V regions of a state.
struct KvSizes {
    codes: usize,
    scales: usize,
    q4: usize,
}

impl KvSizes {
    fn new(slots: usize, g: OriginalSessionGeometry) -> Result<Self> {
        let rows = product(&[slots, g.kv_heads, 4])?;
        let codes = mul(rows, g.head_dim)?;
        let scales = product(&[rows, g.head_dim / 64, 2])?;
        let q4 = product(&[rows, g.head_dim / 32, 18])?;
        Ok(Self { codes, scales, q4 })
    }
}

impl Carver {
    fn new(base: usize) -> Result<Self> {
        let mut regions = Vec::new();
        regions.try_reserve_exact(28).map_err(|_| Error::HostAllocation)?;
        Ok(Self { c: Cursor { base, used: 0 }, regions })
    }
    fn take(&mut self, name: &'static str, n: usize) -> Result<OriginalSessionSpan> {
        let s = self.c.take(n, 16)?;
        self.regions.push((name, s));
        Ok(s)
    }
    fn take_kv(&mut self, g: OriginalSessionGeometry, price: &QsaPrice, p: OriginalSessionKvPolicy) -> Result<KvFlags> {
        let sizes = KvSizes::new(price.slots, g)?;
        let hybrid = p.hybrid && p.ring_cells <= 0;
        let flags = KvFlags { hybrid, int8: p.int8 && !p.q4 && !hybrid, q4_mode: p.q4 && !hybrid };
        self.take_kv_regions(&sizes, flags, p.without_key)?;
        Ok(flags)
    }
    fn take_kv_regions(&mut self, sizes: &KvSizes, flags: KvFlags, without_key: bool) -> Result<()> {
        if flags.hybrid {
            self.take_hybrid(sizes)?;
        } else if flags.q4_mode {
            self.take_q4(sizes)?;
        } else if flags.int8 {
            self.take_int8(sizes, without_key)?;
        } else {
            self.take_fp16(sizes)?;
        }
        Ok(())
    }
    fn take_hybrid(&mut self, sizes: &KvSizes) -> Result<()> {
        self.take("k_q", sizes.codes)?;
        self.take("k_scale", sizes.scales)?;
        self.take("v_q4", sizes.q4)?;
        Ok(())
    }
    fn take_q4(&mut self, sizes: &KvSizes) -> Result<()> {
        self.take("k_q4", sizes.q4)?;
        self.take("v_q4", sizes.q4)?;
        Ok(())
    }
    fn take_int8(&mut self, sizes: &KvSizes, without_key: bool) -> Result<()> {
        if !without_key {
            self.take("k_q", sizes.codes)?;
        }
        self.take("v_q", sizes.codes)?;
        if !without_key {
            self.take("k_scale", sizes.scales)?;
        }
        self.take("v_scale", sizes.scales)?;
        Ok(())
    }
    fn take_fp16(&mut self, sizes: &KvSizes) -> Result<()> {
        self.take("k_pool", mul(sizes.codes, 2)?)?;
        self.take("v_pool", mul(sizes.codes, 2)?)?;
        Ok(())
    }
    /// The page table, the streaming map (mode 1) and the indexer regions.
    fn take_tables(&mut self, g: OriginalSessionGeometry, price: &QsaPrice) -> Result<()> {
        self.take("page_table", mul(price.pages, 4)?)?;
        if price.mode == 1 {
            self.take_streaming_map(price.slots)?;
        }
        self.take_indexer(g, price.pooled_rows)
    }
    /// The streaming map of a mode 1 state.
    fn take_streaming_map(&mut self, slots: usize) -> Result<()> {
        for n in ["slot_block", "slot_stamp", "slot_ref", "miss_block", "miss_slot"] {
            self.take(n, mul(slots, 4)?)?;
        }
        self.take("ctl", 64)?;
        Ok(())
    }
    fn take_indexer(&mut self, g: OriginalSessionGeometry, pooled_rows: usize) -> Result<()> {
        self.take("idx_tail", product(&[3, g.index_dim, 4])?)?;
        self.take("idx_dead", mul(g.index_dim, 4)?)?;
        self.take("idx_pooled", product(&[pooled_rows, g.index_dim, 4])?)?;
        self.take("idx_block_pos", 4)?;
        Ok(())
    }
    /// The RoPE tables, or the primary state's two spans when they are shared.
    fn take_rope(
        &mut self,
        cells: usize,
        share: Option<(OriginalSessionSpan, OriginalSessionSpan)>,
    ) -> Result<(OriginalSessionSpan, OriginalSessionSpan)> {
        if let Some(s) = share {
            return Ok(s);
        }
        Ok((self.take("cos", product(&[cells, 32, 4])?)?, self.take("sin", product(&[cells, 32, 4])?)?))
    }
    fn take_tail(&mut self, g: OriginalSessionGeometry) -> Result<()> {
        self.take("step", 16)?;
        self.take("attention_status", 4)?;
        self.take("pos_dev", mul(g.heads, 4)?)?;
        Ok(())
    }
}

pub(super) fn qsa_carve(
    shape: OriginalSessionShape,
    ordinal: usize,
    arena: OriginalSessionSpan,
    price: &QsaPrice,
    share: Option<(OriginalSessionSpan, OriginalSessionSpan)>,
) -> Result<OriginalSessionQsaLayout> {
    let OriginalSessionShape { geometry: g, cells, policy: p } = shape;
    let mut carver = Carver::new(arena.offset)?;
    let flags = carver.take_kv(g, price, p)?;
    carver.take_tables(g, price)?;
    let (cos, sin) = carver.take_rope(cells, share)?;
    carver.take_tail(g)?;
    if carver.c.used > arena.bytes {
        return Err(Error::InvalidSize);
    }
    qsa_layout(g, p, flags, (ordinal, arena), (price, carver.regions, cos, sin))
}

fn host_kv_bytes(g: OriginalSessionGeometry, price: &QsaPrice, flags: KvFlags) -> Result<usize> {
    if price.mode == 0 {
        return Ok(0);
    }
    let block = host_kv_block(g, flags)?;
    add(mul(price.pages, block)?, 1024)
}

/// The host bytes of one page of K/V in the representation `flags` selects.
fn host_kv_block(g: OriginalSessionGeometry, flags: KvFlags) -> Result<usize> {
    if flags.q4_mode {
        product(&[4, g.kv_heads, g.head_dim / 32, 18, 2])
    } else if flags.int8 {
        product(&[4, g.kv_heads, add(mul(g.head_dim, 2)?, mul(g.head_dim / 64, 4)?)?])
    } else {
        product(&[4, g.kv_heads, g.head_dim, 4])
    }
}

/// The price, the carved regions and the two RoPE spans of a state.
type CarvedRegions<'a> =
    (&'a QsaPrice, Vec<(&'static str, OriginalSessionSpan)>, OriginalSessionSpan, OriginalSessionSpan);

fn qsa_layout(
    g: OriginalSessionGeometry,
    p: OriginalSessionKvPolicy,
    flags: KvFlags,
    (ordinal, arena): (usize, OriginalSessionSpan),
    (price, regions, cos, sin): CarvedRegions<'_>,
) -> Result<OriginalSessionQsaLayout> {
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
        host_kv_bytes: host_kv_bytes(g, price, flags)?,
        kv_int8: flags.int8,
        kv_q4: flags.q4_mode,
        kv_hybrid: flags.hybrid,
        kv_rotate: flags.q4_mode || (flags.int8 && p.int8_rotate),
        owns_rope: false,
    })
}

/// Pure session_bytes, independent of QSA host initialization and pointer carve.
/// Exact Original clamp/count/sum/align256+4096 sequence on valid geometries.
pub(crate) fn session_bytes(
    g: OriginalSessionGeometry,
    cells: usize,
    k: usize,
    (lo, hi): (i64, i64),
    p: OriginalSessionKvPolicy,
) -> Result<usize> {
    g.validate()?;
    if cells == 0 || cells > i32::MAX as usize || k == 0 || k > 64 {
        return Err(Error::InvalidQwenShape);
    }
    let (lo, hi) = clamp_layers(g, lo, hi)?;
    let i = g.qsa_interval.max(1);
    let qr = hi / i - lo / i;
    let all_q = g.n_layers / g.qsa_interval;
    let qn = qr.max(usize::from(all_q > 0));
    let gn = (hi - lo).saturating_sub(qr);
    let qbytes = qsa_total_bytes(g, cells, p, (all_q, qn))?;
    session_total(g, (cells, k), gn, qbytes)
}

/// The layer range `[lo, hi)` after clamping to the model's layers.
fn clamp_layers(g: OriginalSessionGeometry, lo: i64, hi: i64) -> Result<(usize, usize)> {
    let lo = usize::try_from(lo.max(0)).map_err(|_| Error::InvalidSize)?;
    let hi = if hi < 0 || hi as u64 > g.n_layers as u64 { g.n_layers } else { hi as usize };
    if lo > hi {
        return Err(Error::InvalidQwenShape);
    }
    Ok((lo, hi))
}

/// The bytes of all QSA states: the first (rope owner) plus `qn - 1` of the rest. `counts` is `(all_q, qn)`.
fn qsa_total_bytes(
    g: OriginalSessionGeometry,
    cells: usize,
    p: OriginalSessionKvPolicy,
    (all_q, qn): (usize, usize),
) -> Result<usize> {
    if all_q == 0 {
        return Ok(0);
    }
    add(qsa_price(g, cells, p, true)?.charge, mul(qn - 1, qsa_price(g, cells, p, false)?.charge)?)
}

fn session_total(g: OriginalSessionGeometry, (cells, k): (usize, usize), gn: usize, qbytes: usize) -> Result<usize> {
    let parts = session_parts(g, (cells, k), gn, qbytes)?;
    add(align(sum(&parts)?, ALIGN)?, 4096)
}

fn session_parts(
    g: OriginalSessionGeometry,
    (cells, k): (usize, usize),
    gn: usize,
    qbytes: usize,
) -> Result<[usize; 7]> {
    Ok([
        sum16(&g.gdn_parts()?)?,
        mul(gn, g.state_bytes()?)?,
        qbytes,
        g.qsa_scratch_charge(cells)?,
        sum16(&g.moe_parts(k)?)?,
        g.block_charge()?,
        product(&[PLE_HIST, PLE_DIM, 4])?,
    ])
}
