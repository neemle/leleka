//! Phases of `OriginalSessionLayout::new`, split out by STRA-338 size pass 2.

use super::{
    ALIGN, Cursor, Error, OriginalSessionGeometry, OriginalSessionKvPolicy, OriginalSessionLayout,
    OriginalSessionQsaLayout, OriginalSessionShape, OriginalSessionSpan, PLE_DIM, PLE_HIST, QsaPrice, Result, add, mul,
    parts, product, qsa_carve, qsa_price, session_bytes, sum16,
};

/// The inputs of one layout request.
#[derive(Clone, Copy)]
pub(super) struct Request {
    pub g: OriginalSessionGeometry,
    pub cells: usize,
    pub k: usize,
    pub bounds: (i64, i64),
    pub p: OriginalSessionKvPolicy,
}

/// How the requested layers divide into QSA and GDN states.
pub(super) struct Split {
    pub all_q: usize,
    pub qsa_ord0: usize,
    pub qsa_alloc: usize,
    pub gdn_ord0: usize,
    pub gdn_alloc: usize,
}

/// Every byte size the carve needs.
pub(super) struct Sizes {
    gp: [usize; 16],
    mp: [usize; 9],
    gdn_bytes: usize,
    state: usize,
    first: QsaPrice,
    rest: QsaPrice,
    qsa_bytes: usize,
    qb: usize,
    mb: usize,
    bb: usize,
    hist: usize,
    session_bytes: usize,
}

/// The carved arena regions and the bytes the initialization uses.
pub(super) struct Carved {
    ga: OriginalSessionSpan,
    gdn_state: OriginalSessionSpan,
    qsa_state_arena: OriginalSessionSpan,
    qa: OriginalSessionSpan,
    qsa: Vec<Option<OriginalSessionQsaLayout>>,
    ma: OriginalSessionSpan,
    ba: OriginalSessionSpan,
    ple_hist: OriginalSessionSpan,
    used: usize,
}

impl Request {
    pub fn check(&self) -> Result<()> {
        self.g.validate()?;
        if self.cells == 0 || self.cells > i32::MAX as usize || self.k == 0 || self.k > 64 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }

    /// `(layer_lo, layer_hi)` after clamping to the model's layers.
    pub fn layer_range(&self) -> Result<(usize, usize)> {
        let (lo, hi) = self.bounds;
        let layer_lo = usize::try_from(lo.max(0)).map_err(|_| Error::InvalidSize)?;
        let layer_hi = if hi < 0 || hi as u64 > self.g.n_layers as u64 { self.g.n_layers } else { hi as usize };
        if layer_lo >= layer_hi || layer_hi > self.g.n_layers {
            return Err(Error::InvalidQwenShape);
        }
        Ok((layer_lo, layer_hi))
    }

    pub fn split(&self, (layer_lo, layer_hi): (usize, usize)) -> Result<Split> {
        let g = self.g;
        let i = g.qsa_interval.max(1);
        let all_q = g.n_layers / g.qsa_interval;
        let qsa_ord0 = layer_lo / i;
        let qr = layer_hi / i - qsa_ord0;
        let qsa_alloc = qr.max(usize::from(all_q > 0));
        let gdn_ord0 = layer_lo - layer_lo / i;
        let gdn_alloc = (layer_hi - layer_lo).saturating_sub(qr);
        if add(qsa_ord0, qsa_alloc)? > all_q {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Split { all_q, qsa_ord0, qsa_alloc, gdn_ord0, gdn_alloc })
    }

    pub fn sizes(&self, split: &Split) -> Result<Sizes> {
        let (g, cells, p) = (self.g, self.cells, self.p);
        let (gp, gdn_bytes, state) = self.gdn_sizes(split)?;
        let (first, rest, qsa_bytes) = self.qsa_sizes(split)?;
        let qb = g.qsa_scratch_charge(cells)?;
        let mp = g.moe_parts(self.k)?;
        let mb = sum16(&mp)?;
        let bb = g.block_charge()?;
        let hist = product(&[PLE_HIST, PLE_DIM, 4])?;
        let session_bytes = session_bytes(g, cells, self.k, self.bounds, p)?;
        Ok(Sizes { gp, mp, gdn_bytes, state, first, rest, qsa_bytes, qb, mb, bb, hist, session_bytes })
    }

    /// The GDN part sizes, their aligned total and the bytes of the GDN states of this session.
    fn gdn_sizes(&self, split: &Split) -> Result<([usize; 16], usize, usize)> {
        let g = self.g;
        let gp = g.gdn_parts()?;
        let gdn_bytes = sum16(&gp)?;
        let state = mul(split.gdn_alloc, g.state_bytes()?)?;
        Ok((gp, gdn_bytes, state))
    }

    /// The prices of the first (rope owner) and the other QSA states and the bytes of all of them.
    fn qsa_sizes(&self, split: &Split) -> Result<(QsaPrice, QsaPrice, usize)> {
        let (g, cells, p) = (self.g, self.cells, self.p);
        let first = qsa_price(g, cells, p, true)?;
        let rest = qsa_price(g, cells, p, false)?;
        let qsa_bytes = if split.all_q > 0 { add(first.charge, mul(split.qsa_alloc - 1, rest.charge)?)? } else { 0 };
        Ok((first, rest, qsa_bytes))
    }

    pub fn carve(&self, split: &Split, s: &Sizes) -> Result<Carved> {
        let mut c = Cursor { base: 0, used: 0 };
        let ga = c.take(s.gdn_bytes, ALIGN)?;
        let gdn_state = c.take(s.state, ALIGN)?;
        let qsa_state_arena = c.take(s.qsa_bytes, ALIGN)?;
        let qa = c.take(s.qb, ALIGN)?;
        let qsa = self.carve_qsa_states(split, s, qsa_state_arena)?;
        let ma = c.take(s.mb, ALIGN)?;
        let ba = c.take(s.bb, ALIGN)?;
        let ple_hist = c.take(s.hist, ALIGN)?;
        if c.used > s.session_bytes {
            return Err(Error::InvalidSize);
        }
        Ok(Carved { ga, gdn_state, qsa_state_arena, qa, qsa, ma, ba, ple_hist, used: c.used })
    }

    fn carve_qsa_states(
        &self,
        split: &Split,
        s: &Sizes,
        arena: OriginalSessionSpan,
    ) -> Result<Vec<Option<OriginalSessionQsaLayout>>> {
        let mut qsa: Vec<Option<OriginalSessionQsaLayout>> = Vec::new();
        qsa.try_reserve_exact(split.all_q).map_err(|_| Error::HostAllocation)?;
        qsa.resize_with(split.all_q, || None);
        for j in 0..split.qsa_alloc {
            let offset = if j == 0 { 0 } else { add(s.first.charge, mul(j - 1, s.rest.charge)?)? };
            let price = if j == 0 { &s.first } else { &s.rest };
            let share = rope_share(&qsa, split.qsa_ord0, j)?;
            let at = split.qsa_ord0 + j;
            let shape = OriginalSessionShape { geometry: self.g, cells: self.cells, policy: self.p };
            qsa[at] = Some(qsa_carve(shape, at, arena.at(offset, price.charge)?, price, share)?);
        }
        Ok(qsa)
    }

    pub fn assemble(
        &self,
        (layers, split, sizes): ((usize, usize), &Split, &Sizes),
        carved: Carved,
    ) -> Result<OriginalSessionLayout> {
        let arrays = self.span_arrays(sizes, &carved)?;
        Ok(OriginalSessionLayout {
            geometry: self.g,
            policy: self.p,
            max_cells: self.cells,
            k: self.k,
            layer_lo: layers.0,
            layer_hi: layers.1,
            qsa_ord0: split.qsa_ord0,
            qsa_alloc: split.qsa_alloc,
            gdn_ord0: split.gdn_ord0,
            gdn_alloc: split.gdn_alloc,
            session_bytes: sizes.session_bytes,
            init_used: carved.used,
            gdn: arrays.gdn,
            gdn_state: carved.gdn_state,
            qsa_state_arena: carved.qsa_state_arena,
            qsa: carved.qsa,
            qsa_buffers: arrays.qsa_buffers,
            moe: arrays.moe,
            block: arrays.block,
            gr: arrays.gr,
            ple_hist: carved.ple_hist,
        })
    }
    /// The per-role span arrays inside the carved regions (block and gr first, as the Original resolves them).
    fn span_arrays(&self, sizes: &Sizes, carved: &Carved) -> Result<SpanArrays> {
        let g = self.g;
        let block = parts(carved.ba, g.block_parts()?)?;
        let gr = parts(block[7], g.gr_parts()?)?;
        Ok(SpanArrays {
            gdn: parts(carved.ga, sizes.gp)?,
            qsa_buffers: parts(carved.qa, g.qsa_scratch_parts(self.cells)?)?,
            moe: parts(carved.ma, sizes.mp)?,
            block,
            gr,
        })
    }
}

/// The five per-role span arrays of a layout.
struct SpanArrays {
    gdn: [OriginalSessionSpan; 16],
    qsa_buffers: [OriginalSessionSpan; 18],
    moe: [OriginalSessionSpan; 9],
    block: [OriginalSessionSpan; 8],
    gr: [OriginalSessionSpan; 5],
}

/// The primary state's RoPE spans for every later state (`None` for the primary itself).
fn rope_share(
    qsa: &[Option<OriginalSessionQsaLayout>],
    qsa_ord0: usize,
    j: usize,
) -> Result<Option<(OriginalSessionSpan, OriginalSessionSpan)>> {
    if j == 0 {
        return Ok(None);
    }
    let primary = qsa[qsa_ord0].as_ref().ok_or(Error::InvalidQwenShape)?;
    Ok(Some((primary.cos, primary.sin)))
}
