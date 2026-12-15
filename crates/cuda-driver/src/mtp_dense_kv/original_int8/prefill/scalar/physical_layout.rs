//! Physical `MtpDrafter::load` arena contract.
//!
//! The order below is the literal `Bump::take` order in
//! `Strata 41cf05a0, src/core/mtp.cpp`.  Keep this independent from the smaller
//! prefix and tail views: those views borrow spans of this one allocation.
use super::{DeviceBuffer, DraftShape, Error, Result, Scratch};
use crate::ffi::BufferHandle;

const ALIGN: usize = 256;
const MAX_T: usize = 8;
const WINDOW: usize = 32768;
/// Bytes of one row of the position table: 24 words of the rope's section positions, the same for every model.
pub(super) const POS_ROW_BYTES: usize = 96;
const CHUNKS: usize = 512;

fn aligned(n: usize) -> Result<usize> {
    n.checked_add(ALIGN - 1).map(|n| n & !(ALIGN - 1)).ok_or(Error::InvalidSize)
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::InvalidSize)
}

/// The token-count products shared by the arena roles, in the order the roles are carved.
#[derive(Clone, Copy)]
struct Dims {
    shape: DraftShape,
    t: usize,
    tn: usize,
    thc: usize,
}

impl Dims {
    fn new(t: usize, shape: DraftShape) -> Result<Self> {
        let tn = product(t, shape.n)?;
        let thc = product(tn, shape.hc)?;
        Ok(Self { shape, t, tn, thc })
    }

    /// All 48 role sizes, in the literal `Bump::take` order.
    fn sizes(self) -> Result<[usize; 48]> {
        let (head, state, attn_in, attn_out, moe, hits) =
            (self.head()?, self.state()?, self.attn_in()?, self.attn_out()?, self.moe()?, self.hits()?);
        let mut sizes = [0; 48];
        let parts: [&[usize]; 6] = [&head, &state, &attn_in, &attn_out, &moe, &hits];
        for (slot, size) in sizes.iter_mut().zip(parts.into_iter().flatten()) {
            *slot = *size;
        }
        Ok(sizes)
    }

    /// Roles 0..=4: tok_, step_ (2*T rows, four i32s), pos_ (2*T rows), row_, ident_.
    fn head(self) -> Result<[usize; 5]> {
        let t = self.t;
        Ok([product(t, 4)?, product(t, 32)?, product(t, 2 * POS_ROW_BYTES)?, 16, product(product(t, WINDOW)?, 4)?])
    }

    /// Roles 5..=19: Rin_, R_, emb_, en_, e2_, hn_, h2_, mixed_, inj_, inj2_, lo_, rs_, bo_, xn_, xq_.
    fn state(self) -> Result<[usize; 15]> {
        let (t, tn, thc) = (self.t, self.tn, self.thc);
        let (hc, lr) = (self.shape.hc, self.shape.hc_lr);
        let q8_rows = product(self.shape.attention_width() / 32, MAX_T)?;
        let q8 = product(q8_rows, 36)?; // eight attention-width rows
        Ok([
            thc * 4,
            thc * 4,
            tn * 4,
            tn * 4,
            tn * 4,
            thc * 4,
            thc * 4,
            tn * 4,
            product(t, hc * 4)?,
            product(t, hc * 4)?,
            product(t, lr * 4)?,
            product(t, hc * 4)?,
            tn * 4,
            thc * 4,
            q8,
        ])
    }

    /// Roles 20..=25: qfull_, qcur_, kcur_, vcur_, attn_, attn32_.
    fn attn_in(self) -> Result<[usize; 6]> {
        let t = self.t;
        let s = &self.shape;
        Ok([
            product(t, s.query_rows() * 4)?,
            product(t, s.attention_width() * 4)?,
            product(t, s.kv_width() * 4)?,
            product(t, s.kv_width() * 4)?,
            product(t, s.attention_width() * 4)?,
            product(t, s.attention_width() * 4)?,
        ])
    }

    /// Roles 26..=29: attn_scratch_, logits_, w_, ids_.
    fn attn_out(self) -> Result<[usize; 4]> {
        let t = self.t;
        let s = &self.shape;
        Ok([
            product(product(CHUNKS, s.heads)?, (s.head_dim + 2) * 4)?,
            product(product(t, s.experts)?, 4)?,
            product(product(t, s.experts_used)?, 4)?,
            product(product(t, s.experts_used)?, 4)?,
        ])
    }

    /// Roles 30..=37: shared_, parts_, y_, sample_, hit_slot_, hit_dst_, hit_count_, grp_ptr_.
    fn moe(self) -> Result<[usize; 8]> {
        let (t, tn) = (self.t, self.tn);
        let used = self.shape.experts_used;
        Ok([
            tn * 4,
            product(product(t, used)?, tn * 4)?,
            tn * 4,
            tn * 4,
            product(product(t, used)?, 4)?,
            product(product(t, used)?, 4)?,
            16,
            product(product(t, used)?, 8)?,
        ])
    }

    /// Roles 38..=47: grp_start_, grp_counts_, hit_xq_, hit_xs_, hit_scratch_, sh_scratch_, x_bf16_, out_ids_,
    /// probs_, dummy_inj_.
    fn hits(self) -> Result<[usize; 10]> {
        let t = self.t;
        let s = &self.shape;
        let blocks = s.n / 32;
        Ok([
            product(t * s.experts_used + 1, 4)?,
            16,
            product(t, blocks * 34)?,
            product(t, blocks * 4)?,
            hit_scratch_bytes(s)?,
            4 * s.hc_width(),
            s.n * 2,
            product(t + 4, 4)?,
            product(t + 4, 4)?,
            s.hc * 4,
        ])
    }
}

/// `moe_hit_grouped_scratch_bytes(used, n, ...)` in the upstream full-row path: gate and up rows of every hit, their
/// Q8_0 hidden rows and sums, and the input block scales.  The full path is explicitly one row at a time.
pub(super) fn hit_scratch_bytes(s: &DraftShape) -> Result<usize> {
    let hidden_blocks = s.experts_used * (s.ff / 32);
    Ok(s.experts_used * 2 * s.ff * 4 + aligned(hidden_blocks * 34)? + 2 * aligned(hidden_blocks * 4)? + (s.n / 32) * 4)
}

/// TailLayout index -> (MtpDrafter role, byte offset); `None` where the tail has no carved span.
const FULL_ROLES: [Option<(usize, usize)>; 36] = [
    Some((20, 0)),
    Some((21, 0)),
    Some((24, 0)),
    Some((25, 0)),
    Some((17, 0)),
    Some((27, 0)),
    Some((28, 0)),
    Some((29, 0)),
    // 8 hit_dst, 9 parts, 10 hit_slot: the order `plan` hands moe_group
    // (hit_dst, hit_slot) and moe_grouped_s2/combine (parts).
    Some((35, 0)),
    Some((31, 0)),
    Some((34, 0)),
    Some((30, 0)),
    Some((37, 0)),
    Some((38, 0)),
    Some((39, 0)),
    Some((40, 0)),
    Some((41, 0)),
    Some((42, 0)),
    Some((43, 0)),
    Some((43, 2560)),
    Some((14, 0)),
    Some((43, 5120)),
    Some((43, 7680)),
    Some((44, 0)),
    Some((33, 0)),
    None,
    None,
    None,
    None,
    None,
    None,
    Some((1, 0)),
    Some((2, 0)),
    Some((3, 0)),
    Some((45, 0)),
    Some((46, 0)),
];

/// Aligned offset of every role and the total bytes of the arena.
fn place(sizes: &[usize; 48]) -> Result<([usize; 48], usize)> {
    let mut offsets = [0; 48];
    let mut bytes: usize = 0;
    for (i, size) in sizes.iter().copied().enumerate() {
        offsets[i] = bytes;
        bytes = bytes.checked_add(aligned(size)?).ok_or(Error::InvalidSize)?;
    }
    Ok((offsets, bytes))
}

/// One owned device arena shared by the original prefix and full MTP paths.
#[derive(Clone)]
pub(super) struct Layout {
    pub(super) shape: DraftShape,
    pub(super) t: usize,
    pub(super) cap: usize,
    pub(super) sizes: [usize; 48],
    pub(super) offsets: [usize; 48],
    pub(super) bytes: usize,
}

impl Layout {
    pub(super) fn new(t: usize, shape: DraftShape) -> Result<Self> {
        if !(1..=MAX_T).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = Dims::new(t, shape)?.sizes()?;
        let (offsets, bytes) = place(&sizes)?;
        Ok(Self { shape, t, cap: WINDOW, sizes, offsets, bytes })
    }

    pub(super) fn span<'ctx>(
        &self,
        bank: &DeviceBuffer<'ctx>,
        role: usize,
        offset: usize,
        bytes: usize,
    ) -> Result<BufferHandle> {
        let size = *self.sizes.get(role).ok_or(Error::InvalidSize)?;
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > size) {
            return Err(Error::InvalidSize);
        }
        let start = self.offsets[role].checked_add(offset).ok_or(Error::InvalidSize)?;
        bank.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(bank.bytes, start, bytes)
    }

    /// Maps TailLayout's legacy indices onto their literal MtpDrafter roles.
    pub(super) fn full_role(index: usize) -> Option<(usize, usize)> {
        FULL_ROLES.get(index).copied().flatten()
    }

    pub(super) fn scalar(&self) -> Scratch {
        // Index 10 is the attention hyper-connection's injection: Original `inj_`
        // (role 13). Role 14 (`inj2_`) is the MLP half's, which the tail owns
        // (`full_role(20)`); sharing it raced inject_out against inj_prev.
        let roles = [5usize, 6, 7, 8, 9, 10, 11, 18, 15, 16, 13, 12, 0, 1, 2, 19];
        let mut sizes = [0; 16];
        let mut offsets = [0; 16];
        for (out, role) in roles.into_iter().enumerate() {
            sizes[out] = self.sizes[role];
            offsets[out] = self.offsets[role];
        }
        Scratch { sizes, offsets, bytes: self.bytes }
    }

    /// Separately-owned full-path buffers which the upstream carve keeps live
    /// but that legacy TailLayout cannot view as a single borrowed span.
    pub(super) fn extra_sizes(shape: &DraftShape, vocab: usize, t: usize, coupled: bool) -> Result<[usize; 7]> {
        if vocab == 0 || vocab > 262144 || !(1..=MAX_T).contains(&t) {
            return Err(Error::InvalidSize);
        }
        Ok([
            64 * 4,
            4 * shape.hc_width(),
            2 * shape.hc_lr,
            if coupled { 64 } else { 0 },
            if coupled { product(4096 + t, 4)? } else { 0 },
            if coupled { product(vocab.div_ceil(4096), 64 * 8)? } else { 0 },
            product(vocab, 4)?,
        ])
    }
}

/// Shared host-record capacity.  Allocation and CUDA mapping are owned by the
/// platform adapters; this records the exact requested byte count.
pub(super) struct Records {
    host: usize,
    alias: u64,
    bytes: usize,
}

impl Records {
    pub(super) fn borrowed(host: usize, alias: u64, bytes: usize) -> Result<Self> {
        if host == 0 || alias == 0 || !host.is_multiple_of(ALIGN) || !alias.is_multiple_of(ALIGN as u64) {
            return Err(Error::InvalidDriverValue("mapped-host-alignment"));
        }
        Ok(Self { host, alias, bytes })
    }

    pub(super) fn range(&self, offset: usize, bytes: usize) -> Result<usize> {
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(Error::InvalidSize);
        }
        self.host.checked_add(offset).ok_or(Error::InvalidSize)
    }

    pub(super) fn address(&self, offset: usize, bytes: usize) -> Result<u64> {
        self.range(offset, bytes)?;
        self.alias.checked_add(offset as u64).ok_or(Error::InvalidSize)
    }

    pub(super) fn planned_bytes(shape: &DraftShape, t: usize, coupled: bool) -> Result<usize> {
        if !(1..=MAX_T).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let records = t
            .checked_mul(236)
            .and_then(|n| n.checked_add(384))
            .and_then(|n| if coupled { n.checked_add(64 + 4096 * 4) } else { Some(n) })
            .ok_or(Error::InvalidSize)?;
        aligned(records)?.checked_add(product(t, 4 * shape.hc_width())?).ok_or(Error::InvalidSize)
    }
}

#[cfg(test)]
mod tests;
