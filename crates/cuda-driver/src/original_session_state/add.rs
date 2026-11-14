//! Byte-size model of an Original session: checked arithmetic helpers, the OriginalSessionGeometry dimensions and
//! the sizes of the GDN, GR, MoE, block and QSA scratch regions, plus the span and cursor helpers that carve an arena.

use super::{Cursor, Error, OriginalSessionGeometry, OriginalSessionQsaLayout, OriginalSessionSpan, Result};

pub(super) fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::InvalidSize)
}
pub(super) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::InvalidSize)
}
pub(super) fn product(v: &[usize]) -> Result<usize> {
    v.iter().try_fold(1usize, |n, &v| mul(n, v))
}
pub(super) fn align(n: usize, a: usize) -> Result<usize> {
    Ok(add(n, a - 1)? / a * a)
}
pub(super) fn q8k(n: usize) -> Result<usize> {
    mul(n / 256, 292)
}
pub(super) fn sum(v: &[usize]) -> Result<usize> {
    v.iter().try_fold(0usize, |n, &v| add(n, v))
}
pub(super) fn sum16(v: &[usize]) -> Result<usize> {
    v.iter().try_fold(0usize, |n, &v| add(n, align(v, 16)?))
}
impl OriginalSessionGeometry {
    pub(crate) fn original() -> Self {
        Self {
            n_embd: 2560,
            n_layers: 48,
            qsa_interval: 4,
            state_size: 128,
            value_heads: 48,
            conv_width: 4,
            conv_channels: 10240,
            value_dim: 6144,
            heads: 24,
            kv_heads: 2,
            head_dim: 256,
            index_heads: 4,
            index_dim: 128,
            hc: 4,
            hc_lr: 320,
            experts: 512,
            n_ff: 640,
        }
    }
    fn dimensions(self) -> [usize; 17] {
        [
            self.n_embd,
            self.n_layers,
            self.qsa_interval,
            self.state_size,
            self.value_heads,
            self.conv_width,
            self.conv_channels,
            self.value_dim,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.index_heads,
            self.index_dim,
            self.hc,
            self.hc_lr,
            self.experts,
            self.n_ff,
        ]
    }
    pub(super) fn validate(self) -> Result<()> {
        if self.dimensions().contains(&0) || self.conv_width < 1 {
            return Err(Error::InvalidQwenShape);
        }
        // The actual linked split-K scratch kernel has HD=256, CHUNK=64.
        if self.head_dim != 256 {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(())
    }
    pub(super) fn recurrence_bytes(self) -> Result<usize> {
        product(&[self.state_size, self.value_heads, self.state_size, 4])
    }
    pub(super) fn history_bytes(self) -> Result<usize> {
        product(&[self.conv_channels, self.conv_width - 1, 4])
    }
    pub(super) fn state_bytes(self) -> Result<usize> {
        add(self.recurrence_bytes()?, self.history_bytes()?)
    }
    pub(super) fn gdn_parts(self) -> Result<[usize; 16]> {
        let first = self.gdn_parts_first()?;
        let second = self.gdn_parts_second()?;
        Ok(concat_halves(first, second))
    }
    fn gdn_parts_first(self) -> Result<[usize; 8]> {
        Ok([
            q8k(self.n_embd)?,
            mul(self.n_embd / 32, 34)?,
            mul(self.n_embd, 2)?,
            mul(self.conv_channels, 4)?,
            mul(self.conv_channels, 4)?,
            mul(self.conv_channels, 4)?,
            mul(self.value_heads, 4)?,
            mul(self.value_heads, 4)?,
        ])
    }
    fn gdn_parts_second(self) -> Result<[usize; 8]> {
        Ok([
            mul(self.value_heads, 4)?,
            product(&[self.value_heads, self.state_size, 4])?,
            mul(self.value_dim, 4)?,
            mul(self.value_dim, 4)?,
            q8k(self.value_dim)?,
            mul(self.value_dim / 32, 34)?,
            self.recurrence_bytes()?,
            self.history_bytes()?,
        ])
    }
    pub(super) fn gr_parts(self) -> Result<[usize; 5]> {
        let n = mul(self.hc, self.n_embd)?;
        Ok([mul(n, 4)?, mul(n, 2)?, mul(self.hc_lr, 2)?, mul(n, 4)?, mul(self.hc_lr, 4)?])
    }
    pub(super) fn shared_bytes(self) -> Result<usize> {
        sum(&[
            mul(align(mul(self.n_ff, 4)?, 16)?, 2)?,
            align(mul(self.n_ff / 32, 34)?, 16)?,
            align(q8k(self.n_ff)?, 16)?,
            32,
        ])
    }
    pub(super) fn moe_parts(self, k: usize) -> Result<[usize; 9]> {
        Ok([
            mul(self.n_embd, 2)?,
            mul(self.n_embd, 2)?,
            mul(self.experts, 4)?,
            mul(k, 4)?,
            mul(k, 4)?,
            mul(self.n_embd, 4)?,
            self.shared_bytes()?,
            mul(self.n_embd / 32, 34)?,
            q8k(self.n_embd)?,
        ])
    }
    pub(super) fn block_parts(self) -> Result<[usize; 8]> {
        Ok([
            product(&[self.hc, self.n_embd, 4])?,
            mul(self.n_embd, 4)?,
            mul(self.n_embd, 4)?,
            mul(self.hc, 4)?,
            mul(self.hc, 4)?,
            mul(self.hc, 4)?,
            q8k(self.n_embd)?,
            sum16(&self.gr_parts()?)?,
        ])
    }
    pub(super) fn block_charge(self) -> Result<usize> {
        let p = self.block_parts()?;
        add(align(add(sum(&p)?, 32)?, 16)?, 256)
    }
    pub(super) fn qsa_scratch_parts(self, cells: usize) -> Result<[usize; 18]> {
        let dims = self.qsa_scratch_dims(cells)?;
        let first = self.qsa_scratch_first(&dims)?;
        let second = qsa_scratch_second(&dims)?;
        Ok(concat_halves(first, second))
    }
    fn qsa_scratch_dims(self, cells: usize) -> Result<QsaScratchDims> {
        let cap = 2051usize;
        let q = mul(self.heads, self.head_dim)?;
        let kv = mul(self.kv_heads, self.head_dim)?;
        let attn = add(product(&[cap.div_ceil(64), self.heads, 258])?, 64)?;
        Ok(QsaScratchDims { cells, cap, q, kv, attn, cap_kv_half: mul(mul(cap, kv)?, 2)? })
    }
    fn qsa_scratch_first(self, d: &QsaScratchDims) -> Result<[usize; 9]> {
        Ok([
            q8k(self.n_embd)?,
            mul(self.n_embd / 32, 34)?,
            mul(self.n_embd, 2)?,
            mul(d.q, 8)?,
            mul(d.q, 4)?,
            mul(d.kv, 4)?,
            mul(d.kv, 4)?,
            mul(self.index_dim, 4)?,
            product(&[self.index_heads, self.index_dim, 4])?,
        ])
    }
    pub(super) fn qsa_scratch_charge(self, cells: usize) -> Result<usize> {
        add(align(add(sum(&self.qsa_scratch_parts(cells)?)?, 16)?, 16)?, 256)
    }
}
/// The sizes shared by the two halves of the split-K scratch layout.
struct QsaScratchDims {
    cells: usize,
    cap: usize,
    q: usize,
    kv: usize,
    attn: usize,
    cap_kv_half: usize,
}
fn qsa_scratch_second(d: &QsaScratchDims) -> Result<[usize; 9]> {
    Ok([
        mul(d.cells, 4)?,
        mul(d.cap, 4)?,
        d.cap_kv_half,
        d.cap_kv_half,
        mul(d.q, 4)?,
        mul(d.q, 2)?,
        mul(d.q, 4)?,
        q8k(d.q)?,
        mul(d.attn, 4)?,
    ])
}
/// `first` followed by `second` as one array (`T` is `2 * H`).
fn concat_halves<const H: usize, const T: usize>(first: [usize; H], second: [usize; H]) -> [usize; T] {
    let mut out = [0usize; T];
    out[..H].copy_from_slice(&first);
    out[H..].copy_from_slice(&second);
    out
}
impl OriginalSessionSpan {
    pub(crate) fn end(self) -> Result<usize> {
        add(self.offset, self.bytes)
    }
    pub(super) fn at(self, relative: usize, bytes: usize) -> Result<Self> {
        if add(relative, bytes)? > self.bytes {
            return Err(Error::InvalidSize);
        }
        Ok(Self { offset: add(self.offset, relative)?, bytes })
    }
}
impl OriginalSessionQsaLayout {
    pub(crate) fn span(&self, name: &str) -> Result<OriginalSessionSpan> {
        self.regions.iter().find_map(|(n, s)| (*n == name).then_some(*s)).ok_or(Error::InvalidQwenShape)
    }
}
impl Cursor {
    pub(super) fn take(&mut self, bytes: usize, a: usize) -> Result<OriginalSessionSpan> {
        let s = OriginalSessionSpan { offset: add(self.base, self.used)?, bytes };
        self.used = align(add(self.used, bytes)?, a)?;
        Ok(s)
    }
}
pub(super) fn parts<const N: usize>(arena: OriginalSessionSpan, bytes: [usize; N]) -> Result<[OriginalSessionSpan; N]> {
    let mut c = Cursor { base: arena.offset, used: 0 };
    let mut out = [OriginalSessionSpan { offset: 0, bytes: 0 }; N];
    for (i, n) in bytes.into_iter().enumerate() {
        out[i] = c.take(n, 16)?;
    }
    if c.used > arena.bytes {
        return Err(Error::InvalidSize);
    }
    Ok(out)
}
