//! Physical `MtpDrafter::load` arena contract.
//!
//! The order below is the literal `Bump::take` order in
//! `engine/strata/src/core/mtp.cpp`.  Keep this independent from the smaller
//! prefix and tail views: those views borrow spans of this one allocation.
use super::{DeviceBuffer, Error, Result, Scratch};
use crate::ffi::BufferHandle;

const ALIGN: usize = 256;
const MAX_T: usize = 8;
const EMBED: usize = 2560;
const HC: usize = 4;
const HEADS: usize = 24;
const HEAD_DIM: usize = 256;
const KV_HEADS: usize = 2;
const EXPERTS: usize = 512;
const TOP_K: usize = 10;
const WINDOW: usize = 32768;
const CHUNKS: usize = 512;

fn aligned(n: usize) -> Result<usize> {
    n.checked_add(ALIGN - 1)
        .map(|n| n & !(ALIGN - 1))
        .ok_or(Error::InvalidSize)
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::InvalidSize)
}

/// One owned device arena shared by the original prefix and full MTP paths.
#[derive(Clone)]
pub(super) struct Layout {
    pub(super) t: usize,
    pub(super) cap: usize,
    pub(super) sizes: [usize; 48],
    pub(super) offsets: [usize; 48],
    pub(super) bytes: usize,
}

impl Layout {
    pub(super) fn new(t: usize) -> Result<Self> {
        if !(1..=MAX_T).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let tn = product(t, EMBED)?;
        let thc = product(tn, HC)?;
        let q8_rows = product(HEADS * HEAD_DIM / 32, MAX_T)?;
        let q8 = product(q8_rows, 36)?;
        let attention_scratch = product(product(CHUNKS, HEADS)?, 258 * 4)?;
        // `moe_hit_grouped_scratch_bytes(10, 2560, ...)` in the upstream
        // full-row path.  The full path is explicitly one row at a time.
        let hit_scratch =
            10 * 1280 * 4 + aligned(10 * 20 * 34)? + 2 * aligned(10 * 20 * 4)? + 80 * 4;
        let sizes = [
            product(t, 4)?,                        // tok_
            product(t, 32)?,                       // step_ (2*T rows, four i32s)
            product(t, HEADS * 8)?,                // pos_ (2*T rows)
            16,                                    // row_
            product(product(t, WINDOW)?, 4)?,      // ident_
            thc * 4,                               // Rin_
            thc * 4,                               // R_
            tn * 4,                                // emb_
            tn * 4,                                // en_
            tn * 4,                                // e2_
            thc * 4,                               // hn_
            thc * 4,                               // h2_
            tn * 4,                                // mixed_
            product(t, HC * 4)?,                   // inj_
            product(t, HC * 4)?,                   // inj2_
            product(t, 320 * 4)?,                  // lo_
            product(t, HC * 4)?,                   // rs_
            tn * 4,                                // bo_
            thc * 4,                               // xn_
            q8,                                    // xq_, eight 6144-wide rows
            product(t, HEADS * 2 * HEAD_DIM * 4)?, // qfull_
            product(t, HEADS * HEAD_DIM * 4)?,     // qcur_
            product(t, KV_HEADS * HEAD_DIM * 4)?,  // kcur_
            product(t, KV_HEADS * HEAD_DIM * 4)?,  // vcur_
            product(t, HEADS * HEAD_DIM * 4)?,     // attn_
            product(t, HEADS * HEAD_DIM * 4)?,     // attn32_
            attention_scratch,                     // attn_scratch_
            product(product(t, EXPERTS)?, 4)?,     // logits_
            product(product(t, TOP_K)?, 4)?,       // w_
            product(product(t, TOP_K)?, 4)?,       // ids_
            tn * 4,                                // shared_
            product(product(t, TOP_K)?, tn * 4)?,  // parts_
            tn * 4,                                // y_
            tn * 4,                                // sample_
            product(product(t, TOP_K)?, 4)?,       // hit_slot_
            product(product(t, TOP_K)?, 4)?,       // hit_dst_
            16,                                    // hit_count_
            product(product(t, TOP_K)?, 8)?,       // grp_ptr_
            product(t * TOP_K + 1, 4)?,            // grp_start_
            16,                                    // grp_counts_
            product(t, 80 * 34)?,                  // hit_xq_
            product(t, 80 * 4)?,                   // hit_xs_
            hit_scratch,                           // hit_scratch_
            40960,                                 // sh_scratch_
            EMBED * 2,                             // x_bf16_
            product(t + 4, 4)?,                    // out_ids_
            product(t + 4, 4)?,                    // probs_
            HC * 4,                                // dummy_inj_
        ];
        let mut offsets = [0; 48];
        let mut bytes: usize = 0;
        for (i, size) in sizes.iter().copied().enumerate() {
            offsets[i] = bytes;
            bytes = bytes
                .checked_add(aligned(size)?)
                .ok_or(Error::InvalidSize)?;
        }
        Ok(Self {
            t,
            cap: WINDOW,
            sizes,
            offsets,
            bytes,
        })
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
        let start = self.offsets[role]
            .checked_add(offset)
            .ok_or(Error::InvalidSize)?;
        bank.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(bank.bytes, start, bytes)
    }

    /// Maps TailLayout's legacy indices onto their literal MtpDrafter roles.
    pub(super) fn full_role(index: usize) -> Option<(usize, usize)> {
        const ROLES: [Option<(usize, usize)>; 36] = [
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
        ROLES.get(index).copied().flatten()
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
        Scratch {
            sizes,
            offsets,
            bytes: self.bytes,
        }
    }

    /// Separately-owned full-path buffers which the upstream carve keeps live
    /// but that legacy TailLayout cannot view as a single borrowed span.
    pub(super) fn extra_sizes(vocab: usize, t: usize, coupled: bool) -> Result<[usize; 7]> {
        if vocab == 0 || vocab > 262144 || !(1..=MAX_T).contains(&t) {
            return Err(Error::InvalidSize);
        }
        Ok([
            64 * 4,
            40960,
            640,
            if coupled { 64 } else { 0 },
            if coupled { product(4096 + t, 4)? } else { 0 },
            if coupled {
                product(vocab.div_ceil(4096), 64 * 8)?
            } else {
                0
            },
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
        if host == 0 || alias == 0 || host % ALIGN != 0 || alias % ALIGN as u64 != 0 {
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
        self.alias
            .checked_add(offset as u64)
            .ok_or(Error::InvalidSize)
    }

    pub(super) fn planned_bytes(t: usize, coupled: bool) -> Result<usize> {
        if !(1..=MAX_T).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let records = t
            .checked_mul(236)
            .and_then(|n| n.checked_add(384))
            .and_then(|n| {
                if coupled {
                    n.checked_add(64 + 4096 * 4)
                } else {
                    Some(n)
                }
            })
            .ok_or(Error::InvalidSize)?;
        aligned(records)?
            .checked_add(product(t, 40960)?)
            .ok_or(Error::InvalidSize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Records` is the ONLY bound the scalar view's raw `write` consults: a view holds no allocation of its own.
    #[test]
    fn records_borrow_rejects_null_and_unaligned_addresses() {
        assert!(Records::borrowed(0, 4096, 64).is_err());
        assert!(Records::borrowed(4096, 0, 64).is_err());
        assert!(Records::borrowed(4096 + 8, 4096, 64).is_err());
        assert!(Records::borrowed(4096, 4096 + 8, 64).is_err());
        assert!(Records::borrowed(4096, 8192, 64).is_ok());
    }

    #[test]
    fn records_range_is_exact_and_overflow_safe() {
        let r = Records::borrowed(4096, 8192, 1024).unwrap();
        assert_eq!(r.range(0, 1024), Ok(4096));
        assert_eq!(r.range(1023, 1), Ok(4096 + 1023));
        assert_eq!(r.range(0, 0), Err(Error::InvalidSize));
        assert_eq!(r.range(0, 1025), Err(Error::InvalidSize));
        assert_eq!(r.range(1024, 1), Err(Error::InvalidSize));
        assert_eq!(r.range(usize::MAX, 2), Err(Error::InvalidSize));
        assert_eq!(r.range(2, usize::MAX), Err(Error::InvalidSize));
        assert_eq!(r.address(512, 8), Ok(8192 + 512));
        assert_eq!(r.address(512, 513), Err(Error::InvalidSize));
    }

    #[test]
    fn records_address_arithmetic_never_wraps() {
        let host_top = usize::MAX & !(ALIGN - 1);
        let alias_top = !(ALIGN as u64 - 1);
        let r = Records::borrowed(host_top, alias_top, 1024).unwrap();
        assert_eq!(r.range(0, 8), Ok(host_top));
        assert_eq!(r.range(512, 8), Err(Error::InvalidSize));
        assert_eq!(r.address(0, 8), Ok(alias_top));
        assert_eq!(r.address(512, 8), Err(Error::InvalidSize));
    }

    #[test]
    fn planned_bytes_matches_the_mapped_owner_formula() {
        for t in 1..=MAX_T {
            for coupled in [false, true] {
                let records = t * 236 + 384 + if coupled { 64 + 4096 * 4 } else { 0 };
                assert_eq!(
                    Records::planned_bytes(t, coupled),
                    Ok(((records + 255) & !255) + t * 40960)
                );
            }
        }
        assert!(Records::planned_bytes(0, false).is_err());
        assert!(Records::planned_bytes(MAX_T + 1, true).is_err());
    }
}
