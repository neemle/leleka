//! Launch planners of the S2 GEMV kernels (`plan_s2_gemv_quads`, `plan_s2_gemv_q8`, `plan_s2_gemv_fast`) and the host
//! models of their code decoding and summation order.
//! Apart from `s_form_planners`, which plans the S-form and split variants.

use super::{
    Codebook, Error, IQ4NL, Kernel, Launch, Plan, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, Q8K_BLOCK_BYTES, Q8K_BLOCK_ELEMS,
    S2_FAST_MAX_SHARED_HALVES, S2_QK, Weights, check_tpr, grid_for,
};

/// `s2_gemv_quads`: one block per row; the Original only checks `n_in % 4`.
pub fn plan_s2_gemv_quads(n_in: i64, n_out: i64, threads_per_row: i32) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s2_gemv_quads";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if n_in % 4 != 0 {
        return Err(Error::NInNotBlockMultiple { who: WHO, n_in, block: 4 });
    }
    check_tpr(WHO, threads_per_row)?;
    let grid = grid_for(WHO, n_out)?;
    Ok(Some(Plan {
        kernel: Kernel::S2GemvQuads,
        launch: Launch {
            grid: [grid, 1, 1],
            block: [threads_per_row as u32, 1, 1],
            dynamic_shared: threads_per_row as u32 * 4,
        },
        group_shift: 0,
    }))
}

/// `s2_gemv_q8`: S2 weights, `block_q8_0` activations; `n_in` a multiple of 64 (hence of 32).
pub fn plan_s2_gemv_q8(n_in: i64, n_out: i64, threads_per_row: i32) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s2_gemv_q8";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if n_in % 32 != 0 || n_in % S2_QK != 0 {
        return Err(Error::NInNotBlockMultiple { who: WHO, n_in, block: S2_QK });
    }
    check_tpr(WHO, threads_per_row)?;
    let grid = grid_for(WHO, n_out)?;
    Ok(Some(Plan {
        kernel: Kernel::S2GemvQ8,
        launch: Launch {
            grid: [grid, 1, 1],
            block: [threads_per_row as u32, 1, 1],
            dynamic_shared: threads_per_row as u32 * 4,
        },
        group_shift: 0,
    }))
}

/// `s2_gemv_fast` (measured negative in the Original; kept as the experiment record, not a fast path). The constant
/// code table is static in the PTX, so there is no `ensure_lut` step. Dynamic shared memory: `threads_per_row * 4`
/// plus, when `x` is staged, `4096 * 2` bytes in front.
pub fn plan_s2_gemv_fast(n_in: i64, n_out: i64, threads_per_row: i32, stage_x: bool) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s2_gemv_fast";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    fast_checks(WHO, n_in, (threads_per_row, stage_x))?;
    let grid = grid_for(WHO, n_out)?;
    let smem = if stage_x { S2_FAST_MAX_SHARED_HALVES as u32 * 2 } else { 0 } + threads_per_row as u32 * 4;
    Ok(Some(Plan {
        kernel: if stage_x { Kernel::S2GemvFastStaged } else { Kernel::S2GemvFastUnstaged },
        launch: Launch { grid: [grid, 1, 1], block: [threads_per_row as u32, 1, 1], dynamic_shared: smem },
        group_shift: 0,
    }))
}

/// `n_in` fits the quad and block sizes, the thread count is legal and a staged `x` fits the shared memory.
fn fast_checks(who: &'static str, n_in: i64, (threads_per_row, stage_x): (i32, bool)) -> Result<(), Error> {
    if n_in % 4 != 0 || n_in % S2_QK != 0 {
        return Err(Error::NInNotBlockMultiple { who, n_in, block: S2_QK });
    }
    check_tpr(who, threads_per_row)?;
    if stage_x && n_in > S2_FAST_MAX_SHARED_HALVES {
        return Err(Error::StagingLimit { n_in });
    }
    Ok(())
}

// ---- CPU models
// -------------------------------------------------------------------------------------------------------

/// binary16 bits to f32 (exact).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let man = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Code of element `e` of a row: `(c[e / per] >> ((e % per) * bits)) & mask`.
pub fn code_at(row_codes: &[u8], bits: u32, e: usize) -> u32 {
    let per = (8 / bits) as usize;
    ((row_codes[e / per] as u32) >> ((e % per) as u32 * bits)) & ((1u32 << bits) - 1)
}
/// Pack raw codes (each `< 2^bits`) little-endian within each byte.
pub fn pack_codes(raw: &[u8], bits: u32) -> Vec<u8> {
    let per = (8 / bits) as usize;
    let mut out = vec![0u8; raw.len() / per];
    for (e, &c) in raw.iter().enumerate() {
        out[e / per] |= c << ((e % per) as u32 * bits);
    }
    out
}
/// `decode_tbl`: the integer code mapped to a weight before scale/offset.
pub fn decode(code: u32, bias: i32, codebook: Codebook) -> f32 {
    match codebook {
        Codebook::Iq4Nl => IQ4NL[(code & 0x0f) as usize] as f32,
        Codebook::Affine => (code as i32 + bias) as f32,
    }
}

/// `block_q8_K` activation to f32 values (`d * q`, the single f32 multiply the kernels perform).
pub fn q8k_dequant(buf: &[u8], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let blk = &buf[(i / Q8K_BLOCK_ELEMS) * Q8K_BLOCK_BYTES..];
            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            d * (blk[4 + i % Q8K_BLOCK_ELEMS] as i8) as f32
        })
        .collect()
}
/// `block_q8_0` activation to f32 values.
pub fn q8_0_dequant(buf: &[u8], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let blk = &buf[(i / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES..];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            d * (blk[2 + i % Q8_0_BLOCK_ELEMS] as i8) as f32
        })
        .collect()
}
impl Weights<'_> {
    pub(super) fn per(&self) -> usize {
        (8 / self.form.code_bits) as usize
    }
    pub(super) fn row_codes(&self, o: usize) -> &[u8] {
        let n = self.n_in / self.per();
        &self.codes[o * n..(o + 1) * n]
    }
    /// `decode(code) * d + b` for element `e` of row `o`, exactly the kernels' expression (two roundings).
    pub(super) fn weight(&self, o: usize, e: usize) -> f32 {
        let g = o * (self.n_in / self.form.group_elems as usize) + e / self.form.group_elems as usize;
        let d = self.scales[g];
        let b = self.offset.map_or(0.0, |off| off[g]);
        decode(code_at(self.row_codes(o), self.form.code_bits as u32, e), self.form.code_bias, self.form.codebook) * d
            + b
    }
}

/// FP64 specification: `y[o] = sum_i w[o][i] * x[i]`.
pub fn reference_f64(w: &Weights, x: &[f32]) -> Vec<f64> {
    (0..w.n_out).map(|o| (0..w.n_in).map(|e| w.weight(o, e) as f64 * x[e] as f64).sum()).collect()
}
/// Literal model of `s_gemv_kernel` / `s2_gemv_kernel`: one accumulator, group by group.
pub fn naive_f32(w: &Weights, x: &[f32]) -> Vec<f32> {
    (0..w.n_out)
        .map(|o| {
            let mut acc = 0.0f32;
            for (e, xe) in x.iter().enumerate().take(w.n_in) {
                acc += w.weight(o, e) * xe;
            }
            acc
        })
        .collect()
}
/// Literal model of `s_gemv_split_kernel`: per thread a stride of QE=4 consecutive elements into four accumulators,
/// `(a0+a1)+(a2+a3)`, then the shared-memory tree `step = tpr/2 .. 1`.
pub fn split_f32(w: &Weights, x: &[f32], tpr: usize) -> Vec<f32> {
    const QE: usize = 4;
    (0..w.n_out)
        .map(|o| {
            let mut partial: Vec<f32> = (0..tpr)
                .map(|tid| {
                    let a = accumulate::<QE>(w, x, o, (tid * QE, tpr * QE));
                    (a[0] + a[1]) + (a[2] + a[3])
                })
                .collect();
            let mut step = tpr / 2;
            while step > 0 {
                for tid in 0..step {
                    partial[tid] += partial[tid + step];
                }
                step >>= 1;
            }
            partial[0]
        })
        .collect()
}
/// The `QE` accumulators of one thread: it takes `QE` consecutive elements at `first`, then every `stride` elements on;
/// a tail shorter than `QE` goes into the first accumulator.
fn accumulate<const QE: usize>(w: &Weights, x: &[f32], o: usize, (first, stride): (usize, usize)) -> [f32; QE] {
    let mut a = [0.0f32; QE];
    let mut i = first;
    while i + QE <= w.n_in {
        for k in 0..QE {
            a[k] += w.weight(o, i + k) * x[i + k];
        }
        i += stride;
    }
    while i < w.n_in {
        let mut k = 0;
        while k < QE && i + k < w.n_in {
            a[0] += w.weight(o, i + k) * x[i + k];
            k += 1;
        }
        i += stride;
    }
    a
}
/// Literal model of `s_gemv_q8_split_kernel` (warp per row): lane `l` takes 16 consecutive elements at `l*16 + 512*k`
/// into sixteen accumulators; `acc = (((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))) +
/// (((a8+a9)+(a10+a11))+((a12+a13)+(a14+a15)))`; lane 0 then reads the `__shfl_down_sync` tree with steps 16, 8, 4, 2,
/// 1. `act` holds the dequantised activations (`d * q`).
pub fn q8_split_f32(w: &Weights, act: &[f32]) -> Vec<f32> {
    const QE: usize = 16;
    (0..w.n_out)
        .map(|o| {
            let mut lanes: [f32; 32] = std::array::from_fn(|lane| {
                let a = accumulate::<QE>(w, act, o, (lane * QE, 32 * QE));
                (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])))
                    + (((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15])))
            });
            for step in [16usize, 8, 4, 2, 1] {
                let old = lanes;
                for l in 0..32 {
                    if l + step < 32 {
                        lanes[l] = old[l] + old[l + step];
                    }
                }
            }
            lanes[0]
        })
        .collect()
}
