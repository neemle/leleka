//! Pure half of the Original `prefill/moe_mmq.cu` kernels `copy1_kernel`, `strata_q2_kernel` and `iota_kernel`
//! (CUDA source: `mmq_original_prefill_misc.cu`; `copy16_kernel` is `leleka_original_mmq_gather` in
//! `mmq_original_group_swiglu.cu`). Launch geometry, the `gather_native` aligned/unaligned decision, and a literal CPU
//! model of every kernel that the host shim executes against (oracle/drivers/misc_kernels.cpp, golden
//! `oracle/fixtures/misc_kernels_golden.json`).
//!
//! Strata Q2_0 expert blob layout (prefill/kernels.cu `blob_dequant_kernel`): gate/up codes `[1280][640 B]`, down codes
//! `[2560][160 B]`, gate/up scales `[1280][40]` f16, down scales `[2560][10]` f16 = 1,382,400 bytes. A GGUF Q2_0 block
//! is `{f16 d; 16 code bytes}` (18 bytes = 9 u16): the kernel writes `[scale, 8 u16 of codes]` per block.

pub const THREADS: u32 = 256;
pub const GU_ROWS: usize = 1280;
pub const D_ROWS: usize = 2560;
pub const GU_BLOCKS_PER_ROW: usize = 40;
pub const D_BLOCKS_PER_ROW: usize = 10;
pub const GU_BLOCKS: usize = GU_ROWS * GU_BLOCKS_PER_ROW;
pub const D_BLOCKS: usize = D_ROWS * D_BLOCKS_PER_ROW;
/// u16 words per GGUF Q2_0 block (scale + 16 code bytes).
pub const Q2_BLOCK_WORDS: usize = 9;
pub const O_D_CODES: usize = GU_ROWS * 640;
pub const O_GU_SC: usize = O_D_CODES + D_ROWS * 160;
pub const O_D_SC: usize = O_GU_SC + GU_BLOCKS * 2;
pub const LELEKA_Q2_BLOB_BYTES: usize = O_D_SC + D_BLOCKS * 2;

pub const ENTRY_COPY1: &str = "leleka_original_mmq_copy1";
pub const ENTRY_LELEKA_Q2: &str = "leleka_original_mmq_strata_q2";
pub const ENTRY_IOTA: &str = "leleka_original_mmq_iota";
pub const ENTRY_COPY16: &str = "leleka_original_mmq_gather";

/// `blocks(n)` of moe_mmq.cu: `(n + 255) / 256`.
pub fn blocks(n: i64) -> u32 {
    ((n + 255) / 256) as u32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherNative {
    /// `copy16_kernel` over `uint4` elements: `na` per gate/up half, `nc` for down.
    Copy16 { na: i64, nc: i64, blocks: u32 },
    /// `copy1_kernel` over bytes.
    Copy1 { na: i64, nc: i64, blocks: u32 },
}
/// The five device addresses of one `gather_native`: the three sources and the two destinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherAddrs {
    pub gate: u64,
    pub up: u64,
    pub down: u64,
    pub gu_dst: u64,
    pub d_dst: u64,
}
/// `gather_native(gate, up, gu_half_bytes, down, d_bytes, gu_dst, d_dst)`: every address and both byte counts
/// 16-aligned selects the `uint4` copy, otherwise the byte copy; grid `blocks(2 * na + nc)`.
pub fn gather_native_plan(addrs: GatherAddrs, gu_half_bytes: u64, d_bytes: u64) -> GatherNative {
    let GatherAddrs { gate, up, down, gu_dst, d_dst } = addrs;
    let a16 = (gate | up | down | gu_dst | d_dst | gu_half_bytes | d_bytes).is_multiple_of(16);
    if a16 {
        let (na, nc) = ((gu_half_bytes / 16) as i64, (d_bytes / 16) as i64);
        GatherNative::Copy16 { na, nc, blocks: blocks(2 * na + nc) }
    } else {
        let (na, nc) = (gu_half_bytes as i64, d_bytes as i64);
        GatherNative::Copy1 { na, nc, blocks: blocks(2 * na + nc) }
    }
}
/// Grid of `gather_strata_q2`: `blocks(1280 * 40 + 2560 * 10)`.
pub fn strata_q2_grid() -> u32 {
    blocks((GU_BLOCKS + D_BLOCKS) as i64)
}

/// Literal CPU model of `strata_q2_kernel` over every thread: returns `(gu, dn)` as u16 words,
/// `gu.len() == GU_BLOCKS * 9`, `dn.len() == D_BLOCKS * 9`.
pub fn strata_q2_convert(blob: &[u8]) -> Result<(Vec<u16>, Vec<u16>), &'static str> {
    if blob.len() != LELEKA_Q2_BLOB_BYTES {
        return Err("a Strata Q2_0 expert blob is 1,382,400 bytes");
    }
    let word = |byte: usize| u16::from_le_bytes([blob[byte], blob[byte + 1]]);
    let mut gu = vec![0u16; GU_BLOCKS * Q2_BLOCK_WORDS];
    let mut dn = vec![0u16; D_BLOCKS * Q2_BLOCK_WORDS];
    for i in 0..(GU_BLOCKS + D_BLOCKS) as i64 {
        let (codes, scale, out): (usize, usize, &mut [u16]) = if i < GU_BLOCKS as i64 {
            let (row, b) = ((i / 40) as usize, (i % 40) as usize);
            (row * 640 + b * 16, O_GU_SC + (row * 40 + b) * 2, &mut gu[(i as usize) * 9..(i as usize) * 9 + 9])
        } else {
            let j = i - GU_BLOCKS as i64;
            let (row, b) = ((j / 10) as usize, (j % 10) as usize);
            (
                O_D_CODES + row * 160 + b * 16,
                O_D_SC + (row * 10 + b) * 2,
                &mut dn[(j as usize) * 9..(j as usize) * 9 + 9],
            )
        };
        out[0] = word(scale);
        for k in 0..8 {
            out[1 + k] = word(codes + 2 * k);
        }
    }
    Ok((gu, dn))
}
/// `copy16_kernel` / `copy1_kernel` over all threads: gate then up land contiguously in `ab`, down in `c`.
pub fn gather_model(gate: &[u8], up: &[u8], down: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut ab = gate.to_vec();
    ab.extend_from_slice(up);
    (ab, down.to_vec())
}
/// `iota_kernel`.
pub fn iota_model(n: usize) -> Vec<i32> {
    (0..n as i32).collect()
}

/// FNV-1a 64 of pinned.cu (`fnv1a64`) with the seed constant exactly as written there.
pub fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    bytes.iter().fold(seed, |h, b| (h ^ u64::from(*b)).wrapping_mul(1_099_511_628_211))
}
pub const FNV_SEED: u64 = 1_469_598_103_934_665_603;
/// The deterministic byte stream both the C++ shim driver and the tests fill buffers with.
pub fn lcg_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (x >> 56) as u8
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn golden() -> Value {
        serde_json::from_str(driver_source!("oracle/fixtures/misc_kernels_golden.json")).unwrap()
    }
    fn hex(v: &Value) -> u64 {
        u64::from_str_radix(v.as_str().unwrap(), 16).unwrap()
    }
    fn words_to_bytes(w: &[u16]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn blob_geometry_is_the_1382400_byte_pack_expert() {
        assert_eq!(LELEKA_Q2_BLOB_BYTES, 1_382_400);
        assert_eq!(O_D_CODES, 819_200);
        assert_eq!(O_GU_SC, 1_228_800);
        assert_eq!(O_D_SC, 1_331_200);
        assert_eq!(GU_BLOCKS, 51_200);
        assert_eq!(D_BLOCKS, 25_600);
        assert_eq!(strata_q2_grid(), 300);
        assert_eq!(blocks(0), 0);
        assert_eq!(blocks(1), 1);
        assert_eq!(blocks(256), 1);
        assert_eq!(blocks(257), 2);
    }

    #[test]
    fn gather_native_picks_the_copy_width_like_the_original() {
        let g = |gate, up, half, down, d, gu_dst, d_dst| {
            gather_native_plan(GatherAddrs { gate, up, down, gu_dst, d_dst }, half, d)
        };
        // Q2_0 expert of the IQ packs: gate/up half 1280/2 rows... aligned everywhere: uint4 copy
        assert_eq!(
            g(0x1000, 0x2000, 640 * 1280, 0x3000, 2560 * 160, 0x4000, 0x5000),
            GatherNative::Copy16 { na: 51_200, nc: 25_600, blocks: blocks(2 * 51_200 + 25_600) }
        );
        // one misaligned address or byte count falls to the byte copy
        for bad in 0..7 {
            let mut a = [0x1000u64, 0x2000, 640 * 1280, 0x3000, 2560 * 160, 0x4000, 0x5000];
            a[bad] += 8;
            let plan = g(a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
            assert!(matches!(plan, GatherNative::Copy1 { .. }), "{bad}");
        }
        assert_eq!(g(1, 2, 3, 4, 5, 6, 7), GatherNative::Copy1 { na: 3, nc: 5, blocks: 1 });
    }

    /// The Strata Q2 conversion of the golden blob: hashes, then block 0 of gate/up and the last block of down.
    fn assert_strata_q2_golden(g: &Value) {
        let q = &g["strata_q2"];
        let blob = lcg_bytes(hex(&q["seed"]), LELEKA_Q2_BLOB_BYTES);
        assert_eq!(fnv1a64(&blob, FNV_SEED), hex(&q["blob_hash"]), "the test input is the driver's input");
        let (gu, dn) = strata_q2_convert(&blob).unwrap();
        assert_eq!(fnv1a64(&words_to_bytes(&gu), FNV_SEED), hex(&q["gu_hash"]));
        assert_eq!(fnv1a64(&words_to_bytes(&dn), FNV_SEED), hex(&q["dn_hash"]));
        // structure independent of the hash: block 0 of gate/up and the last block of down
        assert_eq!(gu[0], u16::from_le_bytes([blob[O_GU_SC], blob[O_GU_SC + 1]]));
        assert_eq!(&words_to_bytes(&gu[1..9])[..], &blob[0..16]);
        let last = D_BLOCKS - 1;
        assert_eq!(dn[last * 9], u16::from_le_bytes([blob[O_D_SC + last * 2], blob[O_D_SC + last * 2 + 1]]));
        assert_eq!(
            &words_to_bytes(&dn[last * 9 + 1..last * 9 + 9])[..],
            &blob[O_D_CODES + 2559 * 160 + 9 * 16..O_D_CODES + 2559 * 160 + 10 * 16]
        );
    }
    /// The gather model on both copy widths.
    fn assert_gather_golden(g: &Value) {
        for (key, width) in [("copy16", 16usize), ("copy1", 1usize)] {
            let c = &g[key];
            let (na_bytes, nc_bytes) = (u64_of(&c["half_bytes"]) as usize, u64_of(&c["down_bytes"]) as usize);
            assert_eq!(na_bytes % width, 0);
            let gate = lcg_bytes(hex(&c["seed"]), na_bytes);
            let up = lcg_bytes(hex(&c["seed"]) ^ 1, na_bytes);
            let down = lcg_bytes(hex(&c["seed"]) ^ 2, nc_bytes);
            let (ab, cc) = gather_model(&gate, &up, &down);
            assert_eq!(fnv1a64(&ab, FNV_SEED), hex(&c["ab_hash"]), "{key}");
            assert_eq!(fnv1a64(&cc, FNV_SEED), hex(&c["c_hash"]), "{key}");
        }
    }
    fn assert_iota_golden(g: &Value) {
        let n = u64_of(&g["iota"]["n"]) as usize;
        let iota = iota_model(n);
        let bytes: Vec<u8> = iota.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(fnv1a64(&bytes, FNV_SEED), hex(&g["iota"]["hash"]));
        assert_eq!(g["iota"]["tail_untouched"], Value::Bool(true));
    }
    #[test]
    fn golden_kernels_executed_on_the_host_shim_match_the_literal_model() {
        let g = golden();
        assert_strata_q2_golden(&g);
        // gather (both widths) and iota
        assert_gather_golden(&g);
        assert_iota_golden(&g);
    }
    fn u64_of(v: &Value) -> u64 {
        v.as_u64().unwrap()
    }

    #[test]
    fn strata_q2_rejects_a_wrong_sized_blob() {
        assert!(strata_q2_convert(&[0u8; 100]).is_err());
        assert!(strata_q2_convert(&vec![0u8; LELEKA_Q2_BLOB_BYTES + 1]).is_err());
    }

    #[test]
    fn cuda_source_exports_the_names_the_host_uses() {
        let src = driver_source!("src/mmq_original_prefill_misc.cu");
        for name in [ENTRY_COPY1, ENTRY_LELEKA_Q2, ENTRY_IOTA] {
            assert!(src.contains(&format!("void {name}(")), "{name}");
        }
        assert!(driver_source!("src/mmq_original_group_swiglu.cu").contains(&format!("void {ENTRY_COPY16}(")));
        assert!(src.contains("constexpr size_t O_D_CODES = (size_t) 1280 * 640"));
    }
}
