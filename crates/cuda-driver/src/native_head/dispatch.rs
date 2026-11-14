//! Kernel dispatch of the native head projection: from the weight kind, token count and dispatch options picks the
//! kernel name, grid and block shape of the plain or IQ head kernels (column counts, rows divisor, mode).

use super::{Error, NativeHeadDispatch, Result};
pub(super) fn dispatch(
    kind: u32,
    n: usize,
    v: usize,
    t: usize,
    p: NativeHeadDispatch,
) -> Result<(&'static str, [u32; 3], [u32; 3], bool)> {
    if !(1..=8).contains(&t) {
        return Err(Error::InvalidQwenShape);
    }
    if matches!(kind, 7 | 16 | 17 | 18 | 21 | 22 | 29) {
        let name = iq_kernel_name(kind, iq_columns(kind, t, p))?;
        return Ok((name, [v.div_ceil(4) as u32, 1, 1], [32, 4, 1], true));
    }
    let (div, bpi) = kind_geometry(kind)?;
    let small = n / div < bpi;
    let upstream = t > 1 && !p.multi_exact;
    let name = head_kernel_name(kind, t, head_mode(t, small, upstream))?;
    let (grid, block) = head_launch_shape(v, t, small, upstream);
    Ok((name, grid, block, false))
}

fn head_launch_shape(v: usize, t: usize, small: bool, upstream: bool) -> ([u32; 3], [u32; 3]) {
    let rows = if upstream {
        2
    } else if small {
        4
    } else {
        1
    };
    let nw = if upstream && t > 4 { 2 } else { 4 };
    ([v.div_ceil(rows) as u32, 1, 1], [32, nw, 1])
}

/// Token-column count of the IQ head kernels (`0` selects the old kernel).
fn iq_columns(kind: u32, t: usize, p: NativeHeadDispatch) -> usize {
    let columns = if t == 1 {
        1
    } else if t == 2 {
        2
    } else if t <= 4 {
        4
    } else {
        8
    };
    if p.old_iq || kind == 7 { 0 } else { columns }
}

/// Rows divisor and blocks-per-item threshold of the plain head kernels by kind.
fn kind_geometry(kind: u32) -> Result<(usize, usize)> {
    const GEOMETRY: [(u32, usize, usize); 10] = [
        (2, 32, 64),
        (6, 32, 64),
        (8, 32, 32),
        (20, 32, 64),
        (11, 256, 8),
        (12, 256, 8),
        (13, 256, 8),
        (14, 256, 4),
        (23, 256, 16),
        (42, 64, 64),
    ];
    let row = GEOMETRY.iter().find(|(k, _, _)| *k == kind);
    row.map(|(_, div, bpi)| (*div, *bpi)).ok_or(Error::UnsupportedQwenOperation)
}

fn head_mode(t: usize, small: bool, upstream: bool) -> u32 {
    if t == 1 {
        if small { 0 } else { 1 }
    } else if upstream {
        2
    } else if small {
        3
    } else {
        4
    }
}

/// IQ kernel by kind and column count `0, 1, 2, 4, 8` (kind 7 has only the old kernel).
fn iq_kernel_name(kind: u32, columns: usize) -> Result<&'static str> {
    let slot = match columns {
        0 => 0,
        1 => 1,
        2 => 2,
        4 => 3,
        8 => 4,
        _ => return Err(Error::UnsupportedQwenOperation),
    };
    let names = IQ_NAMES.iter().find(|(k, _)| *k == kind).map(|(_, names)| *names);
    names.and_then(|names| names.get(slot)).copied().ok_or(Error::UnsupportedQwenOperation)
}

/// Head kernel by kind, token count and mode: slot `mode` for one token, else `2 + 3 * (t - 2) + (mode - 2)`.
fn head_kernel_name(kind: u32, t: usize, mode: u32) -> Result<&'static str> {
    let slot = match (t, mode) {
        (1, 0..=1) => mode as usize,
        (2..=8, 2..=4) => 2 + 3 * (t - 2) + (mode as usize - 2),
        _ => return Err(Error::UnsupportedQwenOperation),
    };
    let names = HEAD_NAMES.iter().find(|(k, _)| *k == kind).map(|(_, names)| names);
    names.map(|names| names[slot]).ok_or(Error::UnsupportedQwenOperation)
}

static IQ_NAMES: [(u32, &[&str]); 7] = [
    (7, &["head_i7_old"]),
    (16, &["head_i16_old", "head_i16_c1", "head_i16_c2", "head_i16_c4", "head_i16_c8"]),
    (17, &["head_i17_old", "head_i17_c1", "head_i17_c2", "head_i17_c4", "head_i17_c8"]),
    (18, &["head_i18_old", "head_i18_c1", "head_i18_c2", "head_i18_c4", "head_i18_c8"]),
    (21, &["head_i21_old", "head_i21_c1", "head_i21_c2", "head_i21_c4", "head_i21_c8"]),
    (22, &["head_i22_old", "head_i22_c1", "head_i22_c2", "head_i22_c4", "head_i22_c8"]),
    (29, &["head_i29_old", "head_i29_c1", "head_i29_c2", "head_i29_c4", "head_i29_c8"]),
];

static HEAD_NAMES: [(u32, [&str; 23]); 10] = [
    (
        2,
        [
            "head_n2_s1",
            "head_n2_s0",
            "head_n2_t2_upstream",
            "head_n2_t2_small",
            "head_n2_t2_large",
            "head_n2_t3_upstream",
            "head_n2_t3_small",
            "head_n2_t3_large",
            "head_n2_t4_upstream",
            "head_n2_t4_small",
            "head_n2_t4_large",
            "head_n2_t5_upstream",
            "head_n2_t5_small",
            "head_n2_t5_large",
            "head_n2_t6_upstream",
            "head_n2_t6_small",
            "head_n2_t6_large",
            "head_n2_t7_upstream",
            "head_n2_t7_small",
            "head_n2_t7_large",
            "head_n2_t8_upstream",
            "head_n2_t8_small",
            "head_n2_t8_large",
        ],
    ),
    (
        6,
        [
            "head_n6_s1",
            "head_n6_s0",
            "head_n6_t2_upstream",
            "head_n6_t2_small",
            "head_n6_t2_large",
            "head_n6_t3_upstream",
            "head_n6_t3_small",
            "head_n6_t3_large",
            "head_n6_t4_upstream",
            "head_n6_t4_small",
            "head_n6_t4_large",
            "head_n6_t5_upstream",
            "head_n6_t5_small",
            "head_n6_t5_large",
            "head_n6_t6_upstream",
            "head_n6_t6_small",
            "head_n6_t6_large",
            "head_n6_t7_upstream",
            "head_n6_t7_small",
            "head_n6_t7_large",
            "head_n6_t8_upstream",
            "head_n6_t8_small",
            "head_n6_t8_large",
        ],
    ),
    (
        8,
        [
            "head_n8_s1",
            "head_n8_s0",
            "head_n8_t2_upstream",
            "head_n8_t2_small",
            "head_n8_t2_large",
            "head_n8_t3_upstream",
            "head_n8_t3_small",
            "head_n8_t3_large",
            "head_n8_t4_upstream",
            "head_n8_t4_small",
            "head_n8_t4_large",
            "head_n8_t5_upstream",
            "head_n8_t5_small",
            "head_n8_t5_large",
            "head_n8_t6_upstream",
            "head_n8_t6_small",
            "head_n8_t6_large",
            "head_n8_t7_upstream",
            "head_n8_t7_small",
            "head_n8_t7_large",
            "head_n8_t8_upstream",
            "head_n8_t8_small",
            "head_n8_t8_large",
        ],
    ),
    (
        20,
        [
            "head_n20_s1",
            "head_n20_s0",
            "head_n20_t2_upstream",
            "head_n20_t2_small",
            "head_n20_t2_large",
            "head_n20_t3_upstream",
            "head_n20_t3_small",
            "head_n20_t3_large",
            "head_n20_t4_upstream",
            "head_n20_t4_small",
            "head_n20_t4_large",
            "head_n20_t5_upstream",
            "head_n20_t5_small",
            "head_n20_t5_large",
            "head_n20_t6_upstream",
            "head_n20_t6_small",
            "head_n20_t6_large",
            "head_n20_t7_upstream",
            "head_n20_t7_small",
            "head_n20_t7_large",
            "head_n20_t8_upstream",
            "head_n20_t8_small",
            "head_n20_t8_large",
        ],
    ),
    (
        11,
        [
            "head_n11_s1",
            "head_n11_s0",
            "head_n11_t2_upstream",
            "head_n11_t2_small",
            "head_n11_t2_large",
            "head_n11_t3_upstream",
            "head_n11_t3_small",
            "head_n11_t3_large",
            "head_n11_t4_upstream",
            "head_n11_t4_small",
            "head_n11_t4_large",
            "head_n11_t5_upstream",
            "head_n11_t5_small",
            "head_n11_t5_large",
            "head_n11_t6_upstream",
            "head_n11_t6_small",
            "head_n11_t6_large",
            "head_n11_t7_upstream",
            "head_n11_t7_small",
            "head_n11_t7_large",
            "head_n11_t8_upstream",
            "head_n11_t8_small",
            "head_n11_t8_large",
        ],
    ),
    (
        12,
        [
            "head_n12_s1",
            "head_n12_s0",
            "head_n12_t2_upstream",
            "head_n12_t2_small",
            "head_n12_t2_large",
            "head_n12_t3_upstream",
            "head_n12_t3_small",
            "head_n12_t3_large",
            "head_n12_t4_upstream",
            "head_n12_t4_small",
            "head_n12_t4_large",
            "head_n12_t5_upstream",
            "head_n12_t5_small",
            "head_n12_t5_large",
            "head_n12_t6_upstream",
            "head_n12_t6_small",
            "head_n12_t6_large",
            "head_n12_t7_upstream",
            "head_n12_t7_small",
            "head_n12_t7_large",
            "head_n12_t8_upstream",
            "head_n12_t8_small",
            "head_n12_t8_large",
        ],
    ),
    (
        13,
        [
            "head_n13_s1",
            "head_n13_s0",
            "head_n13_t2_upstream",
            "head_n13_t2_small",
            "head_n13_t2_large",
            "head_n13_t3_upstream",
            "head_n13_t3_small",
            "head_n13_t3_large",
            "head_n13_t4_upstream",
            "head_n13_t4_small",
            "head_n13_t4_large",
            "head_n13_t5_upstream",
            "head_n13_t5_small",
            "head_n13_t5_large",
            "head_n13_t6_upstream",
            "head_n13_t6_small",
            "head_n13_t6_large",
            "head_n13_t7_upstream",
            "head_n13_t7_small",
            "head_n13_t7_large",
            "head_n13_t8_upstream",
            "head_n13_t8_small",
            "head_n13_t8_large",
        ],
    ),
    (
        14,
        [
            "head_n14_s1",
            "head_n14_s0",
            "head_n14_t2_upstream",
            "head_n14_t2_small",
            "head_n14_t2_large",
            "head_n14_t3_upstream",
            "head_n14_t3_small",
            "head_n14_t3_large",
            "head_n14_t4_upstream",
            "head_n14_t4_small",
            "head_n14_t4_large",
            "head_n14_t5_upstream",
            "head_n14_t5_small",
            "head_n14_t5_large",
            "head_n14_t6_upstream",
            "head_n14_t6_small",
            "head_n14_t6_large",
            "head_n14_t7_upstream",
            "head_n14_t7_small",
            "head_n14_t7_large",
            "head_n14_t8_upstream",
            "head_n14_t8_small",
            "head_n14_t8_large",
        ],
    ),
    (
        23,
        [
            "head_n23_s1",
            "head_n23_s0",
            "head_n23_t2_upstream",
            "head_n23_t2_small",
            "head_n23_t2_large",
            "head_n23_t3_upstream",
            "head_n23_t3_small",
            "head_n23_t3_large",
            "head_n23_t4_upstream",
            "head_n23_t4_small",
            "head_n23_t4_large",
            "head_n23_t5_upstream",
            "head_n23_t5_small",
            "head_n23_t5_large",
            "head_n23_t6_upstream",
            "head_n23_t6_small",
            "head_n23_t6_large",
            "head_n23_t7_upstream",
            "head_n23_t7_small",
            "head_n23_t7_large",
            "head_n23_t8_upstream",
            "head_n23_t8_small",
            "head_n23_t8_large",
        ],
    ),
    (
        42,
        [
            "head_n42_s1",
            "head_n42_s0",
            "head_n42_t2_upstream",
            "head_n42_t2_small",
            "head_n42_t2_large",
            "head_n42_t3_upstream",
            "head_n42_t3_small",
            "head_n42_t3_large",
            "head_n42_t4_upstream",
            "head_n42_t4_small",
            "head_n42_t4_large",
            "head_n42_t5_upstream",
            "head_n42_t5_small",
            "head_n42_t5_large",
            "head_n42_t6_upstream",
            "head_n42_t6_small",
            "head_n42_t6_large",
            "head_n42_t7_upstream",
            "head_n42_t7_small",
            "head_n42_t7_large",
            "head_n42_t8_upstream",
            "head_n42_t8_small",
            "head_n42_t8_large",
        ],
    ),
];
