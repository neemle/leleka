//! Kernel names and launch geometry of the native and IQ head projections of the MTP draft and of the window verifier:
//! one table shared by the two (it used to be compiled twice, once under each of them).

use crate::{Error, NativeHeadDispatch, Result};

/// Kernel names of the IQ head kernels: `[old, c1, c2, c4, c8]` (kind 7 has the old kernel only).
const IQ_NAMES: [(u32, &[&str]); 7] = [
    (7, &["head_i7_old"]),
    (16, &["head_i16_old", "head_i16_c1", "head_i16_c2", "head_i16_c4", "head_i16_c8"]),
    (17, &["head_i17_old", "head_i17_c1", "head_i17_c2", "head_i17_c4", "head_i17_c8"]),
    (18, &["head_i18_old", "head_i18_c1", "head_i18_c2", "head_i18_c4", "head_i18_c8"]),
    (21, &["head_i21_old", "head_i21_c1", "head_i21_c2", "head_i21_c4", "head_i21_c8"]),
    (22, &["head_i22_old", "head_i22_c1", "head_i22_c2", "head_i22_c4", "head_i22_c8"]),
    (29, &["head_i29_old", "head_i29_c1", "head_i29_c2", "head_i29_c4", "head_i29_c8"]),
];

/// Kernel names of the native head kernels per kind: `[s1, s0]` for one token, then
/// `[upstream, small, large]` for each token count 2..=8 (index `2 + (t - 2) * 3 + mode - 2`).
const HEAD_NAMES_PER_KIND: usize = 23;
const HEAD_N2: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N6: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N8: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N20: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N11: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N12: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N13: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N14: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N23: [&str; HEAD_NAMES_PER_KIND] = [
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
];
const HEAD_N42: [&str; HEAD_NAMES_PER_KIND] = [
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
];

fn iq_kernel_name(kind: u32, columns: usize, old: bool) -> Result<&'static str> {
    let sel = match (old, columns) {
        (true, _) => 0,
        (false, 1) => 1,
        (false, 2) => 2,
        (false, 4) => 3,
        (false, 8) => 4,
        _ => return Err(Error::UnsupportedQwenOperation),
    };
    let names = IQ_NAMES.iter().find(|(k, _)| *k == kind).map(|(_, names)| *names);
    names.and_then(|names| names.get(sel)).copied().ok_or(Error::UnsupportedQwenOperation)
}

/// `(div, bytes per item)` of the native head kernel family for `kind`.
fn native_head_geometry(kind: u32) -> Result<(usize, usize)> {
    Ok(match kind {
        2 | 6 | 20 => (32, 64),
        8 => (32, 32),
        11..=13 => (256, 8),
        14 => (256, 4),
        23 => (256, 16),
        42 => (64, 64),
        _ => return Err(Error::UnsupportedQwenOperation),
    })
}

const HEAD_TABLES: [(u32, &[&str; HEAD_NAMES_PER_KIND]); 10] = [
    (2, &HEAD_N2),
    (6, &HEAD_N6),
    (8, &HEAD_N8),
    (20, &HEAD_N20),
    (11, &HEAD_N11),
    (12, &HEAD_N12),
    (13, &HEAD_N13),
    (14, &HEAD_N14),
    (23, &HEAD_N23),
    (42, &HEAD_N42),
];

fn native_kernel_name(kind: u32, t: usize, mode: usize) -> Result<&'static str> {
    let names = HEAD_TABLES.iter().find(|(k, _)| *k == kind).map(|(_, names)| *names);
    let names = names.ok_or(Error::UnsupportedQwenOperation)?;
    let index = if t == 1 { mode } else { 2 + (t - 2) * 3 + (mode - 2) };
    Ok(names[index])
}

fn iq_columns(t: usize) -> usize {
    if t <= 2 {
        t
    } else if t <= 4 {
        4
    } else {
        8
    }
}

fn native_head_mode(t: usize, small: bool, upstream: bool) -> usize {
    if t == 1 {
        usize::from(!small)
    } else if upstream {
        2
    } else if small {
        3
    } else {
        4
    }
}

fn native_head_rows(small: bool, upstream: bool) -> usize {
    if upstream {
        2
    } else if small {
        4
    } else {
        1
    }
}

pub(crate) fn head_dispatch(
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
        let name = iq_kernel_name(kind, iq_columns(t), p.old_iq || kind == 7)?;
        return Ok((name, [v.div_ceil(4) as u32, 1, 1], [32, 4, 1], true));
    }
    let (div, bpi) = native_head_geometry(kind)?;
    let small = n / div < bpi;
    let upstream = t > 1 && !p.multi_exact;
    let name = native_kernel_name(kind, t, native_head_mode(t, small, upstream))?;
    let rows = native_head_rows(small, upstream);
    let nw = if upstream && t > 4 { 2 } else { 4 };
    Ok((name, [v.div_ceil(rows) as u32, 1, 1], [32, nw, 1], false))
}
