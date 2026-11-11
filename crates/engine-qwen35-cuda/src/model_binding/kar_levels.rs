//! Runtime view of the pure KAR level selection that lives in
//! `leleka_model_format::kar_levels` (policy, overlay-aware selection, byte
//! ranges, scratch ledger; tested on any host). This file adds the one thing
//! only the runtime can see: the CUDA driver's independent derivation of the
//! launch geometry, which must equal the planner's before any launch.
#![allow(dead_code, unused_imports)]

pub(crate) use leleka_model_format::kar_levels::{
    ArchiveSlot, ArchiveView, ClassLevels, GpuRows, GpuWindow, KarLevelSelector, KarLevelsError, LevelPolicy,
    ScratchBudget, ScratchBytes, Selection, TensorClass,
};

use leleka_cuda_driver::kar_decode_levels::{DecodeGeometry, MultiplyGeometry};
use leleka_model_format::kar_kernel_model::{DecodeParams, WindowPlan};

/// The driver-side geometry for a planned window, or `None` if the driver's
/// own derivation disagrees with the planner (planner/driver drift).
pub(crate) fn driver_geometry(plan: &WindowPlan) -> Option<DecodeGeometry> {
    let g = DecodeGeometry::for_window(u32::from(plan.level), plan.group, plan.start, u64::from(plan.count)).ok()?;
    let p = &plan.params;
    let same = same_header(&g, p) && same_layout(&g, p);
    (same && g.validate().is_ok()).then_some(g)
}

fn same_header(g: &DecodeGeometry, p: &DecodeParams) -> bool {
    g.level == p.level
        && g.group == p.group
        && g.count == p.count
        && g.head32 == p.head32
        && g.head_group == p.head_group
}

fn same_layout(g: &DecodeGeometry, p: &DecodeParams) -> bool {
    g.scales_offset == p.scales_offset
        && g.planes_offset == p.planes_offset
        && g.plane_stride_words == p.plane_stride_words
        && g.window_words == p.window_words
        && g.window_groups == p.window_groups
        && g.packet_bytes == p.packet_bytes
}

pub(crate) fn driver_shape(rows: &GpuRows) -> MultiplyGeometry {
    MultiplyGeometry { columns: rows.shape.columns, rows: rows.shape.rows, tokens: rows.shape.tokens }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_model_format::kar::KarNestedRecord;
    use leleka_model_format::kar_kernel_model::plan_window;

    fn record(n: u64, group: u32, level: u8) -> KarNestedRecord {
        let r16 = |v: u64| v.div_ceil(16) * 16;
        let padded = n.div_ceil(u64::from(group)) * u64::from(group);
        let scales = padded / u64::from(group) * 2;
        let books_at = r16(256 + scales);
        let books = (1u64 << (u32::from(level) + 2)) - 4;
        let planes_at = r16(books_at + books);
        let stride = r16(padded / 32 * 4);
        let record = KarNestedRecord {
            name: "t".into(),
            dimensions: vec![n],
            n_elements: n,
            n_padded: padded,
            group,
            planes_stored: level,
            planes_min: 2,
            planes_max: level,
            nesting: 0,
            section_offset: 256,
            section_bytes: planes_at - 256 + u64::from(level) * stride,
            scales_offset: 256,
            scales_bytes: scales,
            books_offset: books_at,
            books_bytes: books,
            planes_offset: planes_at,
            plane_stride_bytes: stride as u32,
        };
        record.validate().unwrap();
        record
    }

    /// Cross-crate drift guard: the driver's `DecodeGeometry::for_window` must
    /// equal the model-format planner for every window.
    #[test]
    fn planner_and_driver_geometry_agree_on_random_windows() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        for level in 2u8..=5 {
            for _ in 0..300 {
                let group = [32u32, 64, 96, 128, 256, 1024][(next() % 6) as usize];
                let n = 1 + next() % 100_000;
                let r = record(n, group, level);
                let start = next() % n;
                let count = 1 + next() % (n - start);
                let plan = plan_window(&r, level, start, count).unwrap();
                assert!(driver_geometry(&plan).is_some(), "L{level} g{group} {start}+{count}");
            }
        }
    }
}
