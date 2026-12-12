//! The whole decode window of Qwen4-35B planned with no driver: every launch of every producer over the arena of the
//! Qwen4 geometry, with the expert types its header declares, so a wrong width or an out-of-bounds span fails here
//! before any device sees it.

use super::super::super::window_record::Projection;
use super::{
    BASE, Fake, GrConfig, LayoutMap, OriginalVerifyExpertFormats, PlanOps, Planner, Rows, WindowPolicy, gr, kernel,
    record_window,
};
use crate::original_verify::{OriginalVerifyExtent, OriginalVerifyGeometry};

const LAYERS: usize = 40;

fn geometry() -> OriginalVerifyGeometry {
    let staging_blobs = OriginalVerifyExtent::staging_blobs_of(&crate::QWEN4_35B, 8);
    let extent = OriginalVerifyExtent { max_t: 8, max_cells: 4096, max_expert_blob: 1 << 21, staging_blobs };
    OriginalVerifyGeometry::of_model(crate::QWEN4_35B.geometry.dims(), extent)
}

/// (gate/up, down) ggml types of the trunk layers, as measured on the published shard 1.
fn expert_types() -> Vec<(u32, u32)> {
    let (iq2xxs, iq2xs, iq3xxs, iq3s, iq2s, iq1m) = (16, 17, 18, 21, 22, 29);
    let mut types = vec![(iq3s, iq3s); LAYERS];
    types[0] = (iq2xxs, iq3s);
    types[1] = (iq1m, iq3s);
    types[2] = (iq2xxs, iq2s);
    types[3] = (iq2xs, iq3s);
    for l in [4, 22] {
        types[l] = (iq2s, iq3s);
    }
    for l in [8, 9, 11, 12, 13, 18, 37] {
        types[l] = (iq3xxs, iq3s);
    }
    for l in [15, 35] {
        types[l] = (iq3s, iq3xxs);
    }
    types
}

fn gr_config() -> GrConfig {
    GrConfig::from_device(
        gr::OriginalHcShape::of(crate::QWEN4_35B.geometry.dims()).unwrap(),
        gr::GrVariant::Staged,
        true,
        gr::GrDeviceAttributes { cc_major: 12, cc_minor: 0, optin: 99 * 1024, per_block: 48 * 1024 },
    )
}

/// The planned launch names of one window of `t` rows in `groups` groups.
fn record_qwen4(t: usize, groups: usize) -> Vec<String> {
    let m = LayoutMap::new(BASE, geometry());
    let formats = OriginalVerifyExpertFormats::new(expert_types(), 2048, 512).unwrap();
    // the published file keeps the sparse-attention K and V matrices in BF16
    let fake = Fake { formats, ple: true, kv_type: 30 };
    let planner = Planner::new(&m, geometry(), WindowPolicy::mode17(), gr_config(), &fake);
    let mut ops = PlanOps { planner, log: Vec::new(), t };
    let recorded = crate::arch_ptx::with_thread_kernel_set(&crate::QWEN4_35B, || {
        record_window(&mut ops, &WindowPolicy::mode17(), t, groups, true)
    });
    if let Err(error) = recorded {
        let tail = &ops.log[ops.log.len().saturating_sub(4)..];
        panic!("t={t} groups={groups}: {error:?} after {tail:?}");
    }
    ops.log
}

fn count(log: &[String], entry: &str) -> usize {
    log.iter().filter(|line| line.as_str() == entry).count()
}

#[test]
fn every_launch_of_a_qwen4_window_plans_inside_its_arena() {
    for t in 1..=8usize {
        for groups in 1..=if t >= 2 { 2 } else { 1 } {
            let log = record_qwen4(t, groups);
            assert_eq!(count(&log, "<combine"), LAYERS * groups, "t={t} groups={groups}");
            assert_eq!(count(&log, "<final_write"), groups, "t={t} groups={groups}");
            assert_eq!(count(&log, "head_tail"), 1, "t={t} groups={groups}");
        }
    }
}

#[test]
fn the_qwen4_arena_is_sized_for_thirty_linear_and_ten_sparse_layers() {
    let g = geometry();
    assert!(g.validate().is_ok());
    assert_eq!((g.gdn_layers(), g.qsa_layers()), (30, 10));
    let m = LayoutMap::new(BASE, g);
    let bytes = |name: &str| m.layout.span(name).unwrap().bytes;
    assert_eq!(bytes("qkv_L"), 30 * 8 * 8192 * 4);
    assert_eq!(bytes("gate_L"), 30 * 8 * 32 * 4);
    assert_eq!(bytes("idx_raw_L"), 10 * 8 * 128 * 4);
    assert_eq!(bytes("tail_snap"), 10 * 3 * 128 * 4);
    assert_eq!(bytes("R"), 8 * 8192 * 4);
}

#[test]
fn a_bf16_key_matrix_is_read_by_the_bf16_gemv_and_not_by_the_quantised_head() {
    let m = LayoutMap::new(BASE, geometry());
    let formats = OriginalVerifyExpertFormats::new(expert_types(), 2048, 512).unwrap();
    let fake = Fake { formats, ple: true, kv_type: 30 };
    let planner = Planner::new(&m, geometry(), WindowPolicy::mode17(), gr_config(), &fake);
    let rows = Rows { begin: 0, end: 4, group: 0 };
    let key = planner.mmvq(3, Projection::QsaK, rows).unwrap();
    assert!(kernel(&key[0]).contains("mmvf_multi_kernel"), "{}", kernel(&key[0]));
}
