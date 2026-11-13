//! Tests of snapshot_tests by topic (moved out of the test file by STRA-338):
//! layer_snapshots_are_byte_exact_across_formats_and_residency_modes, whole_session_snapshots_round_trip_exactly,
//! validation_rejects_before_any_device_write_and_faults_are_fatal,
//! checkpoint_save_restore_round_trips_through_host_memory ....

use super::{
    ConversationCheckpoint, ConversationKv, Fixture, HYBRID, HostMemory, IDX_BLOCK, IdxKind, KV_F16, KV_INT8, KV_Q4,
    KV_VALUE_INT8, KvLayer, KvPool, KvTarget, ModelGeometry, Pools, SessionShape, SessionSpec, StateRegion,
    assert_image, assert_kv, checkpoint_restore, checkpoint_save, fixture, full_session, golden_state, kv_bytes,
    kv_level, kv_region, kv_save, session_sizes, state_sizes,
};

#[test]
fn layer_snapshots_are_byte_exact_across_formats_and_residency_modes() {
    for fmt in [KV_F16, KV_INT8, KV_Q4, HYBRID, KV_VALUE_INT8] {
        for mode in [0, 1, 2] {
            if fmt == HYBRID && mode != 0 {
                continue;
            }
            kv_level(fmt, mode);
        }
    }
}

#[test]
fn whole_session_snapshots_round_trip_exactly() {
    for fmt in [KV_F16, KV_INT8, KV_Q4, KV_VALUE_INT8] {
        for mode in [0, 1] {
            for experts in [256, 512] {
                let _ = full_session(fmt, mode, experts);
            }
        }
    }
    for experts in [256, 512] {
        let _ = full_session(HYBRID, 0, experts);
    }
}

#[test]
fn validation_rejects_before_any_device_write_and_faults_are_fatal() {
    for format in [0, 1, 2] {
        for experts in [256, 512] {
            for zero_qsa in [false, true] {
                for ple in [false, true] {
                    fixture(format, experts, zero_qsa, ple);
                }
            }
        }
    }
}

/// Host memory holding a single layer's running state (and the indexer rows) as the checkpoint test reads it.
fn checkpoint_memory(g: &ModelGeometry, z: &super::super::state::StateSizes) -> HostMemory {
    let mut mem = HostMemory::new();
    mem.put(StateRegion::Gdn, (0..z.gdn).map(|i| i as u8).collect());
    mem.put(StateRegion::PleHist, (0..z.ple).map(|i| (i * 3) as u8).collect());
    for (kind, n) in [(IdxKind::Tail, z.tail), (IdxKind::Dead, z.dead), (IdxKind::BlockPos, z.block_pos)] {
        mem.put(StateRegion::Idx { layer: 0, kind }, (0..n).map(|i| (i * 5 + 1) as u8).collect());
    }
    mem.put(kv_region(KvLayer::Main(0), KvPool::Pooled, false), vec![0; 26 * g.idx_key_dim as usize * 4]);
    mem
}

fn checkpoint_session(g: &ModelGeometry) -> SessionSpec {
    let mut st = Pools::new(g, 0).st.clone();
    st.idx_pooled_rows = 26;
    SessionSpec {
        shape: SessionShape {
            max_cells: 96,
            layer_hi: 4,
            gdn_alloc: g.n_gdn_layers(),
            qsa_alloc: 1,
            has_gdn_state: true,
            has_ple_hist: true,
            ..Default::default()
        },
        qsa: vec![st],
    }
}

fn assert_regions_restored(mem: &HostMemory, original: Vec<(StateRegion, Vec<u8>)>) {
    for (region, bytes) in original {
        if matches!(region, StateRegion::Kv { .. }) {
            continue;
        }
        assert_eq!(mem.get(region), &bytes[..], "{region:?}");
    }
}

#[test]
fn checkpoint_save_restore_round_trips_through_host_memory() {
    // A direct, single-layer round trip of the running state and PLE window.
    let g = ModelGeometry {
        n_layers: 4,
        ssm_state_size: 2,
        ssm_v_heads: 2,
        ssm_conv_channels: 8,
        ..ModelGeometry::default()
    };
    let z = state_sizes(&g).unwrap();
    let mut mem = checkpoint_memory(&g, &z);
    let ss = checkpoint_session(&g);
    let mut c = ConversationCheckpoint { ids: vec![5, 6, 7, 8, 9], ..Default::default() };
    checkpoint_save(&mut c, &ss, &g, &mut mem).unwrap();
    assert_eq!(c.gdn.len(), z.gdn);
    let original: Vec<_> = mem.regions.iter().map(|(k, v)| (*k, v.clone())).collect();
    for region in [StateRegion::Gdn, StateRegion::PleHist] {
        mem.get_mut(region).fill(0xee);
    }
    checkpoint_restore(&c, &ss, &g, &mut mem).unwrap();
    assert_regions_restored(&mem, original);
    assert_eq!(mem.ple_prev, [8, 9]);
    let row = 5 / IDX_BLOCK as usize;
    let at = row * g.idx_key_dim as usize * 4;
    assert_eq!(&mem.get(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[at..at + z.dead], &c.dead[..]);
}

fn golden_geometry(key: &[i64]) -> ModelGeometry {
    ModelGeometry {
        n_embd: key[0],
        n_layers: key[1],
        qsa_interval: key[2],
        ssm_state_size: key[3],
        ssm_k_heads: key[4],
        ssm_v_heads: key[5],
        ssm_d_conv: key[6],
        ssm_conv_channels: key[7],
        ssm_value_dim: key[8],
        n_head: key[9],
        n_head_kv: key[10],
        head_dim: key[11],
        idx_q_heads: key[12],
        idx_key_dim: key[13],
        hc: key[14],
        hc_lr: key[15],
        n_expert: key[16],
        n_ff: key[17],
    }
}

fn size_vector(z: super::super::state::StateSizes) -> Vec<u64> {
    [z.gdn, z.ple, z.tail, z.dead, z.block_pos].map(|v| v as u64).to_vec()
}

fn expected_sizes(case: &serde_json::Value, name: &str) -> Vec<u64> {
    case[name].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect()
}

fn carve_spec(case: &serde_json::Value) -> SessionSpec {
    SessionSpec {
        shape: SessionShape {
            gdn_alloc: case["gdn_alloc"].as_i64().unwrap(),
            qsa_ord0: case["qsa_ord0"].as_i64().unwrap(),
            qsa_alloc: case["qsa_alloc"].as_i64().unwrap(),
            ..Default::default()
        },
        qsa: Vec::new(),
    }
}

#[test]
fn golden_geometry_and_carve_sizes_match_the_original() {
    for case in golden_state()["state_cases"].as_array().unwrap() {
        let key: Vec<i64> = case["geometry"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let g = golden_geometry(&key);
        assert_eq!(g.key().to_vec(), key);
        let whole = state_sizes(&g);
        assert_eq!(whole.is_ok(), case["whole_ok"].as_bool().unwrap(), "{case}");
        if let Ok(z) = whole {
            assert_eq!(size_vector(z), expected_sizes(case, "whole"), "{case}");
        }
        let session = session_sizes(&g, &carve_spec(case));
        assert_eq!(session.is_ok(), case["session_ok"].as_bool().unwrap(), "{case}");
        if let Ok(z) = session {
            assert_eq!(size_vector(z), expected_sizes(case, "session"), "{case}");
        }
    }
}

/// The `(format, mode, rotation)` a golden K/V case runs under.
fn kv_case_key(case: &serde_json::Value) -> (i32, i32, i64) {
    (case["fmt"].as_i64().unwrap() as i32, case["mode"].as_i64().unwrap() as i32, case["rot"].as_i64().unwrap())
}

#[test]
fn golden_layer_layouts_and_payload_hashes_match_the_original() {
    let golden = golden_state();
    let cases = golden["kv_cases"].as_array().unwrap();
    assert!(cases.len() > 200);
    let mut cached: Option<(i32, i32, i64, HostMemory, Fixture)> = None;
    for case in cases {
        let (fmt, mode, rot) = kv_case_key(case);
        let upto = case["upto"].as_i64().unwrap();
        if cached.as_ref().is_none_or(|c| (c.0, c.1, c.2) != (fmt, mode, rot)) {
            let mut mem = HostMemory::new();
            let mut f = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
            f.st.kv_rot = rot != 0;
            f.fill(&mut mem, 13);
            cached = Some((fmt, mode, rot, mem, f));
        }
        let (_, _, _, mem, f) = cached.as_mut().unwrap();
        let index = mode != 2;
        let ctx = format!("fmt {fmt} mode {mode} rot {rot} upto {upto}");
        assert_eq!(kv_bytes(&f.st, &f.g, upto, index) as u64, case["bytes"].as_u64().unwrap(), "{ctx}: kv_bytes");
        let mut image = ConversationKv::default();
        let target = KvTarget { layer: f.layer, st: &f.st, g: &f.g, upto, has_index_rows: index };
        let saved = kv_save(&mut image, target, 0, mem, None);
        assert_eq!(saved.is_ok(), case["ok"].as_bool().unwrap(), "{ctx}: save outcome");
        if saved.is_ok() {
            assert_kv(&case["image"], &image, &ctx);
        }
    }
}

#[test]
fn golden_whole_session_snapshots_match_the_original() {
    let golden = golden_state();
    for case in golden["session_cases"].as_array().unwrap() {
        let (fmt, mode, experts) = (
            case["fmt"].as_i64().unwrap() as i32,
            case["mode"].as_i64().unwrap() as i32,
            case["experts"].as_i64().unwrap(),
        );
        let ctx = format!("fmt {fmt} mode {mode} experts {experts}");
        let seen = full_session(fmt, mode, experts);
        assert_eq!(seen.estimate as u64, case["estimate"].as_u64().unwrap(), "{ctx}: snapshot_bytes");
        assert_image(&case["a"], &seen.a, &format!("{ctx} A"));
        assert_image(&case["b"], &seen.b, &format!("{ctx} B"));
        assert!(case["restored_ok"].as_bool().unwrap());
        assert_image(&case["restored"], &seen.restored, &format!("{ctx} restored"));
        let ple: Vec<i64> = case["ple_prev"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(seen.ple_prev.map(i64::from).to_vec(), ple, "{ctx}: ple_prev");
    }
}
