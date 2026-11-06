//! Moved out of the parent module by STRA-338: fn full_session.

#[allow(unused_imports)]
use super::*;


/// `full_session` of conversation_snapshot_test.cpp.
pub(super) fn full_session(fmt: i32, mode: i32, experts: i64) -> Observation {
    let mut mem = HostMemory::new();
    let main = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
    let draft_fmt = if fmt == HYBRID || fmt == KV_VALUE_INT8 {
        KV_INT8
    } else {
        fmt
    };
    let draft = Fixture::new(&mut mem, KvLayer::Draft, draft_fmt, 2);
    let mut g = main.g;
    g.n_layers = 4;
    g.n_expert = experts;
    g.ssm_state_size = 2;
    g.ssm_v_heads = 2;
    g.ssm_conv_channels = 8;
    let mut main_st = main.st.clone();
    let sizes = state_sizes(&g).expect("whole-session geometry sizes");
    mem.put(StateRegion::Gdn, vec![0; sizes.gdn]);
    mem.put(StateRegion::PleHist, vec![0; sizes.ple]);
    main_st.idx_tail = true;
    main_st.idx_dead = true;
    main_st.idx_block_pos = true;
    mem.put(
        StateRegion::Idx {
            layer: 0,
            kind: IdxKind::Tail,
        },
        vec![0; sizes.tail],
    );
    mem.put(
        StateRegion::Idx {
            layer: 0,
            kind: IdxKind::Dead,
        },
        vec![0; sizes.dead],
    );
    mem.put(
        StateRegion::Idx {
            layer: 0,
            kind: IdxKind::BlockPos,
        },
        vec![0; sizes.block_pos],
    );
    let ss = SessionSpec {
        shape: SessionShape {
            max_cells: 96,
            layer_hi: g.n_layers,
            gdn_alloc: g.n_gdn_layers(),
            qsa_alloc: g.n_qsa_layers(),
            has_gdn_state: true,
            has_ple_hist: true,
            ..Default::default()
        },
        qsa: vec![main_st],
    };
    let mut ids: Vec<i32> = (1..=65).collect();
    let images: Vec<ConversationImageKey> = Vec::new();
    let spare = |mem: &mut HostMemory, ids_len: usize| {
        // A real indexer maintains its spare pooled row as a copy of idx_dead.
        let dead = mem
            .get(StateRegion::Idx {
                layer: 0,
                kind: IdxKind::Dead,
            })
            .to_vec();
        let at = (ids_len / 4) * g.idx_key_dim as usize * 4;
        mem.get_mut(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[at..at + dead.len()]
            .copy_from_slice(&dead);
    };
    let fill = |mem: &mut HostMemory, salt: u8, ids_len: usize| {
        main.fill(mem, salt);
        draft.fill(mem, salt);
        for region in [
            StateRegion::Gdn,
            StateRegion::PleHist,
            StateRegion::Idx {
                layer: 0,
                kind: IdxKind::Tail,
            },
            StateRegion::Idx {
                layer: 0,
                kind: IdxKind::Dead,
            },
            StateRegion::Idx {
                layer: 0,
                kind: IdxKind::BlockPos,
            },
        ] {
            mem.get_mut(region).fill(salt);
        }
        spare(mem, ids_len);
    };
    fill(&mut mem, 13, ids.len());
    let mut checkpoint = ConversationCheckpoint {
        ids: ids[..3].to_vec(),
        ..Default::default()
    };
    checkpoint_save(&mut checkpoint, &ss, &g, &mut mem).expect("save complete running checkpoint");
    checkpoint.used = 17;
    let checkpoints = vec![checkpoint];
    let save = |mem: &mut HostMemory, ids: &[i32]| {
        snapshot_save(
            &mk_view(ids, &images, &checkpoints),
            &ss,
            &g,
            &draft.st,
            mem,
            Default::default(),
            None,
        )
    };
    let estimate =
        snapshot_bytes(&mk_view(&ids, &images, &checkpoints), &ss, &g, &draft.st).unwrap();
    let a = save(&mut mem, &ids).expect("capture complete A");
    assert_eq!(
        a.checkpoints[0].used, 17,
        "upstream checkpoint LRU stamp survives capture"
    );
    fill(&mut mem, 177, ids.len());
    let b = save(&mut mem, &ids).expect("capture complete B");
    assert_ne!(
        a.live.dead, b.live.dead,
        "different opening-state spare keys in regression fixture"
    );
    let mut bad = a.clone();
    bad.kv.last_mut().unwrap().k.pop_back().unwrap();
    assert!(
        matches!(
            snapshot_restore(&bad, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::Invalid(_)
        ),
        "reject invalid late draft before any main-layer write"
    );
    let restored = save(&mut mem, &ids).expect("capture B after refused restore");
    assert!(
        restored.live.gdn == b.live.gdn
            && restored.live.dead == b.live.dead
            && equal(&restored.kv[0], &b.kv[0])
            && equal(&restored.kv[1], &b.kv[1]),
        "refusal preserves all tested state"
    );
    assert_eq!(
        snapshot_restore(&a, &ss, &g, &draft.st, &mut mem),
        RestoreOutcome::Restored,
        "restore complete A"
    );
    let restored = save(&mut mem, &ids).expect("capture restored A");
    assert!(
        restored.live.gdn == a.live.gdn
            && restored.live.ple == a.live.ple
            && restored.live.tails == a.live.tails
            && restored.live.dead == a.live.dead
            && restored.live.block_pos == a.live.block_pos
            && equal(&restored.kv[0], &a.kv[0])
            && equal(&restored.kv[1], &a.kv[1]),
        "whole-session A/B/A exactness including spare key"
    );
    assert_eq!(mem.ple_prev, [64, 65], "PLE token window reconstructed");
    let observation = Observation {
        estimate,
        a: a.clone(),
        b: b.clone(),
        restored,
        ple_prev: mem.ple_prev,
    };
    for dirty in [65i64, 3, 0] {
        assert_eq!(
            snapshot_restore(&a, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::Restored,
            "restore growth fixture base"
        );
        let reuse = ConversationKvReuse {
            kv: a.kv.clone(),
            captured_tokens: 65,
            unchanged_tokens: dirty,
        };
        let original = reuse.kv[0].v.first_address();
        main.fill_after(&mut mem, 91, dirty);
        draft.fill_after(&mut mem, 91, (dirty - 1).max(0));
        mem.get_mut(StateRegion::Gdn).fill(91);
        ids.resize(70, 0);
        for (i, id) in ids.iter_mut().enumerate().skip(65) {
            *id = i as i32 + 1;
        }
        spare(&mut mem, ids.len());
        let fresh = save(&mut mem, &ids).expect("full capture reference after growth or rewind");
        let peak = snapshot_capture_bytes(
            &reuse,
            &mk_view(&ids, &images, &checkpoints),
            &ss,
            &g,
            &draft.st,
        )
        .expect("admit incremental capture peak");
        let mut reused = 0usize;
        let incremental = snapshot_save(
            &mk_view(&ids, &images, &checkpoints),
            &ss,
            &g,
            &draft.st,
            &mut mem,
            reuse,
            Some(&mut reused),
        )
        .expect("capture with retained pages");
        assert!(
            incremental.bytes() <= peak,
            "incremental allocation stays within admitted bound"
        );
        assert!(
            incremental.live.gdn == fresh.live.gdn
                && incremental.live.ple == fresh.live.ple
                && incremental.live.dead == fresh.live.dead
                && equal(&incremental.kv[0], &fresh.kv[0])
                && equal(&incremental.kv[1], &fresh.kv[1]),
            "incremental capture equals full capture after growth or rewind"
        );
        assert_eq!(
            dirty >= 4,
            reused > 0,
            "only complete unchanged pages or rows are retained"
        );
        assert_eq!(
            incremental.kv[0].v.first_address(),
            original,
            "growth never reallocates the retained payload"
        );
        assert_eq!(
            snapshot_restore(&incremental, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::Restored,
            "restore segmented incremental snapshot"
        );
        kv_verify(
            incremental.kv.last().unwrap(),
            KvLayer::Draft,
            &draft.st,
            &g,
            70,
            false,
            &mut mem,
        )
        .expect("incremental draft authoritative and ring read-back");
        ids.truncate(65);
    }
    checkpoint_restore(&a.checkpoints[0], &ss, &g, &mut mem)
        .expect("restore early running checkpoint");
    let spare_row =
        mem.get(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[..sizes.dead].to_vec();
    assert_eq!(
        spare_row, a.checkpoints[0].dead,
        "checkpoint rebuilds spare row over a later completed block"
    );
    assert_eq!(mem.ple_prev, [2, 3], "checkpoint PLE token window");
    observation
}
