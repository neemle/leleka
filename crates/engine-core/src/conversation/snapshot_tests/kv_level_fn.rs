//! Moved out of the parent module by STRA-338: fn kv_level.

#[allow(unused_imports)]
use super::*;


pub(super) fn kv_level(fmt: i32, mode: i32) {
    let mut mem = HostMemory::new();
    let mut f = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
    let layer = f.layer;
    if fmt == HYBRID {
        for unsupported in [1, 2] {
            f.st.kv_mode = unsupported;
            assert_eq!(
                kv_bytes(&f.st, &f.g, 9, true),
                0,
                "hybrid streaming/ring rejected without block-mover abort"
            );
            let mut invalid = ConversationKv::default();
            assert!(
                kv_save(&mut invalid, layer, &f.st, &f.g, 9, true, 0, &mut mem, None).is_err(),
                "hybrid streaming/ring capture fails closed"
            );
        }
        f.st.kv_mode = 0;
    }
    let index_for = |mode: i32| mode != 2;
    for bad in [-1i64, 97, i64::MAX] {
        let mut invalid = ConversationKv::default();
        let index = index_for(mode);
        assert!(
            kv_save(
                &mut invalid,
                layer,
                &f.st,
                &f.g,
                bad,
                index,
                0,
                &mut mem,
                None
            )
            .is_err(),
            "reject invalid save extent before allocation"
        );
        assert!(
            kv_restore(&invalid, layer, &f.st, &f.g, bad, index, &mut mem).is_err(),
            "reject invalid restore extent before copying"
        );
        assert_eq!(
            kv_bytes(&f.st, &f.g, bad, index),
            0,
            "invalid extent cannot overflow byte estimate"
        );
    }
    for upto in [0i64, 1, 3, 4, 5, 63, 64, 65, 96] {
        let index = index_for(mode);
        f.fill(&mut mem, 13);
        let mut a = ConversationKv::default();
        kv_save(&mut a, layer, &f.st, &f.g, upto, index, 0, &mut mem, None).expect("save A");
        if fmt == KV_VALUE_INT8 {
            assert!(
                a.k.is_empty() && a.k_scale.is_empty() && !f.st.k_q && !f.st.host.k_q,
                "V-only snapshot and resident/host pools have no K"
            );
            let mut wrong = a.clone();
            wrong.format = KV_INT8;
            assert!(
                kv_restore(&wrong, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "reject K+V snapshot in V-only state"
            );
        }
        assert_eq!(
            a.bytes(),
            kv_bytes(&f.st, &f.g, upto, index),
            "size estimate equals snapshot payload"
        );
        f.fill(&mut mem, 177);
        let mut b = ConversationKv::default();
        kv_save(&mut b, layer, &f.st, &f.g, upto, index, 0, &mut mem, None).expect("save B");
        assert!(upto == 0 || !equal(&a, &b), "fixture changes state");
        kv_restore(&a, layer, &f.st, &f.g, upto, index, &mut mem).expect("restore A over B");
        let mut restored = ConversationKv::default();
        kv_save(
            &mut restored,
            layer,
            &f.st,
            &f.g,
            upto,
            index,
            0,
            &mut mem,
            None,
        )
        .expect("read back restored A");
        assert!(
            equal(&a, &restored),
            "A/B/A byte-exact K/V and indexer state"
        );
        kv_verify(&a, layer, &f.st, &f.g, upto, index, &mut mem)
            .expect("verify restored authoritative and resident bytes without rewriting them");
        if mode == 1 {
            assert!(
                mem.page_tables[&layer].iter().all(|&x| x == -1),
                "stale VRAM pages invalidated"
            );
        }
        if mode == 2 && upto > 0 {
            let b1 = (upto + 3) / 4;
            let b0 = (b1 - f.st.n_slots).max(0);
            let per = if fmt == KV_Q4 {
                q4_per_head(&f.g)
            } else if fmt == KV_INT8 || fmt == KV_VALUE_INT8 {
                256
            } else {
                512
            };
            let code_block = 4 * f.g.n_head_kv as usize * per;
            let (pool, buffer) = if fmt == KV_VALUE_INT8 {
                (KvPool::V, &a.v)
            } else {
                (KvPool::K, &a.k)
            };
            for page in b0..b1 {
                let at = (page % f.st.n_slots) as usize * code_block;
                let got = mem.get(kv_region(layer, pool, true))[at..at + code_block].to_vec();
                let mut expected = vec![0u8; code_block];
                assert!(
                    buffer.read(&mut expected, page as usize * code_block),
                    "read segmented expected draft page"
                );
                assert_eq!(got, expected, "draft ring contains restored pages");
            }
        }
        let mut bad = a.clone();
        bad.head_dim += 1;
        assert!(
            kv_restore(&bad, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
            "reject incompatible geometry"
        );
        if fmt == KV_INT8 {
            // #293: INT8 K/V saved through the Hadamard rotation never restores
            // into a state without it, nor the reverse.
            f.st.kv_rot = true;
            let mut rotated = ConversationKv::default();
            kv_save(
                &mut rotated,
                layer,
                &f.st,
                &f.g,
                upto,
                index,
                0,
                &mut mem,
                None,
            )
            .expect("save rotated INT8");
            assert!(
                kv_restore(&a, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "unrotated image into a rotated state rejected"
            );
            f.st.kv_rot = false;
            assert!(
                kv_restore(&rotated, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "rotated image into an unrotated state rejected"
            );
            kv_restore(&a, layer, &f.st, &f.g, upto, index, &mut mem)
                .expect("unrotated image still restores");
        }
        if !a.k.is_empty() {
            bad = a.clone();
            bad.k.pop_back().unwrap();
            assert!(
                kv_restore(&bad, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "reject malformed payload"
            );
        }
    }
}
