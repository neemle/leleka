//! The per-layer K/V scenario of the snapshot tests: for one format and residency mode, save, restore, verify, and
//! reject hybrid-streaming and bad extents, over one fixture layer in host memory.

use super::{
    ConversationKv, Fixture, HYBRID, HostMemory, KV_INT8, KV_Q4, KV_VALUE_INT8, KvLayer, KvPool, KvTarget, equal,
    kv_bytes, kv_region, kv_restore, kv_save, kv_verify, q4_per_head,
};
use crate::conversation::model::ConvResult;

/// One layer's K/V level test: the fixture, its host memory and the format under test.
struct Level {
    f: Fixture,
    mem: HostMemory,
    fmt: i32,
    mode: i32,
    index: bool,
}

impl Level {
    fn save(&mut self, upto: i64, what: &str) -> ConversationKv {
        let mut kv = ConversationKv::default();
        let target = KvTarget { layer: self.f.layer, st: &self.f.st, g: &self.f.g, upto, has_index_rows: self.index };
        kv_save(&mut kv, target, 0, &mut self.mem, None).expect(what);
        kv
    }

    fn restore(&mut self, image: &ConversationKv, upto: i64) -> ConvResult<()> {
        let target = KvTarget { layer: self.f.layer, st: &self.f.st, g: &self.f.g, upto, has_index_rows: self.index };
        kv_restore(image, target, &mut self.mem)
    }

    fn reject_hybrid_streaming(&mut self) {
        let layer = self.f.layer;
        for unsupported in [1, 2] {
            self.f.st.kv_mode = unsupported;
            let bytes = kv_bytes(&self.f.st, &self.f.g, 9, true);
            assert_eq!(bytes, 0, "hybrid streaming/ring rejected without block-mover abort");
            let mut invalid = ConversationKv::default();
            let target = KvTarget { layer, st: &self.f.st, g: &self.f.g, upto: 9, has_index_rows: true };
            assert!(
                kv_save(&mut invalid, target, 0, &mut self.mem, None).is_err(),
                "hybrid streaming/ring capture fails closed"
            );
        }
        self.f.st.kv_mode = 0;
    }

    fn reject_bad_extents(&mut self) {
        let (layer, index) = (self.f.layer, self.index);
        for bad in [-1i64, 97, i64::MAX] {
            let mut invalid = ConversationKv::default();
            let target = KvTarget { layer, st: &self.f.st, g: &self.f.g, upto: bad, has_index_rows: index };
            assert!(
                kv_save(&mut invalid, target, 0, &mut self.mem, None).is_err(),
                "reject invalid save extent before allocation"
            );
            assert!(self.restore(&invalid, bad).is_err(), "reject invalid restore extent before copying");
            assert_eq!(kv_bytes(&self.f.st, &self.f.g, bad, index), 0, "invalid extent cannot overflow byte estimate");
        }
    }

    fn assert_value_only(&mut self, a: &ConversationKv, upto: i64) {
        assert!(
            a.k.is_empty() && a.k_scale.is_empty() && !self.f.st.k_q && !self.f.st.host.k_q,
            "V-only snapshot and resident/host pools have no K"
        );
        let mut wrong = a.clone();
        wrong.format = KV_INT8;
        assert!(self.restore(&wrong, upto).is_err(), "reject K+V snapshot in V-only state");
    }

    /// The draft ring holds the restored pages.
    fn assert_ring_pages(&self, a: &ConversationKv, upto: i64) {
        let (f, fmt) = (&self.f, self.fmt);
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
        let (pool, buffer) = if fmt == KV_VALUE_INT8 { (KvPool::V, &a.v) } else { (KvPool::K, &a.k) };
        for page in b0..b1 {
            let at = (page % f.st.n_slots) as usize * code_block;
            let got = self.mem.get(kv_region(f.layer, pool, true))[at..at + code_block].to_vec();
            let mut expected = vec![0u8; code_block];
            assert!(buffer.read(&mut expected, page as usize * code_block), "read segmented expected draft page");
            assert_eq!(got, expected, "draft ring contains restored pages");
        }
    }

    /// #293: INT8 K/V saved through the Hadamard rotation never restores into a state without it, nor the reverse.
    fn assert_rotation_mismatch(&mut self, a: &ConversationKv, upto: i64) {
        self.f.st.kv_rot = true;
        let rotated = self.save(upto, "save rotated INT8");
        assert!(self.restore(a, upto).is_err(), "unrotated image into a rotated state rejected");
        self.f.st.kv_rot = false;
        assert!(self.restore(&rotated, upto).is_err(), "rotated image into an unrotated state rejected");
        self.restore(a, upto).expect("unrotated image still restores");
    }

    /// Save A, change the state to B, restore A over it and compare byte for byte.
    fn restore_round_trip(&mut self, upto: i64) -> ConversationKv {
        self.f.fill(&mut self.mem, 13);
        let a = self.save(upto, "save A");
        if self.fmt == KV_VALUE_INT8 {
            self.assert_value_only(&a, upto);
        }
        let estimate = kv_bytes(&self.f.st, &self.f.g, upto, self.index);
        assert_eq!(a.bytes(), estimate, "size estimate equals snapshot payload");
        self.f.fill(&mut self.mem, 177);
        let b = self.save(upto, "save B");
        assert!(upto == 0 || !equal(&a, &b), "fixture changes state");
        self.restore(&a, upto).expect("restore A over B");
        let restored = self.save(upto, "read back restored A");
        assert!(equal(&a, &restored), "A/B/A byte-exact K/V and indexer state");
        a
    }

    fn cycle(&mut self, upto: i64) {
        let a = self.restore_round_trip(upto);
        let (layer, index) = (self.f.layer, self.index);
        let target = KvTarget { layer, st: &self.f.st, g: &self.f.g, upto, has_index_rows: index };
        kv_verify(&a, target, &mut self.mem)
            .expect("verify restored authoritative and resident bytes without rewriting them");
        if self.mode == 1 {
            assert!(self.mem.page_tables[&layer].iter().all(|&x| x == -1), "stale VRAM pages invalidated");
        }
        if self.mode == 2 && upto > 0 {
            self.assert_ring_pages(&a, upto);
        }
        let mut bad = a.clone();
        bad.head_dim += 1;
        assert!(self.restore(&bad, upto).is_err(), "reject incompatible geometry");
        if self.fmt == KV_INT8 {
            self.assert_rotation_mismatch(&a, upto);
        }
        if !a.k.is_empty() {
            bad = a.clone();
            bad.k.pop_back().unwrap();
            assert!(self.restore(&bad, upto).is_err(), "reject malformed payload");
        }
    }
}

pub(super) fn kv_level(fmt: i32, mode: i32) {
    let mut mem = HostMemory::new();
    let f = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
    let mut level = Level { f, mem, fmt, mode, index: mode != 2 };
    if fmt == HYBRID {
        level.reject_hybrid_streaming();
    }
    level.reject_bad_extents();
    for upto in [0i64, 1, 3, 4, 5, 63, 64, 65, 96] {
        level.cycle(upto);
    }
}
