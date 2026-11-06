//! Moved out of the parent module by STRA-338: fn hash, fn pat, fn pattern, fn idx, impl SimDevice, impl StateMemory_for_SimDevice.

#[allow(unused_imports)]
use super::*;


pub(super) fn hash(ids: &[i32]) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(1099511628211);
        }
    }
    h
}

pub(super) fn pat(seed: u64, tag: u64, j: usize) -> u8 {
    let mixed = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left((tag % 63) as u32 + 1)
        ^ tag.wrapping_mul(0xA5);
    (mixed >> ((j % 8) * 8)) as u8 ^ (j / 8) as u8 ^ tag as u8
}

pub(super) fn pattern(seed: u64, tag: u64, len: usize) -> Vec<u8> {
    (0..len).map(|j| pat(seed, tag, j)).collect()
}

pub(super) fn idx(kind: IdxKind) -> StateRegion {
    StateRegion::Idx { layer: 0, kind }
}

impl SimDevice {
    pub(super) fn per(&self) -> usize {
        self.g.head_dim as usize * 2
    }
    pub(super) fn row_bytes(&self) -> usize {
        self.g.idx_key_dim as usize * 4
    }

    pub(super) fn write_cell(&mut self, layer: KvLayer, ids: &[i32], c: usize) {
        let seed = hash(&ids[..=c]);
        let per = self.per();
        for (i, pool) in [KvPool::K, KvPool::V].into_iter().enumerate() {
            let at = (c / PAGE) * PAGE * per + (c % PAGE) * per; // one KV head
            let tag = 10 + 2 * i as u64 + if layer == KvLayer::Draft { 100 } else { 0 };
            self.mem.get_mut(kv_region(layer, pool, false))[at..at + per]
                .copy_from_slice(&pattern(seed, tag, per));
        }
    }

    pub(super) fn mirror_ring(&mut self, pages: std::ops::Range<usize>) {
        for pool in [KvPool::K, KvPool::V] {
            let block = PAGE * self.per();
            let host = self
                .mem
                .get(kv_region(KvLayer::Draft, pool, false))
                .to_vec();
            let ring = self.mem.get_mut(kv_region(KvLayer::Draft, pool, true));
            for page in pages.clone() {
                let to = (page % SLOTS) * block;
                ring[to..to + block].copy_from_slice(&host[page * block..(page + 1) * block]);
            }
        }
    }

    /// Read `ids[from..to]` on top of the state of `ids[..from]`.
    pub(super) fn read(&mut self, ids: &[i32], from: usize, to: usize) {
        for c in from..to {
            self.write_cell(KvLayer::Main(0), ids, c);
            self.write_cell(KvLayer::Draft, ids, c);
        }
        let row = self.row_bytes();
        let dead = pattern(hash(&ids[..1]), 4, row);
        for r in from / 4..to / 4 {
            let at = r * row;
            self.mem
                .get_mut(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[at..at + row]
                .copy_from_slice(&pattern(hash(&ids[..(r + 1) * 4]), 5, row));
        }
        let p = &ids[..to];
        let seed = hash(p);
        let z = state_sizes(&self.g).unwrap();
        self.mem
            .get_mut(StateRegion::Gdn)
            .copy_from_slice(&pattern(seed, 1, z.gdn));
        if self.ple {
            self.mem
                .get_mut(StateRegion::PleHist)
                .copy_from_slice(&pattern(seed, 2, z.ple));
        }
        self.mem
            .get_mut(idx(IdxKind::Tail))
            .copy_from_slice(&pattern(seed, 3, z.tail));
        self.mem.get_mut(idx(IdxKind::Dead)).copy_from_slice(&dead);
        self.mem
            .get_mut(idx(IdxKind::BlockPos))
            .copy_from_slice(&((to / 4) as i32).to_le_bytes());
        let spare = (to / 4) * row;
        self.mem
            .get_mut(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[spare..spare + row]
            .copy_from_slice(&dead);
        self.mem.ple_prev = [
            if to >= 2 { ids[to - 2] } else { -1 },
            if to >= 1 { ids[to - 1] } else { -1 },
        ];
        self.mirror_ring(from / PAGE..to.div_ceil(PAGE));
    }

    /// The device must hold exactly the state of a fresh read of `ids[..l]`.
    pub(super) fn assert_prefix_state(&self, ids: &[i32], l: usize, ctx: &str) {
        let z = state_sizes(&self.g).unwrap();
        let row = self.row_bytes();
        let per = self.per();
        if l == 0 {
            for region in [
                StateRegion::Gdn,
                idx(IdxKind::Tail),
                idx(IdxKind::Dead),
                idx(IdxKind::BlockPos),
            ] {
                assert!(
                    self.mem.get(region).iter().all(|&b| b == 0),
                    "{ctx}: {region:?} not zero"
                );
            }
            assert_eq!(self.mem.ple_prev, [-1, -1], "{ctx}");
            return;
        }
        let seed = hash(&ids[..l]);
        assert_eq!(
            self.mem.get(StateRegion::Gdn),
            &pattern(seed, 1, z.gdn)[..],
            "{ctx}: gdn"
        );
        if self.ple {
            assert_eq!(
                self.mem.get(StateRegion::PleHist),
                &pattern(seed, 2, z.ple)[..],
                "{ctx}: ple"
            );
        }
        assert_eq!(
            self.mem.get(idx(IdxKind::Tail)),
            &pattern(seed, 3, z.tail)[..],
            "{ctx}: tail"
        );
        let dead = pattern(hash(&ids[..1]), 4, row);
        assert_eq!(
            self.mem.get(idx(IdxKind::Dead)),
            &dead[..],
            "{ctx}: dead key"
        );
        assert_eq!(
            self.mem.get(idx(IdxKind::BlockPos)),
            &((l / 4) as i32).to_le_bytes(),
            "{ctx}: block_pos"
        );
        assert_eq!(
            self.mem.ple_prev,
            [if l >= 2 { ids[l - 2] } else { -1 }, ids[l - 1]],
            "{ctx}: ple window"
        );
        let pooled = self
            .mem
            .get(kv_region(KvLayer::Main(0), KvPool::Pooled, false));
        for r in 0..l / 4 {
            assert_eq!(
                &pooled[r * row..(r + 1) * row],
                &pattern(hash(&ids[..(r + 1) * 4]), 5, row)[..],
                "{ctx}: pooled row {r}"
            );
        }
        assert_eq!(
            &pooled[(l / 4) * row..(l / 4 + 1) * row],
            &dead[..],
            "{ctx}: spare row"
        );
        for layer in [KvLayer::Main(0), KvLayer::Draft] {
            for (i, pool) in [KvPool::K, KvPool::V].into_iter().enumerate() {
                let tag = 10 + 2 * i as u64 + if layer == KvLayer::Draft { 100 } else { 0 };
                let bytes = self.mem.get(kv_region(layer, pool, false));
                for c in 0..l {
                    let at = (c / PAGE) * PAGE * per + (c % PAGE) * per;
                    assert_eq!(
                        &bytes[at..at + per],
                        &pattern(hash(&ids[..=c]), tag, per)[..],
                        "{ctx}: {layer:?}/{pool:?} cell {c}"
                    );
                }
            }
        }
        // The drafter's ring slots hold the last SLOTS pages of the prefix.
        let end = l.div_ceil(PAGE);
        let block = PAGE * per;
        for pool in [KvPool::K, KvPool::V] {
            let host = self.mem.get(kv_region(KvLayer::Draft, pool, false));
            let ring = self.mem.get(kv_region(KvLayer::Draft, pool, true));
            for page in end.saturating_sub(SLOTS)..end {
                let slot = (page % SLOTS) * block;
                // The last page may hold cells past `l`; compare the cells below it.
                let cells = (l - page * PAGE).min(PAGE);
                assert_eq!(
                    &ring[slot..slot + cells * per],
                    &host[page * block..page * block + cells * per],
                    "{ctx}: ring page {page}"
                );
            }
        }
    }
}

impl StateMemory for SimDevice {
    fn synchronize(&mut self) -> Result<(), String> {
        self.mem.synchronize()
    }
    fn read(&mut self, region: StateRegion, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        self.mem.read(region, offset, dst)
    }
    fn write(&mut self, region: StateRegion, offset: usize, src: &[u8]) -> Result<(), String> {
        self.mem.write(region, offset, src)
    }
    fn set_ple_prev(&mut self, prev: [i32; 2]) {
        self.mem.set_ple_prev(prev);
    }
    fn reset_streaming_residency(&mut self, layer: KvLayer) -> Result<(), String> {
        self.mem.reset_streaming_residency(layer)
    }
    fn restore_ring(
        &mut self,
        layer: KvLayer,
        format: i32,
        b0: i64,
        b1: i64,
        slots: i64,
    ) -> Result<(), String> {
        self.mem.restore_ring(layer, format, b0, b1, slots)
    }
}
