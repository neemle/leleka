//! Scenario and property tests of the conversation manager against a
//! simulated model.
//!
//! The simulated device keeps its real byte regions (running state, K/V pools,
//! indexer rows, the drafter's ring) in a [`HostMemory`] and "reads" tokens by
//! writing bytes that are a pure function of the token prefix. After every
//! `begin_request` the device state must therefore be EXACTLY the state of a
//! fresh read of `ids[..resume]`: that is the contract of a resume, whatever
//! path produced it (live continuation, checkpoint restore, parked restore,
//! zero), and it is checked byte for byte.

use super::binding::{DeviceEngine, SessionDevice};
use super::cache::ConversationImageKey;
use super::manager::{ConversationManager, ConversationOptions, RequestStart};
use super::model::{
    IdxKind, KvLayer, KvPool, ModelGeometry, SessionShape, SessionSpec, StateMemory, StateRegion,
};
use super::snapshot_tests::{Fixture, kv_region};
use super::state::state_sizes;
use super::testing::HostMemory;
use crate::prompt::{PromptOptions, PromptPath, PromptPlan};

const TURN: i32 = 248045;
const MAX_CELLS: usize = 256;
const PAGE: usize = 4;
const SLOTS: usize = 4;

fn hash(ids: &[i32]) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(1099511628211);
        }
    }
    h
}

fn pat(seed: u64, tag: u64, j: usize) -> u8 {
    let mixed = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left((tag % 63) as u32 + 1)
        ^ tag.wrapping_mul(0xA5);
    (mixed >> ((j % 8) * 8)) as u8 ^ (j / 8) as u8 ^ tag as u8
}

fn pattern(seed: u64, tag: u64, len: usize) -> Vec<u8> {
    (0..len).map(|j| pat(seed, tag, j)).collect()
}

struct SimDevice {
    mem: HostMemory,
    g: ModelGeometry,
    ple: bool,
    available: Option<u64>,
    zeroed: usize,
    draft_restores: Vec<usize>,
    steering: Vec<bool>,
}

fn idx(kind: IdxKind) -> StateRegion {
    StateRegion::Idx { layer: 0, kind }
}

impl SimDevice {
    fn per(&self) -> usize {
        self.g.head_dim as usize * 2
    }
    fn row_bytes(&self) -> usize {
        self.g.idx_key_dim as usize * 4
    }

    fn write_cell(&mut self, layer: KvLayer, ids: &[i32], c: usize) {
        let seed = hash(&ids[..=c]);
        let per = self.per();
        for (i, pool) in [KvPool::K, KvPool::V].into_iter().enumerate() {
            let at = (c / PAGE) * PAGE * per + (c % PAGE) * per; // one KV head
            let tag = 10 + 2 * i as u64 + if layer == KvLayer::Draft { 100 } else { 0 };
            self.mem.get_mut(kv_region(layer, pool, false))[at..at + per]
                .copy_from_slice(&pattern(seed, tag, per));
        }
    }

    fn mirror_ring(&mut self, pages: std::ops::Range<usize>) {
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
    fn read(&mut self, ids: &[i32], from: usize, to: usize) {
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
    fn assert_prefix_state(&self, ids: &[i32], l: usize, ctx: &str) {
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

impl SessionDevice for SimDevice {
    fn zero_session(&mut self) -> Result<(), String> {
        self.zeroed += 1;
        for bytes in self.mem.regions.values_mut() {
            bytes.fill(0);
        }
        self.mem.ple_prev = [-1, -1];
        Ok(())
    }
    fn restore_draft(&mut self, resume: usize) -> Result<(), String> {
        self.draft_restores.push(resume);
        let end = resume.div_ceil(PAGE);
        self.mirror_ring(end.saturating_sub(SLOTS)..end);
        Ok(())
    }
    fn set_steering(&mut self, enabled: bool) {
        self.steering.push(enabled);
    }
    fn available_memory(&mut self) -> Option<u64> {
        self.available
    }
}

struct World {
    dev: SimDevice,
    ss: SessionSpec,
    draft: super::model::QsaDesc,
    g: ModelGeometry,
    mgr: ConversationManager,
}

const GIB: u64 = 1 << 30;

fn options() -> ConversationOptions {
    ConversationOptions {
        prompt_cache: 4,
        prompt_cache_every: 1_000_000,
        conversation_cache_bytes: 64 << 20,
        conversation_cache_slots: 4,
        conversation_cache_min_free_bytes: 0,
        incremental_capture: true,
        reread_checkpoints: false,
    }
}

fn world(options: ConversationOptions, ple: bool) -> World {
    let g = ModelGeometry {
        n_layers: 4,
        ssm_state_size: 2,
        ssm_v_heads: 2,
        ssm_conv_channels: 8,
        n_head_kv: 1,
        head_dim: 64,
        idx_key_dim: 8,
        ..ModelGeometry::default()
    };
    let mut mem = HostMemory::new();
    let pages = (MAX_CELLS / PAGE) as i64;
    let main = Fixture::with_geometry(&mut mem, KvLayer::Main(0), 0, 0, g, pages);
    let draft = Fixture::with_geometry(&mut mem, KvLayer::Draft, 0, 2, g, pages);
    let z = state_sizes(&g).unwrap();
    mem.put(StateRegion::Gdn, vec![0; z.gdn]);
    mem.put(StateRegion::PleHist, vec![0; if ple { z.ple } else { 0 }]);
    for (kind, n) in [
        (IdxKind::Tail, z.tail),
        (IdxKind::Dead, z.dead),
        (IdxKind::BlockPos, z.block_pos),
    ] {
        mem.put(idx(kind), vec![0; n]);
    }
    let mut st = main.st.clone();
    st.idx_tail = true;
    st.idx_dead = true;
    st.idx_block_pos = true;
    let ss = SessionSpec {
        shape: SessionShape {
            max_cells: MAX_CELLS as i64,
            layer_hi: g.n_layers,
            gdn_alloc: g.n_gdn_layers(),
            qsa_alloc: g.n_qsa_layers(),
            has_gdn_state: true,
            has_ple_hist: ple,
            ..Default::default()
        },
        qsa: vec![st],
    };
    let dev = SimDevice {
        mem,
        g,
        ple,
        available: Some(64 * GIB),
        zeroed: 0,
        draft_restores: Vec::new(),
        steering: Vec::new(),
    };
    World {
        dev,
        ss,
        draft: draft.st.clone(),
        g,
        mgr: ConversationManager::new(options),
    }
}

fn prompt_options(root_min: usize) -> PromptOptions {
    PromptOptions {
        root_min,
        ..PromptOptions::original_mode17(262144)
    }
}

/// A chat: `<|im_start|> system... ` then `turns` user/assistant turns, each
/// starting with the turn token. Content tokens derive from `salt`.
fn chat(salt: i32, system: usize, turns: &[usize]) -> Vec<i32> {
    let mut ids = vec![TURN];
    ids.extend((0..system as i32).map(|i| 1000 * salt + i + 1));
    for (t, &len) in turns.iter().enumerate() {
        ids.push(TURN);
        ids.extend((0..len as i32).map(|i| 1000 * salt + 100 * (t as i32 + 1) + i + 500));
    }
    ids
}

struct Run {
    start: RequestStart,
    consumed: Vec<i32>,
}

impl World {
    /// One whole request: begin, read the prompt per the plan with the
    /// manager's checkpoints, decode `gen` (all but the last token commit),
    /// finish. `stop_after` cancels after that many prompt actions.
    fn request(
        &mut self,
        ids: &[i32],
        imgs: &[ConversationImageKey],
        cvec: bool,
        gen_tokens: &[i32],
        stop_after: Option<usize>,
        root_min: usize,
    ) -> Result<Run, String> {
        let mut engine = DeviceEngine {
            device: &mut self.dev,
            geometry: &self.g,
            session: &self.ss,
            draft: &self.draft,
        };
        let start = self
            .mgr
            .begin_request(&mut engine, ids, imgs, cvec)
            .map_err(|e| e.0)?;
        let resume = if start.reread_to.is_some() {
            0
        } else {
            start.resume
        };
        self.dev
            .assert_prefix_state(ids, resume, "state after begin_request");
        let prompt: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let plan = PromptPlan::new(
            &prompt,
            start.resume,
            start.reread_to,
            None,
            prompt_options(root_min),
            256,
        )
        .map_err(|e| format!("{e:?}"))?;
        let mut at = start.read_from;
        for (done_actions, action) in plan.enumerate() {
            if action.path == PromptPath::FinalSeed {
                break;
            }
            if stop_after == Some(done_actions) {
                self.mgr.finish_request(Vec::new(), imgs, true);
                return Ok(Run {
                    start,
                    consumed: Vec::new(),
                });
            }
            assert_eq!(action.first, at, "plan is contiguous");
            self.dev
                .read(ids, action.first, action.first + action.count);
            at += action.count;
            let mut engine = DeviceEngine {
                device: &mut self.dev,
                geometry: &self.g,
                session: &self.ss,
                draft: &self.draft,
            };
            self.mgr
                .after_prompt_action(&mut engine, ids, imgs, &action)
                .map_err(|e| e.0)?;
        }
        // The last prompt token and the committed generated tokens read through verify windows.
        let mut consumed = ids.to_vec();
        consumed.extend_from_slice(&gen_tokens[..gen_tokens.len().saturating_sub(1)]);
        self.dev.read(&consumed, at, consumed.len());
        self.dev
            .assert_prefix_state(&consumed, consumed.len(), "state after the request");
        self.mgr.finish_request(consumed.clone(), imgs, false);
        Ok(Run { start, consumed })
    }
}

fn gen_tokens(salt: i32, n: usize) -> Vec<i32> {
    (0..n as i32).map(|i| 90_000 + salt * 100 + i).collect()
}

/// Deterministic xorshift for the property test.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[path = "manager_tests/continuing_chat_reuses.rs"]
mod continuing_chat_reuses;
#[path = "manager_tests/byte_budget_and_slot.rs"]
mod byte_budget_and_slot;
#[path = "manager_tests/random_conversation_traffic_always_resum.rs"]
mod random_conversation_traffic_always_resum;
