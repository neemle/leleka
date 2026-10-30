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
use crate::backend::original_prompt::{PromptOptions, PromptPath, PromptPlan};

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

#[test]
fn a_continuing_chat_reuses_the_live_session_without_a_copy() {
    let mut w = world(options(), false);
    let p1 = chat(1, 20, &[10]);
    let r1 = w
        .request(&p1, &[], true, &gen_tokens(1, 6), None, 8)
        .unwrap();
    assert_eq!((r1.start.resume, r1.start.from_live), (0, false));
    // Next request: the history as the client re-renders it, plus a new turn.
    let mut p2 = r1.consumed.clone();
    p2.push(TURN);
    p2.extend([7, 8, 9]);
    let r2 = w
        .request(&p2, &[], true, &gen_tokens(2, 5), None, 8)
        .unwrap();
    assert!(r2.start.from_live, "continues the live session");
    assert_eq!(r2.start.resume, r1.consumed.len());
    assert!(r2.start.restored.is_none());
    assert_eq!(
        w.dev.draft_restores,
        vec![r1.consumed.len()],
        "the drafter ring is re-synchronised on a resume"
    );
    assert_eq!(
        w.dev.zeroed, 1,
        "only the first request started from an empty sequence"
    );
}

#[test]
fn an_identical_prompt_still_reads_its_last_token() {
    let mut w = world(options(), false);
    let p = chat(2, 12, &[8]);
    let first = w
        .request(&p, &[], true, &gen_tokens(1, 1), None, 8)
        .unwrap();
    // gen of one token commits nothing: the session holds exactly the prompt.
    assert_eq!(first.consumed, p);
    let second = w
        .request(&p, &[], true, &gen_tokens(2, 3), None, 8)
        .unwrap();
    assert!(
        second.start.resume < p.len(),
        "the last token always starts the first verify window"
    );
}

#[test]
fn a_rewritten_tail_resumes_from_the_turn_boundary_checkpoint() {
    let mut w = world(options(), false);
    let p1 = chat(3, 16, &[10, 12]);
    let r1 = w
        .request(&p1, &[], true, &gen_tokens(1, 6), None, 64)
        .unwrap();
    let turn_at = p1.iter().rposition(|&t| t == TURN).unwrap();
    assert!(
        w.mgr.checkpoints().iter().any(|c| c.ids.len() == turn_at),
        "checkpoint at the last turn boundary"
    );
    // The client re-renders the last turn differently (e.g. dropped thinking).
    let mut p2 = p1[..turn_at].to_vec();
    p2.push(TURN);
    p2.extend([42, 43, 44, 45, 46]);
    let r2 = w
        .request(&p2, &[], true, &gen_tokens(2, 4), None, 64)
        .unwrap();
    assert!(!r2.start.from_live);
    assert_eq!(
        r2.start.resume, turn_at,
        "restored the checkpoint at the turn boundary"
    );
    assert!(r1.consumed.len() > turn_at);
}

#[test]
fn the_shared_root_is_pinned_while_other_checkpoints_rotate() {
    let mut options = options();
    options.prompt_cache = 3;
    let mut w = world(options, false);
    let system = 24;
    let mut root_len = None;
    for chat_no in 0..8 {
        let ids = chat(10 + chat_no, system, &[6, 6, 6]);
        // Every chat shares the system prompt (same salt for it) via a common prefix.
        let mut shared = chat(1, system, &[]);
        shared.extend_from_slice(&ids[1 + system..]);
        w.request(&shared, &[], true, &gen_tokens(1, 4), None, 8)
            .unwrap();
        let checks = w.mgr.checkpoints();
        assert!(checks.len() <= 3, "chain capacity honoured");
        let root = checks.first().expect("a checkpoint exists");
        let expected_root = shared.iter().skip(1).position(|&t| t == TURN).unwrap() + 1;
        assert_eq!(
            root.ids.len(),
            expected_root,
            "chat {chat_no}: the chain root is the end of the system prompt"
        );
        root_len.get_or_insert(root.ids.len());
        for pair in checks.windows(2) {
            assert!(
                pair[1].ids.starts_with(&pair[0].ids),
                "the chain is a prefix chain"
            );
        }
    }
    // A brand-new chat sharing only the system prompt mounts through the root.
    let mut fresh = chat(1, system, &[]);
    fresh.extend([TURN, 5, 6, 7, 8, 9, 10]);
    let r = w
        .request(&fresh, &[], true, &gen_tokens(3, 3), None, 8)
        .unwrap();
    assert_eq!(
        r.start.resume,
        root_len.unwrap(),
        "new chats read only what follows the pinned root"
    );
    assert!(!r.start.from_live);
}

#[test]
fn switching_between_conversations_parks_and_restores_exactly() {
    let mut w = world(options(), false);
    let a1 = chat(1, 20, &[10]);
    let ra = w
        .request(&a1, &[], true, &gen_tokens(1, 6), None, 8)
        .unwrap();
    let b1 = chat(2, 18, &[14]);
    let rb = w
        .request(&b1, &[], true, &gen_tokens(2, 6), None, 8)
        .unwrap();
    assert!(rb.start.restored.is_none() && rb.start.resume == 0);
    assert_eq!(w.mgr.cache().size(), 1, "A was parked when B took over");
    let events = w.mgr.take_events();
    assert!(
        events
            .iter()
            .any(|e| e.contains("parked") && e.contains(&format!("{} tokens", ra.consumed.len()))),
        "{events:?}"
    );
    // Back to A: its next turn.
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1, 2, 3, 4]);
    let r = w
        .request(&a2, &[], true, &gen_tokens(3, 4), None, 8)
        .unwrap();
    assert_eq!(
        r.start.restored.map(|(tokens, _)| tokens),
        Some(ra.consumed.len()),
        "A restored from RAM"
    );
    assert_eq!(r.start.resume, ra.consumed.len());
    assert!(r.start.from_live);
    assert_eq!(w.mgr.cache().size(), 1, "B is parked now");
    // And B again.
    let mut b2 = rb.consumed.clone();
    b2.extend([TURN, 9, 9, 9]);
    let r = w
        .request(&b2, &[], true, &gen_tokens(4, 4), None, 8)
        .unwrap();
    assert_eq!(
        r.start.restored.map(|(tokens, _)| tokens),
        Some(rb.consumed.len())
    );
}

#[test]
fn a_restored_conversations_retained_kv_never_serves_another_conversation() {
    // Upstream f8ff3420: a retained K/V image tracked a token COUNT, so after another conversation took the session the next park
    // reused the first conversation's K/V for the new one. Here the retained image is dropped as soon as a request rewrites the
    // session below the cells it claims, and every restore below is checked cell by cell against the tokens it names.
    let mut w = world(options(), false);
    let a1 = chat(1, 20, &[10]);
    let ra = w.request(&a1, &[], true, &gen_tokens(1, 6), None, 8).unwrap();
    let b1 = chat(2, 18, &[14]);
    let rb = w.request(&b1, &[], true, &gen_tokens(2, 6), None, 8).unwrap();
    assert_eq!(w.mgr.cache().retained_bytes(), 0, "nothing was restored yet");
    // back to A: restored, its K/V is kept so the next park of A copies only what changed
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1, 2, 3, 4]);
    let r = w.request(&a2, &[], true, &gen_tokens(3, 4), None, 8).unwrap();
    assert!(r.start.restored.is_some());
    assert!(w.mgr.cache().retained_bytes() > 0, "the restore retained A's K/V");
    w.mgr.take_events();
    // a third conversation takes the session from A (resume 0): A is parked, and the retained image is consumed by A's own park only
    let c1 = chat(3, 16, &[12]);
    let rc = w.request(&c1, &[], true, &gen_tokens(4, 6), None, 8).unwrap();
    assert_eq!(rc.start.resume, 0);
    assert_eq!(w.mgr.cache().retained_bytes(), 0, "C never inherits A's retained K/V");
    let events = w.mgr.take_events();
    let parked_a = events.iter().filter(|e| e.contains("parked ") && e.contains(&format!("{} tokens", r.consumed.len()))).count();
    assert_eq!(parked_a, 1, "{events:?}");
    // every conversation comes back with exactly its own cells (the harness asserts the device state after each begin_request)
    for (conv, tag) in [(r.consumed.clone(), 5), (rb.consumed.clone(), 6), (rc.consumed.clone(), 7)] {
        let mut next = conv.clone();
        next.extend([TURN, tag, tag, tag]);
        let back = w.request(&next, &[], true, &gen_tokens(tag, 3), None, 8).unwrap();
        assert_eq!(back.start.restored.map(|(tokens, _)| tokens).unwrap_or(back.start.resume), conv.len(), "tag {tag}");
    }
}

#[test]
fn a_parked_conversation_restores_through_its_checkpoint_when_the_tail_was_rewritten() {
    let mut w = world(options(), false);
    let a1 = chat(1, 20, &[10, 10]);
    let ra = w
        .request(&a1, &[], true, &gen_tokens(1, 6), None, 64)
        .unwrap();
    let turn_at = a1.iter().rposition(|&t| t == TURN).unwrap();
    let b1 = chat(2, 18, &[14]);
    w.request(&b1, &[], true, &gen_tokens(2, 6), None, 64)
        .unwrap();
    let mut a2 = a1[..turn_at].to_vec();
    a2.extend([TURN, 77, 78, 79, 80]);
    let r = w
        .request(&a2, &[], true, &gen_tokens(3, 4), None, 64)
        .unwrap();
    assert_eq!(
        r.start.restored,
        Some((turn_at, false)),
        "restored the parked image, mounted its checkpoint"
    );
    assert_eq!(r.start.resume, turn_at);
    assert!(ra.consumed.len() > turn_at);
}

#[test]
fn parking_is_off_by_default_and_the_live_session_is_simply_replaced() {
    let mut off = options();
    off.conversation_cache_bytes = 0;
    let mut w = world(off, false);
    let ra = w
        .request(&chat(1, 20, &[10]), &[], true, &gen_tokens(1, 6), None, 8)
        .unwrap();
    w.request(&chat(2, 18, &[14]), &[], true, &gen_tokens(2, 6), None, 8)
        .unwrap();
    assert_eq!(w.mgr.cache().size(), 0);
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1]);
    let r = w
        .request(&a2, &[], true, &gen_tokens(3, 3), None, 8)
        .unwrap();
    assert_eq!(
        (r.start.resume, r.start.restored),
        (0, None),
        "A is gone and is read again"
    );
}

#[test]
fn physical_memory_admission_gates_parking() {
    for available in [None, Some(100 << 20)] {
        let mut o = options();
        o.conversation_cache_min_free_bytes = 128 << 20;
        let mut w = world(o, false);
        w.dev.available = available;
        w.request(&chat(1, 20, &[10]), &[], true, &gen_tokens(1, 6), None, 8)
            .unwrap();
        w.request(&chat(2, 18, &[14]), &[], true, &gen_tokens(2, 6), None, 8)
            .unwrap();
        assert_eq!(
            w.mgr.cache().size(),
            0,
            "unknown or short RAM never parks ({available:?})"
        );
        let events = w.mgr.take_events();
        assert!(
            events.iter().any(|e| e.contains("physical RAM admission")),
            "{events:?}"
        );
    }
    let mut o = options();
    o.conversation_cache_min_free_bytes = 128 << 20;
    let mut w = world(o, false);
    w.dev.available = Some(10 * GIB);
    w.request(&chat(1, 20, &[10]), &[], true, &gen_tokens(1, 6), None, 8)
        .unwrap();
    w.request(&chat(2, 18, &[14]), &[], true, &gen_tokens(2, 6), None, 8)
        .unwrap();
    assert_eq!(w.mgr.cache().size(), 1);
}

#[test]
fn the_byte_budget_and_slot_limit_evict_oldest_first() {
    let mut o = options();
    o.conversation_cache_slots = 2;
    let mut w = world(o, false);
    let mut runs = Vec::new();
    for salt in 1..=4 {
        runs.push((
            salt,
            w.request(
                &chat(salt, 16 + salt as usize, &[9]),
                &[],
                true,
                &gen_tokens(salt, 4),
                None,
                8,
            )
            .unwrap(),
        ));
    }
    // 4 chats: the live one is chat 4; parked are the two most recent others.
    assert_eq!(w.mgr.cache().size(), 2);
    assert_eq!(w.mgr.cache().evictions(), 1);
    assert!(w.mgr.cache().bytes() <= w.mgr.cache().budget());
    // chat 1 (evicted) comes back: nothing to restore
    let mut again = runs[0].1.consumed.clone();
    again.extend([TURN, 5]);
    let r = w
        .request(&again, &[], true, &gen_tokens(9, 3), None, 8)
        .unwrap();
    assert_eq!(r.start.restored, None);
    assert_eq!(r.start.resume, 0);
}

#[test]
fn an_incompatible_parked_image_is_discarded_and_the_request_falls_back() {
    let mut w = world(options(), false);
    let ra = w
        .request(&chat(1, 20, &[10]), &[], true, &gen_tokens(1, 6), None, 8)
        .unwrap();
    w.request(&chat(2, 18, &[14]), &[], true, &gen_tokens(2, 6), None, 8)
        .unwrap();
    assert_eq!(w.mgr.cache().size(), 1);
    // The runtime geometry changes under the parked image.
    w.g.n_expert = 256;
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1, 2]);
    let r = w
        .request(&a2, &[], true, &gen_tokens(3, 4), None, 8)
        .unwrap();
    assert_eq!(r.start.restored, None, "invalid image never restores");
    assert_eq!(r.start.resume, 0);
    let events = w.mgr.take_events();
    assert!(
        events
            .iter()
            .any(|e| e.contains("discard invalid snapshot")),
        "{events:?}"
    );
}

#[test]
fn a_failed_restore_transfer_is_fatal_to_the_request() {
    // Measure the device copies `begin_request` performs for A/B/A, then fail the last one.
    let scenario = |fail_last: Option<usize>| {
        let mut w = world(options(), false);
        let ra = w
            .request(&chat(1, 20, &[10]), &[], true, &gen_tokens(1, 6), None, 8)
            .unwrap();
        w.request(&chat(2, 18, &[14]), &[], true, &gen_tokens(2, 6), None, 8)
            .unwrap();
        let mut a2 = ra.consumed.clone();
        a2.extend([TURN, 1, 2]);
        w.dev.mem.reset_counters();
        if let Some(n) = fail_last {
            w.dev.mem.fail_copy = n;
        }
        let mut engine = DeviceEngine {
            device: &mut w.dev,
            geometry: &w.g,
            session: &w.ss,
            draft: &w.draft,
        };
        let result = w.mgr.begin_request(&mut engine, &a2, &[], true);
        (
            result.map(|s| s.resume),
            w.dev.mem.copy_calls,
            ra.consumed.len(),
        )
    };
    let (ok, copies, expected) = scenario(None);
    assert_eq!(ok.unwrap(), expected, "sanity: A is restored whole");
    assert!(copies > 5);
    for n in [copies, copies - 1, 1] {
        let (failed, _, _) = scenario(Some(n));
        let error = failed.expect_err("a failed transfer fails the request");
        assert!(!error.0.is_empty(), "copy {n}: {error}");
    }
}

#[test]
fn switching_steering_invalidates_checkpoints_and_isolates_parked_images() {
    let mut w = world(options(), false);
    let p = chat(1, 20, &[10, 10]);
    let r1 = w
        .request(&p, &[], true, &gen_tokens(1, 6), None, 64)
        .unwrap();
    assert!(!w.mgr.checkpoints().is_empty());
    let mut same = r1.consumed.clone();
    same.extend([TURN, 3, 4]);
    let r2 = w
        .request(&same, &[], false, &gen_tokens(2, 4), None, 64)
        .unwrap();
    assert_eq!(
        r2.start.resume, 0,
        "a different steering mode never reuses the session"
    );
    assert!(!w.mgr.cvec_cached());
    assert_eq!(w.dev.steering.last(), Some(&false));
    // The old (steered) conversation was parked with its own steering mode.
    let r3 = w
        .request(&same, &[], true, &gen_tokens(3, 4), None, 64)
        .unwrap();
    assert_eq!(r3.start.restored.map(|(t, _)| t), Some(r1.consumed.len()));
    assert_eq!(w.dev.steering.last(), Some(&true));
}

#[test]
fn a_cancelled_prompt_keeps_its_checkpoints_but_not_a_live_session() {
    let mut w = world(options(), false);
    let p = chat(1, 100, &[30]);
    let cancelled = w
        .request(&p, &[], true, &gen_tokens(1, 4), Some(1), 8)
        .unwrap();
    assert!(cancelled.consumed.is_empty());
    assert!(
        !w.mgr.live_ok(),
        "the session is between two chunks: nothing to continue from"
    );
    assert!(
        w.mgr.checkpoints().iter().any(|c| c.ids.len() > 8),
        "checkpoints taken while reading survive"
    );
    let kept = w.mgr.checkpoints().last().unwrap().ids.len();
    let r = w
        .request(&p, &[], true, &gen_tokens(2, 4), None, 8)
        .unwrap();
    assert_eq!(
        r.start.resume, kept,
        "a retry mounts the deepest surviving checkpoint"
    );
    assert!(!r.start.from_live);
}

#[test]
fn periodic_checkpoints_follow_the_chunk_stride() {
    let mut o = options();
    o.prompt_cache_every = 8;
    o.prompt_cache = 6;
    let mut w = world(o, false);
    // No turn tokens inside: only periodic checkpoints can appear.
    let mut p = vec![TURN];
    p.extend(1..=120);
    w.request(&p, &[], true, &gen_tokens(1, 3), None, 1 << 20)
        .unwrap();
    let lens: Vec<usize> = w.mgr.checkpoints().iter().map(|c| c.ids.len()).collect();
    assert!(!lens.is_empty());
    assert!(lens.iter().all(|&l| l < p.len()));
}

#[test]
fn the_reread_check_zeroes_and_reads_a_checkpoint_again() {
    let mut o = options();
    o.reread_checkpoints = true;
    let mut w = world(o, false);
    let p1 = chat(5, 16, &[10, 12]);
    w.request(&p1, &[], true, &gen_tokens(1, 4), None, 64)
        .unwrap();
    let turn_at = p1.iter().rposition(|&t| t == TURN).unwrap();
    let mut p2 = p1[..turn_at].to_vec();
    p2.extend([TURN, 9, 9, 9, 9]);
    let r = w
        .request(&p2, &[], true, &gen_tokens(2, 3), None, 64)
        .unwrap();
    assert_eq!(r.start.reread_to, Some(turn_at));
    assert_eq!(r.start.read_from, 0);
}

#[test]
fn pictures_are_part_of_the_resume_identity() {
    let mut w = world(options(), false);
    let mut p = chat(1, 20, &[10]);
    let img = ConversationImageKey { start: 3, hash: 99 };
    let r1 = w
        .request(&p, &[img], true, &gen_tokens(1, 4), None, 64)
        .unwrap();
    p = r1.consumed.clone();
    p.extend([TURN, 4]);
    let same = w
        .request(&p, &[img], true, &gen_tokens(2, 3), None, 64)
        .unwrap();
    assert!(same.start.from_live && same.start.resume > 0);
    let other = ConversationImageKey {
        start: 3,
        hash: 100,
    };
    let mut p2 = same.consumed.clone();
    p2.extend([TURN, 5]);
    let changed = w
        .request(&p2, &[other], true, &gen_tokens(3, 3), None, 64)
        .unwrap();
    assert_eq!(
        changed.start.resume, 0,
        "same pad tokens, different pixels: nothing is reused"
    );
}

#[test]
fn the_ple_history_window_is_restored_with_the_checkpoint() {
    let mut w = world(options(), true);
    let p1 = chat(6, 16, &[10, 12]);
    w.request(&p1, &[], true, &gen_tokens(1, 4), None, 64)
        .unwrap();
    let turn_at = p1.iter().rposition(|&t| t == TURN).unwrap();
    let mut p2 = p1[..turn_at].to_vec();
    p2.extend([TURN, 1, 2, 3, 4]);
    let r = w
        .request(&p2, &[], true, &gen_tokens(2, 3), None, 64)
        .unwrap();
    assert_eq!(r.start.resume, turn_at);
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

#[test]
fn random_conversation_traffic_always_resumes_into_the_exact_prefix_state() {
    // How the resumes were reached, so the trace is known to cover every path.
    let mut paths = [0usize; 5]; // live, checkpoint, parked live, parked checkpoint, empty
    let mut parks = 0usize;
    for seed in 1..=16u64 {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut o = options();
        o.prompt_cache = 2 + rng.below(4) as i64;
        o.prompt_cache_every = if rng.below(3) == 0 {
            8 + rng.below(30) as i64
        } else {
            1_000_000
        };
        o.conversation_cache_slots = 1 + rng.below(4) as usize;
        o.conversation_cache_bytes = if rng.below(5) == 0 {
            0
        } else {
            (200 + rng.below(600)) as usize * 1024
        };
        o.reread_checkpoints = rng.below(7) == 0;
        let mut w = world(o, rng.below(4) == 0);
        // A few conversations that share (or not) a system prompt, each a list of turns.
        let mut convs: Vec<Vec<i32>> = Vec::new();
        let mut live_requests = 0;
        for step in 0..60 {
            let pick = rng.below(4);
            let ids: Vec<i32> = if convs.is_empty() || pick == 0 {
                let shared = rng.below(2) == 0;
                let mut c = chat(
                    if shared { 1 } else { 2 + rng.below(3) as i32 },
                    14 + rng.below(8) as usize,
                    &[],
                );
                c.extend([TURN]);
                c.extend((0..(3 + rng.below(12)) as i32).map(|i| 300 + i + rng.below(3) as i32));
                c
            } else {
                // Extend a previous request's history, rewrite its tail, or repeat it.
                let base = convs[rng.below(convs.len() as u64) as usize].clone();
                match rng.below(3) {
                    0 => {
                        let mut c = base;
                        c.extend([TURN]);
                        c.extend((0..(2 + rng.below(8)) as i32).map(|i| 700 + i));
                        c
                    }
                    1 => {
                        let cut = 1 + rng.below(base.len() as u64 - 1) as usize;
                        let mut c = base[..cut].to_vec();
                        c.extend(
                            (0..(2 + rng.below(8)) as i32).map(|i| 800 + i + rng.below(2) as i32),
                        );
                        c
                    }
                    _ => base,
                }
            };
            if ids.len() < 3 || ids.len() + 12 > MAX_CELLS {
                continue;
            }
            let cvec = rng.below(9) != 0;
            let stop = (rng.below(8) == 0).then(|| rng.below(3) as usize);
            let generated = gen_tokens(step, 1 + rng.below(8) as usize);
            let ctx = format!("seed {seed} step {step}");
            let run = w
                .request(&ids, &[], cvec, &generated, stop, 8)
                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let s = &run.start;
            let path = match (s.restored, s.resume, s.from_live) {
                (Some((_, true)), _, _) => 2,
                (Some((_, false)), _, _) => 3,
                (None, 0, _) => 4,
                (None, _, true) => 0,
                (None, _, false) => 1,
            };
            paths[path] += 1;
            parks += w
                .mgr
                .take_events()
                .iter()
                .filter(|e| e.contains("parked "))
                .count();
            if run.consumed.is_empty() {
                assert!(!w.mgr.live_ok(), "{ctx}");
            } else {
                live_requests += 1;
                convs.push(run.consumed.clone());
                assert_eq!(w.mgr.live(), &run.consumed[..], "{ctx}");
            }
            // Invariants of the chain and the cache.
            let checks = w.mgr.checkpoints();
            assert!(
                checks.len() as i64 <= w.mgr.options().prompt_cache,
                "{ctx}: chain capacity"
            );
            let mut previous = 0;
            for c in checks {
                assert!(
                    c.ids.len() > previous || previous == 0,
                    "{ctx}: chain strictly deepens"
                );
                previous = c.ids.len();
            }
            assert!(
                w.mgr.cache().bytes() <= w.mgr.cache().budget() || w.mgr.cache().budget() == 0,
                "{ctx}: budget"
            );
            assert!(
                w.mgr.cache().size() <= w.mgr.cache().slots().max(1),
                "{ctx}: slots"
            );
        }
        assert!(live_requests > 10, "the trace exercised real requests");
    }
    assert!(
        paths.iter().all(|&n| n >= 5),
        "every resume path was exercised: {paths:?}"
    );
    assert!(parks >= 20, "parking was exercised: {parks}");
}
