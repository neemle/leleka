//! The simulated world of the manager tests: `SimDevice` as a `SessionDevice`, the small model geometry, the
//! `World` that replays requests (reading a prompt plan into device state) and the chat and token generators.

use super::{
    ConversationImageKey, ConversationManager, ConversationOptions, DeviceEngine, Fixture, FixtureGeometry, GIB,
    HostMemory, IdxKind, KvLayer, MAX_CELLS, ModelGeometry, PAGE, PlanLimits, PromptOptions, PromptPath, PromptPlan,
    ResumePoint, Rng, Run, SLOTS, SessionDevice, SessionShape, SessionSpec, SimDevice, StateRegion, TURN, World, idx,
    state_sizes,
};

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

pub(super) fn options() -> ConversationOptions {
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

/// The small model the simulated device runs.
fn world_geometry() -> ModelGeometry {
    ModelGeometry {
        n_layers: 4,
        ssm_state_size: 2,
        ssm_v_heads: 2,
        ssm_conv_channels: 8,
        n_head_kv: 1,
        head_dim: 64,
        idx_key_dim: 8,
        ..ModelGeometry::default()
    }
}

/// The session owning one QSA layer with the state `st`.
fn world_session(g: &ModelGeometry, ple: bool, st: crate::conversation::model::QsaDesc) -> SessionSpec {
    SessionSpec {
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
    }
}

pub(super) fn world(options: ConversationOptions, ple: bool) -> World {
    let g = world_geometry();
    let mut mem = HostMemory::new();
    let pages = (MAX_CELLS / PAGE) as i64;
    let geometry = FixtureGeometry { g, n_pages: pages };
    let main = Fixture::with_geometry(&mut mem, KvLayer::Main(0), 0, 0, geometry);
    let draft = Fixture::with_geometry(&mut mem, KvLayer::Draft, 0, 2, geometry);
    let z = state_sizes(&g).unwrap();
    mem.put(StateRegion::Gdn, vec![0; z.gdn]);
    mem.put(StateRegion::PleHist, vec![0; if ple { z.ple } else { 0 }]);
    for (kind, n) in [(IdxKind::Tail, z.tail), (IdxKind::Dead, z.dead), (IdxKind::BlockPos, z.block_pos)] {
        mem.put(idx(kind), vec![0; n]);
    }
    let mut st = main.st.clone();
    st.idx_tail = true;
    st.idx_dead = true;
    st.idx_block_pos = true;
    let ss = world_session(&g, ple, st);
    let dev = SimDevice {
        mem,
        g,
        ple,
        available: Some(64 * GIB),
        zeroed: 0,
        draft_restores: Vec::new(),
        steering: Vec::new(),
    };
    World { dev, ss, draft: draft.st.clone(), g, mgr: ConversationManager::new(options) }
}

pub(super) fn prompt_options(root_min: usize) -> PromptOptions {
    PromptOptions { root_min, ..PromptOptions::original_mode17(262144) }
}

/// A chat: `<|im_start|> system... ` then `turns` user/assistant turns, each
/// starting with the turn token. Content tokens derive from `salt`.
pub(super) fn chat(salt: i32, system: usize, turns: &[usize]) -> Vec<i32> {
    let mut ids = vec![TURN];
    ids.extend((0..system as i32).map(|i| 1000 * salt + i + 1));
    for (t, &len) in turns.iter().enumerate() {
        ids.push(TURN);
        ids.extend((0..len as i32).map(|i| 1000 * salt + 100 * (t as i32 + 1) + i + 500));
    }
    ids
}

/// A request to replay: its prompt ids, image keys and whether the control-vector steering is on.
#[derive(Clone, Copy)]
pub(super) struct ReplayedRequest<'a> {
    ids: &'a [i32],
    image_keys: &'a [ConversationImageKey],
    steering_enabled: bool,
}

impl<'a> ReplayedRequest<'a> {
    /// The request that sends `ids` with the image keys `image_keys`; `steering_enabled` turns the steering on.
    pub(super) fn new(ids: &'a [i32], image_keys: &'a [ConversationImageKey], steering_enabled: bool) -> Self {
        Self { ids, image_keys, steering_enabled }
    }
}

impl World {
    /// Read the prompt per the plan with the manager's checkpoints; the position reached, or `None` when the request
    /// was cancelled after `stop_after` actions.
    fn read_plan(
        &mut self,
        ids: &[i32],
        imgs: &[ConversationImageKey],
        plan: PromptPlan<'_>,
        (read_from, stop_after): (usize, Option<usize>),
    ) -> Result<Option<usize>, String> {
        let mut at = read_from;
        for (done_actions, action) in plan.enumerate() {
            if action.path == PromptPath::FinalSeed {
                break;
            }
            if stop_after == Some(done_actions) {
                return Ok(None);
            }
            assert_eq!(action.first, at, "plan is contiguous");
            self.dev.read(ids, action.first, action.first + action.count);
            at += action.count;
            let mut engine =
                DeviceEngine { device: &mut self.dev, geometry: &self.g, session: &self.ss, draft: &self.draft };
            self.mgr.after_prompt_action(&mut engine, ids, imgs, &action).map_err(|e| e.0)?;
        }
        Ok(Some(at))
    }

    /// One whole request: begin, read the prompt per the plan with the
    /// manager's checkpoints, decode `gen` (all but the last token commit),
    /// finish. `stop_after` cancels after that many prompt actions.
    pub(super) fn request(
        &mut self,
        req: ReplayedRequest<'_>,
        gen_tokens: &[i32],
        stop_after: Option<usize>,
        root_min: usize,
    ) -> Result<Run, String> {
        let ReplayedRequest { ids, image_keys: imgs, steering_enabled: cvec } = req;
        let mut engine =
            DeviceEngine { device: &mut self.dev, geometry: &self.g, session: &self.ss, draft: &self.draft };
        let start = self.mgr.begin_request(&mut engine, ids, imgs, cvec).map_err(|e| e.0)?;
        let resume = if start.reread_to.is_some() { 0 } else { start.resume };
        self.dev.assert_prefix_state(ids, resume, "state after begin_request");
        let prompt: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let resume = ResumePoint { resume: start.resume, reread_to: start.reread_to };
        let plan = PromptPlan::new(&prompt, resume, None, PlanLimits::new(prompt_options(root_min), 256))
            .map_err(|e| format!("{e:?}"))?;
        let Some(at) = self.read_plan(ids, imgs, plan, (start.read_from, stop_after))? else {
            self.mgr.finish_request(Vec::new(), imgs, true);
            return Ok(Run { start, consumed: Vec::new() });
        };
        // The last prompt token and the committed generated tokens read through verify windows.
        let mut consumed = ids.to_vec();
        consumed.extend_from_slice(&gen_tokens[..gen_tokens.len().saturating_sub(1)]);
        self.dev.read(&consumed, at, consumed.len());
        self.dev.assert_prefix_state(&consumed, consumed.len(), "state after the request");
        self.mgr.finish_request(consumed.clone(), imgs, false);
        Ok(Run { start, consumed })
    }
}

pub(super) fn gen_tokens(salt: i32, n: usize) -> Vec<i32> {
    (0..n as i32).map(|i| 90_000 + salt * 100 + i).collect()
}
impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}
