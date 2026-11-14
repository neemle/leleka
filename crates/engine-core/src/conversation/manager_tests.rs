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
    IdxKind, KvLayer, KvPool, ModelGeometry, RingBlocks, SessionShape, SessionSpec, StateMemory, StateRegion,
};
use super::snapshot_tests::{Fixture, FixtureGeometry, kv_region};
use super::state::state_sizes;
use super::testing::HostMemory;
use crate::prompt::{PlanLimits, PromptOptions, PromptPath, PromptPlan, ResumePoint};

const TURN: i32 = 248045;
const MAX_CELLS: usize = 256;
const PAGE: usize = 4;
const SLOTS: usize = 4;

struct SimDevice {
    mem: HostMemory,
    g: ModelGeometry,
    ple: bool,
    available: Option<u64>,
    zeroed: usize,
    draft_restores: Vec<usize>,
    steering: Vec<bool>,
}

struct World {
    dev: SimDevice,
    ss: SessionSpec,
    draft: super::model::QsaDesc,
    g: ModelGeometry,
    mgr: ConversationManager,
}

const GIB: u64 = 1 << 30;

struct Run {
    start: RequestStart,
    consumed: Vec<i32>,
}

/// Deterministic xorshift for the property test.
struct Rng(u64);

#[path = "manager_tests/budget_and_failure_rules.rs"]
mod budget_and_failure_rules;
#[path = "manager_tests/continuing_chat_reuses.rs"]
mod continuing_chat_reuses;
#[path = "manager_tests/random_traffic_resumes_into_exact_prefix_state.rs"]
mod random_traffic_resumes_into_exact_prefix_state;

mod hash;
use hash::idx;
mod sim_device_session_device;
use sim_device_session_device::ReplayedRequest;
use sim_device_session_device::chat;
use sim_device_session_device::gen_tokens;
use sim_device_session_device::options;
use sim_device_session_device::world;
