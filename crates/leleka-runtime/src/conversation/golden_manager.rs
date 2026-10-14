//! Differential test of [`ConversationManager`] against the conversation
//! block of `generate.cpp` (transliterated in `golden/gen_manager_golden.cpp`
//! over the real C++ cache, eviction policy and memory admission): 28 random
//! serving traces of 30 requests each, with parking budgets, memory telemetry,
//! steering flips, cancelled prompts, invalid parked images and the
//! checkpoint re-read check. Every request's resume decision and the complete
//! cache/chain state after it must match.

use super::cache::{
    ConversationCheckpoint, ConversationImageKey, ConversationKvReuse, SavedConversation,
};
use super::manager::{ConversationManager, ConversationOptions, SessionEngine};
use super::model::{ConvError, ConvResult};
use super::snapshot::{ConversationView, RestoreOutcome};
use crate::backend::original_prompt::{PromptOptions, PromptPath, PromptPlan};
use serde_json::Value;

const PAYLOAD: usize = 100;

/// The synthetic device of the C++ harness: fixed-size payloads, no memory.
struct Synthetic {
    available: Option<u64>,
    validate_fails: bool,
}

fn image_of(view: &ConversationView<'_>) -> SavedConversation {
    let mut s = SavedConversation::default();
    s.live.ids = view.ids.to_vec();
    s.live.imgs = view.images.to_vec();
    s.live.gdn = vec![1; PAYLOAD];
    s.cvec = view.cvec;
    s.checkpoints = view.checkpoints.to_vec();
    s
}

impl SessionEngine for Synthetic {
    fn snapshot_bytes(&mut self, view: &ConversationView<'_>) -> ConvResult<usize> {
        Ok(image_of(view).bytes())
    }
    fn snapshot_capture_bytes(
        &mut self,
        _: &ConversationKvReuse,
        view: &ConversationView<'_>,
    ) -> ConvResult<usize> {
        Ok(image_of(view).bytes())
    }
    fn snapshot_save(
        &mut self,
        view: &ConversationView<'_>,
        _: ConversationKvReuse,
        _: &mut usize,
    ) -> ConvResult<SavedConversation> {
        Ok(image_of(view))
    }
    fn snapshot_validate(&mut self, _: &SavedConversation) -> ConvResult<()> {
        if self.validate_fails {
            Err(ConvError("injected".into()))
        } else {
            Ok(())
        }
    }
    fn snapshot_restore(&mut self, _: &SavedConversation) -> RestoreOutcome {
        RestoreOutcome::Restored
    }
    fn checkpoint_save(&mut self, c: &mut ConversationCheckpoint) -> ConvResult<()> {
        c.gdn = vec![2; PAYLOAD];
        Ok(())
    }
    fn checkpoint_restore(&mut self, _: &ConversationCheckpoint) -> ConvResult<()> {
        Ok(())
    }
    fn synchronize(&mut self) -> ConvResult<()> {
        Ok(())
    }
    fn zero_session(&mut self) -> ConvResult<()> {
        Ok(())
    }
    fn restore_draft(&mut self, _: usize) -> ConvResult<()> {
        Ok(())
    }
    fn set_steering(&mut self, _: bool) {}
    fn available_memory(&mut self) -> Option<u64> {
        self.available
    }
}

fn runs(v: &Value) -> Vec<i32> {
    let mut out = Vec::new();
    for run in v.as_array().unwrap() {
        let (start, len) = (
            run[0].as_i64().unwrap() as i32,
            run[1].as_i64().unwrap() as i32,
        );
        out.extend((0..len).map(|i| start + i));
    }
    out
}

fn imgs(v: &Value) -> Vec<ConversationImageKey> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| ConversationImageKey {
            start: p[0].as_i64().unwrap(),
            hash: p[1].as_u64().unwrap(),
        })
        .collect()
}

#[test]
fn manager_decisions_match_the_generate_cpp_policy() {
    let golden: Value = serde_json::from_str(include_str!("golden/manager_golden.json")).unwrap();
    let mut totals = [0usize; 5];
    for (t, trace) in golden["traces"].as_array().unwrap().iter().enumerate() {
        let o = &trace["options"];
        let options = ConversationOptions {
            prompt_cache: o["prompt_cache"].as_i64().unwrap(),
            prompt_cache_every: o["every"].as_i64().unwrap(),
            conversation_cache_bytes: o["cache_bytes"].as_u64().unwrap() as usize,
            conversation_cache_slots: o["slots"].as_u64().unwrap() as usize,
            conversation_cache_min_free_bytes: o["min_free"].as_u64().unwrap(),
            incremental_capture: o["incremental"].as_bool().unwrap(),
            reread_checkpoints: o["reread"].as_bool().unwrap(),
        };
        let plan_options = PromptOptions {
            root_min: o["root"].as_u64().unwrap() as usize,
            turn_token: Some(o["turn"].as_u64().unwrap() as u32),
            ..PromptOptions::original_mode17(262144)
        };
        let mut mgr = ConversationManager::new(options);
        let mut parks = 0usize;
        for (step, req) in trace["requests"].as_array().unwrap().iter().enumerate() {
            let ctx = format!("trace {t} request {step}");
            let ids = runs(&req["ids"]);
            let images = imgs(&req["imgs"]);
            let available = req["available"].as_i64().unwrap();
            let mut engine = Synthetic {
                available: (available >= 0).then_some(available as u64),
                validate_fails: req["validate_fails"].as_bool().unwrap(),
            };
            let want = &req["expect"];
            let start = mgr
                .begin_request(&mut engine, &ids, &images, req["cvec"].as_bool().unwrap())
                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(
                start.resume as i64,
                want["resume"].as_i64().unwrap(),
                "{ctx}: resume"
            );
            assert_eq!(
                start.from_live,
                want["from_live"].as_bool().unwrap(),
                "{ctx}: from_live"
            );
            let restored = start.restored.map(|(tokens, live)| (tokens as i64, live));
            let expected_restored = match &want["restored"] {
                Value::Null => None,
                pair => Some((pair[0].as_i64().unwrap(), pair[1].as_bool().unwrap())),
            };
            assert_eq!(restored, expected_restored, "{ctx}: restored");
            assert_eq!(
                start.reread_to.map_or(-1, |v| v as i64),
                want["reread_to"].as_i64().unwrap(),
                "{ctx}: reread_to"
            );
            assert_eq!(
                start.read_from as i64,
                want["read_from"].as_i64().unwrap(),
                "{ctx}: read_from"
            );
            let prompt: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
            let plan = PromptPlan::new(
                &prompt,
                start.resume,
                start.reread_to,
                None,
                plan_options,
                256,
            )
            .unwrap_or_else(|e| panic!("{ctx}: {e:?}"));
            let stop_after = req["stop_after"].as_i64().unwrap();
            let mut cancelled = false;
            for (actions, action) in plan.enumerate() {
                if action.path == PromptPath::FinalSeed {
                    break;
                }
                if stop_after >= 0 && actions as i64 == stop_after {
                    cancelled = true;
                    break;
                }
                mgr.after_prompt_action(&mut engine, &ids, &images, &action)
                    .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            }
            let generated = req["gen"].as_i64().unwrap() as usize;
            let consumed_len = if cancelled {
                0
            } else {
                ids.len() + generated - 1
            };
            if !cancelled {
                let mut consumed = ids.clone();
                consumed
                    .extend((0..generated as i32 - 1).map(|i| 200000 + ids.len() as i32 * 10 + i));
                mgr.finish_request(consumed, &images, false);
            } else {
                mgr.finish_request(Vec::new(), &images, true);
            }
            assert_eq!(
                consumed_len as i64,
                want["consumed"].as_i64().unwrap(),
                "{ctx}: consumed"
            );
            parks += mgr
                .take_events()
                .iter()
                .filter(|e| e.starts_with("conversation cache: parked "))
                .count();
            // The state after the request.
            let state = &want["state"];
            assert_eq!(
                mgr.live().len() as i64,
                state["live"].as_i64().unwrap(),
                "{ctx}: live length"
            );
            assert_eq!(
                mgr.live_ok(),
                state["live_ok"].as_bool().unwrap(),
                "{ctx}: live_ok"
            );
            assert_eq!(
                mgr.cvec_cached(),
                state["cvec"].as_bool().unwrap(),
                "{ctx}: cvec"
            );
            let chain: Vec<(i64, u64)> = mgr
                .checkpoints()
                .iter()
                .map(|c| (c.ids.len() as i64, c.used))
                .collect();
            let expected: Vec<(i64, u64)> = state["checks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p[0].as_i64().unwrap(), p[1].as_u64().unwrap()))
                .collect();
            assert_eq!(
                chain, expected,
                "{ctx}: checkpoint chain (length, LRU stamp)"
            );
            assert_eq!(
                mgr.check_clock(),
                state["clock"].as_u64().unwrap(),
                "{ctx}: LRU clock"
            );
            assert_eq!(
                mgr.next_periodic_checkpoint(),
                state["pp_next"].as_i64().unwrap(),
                "{ctx}: next periodic checkpoint"
            );
            let cache = mgr.cache();
            let c = &state["cache"];
            assert_eq!(
                cache.size() as u64,
                c["size"].as_u64().unwrap(),
                "{ctx}: cache size"
            );
            assert_eq!(
                cache.bytes() as u64,
                c["bytes"].as_u64().unwrap(),
                "{ctx}: cache bytes"
            );
            assert_eq!(
                cache.evictions() as u64,
                c["evictions"].as_u64().unwrap(),
                "{ctx}: evictions"
            );
            assert_eq!(
                cache.superseded() as u64,
                c["superseded"].as_u64().unwrap(),
                "{ctx}: superseded"
            );
            assert_eq!(
                cache.retained_bytes() as u64,
                c["retained"].as_u64().unwrap(),
                "{ctx}: retained"
            );
            assert_eq!(
                parks as u64,
                state["parks"].as_u64().unwrap(),
                "{ctx}: parked images"
            );
            let path = if restored.is_some() {
                0
            } else if start.resume == 0 {
                1
            } else if start.from_live {
                2
            } else {
                3
            };
            totals[path] += 1;
            totals[4] += usize::from(cancelled);
        }
    }
    assert!(
        totals.iter().all(|&n| n >= 20),
        "the traces cover every path: {totals:?}"
    );
}
