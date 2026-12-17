//! Unit tests of this module (split out of its file; the test ids are unchanged).

use super::*;
use crate::prefix_cache::hash::chain;

#[derive(Debug)]
struct Payload(usize);
impl ByteSize for Payload {
    fn byte_size(&self) -> usize {
        self.0
    }
}
const G: usize = 8;
const STATE: usize = 100;
const BLOCK: usize = 30;

fn store(budget: usize) -> PrefixStore<Payload, Payload> {
    PrefixStore::new(StoreConfig {
        block_tokens: G,
        budget_bytes: budget,
        max_nodes: 64,
        policy: PolicyParams::default(),
    })
}
fn tokens(session: i32, shared_blocks: usize, blocks: usize) -> Vec<i32> {
    // `shared_blocks` identical leading blocks, then blocks private to `session`
    let mut t = Vec::new();
    for j in 0..blocks {
        for i in 0..G {
            t.push(if j < shared_blocks { (j * G + i) as i32 } else { session * 10_000 + (j * G + i) as i32 });
        }
    }
    t
}
/// Insert the node at `blocks` of `t` the way the serving code does. `Exists` stands for "now cached".
fn put(s: &mut PrefixStore<Payload, Payload>, t: &[i32], blocks: usize, frontier: bool) -> Consider {
    let prefix = &t[..blocks * G];
    match s.consider(prefix, frontier, STATE, BLOCK) {
        Consider::Admit(c) => {
            let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
            s.commit(c, prefix, Payload(STATE), blocks_in).unwrap();
            s.check_invariants();
            Consider::Exists
        }
        other => other,
    }
}

/// Insert a tail node (a checkpoint between two grid points) the way the serving code does.
fn put_tail(s: &mut PrefixStore<Payload, Payload>, t: &[i32], len: usize) -> Consider {
    let prefix = &t[..len];
    match s.consider_tail(prefix, true, STATE, BLOCK) {
        Consider::Admit(c) => {
            let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
            s.commit_tail(c, prefix, NodePayload { state: Payload(STATE), blocks: blocks_in }, Payload(BLOCK / 2))
                .unwrap();
            s.check_invariants();
            Consider::Exists
        }
        other => other,
    }
}

/// Insert a tail node that leaves the tail ending at `keep` standing (the decode-end checkpoint of a request).
fn put_tail_keeping(s: &mut PrefixStore<Payload, Payload>, t: &[i32], len: usize, keep: usize) {
    let prefix = &t[..len];
    match s.consider_tail(prefix, true, STATE, BLOCK) {
        Consider::Admit(c) => {
            let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
            let payload = NodePayload { state: Payload(STATE), blocks: blocks_in };
            let tail = KeptTail { tail: Payload(BLOCK / 2), keep_end: Some(keep) };
            s.commit_tail_keeping(c, prefix, payload, tail).unwrap();
            s.check_invariants();
        }
        other => panic!("not admitted: {other:?}"),
    }
}

const MINUTE: u64 = 60_000;

#[path = "tests/hit_by_another_session.rs"]
mod hit_by_another_session;
#[path = "tests/new_sessions_at_a_branch_point.rs"]
mod new_sessions_at_a_branch_point;
#[path = "tests/request_resumes_from.rs"]
mod request_resumes_from;
#[path = "tests/sessions_and_nodes_agree.rs"]
mod sessions_and_nodes_agree;
#[path = "tests/sessions_on_a_full_store.rs"]
mod sessions_on_a_full_store;
#[path = "tests/two_tails_under_one_parent.rs"]
mod two_tails_under_one_parent;
