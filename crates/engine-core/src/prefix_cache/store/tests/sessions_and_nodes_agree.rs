//! Pins the invariant that ties `sessions` to `nodes`: after an insert, a lookup, an eviction, a budget squeeze and
//! an expiry sweep, every node's session has an entry and the per-session node counts agree. `check_invariants` is
//! what asserts it, and the store's own insert helpers call it after every admission; this runs it at the other
//! points too, where a session entry could outlive its last node or a node could be entered without one.

use super::{BLOCK, G, MINUTE, STATE, put, put_tail, store, tokens};

#[test]
fn every_node_has_a_session_entry_and_the_counts_agree_after_insert_lookup_and_eviction() {
    let mut s = store(4 * (STATE + 2 * BLOCK));
    for session in 1..=4 {
        s.tick_at(100, (session as u64) * MINUTE);
        let t = tokens(session, 1, 4);
        put(&mut s, &t, 3, true);
        put_tail(&mut s, &t, 3 * G + 3);
        // a lookup and the hit it records refresh a session without adding or removing a node
        if let Some(m) = s.longest_match(&t, t.len()) {
            s.record_hit(&m);
        }
        s.check_invariants();
    }
    // the retention sweep drops whole sessions: an entry must not outlive the last of its nodes
    s.set_now(120 * MINUTE);
    assert!(s.expire() > 0, "nothing expired");
    s.check_invariants();
    // an eviction of a node that is not the last of its session, and one that is
    for (key, _) in s.heads() {
        s.evict(key);
        s.check_invariants();
    }
    s.set_budget(STATE + BLOCK);
    s.check_invariants();
    s.clear();
    s.check_invariants();
}
