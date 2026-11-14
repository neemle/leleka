//! `PrefixConfig::defer_decode_tail` (`LELEKA_PREFIX_PARK_ASYNC`): the checkpoint at the end of the decode is taken
//! after the response, from the same device state, and is the checkpoint the immediate path takes.
use super::{
    Block, ChunkOutcome, Fake, PrefixConfig, PrefixServe, State, TailMode, begin_request, cfg, doc, read_chunks,
    session, tail_serve,
};

fn deferring() -> PrefixServe<State, Block> {
    PrefixServe::new(PrefixConfig { tail: TailMode::Reply, defer_decode_tail: true, ..cfg() }, 1024, 1 << 30, "test")
}

/// An agent turn up to the end of the decode: `begin`, the prompt, the decode of `reply`; returns the session's
/// tokens and what `after_decode` answered. The request is not finished.
fn decode_turn(
    s: &mut PrefixServe<State, Block>,
    d: &mut Fake,
    (prompt, reply): (&[i32], &[i32]),
) -> (Vec<i32>, ChunkOutcome) {
    let (_, resume) = begin_request(s, d, prompt);
    read_chunks(s, d, prompt, (resume, None));
    s.after_prefill(d, prompt).unwrap();
    let mut consumed = prompt[..prompt.len() - 1].to_vec();
    let decoded: Vec<i32> =
        std::iter::once(prompt[prompt.len() - 1]).chain(reply[..reply.len() - 1].iter().copied()).collect();
    d.read(&decoded, consumed.len());
    consumed.extend_from_slice(&decoded);
    let outcome = s.after_decode(d, &consumed).unwrap();
    (consumed, outcome)
}

/// What a store holds, for comparing two caches.
fn shape(s: &PrefixServe<State, Block>) -> (usize, usize, usize, usize) {
    (s.node_count(), s.block_count(), s.bytes(), s.live_tokens())
}

#[test]
fn the_deferral_is_off_by_default() {
    assert!(!PrefixConfig::auto().defer_decode_tail);
    assert!(!cfg().defer_decode_tail);
}

#[test]
fn a_deferred_checkpoint_is_taken_after_the_response_and_equals_the_immediate_one() {
    let (mut now, mut later) = (tail_serve(TailMode::Reply), deferring());
    let (mut d_now, mut d_later) = (Fake::new(), Fake::new());
    let (first, reply) = (session(1, 0, 4, 12), doc(33, 0, 300));
    let (consumed, immediate) = decode_turn(&mut now, &mut d_now, (&first, &reply));
    now.finish(true);
    let (consumed_later, deferred) = decode_turn(&mut later, &mut d_later, (&first, &reply));
    assert_eq!(consumed, consumed_later);
    assert_eq!(deferred, ChunkOutcome::Deferred);
    let before = shape(&later);
    assert!(before.0 < shape(&now).0, "the decode-end node is not in the store while the response is produced");
    // the request is finished (its claim on the buffer ends) and then the response is out
    later.finish(true);
    let taken = later.after_response(&mut d_later).unwrap().expect("a checkpoint was deferred");
    let (
        ChunkOutcome::Admitted { tokens, new_blocks, bytes, .. },
        ChunkOutcome::Admitted { tokens: t, new_blocks: n, bytes: b, .. },
    ) = (taken, immediate)
    else {
        panic!("both paths admit: {taken:?} / {immediate:?}");
    };
    assert_eq!((tokens, new_blocks, bytes), (t, n, b));
    assert_eq!(shape(&later), shape(&now), "the same nodes, blocks, bytes and live claim");
    assert_eq!(later.after_response(&mut d_later).unwrap(), None, "taken once");
}

#[test]
fn the_next_turn_resumes_from_the_deferred_checkpoint_exactly_as_from_the_immediate_one() {
    let (mut now, mut later) = (tail_serve(TailMode::Reply), deferring());
    let (mut d_now, mut d_later) = (Fake::new(), Fake::new());
    let (first, reply) = (session(1, 0, 4, 12), doc(33, 0, 300));
    decode_turn(&mut now, &mut d_now, (&first, &reply));
    now.finish(true);
    let (consumed, _) = decode_turn(&mut later, &mut d_later, (&first, &reply));
    later.finish(true);
    later.after_response(&mut d_later).unwrap();
    let mut second = first.clone();
    second.extend(reply.iter().copied());
    second.extend(doc(34, 0, 60));
    let (a, b) =
        (now.begin(&mut d_now, &second).unwrap().unwrap(), later.begin(&mut d_later, &second).unwrap().unwrap());
    assert_eq!(a.resume, consumed.len(), "the end of the previous decode");
    assert_eq!((a.resume, a.switched, a.branch, a.copied_tokens), (b.resume, b.switched, b.branch, b.copied_tokens));
    assert_eq!((d_now.position, d_now.digest), (d_later.position, d_later.digest));
}

#[test]
fn a_deferred_checkpoint_nobody_took_is_dropped_by_the_next_request_and_by_invalidate() {
    let mut s = deferring();
    let mut d = Fake::new();
    let (first, reply) = (session(1, 0, 4, 12), doc(33, 0, 300));
    decode_turn(&mut s, &mut d, (&first, &reply));
    s.finish(true);
    let nodes = s.node_count();
    // the next request starts first: the device state the checkpoint named is gone
    s.begin(&mut d, &session(2, 0, 3, 5)).unwrap();
    assert_eq!(s.after_response(&mut d).unwrap(), None);
    assert_eq!(s.node_count(), nodes, "nothing was parked");
    decode_turn(&mut s, &mut d, (&first, &reply));
    s.finish(true);
    s.invalidate();
    assert_eq!(s.after_response(&mut d).unwrap(), None);
    assert_eq!(s.node_count(), 0);
}

#[test]
fn nothing_is_deferred_when_the_tail_is_off_or_the_request_bypasses_the_cache() {
    let mut off = PrefixServe::<State, Block>::new(
        PrefixConfig { tail: TailMode::Prompt, defer_decode_tail: true, ..cfg() },
        1024,
        1 << 30,
        "test",
    );
    let mut d = Fake::new();
    let (first, reply) = (session(1, 0, 4, 12), doc(33, 0, 300));
    let (_, outcome) = decode_turn(&mut off, &mut d, (&first, &reply));
    assert_eq!(outcome, ChunkOutcome::Nothing);
    assert_eq!(off.after_response(&mut d).unwrap(), None);
    let mut bypass = deferring();
    bypass.set_bypass(true);
    let (_, outcome) = decode_turn(&mut bypass, &mut Fake::new(), (&first, &reply));
    assert_eq!(outcome, ChunkOutcome::Nothing);
    assert_eq!(bypass.after_response(&mut Fake::new()).unwrap(), None);
}
