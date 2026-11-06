//! The verify mode: replay and compare against the captured answers.

use super::*;

/// The production ids against the original implementation, the counted tokens and the decoded text.
fn check_prompt_ids(reference: &Tokenizer, round: usize, prompt: &str, counted: usize) -> Vec<u32> {
    let fast = reference.encode(prompt, true).unwrap();
    let slow = reference.encode_reference(prompt, true).unwrap();
    assert_eq!(
        fast, slow,
        "round {round}: fast path ids differ from the reference"
    );
    assert_eq!(
        fast.len(),
        counted,
        "round {round}: input_tokens differs from the ids"
    );
    assert!(
        reference.decodes_to(&fast, prompt.as_bytes()),
        "round {round}: ids do not decode to the prompt"
    );
    fast
}

fn ids_fnv(ids: &[u32]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for id in ids {
        hash = (hash ^ u64::from(*id)).wrapping_mul(0x100000001b3);
    }
    hash
}

/// The round whose history is the captured request must reproduce the captured prompt ids.
fn check_capture(reference: &Tokenizer, session: &Session, round: usize, fast: &[u32]) {
    if fast == session.capture_ids.as_slice() {
        return;
    }
    let at = fast
        .iter()
        .zip(&session.capture_ids)
        .position(|(a, b)| a != b)
        .unwrap_or(fast.len().min(session.capture_ids.len()));
    let window = |ids: &[u32]| {
        let (from, to) = (at.saturating_sub(12), (at + 12).min(ids.len()));
        reference.decode(&ids[from..to]).unwrap_or_default()
    };
    panic!(
        "round {round}: differs from the captured engine prompt at token {at} (mine {} tokens, capture {}):
  mine:    {:?}
  capture: {:?}",
        fast.len(),
        session.capture_ids.len(),
        window(fast),
        window(&session.capture_ids)
    );
}

fn take_prompt(stack: &Stack) -> String {
    let prompt = stack.marks.last_prompt.lock().unwrap().take();
    prompt.expect("prompt")
}

/// One verified round; true when it was the round of the captured request.
async fn verify_round(
    reference: &Tokenizer,
    session: &Session,
    stack: &Stack,
    conn: &mut TcpStream,
    round: usize,
) -> bool {
    let counted = token_count(conn, session, round).await;
    let body = body_at(session, round, false);
    let reply = request(conn, "/v1/responses", &body, false).await;
    assert_eq!(reply.status, 200, "round {round}");
    let prompt = take_prompt(stack);
    let fast = check_prompt_ids(reference, round, &prompt, counted);
    println!(
        "PROMPT round={round} tokens={} prompt_fnv={:016x} ids_fnv={:016x}",
        fast.len(),
        fnv(prompt.as_bytes()),
        ids_fnv(&fast)
    );
    if session.rounds[round] != session.capture_items || session.capture_ids.is_empty() {
        return false;
    }
    check_capture(reference, session, round, &fast);
    println!(
        "CAPTURE round={round} tokens={} identical to the captured prompt ids",
        fast.len()
    );
    true
}

/// Equivalence on real data. For every round of the session (`--verify-step n` takes every n-th) the prompt the engine
/// received is tokenized by the production path and by the original implementation (`encode_reference`) and must give
/// the same ids, the ids must decode back to the text, `/v1/responses/input_tokens` must count them, and the round
/// whose history is exactly what the captured Codex request held must reproduce the captured prompt ids (the ids the
/// real engine prefilled). Prints one
/// `PROMPT round fnv ids_fnv` line per round so two builds can be diffed.
pub(super) async fn verify<F>(tokenizer_dir: &Path, session: &Session, make: &F, args: &[String])
where
    F: AsyncFn(Arc<EngineMarks>) -> Box<dyn Backend>,
{
    KEEP_PROMPT.store(true, Ordering::Relaxed);
    let reference = Tokenizer::from_assets(tokenizer_dir).expect("tokenizer assets");
    let step: usize = arg(args, "--verify-step")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let stack = start_stack(tokenizer_dir, make).await;
    let mut conn = connect(stack.addr).await;
    let mut checked = 0;
    let mut captured = false;
    for round in 0..session.rounds.len() {
        if round % step != 0 && session.rounds[round] != session.capture_items {
            continue;
        }
        captured |= verify_round(&reference, session, &stack, &mut conn, round).await;
        checked += 1;
    }
    stack.stop().await;
    println!("VERIFY ok rounds={checked} capture_checked={captured}");
}
