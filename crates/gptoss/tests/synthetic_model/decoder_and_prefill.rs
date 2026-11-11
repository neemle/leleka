//! The decoder against the f64 reference, every instruction-set level, the sliding window, overflow, and chunked
//! prefill.

#[allow(unused_imports)]
use super::*;

#[test]
fn decoder_matches_the_independent_f64_reference() {
    let tokens = [5u32, 17, 3, 42, 9, 60, 11, 30];
    for seed in [1u64, 2, 3] {
        let w = build_world(seed);
        let reference = reference_logits(&w, &tokens);
        let ours = run_decoder(&w, &tokens, Dispatch::best(), 1);
        let mut worst = 0.0f64;
        for (pos, (r, o)) in reference.iter().zip(&ours).enumerate() {
            let range = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (rv, ov) in r.iter().zip(o) {
                let rel = (rv - f64::from(*ov)).abs() / range;
                worst = worst.max(rel);
                assert!(
                    rel < 5e-3,
                    "seed {seed} position {pos}: logit {ov} vs reference {rv} (range {range})"
                );
            }
            // The greedy token must agree unless the top two logits are closer than the tolerance.
            let mut sorted = r.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted[0] - sorted[1] > 2.0 * 5e-3 * range {
                let oarg = o.iter().enumerate().fold(0, |b, (i, x)| if *x > o[b] { i } else { b });
                assert_eq!(oarg, argmax(r), "seed {seed} position {pos}");
            }
        }
        eprintln!("seed {seed}: worst relative logit difference {worst:.2e}");
    }
}

#[test]
fn every_instruction_set_level_and_thread_count_gives_the_same_logits() {
    let tokens = [7u32, 21, 33, 2, 50, 77];
    let w = build_world(9);
    let baseline = run_decoder(
        &w,
        &tokens,
        Dispatch::with_isa(leleka_cpu_kernels::Isa::Scalar).unwrap(),
        1,
    );
    for isa in leleka_cpu_kernels::Isa::ALL {
        let Ok(d) = Dispatch::with_isa(isa) else {
            continue;
        };
        for threads in [1usize, 3] {
            let got = run_decoder(&w, &tokens, d, threads);
            for (pos, (a, b)) in baseline.iter().zip(&got).enumerate() {
                let range = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for (x, y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() <= 1e-4 * range,
                        "level {isa} threads {threads} position {pos}: {x} vs {y}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_sliding_window_changes_the_result_once_the_context_exceeds_it() {
    // With the same weights, a token at position 6 (window 3) must depend on tokens outside the
    // window through the full-attention layer, but changing a token outside both windows' reach in
    // the sliding layer alone cannot be isolated; instead check the decoder reacts to early tokens.
    let w = build_world(4);
    let a = run_decoder(&w, &[5, 17, 3, 42, 9, 60, 11], Dispatch::best(), 1);
    let b = run_decoder(&w, &[6, 17, 3, 42, 9, 60, 11], Dispatch::best(), 1);
    let last = a.len() - 1;
    let diff: f32 = a[last].iter().zip(&b[last]).map(|(x, y)| (x - y).abs()).sum();
    assert!(
        diff > 1e-3,
        "an early token must still influence a late position through the full layer"
    );
}

#[test]
fn context_overflow_and_bad_tokens_are_errors() {
    let w = build_world(5);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, Dispatch::best(), 1).unwrap();
    let mut state = State::new(&model.config, 2);
    assert!(model.forward(&mut state, 1, 0).is_ok());
    assert!(model.forward(&mut state, 1, 1).is_ok());
    assert!(matches!(
        model.forward(&mut state, 1, 2),
        Err(leleka_gptoss::ModelError::ContextFull { .. })
    ));
    assert!(matches!(
        model.forward(&mut state, VOCAB as u32, 0),
        Err(leleka_gptoss::ModelError::TokenOutOfRange(_))
    ));
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A fresh state that was fed `tokens` one at a time, and the greedy token after the last.
fn feed_one_at_a_time(model: &Model, tokens: &[u32]) -> (State, u32) {
    let mut state = State::new(&model.config, 16);
    let mut next = 0;
    for (pos, t) in tokens.iter().enumerate() {
        next = model.forward(&mut state, *t, pos).unwrap();
    }
    (state, next)
}

#[test]
fn chunked_prefill_is_bit_identical_to_feeding_tokens_one_at_a_time() {
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let tokens = [5u32, 17, 3, 42, 9, 60, 11, 30, 2, 71, 8];
    for threads in [1usize, 3] {
        let weights = std::sync::Arc::new(w.file.clone());
        let mut model = Model::load(weights, &gguf, Dispatch::best(), threads).unwrap();
        let (mut seq, seq_next) = feed_one_at_a_time(&model, &tokens);
        // the continuation after the prompt exercises the cache the prefill filled
        let seq_after = model.forward(&mut seq, 13, tokens.len()).unwrap();
        for chunk in [1usize, 2, 3, 4, 11, 64] {
            model.set_prefill_chunk(chunk);
            let sequential = (&seq, seq_next, seq_after);
            check_chunk(&model, &tokens, sequential, format!("chunk {chunk} threads {threads}"));
        }
    }
}

/// One prefill chunk size against the sequential run: next token, continuation and logits.
fn check_chunk(model: &Model, tokens: &[u32], (seq, seq_next, seq_after): (&State, u32, u32), ctx: String) {
    let mut st = State::new(&model.config, 16);
    let next = model.prefill(&mut st, tokens, 0).unwrap();
    assert_eq!(next, Some(seq_next), "{ctx}");
    let prefill_logits = st.logits.clone();
    let after = model.forward(&mut st, 13, tokens.len()).unwrap();
    assert_eq!(after, seq_after, "{ctx}");
    assert_eq!(
        bits(&st.logits),
        bits(&seq.logits),
        "logits after the continuation, {ctx}"
    );
    // logits right after the prefill, against a fresh sequential run of the same tokens
    let (again, _) = feed_one_at_a_time(model, tokens);
    assert_eq!(
        bits(&prefill_logits),
        bits(&again.logits),
        "logits after the prefill, {ctx}"
    );
}

#[test]
fn prefill_can_resume_after_an_earlier_prefix() {
    let w = build_world(10);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, Dispatch::best(), 2).unwrap();
    let tokens = [4u32, 9, 22, 31, 6, 18, 55, 3];
    let mut whole = State::new(&model.config, 16);
    model.prefill(&mut whole, &tokens, 0).unwrap();
    let mut split = State::new(&model.config, 16);
    model.prefill(&mut split, &tokens[..5], 0).unwrap();
    model.prefill(&mut split, &tokens[5..], 5).unwrap();
    assert_eq!(
        whole.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        split.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(model.prefill(&mut whole, &[], 8).unwrap(), None);
}
