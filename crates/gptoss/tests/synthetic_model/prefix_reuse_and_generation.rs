//! Prefix reuse, greedy generation, per-position logits, and batches wider than one kernel call.

#[allow(unused_imports)]
use super::*;

fn logit_bits(s: &State) -> Vec<u32> {
    s.logits.iter().map(|v| v.to_bits()).collect()
}

/// The logit bits and next token of a fresh state that prefilled `tokens`.
fn fresh_prefill(model: &Model, tokens: &[u32]) -> (Vec<u32>, u32) {
    let mut s = State::new(&model.config, 16);
    let next = model.prefill(&mut s, tokens, 0).unwrap().unwrap();
    (logit_bits(&s), next)
}

/// Prefill `prompt` into `st` with reuse: it reuses and computes the expected counts and matches a fresh prefill.
fn assert_reuse_matches_fresh(model: &Model, st: &mut State, prompt: &[u32], expected: (usize, usize)) {
    let r = model.prefill_reuse(st, prompt).unwrap();
    assert_eq!((r.reused, r.computed), expected);
    assert_eq!((logit_bits(st), r.next), fresh_prefill(model, prompt));
}

#[test]
fn prefix_reuse_keeps_the_common_prefix_and_matches_a_fresh_prefill_bit_for_bit() {
    let w = build_world(12);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let mut model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, Dispatch::best(), 2).unwrap();
    model.set_prefill_chunk(3);
    let first = [4u32, 9, 22, 31, 6, 18];
    let mut st = State::new(&model.config, 16);
    let r = model.prefill_reuse(&mut st, &first).unwrap();
    assert_eq!((r.reused, r.computed), (0, 6));
    // generated tokens are cached too, so the next prompt can extend past the old prompt
    model.forward(&mut st, 13, 6).unwrap();
    assert_eq!(st.cached_tokens(), &[4, 9, 22, 31, 6, 18, 13]);

    // same prompt again: everything but the last token is reused
    assert_reuse_matches_fresh(&model, &mut st, &first, (5, 1));
    // a longer prompt that extends the old one
    assert_reuse_matches_fresh(&model, &mut st, &[4u32, 9, 22, 31, 6, 18, 40, 2, 7], (6, 3));
    // a prompt that diverges in the middle
    assert_reuse_matches_fresh(&model, &mut st, &[4u32, 9, 22, 50, 6, 18, 40], (3, 4));

    // a prompt that shares nothing, and one that is a strict prefix of the cache
    let r = model.prefill_reuse(&mut st, &[70, 1]).unwrap();
    assert_eq!((r.reused, r.computed), (0, 2));
    assert_reuse_matches_fresh(&model, &mut st, &[70], (0, 1));

    assert!(model.prefill_reuse(&mut st, &[]).is_err());
    // feeding a position beyond the cached tokens is refused
    assert!(model.forward(&mut st, 1, 5).is_err());
}

#[test]
fn greedy_generation_is_deterministic_and_respects_stop_tokens() {
    let w = build_world(6);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, Dispatch::best(), 1).unwrap();
    let mut s1 = State::new(&model.config, 16);
    let out1 = model.generate_greedy(&mut s1, &[1, 2, 3], 6, &[]).unwrap();
    let mut s2 = State::new(&model.config, 16);
    let out2 = model.generate_greedy(&mut s2, &[1, 2, 3], 6, &[]).unwrap();
    assert_eq!(out1, out2);
    assert_eq!(out1.len(), 6);
    let mut s3 = State::new(&model.config, 16);
    let stopped = model.generate_greedy(&mut s3, &[1, 2, 3], 6, &[out1[2]]).unwrap();
    assert_eq!(stopped, out1[..2].to_vec());
}

#[test]
fn logits_after_each_are_bit_identical_to_feeding_tokens_one_at_a_time() {
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let prefix = [5u32, 17, 3, 42];
    let batch = [9u32, 60, 11, 30, 2];
    for threads in [1usize, 3] {
        let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, Dispatch::best(), threads).unwrap();
        let mut seq = State::new(&model.config, 16);
        let mut expected = Vec::new();
        for (pos, t) in prefix.iter().chain(&batch).enumerate() {
            model.forward(&mut seq, *t, pos).unwrap();
            if pos >= prefix.len() {
                expected.push(seq.logits.clone());
            }
        }
        let mut st = State::new(&model.config, 16);
        model.prefill(&mut st, &prefix, 0).unwrap();
        let all = model.logits_after_each(&mut st, &batch, prefix.len()).unwrap();
        assert_eq!(all.len(), batch.len());
        let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (i, (a, e)) in all.iter().zip(&expected).enumerate() {
            assert_eq!(bits(a), bits(e), "position {i}, threads {threads}");
        }
        assert_eq!(bits(&st.logits), bits(expected.last().unwrap()));
        // dropping the last two and continuing equals the sequential run through them
        st.truncate(prefix.len() + 3);
        model.forward(&mut st, batch[3], prefix.len() + 3).unwrap();
        assert_eq!(bits(&st.logits), bits(&expected[3]));
    }
}

#[test]
fn batches_wider_than_one_kernel_call_are_bit_identical_at_every_level() {
    // 20 tokens: the weight products run as one multi-activation call for 16 activations and one for 4
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let prefix = [5u32, 17];
    let batch: Vec<u32> = (0..20).map(|i| (i * 37 + 11) % VOCAB as u32).collect();
    for isa in leleka_cpu_kernels::Isa::ALL {
        let Ok(dispatch) = Dispatch::with_isa(isa) else {
            continue;
        };
        let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, dispatch, 3).unwrap();
        let mut seq = State::new(&model.config, 32);
        let mut expected = Vec::new();
        for (pos, t) in prefix.iter().chain(&batch).enumerate() {
            model.forward(&mut seq, *t, pos).unwrap();
            if pos >= prefix.len() {
                expected.push(seq.logits.clone());
            }
        }
        let mut st = State::new(&model.config, 32);
        model.prefill(&mut st, &prefix, 0).unwrap();
        let all = model.logits_after_each(&mut st, &batch, prefix.len()).unwrap();
        let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (i, (a, e)) in all.iter().zip(&expected).enumerate() {
            assert_eq!(bits(a), bits(e), "level {isa}, position {i}");
        }
    }
}
