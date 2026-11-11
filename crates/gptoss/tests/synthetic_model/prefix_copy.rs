//! A copied prefix continues bit-identically and leaves its source alone.

#[allow(unused_imports)]
use super::*;

fn logit_bits(s: &State) -> Vec<u32> {
    s.logits.iter().map(|v| v.to_bits()).collect()
}

/// Prefill `prompt` into `s` with reuse: the counts are the expected ones and the result is a fresh prefill's.
fn assert_reuse_matches_fresh(model: &Model, s: &mut State, prompt: &[u32], expected: (usize, usize)) {
    let r = model.prefill_reuse(s, prompt).unwrap();
    assert_eq!((r.reused, r.computed), expected);
    let mut fresh = State::new(&model.config, 16);
    let f = model.prefill_reuse(&mut fresh, prompt).unwrap();
    assert_eq!((logit_bits(s), r.next), (logit_bits(&fresh), f.next));
}

#[test]
fn a_copied_prefix_continues_bit_identically_and_leaves_the_source_alone() {
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, Dispatch::best(), 2).unwrap();
    // conversation A, with a generated token in its cache
    let a_prompt = [4u32, 9, 22, 31, 6, 18, 40];
    let mut a = State::new(&model.config, 16);
    model.prefill_reuse(&mut a, &a_prompt).unwrap();
    model.forward(&mut a, 13, 7).unwrap();
    let a_tokens = a.cached_tokens().to_vec();

    // conversation B shares the first four tokens, then goes its own way
    let b_prompt = [4u32, 9, 22, 31, 50, 2, 8, 60];
    let mut b = State::new(&model.config, 16);
    b.copy_prefix_from(&a, 4);
    assert_eq!(b.cached_tokens(), &a_tokens[..4]);
    assert_reuse_matches_fresh(&model, &mut b, &b_prompt, (4, 4));

    // A is untouched: it still holds everything and continues as if B had never existed
    assert_eq!(a.cached_tokens(), a_tokens);
    let a_next = [4u32, 9, 22, 31, 6, 18, 40, 13, 3, 77];
    assert_reuse_matches_fresh(&model, &mut a, &a_next, (8, 2));

    // copying over a state that already holds something replaces it
    b.copy_prefix_from(&a, 5);
    assert_eq!(b.cached_tokens(), &a.cached_tokens()[..5]);
    assert_reuse_matches_fresh(&model, &mut b, &a_next, (5, 5));
}
