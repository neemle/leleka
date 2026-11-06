//! Running the decoder under test and the argmax of reference logits.

#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------ tests ----

pub(super) fn run_decoder(w: &World, tokens: &[u32], dispatch: Dispatch, threads: usize) -> Vec<Vec<f32>> {
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, dispatch, threads).unwrap();
    let mut state = State::new(&model.config, 16);
    tokens
        .iter()
        .enumerate()
        .map(|(pos, t)| {
            model.forward(&mut state, *t, pos).unwrap();
            state.logits.clone()
        })
        .collect()
}

pub(super) fn argmax(v: &[f64]) -> usize {
    v.iter().enumerate().fold(0, |b, (i, x)| if *x > v[b] { i } else { b })
}
