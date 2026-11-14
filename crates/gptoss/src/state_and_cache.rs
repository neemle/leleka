//! The decoding state with its KV rows, the layer-cache trait, and the prefill accelerator hooks.

use super::{Arc, Config, Model, ModelError, Profile, RwLock};

/// Mutable per-sequence state: KV cache and scratch buffers. The cache of each layer sits behind a
/// read-write lock so the attention region can read it from pool threads; writes happen between regions.
pub struct State {
    pub(super) capacity: usize,
    pub(super) k: Vec<Arc<RwLock<Vec<u16>>>>,
    pub(super) v: Vec<Arc<RwLock<Vec<u16>>>>,
    /// The tokens whose keys and values are in the cache, at positions `0..tokens.len()`.
    pub(super) tokens: Vec<u32>,
    /// Logits of the last forward pass.
    pub logits: Vec<f32>,
    /// Phase timings accumulated over all tokens run with this state.
    pub profile: Profile,
}

impl State {
    pub fn new(config: &Config, capacity: usize) -> Self {
        let per_layer = capacity * config.kv_width();
        let cache = || -> Vec<_> {
            (0..config.blocks)
                .map(|_| Arc::new(RwLock::new(vec![0u16; per_layer])))
                .collect()
        };
        Self {
            capacity,
            k: cache(),
            v: cache(),
            tokens: Vec::new(),
            logits: vec![0.0; config.vocab],
            profile: Profile::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The tokens the cache currently holds, in position order.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Copy the keys and values of `layer` at positions `from..to` (half precision, `[position][kv_width]`).
    pub fn kv_rows(&self, layer: usize, from: usize, to: usize) -> (Vec<u16>, Vec<u16>) {
        let width = self.k[layer].read().expect("KV cache lock").len() / self.capacity;
        let k = self.k[layer].read().expect("KV cache lock");
        let v = self.v[layer].read().expect("KV cache lock");
        (
            k[from * width..to * width].to_vec(),
            v[from * width..to * width].to_vec(),
        )
    }

    /// Store keys and values (`[position][kv_width]` halves) of `layer` for positions `pos0..`. The cached
    /// token list is not changed: call [`State::set_cached_tokens`] once all layers are in.
    pub fn store_kv(&mut self, layer: usize, pos0: usize, keys: &[u16], values: &[u16]) {
        LayerCache::store(self, layer, pos0, keys, values);
    }

    /// Record that the cache holds exactly `tokens` (their keys and values were stored by the caller).
    pub fn set_cached_tokens(&mut self, tokens: &[u32]) {
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
    }

    /// Forget every cached position at or after len (the cache contents are overwritten when the
    /// positions are fed again).
    pub fn truncate(&mut self, len: usize) {
        self.tokens.truncate(len);
    }

    /// Make this state hold the first `len` cached tokens of `other` with their keys and values, so a prompt that
    /// starts with them can continue from here while `other` keeps everything it had. Both states must come from
    /// the same model and have the same capacity. The copy costs about 49 KB per token for gpt-oss-20b.
    ///
    /// # Panics
    /// If the capacities differ or `other` holds fewer than `len` tokens.
    pub fn copy_prefix_from(&mut self, other: &State, len: usize) {
        assert_eq!(self.capacity, other.capacity, "states of different capacity");
        assert!(len <= other.tokens.len(), "copying more tokens than cached");
        for (mine, theirs) in self.k.iter().zip(&other.k).chain(self.v.iter().zip(&other.v)) {
            let source = theirs.read().expect("KV cache lock");
            let width = source.len() / self.capacity;
            mine.write().expect("KV cache lock")[..len * width].copy_from_slice(&source[..len * width]);
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(&other.tokens[..len]);
    }
}

/// The key and value cache as a layer-by-layer prefill on other hardware sees it: it reads the rows before its
/// tokens one layer at a time and stores its own rows when a layer is done. [`State`] is one; a prefill split
/// between two devices gives the second a cache that waits until the first has stored the layer it needs.
pub trait LayerCache: Sync {
    fn capacity(&self) -> usize;
    /// Keys and values of `layer` at positions `0..to` (`[position][kv_width]` halves).
    fn prefix(&self, layer: usize, to: usize) -> Result<(Vec<u16>, Vec<u16>), ModelError>;
    /// Store keys and values of `layer` for positions `pos0..` (as [`State::store_kv`]).
    fn store(&self, layer: usize, pos0: usize, keys: &[u16], values: &[u16]);
}

impl LayerCache for State {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn prefix(&self, layer: usize, to: usize) -> Result<(Vec<u16>, Vec<u16>), ModelError> {
        Ok(self.kv_rows(layer, 0, to))
    }

    fn store(&self, layer: usize, pos0: usize, keys: &[u16], values: &[u16]) {
        let mut k = self.k[layer].write().expect("KV cache lock");
        let width = k.len() / self.capacity;
        debug_assert!(keys.len() == values.len() && keys.len().is_multiple_of(width));
        k[pos0 * width..pos0 * width + keys.len()].copy_from_slice(keys);
        self.v[layer].write().expect("KV cache lock")[pos0 * width..pos0 * width + values.len()]
            .copy_from_slice(values);
    }
}

/// An accelerator and the number of prompt tokens to compute from which it is used (see
/// [`Model::prefill_reuse_accelerated`]).
pub struct PrefillOffload<'a, A: PrefillAccelerator + ?Sized> {
    pub accelerator: &'a mut A,
    pub min_tokens: usize,
}

/// A chunk of prompt tokens and where it starts: `tokens` run at positions `pos0..`.
#[derive(Clone, Copy, Debug)]
pub struct PrefillSpan<'a> {
    pub tokens: &'a [u32],
    pub pos0: usize,
}

/// One accelerator pass over a [`PrefillSpan`]: the model, the cache the pass reads earlier rows from and stores
/// its own into, and whether the result is the hidden state of every token (else of the last one only).
#[derive(Clone, Copy)]
pub struct PrefillJob<'a> {
    pub model: &'a Model,
    pub cache: &'a dyn LayerCache,
    pub span: PrefillSpan<'a>,
    pub all_hidden: bool,
}

/// A prefill that runs on other hardware (the integrated GPU). It runs `span.tokens` at positions
/// `span.pos0..` through all layers, stores their keys and values into `state` (it must not change the cached
/// token list), and returns the hidden state of the last token, or `None` when `progress` (given the finished
/// fraction of the work, in 0..=1) asked to stop.
pub trait PrefillAccelerator {
    fn prefill(
        &mut self,
        model: &Model,
        state: &mut State,
        span: PrefillSpan,
        progress: &mut dyn FnMut(f64) -> bool,
    ) -> Result<Option<Vec<f32>>, ModelError>;

    /// Whether a prefill of `tokens` tokens can start now (enough free memory, say). When it cannot, this
    /// request takes the CPU path and the accelerator stays in use for later ones.
    fn admit(&mut self, _model: &Model, _tokens: usize) -> bool {
        true
    }
}

/// What [`Model::prefill_reuse`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reuse {
    /// Leading prompt tokens whose cached keys and values were kept.
    pub reused: usize,
    /// Prompt tokens that were run through the model.
    pub computed: usize,
    /// Greedy token after the prompt.
    pub next: u32,
}
