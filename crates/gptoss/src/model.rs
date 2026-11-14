//! The model value and its construction and small accessors.

use super::{
    Arc, Config, DEFAULT_PREFILL_CHUNK, Dispatch, Gguf, Layer, LayerView, MatrixSpec, MatvecJob, ModelBytes,
    ModelError, Pool, QMatrix, SharedBytes, State, argmax, dequantize_q8_0_row, f32_tensor, ops, q_tensor,
};

/// The loaded model: configuration, views of the weights and the thread pool.
pub struct Model {
    pub config: Config,
    pub(super) embd: QMatrix,
    pub(super) output: QMatrix,
    pub(super) output_norm: Vec<f32>,
    pub(super) layers: Vec<Layer>,
    pub(super) dispatch: Dispatch,
    pub(super) pool: Pool,
    pub(super) prefill_chunk: usize,
    pub(super) multi_activation: bool,
}

type Biases = Arc<Vec<f32>>;
/// The post-attention norm, router weights and router bias of a block.
type RouterTensors = (Vec<f32>, Vec<f32>, Vec<f32>);

/// The tensors of block `l`, read in the order the file is validated.
fn load_layer(file: &SharedBytes, g: &Gguf, c: &Config, l: usize) -> Result<Layer, ModelError> {
    let (attn_norm, [wq, wk, wv, wo]) = attention_matrices(file, g, c, l)?;
    let ([bq, bk, bv, bo], sinks) = attention_vectors(file, g, c, l)?;
    let (post_norm, router_w, router_b) = router_tensors(file, g, c, l)?;
    let [gate, up, down] = expert_matrices(file, g, c, l)?;
    let [gate_b, up_b, down_b] = expert_biases(file, g, c, l)?;
    Ok(Layer {
        attn_norm,
        wq,
        wk,
        wv,
        wo,
        bq,
        bk,
        bv,
        bo,
        sinks,
        post_norm,
        router_w,
        router_b,
        gate,
        up,
        down,
        gate_b,
        up_b,
        down_b,
    })
}

fn attention_matrices(
    file: &SharedBytes,
    g: &Gguf,
    c: &Config,
    l: usize,
) -> Result<(Vec<f32>, [QMatrix; 4]), ModelError> {
    let (e, qw, kw) = (c.n_embd, c.q_width(), c.kv_width());
    let n = |s: &str| format!("blk.{l}.{s}");
    Ok((
        f32_tensor(file.as_ref(), g, &n("attn_norm.weight"), &[e as u64])?,
        [
            q_tensor(file, g, &n("attn_q.weight"), MatrixSpec::q8(e, qw))?,
            q_tensor(file, g, &n("attn_k.weight"), MatrixSpec::q8(e, kw))?,
            q_tensor(file, g, &n("attn_v.weight"), MatrixSpec::q8(e, kw))?,
            q_tensor(file, g, &n("attn_output.weight"), MatrixSpec::q8(qw, e))?,
        ],
    ))
}

fn attention_vectors(file: &SharedBytes, g: &Gguf, c: &Config, l: usize) -> Result<([Biases; 4], Biases), ModelError> {
    let f = file.as_ref();
    let (e, qw, kw) = (c.n_embd, c.q_width(), c.kv_width());
    let n = |s: &str| format!("blk.{l}.{s}");
    Ok((
        [
            Arc::new(f32_tensor(f, g, &n("attn_q.bias"), &[qw as u64])?),
            Arc::new(f32_tensor(f, g, &n("attn_k.bias"), &[kw as u64])?),
            Arc::new(f32_tensor(f, g, &n("attn_v.bias"), &[kw as u64])?),
            Arc::new(f32_tensor(f, g, &n("attn_output.bias"), &[e as u64])?),
        ],
        Arc::new(f32_tensor(f, g, &n("attn_sinks.weight"), &[c.n_head as u64])?),
    ))
}

fn router_tensors(
    file: &SharedBytes,
    g: &Gguf,
    c: &Config,
    l: usize,
) -> Result<RouterTensors, ModelError> {
    let f = file.as_ref();
    let (e, ne) = (c.n_embd, c.n_expert);
    let n = |s: &str| format!("blk.{l}.{s}");
    Ok((
        f32_tensor(f, g, &n("post_attention_norm.weight"), &[e as u64])?,
        f32_tensor(f, g, &n("ffn_gate_inp.weight"), &[e as u64, ne as u64])?,
        f32_tensor(f, g, &n("ffn_gate_inp.bias"), &[ne as u64])?,
    ))
}

fn expert_matrices(file: &SharedBytes, g: &Gguf, c: &Config, l: usize) -> Result<[QMatrix; 3], ModelError> {
    let (e, ff, ne) = (c.n_embd, c.n_ff, c.n_expert);
    let n = |s: &str| format!("blk.{l}.{s}");
    Ok([
        q_tensor(file, g, &n("ffn_gate_exps.weight"), MatrixSpec::mxfp4(e, ne * ff))?,
        q_tensor(file, g, &n("ffn_up_exps.weight"), MatrixSpec::mxfp4(e, ne * ff))?,
        q_tensor(file, g, &n("ffn_down_exps.weight"), MatrixSpec::mxfp4(ff, ne * e))?,
    ])
}

fn expert_biases(file: &SharedBytes, g: &Gguf, c: &Config, l: usize) -> Result<[Biases; 3], ModelError> {
    let f = file.as_ref();
    let (e, ff, ne) = (c.n_embd, c.n_ff, c.n_expert);
    let n = |s: &str| format!("blk.{l}.{s}");
    Ok([
        Arc::new(f32_tensor(f, g, &n("ffn_gate_exps.bias"), &[ff as u64, ne as u64])?),
        Arc::new(f32_tensor(f, g, &n("ffn_up_exps.bias"), &[ff as u64, ne as u64])?),
        Arc::new(f32_tensor(f, g, &n("ffn_down_exps.bias"), &[e as u64, ne as u64])?),
    ])
}

impl Model {
    /// Build views over `file` (the whole GGUF) using the already validated `gguf` header, with a pool
    /// of `threads` participants.
    pub fn load(file: Arc<dyn ModelBytes>, g: &Gguf, dispatch: Dispatch, threads: usize) -> Result<Self, ModelError> {
        let c = Config::from_gguf(g)?;
        let (e, vocab) = (c.n_embd, c.vocab);
        let f = file.as_ref();
        let mut layers = Vec::with_capacity(c.blocks);
        for l in 0..c.blocks {
            layers.push(load_layer(&file, g, &c, l)?);
        }
        Ok(Self {
            embd: q_tensor(&file, g, "token_embd.weight", MatrixSpec::q8(e, vocab))?,
            output: q_tensor(&file, g, "output.weight", MatrixSpec::q8(e, vocab))?,
            output_norm: f32_tensor(f, g, "output_norm.weight", &[e as u64])?,
            layers,
            config: c,
            dispatch,
            pool: Pool::new(threads),
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            multi_activation: true,
        })
    }

    pub fn dispatch(&self) -> &Dispatch {
        &self.dispatch
    }

    /// The weights of layer `l`, for prefill accelerators.
    pub fn layer_view(&self, l: usize) -> LayerView<'_> {
        let layer = &self.layers[l];
        LayerView {
            attn_norm: &layer.attn_norm,
            wq: (&layer.wq).into(),
            wk: (&layer.wk).into(),
            wv: (&layer.wv).into(),
            wo: (&layer.wo).into(),
            bq: &layer.bq,
            bk: &layer.bk,
            bv: &layer.bv,
            bo: &layer.bo,
            sinks: &layer.sinks,
            post_norm: &layer.post_norm,
            router_w: &layer.router_w,
            router_b: &layer.router_b,
            gate: (&layer.gate).into(),
            up: (&layer.up).into(),
            down: (&layer.down).into(),
            gate_b: &layer.gate_b,
            up_b: &layer.up_b,
            down_b: &layer.down_b,
        }
    }

    /// Dequantize the embedding of `token` into `out` (`n_embd` floats).
    pub fn embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
        if token as usize >= self.config.vocab || out.len() != self.config.n_embd {
            return Err(ModelError::TokenOutOfRange(token));
        }
        let row_bytes = self.embd.row_bytes();
        dequantize_q8_0_row(
            &self.embd.data()[token as usize * row_bytes..(token as usize + 1) * row_bytes],
            out,
        );
        Ok(())
    }

    /// Final norm, output projection and greedy choice from the hidden state of the last token: fills
    /// `state.logits` and returns the greedy token. Shared by the CPU forward pass and accelerators.
    pub fn next_from_hidden(&self, state: &mut State, hidden: &[f32]) -> Result<u32, ModelError> {
        if hidden.len() != self.config.n_embd {
            return Err(ModelError::Invalid(format!("hidden state of {} values", hidden.len())));
        }
        let mut h = vec![0.0f32; hidden.len()];
        ops::rms_norm(hidden, &self.output_norm, self.config.rms_eps, &mut h);
        let hq = self.quantize(&h)?;
        state.logits = self
            .run_region(vec![MatvecJob {
                matrix: self.output.clone(),
                first_row: 0,
                rows: self.config.vocab,
                acts: vec![hq],
                bias: None,
            }])?
            .remove(0);
        Ok(argmax(&state.logits) as u32)
    }

    pub fn threads(&self) -> usize {
        self.pool.participants()
    }
}
