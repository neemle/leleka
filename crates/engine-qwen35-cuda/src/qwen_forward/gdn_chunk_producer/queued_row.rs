//! The closed one-drain queued chunk row of the GDN producer.
use super::*;

// Same row contract as `step_chain`; the twelve intermediate host readbacks and
// the separate launch/guard fences collapse into ONE queue drain. Alpha, raw
// beta and Z are projected first (they depend only on the current input) and
// stay on device; QKV keeps the scalar chain's import. Anything refused, at any
// point, leaves the row refused exactly as the scalar chain would.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_chain_queued<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    owner: &mut chunk_device::GdnChunkDevice<'ctx>,
    row: super::super::super::session::chunk::GdnChunkRow,
    current_context: &Context<'_>,
    cache: &DenseWeightCache<'ctx>,
    txn: &QwenStepTxn<'_, '_>,
    projection: Option<&mut super::super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
) -> Result<ChunkReady> {
    let env = RowEnv::open(binding, layer, input, cache, current_context, owner, &row)?;
    let mut chain = env.new_chain()?;
    chain.set_qk_workspace(cache.gdn_qk_workspace(binding, env.context, input.identity())?)?;
    let mut queue = owner.take_row_queue()?;
    let operation = env.queued_row(&mut chain, owner, &mut queue, &row, txn, projection);
    owner.put_row_queue(queue);
    settle_row(env, chain, operation, owner, row)
}
// Retained device rows (opt-in `project_retained`) never touch the host; host
// rows and the unprojected case keep the scalar import.
enum QueuedQkv<'ctx> {
    Host(chain::Product),
    Retained(RetainedRow<'ctx>),
}
impl<'ctx> QueuedQkv<'ctx> {
    fn as_input(&self) -> Result<chain::QkvInput<'_, 'ctx>> {
        Ok(match self {
            QueuedQkv::Host(product) => chain::QkvInput::Host(product),
            QueuedQkv::Retained(row) => {
                let (buffer, row) = row.parts()?;
                chain::QkvInput::Columns { buffer, row }
            }
        })
    }
}
// The row's operands in the order the queued drain consumes them.
struct QueuedOperands<'ctx> {
    qkv: QueuedQkv<'ctx>,
    history: chain::Product,
    alpha: chain::DeviceOperand,
    beta_raw: chain::DeviceOperand,
    z: chain::DeviceOperand,
}
impl<'a, 'ctx> RowEnv<'a, 'ctx> {
    fn queued_row(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        queue: &mut GdnRowQueue<'ctx>,
        row: &GdnChunkRow,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<CandidatePair> {
        let operands = self.queued_operands(chain, owner, txn, projection)?;
        let queued = self.queued_drain(chain, owner, queue, row, &operands)?;
        // The recurrence completed inside the clean drain; only now does the
        // row own an in-flight step that `finish_row` may seal.
        owner.complete_queued_step(row)?;
        let output = self.queued_output(chain, &queued.normalized)?;
        Ok((queued.next_history.into_values(), output))
    }
    fn queued_operands(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<QueuedOperands<'ctx>> {
        let qkv = self.queued_qkv(chain, txn, projection)?;
        let history = chain.upload(chain::Role::History, owner.history()?)?;
        let alpha = self.project_device(chain, GdnMatrixRole::Alpha)?;
        let beta_raw = self.project_device(chain, GdnMatrixRole::Beta)?;
        let z = self.project_device(chain, GdnMatrixRole::Z)?;
        Ok(QueuedOperands { qkv, history, alpha, beta_raw, z })
    }
    fn queued_qkv(
        &self,
        chain: &mut chain::Chain<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<QueuedQkv<'ctx>> {
        Ok(match projection {
            Some(projection) if projection.is_retained() => QueuedQkv::Retained(projection.take_retained(
                self.binding,
                self.cache,
                txn,
                self.layer,
                self.input,
                super::super::super::q6_attention_columns::Role::GdnQkv,
            )?),
            Some(projection) => QueuedQkv::Host(chain.import_projected_qkv(
                projection,
                self.binding,
                self.cache,
                txn,
                self.layer,
                self.input,
            )?),
            None => QueuedQkv::Host(self.project(chain, GdnMatrixRole::Qkv)?),
        })
    }
    fn queued_drain(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        queue: &mut GdnRowQueue<'ctx>,
        row: &GdnChunkRow,
        operands: &QueuedOperands<'ctx>,
    ) -> Result<chain::QueuedRow> {
        let (state, next_state) = owner.queue_operands(row)?;
        let qkv = operands.qkv.as_input()?;
        chain.run_row_queue(
            queue,
            chain::QueueInputs {
                history: &operands.history,
                qkv,
                alpha: &operands.alpha,
                beta_raw: &operands.beta_raw,
                z: &operands.z,
                conv_weights: self.aux[0],
                dt: self.aux[1],
                a: self.aux[2],
                gamma: self.aux[3],
                state,
                next_state,
                epsilon: self.weights.epsilon(),
            },
        )
    }
    fn queued_output(&self, chain: &mut chain::Chain<'ctx>, normalized: &chain::DeviceProduct) -> Result<Box<[f32]>> {
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out_device(matrix, kind, normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok(output)
    }
}
