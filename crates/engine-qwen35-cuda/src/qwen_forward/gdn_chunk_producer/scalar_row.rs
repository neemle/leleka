//! The scalar (decomposed) chunk row of the GDN producer: one chain, host readbacks between the stages.
use super::{
    CandidatePair, ChunkReady, DenseWeightCache, DeviceChunkRow, GdnChunkRow, GdnLayerInput, GdnMatrixRole,
    ProjectedQkvSource, QwenStepTxn, Result, RowEnv, chain, chunk_device, settle_row, validate_values,
};

pub(super) fn step_chain<'ctx>(
    layer_input: GdnLayerInput<'_>,
    mut device_row: DeviceChunkRow<'_, 'ctx>,
    cache: &DenseWeightCache<'ctx>,
    source: ProjectedQkvSource<'_, '_, '_, '_>,
) -> Result<ChunkReady> {
    let GdnLayerInput { binding, input, .. } = layer_input;
    let current_context = source.txn.cuda_context()?;
    let env = RowEnv::open(layer_input, cache, current_context, &*device_row.owner, &device_row.row)?;
    let mut chain = env.new_chain()?;
    if let Some(pool) = device_row.owner.verification_pool(&device_row.row)? {
        chain.set_verification_pool(pool)?;
    } else if cache.has_gdn_qk_workspace() {
        chain.set_qk_workspace(cache.gdn_qk_workspace(binding, env.context, input.identity())?)?;
    }
    let operation = env.scalar_row(&mut chain, &mut device_row, source);
    let DeviceChunkRow { owner, row } = device_row;
    settle_row(env, chain, operation, owner, row)
}
impl<'a, 'ctx> RowEnv<'a, 'ctx> {
    fn scalar_row(
        &self,
        chain: &mut chain::Chain<'ctx>,
        device_row: &mut DeviceChunkRow<'_, 'ctx>,
        source: ProjectedQkvSource<'_, '_, '_, '_>,
    ) -> Result<CandidatePair> {
        let ProjectedQkvSource { txn, projection } = source;
        let (next_history, h, qk) = self.scalar_convolution(chain, &*device_row.owner, txn, projection)?;
        let (gate, beta) = self.scalar_gates(chain)?;
        let history = next_history.into_values();
        // Keep the genuine completed producers and every original full finite
        // host witness. This consuming borrow cannot outlive/reuse its chain,
        // row or epoch; it replaces only five redundant recurrence H2D copies.
        let readout =
            self.scalar_recurrence(chain, &mut *device_row.owner, &device_row.row, [&qk, &h, &gate, &beta])?;
        let output = self.scalar_output(chain, &readout)?;
        Ok((history, output))
    }
    fn scalar_convolution(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<(chain::Product, chain::Product, chain::Product)> {
        let qkv = if let Some(projection) = projection {
            // Closed actual producer import; extra H2D remains explicit.
            // Raw upload still rejects every computed output role.
            chain.import_projected_qkv(projection, self.layer_input(), self.cache, txn)?
        } else {
            self.project(chain, GdnMatrixRole::Qkv)?
        };
        let history = chain.upload(chain::Role::History, owner.history()?)?;
        let (next_history, h) = chain.convolve(&history, &qkv, self.aux[0])?;
        let qk = chain.normalize_qk(&h, self.weights.epsilon())?;
        Ok((next_history, h, qk))
    }
    fn scalar_gates(&self, chain: &mut chain::Chain<'ctx>) -> Result<(chain::Product, chain::Product)> {
        let alpha = self.project(chain, GdnMatrixRole::Alpha)?;
        let beta_raw = self.project(chain, GdnMatrixRole::Beta)?;
        chain.gates(&alpha, &beta_raw, self.aux[1], self.aux[2])
    }
    fn scalar_recurrence(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        row: &GdnChunkRow,
        products: [&chain::Product; 4],
    ) -> Result<chain::Product> {
        let inputs = chain.borrow_recurrence(row, products)?;
        let recurrence = owner.compute_borrowed(row, inputs);
        // Attempt every source cleanup even on recurrence refusal, preserving
        // its primary cause. Vacated slots are never reused in the same scope.
        let cleanup = chain.release_chunk_sources();
        let readout = recurrence?;
        cleanup?;
        chain.import_chunk_readout(readout, row)
    }
    fn scalar_output(&self, chain: &mut chain::Chain<'ctx>, readout: &chain::Product) -> Result<Box<[f32]>> {
        let z = self.project(chain, GdnMatrixRole::Z)?;
        let normalized = chain.out_norm(readout, &z, self.aux[3], self.weights.epsilon())?;
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out(matrix, kind, &normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok(output)
    }
}
