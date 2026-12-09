//! The steps of `assemble` for the Original verifier: split the owners, build the aggregates and the window records.
//! Each step keeps the profile spans and the failure ownership of the whole assembly.

use super::{
    AssembleFailure, AssembleInputs, Context, Error, ExpertBlobSizes, ModelBinding, OriginalNativeOutput,
    OriginalQsaMappedJournal, OriginalQsaResidentIndex, OriginalVerifier, OriginalVerifyQsaJournal,
    OriginalVerifyResources, OriginalVerifyWindowPolicy, OriginalVerifyWindowResources,
    QSA_CLUSTER_DEFAULT, QsaOwners, Rc, ServeFailure, VerifyWeights, gdn_layer_priors, verify_geometry,
    window_cap_after,
};
use leleka_cuda_driver::{
    DeviceRef, OriginalHcShape, OriginalNativeEmbedRows, OriginalVerifyCanonicalGdn, OriginalVerifyGeometry,
};

type Window<'ctx> = OriginalVerifyWindowResources<'ctx>;
type Qsa<'ctx> = Rc<OriginalVerifyQsaJournal<'ctx>>;

/// The physical QSA owners split into their slots, resident indices and mapped journals (twelve layers each).
pub(super) type QsaParts<'ctx> =
    ([usize; 12], [OriginalQsaResidentIndex<'ctx>; 12], [OriginalQsaMappedJournal<'ctx>; 12]);

/// What the assembly checks before it consumes the owners: the geometry, the canonical GDN image and the QSA gamma.
pub(super) type Prepared<'ctx> = (OriginalVerifyGeometry, OriginalVerifyCanonicalGdn<'ctx>, [DeviceRef<'ctx>; 12]);

impl<'a, 'ctx> AssembleInputs<'_, 'a, 'ctx> {
    /// Everything that can be refused WITHOUT consuming the owners.
    pub(super) fn prepare_assembly(&self, max_t: usize) -> std::result::Result<Prepared<'ctx>, ServeFailure> {
        let (binding, dense, context) = (self.binding, self.weights.dense, self.context);
        let (base, ple_history, blobs) = (self.base, self.ple_history, self.blobs);
        let geometry = verify_geometry(max_t, self.max_cells, blobs)?;
        blobs.layout()?;
        let priors = gdn_layer_priors(binding, base)?;
        let states: Vec<&[f32]> = priors.iter().map(|p| p.values()).collect();
        let histories: Vec<&[f32]> = priors.iter().map(|p| p.history()).collect();
        let canonical = context.original_verify_canonical_gdn(&states, &histories)?;
        // PLE history: the seeded device image the commit graph keeps current.
        if base.ple.is_none() || ple_history.len() != OriginalHcShape::of(context.dims())?.ple_history_bytes() {
            return Err(Error::InvalidDimension.into());
        }
        let gamma = dense.original_verify_qsa_gamma(binding)?;
        Ok((geometry, canonical, gamma))
    }
}

/// From here the owners move into the journal: the twelve resident layers in ascending slot order.
pub(super) fn split_owners<'ctx>(
    owners: QsaOwners<'ctx>,
) -> std::result::Result<QsaParts<'ctx>, AssembleFailure<'ctx>> {
    let mut slots = Vec::new();
    let mut indices = Vec::new();
    let mut mapped = Vec::new();
    for (slot, owner) in owners.into_iter().enumerate() {
        if let Some((index, kv)) = owner {
            slots.push(slot);
            indices.push(index);
            mapped.push(kv);
        }
    }
    let slots: [usize; 12] = slots.try_into().map_err(|_| AssembleFailure::lost(Error::IdentityMismatch))?;
    let indices: [OriginalQsaResidentIndex<'ctx>; 12] =
        indices.try_into().map_err(|_| AssembleFailure::lost(Error::IdentityMismatch))?;
    let mapped: [OriginalQsaMappedJournal<'ctx>; 12] =
        mapped.try_into().map_err(|_| AssembleFailure::lost(Error::IdentityMismatch))?;
    Ok((slots, indices, mapped))
}

/// The borrowed inputs of the window aggregates and the recording.
pub(super) struct RecordEnv<'x, 'a, 'ctx> {
    pub(super) binding: &'x ModelBinding,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) weights: &'x VerifyWeights<'a, 'ctx>,
    pub(super) output: &'x OriginalNativeOutput<'ctx>,
    pub(super) ple_history: &'a DeviceRef<'ctx>,
    pub(super) blobs: &'x ExpertBlobSizes,
    pub(super) geometry: OriginalVerifyGeometry,
    pub(super) qsa: &'x Qsa<'ctx>,
}

type Aggregates<'ctx> = (Vec<Option<Window<'ctx>>>, Window<'ctx>);

/// One window aggregate of width `t` over the verifier's bank and the canonical GDN image.
fn aggregate<'a, 'ctx>(
    env: &RecordEnv<'_, 'a, 'ctx>,
    verifier: &mut OriginalVerifier<'ctx, Window<'ctx>>,
    canonical: &mut OriginalVerifyCanonicalGdn<'ctx>,
    t: usize,
) -> std::result::Result<Window<'ctx>, ServeFailure> {
    let (binding, context, weights) = (env.binding, env.context, env.weights);
    let dense = weights.dense;
    let gdn_weights = dense.original_verify_gdn_weights(binding)?;
    let journal = verifier.bank()?.gdn_journal(canonical, gdn_weights, Some(env.ple_history.clone()))?;
    let head = env.output.rows(binding, t)?;
    let resources = OriginalVerifyResources::new(context, journal, Rc::clone(env.qsa), head)?;
    let embed = env.output.embedding(binding)?.rows(t)?;
    window_over(env, resources, embed, t)
}

/// The window's resources: the embedding rows, the projections, the GR, the QSA and the MoE of the verify path.
fn window_over<'a, 'ctx>(
    env: &RecordEnv<'_, 'a, 'ctx>,
    resources: OriginalVerifyResources<'ctx>,
    embed: OriginalNativeEmbedRows<'ctx>,
    t: usize,
) -> std::result::Result<Window<'ctx>, ServeFailure> {
    let (binding, context, weights, geometry) = (env.binding, env.context, env.weights, &env.geometry);
    let dense = weights.dense;
    let window = OriginalVerifyWindowResources::new(context, resources, embed, env.blobs.layout()?, t)?
        .with_projections(dense.original_verify_projections(binding, geometry)?)?
        .with_gr(dense.original_verify_gr(binding, weights.ple_scratch, env.ple_history)?)?;
    with_qsa_moe(env, window)
}

/// The QSA and MoE attachments of the verify path.
fn with_qsa_moe<'a, 'ctx>(
    env: &RecordEnv<'_, 'a, 'ctx>,
    window: Window<'ctx>,
) -> std::result::Result<Window<'ctx>, ServeFailure> {
    let (binding, weights, geometry) = (env.binding, env.weights, &env.geometry);
    let dense = weights.dense;
    let window = window.with_qsa(dense.original_verify_qsa(binding, geometry)?)?;
    let moe = weights.original_verify_moe(binding, geometry)?;
    Ok(window.with_moe(moe)?)
}

/// The aggregates of the windows T = 1..=max_t and of the commit graph.
fn build_aggregates<'a, 'ctx>(
    env: &RecordEnv<'_, 'a, 'ctx>,
    verifier: &mut OriginalVerifier<'ctx, Window<'ctx>>,
    canonical: &mut OriginalVerifyCanonicalGdn<'ctx>,
    max_t: usize,
) -> std::result::Result<Aggregates<'ctx>, ServeFailure> {
    let mut windows = Vec::new();
    windows.try_reserve_exact(max_t).map_err(|_| Error::InputAllocation)?;
    for t in 1..=max_t {
        windows.push(Some(aggregate(env, verifier, canonical, t)?));
    }
    let commit = aggregate(env, verifier, canonical, max_t)?;
    Ok((windows, commit))
}

/// Record every window graph and the commit graph. A refusal closes the verifier and names the narrower window worth
/// retrying.
fn record_windows<'ctx>(
    mut verifier: OriginalVerifier<'ctx, Window<'ctx>>,
    aggregates: Aggregates<'ctx>,
    shape: (usize, u8),
    window_cap: &mut Option<usize>,
) -> std::result::Result<OriginalVerifier<'ctx, Window<'ctx>>, ServeFailure> {
    let (max_t, pcie_mode) = shape;
    let (mut windows, commit) = aggregates;
    let _ = leleka_cuda_driver::original_capture_timing::take();
    let _p = super::super::original_serve_profile::span("assemble.record_all");
    let policy = window_policy(pcie_mode);
    let recorded = verifier.record_all(
        policy,
        |t| windows.get_mut(t - 1).and_then(Option::take).ok_or(leleka_cuda_driver::Error::InvalidQwenShape),
        commit,
    );
    add_capture_timing();
    if let Err(error) = recorded {
        // dropping the unused aggregates and closing the verifier releases every journal reference
        drop(windows);
        let _ = verifier.close();
        *window_cap = window_cap_after(&error, max_t);
        return Err(error.into());
    }
    Ok(verifier)
}

/// `Verifier::set_pcie_mode`: the copy kernel stages the PCIe share inside the graph (2), or DMA (0).:
/// the decode top-k as a thread-block cluster (same ids as qsa_topk_ref; sm_90+,
/// the driver
/// turns it off again on an older card). `LELEKA_QSA_CLUSTER=1` / `0`; unset: QSA_CLUSTER_DEFAULT.
fn window_policy(pcie_mode: u8) -> OriginalVerifyWindowPolicy {
    let mut policy = OriginalVerifyWindowPolicy::mode17();
    policy.pcie_mode = pcie_mode;
    policy.qsa.cluster_topk = leleka_cuda_driver::qsa_cluster_requested(QSA_CLUSTER_DEFAULT);
    policy
}

fn add_capture_timing() {
    let (capture_ms, instantiate_ms, modules_ms) = leleka_cuda_driver::original_capture_timing::take();
    super::super::original_serve_profile::add("record.capture", capture_ms);
    super::super::original_serve_profile::add("record.instantiate", instantiate_ms);
    super::super::original_serve_profile::add("record.modules", modules_ms);
}

/// A verifier over the QSA journal with every window graph and the commit graph recorded.
pub(super) fn capture_verifier<'a, 'ctx>(
    env: &RecordEnv<'_, 'a, 'ctx>,
    canonical: &mut OriginalVerifyCanonicalGdn<'ctx>,
    shape: (usize, u8),
    window_cap: &mut Option<usize>,
) -> std::result::Result<OriginalVerifier<'ctx, Window<'ctx>>, ServeFailure> {
    let p = super::super::original_serve_profile::span("assemble.verifier_new");
    let mut verifier = OriginalVerifier::<'ctx, Window<'ctx>>::new(env.context, env.geometry)?;
    drop(p);
    let p = super::super::original_serve_profile::span("assemble.aggregates");
    let built = build_aggregates(env, &mut verifier, canonical, shape.0);
    drop(p);
    let aggregates = match built {
        Ok(parts) => parts,
        Err(failure) => {
            let _ = verifier.close();
            return Err(failure);
        }
    };
    record_windows(verifier, aggregates, shape, window_cap)
}

impl<'x, 'a, 'ctx> RecordEnv<'x, 'a, 'ctx> {
    /// The recording inputs of one assembly over the journal `qsa`.
    pub(super) fn new(
        inputs: &AssembleInputs<'x, 'a, 'ctx>,
        geometry: OriginalVerifyGeometry,
        qsa: &'x Qsa<'ctx>,
    ) -> Self {
        Self {
            binding: inputs.binding,
            context: inputs.context,
            weights: inputs.weights,
            output: inputs.output,
            ple_history: inputs.ple_history,
            blobs: inputs.blobs,
            geometry,
            qsa,
        }
    }
}
