//! Assembly and teardown of the native Original verifier for one decode phase.
//!
//! The verifier owns, for the whole phase, a canonical GDN image seeded from the session's published
//! recurrent priors, the PLE history seeded from the session's PLE prior, and the twelve resident QSA
//! index images and mapped K/V journals handed over from the prompt executor. It records the T = 1..=max_t
//! window graphs and the accepted-prefix commit graph over those owners (`record_all`) and is then ready to
//! `run`. Teardown closes the graphs, which releases every aggregate's reference to the QSA journal, and
//! returns the physical QSA owners so the executor can take them back at the session's lineage.
//!
//! Any producer the driver cannot capture yet fails `record_all` with its name
//! (`UNBOUND_PRODUCERS`); that refusal surfaces here untouched, never as a substituted arithmetic.
use super::{
    contract::{Error, Result, Stage},
    dense_weight_cache::DenseWeightCache,
    gdn::GdnPrior,
    moe_weight_cache::{MoeWeightCache, SharedKeys},
    original_serve_config::{ExpertBlobSizes, RopeConstants, verify_geometry},
    output_native::OriginalNativeOutput,
    session::original_verified::OriginalVerifiedBase,
};
use crate::model_binding::weight_binding::{BoundLayerKind, ModelBinding};
use leleka_cuda_driver::{
    Context, DeviceBuffer, DeviceRef, OriginalQsaMappedJournal, OriginalQsaResidentIndex, OriginalVerifier,
    OriginalVerifyExpertFormats, OriginalVerifyQsaJournal, OriginalVerifyResources, OriginalVerifyWindowPolicy,
    OriginalVerifyWindowResources,
};
use std::rc::Rc;

/// Default of `LELEKA_QSA_CLUSTER` (the cluster top-k of the decode window; flipped after its gates).
const QSA_CLUSTER_DEFAULT: bool = true;

/// Whether the decode top-k is asked to run as a thread-block cluster (`LELEKA_QSA_CLUSTER`, else the default): part of
/// the key of a kept decode graph set, because the graph holds the kernel choice.
pub(in crate::qwen_forward) fn cluster_topk_requested() -> bool {
    leleka_cuda_driver::qsa_cluster_requested(QSA_CLUSTER_DEFAULT)
}

/// A refusal with the driver's own words when it has them (an unbound producer, an unsealed asset).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ServeFailure {
    pub(crate) error: Error,
    pub(crate) detail: Option<String>,
}
impl From<Error> for ServeFailure {
    fn from(error: Error) -> Self {
        Self { error, detail: None }
    }
}
impl From<leleka_cuda_driver::Error> for ServeFailure {
    fn from(driver: leleka_cuda_driver::Error) -> Self {
        let error = driver_class(&driver);
        let detail = match &driver {
            leleka_cuda_driver::Error::InvalidDriverValue(message) => Some((*message).to_owned()),
            leleka_cuda_driver::Error::UnsupportedQwenOperation => {
                Some("a compiled asset is unsealed or the operation is not supported by this build".to_owned())
            }
            leleka_cuda_driver::Error::GraphOutOfMemory { .. } => Some(driver.to_string()),
            // A CUDA execution failure is the class the engine can say nothing about on its own, and the only one
            // that reaches here without the driver having named the call. The driver's own fields say which call
            // failed and with what CUDA code; the phase of the request is added by the caller that knows it
            // (`in_phase`). No prompt, answer or other request content is ever part of it.
            _ if error == Error::CudaExecution => Some(cuda_failure_text(&driver)),
            _ => None,
        };
        Self { error, detail }
    }
}
impl ServeFailure {
    /// `class=... detail=...` for the operator diagnostic line (the detail text is a fixed driver string).
    pub(crate) fn describe(&self) -> String {
        match &self.detail {
            Some(detail) => format!("{:?}: {detail}", self.error),
            None => format!("{:?}", self.error),
        }
    }
    /// Name the phase of the request this failure was seen in (which leg of the decode teardown closed the device
    /// work, for a CUDA failure). It joins the detail, it never replaces it.
    pub(crate) fn in_phase(mut self, phase: &'static str) -> Self {
        self.detail = Some(match self.detail.take() {
            Some(detail) => format!("{detail} phase={phase}"),
            None => format!("phase={phase}"),
        });
        self
    }
}
/// The runtime error class of a driver error (the same mapping every Original owner uses).
pub(in crate::qwen_forward) fn driver_error(error: &leleka_cuda_driver::Error) -> Error {
    let class = driver_class(error);
    // The class is all that survives most of the serve path (`contract::Error` carries no text), so the driver's own
    // fields are printed here as well: one line per CUDA failure, whatever the caller does with the class next.
    if class == Error::CudaExecution {
        use std::io::Write;
        let _ = writeln!(std::io::stderr().lock(), "leleka-serve cuda failure: {}", cuda_failure_text(error));
    }
    class
}
/// The class of a driver error on its own, with no operator line (`ServeFailure::from` prints the same fields in the
/// line it is itself asked to print).
fn driver_class(error: &leleka_cuda_driver::Error) -> Error {
    use leleka_cuda_driver::Error as D;
    match error {
        D::NonFiniteMmqOutput(_) => Error::NonFinite,
        D::BudgetExceeded | D::HostAllocation => Error::InputAllocation,
        D::ContextMismatch | D::UnexpectedContext => Error::IdentityMismatch,
        D::InvalidQwenShape | D::InvalidSize | D::InvalidProjectionShape => Error::InvalidDimension,
        D::UnsupportedQwenOperation => Error::Unsupported(Stage::Session),
        D::InvalidDriverValue(_) => Error::Unsupported(Stage::Executor),
        _ => Error::CudaExecution,
    }
}
/// What a CUDA failure says to the operator: the driver call that failed, the CUDA code it returned, and the name of
/// the driver error the class stands for. A cleanup failure behind the failure that matters is named after it.
fn cuda_failure_text(error: &leleka_cuda_driver::Error) -> String {
    use leleka_cuda_driver::Error as D;
    match error {
        D::Driver { operation, code } => format!("call={operation} cuda_code={code} cuda_error=Driver"),
        D::Multiple { primary, secondary } => {
            format!("{} subsequent={}", cuda_failure_text(primary), cuda_failure_text(secondary))
        }
        other => format!("cuda_error={other:?} ({other})"),
    }
}

type QsaOwners<'ctx> = [Option<(OriginalQsaResidentIndex<'ctx>, OriginalQsaMappedJournal<'ctx>)>; 48];

/// The verifier plus the one extra reference to the QSA journal that lets the owners be recovered.
pub(in crate::qwen_forward) struct DecodeResources<'ctx> {
    pub(in crate::qwen_forward) verifier: OriginalVerifier<'ctx, OriginalVerifyWindowResources<'ctx>>,
    pub(in crate::qwen_forward) qsa: Rc<OriginalVerifyQsaJournal<'ctx>>,
    /// Model layer index of journal layer `i` (the owners were handed over in ascending slot order).
    pub(in crate::qwen_forward) slots: Vec<usize>,
}

/// Why an assembly failed and whether the physical QSA owners survived it.
pub(in crate::qwen_forward) struct AssembleFailure<'ctx> {
    pub(in crate::qwen_forward) failure: ServeFailure,
    /// The owners, when they could be recovered; `None` means the stack must be rebuilt.
    pub(in crate::qwen_forward) owners: Option<Box<QsaOwners<'ctx>>>,
    /// Set when a window or commit graph did not fit in device memory (the context is intact): the widest window T
    /// that is still
    /// worth recording (`window_cap_after`), so the assembly can be repeated with `max_t` = this. `None` for every
    /// other failure.
    pub(in crate::qwen_forward) window_cap: Option<usize>,
}
impl<'ctx> AssembleFailure<'ctx> {
    fn lost(failure: impl Into<ServeFailure>) -> Self {
        Self { failure: failure.into(), owners: None, window_cap: None }
    }
}

/// The narrowest verify window worth running: a width of one is plain decoding, so a fallback below it is no fallback.
pub(in crate::qwen_forward) const MIN_FALLBACK_WINDOW: usize = 2;

/// After a graph instantiate that ran out of device memory while `max_t` windows were being recorded: the widest
/// window width to
/// record instead, or `None` when the error is anything else or nothing wide enough is left. The graph that did not
/// fit and every
/// wider one are given up; windows below it were recorded, so they fit (the commit graph, `window` = 0, costs the
/// widest window).
pub(in crate::qwen_forward) fn window_cap_after(error: &leleka_cuda_driver::Error, max_t: usize) -> Option<usize> {
    let leleka_cuda_driver::Error::GraphOutOfMemory { window } = error else { return None };
    let failed = if *window == 0 { max_t } else { (*window).min(max_t) };
    let cap = failed - 1;
    (cap >= MIN_FALLBACK_WINDOW).then_some(cap)
}

/// Repeat an assembly with narrower windows while it fails only because a window graph did not fit in device memory.
/// `attempt(max_t)` returns the assembly or the failure with the cap `window_cap_after` named (`None` = not
/// retryable); every
/// retry is strictly narrower, so this ends. `note(failed, next)` reports each step. Returns the `max_t` of the last
/// attempt with
/// its outcome.
pub(in crate::qwen_forward) fn assemble_with_window_fallback<T, E>(
    max_t: usize,
    mut attempt: impl FnMut(usize) -> std::result::Result<T, (E, Option<usize>)>,
    mut note: impl FnMut(usize, usize),
) -> (usize, std::result::Result<T, E>) {
    let mut current = max_t;
    loop {
        match attempt(current) {
            Ok(done) => return (current, Ok(done)),
            Err((_, Some(next))) if next < current && next >= MIN_FALLBACK_WINDOW => {
                note(current, next);
                current = next;
            }
            Err((error, _)) => return (current, Err(error)),
        }
    }
}

/// The GDN priors of the recurrent layers in layer order, as the canonical image takes them (the driver refuses a
/// count that is not the model's).
fn gdn_layer_priors<'p>(binding: &ModelBinding, base: &'p OriginalVerifiedBase<'_>) -> Result<Vec<&'p GdnPrior>> {
    let mut priors = Vec::new();
    priors.try_reserve_exact(base.gdn.len()).map_err(|_| Error::InputAllocation)?;
    for layer in binding.ordered_layers() {
        if layer.kind() == BoundLayerKind::Gdn {
            priors.push(base.gdn[layer.index() as usize].as_ref().ok_or(Error::IdentityMismatch)?);
        }
    }
    if priors.is_empty() {
        return Err(Error::IdentityMismatch);
    }
    Ok(priors)
}

/// Upload the session's PLE prior into the device history image the commit graph keeps current.
pub(in crate::qwen_forward) fn seed_ple_history<'ctx>(
    base: &OriginalVerifiedBase<'_>,
    ple_history: &DeviceRef<'ctx>,
) -> std::result::Result<(), ServeFailure> {
    let ple = base.ple.as_ref().ok_or(Error::IdentityMismatch)?;
    if ple.history().len() * 4 != ple_history.len() {
        return Err(Error::InvalidDimension.into());
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(ple_history.len()).map_err(|_| Error::InputAllocation)?;
    for value in ple.history() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    ple_history.copy_from_shared(&bytes)?;
    Ok(())
}

/// The PLE history image as the commit graph left it (after the last committed window).
pub(in crate::qwen_forward) fn read_ple_history(ple_history: &DeviceBuffer<'_>) -> Result<Box<[f32]>> {
    if ple_history.is_empty() || !ple_history.len().is_multiple_of(4) {
        return Err(Error::InvalidDimension);
    }
    let bytes = ple_history.copy_to_owned(ple_history.len()).map_err(|e| driver_error(&e))?;
    let mut values = Vec::new();
    values.try_reserve_exact(bytes.len() / 4).map_err(|_| Error::InputAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
    Ok(values.into_boxed_slice())
}

/// The model weights the window graphs read in place for the whole phase, all borrowed from the caches that
/// own them: projections, hyper-connection / PLE and QSA operands from the dense cache, router and shared
/// experts from the MoE cache, and the PLE scratch the stack owns.
pub(in crate::qwen_forward) struct VerifyWeights<'a, 'ctx> {
    pub(in crate::qwen_forward) dense: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) moe: &'a MoeWeightCache<'ctx>,
    pub(in crate::qwen_forward) shared: &'a SharedKeys,
    pub(in crate::qwen_forward) formats: &'a OriginalVerifyExpertFormats,
    pub(in crate::qwen_forward) ple_scratch: &'a DeviceRef<'ctx>,
}

/// What `assemble` reads: the borrowed weights and constants of one decode phase. `ple_history` must already hold the
/// seeded image (`seed_ple_history`) and outlive the phase; the caller keeps its own shared reference to read it back.
pub(in crate::qwen_forward) struct AssembleInputs<'x, 'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'x ModelBinding,
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
    pub(in crate::qwen_forward) weights: &'x VerifyWeights<'a, 'ctx>,
    pub(in crate::qwen_forward) output: &'x OriginalNativeOutput<'ctx>,
    pub(in crate::qwen_forward) base: &'x OriginalVerifiedBase<'ctx>,
    pub(in crate::qwen_forward) ple_history: &'a DeviceRef<'ctx>,
    pub(in crate::qwen_forward) rope: &'x RopeConstants,
    pub(in crate::qwen_forward) blobs: &'x ExpertBlobSizes,
    pub(in crate::qwen_forward) max_cells: usize,
    pub(in crate::qwen_forward) pcie_mode: u8,
    /// Record the windows without the PCIe and CPU legs (`WindowPolicy::resident_only`).
    pub(in crate::qwen_forward) resident_only: bool,
}

impl<'a, 'ctx> AssembleInputs<'_, 'a, 'ctx> {
    /// Build the canonical GDN image from the GDN priors, the QSA journal over the handed-over owners, and
    /// record every window graph and the commit graph.
    pub(in crate::qwen_forward) fn assemble(
        &self,
        owners: QsaOwners<'ctx>,
        max_t: usize,
        after_prepare: &mut impl FnMut() -> std::result::Result<(), Error>,
    ) -> std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>> {
        let (prepared, owners) = self.prepare(owners, max_t, after_prepare)?;
        self.record(prepared, owners, max_t)
    }

    /// Everything that can be refused WITHOUT consuming the owners, then the caller's work that wants the intake
    /// uploads
    /// done and the graph capture still ahead (the lent-slot refill copies).
    fn prepare(
        &self,
        mut owners: QsaOwners<'ctx>,
        max_t: usize,
        after_prepare: &mut impl FnMut() -> std::result::Result<(), Error>,
    ) -> std::result::Result<(Prepared<'ctx>, QsaOwners<'ctx>), AssembleFailure<'ctx>> {
        let refused = |failure, owners| AssembleFailure { failure, owners: Some(Box::new(owners)), window_cap: None };
        // The window graphs bind each layer's streamed-KV resolver. The prompt path initialises it lazily on its
        // first append, so a ONE-token prompt on a fresh stack reaches the capture with none: initialise it here
        // (never through `reset`, which would change the epoch and orphan every prefix the session holds).
        if let Err(failure) = ensure_resolvers(self.binding, self.weights.dense, self.context, &mut owners) {
            return Err(refused(failure, owners));
        }
        let p = super::original_serve_profile::span("assemble.prepare");
        let prepare = self.prepare_assembly(max_t);
        drop(p);
        let prepared = match prepare {
            Ok(parts) => parts,
            Err(failure) => return Err(refused(failure, owners)),
        };
        if owners.iter().flatten().count() != prepared.0.qsa_layers() {
            drop(prepared.1);
            return Err(refused(Error::IdentityMismatch.into(), owners));
        }
        if let Err(error) = after_prepare() {
            drop(prepared.1);
            return Err(refused(error.into(), owners));
        }
        Ok((prepared, owners))
    }

    /// From here the owners move into the journal; a failure gives them back when the journal can.
    fn record(
        &self,
        prepared: Prepared<'ctx>,
        owners: QsaOwners<'ctx>,
        max_t: usize,
    ) -> std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>> {
        let (geometry, mut canonical, gamma) = prepared;
        let (slots, indices, mapped) = split_owners(owners);
        let p = super::original_serve_profile::span("assemble.qsa_journal");
        let qsa = OriginalVerifyQsaJournal::new(self.context, indices, mapped, gamma, self.rope.verify_rope())
            .map_err(AssembleFailure::lost)?;
        drop(p);
        let mut window_cap = None;
        let env = RecordEnv::new(self, geometry, &qsa);
        let legs = WindowLegs { pcie_mode: self.pcie_mode, resident_only: self.resident_only };
        let recorded = capture_verifier(&env, &mut canonical, (max_t, legs), &mut window_cap);
        drop(canonical);
        match recorded {
            Ok(verifier) => Ok(DecodeResources { verifier, qsa, slots }),
            Err(failure) => {
                // every aggregate is gone: the journal can give the owners back; a retry needs them back
                let owners = recover(qsa, &slots);
                let window_cap = window_cap.filter(|_| owners.is_some());
                Err(AssembleFailure { failure, owners: owners.map(Box::new), window_cap })
            }
        }
    }
}

/// `OriginalQsaMappedJournal::ensure_resolver` on every handed-over layer (a no-op for a layer the prompt
/// already appended to).
fn ensure_resolvers<'ctx>(
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    owners: &mut QsaOwners<'ctx>,
) -> std::result::Result<(), ServeFailure> {
    if owners.iter().flatten().all(|(_, kv)| kv.resolver_ready()) {
        return Ok(());
    }
    let mut workspace = dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
    for (_, kv) in owners.iter_mut().flatten() {
        kv.ensure_resolver(&mut workspace)?;
    }
    Ok(())
}

/// Close the verifier (drains both streams, drops every graph and aggregate) and take the physical QSA
/// owners back from the journal.
pub(in crate::qwen_forward) fn disassemble<'ctx>(
    resources: DecodeResources<'ctx>,
) -> std::result::Result<QsaOwners<'ctx>, ServeFailure> {
    let DecodeResources { verifier, qsa, slots } = resources;
    let closed = verifier.close();
    let recovered = recover(qsa, &slots);
    match (closed, recovered) {
        (Ok(()), Some(owners)) => Ok(owners),
        (Err(error), _) => Err(error.into()),
        (Ok(()), None) => Err(Error::IdentityMismatch.into()),
    }
}

fn recover<'ctx>(qsa: Rc<OriginalVerifyQsaJournal<'ctx>>, slots: &[usize]) -> Option<QsaOwners<'ctx>> {
    let (indices, mapped) = OriginalVerifyQsaJournal::into_owners(qsa).ok()?;
    place_owners(slots, indices, mapped)
}

/// The resident QSA layers at their slots of the executor's per-layer table.
fn place_owners<'ctx>(
    slots: &[usize],
    indices: Vec<OriginalQsaResidentIndex<'ctx>>,
    mapped: Vec<OriginalQsaMappedJournal<'ctx>>,
) -> Option<QsaOwners<'ctx>> {
    if indices.len() != slots.len() || mapped.len() != slots.len() {
        return None;
    }
    let mut owners: QsaOwners<'ctx> = std::array::from_fn(|_| None);
    for ((&slot, index), kv) in slots.iter().zip(indices).zip(mapped) {
        *owners.get_mut(slot)? = Some((index, kv));
    }
    Some(owners)
}

mod assembly_steps;
mod held;
use assembly_steps::{Prepared, RecordEnv, WindowLegs, capture_verifier, split_owners};
pub(in crate::qwen_forward) use held::RearmSeed;

#[cfg(test)]
mod tests;
