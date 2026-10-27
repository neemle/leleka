//! Artifact-bound QSA preparation. Immutable candidates publish only at token commit.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Position, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::gr::ResidualReady;
use super::qsa_attention::QsaGated;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, InputBindingError, ModelBinding, QsaMatrixKind, QsaMatrixRole,
    QsaWeights,
};
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind,
    ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape,
};
use std::{cell::Cell, rc::Rc};
#[path = "qsa_index_resident.rs"]
mod index_resident;
pub(super) use index_resident::QsaIndexKeyCache;
#[path = "qsa_selected_cache.rs"]
mod selected_cache;
pub(super) use selected_cache::QsaSelectedCache;
#[path = "qsa_input_scratch.rs"]
mod input_scratch;
pub(super) use input_scratch::{QsaInputLease, QsaInputScratch};
#[path = "qsa_directory.rs"]
mod directory;
use directory::Directory;
/// The serving context in cells (262144 unless configured; see `contract::serving_cells`).
fn context() -> usize {
    crate::qwen_forward::contract::serving_cells() as usize
}
const Q: usize = 6144;
const KV: usize = 512;
const PAGE: usize = 2048;
/// Device headroom every QSA step requires on top of what is allocated: 128 MiB at the trained 262144 cells.
/// The only context-proportional device buffers of a step are the pooled index keys (`128 f32` per 4-cell
/// block, uploaded for scoring) and one score word per block, so beyond the trained context the headroom grows
/// by exactly those extra rows.
fn device_peak() -> usize {
    use leleka_context::geometry::QsaGeometry;
    const TRAINED_PEAK: usize = 128 * 1024 * 1024;
    let trained = QsaGeometry::TRAINED.pooled_rows();
    let serving = QsaGeometry::new(context()).map_or(trained, QsaGeometry::pooled_rows);
    TRAINED_PEAK.saturating_add(serving.saturating_sub(trained).saturating_mul(128 * 4 + 4))
}
type PackedKv = (Box<[u8]>, Box<[u8]>);
type QGate = (Box<[f32]>, Box<[f32]>);
#[derive(Clone)]
pub(super) struct QsaOwner(Rc<()>);
impl QsaOwner {
    pub(super) fn new() -> Self {
        Self(Rc::new(()))
    }
    pub(super) fn matches(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}
struct KvPage {
    k: Box<[u16; PAGE]>,
    v: Box<[u16; PAGE]>,
}
struct State {
    parent: std::rc::Weak<State>,
    binding: BindingIdentity,
    owner: QsaOwner,
    layer: LayerId,
    next_position: u64,
    pages: Directory<KvPage>,
    pooled: Directory<[f32; 128]>,
    tail: [f32; 384],
    dead: [f32; 128],
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    native_kv: Option<leleka_cuda_driver::QsaKvSnapshot>,
}
#[derive(Clone)]
pub(super) struct QsaPrior(Rc<State>);
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type OracleQsaParts = (Box<[u8]>, Box<[u8]>, Box<[f32]>, [f32; 384], [f32; 128]);
impl QsaPrior {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn oracle_capture_parts(&self) -> Result<OracleQsaParts> {
        self.validate_extent()?;
        if !(1..=2).contains(&self.next_position()) {
            return Err(Error::InvalidPosition);
        }
        let ids: Vec<i32> = (0..self.next_position()).map(|x| x as i32).collect();
        let (k, v) = self.gather(&ids)?;
        Ok((k, v, self.score_keys()?, self.0.tail, self.0.dead))
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn test_reset_replay_numeric_eq(&self, other: &Self) -> bool {
        self.layer() == other.layer()
            && self.next_position() == other.next_position()
            && match (&self.0.native_kv, &other.0.native_kv) {
                (Some(a), Some(b)) => a.logical_payload_eq(b),
                (None, None) => true,
                _ => false,
            }
            && self.0.pages.len() == other.0.pages.len()
            && self.0.pooled.len() == other.0.pooled.len()
            && self
                .0
                .pages
                .iter()
                .zip(other.0.pages.iter())
                .all(|(a, b)| a.k.as_ref() == b.k.as_ref() && a.v.as_ref() == b.v.as_ref())
            && self
                .0
                .pooled
                .iter()
                .zip(other.0.pooled.iter())
                .all(|(a, b)| {
                    a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                })
            && self
                .0
                .tail
                .iter()
                .zip(other.0.tail.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self
                .0
                .dead
                .iter()
                .zip(other.0.dead.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn test_reset_replay_payload_bytes(&self) -> Option<usize> {
        let kv = match self.0.native_kv.as_ref() {
            Some(snapshot) => snapshot.encoded_bytes(),
            None => self.0.pages.len().checked_mul(2 * PAGE * 2)?,
        };
        let index = self
            .0
            .pooled
            .len()
            .checked_mul(128)?
            .checked_add(384 + 128)?
            .checked_mul(4)?;
        kv.checked_add(index)
    }

    pub(super) fn empty(
        binding: BindingIdentity,
        owner: &QsaOwner,
        layer: LayerId,
    ) -> Result<Self> {
        if layer.get() >= 48 || layer.get() % 4 != 3 {
            return Err(Error::InvalidLayer);
        }
        Ok(Self(Rc::new(State {
            parent: std::rc::Weak::new(),
            binding,
            owner: owner.clone(),
            layer,
            next_position: 0,
            pages: Directory::new(),
            pooled: Directory::new(),
            tail: [0.0; 384],
            dead: [0.0; 128],
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
            native_kv: None,
        })))
    }
    pub(super) fn validate(
        &self,
        binding: &BindingIdentity,
        owner: &QsaOwner,
        layer: LayerId,
        position: Position,
    ) -> Result<()> {
        if !self.0.binding.matches(binding)
            || !self.0.owner.matches(owner)
            || self.0.layer != layer
            || self.0.next_position != position.get()
        {
            return Err(Error::IdentityMismatch);
        }
        self.validate_extent()
    }
    fn validate_extent(&self) -> Result<()> {
        let n = usize::try_from(self.0.next_position).map_err(|_| Error::Overflow)?;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if let Some(snapshot) = &self.0.native_kv {
            if n > context() || snapshot.next_position() != n || !self.0.pages.is_empty()
                || self.0.pooled.len() != n / 4 { return Err(Error::InvalidDimension); }
            return Ok(());
        }
        if n > context() || self.0.pages.len() != n.div_ceil(4) || self.0.pooled.len() != n / 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    pub(super) fn same_state(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
    pub(super) fn layer(&self) -> LayerId {
        self.0.layer
    }
    pub(super) fn next_position(&self) -> u64 {
        self.0.next_position
    }
    // Genuine immutable index image only; no current-row or native INT8 certificate.
    pub(super) fn native_index_image(&self) -> Result<(Box<[f32]>, [f32;384], [f32;128])> {
        self.validate_extent()?;
        let mut values=reserve(self.0.pooled.len()*128)?;
        for key in &self.0.pooled { values.extend_from_slice(key.as_ref()); }
        validate_values(&values,self.0.pooled.len()*128)?;
        validate_values(&self.0.tail,384)?;validate_values(&self.0.dead,128)?;
        Ok((values.into_boxed_slice(),self.0.tail,self.0.dead))
    }
    fn raw_prior(&self) -> Result<Box<[f32]>> {
        let mut v = reserve(512)?;
        v.extend_from_slice(&self.0.tail);
        v.extend_from_slice(&self.0.dead);
        Ok(v.into_boxed_slice())
    }
    fn score_keys(&self) -> Result<Box<[f32]>> {
        self.validate_extent()?;
        let count = self
            .0
            .pooled
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_mul(128))
            .ok_or(Error::Overflow)?;
        let mut v = reserve(count)?;
        for key in &self.0.pooled {
            v.extend_from_slice(key.as_ref());
        }
        v.extend_from_slice(&self.0.dead);
        validate_values(&v, count)?;
        Ok(v.into_boxed_slice())
    }
    fn gather(&self, ids: &[i32]) -> Result<PackedKv> {
        self.validate_extent()?;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if self.0.native_kv.is_some() { return Err(Error::Unsupported(Stage::QsaIndex)); }
        validate_ids(ids, self.0.next_position)?;
        let bytes = ids.len().checked_mul(KV * 2).ok_or(Error::Overflow)?;
        let mut k = reserve(bytes)?;
        let mut v = reserve(bytes)?;
        for &id in ids {
            let cell = usize::try_from(id).map_err(|_| Error::InvalidPosition)?;
            let page = self.0.pages.get(cell / 4).ok_or(Error::InvalidPosition)?;
            for h in 0..2 {
                let start = (h * 4 + cell % 4) * 256;
                for i in start..start + 256 {
                    let kh = page.k[i];
                    let vh = page.v[i];
                    validate_half(kh)?;
                    validate_half(vh)?;
                    k.extend_from_slice(&kh.to_le_bytes());
                    v.extend_from_slice(&vh.to_le_bytes());
                }
            }
        }
        Ok((k.into_boxed_slice(), v.into_boxed_slice()))
    }
}
pub(super) struct QsaPending {
    prior: QsaPrior,
    next: QsaPrior,
    identity: TokenLayer,
}
impl QsaPending {
    fn new(
        prior: &QsaPrior,
        identity: TokenLayer,
        k: &[u8],
        v: &[u8],
        index: &[f32],
    ) -> Result<Self> {
        prior.validate_extent()?;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if prior.0.native_kv.is_some() { return Err(Error::Unsupported(Stage::QsaIndex)); }
        if prior.layer() != identity.layer() || prior.next_position() != identity.position().get() {
            return Err(Error::IdentityMismatch);
        }
        if k.len() != KV * 2 || v.len() != KV * 2 {
            return Err(Error::InvalidDimension);
        }
        validate_values(index, 640)?;
        let pos = usize::try_from(prior.next_position()).map_err(|_| Error::Overflow)?;
        if pos >= context() {
            return Err(Error::InvalidPosition);
        }
        let mut page = if pos % 4 == 0 {
            KvPage {
                k: Box::new([0; PAGE]),
                v: Box::new([0; PAGE]),
            }
        } else {
            let old = prior
                .0
                .pages
                .get(
                    prior
                        .0
                        .pages
                        .len()
                        .checked_sub(1)
                        .ok_or(Error::InvalidPosition)?,
                )
                .ok_or(Error::InvalidPosition)?;
            KvPage {
                k: old.k.clone(),
                v: old.v.clone(),
            }
        };
        for h in 0..2 {
            for d in 0..256 {
                let src = (h * 256 + d) * 2;
                let dst = (h * 4 + pos % 4) * 256 + d;
                let kh = u16::from_le_bytes(
                    k[src..src + 2]
                        .try_into()
                        .map_err(|_| Error::InvalidDimension)?,
                );
                let vh = u16::from_le_bytes(
                    v[src..src + 2]
                        .try_into()
                        .map_err(|_| Error::InvalidDimension)?,
                );
                validate_half(kh)?;
                validate_half(vh)?;
                page.k[dst] = kh;
                page.v[dst] = vh;
            }
        }
        let page = Rc::new(page);
        let pages = if pos % 4 == 0 {
            prior.0.pages.appended(page)?
        } else {
            prior.0.pages.replace_last(page)?
        };
        let pooled = if pos % 4 == 3 {
            prior.0.pooled.appended(Rc::new(
                index[512..640]
                    .try_into()
                    .map_err(|_| Error::InvalidDimension)?,
            ))?
        } else {
            prior.0.pooled.clone()
        };
        let tail: [f32; 384] = index[..384]
            .try_into()
            .map_err(|_| Error::InvalidDimension)?;
        let dead: [f32; 128] = index[384..512]
            .try_into()
            .map_err(|_| Error::InvalidDimension)?;
        // The position-zero spare remains byte-identical on every later append.
        if pos != 0
            && dead
                .iter()
                .zip(prior.0.dead.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(Error::IdentityMismatch);
        }
        let next = QsaPrior(Rc::new(State {
            parent: Rc::downgrade(&prior.0),
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            layer: prior.layer(),
            next_position: prior
                .next_position()
                .checked_add(1)
                .ok_or(Error::Overflow)?,
            pages,
            pooled,
            tail,
            dead,
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
            native_kv: None,
        }));
        next.validate_extent()?;
        Ok(Self {
            prior: prior.clone(),
            next,
            identity,
        })
    }
    pub(super) fn validate(&self, prior: &QsaPrior, identity: TokenLayer) -> Result<()> {
        if !self.prior.same_state(prior) || self.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn layer(&self) -> LayerId {
        self.identity.layer()
    }
    pub(super) fn into_prior(self) -> QsaPrior {
        self.next
    }
}
pub(super) struct QsaPrepared {
    binding: BindingIdentity,
    identity: TokenLayer,
    q: Box<[f32]>,
    gate: Box<[f32]>,
    ids: Box<[i32]>,
    candidate: QsaPrior,
    weights: Rc<QsaWeights>,
    pending: Option<QsaPending>,
}
impl QsaPrepared {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn validate_for(
        &self,
        token: super::contract::TokenId,
        pos: Position,
        layer: LayerId,
    ) -> Result<()> {
        self.identity.validate(token, pos, layer)
    }
    pub(super) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn validate_origin(&self, binding: &BindingIdentity, layer: LayerId) -> Result<()> {
        self.validate_binding(binding)?;
        if self.identity.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn take_pending(&mut self) -> Result<QsaPending> {
        self.pending.take().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn q(&self) -> &[f32] {
        &self.q
    }
    pub(super) fn gate(&self) -> &[f32] {
        &self.gate
    }
    pub(super) fn ids(&self) -> &[i32] {
        &self.ids
    }
    pub(super) fn weights(&self) -> &QsaWeights {
        &self.weights
    }
    pub(super) fn native_pending_taken(&self) -> bool { self.pending.is_none() }
    pub(super) fn selected_kv(&self) -> Result<PackedKv> {
        self.candidate.gather(&self.ids)
    }
}
pub(crate) struct QsaIndexStage;
impl QsaIndexStage {
    pub(super) fn prepare(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<QsaPrepared> {
        Self::prepare_impl(binding, layer, input, pos, prior, txn, cache, None)
    }
    #[allow(clippy::too_many_arguments)] // Closed actual producer and causal state capability.
    pub(super) fn prepare_projected(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        columns: &mut [super::q6_attention_columns::ProjectionRow<'_, '_>],
    ) -> Result<QsaPrepared> {
        if columns.len() > 3 {
            return Err(Error::InvalidDimension);
        }
        for (index, row) in columns.iter().enumerate() {
            if row.role() == super::q6_attention_columns::Role::GdnQkv
                || columns[..index]
                    .iter()
                    .any(|prior| prior.role() == row.role())
            {
                return Err(Error::IdentityMismatch);
            }
            row.validate(binding, cache, txn, layer, input, row.role())?;
        }
        Self::prepare_impl(
            binding,
            layer,
            input,
            pos,
            prior,
            txn,
            Some(cache),
            Some(columns),
        )
    }
    #[allow(clippy::too_many_arguments)] // Additional private certified projection rows only.
    fn prepare_impl(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
        mut columns: Option<&mut [super::q6_attention_columns::ProjectionRow<'_, '_>]>,
    ) -> Result<QsaPrepared> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Qsa,
        );
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), pos)?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        let p = u32::try_from(pos.get()).map_err(|_| Error::InvalidPosition)?;
        if p as usize >= context() {
            return Err(Error::InvalidPosition);
        }
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let resident = cache.map(|c| c.qsa(binding, layer.get())).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(binding.qsa_weights(layer.get()).map_err(binding_error)?)
        };
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let norms = cache
            .zip(resident)
            .map(|(c, r)| c.qsa_norms(r))
            .transpose()?;
        let input_lease = cache
            .map(|c| c.qsa_input(binding, layer.get(), context, input.mixed()))
            .transpose()?;
        let raw = project_input(
            context,
            binding,
            &weights,
            QsaMatrixRole::IndexK,
            input.mixed(),
            cache,
            input_lease.as_ref(),
        )?;
        let k = project_input_columns(
            context,
            binding,
            &weights,
            QsaMatrixRole::K,
            input,
            txn,
            cache,
            input_lease.as_ref(),
            columns.as_deref_mut(),
        )?;
        let v = project_input_columns(
            context,
            binding,
            &weights,
            QsaMatrixRole::V,
            input,
            txn,
            cache,
            input_lease.as_ref(),
            columns.as_deref_mut(),
        )?;
        let k = norm(context, &k, weights.k_norm(), Norm::K, norms.map(|v| v[1]))?;
        let k = rope(context, &k, p, Norm::K)?;
        let (kh, vh) = pack(context, &k, &v)?;
        let index = append(
            context,
            &raw,
            weights.index_k_norm(),
            &prior.raw_prior()?,
            p,
            norms.map(|v| v[3]),
        )?;
        let pending = QsaPending::new(prior, input.identity(), &kh, &vh, &index)?;
        let candidate = pending.next.clone();
        let full = project_input_columns(
            context,
            binding,
            &weights,
            QsaMatrixRole::Q,
            input,
            txn,
            cache,
            input_lease.as_ref(),
            columns,
        )?;
        let (q, gate) = split(context, &full)?;
        let q = norm(context, &q, weights.q_norm(), Norm::Q, norms.map(|v| v[0]))?;
        let q = rope(context, &q, p, Norm::Q)?;
        let iq = project_input(
            context,
            binding,
            &weights,
            QsaMatrixRole::IndexQ,
            input.mixed(),
            cache,
            input_lease.as_ref(),
        )?;
        let iq = norm(
            context,
            &iq,
            weights.index_q_norm(),
            Norm::Index,
            norms.map(|v| v[2]),
        )?;
        let iq = rope(context, &iq, p, Norm::Index)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let cache = if combined_qsa_observer::bypass() {
            None
        } else {
            cache
        };
        let ids = if let Some(cache) = cache {
            cache.qsa_select(binding, context, &candidate, &iq, p)?
        } else {
            select(context, &candidate.score_keys()?, &candidate.0.dead, &iq, p)?
        };
        validate_ids(&ids, pos.get() + 1)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        combined_qsa_observer::selected(cache.is_some());
        drop(input_lease);
        Ok(QsaPrepared {
            binding: binding.identity(),
            identity: input.identity(),
            q,
            gate,
            ids,
            candidate,
            weights,
            pending: Some(pending),
        })
    }
    #[allow(clippy::too_many_arguments)] // Closed native prompt product; old prepare_impl remains exact.
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(super) fn prepare_native(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        native: &mut super::qsa_prefill_batch::NativeProjectionRow<'_, '_>,
    ) -> Result<QsaPrepared> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Qsa,
        );
        native.validate_fresh(binding, cache, txn, layer, input)?;
        let cache = Some(cache);
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), pos)?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        let p = u32::try_from(pos.get()).map_err(|_| Error::InvalidPosition)?;
        if p as usize >= context() {
            return Err(Error::InvalidPosition);
        }
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let resident = cache.map(|c| c.qsa(binding, layer.get())).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(binding.qsa_weights(layer.get()).map_err(binding_error)?)
        };
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let norms = cache
            .zip(resident)
            .map(|(c, r)| c.qsa_norms(r))
            .transpose()?;
        let raw = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::IndexK)?;
        let k = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::K)?;
        let v = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::V)?;
        let k = norm(context, &k, weights.k_norm(), Norm::K, norms.map(|v| v[1]))?;
        let k = rope(context, &k, p, Norm::K)?;
        let (kh, vh) = pack(context, &k, &v)?;
        let index = append(
            context,
            &raw,
            weights.index_k_norm(),
            &prior.raw_prior()?,
            p,
            norms.map(|v| v[3]),
        )?;
        let pending = QsaPending::new(prior, input.identity(), &kh, &vh, &index)?;
        let candidate = pending.next.clone();
        let full = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::Q)?;
        let (q, gate) = split(context, &full)?;
        let q = norm(context, &q, weights.q_norm(), Norm::Q, norms.map(|v| v[0]))?;
        let q = rope(context, &q, p, Norm::Q)?;
        let iq = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::IndexQ)?;
        let iq = norm(
            context,
            &iq,
            weights.index_q_norm(),
            Norm::Index,
            norms.map(|v| v[2]),
        )?;
        let iq = rope(context, &iq, p, Norm::Index)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let cache = if combined_qsa_observer::bypass() {
            None
        } else {
            cache
        };
        let ids = if let Some(cache) = cache {
            cache.qsa_select(binding, context, &candidate, &iq, p)?
        } else {
            select(context, &candidate.score_keys()?, &candidate.0.dead, &iq, p)?
        };
        validate_ids(&ids, pos.get() + 1)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        combined_qsa_observer::selected(cache.is_some());

        Ok(QsaPrepared {
            binding: binding.identity(),
            identity: input.identity(),
            q,
            gate,
            ids,
            candidate,
            weights,
            pending: Some(pending),
        })
    }
}
#[derive(Clone, Copy)]
enum Norm {
    Q,
    K,
    Index,
}
fn norm(
    context: &Context<'_>,
    x: &[f32],
    gamma: &[f32],
    which: Norm,
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
    let a = upload(context, x)?;
    let owned = if resident.is_none() {
        Some(upload(context, gamma)?)
    } else {
        None
    };
    let g = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let mut y = allocate(context, x.len())?;
    match which {
        Norm::Q => context.qsa_norm_q(&a, g, &mut y),
        Norm::K => context.qsa_norm_k(&a, g, &mut y),
        Norm::Index => context.qsa_norm_index_q(&a, g, &mut y),
    }
    .map_err(driver_error)?;
    let out = download(&y, x.len())?;
    release([a, y])?;
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(out)
}
fn rope(context: &Context<'_>, x: &[f32], p: u32, which: Norm) -> Result<Box<[f32]>> {
    let a = upload(context, x)?;
    let mut y = allocate(context, x.len())?;
    match which {
        Norm::Q => context.qsa_rope_q(&a, p, &mut y),
        Norm::K => context.qsa_rope_k(&a, p, &mut y),
        Norm::Index => context.qsa_rope_index_q(&a, p, &mut y),
    }
    .map_err(driver_error)?;
    let out = download(&y, x.len())?;
    release([a, y])?;
    Ok(out)
}
fn split(context: &Context<'_>, full: &[f32]) -> Result<QGate> {
    validate_values(full, Q * 2)?;
    let x = upload(context, full)?;
    let mut q = allocate(context, Q)?;
    let mut g = allocate(context, Q)?;
    context
        .qsa_split_q_gate(&x, &mut q, &mut g)
        .map_err(driver_error)?;
    let out = (download(&q, Q)?, download(&g, Q)?);
    release([x, q, g])?;
    Ok(out)
}
fn pack(context: &Context<'_>, k: &[f32], v: &[f32]) -> Result<PackedKv> {
    validate_values(k, KV)?;
    validate_values(v, KV)?;
    let k = upload(context, k)?;
    let v = upload(context, v)?;
    let mut kh = context.allocate(KV * 2).map_err(driver_error)?;
    let mut vh = context.allocate(KV * 2).map_err(driver_error)?;
    context
        .qsa_pack_kv(&k, &v, &mut kh, &mut vh)
        .map_err(driver_error)?;
    let out = (download_bytes(&kh, KV * 2)?, download_bytes(&vh, KV * 2)?);
    release([k, v, kh, vh])?;
    Ok(out)
}
fn append(
    context: &Context<'_>,
    raw: &[f32],
    gamma: &[f32],
    prior: &[f32],
    p: u32,
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
    validate_values(raw, 128)?;
    validate_values(gamma, 128)?;
    validate_values(prior, 512)?;
    let x = upload(context, raw)?;
    let owned = if resident.is_none() {
        Some(upload(context, gamma)?)
    } else {
        None
    };
    let g = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let old = upload(context, prior)?;
    let mut next = allocate(context, 640)?;
    context
        .qsa_index_append(&x, g, &old, &mut next, p)
        .map_err(driver_error)?;
    let out = download(&next, 640)?;
    release([x, old, next])?;
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(out)
}
fn select(
    context: &Context<'_>,
    pooled: &[f32],
    dead: &[f32],
    iq: &[f32],
    p: u32,
) -> Result<Box<[i32]>> {
    let blocks = (p as usize + 1) / 4 + 1;
    validate_values(pooled, blocks * 128)?;
    validate_values(dead, 128)?;
    validate_values(iq, 512)?;
    let keys = upload(context, pooled)?;
    let result = select_with_keys(context, &keys, dead, iq, p, false);
    let cleanup = keys.release().map_err(driver_error);
    match (result, cleanup) {
        (Ok(ids), Ok(())) => Ok(ids),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}
fn select_with_keys(
    context: &Context<'_>,
    keys: &DeviceBuffer<'_>,
    dead: &[f32],
    iq: &[f32],
    p: u32,
    retained: bool,
) -> Result<Box<[i32]>> {
    let blocks = (p as usize + 1) / 4 + 1;
    validate_values(dead, 128)?;
    validate_values(iq, 512)?;
    let dead = upload(context, dead)?;
    let q = upload(context, iq)?;
    let mut scores = allocate(context, blocks)?;
    if retained {
        context.qsa_block_scores_prefix(keys, &dead, &q, &mut scores, p)
    } else {
        context.qsa_block_scores(keys, &dead, &q, &mut scores, p)
    }
    .map_err(driver_error)?;
    let _checked = download(&scores, blocks)?;
    let mut ids = context.allocate(2051 * 4).map_err(driver_error)?;
    ids.copy_from(&[0xff; 2051 * 4]).map_err(driver_error)?;
    context
        .qsa_block_topk(&scores, &mut ids, p)
        .map_err(driver_error)?;
    let bytes = download_bytes(&ids, 2051 * 4)?;
    let width = (p as usize + 1).min(2051);
    let mut out = reserve(width)?;
    for word in bytes[..width * 4].as_chunks::<4>().0 {
        out.push(i32::from_le_bytes(*word));
    }
    validate_ids(&out, u64::from(p) + 1)?;
    release([dead, q, scores, ids])?;
    Ok(out.into_boxed_slice())
}
pub(super) fn project(
    context: &Context<'_>,
    binding: &ModelBinding,
    w: &QsaWeights,
    role: QsaMatrixRole,
    x: &[f32],
    cache: Option<&DenseWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    let (c, r) = w.shape(role);
    validate_values(x, c)?;
    let a = upload(context, x)?;
    let mut owned = None;
    let (matrix, kind) = if let Some(cache) = cache {
        let entry = cache.qsa(binding, w.layer())?;
        cache.qsa_matrix(entry, role)?
    } else {
        let block = binding
            .qsa_matrix_block(w, role, 0, r)
            .map_err(binding_error)?;
        let mut buffer = context
            .allocate(block.bytes().len())
            .map_err(driver_error)?;
        buffer.copy_from(block.bytes()).map_err(driver_error)?;
        let kind = block.kind();
        owned = Some(buffer);
        (owned.as_ref().ok_or(Error::IdentityMismatch)?, kind)
    };
    let mut y = allocate(context, r)?;
    dispatch_projection(context, matrix, &a, &mut y, kind, c, r).map_err(driver_error)?;
    let values = download(&y, r)?;
    y.release().map_err(driver_error)?;
    if let Some(buffer) = owned {
        buffer.release().map_err(driver_error)?;
    }
    a.release().map_err(driver_error)?;
    validate_values(&values, r)?;
    Ok(values)
}

fn dispatch_projection(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    a: &DeviceBuffer<'_>,
    y: &mut DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    c: usize,
    r: usize,
) -> std::result::Result<(), DriverError> {
    match kind {
        QsaMatrixKind::Bf16 => context.bf16_f32(
            matrix,
            a,
            y,
            Bf16ProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        QsaMatrixKind::Q5K => context.q5_k_q8_1(
            matrix,
            a,
            y,
            Q5KProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        QsaMatrixKind::Q6K => context.q6_k_q8_1(
            matrix,
            a,
            y,
            Q6KProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        kind => context.project_q8_1(
            matrix,
            a,
            y,
            ProjectionSpec {
                rows: r,
                columns: c,
                kind: ProjectionKind::Dense(match kind {
                    QsaMatrixKind::Q4K => DenseFormat::Q4_K,
                    QsaMatrixKind::Iq4Xs => DenseFormat::IQ4_XS,
                    _ => return Err(DriverError::InvalidProjectionShape),
                }),
            },
        ),
    }
}

#[allow(clippy::too_many_arguments)] // Existing immutable cache and certified source row.
fn project_input_columns(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &QsaWeights,
    role: QsaMatrixRole,
    input: &ResidualReady,
    txn: &QwenStepTxn<'_, '_>,
    cache: Option<&DenseWeightCache<'_>>,
    source: Option<&QsaInputLease<'_, '_, '_>>,
    columns: Option<&mut [super::q6_attention_columns::ProjectionRow<'_, '_>]>,
) -> Result<Box<[f32]>> {
    use super::q6_attention_columns::Role;
    let expected = match role {
        QsaMatrixRole::Q => Role::QsaQ,
        QsaMatrixRole::K => Role::QsaK,
        QsaMatrixRole::V => Role::QsaV,
        _ => return Err(Error::IdentityMismatch),
    };
    if let Some(row) = columns.and_then(|rows| rows.iter_mut().find(|row| row.role() == expected)) {
        let cache = cache.ok_or(Error::IdentityMismatch)?;
        let entry = cache.qsa(binding, weights.layer())?;
        if !std::ptr::eq(entry.weights.as_ref(), weights) {
            return Err(Error::IdentityMismatch);
        }
        return row.take(
            binding,
            cache,
            txn,
            input.identity().layer(),
            input,
            expected,
        );
    }
    project_input(
        context,
        binding,
        weights,
        role,
        input.mixed(),
        cache,
        source,
    )
}

fn project_input(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &QsaWeights,
    role: QsaMatrixRole,
    x: &[f32],
    cache: Option<&DenseWeightCache<'_>>,
    source: Option<&QsaInputLease<'_, '_, '_>>,
) -> Result<Box<[f32]>> {
    let Some(source) = source else {
        return project(context, binding, weights, role, x, cache);
    };
    let (columns, rows) = weights.shape(role);
    validate_values(x, columns)?;
    source.buffer(&binding.identity(), context, weights.layer(), role, x)?;
    let cache = cache.ok_or(Error::IdentityMismatch)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !weights.matches(&binding.identity(), weights.layer())
        || !std::ptr::eq(entry.weights.as_ref(), weights)
    {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, role)?;
    project_input_numeric(context, matrix, kind, columns, rows, source)
}

fn project_input_numeric(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    columns: usize,
    rows: usize,
    source: &QsaInputLease<'_, '_, '_>,
) -> Result<Box<[f32]>> {
    let activation = source.activation(context, columns)?;
    project_device(
        context,
        matrix,
        activation,
        kind,
        columns,
        rows,
        source.failure_flag(),
    )
}

pub(super) fn project_cached_out(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &QsaWeights,
    gated: &QsaGated<'_>,
    cache: &DenseWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let failed = cache.transport_failure_flag(binding, context)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !weights.matches(&binding.identity(), weights.layer())
        || !std::ptr::eq(entry.weights.as_ref(), weights)
        || weights.shape(QsaMatrixRole::Out) != (6144, 2560)
    {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    project_out_numeric(context, matrix, kind, gated, &failed)
}

pub(super) fn project_out_numeric(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    gated: &QsaGated<'_>,
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    // The producer owns this buffer and its full finite readback together.
    validate_values(gated.values(), 6144)?;
    let activation = gated.buffer(context)?;
    project_device(context, matrix, activation, kind, 6144, 2560, failed)
}

fn project_device(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    columns: usize,
    rows: usize,
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    let mut output = match allocate(context, rows) {
        Ok(buffer) => buffer,
        Err(error) => {
            if error == Error::CudaExecution {
                failed.set(true);
            }
            return Err(error);
        }
    };
    let operation = (|| {
        dispatch_projection(
            context,
            matrix,
            activation,
            &mut output,
            kind,
            columns,
            rows,
        )
        .map_err(driver_error)?;
        download(&output, rows)
    })();
    let cleanup = output.release().map_err(driver_error);
    if matches!(operation, Err(Error::CudaExecution)) || cleanup.is_err() {
        failed.set(true);
    }
    let values = operation?;
    cleanup?;
    Ok(values)
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qsa_input_reuse_gpu.rs"]
mod input_reuse_gpu_tests;

pub(super) fn admit_budget(context: &Context<'_>) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(device_peak())
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
pub(super) fn validate_ids(ids: &[i32], n: u64) -> Result<()> {
    if n == 0
        || n > context() as u64
        || ids.len() != usize::try_from(n).map_err(|_| Error::Overflow)?.min(2051)
    {
        return Err(Error::InvalidDimension);
    }
    let mut prev = -1;
    for &id in ids {
        if id <= prev || id < 0 || id as u64 >= n {
            return Err(Error::InvalidPosition);
        }
        prev = id;
    }
    Ok(())
}
fn validate_half(word: u16) -> Result<()> {
    if word & 0x7c00 == 0x7c00 {
        return Err(Error::NonFinite);
    }
    Ok(())
}
pub(super) fn validate_values(v: &[f32], n: usize) -> Result<()> {
    if v.len() != n {
        return Err(Error::InvalidDimension);
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
    Ok(v)
}
pub(super) fn upload<'a, 'd>(context: &'a Context<'d>, v: &[f32]) -> Result<DeviceBuffer<'a>> {
    validate_values(v, v.len())?;
    let mut bytes = reserve(v.len().checked_mul(4).ok_or(Error::Overflow)?)?;
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    upload_bytes(context, &bytes)
}
pub(super) fn upload_bytes<'a, 'd>(
    context: &'a Context<'d>,
    bytes: &[u8],
) -> Result<DeviceBuffer<'a>> {
    let mut b = context.allocate(bytes.len()).map_err(driver_error)?;
    b.copy_from(bytes).map_err(driver_error)?;
    Ok(b)
}
pub(super) fn allocate<'a, 'd>(context: &'a Context<'d>, n: usize) -> Result<DeviceBuffer<'a>> {
    context
        .allocate(n.checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(driver_error)
}
pub(super) fn download_bytes(b: &DeviceBuffer<'_>, n: usize) -> Result<Box<[u8]>> {
    let mut bytes = reserve(n)?;
    bytes.resize(n, 0);
    b.copy_to(&mut bytes).map_err(driver_error)?;
    Ok(bytes.into_boxed_slice())
}
pub(super) fn download(b: &DeviceBuffer<'_>, n: usize) -> Result<Box<[f32]>> {
    let bytes = download_bytes(b, n.checked_mul(4).ok_or(Error::Overflow)?)?;
    let mut v = reserve(n)?;
    for word in bytes.as_chunks::<4>().0 {
        v.push(f32::from_le_bytes(*word));
    }
    validate_values(&v, n)?;
    Ok(v.into_boxed_slice())
}
pub(super) fn release<const N: usize>(buffers: [DeviceBuffer<'_>; N]) -> Result<()> {
    let mut err = None;
    for b in buffers {
        if let Err(e) = b.release() {
            err.get_or_insert(driver_error(e));
        }
    }
    err.map_or(Ok(()), Err)
}
pub(super) fn binding_error(e: InputBindingError) -> Error {
    match e {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::QsaIndex),
        _ => Error::InvalidDimension,
    }
}
pub(super) fn driver_error(e: DriverError) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {e:?}");}
    #[cfg(test)]
    eprintln!("PUBLIC CUDA raw adapter=qsa error={e:?}");
    match e {
        DriverError::UnsupportedQwenOperation
        | DriverError::UnsupportedProjection
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::QsaIndex),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQ8Activation => Error::NonFinite,
        DriverError::InvalidQwenShape
        | DriverError::InvalidProjectionShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::InvalidQ5KProjectionShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}
#[cfg(test)]
mod tests {
    use super::super::contract::{Dimension, TokenId};
    use super::*;
    fn layer() -> LayerId {
        LayerId::new(3, Dimension::new(48).unwrap()).unwrap()
    }
    fn identity(pos: u64) -> TokenLayer {
        TokenLayer::new(
            TokenId::new(7, Dimension::new(248320).unwrap()).unwrap(),
            Position::new(pos, crate::qwen_forward::contract::position_dimension()).unwrap(),
            layer(),
        )
    }
    fn halves(word: u16) -> Vec<u8> {
        word.to_le_bytes().repeat(KV)
    }
    fn index() -> [f32; 640] {
        let mut v = [0.0; 640];
        v[384..512].fill(0.25);
        v[512..].fill(-0.5);
        v
    }
    #[test]
    fn candidate_pages_use_head_major_four_cell_layout_without_prior_mutation() {
        let b = BindingIdentity::test_identity();
        let o = QsaOwner::new();
        let empty = QsaPrior::empty(b, &o, layer()).unwrap();
        let mut prior = empty.clone();
        let mut first = None;
        for p in 0..4 {
            let pending = QsaPending::new(
                &prior,
                identity(p),
                &halves(0x3c00 + p as u16),
                &halves(0x8000),
                &index(),
            )
            .unwrap();
            assert_eq!(prior.next_position(), p);
            pending.validate(&prior, identity(p)).unwrap();
            let next = pending.into_prior();
            if p == 0 {
                first = Some(next.clone());
            }
            prior = next;
        }
        assert_eq!(empty.next_position(), 0);
        assert!(empty.0.pages.is_empty());
        let first = first.unwrap();
        assert_eq!(first.0.pages[0].k[256], 0);
        assert_eq!(first.0.pages[0].k[4 * 256], 0x3c00);
        assert_eq!(prior.0.pages[0].k[(4 + 2) * 256], 0x3c02);
        assert_eq!(prior.0.pooled.len(), 1);
        assert_eq!(*prior.0.pooled[0], [-0.5; 128]);
        let (k, v) = prior.gather(&[0, 1, 2, 3]).unwrap();
        for cell in 0..4 {
            for head in 0..2 {
                let start = (cell * KV + head * 256) * 2;
                assert_eq!(&k[start..start + 2], &(0x3c00 + cell as u16).to_le_bytes());
                assert_eq!(&v[start..start + 2], &0x8000u16.to_le_bytes());
            }
        }
        assert!(!Rc::ptr_eq(&first.0.pages[0], &prior.0.pages[0]));
    }
    #[test]
    fn pending_is_exact_prior_bound_and_failed_append_rolls_back() {
        let b = BindingIdentity::test_identity();
        let o = QsaOwner::new();
        let prior = QsaPrior::empty(b.clone(), &o, layer()).unwrap();
        let pending =
            QsaPending::new(&prior, identity(0), &halves(0), &halves(0), &index()).unwrap();
        let other = QsaPrior::empty(b.clone(), &o, layer()).unwrap();
        assert_eq!(
            pending.validate(&other, identity(0)),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            prior.validate(&b, &QsaOwner::new(), layer(), identity(0).position()),
            Err(Error::IdentityMismatch)
        );
        drop(pending);
        assert_eq!(prior.next_position(), 0);
        assert!(prior.0.pages.is_empty());
        assert!(matches!(
            QsaPending::new(&prior, identity(0), &halves(0x7c00), &halves(0), &index()),
            Err(Error::NonFinite)
        ));
        let mut bad = index();
        bad[639] = f32::NAN;
        assert!(matches!(
            QsaPending::new(&prior, identity(0), &halves(0), &halves(0), &bad),
            Err(Error::NonFinite)
        ));
        assert_eq!(prior.next_position(), 0);
    }
    #[test]
    fn immutable_spare_and_causal_ascending_ids_are_refusal_boundaries() {
        let o = QsaOwner::new();
        let prior = QsaPrior::empty(BindingIdentity::test_identity(), &o, layer()).unwrap();
        let first = QsaPending::new(&prior, identity(0), &halves(0), &halves(0), &index())
            .unwrap()
            .into_prior();
        let mut changed = index();
        changed[384] = f32::from_bits(0x80000000);
        assert!(matches!(
            QsaPending::new(&first, identity(1), &halves(0), &halves(0), &changed),
            Err(Error::IdentityMismatch)
        ));
        assert_eq!(validate_ids(&[0], 1), Ok(()));
        assert_eq!(validate_ids(&[0, 2], 2), Err(Error::InvalidPosition));
        assert_eq!(validate_ids(&[0, 0], 2), Err(Error::InvalidPosition));
        assert_eq!(validate_ids(&[-1], 1), Err(Error::InvalidPosition));
        assert_eq!(validate_ids(&[], 0), Err(Error::InvalidDimension));
        assert_eq!(
            validate_ids(&[], context() as u64 + 1),
            Err(Error::InvalidDimension)
        );
        let last: Vec<i32> = (context() - 2051..context()).map(|x| x as i32).collect();
        assert_eq!(validate_ids(&last, context() as u64), Ok(()));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod combined_qsa_observer {
    use std::cell::Cell;
    thread_local! {
        static ACTIONS: Cell<(usize,usize,usize)> = const { Cell::new((0,0,0)) };
        static BYPASS: Cell<bool> = const { Cell::new(false) };
        static COUNTS: Cell<(usize,usize)> = const { Cell::new((0,0)) };
    }
    pub(super) fn bypass() -> bool {
        BYPASS.with(Cell::get)
    }
    pub(super) fn selected(resident: bool) {
        COUNTS.with(|c| {
            let (legacy, cached) = c.get();
            c.set(if resident {
                (legacy, cached + 1)
            } else {
                (legacy + 1, cached)
            });
        });
    }
    pub(super) fn action(kind: u8) {
        ACTIONS.with(|c| {
            let (r, a, u) = c.get();
            c.set(match kind {
                0 => (r + 1, a, u),
                1 => (r, a + 1, u),
                2 => (r, a, u + 1),
                _ => panic!("invalid QSA action"),
            });
        });
    }
    pub(crate) fn actions() -> (usize, usize, usize) {
        ACTIONS.with(Cell::get)
    }
    pub(crate) fn counts() -> (usize, usize) {
        COUNTS.with(Cell::get)
    }
    pub(crate) fn reset_counts() {
        COUNTS.with(|c| c.set((0, 0)));
        ACTIONS.with(|c| c.set((0, 0, 0)));
    }
    pub(crate) fn without_residency<T>(f: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                BYPASS.with(|b| b.set(self.0));
            }
        }
        let _restore = Restore(BYPASS.with(|b| b.replace(true)));
        f()
    }
}

// Closed current-row gated loan; cannot pair arbitrary host values with a buffer.
pub(in crate::qwen_forward) fn project_cached_out_scratch(
    context: &Context<'_>, binding: &ModelBinding, weights: &QsaWeights,
    gated: &mut super::qsa_attention::attention_scratch::QsaAttentionLease<'_, '_, '_>,
    cache: &DenseWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let failed = cache.transport_failure_flag(binding, context)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !weights.matches(&binding.identity(), weights.layer())
        || !std::ptr::eq(entry.weights.as_ref(), weights)
        || weights.shape(QsaMatrixRole::Out) != (6144, 2560)
    { return Err(Error::IdentityMismatch); }
    let (matrix, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    let result = (|| {
        if failed.get() { return Err(Error::CudaExecution); }
        let (activation, output) = gated.gated_parts(binding, context, weights)?;
        project_scratch_out_numeric(context, matrix, activation, output, kind)
    })();
    gated.note_result(&result);
    result
}

// Fixed whole Out role only; same original dispatch/full finite readback.
pub(super) fn project_scratch_out_numeric(
    context: &Context<'_>, matrix: &DeviceBuffer<'_>, activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>, kind: QsaMatrixKind,
) -> Result<Box<[f32]>> {
    if activation.len() != 6144 * 4 || output.len() != 2560 * 4 {
        return Err(Error::InvalidDimension);
    }
    dispatch_projection(context, matrix, activation, output, kind, 6144, 2560)
        .map_err(driver_error)?;
    download(output, 2560)
}

// Selected mode17 canonical INT8 state; default halfword state stays separate.
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
#[path="qsa_native_state.rs"]
mod native_state;

// Genuine device prompt producer; old scalar/default/reference paths unchanged.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qsa_prompt_device.rs"]
pub(in crate::qwen_forward) mod prompt_device;
