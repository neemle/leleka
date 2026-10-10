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
#[path = "qsa_input_scratch.rs"]
mod input_scratch;
pub(super) use input_scratch::{QsaInputLease, QsaInputScratch};
const CONTEXT: usize = 262144;
const Q: usize = 6144;
const KV: usize = 512;
const PAGE: usize = 2048;
const DEVICE_PEAK: usize = 128 * 1024 * 1024;
type PackedKv = (Box<[u8]>, Box<[u8]>);
type QGate = (Box<[f32]>, Box<[f32]>);
#[derive(Clone)]
pub(super) struct QsaOwner(Rc<()>);
impl QsaOwner {
    pub(super) fn new() -> Self {
        Self(Rc::new(()))
    }
    fn matches(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}
struct KvPage {
    k: Box<[u16; PAGE]>,
    v: Box<[u16; PAGE]>,
}
struct State {
    binding: BindingIdentity,
    owner: QsaOwner,
    layer: LayerId,
    next_position: u64,
    pages: Vec<Rc<KvPage>>,
    pooled: Vec<Rc<[f32; 128]>>,
    tail: [f32; 384],
    dead: [f32; 128],
}
#[derive(Clone)]
pub(super) struct QsaPrior(Rc<State>);
impl QsaPrior {
    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn test_reset_replay_numeric_eq(&self, other: &Self) -> bool {
        self.layer() == other.layer()
            && self.next_position() == other.next_position()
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

    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn test_reset_replay_payload_bytes(&self) -> Option<usize> {
        let kv = self.0.pages.len().checked_mul(2 * PAGE * 2)?;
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
            binding,
            owner: owner.clone(),
            layer,
            next_position: 0,
            pages: Vec::new(),
            pooled: Vec::new(),
            tail: [0.0; 384],
            dead: [0.0; 128],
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
        if n > CONTEXT || self.0.pages.len() != n.div_ceil(4) || self.0.pooled.len() != n / 4 {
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
        if prior.layer() != identity.layer() || prior.next_position() != identity.position().get() {
            return Err(Error::IdentityMismatch);
        }
        if k.len() != KV * 2 || v.len() != KV * 2 {
            return Err(Error::InvalidDimension);
        }
        validate_values(index, 640)?;
        let pos = usize::try_from(prior.next_position()).map_err(|_| Error::Overflow)?;
        if pos >= CONTEXT {
            return Err(Error::InvalidPosition);
        }
        let mut pages = reserve(prior.0.pages.len() + usize::from(pos % 4 == 0))?;
        pages.extend(prior.0.pages.iter().map(Rc::clone));
        let mut page = if pos % 4 == 0 {
            KvPage {
                k: Box::new([0; PAGE]),
                v: Box::new([0; PAGE]),
            }
        } else {
            let old = pages.pop().ok_or(Error::InvalidPosition)?;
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
        pages.push(Rc::new(page));
        let mut pooled = reserve(prior.0.pooled.len() + usize::from(pos % 4 == 3))?;
        pooled.extend(prior.0.pooled.iter().map(Rc::clone));
        if pos % 4 == 3 {
            pooled.push(Rc::new(
                index[512..640]
                    .try_into()
                    .map_err(|_| Error::InvalidDimension)?,
            ));
        }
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
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), pos)?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        let p = u32::try_from(pos.get()).map_err(|_| Error::InvalidPosition)?;
        if p as usize >= CONTEXT {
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
        let k = project_input(
            context,
            binding,
            &weights,
            QsaMatrixRole::K,
            input.mixed(),
            cache,
            input_lease.as_ref(),
        )?;
        let v = project_input(
            context,
            binding,
            &weights,
            QsaMatrixRole::V,
            input.mixed(),
            cache,
            input_lease.as_ref(),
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
        let full = project_input(
            context,
            binding,
            &weights,
            QsaMatrixRole::Q,
            input.mixed(),
            cache,
            input_lease.as_ref(),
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
        let ids = select(context, &candidate.score_keys()?, &candidate.0.dead, &iq, p)?;
        validate_ids(&ids, pos.get() + 1)?;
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
    let dead = upload(context, dead)?;
    let q = upload(context, iq)?;
    let mut scores = allocate(context, blocks)?;
    context
        .qsa_block_scores(&keys, &dead, &q, &mut scores, p)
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
    release([keys, dead, q, scores, ids])?;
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

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "qsa_input_reuse_gpu.rs"]
mod input_reuse_gpu_tests;

pub(super) fn admit_budget(context: &Context<'_>) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(DEVICE_PEAK)
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
pub(super) fn validate_ids(ids: &[i32], n: u64) -> Result<()> {
    if n == 0
        || n > CONTEXT as u64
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
pub(super) fn driver_error(e: DriverError) -> Error {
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
            Position::new(pos, Dimension::new(CONTEXT as u64).unwrap()).unwrap(),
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
            validate_ids(&[], CONTEXT as u64 + 1),
            Err(Error::InvalidDimension)
        );
        let last: Vec<i32> = (CONTEXT - 2051..CONTEXT).map(|x| x as i32).collect();
        assert_eq!(validate_ids(&last, CONTEXT as u64), Ok(()));
    }
}
