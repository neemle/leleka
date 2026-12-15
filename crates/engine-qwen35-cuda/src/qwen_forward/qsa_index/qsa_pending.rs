//! The QSA successor candidate: `QsaPending` builds the next `QsaPrior` (one more KV cell, pooled key, tail) from a
//! prior; `QsaPrepared` carries the query, gate, selected ids and pending state to attention, with origin checks.

use super::{
    BindingIdentity, Directory, Error, KV, KvPage, LayerId, PAGE, PackedKv, Position, QsaPending, QsaPrepared,
    QsaPrior, QsaWeights, Rc, Result, Stage, State, TokenLayer, validate_half, validate_values,
};

impl QsaPending {
    pub(super) fn new(prior: &QsaPrior, identity: TokenLayer, k: &[u8], v: &[u8], index: &[f32]) -> Result<Self> {
        let pos = Self::admit(prior, identity, k, v, index)?;
        let page = Rc::new(Self::next_page(prior, pos, k, v)?);
        let pages = if pos % 4 == 0 { prior.0.pages.appended(page)? } else { prior.0.pages.replace_last(page)? };
        let pooled = Self::next_pooled(prior, pos, index)?;
        let (tail, dead) = Self::next_tail(prior, pos, index)?;
        let next = Self::successor(prior, pages, pooled, tail, dead)?;
        Ok(Self { prior: prior.clone(), next, identity })
    }
    /// The pooled keys of the successor: one more when the step completes a block of four.
    fn next_pooled(prior: &QsaPrior, pos: usize, index: &[f32]) -> Result<Directory<[f32; 128]>> {
        if pos % 4 == 3 {
            prior.0.pooled.appended(Rc::new(index[512..640].try_into().map_err(|_| Error::InvalidDimension)?))
        } else {
            Ok(prior.0.pooled.clone())
        }
    }
    /// The prior is the state the step starts from; returns the step's position.
    fn admit(prior: &QsaPrior, identity: TokenLayer, k: &[u8], v: &[u8], index: &[f32]) -> Result<usize> {
        prior.validate_extent()?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if prior.0.native_kv.is_some() {
            return Err(Error::Unsupported(Stage::QsaIndex));
        }
        if prior.layer() != identity.layer() || prior.next_position() != identity.position().get() {
            return Err(Error::IdentityMismatch);
        }
        if k.len() != KV * 2 || v.len() != KV * 2 {
            return Err(Error::InvalidDimension);
        }
        validate_values(index, 640)?;
        let pos = usize::try_from(prior.next_position()).map_err(|_| Error::Overflow)?;
        if pos as u64 >= prior.0.binding.bound_cells() {
            return Err(Error::InvalidPosition);
        }
        Ok(pos)
    }
    /// The KV page the step writes: a fresh one at a page boundary, else a copy of the last with the step's cell set.
    fn next_page(prior: &QsaPrior, pos: usize, k: &[u8], v: &[u8]) -> Result<KvPage> {
        let mut page = if pos.is_multiple_of(4) {
            KvPage { k: Box::new([0; PAGE]), v: Box::new([0; PAGE]) }
        } else {
            let old = prior
                .0
                .pages
                .get(prior.0.pages.len().checked_sub(1).ok_or(Error::InvalidPosition)?)
                .ok_or(Error::InvalidPosition)?;
            KvPage { k: old.k.clone(), v: old.v.clone() }
        };
        for h in 0..2 {
            for d in 0..256 {
                let src = (h * 256 + d) * 2;
                let dst = (h * 4 + pos % 4) * 256 + d;
                let kh = u16::from_le_bytes(k[src..src + 2].try_into().map_err(|_| Error::InvalidDimension)?);
                let vh = u16::from_le_bytes(v[src..src + 2].try_into().map_err(|_| Error::InvalidDimension)?);
                validate_half(kh)?;
                validate_half(vh)?;
                page.k[dst] = kh;
                page.v[dst] = vh;
            }
        }
        Ok(page)
    }
    fn next_tail(prior: &QsaPrior, pos: usize, index: &[f32]) -> Result<([f32; 384], [f32; 128])> {
        let tail: [f32; 384] = index[..384].try_into().map_err(|_| Error::InvalidDimension)?;
        let dead: [f32; 128] = index[384..512].try_into().map_err(|_| Error::InvalidDimension)?;
        // The position-zero spare remains byte-identical on every later append.
        if pos != 0 && dead.iter().zip(prior.0.dead.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(Error::IdentityMismatch);
        }
        Ok((tail, dead))
    }
    fn successor(
        prior: &QsaPrior,
        pages: Directory<KvPage>,
        pooled: Directory<[f32; 128]>,
        tail: [f32; 384],
        dead: [f32; 128],
    ) -> Result<QsaPrior> {
        let next = QsaPrior(Rc::new(State {
            parent: Rc::downgrade(&prior.0),
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            layer: prior.layer(),
            next_position: prior.next_position().checked_add(1).ok_or(Error::Overflow)?,
            pages,
            pooled,
            tail,
            dead,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_kv: None,
        }));
        next.validate_extent()?;
        Ok(next)
    }
    pub(in super::super) fn validate(&self, prior: &QsaPrior, identity: TokenLayer) -> Result<()> {
        if !self.prior.same_state(prior) || self.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn layer(&self) -> LayerId {
        self.identity.layer()
    }
    pub(in super::super) fn into_prior(self) -> QsaPrior {
        self.next
    }
}
impl QsaPrepared {
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn validate_for(
        &self,
        token: super::super::contract::TokenId,
        pos: Position,
        layer: LayerId,
    ) -> Result<()> {
        self.identity.validate(token, pos, layer)
    }
    pub(in super::super) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn validate_origin(&self, binding: &BindingIdentity, layer: LayerId) -> Result<()> {
        self.validate_binding(binding)?;
        if self.identity.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn take_pending(&mut self) -> Result<QsaPending> {
        self.pending.take().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn q(&self) -> &[f32] {
        &self.q
    }
    pub(in super::super) fn gate(&self) -> &[f32] {
        &self.gate
    }
    pub(in super::super) fn ids(&self) -> &[i32] {
        &self.ids
    }
    pub(in super::super) fn weights(&self) -> &QsaWeights {
        &self.weights
    }
    pub(in super::super) fn native_pending_taken(&self) -> bool {
        self.pending.is_none()
    }
    pub(in super::super) fn selected_kv(&self) -> Result<PackedKv> {
        self.candidate.gather(&self.ids)
    }
}
