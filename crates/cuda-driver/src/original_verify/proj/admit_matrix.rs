//! Binding of the native projection matrices of the verifier window: admits each GDN and QSA matrix by exact byte size
//! and hands out per-layer device addresses and the sealed assets those weight types need.

use super::{
    AssetSpec, Context, Error, GdnProjectionAddrs, HEAD_IQ, HEAD_NATIVE, NativeWeight, OriginalVerifyGdnProjections,
    OriginalVerifyGeometry, OriginalVerifyNativeMatrix, OriginalVerifyProjBinding, OriginalVerifyQsaProjections,
    QsaProjectionAddrs, Result, is_iq_kind, native_matrix_bytes,
};

pub(super) fn admit_matrix(
    context: &Context<'_>,
    m: &OriginalVerifyNativeMatrix<'_>,
    n_in: usize,
    n_out: usize,
) -> Result<NativeWeight> {
    let bytes = native_matrix_bytes(m.kind, n_in, n_out)?;
    Ok(NativeWeight { ty: m.kind, data: super::super::admit(context, &m.buffer, bytes)? })
}
impl<'ctx> OriginalVerifyProjBinding<'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        geometry: &OriginalVerifyGeometry,
        gdn: Vec<OriginalVerifyGdnProjections<'ctx>>,
        qsa: Vec<OriginalVerifyQsaProjections<'ctx>>,
    ) -> Result<Self> {
        geometry.require_layer_counts(gdn.len(), qsa.len())?;
        let this = Self { gdn, qsa };
        this.admit_all(context, geometry)?;
        Ok(this)
    }
    /// Admits every GDN and QSA matrix of the model by exact byte size.
    pub(crate) fn admit_all(&self, context: &Context<'_>, geometry: &OriginalVerifyGeometry) -> Result<()> {
        for i in 0..self.gdn.len() {
            self.gdn_addrs(context, geometry, i)?;
        }
        for i in 0..self.qsa.len() {
            self.qsa_addrs(context, geometry, i)?;
        }
        Ok(())
    }
    pub(crate) fn gdn_addrs(
        &self,
        context: &Context<'_>,
        geo: &OriginalVerifyGeometry,
        gdn_index: usize,
    ) -> Result<GdnProjectionAddrs> {
        let m = self.gdn.get(gdn_index).ok_or(Error::InvalidQwenShape)?;
        let zv = geo.value_heads * 128;
        Ok(GdnProjectionAddrs {
            qkv: admit_matrix(context, &m.qkv, geo.n, geo.channels)?,
            gate: admit_matrix(context, &m.gate, geo.n, zv)?,
            out: admit_matrix(context, &m.out, zv, geo.n)?,
        })
    }
    pub(crate) fn qsa_addrs(
        &self,
        context: &Context<'_>,
        geo: &OriginalVerifyGeometry,
        qsa_index: usize,
    ) -> Result<QsaProjectionAddrs> {
        let m = self.qsa.get(qsa_index).ok_or(Error::InvalidQwenShape)?;
        let kv = geo.kv_heads * geo.head_dim;
        Ok(QsaProjectionAddrs {
            k: admit_matrix(context, &m.k, geo.n, kv)?,
            v: admit_matrix(context, &m.v, geo.n, kv)?,
            q: admit_matrix(context, &m.q, geo.n, geo.heads * 2 * geo.head_dim)?,
            out: admit_matrix(context, &m.out, geo.heads * geo.head_dim, geo.n)?,
        })
    }
    /// Every sealed asset the bound projection types need (the IQ kernels only when an IQ type is bound).
    pub(crate) fn assets(&self) -> Vec<&'static AssetSpec> {
        let mut out = vec![&HEAD_NATIVE];
        let iq = self.gdn.iter().any(|m| [&m.qkv, &m.gate, &m.out].iter().any(|x| is_iq_kind(x.kind)))
            || self.qsa.iter().any(|m| [&m.k, &m.v, &m.q, &m.out].iter().any(|x| is_iq_kind(x.kind)));
        if iq {
            out.push(&HEAD_IQ);
        }
        out
    }
}
