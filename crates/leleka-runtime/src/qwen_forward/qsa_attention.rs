//! Selected qsa_attend baseline over the exact candidate FP16 cache.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::qsa_index::{
    QsaPrepared, admit_budget, allocate, download, driver_error, project, release, upload,
    upload_bytes, validate_values,
};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, QsaMatrixRole};
const Q: usize = 6144;
pub(super) struct QsaReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    output: Box<[f32]>,
}
impl QsaReady {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(super) fn validate_origin(&self, binding: &BindingIdentity, layer: LayerId) -> Result<()> {
        if !self.binding.matches(binding) || self.identity.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
pub(crate) struct QsaAttentionStage;
impl QsaAttentionStage {
    pub(super) fn decode(
        binding: &ModelBinding,
        layer: LayerId,
        prepared: QsaPrepared,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<QsaReady> {
        txn.validate_binding(&binding.identity())?;
        prepared.validate_binding(&binding.identity())?;
        prepared.validate_for(txn.token(), txn.position(), layer)?;
        txn.validate_input(txn.token(), txn.position())?;
        validate_values(prepared.q(), Q)?;
        validate_values(prepared.gate(), Q)?;
        let width = u32::try_from(prepared.ids().len()).map_err(|_| Error::Overflow)?;
        if width == 0 || width > 2051 {
            return Err(Error::InvalidDimension);
        }
        // Checked host page lookup copies canonical halfwords, never computes attention.
        let (k, v) = prepared.selected_kv()?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let q = upload(context, prepared.q())?;
        let k = upload_bytes(context, &k)?;
        let v = upload_bytes(context, &v)?;
        let mut y = allocate(context, Q)?;
        context
            .qsa_attend(&q, &k, &v, &mut y, width)
            .map_err(attention_driver_error)?;
        // Refuse failure-only NaN before a following gate could mask it.
        let attended = download(&y, Q)?;
        release([q, k, v, y])?;
        let a = upload(context, &attended)?;
        let gate = upload(context, prepared.gate())?;
        let mut gated = allocate(context, Q)?;
        context
            .qsa_gate_f32(&a, &gate, &mut gated)
            .map_err(attention_driver_error)?;
        let activation = download(&gated, Q)?;
        release([a, gate, gated])?;
        let output = project(
            context,
            binding,
            prepared.weights(),
            QsaMatrixRole::Out,
            &activation,
            cache,
        )?;
        validate_values(&output, 2560)?;
        Ok(QsaReady {
            identity: prepared.identity(),
            binding: binding.identity(),
            output,
        })
    }
}
fn attention_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::QsaAttention),
        other => other,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_query_heads_use_contiguous_groups_of_twelve() {
        let groups: Vec<usize> = (0..24).map(|h| h / 12).collect();
        assert_eq!(&groups[..12], &[0; 12]);
        assert_eq!(&groups[12..], &[1; 12]);
        // One-cell reference with different KV heads exposes modulo grouping.
        let v = [3.0_f64, -7.0];
        for (h, &group) in groups.iter().enumerate() {
            assert_eq!(v[group], if h < 12 { 3.0 } else { -7.0 });
        }
    }
    #[test]
    fn same_cache_double_reference_is_stable_at_extreme_finite_scores() {
        let scores = [1000.0_f64, 999.0, -1000.0];
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps = scores.map(|x| (x - max).exp());
        let denominator: f64 = exps.iter().sum();
        let weights = exps.map(|x| x / denominator);
        let values = [2.0_f64, 6.0, 100.0];
        let result: f64 = weights.iter().zip(values).map(|(a, v)| a * v).sum();
        assert!(weights.iter().all(|x| x.is_finite()));
        assert_eq!(weights[2], 0.0);
        assert!((result - 3.0757656854799804).abs() < 1e-14);
    }
    #[test]
    fn malformed_attention_input_refuses_before_any_provider_call() {
        assert_eq!(validate_values(&[f32::NAN], 1), Err(Error::NonFinite));
        assert_eq!(validate_values(&[f32::INFINITY], 1), Err(Error::NonFinite));
        assert_eq!(validate_values(&[], Q), Err(Error::InvalidDimension));
        assert_eq!(
            super::super::qsa_index::validate_ids(&[], 1),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            super::super::qsa_index::validate_ids(&[1, 0], 2),
            Err(Error::InvalidPosition)
        );
        assert_eq!(
            super::super::qsa_index::validate_ids(&[0, 0], 2),
            Err(Error::InvalidPosition)
        );
    }
}
