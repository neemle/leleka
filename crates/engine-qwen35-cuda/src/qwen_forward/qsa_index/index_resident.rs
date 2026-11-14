//! Actor-owned bounded index-key mirror; host QsaPrior remains canonical.
//! Only exact immutable parent identity permits incremental device publication.
use super::{
    Bf16ProjectionShape, BindingIdentity, BlockQuery, Context, DenseFormat, DenseWeightCache, DeviceBuffer, Directory,
    DriverError, Error, GrRole, InputBindingError, KvPage, LayerId, ModelBinding, PAGE, Position, ProjectionKind,
    ProjectionSources, ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape, QsaAttendBuffers, QsaGated,
    QsaInputLease, QsaInputScratch, QsaLayerProjection, QsaMatrixKind, QsaMatrixLayout, QsaMatrixRole, QsaOwner,
    QsaPrior, QsaSelectedCache, QsaSelectionRequest, QsaWeights, QwenStepTxn, Rc, ResidualReady, Result, Stage, State,
    TokenLayer, admit_budget, context, device_peak, driver_error, reserve, select_with_keys, validate_values,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::combined_qsa_observer;
#[cfg(test)]
use super::{KV, QsaPending, select};
use std::cell::Cell;
const ROW_BYTES: usize = 128 * 4;
#[derive(Debug, PartialEq, Eq)]
enum Update {
    Reuse,
    Append(usize),
    Reload,
}
struct Entry<'ctx> {
    prior: Option<QsaPrior>,
    buffer: DeviceBuffer<'ctx>,
}
pub(in crate::qwen_forward) struct QsaIndexKeyCache<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    entries: [Option<Entry<'ctx>>; 12],
    #[cfg(test)]
    uploads: usize,
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};
    fn pending(prior: &QsaPrior, p: u64) -> QsaPrior {
        let mut index = [0.; 640];
        index[384..512].fill(0.25);
        index[512..].fill(p as f32 + 0.5);
        let identity = TokenLayer::new(
            TokenId::new(0, Dimension::new(1).unwrap()).unwrap(),
            Position::new(p, crate::qwen_forward::contract::position_dimension()).unwrap(),
            prior.layer(),
        );
        QsaPending::new(prior, identity, &[0; KV * 2], &[0; KV * 2], &index).unwrap().into_prior()
    }
    fn empty_prior(owner: &QsaOwner) -> QsaPrior {
        QsaPrior::empty(BindingIdentity::test_identity(), owner, LayerId::new(3, Dimension::new(48).unwrap()).unwrap())
            .unwrap()
    }
    /// Twenty appends: the device image follows the plan exactly; returns the last prior and the bytes moved.
    fn replay_appends(empty: &QsaPrior) -> (QsaPrior, usize) {
        let mut prior = empty.clone();
        let mut bytes = Vec::new();
        let mut transferred = 0;
        for p in 0..20 {
            let next = pending(&prior, p);
            let action = if p == 0 { Update::Reload } else { update(&prior, &next).unwrap() };
            match action {
                Update::Reload => {
                    bytes = upload_words(&next.score_keys().unwrap()).unwrap();
                    transferred += bytes.len();
                }
                Update::Append(row) => {
                    let d = delta(&next, row).unwrap();
                    bytes.resize((next.0.pooled.len() + 1) * ROW_BYTES, 0);
                    bytes[row * ROW_BYTES..row * ROW_BYTES + d.len()].copy_from_slice(&d);
                    transferred += d.len();
                }
                Update::Reuse => {}
            }
            assert_eq!(bytes, upload_words(&next.score_keys().unwrap()).unwrap());
            assert_eq!(update(&next, &next).unwrap(), Update::Reuse);
            prior = next;
        }
        (prior, transferred)
    }
    fn assert_reset_branch_and_owner_reload(owner: &QsaOwner, prior: &QsaPrior) {
        let reset = empty_prior(owner);
        assert_eq!(update(prior, &pending(&reset, 0)).unwrap(), Update::Reload);
        let branch1 = pending(prior, 20);
        let branch2 = pending(prior, 20);
        assert_eq!(update(&branch1, &branch2).unwrap(), Update::Reload);
        assert_eq!(update(prior, &branch1).unwrap(), Update::Reuse);
        let other = empty_prior(&QsaOwner::new());
        assert_eq!(update(prior, &pending(&other, 0)).unwrap(), Update::Reload);
    }
    #[test]
    fn resident_plan_exact_bytes_across_append_reuse_branch_reset() {
        let owner = QsaOwner::new();
        let empty = empty_prior(&owner);
        let (prior, transferred) = replay_appends(&empty);
        assert_eq!(transferred, 512 + 5 * 1024);
        assert_reset_branch_and_owner_reload(&owner, &prior);
    }
    #[test]
    fn resident_capacity_and_tail_guards_at_190k() {
        assert_eq!(capacity(0), Err(Error::InvalidDimension));
        assert_eq!(capacity(max_rows() + 1), Err(Error::InvalidDimension));
        assert_eq!(capacity(190000 / 4 + 1), Ok(max_rows()));
        assert_eq!(capacity(max_rows()), Ok(max_rows()));
        assert_eq!(max_rows() * ROW_BYTES * 12, 402659328);
        assert!(upload_words(&[1., f32::NAN]).is_err());
        let empty = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &QsaOwner::new(),
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        assert!(delta(&empty, 1).is_err());
    }
}
#[cfg(test)]
mod late_cpu {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};
    #[test]
    fn resident_plan_190k_exact_new_row_and_expired_parent_miss() {
        let prior = synthetic_late_prior(190003);
        let mut index = [0.; 640];
        index[384..512].fill(0.25);
        index[512..].fill(2.0);
        let identity = TokenLayer::new(
            TokenId::new(0, Dimension::new(1).unwrap()).unwrap(),
            Position::new(190003, crate::qwen_forward::contract::position_dimension()).unwrap(),
            prior.layer(),
        );
        let next = QsaPending::new(&prior, identity, &[0; KV * 2], &[0; KV * 2], &index).unwrap().into_prior();
        assert_eq!(update(&prior, &next).unwrap(), Update::Append(47500));
        let patch = delta(&next, 47500).unwrap();
        assert_eq!(patch.len(), 1024);
        let mut bytes = upload_words(&prior.score_keys().unwrap()).unwrap();
        bytes.resize((next.0.pooled.len() + 1) * ROW_BYTES, 0);
        bytes[47500 * ROW_BYTES..].copy_from_slice(&patch);
        assert_eq!(bytes, upload_words(&next.score_keys().unwrap()).unwrap());
        drop(prior);
        assert!(next.0.parent.upgrade().is_none());
        assert_eq!(update(&synthetic_late_prior(190003), &next).unwrap(), Update::Reload);
    }
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gpu {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};
    use leleka_cuda_driver::Driver;
    struct Rig<'ctx> {
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
        iq: [f32; 512],
    }
    fn assert_eager_footprint(rig: &Rig<'_>) {
        // the legacy footprint (LELEKA_FOOTPRINT_LEGACY=1) allocates all twelve mirrors at construction
        let eager = QsaIndexKeyCache::with_eager(rig.binding.clone(), rig.context, rig.failed.clone(), true).unwrap();
        assert_eq!(rig.context.allocated_bytes(), 402659328);
        assert_eq!(eager.allocated_layers(), 12);
        eager.close().unwrap();
        assert_eq!(rig.context.allocated_bytes(), 0);
    }
    /// Five appends at 190k: every selection equals the uncached one; returns the selected ids.
    fn select_appends<'ctx>(rig: &Rig<'ctx>, cache: &mut QsaIndexKeyCache<'ctx>) -> usize {
        let (binding, context, iq) = (&rig.binding, rig.context, &rig.iq);
        let mut prior = synthetic_late_prior_for(binding.clone(), 190000);
        let mut total = 0;
        for p in 190000..190005 {
            let mut index = [0.; 640];
            index[384..512].fill(0.25);
            index[512..].fill(2.0);
            let identity = TokenLayer::new(
                TokenId::new(0, Dimension::new(1).unwrap()).unwrap(),
                Position::new(p, crate::qwen_forward::contract::position_dimension()).unwrap(),
                prior.layer(),
            );
            let next = QsaPending::new(&prior, identity, &[0; KV * 2], &[0; KV * 2], &index).unwrap().into_prior();
            let expected = select(context, &next.score_keys().unwrap(), &next.0.dead, iq, p as u32).unwrap();
            let request = QsaSelectionRequest { candidate: &next, index_query: iq, position: p as u32 };
            let actual = cache.select(binding, context, request).unwrap();
            assert_eq!(actual.as_ref(), expected.as_ref());
            total += actual.len();
            prior = next;
        }
        total
    }
    /// A reset prior misses and repeats hit; returns the replacement prior and the uploads so far.
    fn reset_then_repeat<'ctx>(rig: &Rig<'ctx>, cache: &mut QsaIndexKeyCache<'ctx>) -> (QsaPrior, usize) {
        let (binding, context, iq) = (&rig.binding, rig.context, &rig.iq);
        let replacement = synthetic_late_prior_for(binding.clone(), 190004);
        let expected = select(context, &replacement.score_keys().unwrap(), &replacement.0.dead, iq, 190003).unwrap();
        let request = QsaSelectionRequest { candidate: &replacement, index_query: iq, position: 190003 };
        let actual = cache.select(binding, context, request).unwrap();
        assert_eq!(actual.as_ref(), expected.as_ref());
        let uploads = cache.uploads;
        assert_eq!(cache.select(binding, context, request).unwrap().as_ref(), expected.as_ref());
        assert_eq!(cache.uploads, uploads);
        (replacement, uploads)
    }
    fn assert_guarded_refusals<'ctx>(
        rig: &Rig<'ctx>,
        cache: &mut QsaIndexKeyCache<'ctx>,
        replacement: &QsaPrior,
        uploads: usize,
    ) {
        let (binding, context, iq) = (&rig.binding, rig.context, &rig.iq);
        let wrong = BindingIdentity::test_identity();
        // Bound position and malformed source must refuse before any transfer.
        let wrong_position = QsaSelectionRequest { candidate: replacement, index_query: iq, position: 190002 };
        assert!(cache.select(&wrong, context, wrong_position).is_err());
        let mut bad = *iq;
        bad[511] = f32::NAN;
        let malformed = QsaSelectionRequest { candidate: replacement, index_query: &bad, position: 190003 };
        assert!(cache.select(binding, context, malformed).is_err());
        assert_eq!(cache.uploads, uploads);
    }
    #[test]
    #[ignore = "Root-only serial installed-driver QSA transport proof, no model inference"]
    fn resident_index_transport_matches_uncached_at_190k_and_reset() {
        let driver = Driver::load().unwrap();
        let context = driver.device(0).unwrap().create_context(1024 * 1024 * 1024).unwrap();
        let binding = BindingIdentity::test_identity();
        let failed = Rc::new(Cell::new(false));
        let rig = Rig { binding, context: &context, failed, iq: [0.1; 512] };
        assert_eager_footprint(&rig);
        // the default holds nothing until a layer is selected
        let mut cache = QsaIndexKeyCache::with_eager(rig.binding.clone(), &context, rig.failed.clone(), false).unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        assert_eq!(cache.allocated_layers(), 0);
        let total = select_appends(&rig, &mut cache);
        assert_eq!(cache.uploads, (47500 + 1) * ROW_BYTES + 1024);
        // layer 3 is mirror slot 0: only that one exists
        assert_eq!(cache.allocated_layers(), 1);
        assert_eq!(context.allocated_bytes(), 402659328 / 12);
        let (replacement, uploads) = reset_then_repeat(&rig, &mut cache);
        assert_guarded_refusals(&rig, &mut cache, &replacement, uploads);
        assert!(!rig.failed.get());
        cache.close().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        context.close().unwrap();
        eprintln!(
            "qsa-resident synthetic-190k exact-selected-ids={} reset-miss=true repeat-hit=true \
             guarded-refusals=2 allocated=0 model-inference=false",
            total
        );
    }
}

mod max_rows;
#[allow(unused_imports)]
use max_rows::capacity;
#[allow(unused_imports)]
use max_rows::delta;
#[allow(unused_imports)]
use max_rows::max_rows;
#[allow(unused_imports)]
use max_rows::update;
#[allow(unused_imports)]
use max_rows::upload_words;
mod synthetic_late_prior;
#[cfg(test)]
#[allow(unused_imports)]
use synthetic_late_prior::synthetic_late_prior;
#[cfg(test)]
#[allow(unused_imports)]
use synthetic_late_prior::synthetic_late_prior_for;
