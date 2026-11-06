//! Actor-owned bounded index-key mirror; host QsaPrior remains canonical.
//! Only exact immutable parent identity permits incremental device publication.
use super::*;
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
        QsaPending::new(prior, identity, &[0; KV * 2], &[0; KV * 2], &index)
            .unwrap()
            .into_prior()
    }
    #[test]
    fn resident_plan_exact_bytes_across_append_reuse_branch_reset() {
        let owner = QsaOwner::new();
        let empty = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &owner,
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        let mut prior = empty.clone();
        let mut bytes = Vec::new();
        let mut transferred = 0;
        for p in 0..20 {
            let next = pending(&prior, p);
            let action = if p == 0 {
                Update::Reload
            } else {
                update(&prior, &next).unwrap()
            };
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
        assert_eq!(transferred, 512 + 5 * 1024);
        let reset = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &owner,
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(update(&prior, &pending(&reset, 0)).unwrap(), Update::Reload);
        let branch1 = pending(&prior, 20);
        let branch2 = pending(&prior, 20);
        assert_eq!(update(&branch1, &branch2).unwrap(), Update::Reload);
        assert_eq!(update(&prior, &branch1).unwrap(), Update::Reuse);
        let other = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &QsaOwner::new(),
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(update(&prior, &pending(&other, 0)).unwrap(), Update::Reload);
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
        let next = QsaPending::new(&prior, identity, &[0; KV * 2], &[0; KV * 2], &index)
            .unwrap()
            .into_prior();
        assert_eq!(update(&prior, &next).unwrap(), Update::Append(47500));
        let patch = delta(&next, 47500).unwrap();
        assert_eq!(patch.len(), 1024);
        let mut bytes = upload_words(&prior.score_keys().unwrap()).unwrap();
        bytes.resize((next.0.pooled.len() + 1) * ROW_BYTES, 0);
        bytes[47500 * ROW_BYTES..].copy_from_slice(&patch);
        assert_eq!(bytes, upload_words(&next.score_keys().unwrap()).unwrap());
        drop(prior);
        assert!(next.0.parent.upgrade().is_none());
        assert_eq!(
            update(&synthetic_late_prior(190003), &next).unwrap(),
            Update::Reload
        );
    }
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gpu {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};
    use leleka_cuda_driver::Driver;
    #[test]
    #[ignore = "Root-only serial installed-driver QSA transport proof, no model inference"]
    fn resident_index_transport_matches_uncached_at_190k_and_reset() {
        let driver = Driver::load().unwrap();
        let context = driver
            .device(0)
            .unwrap()
            .create_context(1024 * 1024 * 1024)
            .unwrap();
        let binding = BindingIdentity::test_identity();
        let failed = Rc::new(Cell::new(false));
        // the legacy footprint (LELEKA_FOOTPRINT_LEGACY=1) allocates all twelve mirrors at construction
        let eager = QsaIndexKeyCache::with_eager(binding.clone(), &context, failed.clone(), true).unwrap();
        assert_eq!(context.allocated_bytes(), 402659328);
        assert_eq!(eager.allocated_layers(), 12);
        eager.close().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        // the default holds nothing until a layer is selected
        let mut cache = QsaIndexKeyCache::with_eager(binding.clone(), &context, failed.clone(), false).unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        assert_eq!(cache.allocated_layers(), 0);
        let iq = [0.1; 512];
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
            let next = QsaPending::new(&prior, identity, &[0; KV * 2], &[0; KV * 2], &index)
                .unwrap()
                .into_prior();
            let expected = select(
                &context,
                &next.score_keys().unwrap(),
                &next.0.dead,
                &iq,
                p as u32,
            )
            .unwrap();
            let actual = cache
                .select(&binding, &context, &next, &iq, p as u32)
                .unwrap();
            assert_eq!(actual.as_ref(), expected.as_ref());
            total += actual.len();
            prior = next;
        }
        assert_eq!(cache.uploads, (47500 + 1) * ROW_BYTES + 1024);
        // layer 3 is mirror slot 0: only that one exists
        assert_eq!(cache.allocated_layers(), 1);
        assert_eq!(context.allocated_bytes(), 402659328 / 12);
        let replacement = synthetic_late_prior_for(binding.clone(), 190004);
        let expected = select(
            &context,
            &replacement.score_keys().unwrap(),
            &replacement.0.dead,
            &iq,
            190003,
        )
        .unwrap();
        let actual = cache
            .select(&binding, &context, &replacement, &iq, 190003)
            .unwrap();
        assert_eq!(actual.as_ref(), expected.as_ref());
        let uploads = cache.uploads;
        assert_eq!(
            cache
                .select(&binding, &context, &replacement, &iq, 190003)
                .unwrap()
                .as_ref(),
            expected.as_ref()
        );
        assert_eq!(cache.uploads, uploads);
        let wrong = BindingIdentity::test_identity();
        // Bound position and malformed source must refuse before any transfer.
        assert!(
            cache
                .select(&wrong, &context, &replacement, &iq, 190002)
                .is_err()
        );
        let mut bad = iq;
        bad[511] = f32::NAN;
        assert!(
            cache
                .select(&binding, &context, &replacement, &bad, 190003)
                .is_err()
        );
        assert_eq!(cache.uploads, uploads);
        assert!(!failed.get());
        cache.close().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        context.close().unwrap();
        eprintln!(
            "qsa-resident synthetic-190k exact-selected-ids={} reset-miss=true repeat-hit=true guarded-refusals=2 allocated=0 model-inference=false",
            total
        );
    }
}

#[path = "qsa_index_resident/max_rows_fn.rs"]
mod max_rows_fn;
#[allow(unused_imports)]
use max_rows_fn::max_rows;
#[allow(unused_imports)]
use max_rows_fn::update;
#[allow(unused_imports)]
use max_rows_fn::capacity;
#[allow(unused_imports)]
use max_rows_fn::upload_words;
#[allow(unused_imports)]
use max_rows_fn::delta;
#[path = "qsa_index_resident/synthetic_late_prior_fn.rs"]
mod synthetic_late_prior_fn;
#[cfg(test)]
#[allow(unused_imports)]
use synthetic_late_prior_fn::synthetic_late_prior;
#[cfg(test)]
#[allow(unused_imports)]
use synthetic_late_prior_fn::synthetic_late_prior_for;
