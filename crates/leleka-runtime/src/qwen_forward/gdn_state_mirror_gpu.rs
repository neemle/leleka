//! New device mirror against the actual uncached recurrence, not a model oracle.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{GdnOwner, HISTORY_ELEMENTS, recur};
use super::*;
use crate::qwen_forward::contract::{Dimension, LayerId, Position, TokenId, TokenLayer};
use leleka_cuda_driver::Driver;

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: [f32; 48],
    beta: [f32; 48],
}

fn inputs(seed: usize) -> Inputs {
    Inputs {
        q: (0..2048)
            .map(|i| ((i + seed * 3) % 17) as f32 / 128. - 0.0625)
            .collect(),
        k: (0..2048)
            .map(|i| ((i * 3 + seed * 5) % 19) as f32 / 128. - 0.0703125)
            .collect(),
        v: (0..VALUES)
            .map(|i| {
                if seed == 2 {
                    if i % 2 == 0 { -0.0 } else { 0.0 }
                } else {
                    ((i + seed * 7) % 23) as f32 / 64. - 0.171875
                }
            })
            .collect(),
        gate: std::array::from_fn(|i| -0.125 - ((i + seed) % 4) as f32 / 16.),
        beta: std::array::from_fn(|i| {
            if (i + seed).is_multiple_of(2) {
                0.25
            } else {
                0.5
            }
        }),
    }
}

fn exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (i, (left, right)) in left.iter().zip(right).enumerate() {
        assert!(left.is_finite() && right.is_finite());
        assert_eq!(left.to_bits(), right.to_bits(), "word{i}");
    }
}

fn pair<'ctx>(
    context: &Context<'_>,
    mirror: &mut GdnStateMirror<'ctx>,
    prior: &GdnPrior,
    seed: usize,
) -> MirrorNext<'ctx> {
    let inputs = inputs(seed);
    let initial = context.allocated_bytes();
    // Existing uncached CUDA producer is the reference. Its original input
    // upload/release, arithmetic and finite readbacks remain unchanged.
    let (expected_state, expected_readout) = recur(
        context,
        prior.values(),
        &inputs.q,
        &inputs.k,
        &inputs.v,
        &inputs.gate,
        &inputs.beta,
    )
    .unwrap();
    assert_eq!(context.allocated_bytes(), initial);
    let source_bits: Vec<u32> = prior.values().iter().map(|v| v.to_bits()).collect();
    let (readout, next) = mirror
        .compute(
            prior,
            &inputs.q,
            &inputs.k,
            &inputs.v,
            &inputs.gate,
            &inputs.beta,
        )
        .unwrap();
    exact(&next.values, &expected_state);
    exact(&readout, &expected_readout);
    assert_eq!(context.allocated_bytes(), initial + MIRROR_BYTES);
    assert_eq!(
        prior
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        source_bits
    );
    println!("GDN_MIRROR PAIR seed={seed} state_words=786432 readout_words=6144 exact=true");
    next
}

fn identity(prior: &GdnPrior, seed: usize) -> TokenLayer {
    TokenLayer::new(
        TokenId::new(seed as u64, Dimension::new(248320).unwrap()).unwrap(),
        Position::new(prior.next_position(), crate::qwen_forward::contract::position_dimension()).unwrap(),
        prior.layer(),
    )
}

#[test]
#[ignore = "root schedules one changed GDN mirror component proof"]
fn mirror_matches_uncached_steps_and_exact_rollback_reset_identity() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    // The actual implementation preserves the conservative 128MiB working
    // reserve. This budget does not mean the fixture allocates 160MiB.
    let context = device.create_context(160 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Identity tag, never a pinned ModelBinding.
    let owner = GdnOwner::new();
    let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
    let failed = Rc::new(Cell::new(false));
    let mut mirror = GdnStateMirror::new(binding.clone(), 0, &context, failed.clone()).unwrap();
    assert_eq!(context.allocated_bytes(), 3145728);
    let mut prior = GdnPrior::zero(binding.clone(), &owner, layer).unwrap();
    let mut rollback = None;
    for seed in 0..4 {
        let next = pair(&context, &mut mirror, &prior, seed);
        let candidate = mirror
            .publish(next, identity(&prior, seed), prior.history().into())
            .unwrap();
        assert_eq!(
            candidate.validate(&prior.clone(), identity(&prior, seed)),
            Ok(())
        );
        if seed == 0 {
            let rival = GdnPrior::zero(binding.clone(), &owner, layer).unwrap();
            assert!(!prior.same_state(&rival));
            assert_eq!(
                candidate.validate(&rival, identity(&prior, seed)),
                Err(Error::IdentityMismatch)
            );
        }
        prior = candidate.into_prior();
        if seed == 0 {
            rollback = Some(prior.clone());
        }
        assert_eq!(prior.next_position(), (seed + 1) as u64);
        assert_eq!(context.allocated_bytes(), MIRROR_BYTES);
    }
    assert_eq!((mirror.hits, mirror.misses), (3, 1));
    let restored = rollback.unwrap();
    assert_eq!(restored.next_position(), 1);
    let next = pair(&context, &mut mirror, &restored, 4);
    let candidate = mirror
        .publish(next, identity(&restored, 4), restored.history().into())
        .unwrap();
    assert_eq!((mirror.hits, mirror.misses), (3, 2));
    let accepted_restored = candidate.into_prior();
    assert_eq!(accepted_restored.next_position(), 2);

    let reset_owner = GdnOwner::new();
    let reset = GdnPrior::zero(binding.clone(), &reset_owner, layer).unwrap();
    let next = pair(&context, &mut mirror, &reset, 5);
    assert_eq!((mirror.hits, mirror.misses), (3, 3));
    // Payload and exact source Rc are sealed into the actual candidate. A
    // wrong position must reclaim it without installing a mirror key.
    let wrong_identity = TokenLayer::new(
        TokenId::new(5, Dimension::new(248320).unwrap()).unwrap(),
        Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap(),
        layer,
    );
    assert_eq!(
        mirror
            .publish(next, wrong_identity, reset.history().into())
            .err(),
        Some(Error::IdentityMismatch)
    );
    assert_eq!(context.allocated_bytes(), MIRROR_BYTES);
    assert!(
        mirror
            .key
            .as_ref()
            .is_some_and(|key| key.matches(&accepted_restored))
    );
    assert_eq!(reset.next_position(), 0);
    assert!(reset.values().iter().all(|v| v.to_bits() == 0));
    assert_eq!(reset.history().len(), HISTORY_ELEMENTS);

    let ordinary = inputs(6);
    let initial = context.allocated_bytes();
    let mut malformed = ordinary.q.clone();
    malformed[2047] = f32::from_bits(0x7fc00001);
    assert_eq!(
        mirror
            .compute(
                &reset,
                &malformed,
                &ordinary.k,
                &ordinary.v,
                &ordinary.gate,
                &ordinary.beta
            )
            .err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), initial);
    assert_eq!((mirror.hits, mirror.misses), (3, 3));
    let wrong_layer = GdnPrior::zero(
        binding.clone(),
        &owner,
        LayerId::new(1, Dimension::new(48).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        mirror
            .compute(
                &wrong_layer,
                &ordinary.q,
                &ordinary.k,
                &ordinary.v,
                &ordinary.gate,
                &ordinary.beta
            )
            .err(),
        Some(Error::IdentityMismatch)
    );
    let wrong_binding = GdnPrior::zero(BindingIdentity::test_identity(), &owner, layer).unwrap();
    assert_eq!(
        mirror
            .compute(
                &wrong_binding,
                &ordinary.q,
                &ordinary.k,
                &ordinary.v,
                &ordinary.gate,
                &ordinary.beta
            )
            .err(),
        Some(Error::IdentityMismatch)
    );
    assert_eq!(context.allocated_bytes(), initial);
    assert!(!failed.get());

    // Finite raw inputs can overflow the native recurrence. Unlike the early
    // NaN refusal above, this reaches full D2H validation and candidate cleanup.
    let mut preserved = vec![0; MIRROR_BYTES];
    mirror
        .buffer
        .as_ref()
        .unwrap()
        .copy_to(&mut preserved)
        .unwrap();
    let mut overflow = inputs(6);
    overflow.v.fill(f32::MAX);
    overflow.beta.fill(f32::MAX);
    assert_eq!(
        mirror
            .compute(
                &accepted_restored,
                &overflow.q,
                &overflow.k,
                &overflow.v,
                &overflow.gate,
                &overflow.beta
            )
            .err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), initial);
    assert!(
        mirror
            .key
            .as_ref()
            .is_some_and(|key| key.matches(&accepted_restored))
    );
    let mut after = vec![0; MIRROR_BYTES];
    mirror.buffer.as_ref().unwrap().copy_to(&mut after).unwrap();
    assert_eq!(after, preserved);
    assert!(!failed.get());
    assert_eq!((mirror.hits, mirror.misses), (4, 3));

    // Real completed next is discarded on a downstream abort. This is a
    // lifecycle check, not another independently paired numerical case.
    let valid = inputs(7);
    let (readout, next) = mirror
        .compute(
            &accepted_restored,
            &valid.q,
            &valid.k,
            &valid.v,
            &valid.gate,
            &valid.beta,
        )
        .unwrap();
    assert!(
        readout
            .iter()
            .chain(next.values.iter())
            .all(|v| v.is_finite())
    );
    assert_eq!(context.allocated_bytes(), initial + MIRROR_BYTES);
    mirror.discard(next).unwrap();
    assert_eq!(context.allocated_bytes(), initial);
    assert!(
        mirror
            .key
            .as_ref()
            .is_some_and(|key| key.matches(&accepted_restored))
    );
    mirror.buffer.as_ref().unwrap().copy_to(&mut after).unwrap();
    assert_eq!(after, preserved);
    assert!(!failed.get());
    assert_eq!((mirror.hits, mirror.misses), (5, 3));
    mirror.close().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.synchronize().unwrap();
    context.close().unwrap();
    // One byte below exact eager mirror + mandatory scratch reserve.
    let small = device.create_context(137363455).unwrap();
    assert_eq!(
        GdnStateMirror::new(binding, 0, &small, Rc::new(Cell::new(false))).err(),
        Some(Error::InputAllocation)
    );
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
    println!(
        "GDN_MIRROR COMPLETE primary_steps=4 rollback_reset_pairs=2 exact_words=4755456 preserved_mirror_words=1572864 hits=5 misses=3 refusals=6 discard=1 allocated=0"
    );
}
