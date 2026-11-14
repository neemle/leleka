//! New device mirror against the actual uncached recurrence, not a model oracle.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{GdnOwner, HISTORY_ELEMENTS, RecurrenceOperands, recur};
use super::{BindingIdentity, Cell, Context, Error, GdnPrior, GdnStateMirror, MIRROR_BYTES, MirrorNext, Rc, VALUES};
use crate::qwen_forward::contract::{Dimension, LayerId, Position, TokenId, TokenLayer};
use leleka_cuda_driver::Driver;

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: [f32; 48],
    beta: [f32; 48],
}

impl Inputs {
    // The five recurrence operands of this fixture, borrowed.
    fn operands(&self) -> RecurrenceOperands<'_> {
        RecurrenceOperands { q: &self.q, k: &self.k, v: &self.v, gate: &self.gate, beta: &self.beta }
    }
}

fn inputs(seed: usize) -> Inputs {
    Inputs {
        q: (0..2048).map(|i| ((i + seed * 3) % 17) as f32 / 128. - 0.0625).collect(),
        k: (0..2048).map(|i| ((i * 3 + seed * 5) % 19) as f32 / 128. - 0.0703125).collect(),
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
        beta: std::array::from_fn(|i| if (i + seed).is_multiple_of(2) { 0.25 } else { 0.5 }),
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
    let operands = inputs.operands();
    let (expected_state, expected_readout) = recur(context, prior.values(), operands).unwrap();
    assert_eq!(context.allocated_bytes(), initial);
    let source_bits: Vec<u32> = prior.values().iter().map(|v| v.to_bits()).collect();
    let (readout, next) = mirror.compute(prior, operands).unwrap();
    exact(&next.values, &expected_state);
    exact(&readout, &expected_readout);
    assert_eq!(context.allocated_bytes(), initial + MIRROR_BYTES);
    assert_eq!(prior.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), source_bits);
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

// The context, tags and the one mirror every stage of the proof drives.
struct Run<'c> {
    context: &'c Context<'c>,
    binding: BindingIdentity,
    owner: GdnOwner,
    layer: LayerId,
    failed: Rc<Cell<bool>>,
    mirror: GdnStateMirror<'c>,
}

impl<'c> Run<'c> {
    fn into_mirror(self) -> GdnStateMirror<'c> {
        self.mirror
    }

    // Four primary steps, each published; returns the prior accepted after the first step (the rollback point).
    fn primary_steps(&mut self) -> GdnPrior {
        let mut prior = GdnPrior::zero(self.binding.clone(), &self.owner, self.layer).unwrap();
        let mut rollback = None;
        for seed in 0..4 {
            let next = pair(self.context, &mut self.mirror, &prior, seed);
            let candidate = self.mirror.publish(next, identity(&prior, seed), prior.history().into()).unwrap();
            assert_eq!(candidate.validate(&prior.clone(), identity(&prior, seed)), Ok(()));
            if seed == 0 {
                let rival = GdnPrior::zero(self.binding.clone(), &self.owner, self.layer).unwrap();
                assert!(!prior.same_state(&rival));
                assert_eq!(candidate.validate(&rival, identity(&prior, seed)), Err(Error::IdentityMismatch));
            }
            prior = candidate.into_prior();
            if seed == 0 {
                rollback = Some(prior.clone());
            }
            assert_eq!(prior.next_position(), (seed + 1) as u64);
            assert_eq!(self.context.allocated_bytes(), MIRROR_BYTES);
        }
        assert_eq!((self.mirror.hits, self.mirror.misses), (3, 1));
        rollback.unwrap()
    }

    // A rollback to the first accepted prior misses the key and is published again.
    fn rollback_step(&mut self, restored: &GdnPrior) -> GdnPrior {
        assert_eq!(restored.next_position(), 1);
        let next = pair(self.context, &mut self.mirror, restored, 4);
        let candidate = self.mirror.publish(next, identity(restored, 4), restored.history().into()).unwrap();
        assert_eq!((self.mirror.hits, self.mirror.misses), (3, 2));
        let accepted_restored = candidate.into_prior();
        assert_eq!(accepted_restored.next_position(), 2);
        accepted_restored
    }

    // A reset prior misses the key; payload and exact source Rc are sealed into the actual candidate, so a wrong
    // position must reclaim it without installing a mirror key.
    fn reset_step(&mut self, accepted_restored: &GdnPrior) -> GdnPrior {
        let reset_owner = GdnOwner::new();
        let reset = GdnPrior::zero(self.binding.clone(), &reset_owner, self.layer).unwrap();
        let next = pair(self.context, &mut self.mirror, &reset, 5);
        assert_eq!((self.mirror.hits, self.mirror.misses), (3, 3));
        let wrong_identity = TokenLayer::new(
            TokenId::new(5, Dimension::new(248320).unwrap()).unwrap(),
            Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap(),
            self.layer,
        );
        assert_eq!(
            self.mirror.publish(next, wrong_identity, reset.history().into()).err(),
            Some(Error::IdentityMismatch)
        );
        assert_eq!(self.context.allocated_bytes(), MIRROR_BYTES);
        assert!(self.mirror.key.as_ref().is_some_and(|key| key.matches(accepted_restored)));
        assert_eq!(reset.next_position(), 0);
        assert!(reset.values().iter().all(|v| v.to_bits() == 0));
        assert_eq!(reset.history().len(), HISTORY_ELEMENTS);
        reset
    }

    // Early refusals (NaN input, wrong layer, wrong tag) leave the allocation and the counters untouched;
    // returns the allocation they were checked against.
    fn early_refusals(&mut self, reset: &GdnPrior) -> usize {
        let ordinary = inputs(6);
        let initial = self.context.allocated_bytes();
        let mut malformed = ordinary.q.clone();
        malformed[2047] = f32::from_bits(0x7fc00001);
        let malformed_operands = RecurrenceOperands { q: &malformed, ..ordinary.operands() };
        assert_eq!(self.mirror.compute(reset, malformed_operands).err(), Some(Error::NonFinite));
        assert_eq!(self.context.allocated_bytes(), initial);
        assert_eq!((self.mirror.hits, self.mirror.misses), (3, 3));
        let wrong_layer =
            GdnPrior::zero(self.binding.clone(), &self.owner, LayerId::new(1, Dimension::new(48).unwrap()).unwrap())
                .unwrap();
        let operands = ordinary.operands();
        assert_eq!(self.mirror.compute(&wrong_layer, operands).err(), Some(Error::IdentityMismatch));
        let wrong_binding = GdnPrior::zero(BindingIdentity::test_identity(), &self.owner, self.layer).unwrap();
        assert_eq!(self.mirror.compute(&wrong_binding, operands).err(), Some(Error::IdentityMismatch));
        assert_eq!(self.context.allocated_bytes(), initial);
        assert!(!self.failed.get());
        initial
    }

    // Finite raw inputs can overflow the native recurrence. Unlike the early NaN refusal above, this reaches full
    // D2H validation and candidate cleanup; then a real completed next is discarded on a downstream abort. That is
    // a lifecycle check, not another independently paired numerical case.
    fn overflow_and_discard(&mut self, accepted_restored: &GdnPrior, initial: usize) {
        let mut preserved = vec![0; MIRROR_BYTES];
        self.mirror.buffer.as_ref().unwrap().copy_to(&mut preserved).unwrap();
        let mut overflow = inputs(6);
        overflow.v.fill(f32::MAX);
        overflow.beta.fill(f32::MAX);
        assert_eq!(self.mirror.compute(accepted_restored, overflow.operands()).err(), Some(Error::NonFinite));
        assert_eq!(self.context.allocated_bytes(), initial);
        assert!(self.mirror.key.as_ref().is_some_and(|key| key.matches(accepted_restored)));
        let mut after = vec![0; MIRROR_BYTES];
        self.mirror.buffer.as_ref().unwrap().copy_to(&mut after).unwrap();
        assert_eq!(after, preserved);
        assert!(!self.failed.get());
        assert_eq!((self.mirror.hits, self.mirror.misses), (4, 3));
        self.discard_lifecycle(accepted_restored, initial, &preserved);
    }

    // A real completed next is discarded on a downstream abort: its buffer is freed, the mirror image is untouched.
    fn discard_lifecycle(&mut self, accepted_restored: &GdnPrior, initial: usize, preserved: &[u8]) {
        let mut after = vec![0; MIRROR_BYTES];
        let valid = inputs(7);
        let (readout, next) = self.mirror.compute(accepted_restored, valid.operands()).unwrap();
        assert!(readout.iter().chain(next.values.iter()).all(|v| v.is_finite()));
        assert_eq!(self.context.allocated_bytes(), initial + MIRROR_BYTES);
        self.mirror.discard(next).unwrap();
        assert_eq!(self.context.allocated_bytes(), initial);
        assert!(self.mirror.key.as_ref().is_some_and(|key| key.matches(accepted_restored)));
        self.mirror.buffer.as_ref().unwrap().copy_to(&mut after).unwrap();
        assert_eq!(after, preserved);
        assert!(!self.failed.get());
        assert_eq!((self.mirror.hits, self.mirror.misses), (5, 3));
    }
}

// One byte below exact eager mirror + mandatory scratch reserve.
fn small_budget_refusal(device: &leleka_cuda_driver::Device<'_>, binding: BindingIdentity) {
    let small = device.create_context(137363455).unwrap();
    assert_eq!(GdnStateMirror::new(binding, 0, &small, Rc::new(Cell::new(false))).err(), Some(Error::InputAllocation));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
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
    let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
    let failed = Rc::new(Cell::new(false));
    let mirror = GdnStateMirror::new(binding.clone(), 0, &context, failed.clone()).unwrap();
    assert_eq!(context.allocated_bytes(), 3145728);
    let mut run = Run { context: &context, binding: binding.clone(), owner: GdnOwner::new(), layer, failed, mirror };
    let restored = run.primary_steps();
    let accepted_restored = run.rollback_step(&restored);
    let reset = run.reset_step(&accepted_restored);
    let initial = run.early_refusals(&reset);
    run.overflow_and_discard(&accepted_restored, initial);
    run.into_mirror().close().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.synchronize().unwrap();
    context.close().unwrap();
    small_budget_refusal(&device, binding);
    println!(
        "GDN_MIRROR COMPLETE primary_steps=4 rollback_reset_pairs=2 exact_words=4755456 \
         preserved_mirror_words=1572864 hits=5 misses=3 refusals=6 discard=1 allocated=0"
    );
}
