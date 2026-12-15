//! Pins the adaptive policy to its Strata original: frequency threshold, same-layer slots, pending transition,
//! decay and refusals of bad observations. A pure oracle; no binding identity, device slot or completion is faked.
use super::{AdaptivePolicy, EXPERTS, Error, LAYERS, MoeWeightDescriptor, ProfileLimits, RankedProfile, Swap};
use sha2::{Digest, Sha256};

type ScoredSlots = Vec<(f32, u32)>;

fn fixture() -> (RankedProfile, [[MoeWeightDescriptor; 3]; LAYERS]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"STRP");
    for n in [1u32, 48, 512, 24_576, 24_576] {
        bytes.extend_from_slice(&n.to_le_bytes());
    }
    // Sanitized whole-domain profile; every layer receives the same initial
    // first two slots under the deliberately tiny metadata test capacity.
    for expert in 0..EXPERTS as u16 {
        for layer in 0..LAYERS as u16 {
            bytes.extend_from_slice(&layer.to_le_bytes());
            bytes.extend_from_slice(&expert.to_le_bytes());
        }
    }
    let sha: [u8; 32] = Sha256::digest(&bytes).into();
    let profile = RankedProfile::parse(&bytes, sha).unwrap();
    let template = std::array::from_fn(|layer| {
        std::array::from_fn(|role| MoeWeightDescriptor {
            layer: layer as u32,
            expert: Some(0),
            role: role as u8,
            raw_kind: if role == 2 { 20 } else { 18 },
            rows: if role == 2 { 2560 } else { 640 },
            columns: if role == 2 { 640 } else { 2560 },
            // These bytes are metadata coordinates only, NOT real format tensors.
            bytes: 256,
        })
    });
    (profile, template)
}
/// Candidates (not resident, score of two or more) and victims of one layer, as the old source builds them.
fn layer_tables(usage: &[f32], resident: &[i32], layer: usize) -> (ScoredSlots, ScoredSlots) {
    let mut cand = Vec::new();
    let mut vict = Vec::new();
    for expert in 0..EXPERTS {
        let value = usage[layer * EXPERTS + expert];
        if resident[layer * EXPERTS + expert] >= 0 {
            vict.push((value, expert as u32));
        } else if value >= 2.0 {
            cand.push((value, expert as u32));
        }
    }
    (cand, vict)
}
/// Literal independent old-source algorithm FIRST, using separate host tables.
/// Equal-score ordering is deliberately not an acceptance claim: original
/// std::sort/partial_sort comparators do not specify ties.
fn original(usage: &[f32], resident: &[i32]) -> Vec<Swap> {
    let mut swaps = Vec::new();
    for layer in 0..LAYERS {
        let (mut cand, mut vict) = layer_tables(usage, resident, layer);
        cand.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        vict.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for i in 0..cand.len().min(vict.len()) {
            if cand[i].0 < vict[i].0 + 1.5 {
                break;
            }
            swaps.push(Swap {
                gain: cand[i].0 - vict[i].0,
                layer: layer as u32,
                incoming: cand[i].1,
                outgoing: vict[i].1,
                slot: resident[layer * EXPERTS + vict[i].1 as usize] as usize,
            });
        }
    }
    swaps.sort_unstable_by(|a, b| b.gain.partial_cmp(&a.gain).unwrap());
    swaps.truncate(96);
    swaps
}
fn test_limits(capacity: usize) -> ProfileLimits {
    ProfileLimits {
        main_cap: capacity + 768,
        allocated: 0,
        device_budget: capacity + 768 + 128 * 1024 * 1024,
        physical_free: capacity + 768 + 128 * 1024 * 1024,
        working_reserve: 128 * 1024 * 1024,
        window_spill: 0,
    }
}
#[test]
fn original_policy_first_actual_frequency_threshold_pending_decay_and_same_layer_slots() {
    let (profile, template) = fixture();
    let slots = 2 * LAYERS;
    let capacity = slots * 768;
    let limits = test_limits(capacity);
    let mut owner = AdaptivePolicy::new(&profile, template, limits).unwrap();
    assert_eq!(owner.initial_slots().len(), slots);
    assert_eq!(owner.charged_bytes(), capacity);
    assert!(owner.metadata_bytes() <= 16 * 1024 * 1024);
    observe_scores(&mut owner);
    let old_usage = owner.usage.clone();
    let got = due_window_matches_original(&mut owner);
    pending_transition_publishes_in_place(&mut owner, &got, &old_usage);
    refused_observations_and_overflow(&mut owner);
    candidate_floor_and_threshold_equality(&profile, template, limits);
}
/// Distinct, source-domain finite scores avoid unspecified equal-score tie
/// choices. Repeated true IDs count each occurrence; no per-matrix proxy.
fn observe_scores(owner: &mut AdaptivePolicy) {
    for layer in 0..LAYERS {
        owner.observe(layer as u32, &[0, 0, 1]).unwrap();
        owner.observe(layer as u32, &vec![2; 20 + 2 * layer]).unwrap();
        owner.observe(layer as u32, &vec![3; 10 + layer]).unwrap();
        owner.observe(layer as u32, &[4]).unwrap(); // floor2 refuses singleton
    }
}
fn due_window_matches_original(owner: &mut AdaptivePolicy) -> Vec<Swap> {
    let old_usage = owner.usage.clone();
    let old_resident = owner.resident.clone();
    let expected = original(&old_usage, &old_resident);
    assert_eq!(expected.len(), 96);
    for _ in 0..3 {
        assert!(owner.completed_window().unwrap().is_empty());
    }
    let got = owner.completed_window().unwrap().to_vec();
    assert_eq!(got, expected);
    got
}
fn pending_transition_publishes_in_place(owner: &mut AdaptivePolicy, got: &[Swap], old_usage: &[f32]) {
    // Pure metadata transition, explicitly not a real event/driver proof.
    owner.mark_enqueued(got).unwrap();
    for (now, old) in owner.usage.iter().zip(old_usage) {
        assert_eq!(now.to_bits(), (old * 0.7).to_bits());
    }
    for swap in got {
        assert_eq!(owner.resident_slot(swap.layer, swap.outgoing).unwrap(), None);
        assert_eq!(owner.resident_slot(swap.layer, swap.incoming).unwrap(), None);
        assert_eq!(owner.incoming_keys_for_test(*swap)[0].layer, swap.layer);
    }
    let decayed = owner.usage.clone();
    for _ in 0..4 {
        assert!(owner.completed_window().unwrap().is_empty());
    }
    assert_eq!(owner.usage, decayed); // pending skips decay as original does
    while !owner.pending.is_empty() {
        let swap = owner.pending[0];
        owner.publish_completed(0).unwrap();
        assert_eq!(owner.resident_slot(swap.layer, swap.incoming).unwrap(), Some(swap.slot));
        assert_eq!(owner.slots[swap.slot].keys[0].expert, Some(swap.incoming));
    }
}
fn refused_observations_and_overflow(owner: &mut AdaptivePolicy) {
    let before = owner.usage.clone();
    assert_eq!(owner.observe(48, &[0]), Err(Error::InvalidExpert));
    assert_eq!(owner.observe(0, &[512]), Err(Error::InvalidExpert));
    assert_eq!(owner.usage, before);
    owner.rounds = u64::MAX;
    assert_eq!(owner.completed_window().unwrap_err(), Error::Overflow);
}
/// Exact candidate floor and threshold equality source comparisons FIRST.
fn candidate_floor_and_threshold_equality(
    profile: &RankedProfile,
    template: [[MoeWeightDescriptor; 3]; LAYERS],
    limits: ProfileLimits,
) {
    let mut singleton = AdaptivePolicy::new(profile, template, limits).unwrap();
    singleton.usage[0] = 0.5;
    singleton.usage[1] = 0.75;
    singleton.usage[2] = 2.0;
    singleton.usage[3] = 1.999;
    let expected = original(&singleton.usage, &singleton.resident);
    assert_eq!(expected.len(), 1);
    for _ in 0..3 {
        singleton.completed_window().unwrap();
    }
    assert_eq!(singleton.completed_window().unwrap(), expected);
    // Zero-swap due rounds still decay, while non-due rounds do not.
    singleton.ranked.clear();
    singleton.mark_enqueued(&[]).unwrap();
    assert_eq!(singleton.usage[2].to_bits(), (2.0f32 * 0.7).to_bits());
}
impl AdaptivePolicy {
    fn incoming_keys_for_test(&self, swap: Swap) -> [MoeWeightDescriptor; 3] {
        let mut keys = self.template[swap.layer as usize];
        for key in &mut keys {
            key.expert = Some(swap.incoming);
        }
        keys
    }
}
