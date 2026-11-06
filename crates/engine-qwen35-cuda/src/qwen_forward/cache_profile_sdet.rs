//! Sanitized pure metadata proof, without model/profile files or device owners.
use super::*;

const BASE_BYTES: usize = 24 + 24_576 * 4;

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut output = [0; 32];
    output.copy_from_slice(Sha256::digest(bytes).as_slice());
    output
}

// Independent translation of expert_cache.cpp read_expert_profile's valid
// decoding/order. The original intentionally ignores version and trailing table.
fn original_decode(bytes: &[u8]) -> Option<Vec<(u16, u16)>> {
    if bytes.len() < 24 || &bytes[..4] != b"STRP" {
        return None;
    }
    let mut header = [0u32; 5];
    for (i, field) in header.iter_mut().enumerate() {
        *field = u32::from_le_bytes(bytes[4 + i * 4..8 + i * 4].try_into().ok()?);
    }
    if header[1] != 48 || header[2] != 512 || header[4] > header[3] {
        return None;
    }
    let count = usize::try_from(header[4]).ok()?;
    let end = count.checked_mul(4)?.checked_add(24)?;
    let raw = bytes.get(24..end)?;
    let mut pairs = Vec::with_capacity(count);
    for pair in raw.as_chunks::<4>().0 {
        let layer = u16::from_le_bytes([pair[0], pair[1]]);
        let expert = u16::from_le_bytes([pair[2], pair[3]]);
        if layer >= 48 || expert >= 512 {
            return None;
        }
        pairs.push((layer, expert));
    }
    Some(pairs)
}

fn sanitized_profile(table: bool) -> Vec<u8> {
    let mut bytes = b"STRP".to_vec();
    for field in [1u32, 48, 512, 24_576, 24_576] {
        bytes.extend_from_slice(&field.to_le_bytes());
    }
    let mut inverse = vec![0i32; 24_576];
    // 97 is coprime with 48*512: a nontrivial full-domain permutation.
    for rank in 0usize..24_576 {
        let cell = (rank * 97 + 19) % 24_576;
        bytes.extend_from_slice(&((cell / 512) as u16).to_le_bytes());
        bytes.extend_from_slice(&((cell % 512) as u16).to_le_bytes());
        inverse[cell] = rank as i32;
    }
    if table {
        for rank in inverse {
            bytes.extend_from_slice(&rank.to_le_bytes());
        }
    }
    bytes
}

fn refused(bytes: &[u8], expected: Error) {
    let before = bytes.to_vec();
    assert!(matches!(RankedProfile::parse(bytes, digest(bytes)), Err(error) if error == expected));
    assert_eq!(bytes, before);
}

fn layer_charges() -> [[usize; 3]; 48] {
    // Literal encoded geometries, not a ModelBinding. Down includes its actual
    // closed native/MMQ shared-owner padding, exactly once (216 or108 bytes).
    let families = [
        [627_200, 627_200, 921_600 + 216],
        [524_800, 524_800, 460_800 + 108],
        [524_800, 524_800, 921_600 + 216],
        [627_200, 627_200, 460_800 + 108],
        [704_000, 704_000, 921_600 + 216],
        [704_000, 704_000, 460_800 + 108],
        [870_400, 870_400, 921_600 + 216],
    ];
    std::array::from_fn(|layer| families[layer % families.len()])
}

// Independent capacity ledger: reserve physical/typed work, then spill, then
// spend on each complete three-role expert in original file order.
fn expected_prefix(
    pairs: &[(u16, u16)],
    charges: &[[usize; 3]; 48],
    limits: ProfileLimits,
) -> (usize, usize, usize, usize) {
    let largest = charges
        .iter()
        .map(|roles| roles.iter().sum::<usize>())
        .max()
        .unwrap();
    let spill = largest + limits.window_spill;
    let work = spill + limits.working_reserve;
    let capacity = [
        limits.main_cap - spill,
        limits.device_budget - limits.allocated - work,
        limits.physical_free - work,
    ]
    .into_iter()
    .min()
    .unwrap();
    let mut available = capacity;
    let mut count = 0;
    for &(layer, _) in pairs {
        let triplet: usize = charges[usize::from(layer)].iter().sum();
        if triplet > available {
            break;
        }
        available -= triplet;
        count += 1;
    }
    (count, capacity - available, spill, largest)
}

fn compare_plan(
    profile: &RankedProfile,
    charges: &[[usize; 3]; 48],
    limits: ProfileLimits,
) -> PrefixPlan {
    // Original-order ledger is established BEFORE the candidate plan.
    let expected = expected_prefix(profile.ordered_pairs(), charges, limits);
    let plan = PrefixPlan::new(profile, charges, limits).unwrap();
    assert_eq!(
        (
            plan.prefix,
            plan.charged_bytes,
            plan.spill_reserve,
            plan.largest_triplet
        ),
        expected
    );
    assert_eq!(
        plan.selected.iter().filter(|selected| **selected).count(),
        expected.0
    );
    for (rank, &(layer, expert)) in profile.ordered_pairs().iter().enumerate() {
        for role in 0..3 {
            assert_eq!(
                plan.contains(u32::from(layer), Some(u32::from(expert)), role),
                rank < expected.0
            );
        }
    }
    assert!(!plan.contains(48, Some(0), 0));
    assert!(!plan.contains(0, Some(512), 0));
    assert!(!plan.contains(0, None, 0));
    assert!(!plan.contains(0, Some(0), 3));
    assert!(profile.metadata_bytes() + plan.metadata_bytes() < HOST_CAP);
    assert_eq!(
        profile.metadata_bytes(),
        profile.pairs.capacity() * std::mem::size_of::<(u16, u16)>()
            + std::mem::size_of::<RankedProfile>()
    );
    assert_eq!(
        plan.metadata_bytes(),
        plan.selected.capacity() * std::mem::size_of::<bool>() + std::mem::size_of::<PrefixPlan>()
    );
    plan
}

#[test]
fn original_decoder_first_ranked_profile_prefix_spill_and_atomic_refusals() {
    let full = sanitized_profile(true);
    let simple = sanitized_profile(false);
    assert_eq!(full.len(), 196_632);
    assert_eq!(simple.len(), 98_328);
    // Every valid original decoded pair, including the last rank, is compared.
    let original_full = original_decode(&full).unwrap();
    let original_simple = original_decode(&simple).unwrap();
    assert_eq!(original_full, original_simple);
    let profile = RankedProfile::parse(&full, digest(&full)).unwrap();
    let pair_only = RankedProfile::parse(&simple, digest(&simple)).unwrap();
    assert_eq!(profile.ordered_pairs(), original_full);
    assert_eq!(pair_only.ordered_pairs(), original_simple);
    assert_eq!(profile.ordered_pairs().len(), 24_576);
    assert!(RankedProfile::parse(&full, [0; 32]).is_err());

    for length in [
        0usize,
        4,
        23,
        BASE_BYTES - 1,
        BASE_BYTES + 1,
        full.len() - 1,
    ] {
        refused(&full[..length], Error::IdentityMismatch);
    }
    let mut extra = full.clone();
    extra.push(0);
    refused(&extra, Error::IdentityMismatch);
    for field in 0..6 {
        let mut bad = full.clone();
        if field == 0 {
            bad[0] = b'X';
        } else {
            bad[field * 4..field * 4 + 4].copy_from_slice(&0u32.to_le_bytes());
        }
        refused(&bad, Error::IdentityMismatch);
    }
    let mut duplicate = simple.clone();
    duplicate[BASE_BYTES - 4..].copy_from_slice(&simple[24..28]);
    assert!(original_decode(&duplicate).is_some()); // Original decoder is weaker.
    refused(&duplicate, Error::IdentityMismatch);
    for (offset, bound) in [(BASE_BYTES - 4, 48u16), (BASE_BYTES - 2, 512u16)] {
        let mut bad = simple.clone();
        bad[offset..offset + 2].copy_from_slice(&bound.to_le_bytes());
        refused(&bad, Error::InvalidDimension);
    }
    let (last_layer, last_expert) = original_full[24_575];
    let table_cell = BASE_BYTES + (usize::from(last_layer) * 512 + usize::from(last_expert)) * 4;
    for incorrect in [-1i32, 0, 24_576, i32::MAX] {
        let mut bad = full.clone();
        bad[table_cell..table_cell + 4].copy_from_slice(&incorrect.to_le_bytes());
        assert_eq!(original_decode(&bad).unwrap(), original_full);
        refused(&bad, Error::IdentityMismatch);
    }
    let mut bad = full.clone();
    let penultimate = full[BASE_BYTES - 8..BASE_BYTES - 4].to_vec();
    let last = full[BASE_BYTES - 4..BASE_BYTES].to_vec();
    bad[BASE_BYTES - 8..BASE_BYTES - 4].copy_from_slice(&last);
    bad[BASE_BYTES - 4..BASE_BYTES].copy_from_slice(&penultimate);
    refused(&bad, Error::IdentityMismatch); // Unique pairs, inconsistent table.

    let charges = layer_charges();
    let gib = 1024usize * 1024 * 1024;
    let reserve = 128 * 1024 * 1024;
    let window = 10_683_648;
    let limits = ProfileLimits {
        main_cap: 24 * gib,
        allocated: 5 * gib,
        device_budget: 28 * gib,
        physical_free: 24 * gib,
        working_reserve: reserve,
        window_spill: window,
    };
    let accepted = compare_plan(&profile, &charges, limits);
    assert!(accepted.prefix > 1 && accepted.prefix < 24_576);
    assert_eq!(accepted.spill_reserve, window + 2_662_616);
    let first_layer = usize::from(original_full[0].0);
    let first: usize = charges[first_layer].iter().sum();
    let spill = accepted.spill_reserve;
    let work = spill + reserve;
    let tiny = ProfileLimits {
        main_cap: first + spill,
        allocated: 12345,
        device_budget: 12345 + first + work,
        physical_free: first + work,
        working_reserve: reserve,
        window_spill: window,
    };
    assert_eq!(compare_plan(&profile, &charges, tiny).prefix, 1);
    // Independently activate each ceiling at the same exact complete boundary.
    for field in 0..3 {
        let mut one = limits;
        match field {
            0 => one.main_cap = first + spill,
            1 => one.device_budget = one.allocated + first + work,
            _ => one.physical_free = first + work,
        }
        assert_eq!(compare_plan(&profile, &charges, one).prefix, 1);
    }
    let snapshot = (
        profile.pairs.clone(),
        accepted.selected.clone(),
        accepted.prefix,
        accepted.charged_bytes,
    );
    let mut rejects = Vec::new();
    for field in 0..3 {
        let mut no = tiny;
        match field {
            0 => no.main_cap -= 1,
            1 => no.device_budget -= 1,
            _ => no.physical_free -= 1,
        }
        rejects.push((charges, no, Error::InputAllocation));
    }
    let mut no = limits;
    no.allocated = no.device_budget + 1;
    rejects.push((charges, no, Error::InputAllocation));
    let mut no = limits;
    no.main_cap = spill - 1;
    rejects.push((charges, no, Error::InputAllocation));
    let mut no = limits;
    no.physical_free = work - 1;
    rejects.push((charges, no, Error::InputAllocation));
    let mut bad_charges = charges;
    bad_charges[47][2] = 0;
    rejects.push((bad_charges, limits, Error::InvalidDimension));
    bad_charges[47] = [usize::MAX, 1, 1];
    rejects.push((bad_charges, limits, Error::Overflow));
    let mut no = limits;
    no.window_spill = usize::MAX;
    rejects.push((charges, no, Error::Overflow));
    let mut no = limits;
    no.working_reserve = usize::MAX;
    rejects.push((charges, no, Error::Overflow));
    for (bad_charges, bad_limits, expected) in rejects {
        assert!(
            matches!(PrefixPlan::new(&profile,&bad_charges,bad_limits),Err(error) if error == expected)
        );
        assert_eq!(
            (
                profile.pairs.clone(),
                accepted.selected.clone(),
                accepted.prefix,
                accepted.charged_bytes
            ),
            snapshot
        );
    }
    let all_limits = ProfileLimits {
        main_cap: 64 * gib,
        allocated: 0,
        device_budget: 64 * gib,
        physical_free: 64 * gib,
        working_reserve: reserve,
        window_spill: window,
    };
    assert_eq!(compare_plan(&profile, &charges, all_limits).prefix, 24_576);
    assert_eq!(pair_only.ordered_pairs(), profile.ordered_pairs());
    println!(
        "RANKED_PROFILE_METADATA original_pairs=24576 optional_inverse_table=true full_domain_roles=73728 reserve_bytes={reserve} window_spill_bytes={window} no_model_or_device=true"
    );
}
