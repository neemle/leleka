//! Moved out of the parent module by STRA-338: fn run_regime, fn f32_bits_sha.

#[allow(unused_imports)]
use super::*;

pub(super) fn run_regime(t: &mut Timed, spec: &RegimeSpec) -> Result<RegimeRun, String> {
    let next = warm_up(t, spec)?;
    let sampled = sample_slices(t, spec, next)?;
    let json = regime_json(spec, &sampled);
    Ok(RegimeRun {
        json,
        kept: sampled.kept.len(),
        ok: !sampled.kept.is_empty() && sampled.migrated.is_none_or(|m| m == 0),
    })
}

/// The slices of one regime: kept and dropped with their index, and (Linux) how many left the pinned CPU.
struct Sampled {
    kept: Numbered,
    dropped: Numbered,
    migrated: Option<usize>,
}

/// Warm-up (not recorded): tables and buffers, and for STREAMED one full pass over the copies so every page is
/// resident. Returns the index of the next copy to call.
fn warm_up(t: &mut Timed, spec: &RegimeSpec) -> Result<usize, String> {
    let mut next = 0usize;
    for _ in 0..3 {
        t.call(spec.copies[next % spec.copies.len()])?;
        next += 1;
    }
    if spec.copies.len() > 1 {
        for _ in 0..spec.copies.len() {
            t.call(spec.copies[next % spec.copies.len()])?;
            next += 1;
        }
    }
    Ok(next)
}

fn sample_slices(t: &mut Timed, spec: &RegimeSpec, mut next: usize) -> Result<Sampled, String> {
    let (mut kept, mut dropped): (Numbered, Numbered) = (Vec::new(), Vec::new());
    let mut migrated: Option<usize> = cfg!(target_os = "linux").then_some(0);
    for i in 0..spec.slices {
        let before = current_cpu();
        let s = time_slice(t, &spec.copies, spec.slice_ms, &mut next)?;
        if let Some(m) = migrated.as_mut()
            && left_pin(before, spec.pin)
        {
            *m += 1;
        }
        if s.moved { dropped.push((i, s)) } else { kept.push((i, s)) }
    }
    Ok(Sampled { kept, dropped, migrated })
}

/// The slice started off the pinned CPU or ended off it.
fn left_pin(before: Option<usize>, pin: usize) -> bool {
    before != Some(pin) || current_cpu() != Some(pin)
}

fn regime_json(spec: &RegimeSpec, s: &Sampled) -> String {
    let ns: Vec<f64> = s.kept.iter().map(|k| k.1.ns_per_call).collect();
    let cyc: Vec<f64> = s.kept.iter().map(|k| k.1.cycles_per_call).collect();
    let mut json = regime_json_set(spec);
    json += &format!(
        "\"slice_ms\": {}, \"slices_requested\": {}, \"slices_kept\": {}, \"dropped_count\": {}, \
         \"selfcheck_bitwise_equal_first_call\": {}, \"migrated_slices\": {}, \"median_ns_per_call\": {}, \
         \"median_cycles_per_call\": {},\n      \"slices\": [\n        {}],\n      \"dropped\": [\n        {}]}}",
        jnum(spec.slice_ms, 1),
        spec.slices,
        s.kept.len(),
        s.dropped.len(),
        spec.selfcheck,
        s.migrated.map_or("null".to_owned(), |m| m.to_string()),
        median_json(&ns, 3),
        median_json(&cyc, 1),
        slice_list_json(&s.kept),
        slice_list_json(&s.dropped)
    );
    json
}

/// The members of the regime JSON that describe the set of copies and the last-level cache.
fn regime_json_set(spec: &RegimeSpec) -> String {
    format!(
        "{{\"regime\": {}, \"copies_k\": {}, \"expert_bytes\": {}, \"copy_stride_bytes\": {}, \"working_set_bytes\": \
        {}, \
         \"llc_level\": {}, \"llc_bytes\": {}, \"llc_source\": {}, \"working_set_over_llc\": {}, ",
        jstr(spec.label),
        spec.copies.len(),
        spec.expert_bytes,
        spec.stride,
        spec.expert_bytes * spec.copies.len(),
        spec.llc.level,
        spec.llc.bytes,
        jstr(&spec.llc.source),
        spec.copies.len() > 1
    )
}

fn median_json(v: &[f64], decimals: usize) -> String {
    if v.is_empty() { "null".to_owned() } else { jnum(median_of(v), decimals) }
}

fn slice_list_json(v: &[(usize, Slice)]) -> String {
    v.iter().map(|(i, s)| slice_json(s, *i)).collect::<Vec<_>>().join(",\n        ")
}

pub(super) fn f32_bits_sha(values: &[f32]) -> String {
    let mut b = Vec::with_capacity(values.len() * 4);
    for v in values {
        b.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha_hex(&b)
}
