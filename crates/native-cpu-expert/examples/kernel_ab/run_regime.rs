//! Functions: `warm_up`, `regime_head`, `regime_json`, `run_regime` and 1 more.
//! Split out of `kernel_ab` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

/// The warm-up (not recorded): tables and buffers, and for STREAMED one full pass over the copies so every page is
/// resident.
fn warm_up(t: &mut Timed, spec: &RegimeSpec, next: &mut usize) -> Result<(), String> {
    for _ in 0..3 {
        t.call(spec.copies[*next % spec.copies.len()])?;
        *next += 1;
    }
    if spec.copies.len() > 1 {
        for _ in 0..spec.copies.len() {
            t.call(spec.copies[*next % spec.copies.len()])?;
            *next += 1;
        }
    }
    Ok(())
}

/// The statistics object of a regime up to its medians (no trailing comma).
fn regime_head(spec: &RegimeSpec, counts: (usize, usize), migrated: Option<usize>, meds: (String, String)) -> String {
    format!(
        "{{\"regime\": {}, \"copies_k\": {}, \"expert_bytes\": {}, \"copy_stride_bytes\": {}, \"working_set_bytes\": \
        {}, \"llc_level\": {}, \"llc_bytes\": {}, \"llc_source\": {}, \"working_set_over_llc\": {}, \"slice_ms\": {}, \
        \"slices_requested\": {}, \"slices_kept\": {}, \"dropped_count\": {}, \"selfcheck_bitwise_equal_first_call\": \
        {}, \"migrated_slices\": {}, \"median_ns_per_call\": {}, \"median_cycles_per_call\": {}",
        jstr(spec.label),
        spec.copies.len(),
        spec.expert_bytes,
        spec.stride,
        spec.expert_bytes * spec.copies.len(),
        spec.llc.level,
        spec.llc.bytes,
        jstr(&spec.llc.source),
        spec.copies.len() > 1,
        jnum(spec.slice_ms, 1),
        spec.slices,
        counts.0,
        counts.1,
        spec.selfcheck,
        migrated.map_or("null".to_owned(), |m| m.to_string()),
        meds.0,
        meds.1
    )
}

/// The JSON of a regime: the statistics and the kept and the dropped slices.
fn regime_json(
    spec: &RegimeSpec,
    kept: &[(usize, Slice)],
    dropped: &[(usize, Slice)],
    migrated: Option<usize>,
) -> String {
    let ns: Vec<f64> = kept.iter().map(|k| k.1.ns_per_call).collect();
    let cyc: Vec<f64> = kept.iter().map(|k| k.1.cycles_per_call).collect();
    let med = |v: &[f64], d: usize| if v.is_empty() { "null".to_owned() } else { jnum(median_of(v), d) };
    let list = |v: &[(usize, Slice)]| v.iter().map(|(i, s)| slice_json(s, *i)).collect::<Vec<_>>().join(",\n        ");
    let head = regime_head(spec, (kept.len(), dropped.len()), migrated, (med(&ns, 3), med(&cyc, 1)));
    format!(
        "{head},\n      \"slices\": [\n        {}],\n      \"dropped\": [\n        {}]}}",
        list(kept),
        list(dropped)
    )
}

pub(super) fn run_regime(t: &mut Timed, spec: &RegimeSpec) -> Result<RegimeRun, String> {
    let mut next = 0usize;
    warm_up(t, spec, &mut next)?;
    let (mut kept, mut dropped): (Numbered, Numbered) = (Vec::new(), Vec::new());
    let mut migrated: Option<usize> = cfg!(target_os = "linux").then_some(0);
    for i in 0..spec.slices {
        let before = current_cpu();
        let s = time_slice(t, &spec.copies, spec.slice_ms, &mut next)?;
        if let Some(m) = migrated.as_mut()
            && (before != Some(spec.pin) || current_cpu() != Some(spec.pin))
        {
            *m += 1;
        }
        if s.moved { dropped.push((i, s)) } else { kept.push((i, s)) }
    }
    let json = regime_json(spec, &kept, &dropped, migrated);
    Ok(RegimeRun { json, kept: kept.len(), ok: !kept.is_empty() && migrated.is_none_or(|m| m == 0) })
}

pub(super) fn f32_bits_sha(values: &[f32]) -> String {
    let mut b = Vec::with_capacity(values.len() * 4);
    for v in values {
        b.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha_hex(&b)
}
