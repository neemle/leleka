//! The COMPONENT_KERNEL record of one `compare` cell, written as hand-made JSON in five consecutive sections.

#[allow(unused_imports)]
use super::*;

pub(crate) fn record_json(r: &RecordInput) -> String {
    let (gu, down) = type_names(r.case);
    [head(r, gu, down), toolchain(r), identity(r), timing_rows(r, gu, down), equality(r)].concat()
}

/// The names of the gate/up and the down format of a case ("?" for an id outside the KAB1 list).
fn type_names(c: &CaseEntry) -> (&'static str, &'static str) {
    (gate_up_row(c.gu).map_or("?", |x| x.4), down_row(c.down).map_or("?", |x| x.4))
}

/// Schema header, record id, timestamps, machine and the kernel description.
fn head(r: &RecordInput, gu: &str, down: &str) -> String {
    format!(
        "{{\n  \"schema_version\": \"1\",\n  \"level\": \"COMPONENT_KERNEL\",\n  \"record_id\": {rid},\n  \
        \"created_utc\": {created},\n  \"run_started_utc\": {started},\n  \"machine\": {{\"machine_role\": {role}, \
        \"cpu_model\": {cpu}, \"gpu_name\": \"none\", \"os\": {os}}},\n  \"kernel\": {kernel},\n",
        rid = jstr(&r.record_id),
        created = jstr(&r.created_utc),
        started = jstr(&r.run_started_utc),
        role = jstr(&r.machine_role),
        cpu = jstr(&r.cpu_model),
        os = jstr(&r.os),
        kernel = jstr(&format!(
            "routed-expert-gate-up-down {gu}+{down} rows={} (equality only; timing {NOT_MEASURED})",
            r.case.rows
        )),
    )
}

/// Our toolchain and the reference one.
fn toolchain(r: &RecordInput) -> String {
    let p = &r.verified.provenance;
    format!(
        "  \"toolchain\": {{\n    \"ours\": {{\"compiler\": {oc}, \"version\": {ov}, \"target_triple\": {ot}, \
        \"flags\": {of}}},\n    \"reference\": {{\"compiler\": {rc}, \"version\": {rv}, \"target_triple\": {rt}, \
        \"flags\": {rf}}}\n  }},\n",
        oc = jstr(&r.ours_compiler),
        ov = jstr(&r.ours_version),
        ot = jstr(&r.ours_triple),
        of = jstr(&r.ours_flags),
        rc = jstr(&p.compiler_id),
        rv = jstr(&p.compiler_version),
        rt = jstr(&p.target_triple),
        rf = jstr(&p.reference_flags),
    )
}

/// Case, hashes, tree, regime, pin and the upstream commit.
fn identity(r: &RecordInput) -> String {
    let (c, p) = (r.case, &r.verified.provenance);
    format!(
        "  \"case_id\": {cid},\n  \"input_sha256\": {insha},\n  \"kab1_manifest_sha256\": {msha},\n  \"tree\": \
        {{\"ours\": {tree}, \"reference\": {tree}}},\n  \"regime\": \"resident\",\n  \"pin\": {{\"logical_cpu\": \
        {pin}, \"sibling_idle\": {sib}}},\n  \"strata_upstream_commit\": {commit},\n",
        cid = jstr(&c.id),
        insha = jstr(&c.in_sha256),
        msha = jstr(&r.verified.manifest_sha256),
        tree = jstr(r.tree),
        pin = r.pin_cpu,
        sib = r.sibling_idle,
        commit = jstr(&p.engine_strata_pin),
    )
}

/// The placeholder clock calibration, the placeholder timing row and the placeholder A/A noise floor.
fn timing_rows(r: &RecordInput, gu: &str, down: &str) -> String {
    let tiny = format!("{:e}", f64::from_bits(1));
    format!(
        "  \"clock_calibration\": {{\"method\": {nm}, \"ghz_before\": {tiny}, \"ghz_after\": {tiny}, \
        \"max_drift_fraction\": 0, \"slices_total\": 1, \"slices_dropped\": 0}},\n  \"rows\": [\n    {{\"row_type\": \
        {rowtype}, \"unit\": \"ns\", \"rounds\": 1, \"ours\": {{\"median\": {tiny}, \"p05\": {tiny}, \"p95\": \
        {tiny}}}, \"reference\": {{\"median\": {tiny}, \"p05\": {tiny}, \"p95\": {tiny}}}}}\n  ],\n  \
        \"aa_noise_floor\": {{\"ours_vs_ours\": {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \
        \"reference_vs_reference\": {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \"floor_fraction\": 0}},\n",
        nm = jstr(NOT_MEASURED),
        rowtype = jstr(&format!("{gu}+{down} r{} {NOT_MEASURED}", r.case.rows)),
    )
}

/// The equality verdict, with the tolerance when the case declares one.
fn equality(r: &RecordInput) -> String {
    let c = r.case;
    let mode = if c.tolerance.is_some() { "tolerance" } else { "bitwise" };
    let tolerance = c.tolerance.as_ref().map_or(String::new(), |t| {
        format!(
            ",\n    \"tolerance\": {{\"value\": {:e}, \"basis\": {}, \"basis_written_utc\": {}}}",
            t.value,
            jstr(&format!("{} [metric: {TOLERANCE_METRIC}]", t.basis)),
            jstr(&t.basis_written_utc)
        )
    });
    format!(
        "  \"equality\": {{\n    \"mode\": \"{mode}\",\n    \"verdict\": \"{verdict}\",\n    \"compared_values\": \
        {compared},\n    \"mismatches\": {mism}{tolerance}\n  }}\n}}\n",
        verdict = if r.outcome.equal() { "EQUAL" } else { "NOT_EQUAL" },
        compared = r.outcome.compared,
        mism = r.outcome.mismatches,
    )
}
