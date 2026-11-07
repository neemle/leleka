//! Moved out of the parent module by STRA-338: fn read_case_in, fn read_out, fn read_manifest, fn verify_dir, impl
//! Outcome, fn compare_bits ....

#[allow(unused_imports)]
use super::*;

/// Reads one case input: length against the manifest and the limit, header decision, THEN the buffer, then sha256, FP16
/// headers and
/// finite activations. Any failure names the file.
pub(super) fn read_case_in(dir: &Path, c: &CaseEntry) -> Result<CaseIn, Refusal> {
    let name = c.in_name.as_str();
    let r = |reason: String| Refusal::new(name, reason);
    let mut f = File::open(dir.join(name)).map_err(|e| r(format!("cannot open: {e}")))?;
    let len = f.metadata().map_err(|e| r(format!("cannot stat: {e}")))?.len();
    if len != c.in_bytes {
        return Err(r(format!("length {len} differs from the manifest's {}", c.in_bytes)));
    }
    if len > MAX_FILE_BYTES || len < IN_HEADER as u64 {
        return Err(r(format!("length {len} outside {IN_HEADER}..={MAX_FILE_BYTES}")));
    }
    let mut hdr = [0u8; IN_HEADER];
    f.read_exact(&mut hdr).map_err(|e| r(format!("cannot read the header: {e}")))?;
    let header = validate_in_header(&hdr, len).map_err(r)?;
    if header.gu != c.gu || header.down != c.down || header.rows != c.rows {
        return Err(r("the header's types / rows differ from the manifest case".to_owned()));
    }
    let mut blob = take_buffer(len as usize).map_err(r)?;
    blob[..IN_HEADER].copy_from_slice(&hdr);
    f.read_exact(&mut blob[IN_HEADER..]).map_err(|e| r(format!("cannot read the body: {e}")))?;
    if sha_hex(&blob) != c.in_sha256 {
        return Err(r("sha256 differs from the manifest".to_owned()));
    }
    let case = CaseIn { header, blob };
    let (gb, db) = (gate_up_row(header.gu).map_or(1, |x| x.3), down_row(header.down).map_or(1, |x| x.3));
    for (role, bytes, block) in [("gate", case.gate(), gb), ("up", case.up(), gb), ("down", case.down(), db)] {
        if let Some(at) = fp16_finite(bytes, block) {
            return Err(r(format!("non-finite FP16 block header in {role} at byte {at}")));
        }
    }
    if words_le(&case.blob[header.input_at()..]).into_iter().any(|w| !f32::from_bits(w).is_finite()) {
        return Err(r("non-finite activation".to_owned()));
    }
    Ok(case)
}

/// Reads an `.out` file as f32 bit patterns. `expect` is the manifest's (sha256, bytes) for a C++ file; ours has none.
pub(super) fn read_out(
    path: &Path,
    name: &str,
    rows: usize,
    tree: &str,
    expect: Option<(&str, u64)>,
) -> Result<Vec<u32>, Refusal> {
    let r = |reason: String| Refusal::new(name, reason);
    let mut f = File::open(path).map_err(|e| r(format!("cannot open: {e}")))?;
    let len = f.metadata().map_err(|e| r(format!("cannot stat: {e}")))?.len();
    if let Some((_, bytes)) = expect
        && len != bytes
    {
        return Err(r(format!("length {len} differs from the manifest's {bytes}")));
    }
    if len > MAX_FILE_BYTES || len < OUT_HEADER as u64 {
        return Err(r(format!("length {len} outside {OUT_HEADER}..={MAX_FILE_BYTES}")));
    }
    let mut hdr = [0u8; OUT_HEADER];
    f.read_exact(&mut hdr).map_err(|e| r(format!("cannot read the header: {e}")))?;
    validate_out_header(&hdr, len, rows, tree).map_err(r)?;
    let mut blob = take_buffer(len as usize).map_err(r)?;
    blob[..OUT_HEADER].copy_from_slice(&hdr);
    f.read_exact(&mut blob[OUT_HEADER..]).map_err(|e| r(format!("cannot read the body: {e}")))?;
    if let Some((sha, _)) = expect
        && sha_hex(&blob) != sha
    {
        return Err(r("sha256 differs from the manifest".to_owned()));
    }
    let bits = words_le(&blob[OUT_HEADER..]);
    if bits.iter().any(|b| !f32::from_bits(*b).is_finite()) {
        return Err(r("non-finite value".to_owned()));
    }
    Ok(bits)
}

/// Reads and parses `manifest.json` (size cap first). Returns its bytes (the caller hashes them), the provenance, the
/// cases and the flat
/// files table. A missing manifest is the `incomplete` refusal.
pub(super) fn read_manifest(dir: &Path) -> Result<(Vec<u8>, Provenance, Vec<CaseEntry>, FileTable), Refusal> {
    let mpath = dir.join("manifest.json");
    let mname = "manifest.json";
    if !mpath.is_file() {
        let mut r = Refusal::new(mname, "no manifest.json (the writer publishes it last)");
        r.incomplete = true;
        return Err(r);
    }
    let r = |reason: String| Refusal::new(mname, reason);
    let mut f = File::open(&mpath).map_err(|e| r(format!("cannot open: {e}")))?;
    let mlen = f.metadata().map_err(|e| r(format!("cannot stat: {e}")))?.len();
    if mlen > MAX_MANIFEST_BYTES {
        return Err(r(format!("length {mlen} above the limit {MAX_MANIFEST_BYTES}")));
    }
    let mut mbytes = take_buffer(mlen as usize).map_err(r)?;
    f.read_exact(&mut mbytes).map_err(|e| r(format!("cannot read: {e}")))?;
    let manifest = parse_json(&mbytes).map_err(r)?;
    let (provenance, cases, files) = parse_manifest(&manifest).map_err(r)?;
    Ok((mbytes, provenance, cases, files))
}

/// The reader rule. Everything in the directory is checked before anything is used; any problem refuses the whole
/// directory.
pub(super) fn verify_dir(dir: &Path) -> Result<Verified, Refusal> {
    let mname = "manifest.json";
    let r = |reason: String| Refusal::new(mname, reason);
    let (mbytes, provenance, cases, files) = read_manifest(dir)?;
    // the flat files table and the case entries must describe exactly the same files
    let mut expected: Vec<(&str, &str, u64)> = cases.iter().flat_map(case_files).collect();
    expected.sort_unstable();
    let mut table: Vec<(&str, &str, u64)> = files.iter().map(|(n, s, b)| (n.as_str(), s.as_str(), *b)).collect();
    table.sort_unstable();
    if expected != table {
        return Err(r("the flat files table and the case entries disagree".to_owned()));
    }
    let names: BTreeSet<&str> = expected.iter().map(|e| e.0).collect();
    let listing = fs::read_dir(dir).map_err(|e| r(format!("cannot list the directory: {e}")))?;
    for entry in listing {
        let entry = entry.map_err(|e| r(format!("cannot list the directory: {e}")))?;
        let n = entry.file_name().to_string_lossy().into_owned();
        if n != mname && !names.contains(n.as_str()) {
            return Err(Refusal::new(&n, "file is not in the manifest"));
        }
    }
    let file_count = names.len() + 1;
    for c in &cases {
        read_case_in(dir, c)?;
        for o in &c.outs {
            read_out(&dir.join(&o.name), &o.name, c.rows, o.tree, Some((&o.sha256, o.bytes)))?;
        }
    }
    Ok(Verified { dir: dir.to_owned(), manifest_sha256: sha_hex(&mbytes), provenance, cases, file_count })
}
impl Outcome {
    pub(super) fn equal(&self) -> bool {
        self.mismatches == 0
    }
}

/// Bitwise on the f32 bit patterns (so -0 and +0 differ) when `tol` is None; otherwise `|ours - ref| <= value *
/// max|ref|` per value
/// (the one metric the reader knows, `TOLERANCE_METRIC`).
pub(super) fn compare_bits(ours: &[u32], reference: &[u32], tol: Option<&Tolerance>) -> Outcome {
    let scale = reference.iter().map(|b| f64::from(f32::from_bits(*b)).abs()).fold(0.0, f64::max);
    let mut o = Outcome {
        compared: reference.len(),
        mismatches: 0,
        differing_bits: 0,
        max_abs_error: 0.0,
        first_mismatch: None,
    };
    for (i, (a, b)) in ours.iter().zip(reference).enumerate() {
        let err = (f64::from(f32::from_bits(*a)) - f64::from(f32::from_bits(*b))).abs();
        if a != b {
            o.differing_bits += 1;
        }
        if err.is_finite() {
            o.max_abs_error = o.max_abs_error.max(err);
        }
        let bad = match tol {
            None => a != b,
            Some(t) => err.partial_cmp(&(t.value * scale)).is_none_or(|o| o == std::cmp::Ordering::Greater),
        };
        if bad {
            o.mismatches += 1;
            o.first_mismatch.get_or_insert((i, *a, *b));
        }
    }
    if ours.len() != reference.len() {
        o.mismatches += ours.len().abs_diff(reference.len());
    }
    o
}

// ------------------------------------------------------------------------------------------------ record (hand-written
// JSON)

pub(super) fn jstr(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

pub(super) fn record_json(r: &RecordInput) -> String {
    let p = &r.verified.provenance;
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
    let tiny = format!("{:e}", f64::from_bits(1));
    let (gu, down) = (gate_up_row(c.gu).map_or("?", |x| x.4), down_row(c.down).map_or("?", |x| x.4));
    format!(
        "{{\n  \"schema_version\": \"1\",\n  \"level\": \"COMPONENT_KERNEL\",\n  \"record_id\": {rid},\n  \
        \"created_utc\": {created},\n  \"run_started_utc\": {started},\n  \"machine\": {{\"machine_role\": {role}, \
        \"cpu_model\": {cpu}, \"gpu_name\": \"none\", \"os\": {os}}},\n  \"kernel\": {kernel},\n  \"toolchain\": \
        {{\n    \"ours\": {{\"compiler\": {oc}, \"version\": {ov}, \"target_triple\": {ot}, \"flags\": {of}}},\n    \
        \"reference\": {{\"compiler\": {rc}, \"version\": {rv}, \"target_triple\": {rt}, \"flags\": {rf}}}\n  }},\n  \
        \"case_id\": {cid},\n  \"input_sha256\": {insha},\n  \"kab1_manifest_sha256\": {msha},\n  \"tree\": \
        {{\"ours\": {tree}, \"reference\": {tree}}},\n  \"regime\": \"resident\",\n  \"pin\": {{\"logical_cpu\": \
        {pin}, \"sibling_idle\": {sib}}},\n  \"strata_upstream_commit\": {commit},\n  \"clock_calibration\": \
        {{\"method\": {nm}, \"ghz_before\": {tiny}, \"ghz_after\": {tiny}, \"max_drift_fraction\": 0, \
        \"slices_total\": 1, \"slices_dropped\": 0}},\n  \"rows\": [\n    {{\"row_type\": {rowtype}, \"unit\": \"ns\", \
        \"rounds\": 1, \"ours\": {{\"median\": {tiny}, \"p05\": {tiny}, \"p95\": {tiny}}}, \"reference\": \
        {{\"median\": {tiny}, \"p05\": {tiny}, \"p95\": {tiny}}}}}\n  ],\n  \"aa_noise_floor\": {{\"ours_vs_ours\": \
        {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \"reference_vs_reference\": {{\"n\": 1, \"ci95_low\": 0, \
        \"ci95_high\": 0}}, \"floor_fraction\": 0}},\n  \"equality\": {{\n    \"mode\": \"{mode}\",\n    \"verdict\": \
        \"{verdict}\",\n    \"compared_values\": {compared},\n    \"mismatches\": {mism}{tolerance}\n  }}\n}}\n",
        rid = jstr(&r.record_id),
        created = jstr(&r.created_utc),
        started = jstr(&r.run_started_utc),
        role = jstr(&r.machine_role),
        cpu = jstr(&r.cpu_model),
        os = jstr(&r.os),
        kernel = jstr(&format!(
            "routed-expert-gate-up-down {gu}+{down} rows={} (equality only; timing {NOT_MEASURED})",
            c.rows
        )),
        oc = jstr(&r.ours_compiler),
        ov = jstr(&r.ours_version),
        ot = jstr(&r.ours_triple),
        of = jstr(&r.ours_flags),
        rc = jstr(&p.compiler_id),
        rv = jstr(&p.compiler_version),
        rt = jstr(&p.target_triple),
        rf = jstr(&p.reference_flags),
        cid = jstr(&c.id),
        insha = jstr(&c.in_sha256),
        msha = jstr(&r.verified.manifest_sha256),
        tree = jstr(r.tree),
        pin = r.pin_cpu,
        sib = r.sibling_idle,
        commit = jstr(&p.engine_strata_pin),
        nm = jstr(NOT_MEASURED),
        rowtype = jstr(&format!("{gu}+{down} r{} {NOT_MEASURED}", c.rows)),
        verdict = if r.outcome.equal() { "EQUAL" } else { "NOT_EQUAL" },
        compared = r.outcome.compared,
        mism = r.outcome.mismatches,
    )
}
