//! Moved out of the parent module by STRA-338: fn read_case_in, fn read_out, fn read_manifest, fn verify_dir, impl
//! Outcome, fn compare_bits ....

#[allow(unused_imports)]
use super::*;

/// Opens `path` and returns the file with its length; `name` is what a refusal calls the file.
fn open_measured(path: &Path, name: &str) -> Result<(File, u64), Refusal> {
    let f = File::open(path).map_err(|e| Refusal::new(name, format!("cannot open: {e}")))?;
    let len = f.metadata().map_err(|e| Refusal::new(name, format!("cannot stat: {e}")))?.len();
    Ok((f, len))
}

/// The length is at most the limit and holds at least the header.
fn require_length_in_range(name: &str, len: u64, header: usize) -> Result<(), Refusal> {
    if len > MAX_FILE_BYTES || len < header as u64 {
        return Err(Refusal::new(name, format!("length {len} outside {header}..={MAX_FILE_BYTES}")));
    }
    Ok(())
}

fn read_header<const N: usize>(f: &mut File, name: &str) -> Result<[u8; N], Refusal> {
    let mut hdr = [0u8; N];
    f.read_exact(&mut hdr).map_err(|e| Refusal::new(name, format!("cannot read the header: {e}")))?;
    Ok(hdr)
}

/// The whole file in one buffer whose first bytes are the header that was already read.
fn read_whole(f: &mut File, name: &str, len: u64, hdr: &[u8]) -> Result<Vec<u8>, Refusal> {
    let mut blob = take_buffer(len as usize).map_err(|reason| Refusal::new(name, reason))?;
    blob[..hdr.len()].copy_from_slice(hdr);
    f.read_exact(&mut blob[hdr.len()..]).map_err(|e| Refusal::new(name, format!("cannot read the body: {e}")))?;
    Ok(blob)
}

/// Reads one case input: length against the manifest and the limit, header decision, THEN the buffer, then sha256, FP16
/// headers and finite activations. Any failure names the file.
pub(super) fn read_case_in(dir: &Path, c: &CaseEntry) -> Result<CaseIn, Refusal> {
    let name = c.in_name.as_str();
    let (mut f, len) = open_measured(&dir.join(name), name)?;
    require_manifest_length(name, len, c.in_bytes)?;
    require_length_in_range(name, len, IN_HEADER)?;
    let hdr = read_header::<IN_HEADER>(&mut f, name)?;
    let header = validate_in_header(&hdr, len).map_err(|reason| Refusal::new(name, reason))?;
    require_header_matches(name, &header, c)?;
    let blob = read_whole(&mut f, name, len, &hdr)?;
    require_sha(name, &blob, &c.in_sha256)?;
    let case = CaseIn { header, blob };
    require_finite_input(name, &case)?;
    Ok(case)
}

fn require_manifest_length(name: &str, len: u64, manifest_bytes: u64) -> Result<(), Refusal> {
    if len != manifest_bytes {
        return Err(Refusal::new(name, format!("length {len} differs from the manifest's {manifest_bytes}")));
    }
    Ok(())
}

/// The length is the manifest's, when the manifest has an entry for the file.
fn require_expected_length(name: &str, len: u64, expect: Option<(&str, u64)>) -> Result<(), Refusal> {
    match expect {
        Some((_, bytes)) => require_manifest_length(name, len, bytes),
        None => Ok(()),
    }
}

/// The hash is the manifest's, when the manifest has an entry for the file.
fn require_expected_sha(name: &str, blob: &[u8], expect: Option<(&str, u64)>) -> Result<(), Refusal> {
    match expect {
        Some((sha, _)) => require_sha(name, blob, sha),
        None => Ok(()),
    }
}

fn require_header_matches(name: &str, header: &InHeader, c: &CaseEntry) -> Result<(), Refusal> {
    if header.gu != c.gu || header.down != c.down || header.rows != c.rows {
        return Err(Refusal::new(name, "the header's types / rows differ from the manifest case"));
    }
    Ok(())
}

fn require_sha(name: &str, blob: &[u8], want: &str) -> Result<(), Refusal> {
    if sha_hex(blob) != want {
        return Err(Refusal::new(name, "sha256 differs from the manifest"));
    }
    Ok(())
}

/// Every FP16 block header of the weights and every activation of the case is finite.
fn require_finite_input(name: &str, case: &CaseIn) -> Result<(), Refusal> {
    let header = case.header;
    let (gb, db) = (gate_up_row(header.gu).map_or(1, |x| x.3), down_row(header.down).map_or(1, |x| x.3));
    for (role, bytes, block) in [("gate", case.gate(), gb), ("up", case.up(), gb), ("down", case.down(), db)] {
        if let Some(at) = fp16_finite(bytes, block) {
            return Err(Refusal::new(name, format!("non-finite FP16 block header in {role} at byte {at}")));
        }
    }
    if words_le(&case.blob[header.input_at()..]).into_iter().any(|w| !f32::from_bits(w).is_finite()) {
        return Err(Refusal::new(name, "non-finite activation"));
    }
    Ok(())
}

/// Reads an `.out` file as f32 bit patterns. `expect` is the manifest's (sha256, bytes) for a C++ file; ours has none.
pub(super) fn read_out(
    path: &Path,
    name: &str,
    rows: usize,
    tree: &str,
    expect: Option<(&str, u64)>,
) -> Result<Vec<u32>, Refusal> {
    let (mut f, len) = open_measured(path, name)?;
    require_expected_length(name, len, expect)?;
    require_length_in_range(name, len, OUT_HEADER)?;
    let hdr = read_header::<OUT_HEADER>(&mut f, name)?;
    validate_out_header(&hdr, len, rows, tree).map_err(|reason| Refusal::new(name, reason))?;
    let blob = read_whole(&mut f, name, len, &hdr)?;
    require_expected_sha(name, &blob, expect)?;
    let bits = words_le(&blob[OUT_HEADER..]);
    if bits.iter().any(|b| !f32::from_bits(*b).is_finite()) {
        return Err(Refusal::new(name, "non-finite value"));
    }
    Ok(bits)
}

const MANIFEST_NAME: &str = "manifest.json";

/// Reads and parses `manifest.json` (size cap first). Returns its bytes (the caller hashes them), the provenance, the
/// cases and the flat files table. A missing manifest is the `incomplete` refusal.
pub(super) fn read_manifest(dir: &Path) -> Result<(Vec<u8>, Provenance, Vec<CaseEntry>, FileTable), Refusal> {
    let mpath = dir.join("manifest.json");
    let mname = MANIFEST_NAME;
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
    let (mbytes, provenance, cases, files) = read_manifest(dir)?;
    let names = require_files_agree(&cases, &files)?;
    require_listing_known(dir, &names)?;
    let file_count = names.len() + 1;
    for c in &cases {
        read_case_in(dir, c)?;
        for o in &c.outs {
            read_out(&dir.join(&o.name), &o.name, c.rows, o.tree, Some((&o.sha256, o.bytes)))?;
        }
    }
    Ok(Verified { dir: dir.to_owned(), manifest_sha256: sha_hex(&mbytes), provenance, cases, file_count })
}

/// The flat files table and the case entries must describe exactly the same files; returns their names.
fn require_files_agree<'a>(cases: &'a [CaseEntry], files: &FileTable) -> Result<BTreeSet<&'a str>, Refusal> {
    let mut expected: Vec<(&str, &str, u64)> = cases.iter().flat_map(case_files).collect();
    expected.sort_unstable();
    let mut table: Vec<(&str, &str, u64)> = files.iter().map(|(n, s, b)| (n.as_str(), s.as_str(), *b)).collect();
    table.sort_unstable();
    if expected != table {
        return Err(Refusal::new(MANIFEST_NAME, "the flat files table and the case entries disagree"));
    }
    Ok(expected.iter().map(|e| e.0).collect())
}

/// Every file of the directory is the manifest or listed in it.
fn require_listing_known(dir: &Path, names: &BTreeSet<&str>) -> Result<(), Refusal> {
    let listing =
        fs::read_dir(dir).map_err(|e| Refusal::new(MANIFEST_NAME, format!("cannot list the directory: {e}")))?;
    for entry in listing {
        let entry = entry.map_err(|e| Refusal::new(MANIFEST_NAME, format!("cannot list the directory: {e}")))?;
        let n = entry.file_name().to_string_lossy().into_owned();
        if n != MANIFEST_NAME && !names.contains(n.as_str()) {
            return Err(Refusal::new(&n, "file is not in the manifest"));
        }
    }
    Ok(())
}
impl Outcome {
    pub(super) fn equal(&self) -> bool {
        self.mismatches == 0
    }
}

/// Bitwise on the f32 bit patterns (so -0 and +0 differ) when `tol` is None; otherwise `|ours - ref| <= value *
/// max|ref|` per value (the one metric the reader knows, `TOLERANCE_METRIC`).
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
        if is_mismatch(tol, (*a, *b), err, scale) {
            o.mismatches += 1;
            o.first_mismatch.get_or_insert((i, *a, *b));
        }
    }
    if ours.len() != reference.len() {
        o.mismatches += ours.len().abs_diff(reference.len());
    }
    o
}

/// Whether one value pair `(ours, reference)` is a mismatch: differing bits when `tol` is None, otherwise an error
/// above `value * scale` (or an error that cannot be ordered).
fn is_mismatch(tol: Option<&Tolerance>, (a, b): (u32, u32), err: f64, scale: f64) -> bool {
    match tol {
        None => a != b,
        Some(t) => err.partial_cmp(&(t.value * scale)).is_none_or(|o| o == std::cmp::Ordering::Greater),
    }
}

// ------------------------------------------------------------------------------------------ record (hand-written JSON)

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
    let c = r.case;
    let tolerance = c.tolerance.as_ref().map_or(String::new(), tolerance_json);
    let tiny = format!("{:e}", f64::from_bits(1));
    let (gu, down) = (gate_up_row(c.gu).map_or("?", |x| x.4), down_row(c.down).map_or("?", |x| x.4));
    let mut j = record_head(r, gu, down);
    j += &record_toolchain(r);
    j += &record_case(r);
    j += &record_placeholders(r, gu, down, &tiny);
    j += &format!(
        "  \"equality\": {{\n    \"mode\": \"{}\",\n    \"verdict\": \"{}\",\n    \"compared_values\": {},\n    \
         \"mismatches\": {}{tolerance}\n  }}\n}}\n",
        if c.tolerance.is_some() { "tolerance" } else { "bitwise" },
        if r.outcome.equal() { "EQUAL" } else { "NOT_EQUAL" },
        r.outcome.compared,
        r.outcome.mismatches
    );
    j
}

/// The `tolerance` member of an equality block (with its leading comma) for a case that declares one.
fn tolerance_json(t: &Tolerance) -> String {
    format!(
        ",\n    \"tolerance\": {{\"value\": {:e}, \"basis\": {}, \"basis_written_utc\": {}}}",
        t.value,
        jstr(&format!("{} [metric: {TOLERANCE_METRIC}]", t.basis)),
        jstr(&t.basis_written_utc)
    )
}

/// The record from its opening brace to the `kernel` member.
fn record_head(r: &RecordInput, gu: &str, down: &str) -> String {
    format!(
        "{{\n  \"schema_version\": \"1\",\n  \"level\": \"COMPONENT_KERNEL\",\n  \"record_id\": {},\n  \
        \"created_utc\": {},\n  \
         \"run_started_utc\": {},\n  \"machine\": {{\"machine_role\": {}, \"cpu_model\": {}, \"gpu_name\": \"none\", \
         \"os\": {}}},\n  \"kernel\": {},\n",
        jstr(&r.record_id),
        jstr(&r.created_utc),
        jstr(&r.run_started_utc),
        jstr(&r.machine_role),
        jstr(&r.cpu_model),
        jstr(&r.os),
        jstr(&format!(
            "routed-expert-gate-up-down {gu}+{down} rows={} (equality only; timing {NOT_MEASURED})",
            r.case.rows
        ))
    )
}

/// The `toolchain` member: our compiler and the reference's from the provenance.
fn record_toolchain(r: &RecordInput) -> String {
    let p = &r.verified.provenance;
    format!(
        "  \"toolchain\": {{\n    \"ours\": {{\"compiler\": {}, \"version\": {}, \"target_triple\": {}, \"flags\": \
        {}}},\n    \
         \"reference\": {{\"compiler\": {}, \"version\": {}, \"target_triple\": {}, \"flags\": {}}}\n  }},\n",
        jstr(&r.ours_compiler),
        jstr(&r.ours_version),
        jstr(&r.ours_triple),
        jstr(&r.ours_flags),
        jstr(&p.compiler_id),
        jstr(&p.compiler_version),
        jstr(&p.target_triple),
        jstr(&p.reference_flags)
    )
}

/// The members that name the case, the hashes, the tree, the regime, the pin and the upstream commit.
fn record_case(r: &RecordInput) -> String {
    format!(
        "  \"case_id\": {},\n  \"input_sha256\": {},\n  \"kab1_manifest_sha256\": {},\n  \"tree\": {{\"ours\": {tree}, \
         \"reference\": {tree}}},\n  \"regime\": \"resident\",\n  \"pin\": {{\"logical_cpu\": {}, \"sibling_idle\": \
         {}}},\n  \
         \"strata_upstream_commit\": {},\n",
        jstr(&r.case.id),
        jstr(&r.case.in_sha256),
        jstr(&r.verified.manifest_sha256),
        r.pin_cpu,
        r.sibling_idle,
        jstr(&r.verified.provenance.engine_strata_pin),
        tree = jstr(r.tree)
    )
}

/// The members that carry no timing: the NOT_MEASURED markers and the A/A noise floor placeholder.
fn record_placeholders(r: &RecordInput, gu: &str, down: &str, tiny: &str) -> String {
    format!(
        "  \"clock_calibration\": {{\"method\": {}, \"ghz_before\": {tiny}, \"ghz_after\": {tiny}, \
        \"max_drift_fraction\": 0, \
         \"slices_total\": 1, \"slices_dropped\": 0}},\n  \"rows\": [\n    {{\"row_type\": {}, \"unit\": \"ns\", \
         \"rounds\": 1, \
         \"ours\": {{\"median\": {tiny}, \"p05\": {tiny}, \"p95\": {tiny}}}, \"reference\": {{\"median\": {tiny}, \
         \"p05\": {tiny}, \"p95\": {tiny}}}}}\n  ],\n  \"aa_noise_floor\": {{\"ours_vs_ours\": {{\"n\": 1, \
         \"ci95_low\": 0, \
         \"ci95_high\": 0}}, \"reference_vs_reference\": {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \
         \"floor_fraction\": 0}},\n",
        jstr(NOT_MEASURED),
        jstr(&format!("{gu}+{down} r{} {NOT_MEASURED}", r.case.rows))
    )
}
