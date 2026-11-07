//! Moved out of the parent module by STRA-338: fn round_records, fn aa_equality_block, fn parse_alt_args, fn
//! create_new_file, fn file_sha, fn ours_flags.

#[allow(unused_imports)]
use super::*;

/// The records of one round: per tree and regime the A/B record (ours = Rust `a`, reference = C++ `a`) and the two A/A
/// records.
pub(super) fn round_records(ctx: &BatchCtx, round_no: u32, done: &[ProcOut]) -> Result<Vec<(String, String)>, String> {
    let find = |imp: Impl, tree: &str, rep: char| {
        done.iter()
            .find(|p| p.proc.imp == imp && p.proc.tree == tree && p.proc.rep == rep)
            .ok_or_else(|| format!("round {round_no}: process {}-{tree}-{rep} did not run", imp.name()))
    };
    let p = &ctx.verified.provenance;
    let c = ctx.case;
    let cpp_tool = Tool {
        compiler: p.compiler_id.clone(),
        version: p.compiler_version.clone(),
        triple: p.target_triple.clone(),
        flags: p.reference_flags.clone(),
    };
    let (gu, down) = (gate_up_row(c.gu).map_or("?", |x| x.4), down_row(c.down).map_or("?", |x| x.4));
    if done.is_empty() {
        return Err("empty round".to_owned());
    }
    let position = |p: &ProcOut| done.iter().position(|d| d.proc == p.proc).unwrap_or(0);
    let mut files = Vec::new();
    let trees: Vec<&'static str> = TREES.iter().copied().filter(|t| done.iter().any(|d| d.proc.tree == *t)).collect();
    for tree in trees {
        let (cpp_a, cpp_b, rust_a, rust_b) = (
            find(Impl::Cpp, tree, 'a')?,
            find(Impl::Cpp, tree, 'b')?,
            find(Impl::Rust, tree, 'a')?,
            find(Impl::Rust, tree, 'b')?,
        );
        for regime in ["RESIDENT", "STREAMED"] {
            for kind in [Kind::Ab, Kind::AaCpp, Kind::AaRust] {
                let (ours, reference, ours_tool, ref_tool) = match kind {
                    Kind::Ab => (rust_a, cpp_a, &ctx.rust_tool, &cpp_tool),
                    Kind::AaCpp => (cpp_a, cpp_b, &cpp_tool, &cpp_tool),
                    Kind::AaRust => (rust_a, rust_b, &ctx.rust_tool, &ctx.rust_tool),
                };
                let (o, r) = (&ours.regimes[regime], &reference.regimes[regime]);
                if (o.copies_k, o.expert_bytes, o.llc_bytes) != (r.copies_k, r.expert_bytes, r.llc_bytes) {
                    return Err(format!(
                        "round {round_no} {tree} {regime}: the streamed set differs between {} and {} (K {} vs {}, LLC \
                        {} vs {})",
                        ours.proc.name(),
                        reference.proc.name(),
                        o.copies_k,
                        r.copies_k,
                        o.llc_bytes,
                        r.llc_bytes
                    ));
                }
                let (equality, equality_note) = match kind {
                    Kind::Ab => (equality_block(c, &ctx.equality[tree]), "Rust output against the C++ reference .out file of the run directory, from the equality phase of this batch".to_owned()),
                    _ => {
                        let (outcome, note) = aa_outcome(ours, reference, c.rows);
                        (aa_equality_block(&outcome), format!("{note}, the same implementation in two fresh processes"))
                    }
                };
                let kernel = format!(
                    "routed-expert-gate-up-down {gu}+{down} rows={} regime {regime} ROUND RECORD {} (batch {}, round \
                    {round_no}); ours-slot process {}, reference-slot process {}; tree ours: {}; tree reference: {}; \
                    equality: {equality_note}; aa_noise_floor is a PLACEHOLDER (n=1, CI 0): the A/A evaluation is \
                    S0.10b, this record carries one round's medians only",
                    c.rows,
                    match kind {
                        Kind::Ab => "A/B (ours = Rust, reference = C++)",
                        Kind::AaCpp => "A/A (C++ process a in the ours slot, C++ process b in the reference slot)",
                        Kind::AaRust => "A/A (Rust process a in the ours slot, Rust process b in the reference slot)",
                    },
                    ctx.batch,
                    ours.proc.name(),
                    reference.proc.name(),
                    ours.tree_text,
                    reference.tree_text
                );
                let drift = o.max_drift.max(r.max_drift);
                // the two processes of this record, earliest first: the clock before the earlier one, after the later
                // one
                let (earlier, later) =
                    if position(ours) <= position(reference) { (ours, reference) } else { (reference, ours) };
                let sibling_idle = ours.sibling_idle == Some(true) && reference.sibling_idle == Some(true);
                let streamed = if regime == "STREAMED" {
                    format!(
                        ",\n  \"streamed\": {{\"copies\": {}, \"expert_bytes\": {}, \"llc_bytes\": {}}}",
                        o.copies_k, o.expert_bytes, o.llc_bytes
                    )
                } else {
                    String::new()
                };
                let rowtype =
                    |unit: &str| format!("{gu}+{down} rows={} {} [{unit}]", c.rows, regime.to_ascii_lowercase());
                let json = format!(
                    "{{\n  \"schema_version\": \"1\",\n  \"level\": \"COMPONENT_KERNEL\",\n  \"record_id\": {rid},\n  \
                    \"created_utc\": {created},\n  \"run_started_utc\": {started},\n  \"machine\": {{\"machine_role\": \
                    {role}, \"cpu_model\": {cpu}, \"gpu_name\": \"none\", \"os\": {os}}},\n  \"kernel\": {kernel},\n  \
                    \"toolchain\": {{\n    \"ours\": {ot},\n    \"reference\": {rt}\n  }},\n  \"case_id\": {cid},\n  \
                    \"input_sha256\": {insha},\n  \"kab1_manifest_sha256\": {msha},\n  \"tree\": {{\"ours\": {tree_q}, \
                    \"reference\": {tree_q}}},\n  \"regime\": {regime_q}{streamed},\n  \"pin\": {{\"logical_cpu\": \
                    {pin}, \"sibling_idle\": {sib}}},\n  \"strata_upstream_commit\": {commit},\n  \
                    \"clock_calibration\": {{\"method\": {method}, \"ghz_before\": {g0}, \"ghz_after\": {g1}, \
                    \"max_drift_fraction\": {drift}, \"slices_total\": {total}, \"slices_dropped\": {dropped}}},\n  \
                    \"rows\": [\n    {{\"row_type\": {rt_ns}, \"unit\": \"ns\", \"rounds\": 1, \"ours\": {on}, \
                    \"reference\": {rn}}},\n    {{\"row_type\": {rt_cy}, \"unit\": \"cycles\", \"rounds\": 1, \
                    \"ours\": {oc}, \"reference\": {rc}}}\n  ],\n  \"aa_noise_floor\": {{\"ours_vs_ours\": {{\"n\": 1, \
                    \"ci95_low\": 0, \"ci95_high\": 0}}, \"reference_vs_reference\": {{\"n\": 1, \"ci95_low\": 0, \
                    \"ci95_high\": 0}}, \"floor_fraction\": 0}},\n  \"equality\": {equality}\n}}\n",
                    rid = jstr(&format!(
                        "kab1alt-{}-{}-b{}-r{round_no:05}-{}-{tree}-{}",
                        ctx.verified.provenance.run_id,
                        c.id,
                        ctx.batch,
                        kind.slug(),
                        regime.to_ascii_lowercase()
                    )),
                    created = jstr(&now_utc()),
                    started = jstr(&ctx.started_utc),
                    role = jstr(&ctx.machine_role),
                    cpu = jstr(&ctx.cpu_model),
                    os = jstr(&ctx.os),
                    kernel = jstr(&kernel),
                    ot = tool_json(ours_tool),
                    rt = tool_json(ref_tool),
                    cid = jstr(&c.id),
                    insha = jstr(&c.in_sha256),
                    msha = jstr(&ctx.verified.manifest_sha256),
                    tree_q = jstr(tree),
                    regime_q = jstr(&regime.to_ascii_lowercase()),
                    pin = ctx.pin,
                    sib = sibling_idle,
                    commit = jstr(&p.engine_strata_pin),
                    method = jstr(&format!(
                        "{CLOCK_METHOD}; ghz_before is the ghz_at_start of the earlier process of this record ({}), \
                        ghz_after the ghz_at_end of the later one ({}); sibling_idle: the SMT sibling stayed under 5 \
                        percent busy during both processes; max_drift_fraction is the largest |g1 - g0| / g0 over \
                        every slice of the two processes of this record, slices_total and slices_dropped count their \
                        requested and dropped slices",
                        earlier.proc.name(),
                        later.proc.name()
                    )),
                    g0 = jnum(earlier.ghz_start, 6),
                    g1 = jnum(later.ghz_end, 6),
                    drift = jnum(drift, 6),
                    total = o.requested + r.requested,
                    dropped = o.dropped + r.dropped,
                    rt_ns = jstr(&rowtype("ns")),
                    rt_cy = jstr(&rowtype("cycles")),
                    on = stat_json(&side_stat(o, false)),
                    rn = stat_json(&side_stat(r, false)),
                    oc = stat_json(&side_stat(o, true)),
                    rc = stat_json(&side_stat(r, true)),
                );
                files.push((
                    format!("r{round_no:05}.{}.{tree}.{}.json", kind.slug(), regime.to_ascii_lowercase()),
                    json,
                ));
            }
        }
    }
    Ok(files)
}

pub(super) fn aa_equality_block(o: &Outcome) -> String {
    format!(
        "{{\n    \"mode\": \"bitwise\",\n    \"verdict\": \"{}\",\n    \"compared_values\": {},\n    \"mismatches\": \
        {}\n  }}",
        if o.equal() { "EQUAL" } else { "NOT_EQUAL" },
        o.compared,
        o.mismatches
    )
}

/// The counts of the `alternate` command line, range checked: rounds, batch, the case id and the slices per regime.
struct AltCounts {
    rounds: u32,
    batch: u32,
    case: String,
    slices: usize,
}

fn alt_rounds_batch(f: &Flags) -> Result<(u32, u32), String> {
    let rounds = f.number::<u32>("rounds")?.ok_or("--rounds is required")?;
    let batch = f.number::<u32>("batch")?.ok_or("--batch is required")?;
    if !(1..=10_000).contains(&rounds) || !(1..=1000).contains(&batch) {
        return Err("--rounds must be 1..10000 and --batch 1..1000 (the batch number, counted from 1)".to_owned());
    }
    Ok((rounds, batch))
}

fn alt_case_slices(f: &Flags) -> Result<(String, usize), String> {
    let case = f.req("case")?.to_owned();
    if !valid_id(&case) {
        return Err(format!("--case {case:?} is not a plain identifier"));
    }
    let slices = f.number::<usize>("slices")?.unwrap_or(20);
    if !(1..=100_000).contains(&slices) {
        return Err("--slices must be 1..100000".to_owned());
    }
    Ok((case, slices))
}

fn alt_counts(f: &Flags) -> Result<AltCounts, String> {
    let (rounds, batch) = alt_rounds_batch(f)?;
    let (case, slices) = alt_case_slices(f)?;
    Ok(AltCounts { rounds, batch, case, slices })
}

pub(super) fn parse_alt_args(args: &[String]) -> Result<AltArgs, String> {
    let f = Flags::parse(args, &ALT_FLAGS)?;
    let c = alt_counts(&f)?;
    Ok(AltArgs {
        dir: PathBuf::from(f.req("run-dir")?),
        case: c.case,
        rounds: c.rounds,
        batch: c.batch,
        pin: f.number::<usize>("pin")?.ok_or("--pin is required")?,
        schedule: PathBuf::from(f.req("schedule")?),
        seed: f.number::<u64>("seed")?.unwrap_or(1),
        out: f.get("out").map(PathBuf::from),
        slices: c.slices,
        slice_ms: f.number::<f64>("slice-ms")?,
        llc_bytes: f.number::<u64>("llc-bytes")?,
        machine_role: f.get("machine-role").map(str::to_owned),
        kab: f.get("kab").map(PathBuf::from),
    })
}

pub(super) fn create_new_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e} (nothing is overwritten)", path.display()))?;
    f.write_all(bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn file_sha(path: &Path) -> Result<String, String> {
    fs::read(path).map(|b| sha_hex(&b)).map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn ours_flags() -> String {
    format!(
        "cargo profile {}; RUSTFLAGS={:?}; target-cpu default",
        if cfg!(debug_assertions) { "dev" } else { "release" },
        std::env::var("RUSTFLAGS").unwrap_or_default()
    )
}
