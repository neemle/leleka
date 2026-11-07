//! Moved out of the parent module by STRA-338: fn round_records, fn aa_equality_block, fn parse_alt_args, fn
//! create_new_file, fn file_sha, fn ours_flags.

#[allow(unused_imports)]
use super::*;

/// The records of one round: per tree and regime the A/B record (ours = Rust `a`, reference = C++ `a`) and the two A/A
/// records.
pub(super) fn round_records(ctx: &BatchCtx, round_no: u32, done: &[ProcOut]) -> Result<Vec<(String, String)>, String> {
    let round = Round::new(ctx, round_no, done);
    if done.is_empty() {
        return Err("empty round".to_owned());
    }
    let trees: Vec<&'static str> = TREES.iter().copied().filter(|t| done.iter().any(|d| d.proc.tree == *t)).collect();
    let mut files = Vec::new();
    for tree in trees {
        let procs = TreeProcs::find(done, round_no, tree)?;
        for regime in ["RESIDENT", "STREAMED"] {
            for kind in [Kind::Ab, Kind::AaCpp, Kind::AaRust] {
                files.push(round.record(&round.slot(&procs, tree, regime, kind))?);
            }
        }
    }
    Ok(files)
}

fn find_proc<'a>(done: &'a [ProcOut], round_no: u32, imp: Impl, tree: &str, rep: char) -> Result<&'a ProcOut, String> {
    done.iter()
        .find(|p| p.proc.imp == imp && p.proc.tree == tree && p.proc.rep == rep)
        .ok_or_else(|| format!("round {round_no}: process {}-{tree}-{rep} did not run", imp.name()))
}

/// The four processes of one tree in a round: C++ and Rust, replicates `a` and `b`.
struct TreeProcs<'a> {
    cpp_a: &'a ProcOut,
    cpp_b: &'a ProcOut,
    rust_a: &'a ProcOut,
    rust_b: &'a ProcOut,
}

impl<'a> TreeProcs<'a> {
    fn find(done: &'a [ProcOut], round_no: u32, tree: &str) -> Result<Self, String> {
        Ok(Self {
            cpp_a: find_proc(done, round_no, Impl::Cpp, tree, 'a')?,
            cpp_b: find_proc(done, round_no, Impl::Cpp, tree, 'b')?,
            rust_a: find_proc(done, round_no, Impl::Rust, tree, 'a')?,
            rust_b: find_proc(done, round_no, Impl::Rust, tree, 'b')?,
        })
    }
}

/// What one round shares between its records.
struct Round<'a> {
    ctx: &'a BatchCtx<'a>,
    round_no: u32,
    done: &'a [ProcOut],
    cpp_tool: Tool,
    gu: &'static str,
    down: &'static str,
}

/// One record of a round: the pair of processes that fill its ours and reference slots, and the tools that built them.
struct Slot<'a> {
    tree: &'static str,
    regime: &'static str,
    kind: Kind,
    ours: &'a ProcOut,
    reference: &'a ProcOut,
    ours_tool: &'a Tool,
    ref_tool: &'a Tool,
}

impl Slot<'_> {
    fn regime_lower(&self) -> String {
        self.regime.to_ascii_lowercase()
    }
    /// The regime stats of the ours and the reference process.
    fn stats(&self) -> (&RegimeStat, &RegimeStat) {
        (&self.ours.regimes[self.regime], &self.reference.regimes[self.regime])
    }
}

impl<'a> Round<'a> {
    fn new(ctx: &'a BatchCtx<'a>, round_no: u32, done: &'a [ProcOut]) -> Self {
        let p = &ctx.verified.provenance;
        let cpp_tool = Tool {
            compiler: p.compiler_id.clone(),
            version: p.compiler_version.clone(),
            triple: p.target_triple.clone(),
            flags: p.reference_flags.clone(),
        };
        let c = ctx.case;
        let (gu, down) = (gate_up_row(c.gu).map_or("?", |x| x.4), down_row(c.down).map_or("?", |x| x.4));
        Self { ctx, round_no, done, cpp_tool, gu, down }
    }

    fn slot<'s>(&'s self, procs: &TreeProcs<'s>, tree: &'static str, regime: &'static str, kind: Kind) -> Slot<'s> {
        let (ours, reference, ours_tool, ref_tool) = match kind {
            Kind::Ab => (procs.rust_a, procs.cpp_a, &self.ctx.rust_tool, &self.cpp_tool),
            Kind::AaCpp => (procs.cpp_a, procs.cpp_b, &self.cpp_tool, &self.cpp_tool),
            Kind::AaRust => (procs.rust_a, procs.rust_b, &self.ctx.rust_tool, &self.ctx.rust_tool),
        };
        Slot { tree, regime, kind, ours, reference, ours_tool, ref_tool }
    }

    /// The file name and the text of one record.
    fn record(&self, s: &Slot) -> Result<(String, String), String> {
        self.require_same_streamed_set(s)?;
        let (equality, equality_note) = self.equality_of(s);
        let kernel = self.kernel_text(s, &equality_note);
        let mut json = self.record_head(s, &kernel);
        json += &self.record_ids(s);
        json += &self.record_clock(s);
        json += &self.record_rows(s, &equality);
        let name = format!("r{:05}.{}.{}.{}.json", self.round_no, s.kind.slug(), s.tree, s.regime_lower());
        Ok((name, json))
    }

    /// Both processes of a record timed the same streamed set.
    fn require_same_streamed_set(&self, s: &Slot) -> Result<(), String> {
        let (o, r) = s.stats();
        if (o.copies_k, o.expert_bytes, o.llc_bytes) != (r.copies_k, r.expert_bytes, r.llc_bytes) {
            return Err(format!(
                "round {} {} {}: the streamed set differs between {} and {} (K {} vs {}, LLC {} vs {})",
                self.round_no,
                s.tree,
                s.regime,
                s.ours.proc.name(),
                s.reference.proc.name(),
                o.copies_k,
                r.copies_k,
                o.llc_bytes,
                r.llc_bytes
            ));
        }
        Ok(())
    }

    /// The `equality` block of the record and the note that says where it comes from.
    fn equality_of(&self, s: &Slot) -> (String, String) {
        if s.kind == Kind::Ab {
            let note = "Rust output against the C++ reference .out file of the run directory, from the equality phase \
                        of this batch";
            return (equality_block(self.ctx.case, &self.ctx.equality[s.tree]), note.to_owned());
        }
        let (outcome, note) = aa_outcome(s.ours, s.reference, self.ctx.case.rows);
        (aa_equality_block(&outcome), format!("{note}, the same implementation in two fresh processes"))
    }

    fn kernel_text(&self, s: &Slot, equality_note: &str) -> String {
        let (gu, down, regime, round_no) = (self.gu, self.down, s.regime, self.round_no);
        let label = match s.kind {
            Kind::Ab => "A/B (ours = Rust, reference = C++)",
            Kind::AaCpp => "A/A (C++ process a in the ours slot, C++ process b in the reference slot)",
            Kind::AaRust => "A/A (Rust process a in the ours slot, Rust process b in the reference slot)",
        };
        format!(
            "routed-expert-gate-up-down {gu}+{down} rows={} regime {regime} ROUND RECORD {label} (batch {}, \
             round {round_no}); ours-slot process {}, reference-slot process {}; tree ours: {}; tree reference: {}; \
             equality: {equality_note}; aa_noise_floor is a PLACEHOLDER (n=1, CI 0): the A/A evaluation is S0.10b, \
             this record carries one round's medians only",
            self.ctx.case.rows,
            self.ctx.batch,
            s.ours.proc.name(),
            s.reference.proc.name(),
            s.ours.tree_text,
            s.reference.tree_text
        )
    }

    /// The record from its opening brace through the `toolchain` member.
    fn record_head(&self, s: &Slot, kernel: &str) -> String {
        let ctx = self.ctx;
        format!(
            "{{\n  \"schema_version\": \"1\",\n  \"level\": \"COMPONENT_KERNEL\",\n  \"record_id\": {},\n  \
             \"created_utc\": {},\n  \"run_started_utc\": {},\n  \"machine\": {{\"machine_role\": {}, \"cpu_model\": \
             {}, \
             \"gpu_name\": \"none\", \"os\": {}}},\n  \"kernel\": {},\n  \"toolchain\": {{\n    \"ours\": {},\n    \
             \"reference\": {}\n  }},\n",
            jstr(&format!(
                "kab1alt-{}-{}-b{}-r{:05}-{}-{}-{}",
                ctx.verified.provenance.run_id,
                ctx.case.id,
                ctx.batch,
                self.round_no,
                s.kind.slug(),
                s.tree,
                s.regime_lower()
            )),
            jstr(&now_utc()),
            jstr(&ctx.started_utc),
            jstr(&ctx.machine_role),
            jstr(&ctx.cpu_model),
            jstr(&ctx.os),
            jstr(kernel),
            tool_json(s.ours_tool),
            tool_json(s.ref_tool)
        )
    }

    /// The members that name the case, the hashes, the tree, the regime, the pin and the upstream commit.
    fn record_ids(&self, s: &Slot) -> String {
        let ctx = self.ctx;
        let (o, _) = s.stats();
        let streamed = if s.regime == "STREAMED" {
            format!(
                ",\n  \"streamed\": {{\"copies\": {}, \"expert_bytes\": {}, \"llc_bytes\": {}}}",
                o.copies_k, o.expert_bytes, o.llc_bytes
            )
        } else {
            String::new()
        };
        let sibling_idle = s.ours.sibling_idle == Some(true) && s.reference.sibling_idle == Some(true);
        format!(
            "  \"case_id\": {},\n  \"input_sha256\": {},\n  \"kab1_manifest_sha256\": {},\n  \"tree\": {{\"ours\": \
            {tree_q}, \
             \"reference\": {tree_q}}},\n  \"regime\": {}{streamed},\n  \"pin\": {{\"logical_cpu\": {}, \
             \"sibling_idle\": {sibling_idle}}},\n  \"strata_upstream_commit\": {},\n",
            jstr(&ctx.case.id),
            jstr(&ctx.case.in_sha256),
            jstr(&ctx.verified.manifest_sha256),
            jstr(&s.regime_lower()),
            ctx.pin,
            jstr(&ctx.verified.provenance.engine_strata_pin),
            tree_q = jstr(s.tree)
        )
    }

    /// The `clock_calibration` member: the clock before the earlier process of the record and after the later one.
    fn record_clock(&self, s: &Slot) -> String {
        let (o, r) = s.stats();
        let drift = o.max_drift.max(r.max_drift);
        let position = |p: &ProcOut| self.done.iter().position(|d| d.proc == p.proc).unwrap_or(0);
        let (earlier, later) =
            if position(s.ours) <= position(s.reference) { (s.ours, s.reference) } else { (s.reference, s.ours) };
        let method = format!(
            "{CLOCK_METHOD}; ghz_before is the ghz_at_start of the earlier process of this record ({}), ghz_after the \
             ghz_at_end of the later one ({}); sibling_idle: the SMT sibling stayed under 5 percent busy during both \
             processes; max_drift_fraction is the largest |g1 - g0| / g0 over every slice of the two processes of this \
             record, slices_total and slices_dropped count their requested and dropped slices",
            earlier.proc.name(),
            later.proc.name()
        );
        format!(
            "  \"clock_calibration\": {{\"method\": {}, \"ghz_before\": {}, \"ghz_after\": {}, \"max_drift_fraction\": \
            {}, \
             \"slices_total\": {}, \"slices_dropped\": {}}},\n",
            jstr(&method),
            jnum(earlier.ghz_start, 6),
            jnum(later.ghz_end, 6),
            jnum(drift, 6),
            o.requested + r.requested,
            o.dropped + r.dropped
        )
    }

    /// The `rows` member (ns and cycles), the A/A noise floor placeholder and the `equality` block.
    fn record_rows(&self, s: &Slot, equality: &str) -> String {
        let (o, r) = s.stats();
        let rowtype =
            |unit: &str| format!("{}+{} rows={} {} [{unit}]", self.gu, self.down, self.ctx.case.rows, s.regime_lower());
        format!(
            "  \"rows\": [\n    {{\"row_type\": {}, \"unit\": \"ns\", \"rounds\": 1, \"ours\": {}, \"reference\": \
            {}}},\n    \
             {{\"row_type\": {}, \"unit\": \"cycles\", \"rounds\": 1, \"ours\": {}, \"reference\": {}}}\n  ],\n  \
             \"aa_noise_floor\": {{\"ours_vs_ours\": {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \
             \"reference_vs_reference\": {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \"floor_fraction\": 0}},\n  \
             \"equality\": {equality}\n}}\n",
            jstr(&rowtype("ns")),
            stat_json(&side_stat(o, false)),
            stat_json(&side_stat(r, false)),
            jstr(&rowtype("cycles")),
            stat_json(&side_stat(o, true)),
            stat_json(&side_stat(r, true))
        )
    }
}

pub(super) fn aa_equality_block(o: &Outcome) -> String {
    format!(
        "{{\n    \"mode\": \"bitwise\",\n    \"verdict\": \"{}\",\n    \"compared_values\": {},\n    \
         \"mismatches\": {}\n  }}",
        if o.equal() { "EQUAL" } else { "NOT_EQUAL" },
        o.compared,
        o.mismatches
    )
}

pub(super) fn parse_alt_args(args: &[String]) -> Result<AltArgs, String> {
    let f = Flags::parse(args, &ALT_FLAGS)?;
    let core = read_alt_core(&f)?;
    build_alt_args(&f, core)
}

/// The counts and the case of the alternation command line, checked in the order of the command line's own rules.
struct AltCore {
    rounds: u32,
    batch: u32,
    case: String,
    slices: usize,
}

fn read_alt_core(f: &Flags) -> Result<AltCore, String> {
    let rounds = f.need_number::<u32>("rounds")?;
    let batch = f.need_number::<u32>("batch")?;
    if !(1..=10_000).contains(&rounds) || !(1..=1000).contains(&batch) {
        return Err("--rounds must be 1..10000 and --batch 1..1000 (the batch number, counted from 1)".to_owned());
    }
    let case = f.case_id()?;
    let slices = f.number::<usize>("slices")?.unwrap_or(20);
    if !(1..=100_000).contains(&slices) {
        return Err("--slices must be 1..100000".to_owned());
    }
    Ok(AltCore { rounds, batch, case, slices })
}

fn build_alt_args(f: &Flags, core: AltCore) -> Result<AltArgs, String> {
    Ok(AltArgs {
        dir: PathBuf::from(f.req("run-dir")?),
        case: core.case,
        rounds: core.rounds,
        batch: core.batch,
        pin: f.need_number::<usize>("pin")?,
        schedule: PathBuf::from(f.req("schedule")?),
        seed: f.number::<u64>("seed")?.unwrap_or(1),
        out: f.get("out").map(PathBuf::from),
        slices: core.slices,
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
