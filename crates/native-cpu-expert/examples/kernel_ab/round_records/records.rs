//! The records of one alternation round: per tree and regime the A/B record and the two A/A records, each written as
//! hand-made JSON in sections.

#[allow(unused_imports)]
use super::*;

/// What the records of a round need besides the processes: the batch, the round and the C++ toolchain.
struct RoundCtx<'a> {
    ctx: &'a BatchCtx<'a>,
    round_no: u32,
    done: &'a [ProcOut],
    cpp_tool: Tool,
    gu: &'static str,
    down: &'static str,
}

/// The four processes of one tree in a round.
struct TreeProcs<'a> {
    tree: &'static str,
    cpp_a: &'a ProcOut,
    cpp_b: &'a ProcOut,
    rust_a: &'a ProcOut,
    rust_b: &'a ProcOut,
}

/// One record: the processes in the ours and the reference slot of a tree, regime and kind.
struct Pair<'a> {
    tree: &'static str,
    regime: &'static str,
    kind: Kind,
    ours: &'a ProcOut,
    reference: &'a ProcOut,
    ours_tool: &'a Tool,
    ref_tool: &'a Tool,
}

impl Pair<'_> {
    /// The statistics of the ours slot in this regime.
    fn o(&self) -> &RegimeStat {
        &self.ours.regimes[self.regime]
    }
    /// The statistics of the reference slot in this regime.
    fn r(&self) -> &RegimeStat {
        &self.reference.regimes[self.regime]
    }
    fn lower(&self) -> String {
        self.regime.to_ascii_lowercase()
    }
}

fn kind_text(kind: Kind) -> &'static str {
    match kind {
        Kind::Ab => "A/B (ours = Rust, reference = C++)",
        Kind::AaCpp => "A/A (C++ process a in the ours slot, C++ process b in the reference slot)",
        Kind::AaRust => "A/A (Rust process a in the ours slot, Rust process b in the reference slot)",
    }
}

/// The records of one round: per tree and regime the A/B record (ours = Rust `a`, reference = C++ `a`) and the two A/A
/// records.
pub(crate) fn round_records(ctx: &BatchCtx, round_no: u32, done: &[ProcOut]) -> Result<Vec<(String, String)>, String> {
    let p = &ctx.verified.provenance;
    let cpp_tool = Tool {
        compiler: p.compiler_id.clone(),
        version: p.compiler_version.clone(),
        triple: p.target_triple.clone(),
        flags: p.reference_flags.clone(),
    };
    let c = ctx.case;
    let (gu, down) = (gate_up_row(c.gu).map_or("?", |x| x.4), down_row(c.down).map_or("?", |x| x.4));
    if done.is_empty() {
        return Err("empty round".to_owned());
    }
    let rc = RoundCtx { ctx, round_no, done, cpp_tool, gu, down };
    let mut files = Vec::new();
    for tree in TREES.iter().copied().filter(|t| done.iter().any(|d| d.proc.tree == *t)) {
        let procs = rc.tree_procs(tree)?;
        for regime in ["RESIDENT", "STREAMED"] {
            for kind in [Kind::Ab, Kind::AaCpp, Kind::AaRust] {
                files.push(rc.record(&rc.pair(&procs, regime, kind))?);
            }
        }
    }
    Ok(files)
}

impl<'a> RoundCtx<'a> {
    fn find(&self, imp: Impl, tree: &str, rep: char) -> Result<&'a ProcOut, String> {
        let round_no = self.round_no;
        self.done
            .iter()
            .find(|p| p.proc.imp == imp && p.proc.tree == tree && p.proc.rep == rep)
            .ok_or_else(|| format!("round {round_no}: process {}-{tree}-{rep} did not run", imp.name()))
    }

    fn tree_procs(&self, tree: &'static str) -> Result<TreeProcs<'a>, String> {
        Ok(TreeProcs {
            tree,
            cpp_a: self.find(Impl::Cpp, tree, 'a')?,
            cpp_b: self.find(Impl::Cpp, tree, 'b')?,
            rust_a: self.find(Impl::Rust, tree, 'a')?,
            rust_b: self.find(Impl::Rust, tree, 'b')?,
        })
    }

    /// The processes and toolchains in the ours and the reference slot of `kind`.
    fn pair<'p>(&'p self, procs: &TreeProcs<'p>, regime: &'static str, kind: Kind) -> Pair<'p> {
        let rust = &self.ctx.rust_tool;
        let (ours, reference, ours_tool, ref_tool) = match kind {
            Kind::Ab => (procs.rust_a, procs.cpp_a, rust, &self.cpp_tool),
            Kind::AaCpp => (procs.cpp_a, procs.cpp_b, &self.cpp_tool, &self.cpp_tool),
            Kind::AaRust => (procs.rust_a, procs.rust_b, rust, rust),
        };
        Pair { tree: procs.tree, regime, kind, ours, reference, ours_tool, ref_tool }
    }

    /// The file name and the JSON of one record.
    fn record(&self, pair: &Pair) -> Result<(String, String), String> {
        self.check_stream(pair)?;
        let (equality, equality_note) = self.equality(pair);
        let kernel = self.kernel_text(pair, &equality_note);
        let json = [
            self.head(pair, &kernel),
            self.toolchain(pair),
            self.identity(pair),
            self.clock(pair),
            self.rows(pair),
            self.noise_and_equality(&equality),
        ]
        .concat();
        let name = format!("r{:05}.{}.{}.{}.json", self.round_no, pair.kind.slug(), pair.tree, pair.lower());
        Ok((name, json))
    }

    /// Both slots must have timed the same streamed set.
    fn check_stream(&self, pair: &Pair) -> Result<(), String> {
        let (o, r) = (pair.o(), pair.r());
        if (o.copies_k, o.expert_bytes, o.llc_bytes) != (r.copies_k, r.expert_bytes, r.llc_bytes) {
            let (round_no, tree, regime) = (self.round_no, pair.tree, pair.regime);
            return Err(format!(
                "round {round_no} {tree} {regime}: the streamed set differs between {} and {} (K {} vs {}, LLC {} vs \
                {})",
                pair.ours.proc.name(),
                pair.reference.proc.name(),
                o.copies_k,
                r.copies_k,
                o.llc_bytes,
                r.llc_bytes
            ));
        }
        Ok(())
    }

    /// The equality block and the note that says where it comes from.
    fn equality(&self, pair: &Pair) -> (String, String) {
        let c = self.ctx.case;
        match pair.kind {
            Kind::Ab => (
                equality_block(c, &self.ctx.equality[pair.tree]),
                "Rust output against the C++ reference .out file of the run directory, from the equality phase of \
                this batch"
                    .to_owned(),
            ),
            _ => {
                let (outcome, note) = aa_outcome(pair.ours, pair.reference, c.rows);
                (aa_equality_block(&outcome), format!("{note}, the same implementation in two fresh processes"))
            }
        }
    }

    fn kernel_text(&self, pair: &Pair, equality_note: &str) -> String {
        let (c, gu, down, round_no) = (self.ctx.case, self.gu, self.down, self.round_no);
        let regime = pair.regime;
        format!(
            "routed-expert-gate-up-down {gu}+{down} rows={} regime {regime} ROUND RECORD {} (batch {}, round \
            {round_no}); ours-slot process {}, reference-slot process {}; tree ours: {}; tree reference: {}; equality: \
            {equality_note}; aa_noise_floor is a PLACEHOLDER (n=1, CI 0): the A/A evaluation is S0.10b, this record \
            carries one round's medians only",
            c.rows,
            kind_text(pair.kind),
            self.ctx.batch,
            pair.ours.proc.name(),
            pair.reference.proc.name(),
            pair.ours.tree_text,
            pair.reference.tree_text
        )
    }

    /// Schema header, record id, timestamps, machine and the kernel description.
    fn head(&self, pair: &Pair, kernel: &str) -> String {
        let ctx = self.ctx;
        format!(
            "{{\n  \"schema_version\": \"1\",\n  \"level\": \"COMPONENT_KERNEL\",\n  \"record_id\": {rid},\n  \
            \"created_utc\": {created},\n  \"run_started_utc\": {started},\n  \"machine\": {{\"machine_role\": {role}, \
            \"cpu_model\": {cpu}, \"gpu_name\": \"none\", \"os\": {os}}},\n  \"kernel\": {kernel},\n",
            rid = jstr(&format!(
                "kab1alt-{}-{}-b{}-r{:05}-{}-{}-{}",
                ctx.verified.provenance.run_id,
                ctx.case.id,
                ctx.batch,
                self.round_no,
                pair.kind.slug(),
                pair.tree,
                pair.lower()
            )),
            created = jstr(&now_utc()),
            started = jstr(&ctx.started_utc),
            role = jstr(&ctx.machine_role),
            cpu = jstr(&ctx.cpu_model),
            os = jstr(&ctx.os),
            kernel = jstr(kernel),
        )
    }

    fn toolchain(&self, pair: &Pair) -> String {
        format!(
            "  \"toolchain\": {{\n    \"ours\": {ot},\n    \"reference\": {rt}\n  }},\n",
            ot = tool_json(pair.ours_tool),
            rt = tool_json(pair.ref_tool)
        )
    }

    /// The streamed-set object of a STREAMED record (empty for RESIDENT).
    fn streamed(&self, pair: &Pair) -> String {
        let o = pair.o();
        if pair.regime == "STREAMED" {
            format!(
                ",\n  \"streamed\": {{\"copies\": {}, \"expert_bytes\": {}, \"llc_bytes\": {}}}",
                o.copies_k, o.expert_bytes, o.llc_bytes
            )
        } else {
            String::new()
        }
    }

    /// Case, hashes, tree, regime, pin and the upstream commit.
    fn identity(&self, pair: &Pair) -> String {
        let (ctx, c) = (self.ctx, self.ctx.case);
        let streamed = self.streamed(pair);
        let sibling_idle = pair.ours.sibling_idle == Some(true) && pair.reference.sibling_idle == Some(true);
        format!(
            "  \"case_id\": {cid},\n  \"input_sha256\": {insha},\n  \"kab1_manifest_sha256\": {msha},\n  \"tree\": \
            {{\"ours\": {tree_q}, \"reference\": {tree_q}}},\n  \"regime\": {regime_q}{streamed},\n  \"pin\": \
            {{\"logical_cpu\": {pin}, \"sibling_idle\": {sib}}},\n  \"strata_upstream_commit\": {commit},\n",
            cid = jstr(&c.id),
            insha = jstr(&c.in_sha256),
            msha = jstr(&ctx.verified.manifest_sha256),
            tree_q = jstr(pair.tree),
            regime_q = jstr(&pair.lower()),
            pin = ctx.pin,
            sib = sibling_idle,
            commit = jstr(&ctx.verified.provenance.engine_strata_pin),
        )
    }

    /// The two processes of a record, earliest first: the clock before the earlier one, after the later one.
    fn earlier_later<'p>(&self, pair: &Pair<'p>) -> (&'p ProcOut, &'p ProcOut) {
        let position = |p: &ProcOut| self.done.iter().position(|d| d.proc == p.proc).unwrap_or(0);
        if position(pair.ours) <= position(pair.reference) {
            (pair.ours, pair.reference)
        } else {
            (pair.reference, pair.ours)
        }
    }

    fn clock(&self, pair: &Pair) -> String {
        let (o, r) = (pair.o(), pair.r());
        let (earlier, later) = self.earlier_later(pair);
        format!(
            "  \"clock_calibration\": {{\"method\": {method}, \"ghz_before\": {g0}, \"ghz_after\": {g1}, \
            \"max_drift_fraction\": {drift}, \"slices_total\": {total}, \"slices_dropped\": {dropped}}},\n",
            method = jstr(&format!(
                "{CLOCK_METHOD}; ghz_before is the ghz_at_start of the earlier process of this record ({}), ghz_after \
                the ghz_at_end of the later one ({}); sibling_idle: the SMT sibling stayed under 5 percent busy during \
                both processes; max_drift_fraction is the largest |g1 - g0| / g0 over every slice of the two processes \
                of this record, slices_total and slices_dropped count their requested and dropped slices",
                earlier.proc.name(),
                later.proc.name()
            )),
            g0 = jnum(earlier.ghz_start, 6),
            g1 = jnum(later.ghz_end, 6),
            drift = jnum(o.max_drift.max(r.max_drift), 6),
            total = o.requested + r.requested,
            dropped = o.dropped + r.dropped,
        )
    }

    /// The nanosecond and the cycle row.
    fn rows(&self, pair: &Pair) -> String {
        let (o, r, c) = (pair.o(), pair.r(), self.ctx.case);
        let (gu, down, regime) = (self.gu, self.down, pair.lower());
        let rowtype = |unit: &str| format!("{gu}+{down} rows={} {} [{unit}]", c.rows, regime);
        format!(
            "  \"rows\": [\n    {{\"row_type\": {rt_ns}, \"unit\": \"ns\", \"rounds\": 1, \"ours\": {on}, \
            \"reference\": {rn}}},\n    {{\"row_type\": {rt_cy}, \"unit\": \"cycles\", \"rounds\": 1, \"ours\": {oc}, \
            \"reference\": {rc}}}\n  ],\n",
            rt_ns = jstr(&rowtype("ns")),
            rt_cy = jstr(&rowtype("cycles")),
            on = stat_json(&side_stat(o, false)),
            rn = stat_json(&side_stat(r, false)),
            oc = stat_json(&side_stat(o, true)),
            rc = stat_json(&side_stat(r, true)),
        )
    }

    /// The placeholder A/A noise floor and the equality block that closes the record.
    fn noise_and_equality(&self, equality: &str) -> String {
        format!(
            "  \"aa_noise_floor\": {{\"ours_vs_ours\": {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \
            \"reference_vs_reference\": {{\"n\": 1, \"ci95_low\": 0, \"ci95_high\": 0}}, \"floor_fraction\": 0}},\n  \
            \"equality\": {equality}\n}}\n"
        )
    }
}
