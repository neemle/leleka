//! The stages of the alternation runner (`kernel_ab alternate`) after the command line is parsed: the preparation
//! (paths, schedule file, host facts), the equality phase and the rounds.

#[allow(unused_imports)]
use super::*;

/// The rounds of a schedule: the round number and the processes in the order they run.
type Schedule = Vec<(u32, Vec<Proc>)>;

/// The paths the runner reads and writes.
pub(super) struct AltPaths {
    pub(super) out: PathBuf,
    pub(super) own_exe: PathBuf,
    pub(super) kab: PathBuf,
}

impl AltPaths {
    pub(super) fn records_dir(&self) -> PathBuf {
        self.out.join("records")
    }
    pub(super) fn proc_dir(&self) -> PathBuf {
        self.out.join("processes")
    }
}

/// Facts about the host and the parent process, read once at the start.
pub(super) struct HostFacts {
    pub(super) parent_env: Vec<(OsString, OsString)>,
    pub(super) sibling_at_start: bool,
    pub(super) machine_role: String,
    pub(super) rustc_version: String,
    pub(super) triple: String,
}

/// What every stage of `alternate` reads.
pub(super) struct AltRun<'a> {
    pub(super) a: &'a AltArgs,
    pub(super) verified: &'a Verified,
    pub(super) case: &'a CaseEntry,
    pub(super) trees: Vec<&'static str>,
    pub(super) procs: Vec<Proc>,
    pub(super) paths: AltPaths,
    pub(super) schedule_text: String,
    pub(super) first_round: u32,
    pub(super) host: HostFacts,
    pub(super) started: String,
}

/// Chooses and checks the paths, writes the schedule file (before the first run) and reads the host facts.
/// Returns the run and the schedule read back from its file.
pub(super) fn prepare_alt_run<'a>(
    a: &'a AltArgs,
    verified: &'a Verified,
    case: &'a CaseEntry,
    started: String,
) -> Result<(AltRun<'a>, Schedule), String> {
    let paths = resolve_alt_paths(a)?;
    // a host without AVX-512 has no avx512 cells (the C++ reference trees are identical by construction there)
    let trees: Vec<&'static str> =
        TREES.iter().copied().filter(|t| *t != "avx512" || verified.provenance.avx512_ok != Some(false)).collect();
    let procs = procs_for(&trees);
    let first_round = (a.batch - 1) * a.rounds + 1;
    let (schedule, schedule_text) = write_schedule(a, &paths.out, &procs, first_round)?;
    create_run_dirs(&paths)?;
    let host = read_host_facts(a);
    let run = AltRun { a, verified, case, trees, procs, paths, schedule_text, first_round, host, started };
    Ok((run, schedule))
}

fn resolve_alt_paths(a: &AltArgs) -> Result<AltPaths, String> {
    let out = a.out.clone().unwrap_or_else(|| sibling_dir(&a.dir, &format!(".alt-{}", a.case)));
    require_alt_paths(a, &out)?;
    let own_exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let kab = a.kab.clone().or_else(|| std::env::var_os("KAB").map(PathBuf::from)).unwrap_or_else(default_kab);
    if !kab.is_file() {
        return Err(format!(
            "the C++ driver {} does not exist (build tools/kernel-ab/cpp, or pass --kab / set KAB)",
            kab.display()
        ));
    }
    Ok(AltPaths { out, own_exe, kab })
}

/// The output lies outside the run directory and, with the schedule file, outside every Git checkout.
fn require_alt_paths(a: &AltArgs, out: &Path) -> Result<(), String> {
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    if abs(out).starts_with(abs(&a.dir)) || abs(&a.dir).starts_with(abs(out)) {
        return Err("--out must not contain or lie inside the KAB1 directory".to_owned());
    }
    if inside_git_checkout(out) || inside_git_checkout(&a.schedule) {
        return Err(
            "--out and --schedule must lie outside every Git checkout (generated artifacts stay out of Git)".to_owned()
        );
    }
    Ok(())
}

/// `$E2E_ROOT/build/kernel-ab/kab` (the root defaults to `$HOME/work/leleka-e2e`).
fn default_kab() -> PathBuf {
    let root = std::env::var("E2E_ROOT")
        .unwrap_or_else(|_| format!("{}/work/leleka-e2e", std::env::var("HOME").unwrap_or_default()));
    PathBuf::from(root).join("build/kernel-ab/kab")
}

/// The schedule, written BEFORE the first run and read back: the file, not the generator, drives the batch.
fn write_schedule(a: &AltArgs, out: &Path, procs: &[Proc], first_round: u32) -> Result<(Schedule, String), String> {
    let planned = make_schedule(a.seed, a.batch, a.rounds, procs);
    let text = schedule_text(a.seed, a.batch, a.rounds, &a.case, a.pin, first_round, &planned);
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    if let Some(parent) = a.schedule.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    create_new_file(&a.schedule, text.as_bytes())?;
    let schedule =
        parse_schedule(&fs::read_to_string(&a.schedule).map_err(|e| format!("{}: {e}", a.schedule.display()))?)?;
    println!(
        "schedule written to {} (sha256 {}) before the first run: {} rounds x {} processes",
        a.schedule.display(),
        sha_hex(text.as_bytes()),
        schedule.len(),
        procs.len()
    );
    Ok((schedule, text))
}

fn create_run_dirs(paths: &AltPaths) -> Result<(), String> {
    for d in [paths.records_dir(), paths.proc_dir()] {
        fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    Ok(())
}

fn read_host_facts(a: &AltArgs) -> HostFacts {
    let parent_env: Vec<(OsString, OsString)> = std::env::vars_os().collect();
    let sibling_at_start = sibling_idle(a.pin);
    let machine_role = machine_role_of(a.machine_role.as_deref());
    let (rustc_version, triple) = rustc_info();
    HostFacts { parent_env, sibling_at_start, machine_role, rustc_version, triple }
}

// ------------------------------------------------------------------------------------------------ equality phase

/// Our tree against the C++ reference .out file, per tree, in fresh processes (the kernels are not touched by timing).
pub(super) fn run_equality_phase(run: &AltRun) -> Result<BTreeMap<&'static str, Outcome>, String> {
    let eq_dir = run.paths.out.join(format!("equality-b{:04}", run.a.batch));
    let mut equality = BTreeMap::new();
    for &tree in &run.trees {
        let outcome = run_equality_tree(run, tree, &eq_dir)?;
        println!(
            "EQUALITY {} [{tree}] {}{}",
            run.a.case,
            if outcome.equal() { "EQUAL" } else { "NOT_EQUAL" },
            mismatch_detail(&outcome)
        );
        equality.insert(tree, outcome);
    }
    Ok(equality)
}

fn run_equality_tree(run: &AltRun, tree: &'static str, eq_dir: &Path) -> Result<Outcome, String> {
    let a = run.a;
    let p = Proc { imp: Impl::Rust, tree, rep: 'a' };
    let mut cmd = scrubbed_command(&run.paths.own_exe, &run.host.parent_env, &cell_env(&p));
    cmd.arg("run-tree")
        .arg(&a.dir)
        .args(["--tree", tree, "--case", &a.case, "--out"])
        .arg(eq_dir)
        .args(["--pin", &a.pin.to_string()]);
    run_cell(&mut cmd, &format!("{}/equality", p.name()))?;
    let (ours, reference) = read_ours_and_reference(eq_dir, &a.dir, run.case, tree, tree)?;
    Ok(compare_bits(&ours, &reference, run.case.tolerance.as_ref()))
}

// ------------------------------------------------------------------------------------------------ rounds

/// Runs every round of the schedule; returns the names of the round records written.
pub(super) fn run_rounds(
    run: &AltRun,
    schedule: &[(u32, Vec<Proc>)],
    equality: &BTreeMap<&'static str, Outcome>,
) -> Result<Vec<String>, String> {
    let mut ctx = batch_ctx(run, equality);
    let expect = Expect {
        manifest_sha: &run.verified.manifest_sha256,
        input_sha: &run.case.in_sha256,
        case: &run.a.case,
        pin: run.a.pin,
    };
    let mut written = Vec::new();
    for (round_no, order) in schedule {
        let done: Vec<ProcOut> =
            order.iter().map(|p| run_timed_cell(run, &expect, *round_no, p)).collect::<Result<_, _>>()?;
        if ctx.cpu_model.is_empty() {
            ctx.cpu_model = done.iter().find_map(|d| d.cpu_model.clone()).unwrap_or_else(|| "unknown model".to_owned());
            let batch_file = run.paths.out.join(format!("batch-{:04}.json", run.a.batch));
            create_new_file(&batch_file, batch_json(run, &ctx.cpu_model, equality)?.as_bytes())?;
        }
        written.extend(write_round_records(run, &ctx, *round_no, &done)?);
        println!("round {round_no} done: {}", order.iter().map(Proc::name).collect::<Vec<_>>().join(" "));
    }
    Ok(written)
}

/// What a round record needs that does not change within a batch (the CPU model is filled in after the first round).
fn batch_ctx<'a>(run: &'a AltRun, equality: &'a BTreeMap<&'static str, Outcome>) -> BatchCtx<'a> {
    BatchCtx {
        verified: run.verified,
        case: run.case,
        pin: run.a.pin,
        machine_role: run.host.machine_role.clone(),
        os: host_os(),
        cpu_model: String::new(),
        started_utc: run.started.clone(),
        rust_tool: Tool {
            compiler: "rustc".to_owned(),
            version: run.host.rustc_version.clone(),
            triple: run.host.triple.clone(),
            flags: ours_flags(),
        },
        batch: run.a.batch,
        equality,
    }
}

/// One fresh process of the round (`time` on the cell's implementation); its JSON is read back and checked.
fn run_timed_cell(run: &AltRun, expect: &Expect, round_no: u32, p: &Proc) -> Result<ProcOut, String> {
    let name = p.name();
    let file = run.paths.proc_dir().join(format!("r{round_no:05}-{name}.json"));
    let mut cmd = time_command(run, p, &file);
    let res = run_cell(&mut cmd, &name)?;
    fs::write(file.with_extension("log"), [&res.stdout[..], &res.stderr[..]].concat())
        .map_err(|e| format!("{}: {e}", file.display()))?;
    let bytes =
        fs::read(&file).map_err(|e| format!("cell {name}: its output {} was not written: {e}", file.display()))?;
    parse_proc_json(p, &bytes, expect)
}

fn time_command(run: &AltRun, p: &Proc, file: &Path) -> Command {
    let a = run.a;
    let program = if p.imp == Impl::Cpp { &run.paths.kab } else { &run.paths.own_exe };
    let mut cmd = scrubbed_command(program, &run.host.parent_env, &cell_env(p));
    cmd.arg("time")
        .args(["--run-dir"])
        .arg(&a.dir)
        .args(["--case", &a.case, "--slices", &a.slices.to_string(), "--pin", &a.pin.to_string(), "--out"])
        .arg(file);
    if let Some(ms) = a.slice_ms {
        cmd.args(["--slice-ms", &ms.to_string()]);
    }
    if let Some(b) = a.llc_bytes {
        cmd.args(["--llc-bytes", &b.to_string()]);
    }
    cmd
}

/// Writes the records of one round (never over an existing file); returns their names.
fn write_round_records(run: &AltRun, ctx: &BatchCtx, round_no: u32, done: &[ProcOut]) -> Result<Vec<String>, String> {
    let records_dir = run.paths.records_dir();
    let mut names = Vec::new();
    for (name, json) in round_records(ctx, round_no, done)? {
        create_new_file(&records_dir.join(&name), json.as_bytes())?;
        names.push(name);
    }
    Ok(names)
}
