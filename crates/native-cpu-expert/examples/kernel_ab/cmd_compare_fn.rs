//! Moved out of the parent module by STRA-338: fn cmd_compare, impl Flags, fn mono_ns, fn core_ghz, fn median_of, fn
//! percentile_of ....

#[allow(unused_imports)]
use super::*;

/// What `compare` knows once the directory is verified and the output directory is chosen.
struct ComparePlan<'a> {
    opts: &'a Options,
    verified: Verified,
    out: PathBuf,
    records: PathBuf,
    exe: PathBuf,
    parent_env: Vec<(OsString, OsString)>,
    started: String,
    machine_role: String,
    rustc_version: String,
    triple: String,
}

/// How the process of one tree ended.
enum TreeRun {
    /// It ran; these are the `REPORT` lines it printed.
    Ran(Vec<String>),
    /// This host has no AVX-512 and the manifest says so: the tree is not run.
    Skipped,
    Failed,
}

pub(super) fn cmd_compare(dir: &Path, opts: &Options) -> Result<ExitCode, String> {
    let started = now_utc();
    let verified = match verify_or_exit(dir) {
        Ok(v) => v,
        Err(code) => return Ok(code),
    };
    println!(
        "KAB1 directory verified: {} files, {} cases, manifest sha256 {}",
        verified.file_count,
        verified.cases.len(),
        verified.manifest_sha256
    );
    let out = opts.out.clone().unwrap_or_else(|| sibling_dir(dir, ".rust"));
    require_fresh_out_dir(dir, &out)?;
    let records = out.join("records");
    fs::create_dir_all(&records).map_err(|e| format!("{}: {e}", records.display()))?;
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let parent_env: Vec<(OsString, OsString)> = std::env::vars_os().collect();
    let machine_role = machine_role_of(opts.machine_role.as_deref());
    let (rustc_version, triple) = rustc_info();
    let plan =
        ComparePlan { opts, verified, out, records, exe, parent_env, started, machine_role, rustc_version, triple };
    run_compare_trees(&plan)
}

/// `<dir's parent>/<dir's name><suffix>`: the default output directory next to the run directory.
pub(super) fn sibling_dir(dir: &Path, suffix: &str) -> PathBuf {
    let name = dir.file_name().map_or_else(|| "kab1".to_owned(), |n| n.to_string_lossy().into_owned());
    dir.parent().unwrap_or(Path::new(".")).join(format!("{name}{suffix}"))
}

/// The output directory neither contains nor lies inside the run directory and is absent or empty.
fn require_fresh_out_dir(dir: &Path, out: &Path) -> Result<(), String> {
    if out.starts_with(dir) || dir.starts_with(out) {
        return Err("--out must not contain or lie inside the KAB1 directory".to_owned());
    }
    if out.exists() && fs::read_dir(out).map_err(|e| format!("{}: {e}", out.display()))?.next().is_some() {
        return Err(format!("{} exists and is not empty (nothing is overwritten or deleted)", out.display()));
    }
    Ok(())
}

/// The machine role: the given name, else the host name from the environment, else `unknown`.
pub(super) fn machine_role_of(given: Option<&str>) -> String {
    given
        .map(str::to_owned)
        .or_else(|| std::env::var("HOSTNAME").ok())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .unwrap_or_else(|| "unknown".to_owned())
}

/// The tree with this name from `TREES` (`avx2` for a name that is not one).
fn static_tree(tree: &str) -> &'static str {
    TREES.iter().find(|t| **t == tree).copied().unwrap_or("avx2")
}

fn run_compare_trees(plan: &ComparePlan) -> Result<ExitCode, String> {
    let (mut all_equal, mut cells) = (true, 0usize);
    for tree in &plan.opts.trees {
        let sibling = sibling_idle(plan.opts.pin);
        let report = match run_tree_process(plan, tree)? {
            TreeRun::Ran(report) => report,
            TreeRun::Skipped => continue,
            TreeRun::Failed => return Ok(ExitCode::from(1)),
        };
        println!(
            "tree {tree}: {}",
            report.iter().find(|l| l.starts_with("cpu: process kernel family")).map_or("", String::as_str)
        );
        for c in &plan.verified.cases {
            all_equal &= compare_case(plan, tree, c, &report, sibling)?;
            cells += 1;
        }
    }
    println!(
        "compared {cells} cells; records in {}; {}",
        plan.records.display(),
        if all_equal { "ALL EQUAL" } else { "NOT ALL EQUAL" }
    );
    Ok(if all_equal && cells > 0 { ExitCode::SUCCESS } else { ExitCode::from(1) })
}

/// Runs `run-tree` for one tree in a fresh process and says how it ended; a skip or a failure is reported here.
fn run_tree_process(plan: &ComparePlan, tree: &str) -> Result<TreeRun, String> {
    let probe = Proc { imp: Impl::Rust, tree: static_tree(tree), rep: 'a' };
    let mut cmd = scrubbed_command(&plan.exe, &plan.parent_env, &cell_env(&probe));
    cmd.arg("run-tree").arg(&plan.verified.dir).args(["--tree", tree, "--out"]).arg(&plan.out);
    cmd.args(["--pin", &plan.opts.pin.to_string()]);
    let res = cmd.output().map_err(|e| format!("cannot start the {tree} process: {e}"))?;
    let stdout = String::from_utf8_lossy(&res.stdout).into_owned();
    let report: Vec<String> = stdout.lines().filter_map(|l| l.strip_prefix("REPORT ")).map(str::to_owned).collect();
    match res.status.code() {
        Some(0) => Ok(TreeRun::Ran(report)),
        Some(3) if tree == "avx512" && plan.verified.provenance.avx512_ok == Some(false) => {
            println!(
                "tree avx512: SKIPPED, this host has no AVX-512 (manifest avx512_ok=false; the reference trees are \
                 identical by construction)"
            );
            Ok(TreeRun::Skipped)
        }
        code => {
            eprint!("{}", String::from_utf8_lossy(&res.stderr));
            println!("tree {tree}: the Rust process failed (exit {code:?})");
            Ok(TreeRun::Failed)
        }
    }
}

/// Our output against the reference for one case: prints the verdict line, writes the record; true when equal.
fn compare_case(
    plan: &ComparePlan,
    tree: &str,
    c: &CaseEntry,
    report: &[String],
    sibling: bool,
) -> Result<bool, String> {
    let (ours, reference) = read_ours_and_reference(&plan.out, &plan.verified.dir, c, tree, static_tree(tree))?;
    let outcome = compare_bits(&ours, &reference, c.tolerance.as_ref());
    println!("case {} [{tree}] {}{}", c.id, compare_label(c, &outcome), mismatch_detail(&outcome));
    let record = record_json(&compare_record_input(plan, tree, c, report, sibling, &outcome));
    let path = plan.records.join(format!("case-{}.{tree}.record.json", c.id));
    fs::write(&path, record).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(outcome.equal())
}

/// Reads our `.out` file of the case from `ours_dir` and the C++ reference from `ref_dir` (checked against the
/// manifest). `lookup` names the tree whose reference file is taken.
pub(super) fn read_ours_and_reference(
    ours_dir: &Path,
    ref_dir: &Path,
    c: &CaseEntry,
    tree: &str,
    lookup: &str,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let ours_name = format!("case-{}.rust-{tree}.out", c.id);
    let ours = read_out(&ours_dir.join(&ours_name), &ours_name, c.rows, tree, None).map_err(|e| e.to_string())?;
    let o = c.outs.iter().find(|o| o.tree == lookup).ok_or("missing reference out")?;
    let reference = read_out(&ref_dir.join(&o.name), &o.name, c.rows, tree, Some((&o.sha256, o.bytes)))
        .map_err(|e| e.to_string())?;
    Ok((ours, reference))
}

fn compare_label(c: &CaseEntry, outcome: &Outcome) -> String {
    match (&c.tolerance, outcome.equal()) {
        (None, true) => "bitwise EQUAL".to_owned(),
        (None, false) => "bitwise NOT EQUAL".to_owned(),
        (Some(t), eq) => format!(
            "{} within tolerance {:e} (metric {TOLERANCE_METRIC}; basis: {})",
            if eq { "EQUAL" } else { "NOT EQUAL" },
            t.value,
            t.basis
        ),
    }
}

/// What differs, or how many values were compared when nothing does.
pub(super) fn mismatch_detail(o: &Outcome) -> String {
    match o.first_mismatch {
        Some((i, a, b)) => format!(
            "; {} of {} values differ, first at {i}: ours {a:#010x} reference {b:#010x}, max abs error {:e}",
            o.mismatches, o.compared, o.max_abs_error
        ),
        None => format!("; {} values", o.compared),
    }
}

fn compare_record_input<'a>(
    plan: &'a ComparePlan,
    tree: &str,
    c: &'a CaseEntry,
    report: &[String],
    sibling: bool,
    outcome: &'a Outcome,
) -> RecordInput<'a> {
    let run_id = &plan.verified.provenance.run_id;
    RecordInput {
        record_id: format!("kab1-{run_id}-{}-{tree}-{}", c.id, plan.started.replace([':', '-'], "")),
        created_utc: now_utc(),
        run_started_utc: plan.started.clone(),
        machine_role: plan.machine_role.clone(),
        cpu_model: cpu_model_of(report),
        os: host_os(),
        ours_compiler: "rustc".to_owned(),
        ours_version: plan.rustc_version.clone(),
        ours_triple: plan.triple.clone(),
        ours_flags: ours_flags(),
        tree: static_tree(tree),
        verified: &plan.verified,
        case: c,
        pin_cpu: plan.opts.pin,
        sibling_idle: sibling,
        outcome,
    }
}

impl Flags {
    pub(super) fn parse(args: &[String], known: &[&str]) -> Result<Self, String> {
        let mut items: Vec<(String, String)> = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let name = a.strip_prefix("--").ok_or_else(|| format!("unexpected argument {a}"))?;
            if !known.contains(&name) {
                return Err(format!("unknown option {a}"));
            }
            if items.iter().any(|(k, _)| k == name) {
                return Err(format!("option {a} given twice"));
            }
            let v = it.next().ok_or_else(|| format!("{a} needs a value"))?;
            items.push((name.to_owned(), v.clone()));
        }
        Ok(Self(items))
    }
    pub(super) fn get(&self, k: &str) -> Option<&str> {
        self.0.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }
    pub(super) fn req(&self, k: &str) -> Result<&str, String> {
        self.get(k).ok_or_else(|| format!("--{k} is required"))
    }
    pub(super) fn number<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>, String> {
        self.get(k).map(|v| v.parse::<T>().map_err(|_| format!("--{k} {v:?} is not a valid number"))).transpose()
    }
    /// A number that must be given: `--k` missing is an error.
    pub(super) fn need_number<T: std::str::FromStr>(&self, k: &str) -> Result<T, String> {
        self.number::<T>(k)?.ok_or_else(|| format!("--{k} is required"))
    }
    /// The `--case` value, which must be a plain identifier.
    pub(super) fn case_id(&self) -> Result<String, String> {
        let case = self.req("case")?.to_owned();
        if !valid_id(&case) {
            return Err(format!("--case {case:?} is not a plain identifier"));
        }
        Ok(case)
    }
}

pub(super) fn mono_ns() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// The core clock in GHz from a chain of dependent steps (safe code: the C++ chain of dependent adds needs inline
/// assembly). A plain chain of multiplies by an opaque constant is folded by LLVM (measured: 175 GHz), so every step
/// also xors in a shifted copy of the running value, which no reassociation can remove.
pub(super) fn core_ghz() -> f64 {
    let k = std::hint::black_box(0x9E37_79B9_7F4A_7C15u64 | 1);
    let mut x = std::hint::black_box(1u64);
    let n = 1_000_000u64;
    let t0 = mono_ns();
    for _ in 0..n {
        x = x.wrapping_mul(k) ^ (x >> 17);
        x = x.wrapping_mul(k) ^ (x >> 17);
        x = x.wrapping_mul(k) ^ (x >> 17);
        x = x.wrapping_mul(k) ^ (x >> 17);
    }
    let dt = mono_ns().saturating_sub(t0).max(1);
    std::hint::black_box(x);
    CHAIN_STEP_CYCLES * 4.0 * n as f64 / dt as f64
}

pub(super) fn median_of(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// Nearest-rank percentile of raw slice values (a description of the slices, not an inference).
pub(super) fn percentile_of(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() - 1) as f64 * p).round() as usize]
}

pub(super) fn jnum(v: f64, decimals: usize) -> String {
    if v.is_finite() { format!("{v:.decimals$}") } else { "null".to_owned() }
}

pub(super) fn read_text(path: &str) -> String {
    fs::read_to_string(path).map(|s| s.trim().to_owned()).unwrap_or_default()
}

pub(super) fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut v = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
            v.extend(a..=b);
        }
    }
    v
}

pub(super) fn parse_size(s: &str) -> u64 {
    let digits: String = s.chars().take_while(char::is_ascii_digit).collect();
    let n = digits.parse::<u64>().unwrap_or(0);
    match s[digits.len()..].chars().next() {
        Some('K' | 'k') => n << 10,
        Some('M' | 'm') => n << 20,
        Some('G' | 'g') => n << 30,
        _ => n,
    }
}
