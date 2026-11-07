//! Moved out of the parent module by STRA-338: fn cmd_alternate, fn usage.

#[allow(unused_imports)]
use super::*;

pub(super) fn cmd_alternate(args: &[String]) -> Result<ExitCode, String> {
    let a = parse_alt_args(args)?;
    let started = now_utc();
    let verified = match verify_dir(&a.dir) {
        Ok(v) => v,
        Err(e) => {
            println!("{e}");
            return Ok(ExitCode::from(if e.incomplete { 2 } else { 1 }));
        }
    };
    let case = verified
        .cases
        .iter()
        .find(|c| c.id == a.case)
        .ok_or_else(|| format!("case {} is not in the manifest", a.case))?
        .clone();
    let out = a.out.clone().unwrap_or_else(|| {
        let name = a.dir.file_name().map_or_else(|| "kab1".to_owned(), |n| n.to_string_lossy().into_owned());
        a.dir.parent().unwrap_or(Path::new(".")).join(format!("{name}.alt-{}", a.case))
    });
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    if abs(&out).starts_with(abs(&a.dir)) || abs(&a.dir).starts_with(abs(&out)) {
        return Err("--out must not contain or lie inside the KAB1 directory".to_owned());
    }
    if inside_git_checkout(&out) || inside_git_checkout(&a.schedule) {
        return Err(
            "--out and --schedule must lie outside every Git checkout (generated artifacts stay out of Git)".to_owned()
        );
    }
    let own_exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let kab = a.kab.clone().or_else(|| std::env::var_os("KAB").map(PathBuf::from)).unwrap_or_else(|| {
        PathBuf::from(
            std::env::var("E2E_ROOT")
                .unwrap_or_else(|_| format!("{}/work/leleka-e2e", std::env::var("HOME").unwrap_or_default())),
        )
        .join("build/kernel-ab/kab")
    });
    if !kab.is_file() {
        return Err(format!(
            "the C++ driver {} does not exist (build tools/kernel-ab/cpp, or pass --kab / set KAB)",
            kab.display()
        ));
    }
    // a host without AVX-512 has no avx512 cells (the C++ reference trees are identical by construction there)
    let trees: Vec<&'static str> =
        TREES.iter().copied().filter(|t| *t != "avx512" || verified.provenance.avx512_ok != Some(false)).collect();
    let procs = procs_for(&trees);

    // the schedule, written BEFORE the first run and read back: the file, not the generator, drives the batch
    let first_round = (a.batch - 1) * a.rounds + 1;
    let planned = make_schedule(a.seed, a.batch, a.rounds, &procs);
    let text = schedule_text(a.seed, a.batch, a.rounds, &a.case, a.pin, first_round, &planned);
    fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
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
    let (records_dir, proc_dir) = (out.join("records"), out.join("processes"));
    for d in [&records_dir, &proc_dir] {
        fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let parent_env: Vec<(OsString, OsString)> = std::env::vars_os().collect();
    let sibling_at_start = sibling_idle(a.pin);
    let machine_role = a
        .machine_role
        .clone()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .unwrap_or_else(|| "unknown".to_owned());
    let (rustc_version, triple) = rustc_info();

    // equality phase: our tree against the C++ reference .out file, per tree, in fresh processes (the kernels are not
    // touched by timing)
    let eq_dir = out.join(format!("equality-b{:04}", a.batch));
    let mut equality: BTreeMap<&'static str, Outcome> = BTreeMap::new();
    for tree in &trees {
        let p = Proc { imp: Impl::Rust, tree, rep: 'a' };
        let mut cmd = scrubbed_command(&own_exe, &parent_env, &cell_env(&p));
        cmd.arg("run-tree")
            .arg(&a.dir)
            .args(["--tree", tree, "--case", &a.case, "--out"])
            .arg(&eq_dir)
            .args(["--pin", &a.pin.to_string()]);
        run_cell(&mut cmd, &format!("{}/equality", p.name()))?;
        let ours_name = format!("case-{}.rust-{tree}.out", a.case);
        let ours = read_out(&eq_dir.join(&ours_name), &ours_name, case.rows, tree, None).map_err(|e| e.to_string())?;
        let o = case.outs.iter().find(|o| o.tree == *tree).ok_or("missing reference out")?;
        let reference = read_out(&a.dir.join(&o.name), &o.name, case.rows, tree, Some((&o.sha256, o.bytes)))
            .map_err(|e| e.to_string())?;
        let outcome = compare_bits(&ours, &reference, case.tolerance.as_ref());
        println!(
            "EQUALITY {} [{tree}] {}{}",
            a.case,
            if outcome.equal() { "EQUAL" } else { "NOT_EQUAL" },
            outcome.first_mismatch.map_or(format!("; {} values", outcome.compared), |(i, x, y)| format!(
                "; {} of {} values differ, first at {i}: ours {x:#010x} reference {y:#010x}, max abs error {:e}",
                outcome.mismatches, outcome.compared, outcome.max_abs_error
            ))
        );
        equality.insert(tree, outcome);
    }

    let mut cpu_model = String::new();
    let batch_json = |cpu_model: String, equality: &BTreeMap<&'static str, Outcome>| -> Result<String, String> {
        let eq = equality
            .iter()
            .map(|(t, o)| {
                format!(
                    "{{\"tree\": {}, \"verdict\": \"{}\", \"mode\": \"{}\", \"compared_values\": {}, \"mismatches\": \
                    {}}}",
                    jstr(t),
                    if o.equal() { "EQUAL" } else { "NOT_EQUAL" },
                    if case.tolerance.is_some() { "tolerance" } else { "bitwise" },
                    o.compared,
                    o.mismatches
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let cells = procs
            .iter()
            .map(|p| format!("{{\"process\": {}, \"impl\": {}, \"tree\": {}, \"env_set\": {}, \"env_scrubbed\": \"every STRATA_* and LELEKA_* variable of the parent\"}}", jstr(&p.name()), jstr(p.imp.name()), jstr(p.tree), json_env(&cell_env(p).into_iter().collect())))
            .collect::<Vec<_>>()
            .join(", ");
        Ok(format!(
            "{{\n  \"format\": \"KAB1-alt\",\n  \"version\": 1,\n  \"batch\": {},\n  \"rounds\": {},\n  \
            \"first_round\": {first_round},\n  \"run_started_utc\": {},\n  \"case\": {},\n  \"run_dir\": {},\n  \
            \"manifest_sha256\": {},\n  \"input_sha256\": {},\n  \"pin\": {{\"logical_cpu\": {}, \
            \"sibling_idle_at_start\": {sibling_at_start}}},\n  \"pool\": {{\"workers\": 1}},\n  \"machine\": \
            {{\"machine_role\": {}, \"cpu_model\": {}, \"os\": {}}},\n  \"seed\": {},\n  \"schedule\": {{\"file\": {}, \
            \"sha256\": {}}},\n  \"kab\": {{\"path\": {}, \"sha256\": {}}},\n  \"rust_example\": {{\"path\": {}, \
            \"sha256\": {}}},\n  \"slices_per_regime\": {},\n  \"slice_ms\": {},\n  \"equality\": [{eq}],\n  \
            \"cells\": [{cells}],\n  \"no_statistics\": \"this file computes no class, no interval and no A/A verdict \
            (S0.10b, STRA-313)\"\n}}\n",
            a.batch,
            a.rounds,
            jstr(&started),
            jstr(&a.case),
            jstr(&a.dir.display().to_string()),
            jstr(&verified.manifest_sha256),
            jstr(&case.in_sha256),
            a.pin,
            jstr(&machine_role),
            jstr(&cpu_model),
            jstr(&host_os()),
            a.seed,
            jstr(&a.schedule.display().to_string()),
            jstr(&sha_hex(text.as_bytes())),
            jstr(&kab.display().to_string()),
            jstr(&file_sha(&kab)?),
            jstr(&own_exe.display().to_string()),
            jstr(&file_sha(&own_exe)?),
            a.slices,
            a.slice_ms.map_or("null".to_owned(), |m| jnum(m, 1))
        ))
    };

    let expect =
        Expect { manifest_sha: &verified.manifest_sha256, input_sha: &case.in_sha256, case: &a.case, pin: a.pin };
    let mut ctx = BatchCtx {
        verified: &verified,
        case: &case,
        pin: a.pin,
        machine_role: machine_role.clone(),
        os: host_os(),
        cpu_model: String::new(),
        started_utc: started.clone(),
        rust_tool: Tool { compiler: "rustc".to_owned(), version: rustc_version, triple, flags: ours_flags() },
        batch: a.batch,
        equality: &equality,
    };
    let mut written = Vec::new();
    for (round_no, order) in &schedule {
        let mut done: Vec<ProcOut> = Vec::new();
        for p in order {
            let name = p.name();
            let file = proc_dir.join(format!("r{round_no:05}-{name}.json"));
            let mut cmd = scrubbed_command(if p.imp == Impl::Cpp { &kab } else { &own_exe }, &parent_env, &cell_env(p));
            cmd.arg("time")
                .args(["--run-dir"])
                .arg(&a.dir)
                .args(["--case", &a.case, "--slices", &a.slices.to_string(), "--pin", &a.pin.to_string(), "--out"])
                .arg(&file);
            if let Some(ms) = a.slice_ms {
                cmd.args(["--slice-ms", &ms.to_string()]);
            }
            if let Some(b) = a.llc_bytes {
                cmd.args(["--llc-bytes", &b.to_string()]);
            }
            let res = run_cell(&mut cmd, &name)?;
            fs::write(file.with_extension("log"), [&res.stdout[..], &res.stderr[..]].concat())
                .map_err(|e| format!("{}: {e}", file.display()))?;
            let bytes = fs::read(&file)
                .map_err(|e| format!("cell {name}: its output {} was not written: {e}", file.display()))?;
            done.push(parse_proc_json(p, &bytes, &expect)?);
        }
        if cpu_model.is_empty() {
            cpu_model = done.iter().find_map(|d| d.cpu_model.clone()).unwrap_or_else(|| "unknown model".to_owned());
            ctx.cpu_model = cpu_model.clone();
            create_new_file(
                &out.join(format!("batch-{:04}.json", a.batch)),
                batch_json(cpu_model.clone(), &equality)?.as_bytes(),
            )?;
        }
        for (name, json) in round_records(&ctx, *round_no, &done)? {
            create_new_file(&records_dir.join(&name), json.as_bytes())?;
            written.push(name);
        }
        println!("round {round_no} done: {}", order.iter().map(Proc::name).collect::<Vec<_>>().join(" "));
    }
    println!(
        "ALTERNATE OK batch={} rounds={} records={} dir={}",
        a.batch,
        a.rounds,
        written.len(),
        records_dir.display()
    );
    for (t, o) in &equality {
        println!("EQUALITY-SUMMARY {} {t} {}", a.case, if o.equal() { "EQUAL" } else { "NOT_EQUAL" });
    }
    Ok(ExitCode::SUCCESS)
}

// ------------------------------------------------------------------------------------------------ main

pub(super) fn usage() -> ExitCode {
    eprintln!(
        "usage: kernel_ab verify D | compare D [--out R] [--pin CPU] [--machine-role NAME] [--trees avx512,avx2] | \
        run-tree D --tree T --out R [--pin CPU] [--case ID]"
    );
    eprintln!(
        "       kernel_ab time --run-dir D --case ID --slices N --pin CPU --out F.json [--slice-ms 60] [--regime \
        both|resident|streamed] [--llc-bytes B]"
    );
    eprintln!(
        "       kernel_ab alternate --run-dir D --case ID --rounds N --batch K --pin CPU --schedule FILE [--seed S] \
        [--out R] [--slices N] [--slice-ms MS] [--llc-bytes B] [--machine-role NAME] [--kab PATH]"
    );
    ExitCode::from(64)
}
