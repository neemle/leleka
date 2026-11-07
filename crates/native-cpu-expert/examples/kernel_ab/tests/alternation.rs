//! The alternation runner (STRA-318): the schedule, its file, and the scrubbed environment of the cells.
use super::*;

/// The test the environment test starts in a child process (`--exact`).
const PROBE_CHILD: &str = "tests::alternation::env_probe_child";
/// The test the failure test starts in a child process (`--exact`).
const FAILING_CHILD: &str = "tests::alternation::failing_child";

#[test]
fn the_schedule_is_reproducible_from_the_seed() {
    let procs = procs_for(&TREES);
    let a = make_schedule(7, 1, 30, &procs);
    assert_eq!(a, make_schedule(7, 1, 30, &procs));
    assert_ne!(a, make_schedule(8, 1, 30, &procs), "another seed gives another schedule");
    assert_ne!(a, make_schedule(7, 2, 30, &procs), "another batch gives another schedule");
    assert_eq!(a.len(), 30);
    // the text round-trips through the file format and names the seed
    let header = ScheduleHeader { seed: 7, batch: 1, rounds: 30, case: "18-20-r1", pin: 9 };
    let text = schedule_text(header, 1, &a);
    assert!(text.contains("seed=7 batch=1 rounds=30 case=18-20-r1 pin=9"));
    let back = parse_schedule(&text).unwrap();
    assert_eq!(back.iter().map(|r| r.1.clone()).collect::<Vec<_>>(), a);
    assert_eq!(back[0].0, 1);
    assert_eq!(back[29].0, 30);
}

#[test]
fn the_rotation_gives_every_process_every_position_within_a_block() {
    let procs = procs_for(&TREES);
    assert_eq!(procs.len(), 8);
    let s = make_schedule(3, 1, 16, &procs);
    for block in s.chunks(8) {
        for round in block {
            let mut names: Vec<_> = round.iter().map(Proc::name).collect();
            names.sort();
            assert_eq!(names.len(), 8);
            names.dedup();
            assert_eq!(names.len(), 8, "every process exactly once per round");
        }
        for pos in 0..8 {
            let at: BTreeSet<_> = block.iter().map(|r| r[pos]).collect();
            assert_eq!(at.len(), 8, "position {pos} is taken by every process once per block of 8 rounds");
        }
    }
    // a host without AVX-512 has only the avx2 cells
    assert_eq!(procs_for(&["avx2"]).len(), 4);
}

#[test]
fn a_schedule_file_is_written_once_and_a_bad_one_is_refused() {
    let t = TempDir::new();
    let f = t.0.join("schedule.tsv");
    create_new_file(&f, b"x").unwrap();
    assert!(create_new_file(&f, b"y").unwrap_err().contains("nothing is overwritten"));
    assert_eq!(fs::read(&f).unwrap(), b"x");
    let procs = procs_for(&TREES);
    let header = ScheduleHeader { seed: 1, batch: 1, rounds: 3, case: "c", pin: 0 };
    let good = schedule_text(header, 1, &make_schedule(1, 1, 3, &procs));
    assert!(parse_schedule(&good).is_ok());
    assert!(parse_schedule("nope").is_err());
    assert!(parse_schedule(&good.replace("cpp-avx2-a", "cpp-avx2-z")).unwrap_err().contains("unknown process"));
    assert!(parse_schedule(&good.replacen("\n2\t", "\n5\t", 1)).unwrap_err().contains("does not follow"));
    // a round that names one process twice (and so lacks another) is refused
    let dup = good
        .lines()
        .map(|l| {
            if l.starts_with("2\t") {
                l.replacen("rust-avx2-b", "rust-avx2-a", 1).replacen("rust-avx2-b", "rust-avx2-a", 1)
            } else {
                l.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(parse_schedule(&dup).is_err());
}

/// The child side of the environment test: prints the managed variables it sees. Does nothing in a normal run.
#[test]
fn env_probe_child() {
    if std::env::var_os("KAB_TEST_CHILD").as_deref() != Some(std::ffi::OsStr::new("probe")) {
        return;
    }
    for (k, v) in std::env::vars() {
        if is_managed_name(&k) {
            println!("PROBE {k}={v}");
        }
    }
}

/// The child side of the failure test.
#[test]
fn failing_child() {
    if std::env::var_os("KAB_TEST_CHILD").as_deref() == Some(std::ffi::OsStr::new("fail")) {
        eprintln!("simulated kernel failure");
        std::process::exit(3);
    }
}

fn child(test: &str, mode: &str, planted: &[(&str, &str)], cell: &[(String, String)]) -> Command {
    let mut parent: Vec<(OsString, OsString)> =
        std::env::vars_os().filter(|(k, _)| !is_managed_name(&k.to_string_lossy())).collect();
    parent.push(("KAB_TEST_CHILD".into(), mode.into()));
    parent.extend(planted.iter().map(|(k, v)| ((*k).into(), (*v).into())));
    let mut c = scrubbed_command(&std::env::current_exe().unwrap(), &parent, cell);
    c.args(["--exact", test, "--nocapture", "--test-threads=1"]);
    c
}

/// Only the variables of the cell survive in a child that was planted with Strata and Leleka variables.
fn only_the_cell_survives(cell: &[(String, String)]) {
    let planted = [("STRATA_X", "planted"), ("LELEKA_Y", "planted"), ("strata_lower", "planted")];
    let out = run_cell(&mut child(PROBE_CHILD, "probe", &planted, cell), "rust-avx2-a").unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    // libtest prints "test <name> ... " before the child's own output on the same line
    let mut probes: Vec<&str> = text.lines().flat_map(|l| l.split("PROBE ").skip(1)).collect();
    probes.sort_unstable();
    assert_eq!(
        probes,
        vec!["LELEKA_CPU_POOL_PIN_HOST=off", "STRATA_FORCE_AVX2=1", "STRATA_POOL_SPIN_US=0"],
        "only the cell's variables survive:\n{text}"
    );
}

#[test]
fn environment_scrubbing_removes_a_planted_strata_variable_and_keeps_only_the_cell() {
    let cell = cell_env(&Proc { imp: Impl::Rust, tree: "avx2", rep: 'a' });
    assert_eq!(
        cell,
        vec![
            ("LELEKA_CPU_POOL_PIN_HOST".to_owned(), "off".to_owned()),
            ("STRATA_FORCE_AVX2".to_owned(), "1".to_owned()),
            ("STRATA_POOL_SPIN_US".to_owned(), "0".to_owned())
        ]
    );
    assert!(cell_env(&Proc { imp: Impl::Cpp, tree: "avx512", rep: 'b' }).is_empty());
    only_the_cell_survives(&cell);
    // the cpp avx512 cell sets nothing at all
    let mut cpp = child(PROBE_CHILD, "probe", &[("STRATA_X", "planted")], &[]);
    let out = run_cell(&mut cpp, "cpp-avx512-a").unwrap();
    assert!(!String::from_utf8_lossy(&out.stdout).contains("PROBE "));
}

#[test]
fn a_child_failure_is_reported_with_the_cell_named() {
    let e = run_cell(&mut child(FAILING_CHILD, "fail", &[], &[]), "cpp-avx2-b").unwrap_err();
    assert!(e.starts_with("cell cpp-avx2-b failed (exit 3)"), "{e}");
    assert!(e.contains("simulated kernel failure"), "{e}");
    let e = run_cell(&mut Command::new("kab-does-not-exist-318"), "rust-avx512-a").unwrap_err();
    assert!(e.starts_with("cell rust-avx512-a: cannot start"), "{e}");
}
