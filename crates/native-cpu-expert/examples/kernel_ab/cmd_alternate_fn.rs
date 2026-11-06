//! Moved out of the parent module by STRA-338: fn cmd_alternate, fn usage.

#[allow(unused_imports)]
use super::*;

pub(super) fn cmd_alternate(args: &[String]) -> Result<ExitCode, String> {
    let a = parse_alt_args(args)?;
    let started = now_utc();
    let verified = match verify_or_exit(&a.dir) {
        Ok(v) => v,
        Err(code) => return Ok(code),
    };
    let case = find_case(&verified, &a.case)?.clone();
    let (run, schedule) = prepare_alt_run(&a, &verified, &case, started)?;
    let equality = run_equality_phase(&run)?;
    let written = run_rounds(&run, &schedule, &equality)?;
    println!(
        "ALTERNATE OK batch={} rounds={} records={} dir={}",
        a.batch,
        a.rounds,
        written.len(),
        run.paths.records_dir().display()
    );
    for (t, o) in &equality {
        println!("EQUALITY-SUMMARY {} {t} {}", a.case, if o.equal() { "EQUAL" } else { "NOT_EQUAL" });
    }
    Ok(ExitCode::SUCCESS)
}

/// The manifest entry of the case, or the error that names it.
fn find_case<'a>(verified: &'a Verified, id: &str) -> Result<&'a CaseEntry, String> {
    verified.cases.iter().find(|c| c.id == id).ok_or_else(|| format!("case {id} is not in the manifest"))
}

// ------------------------------------------------------------------------------------------------ main

pub(super) fn usage() -> ExitCode {
    eprintln!(
        "usage: kernel_ab verify D | compare D [--out R] [--pin CPU] [--machine-role NAME] [--trees avx512,avx2] | \
         run-tree D --tree T --out R [--pin CPU] [--case ID]"
    );
    eprintln!(
        "       kernel_ab time --run-dir D --case ID --slices N --pin CPU --out F.json [--slice-ms 60] \
         [--regime both|resident|streamed] [--llc-bytes B]"
    );
    eprintln!(
        "       kernel_ab alternate --run-dir D --case ID --rounds N --batch K --pin CPU --schedule FILE [--seed S] \
         [--out R] [--slices N] [--slice-ms MS] [--llc-bytes B] [--machine-role NAME] [--kab PATH]"
    );
    ExitCode::from(64)
}
