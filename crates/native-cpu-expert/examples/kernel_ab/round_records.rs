//! Functions: `aa_equality_block`, `alt_rounds_batch`, `alt_case_slices`, `alt_counts` and 4 more. Defines `AltCounts`.
//! Split out of `kernel_ab` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

mod records;
pub(super) use records::round_records;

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
