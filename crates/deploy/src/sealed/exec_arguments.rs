//! The portable parts of `leleka seal-exec`: the sparse serve extents, the argument parser and the descriptor
//! substitution.

use super::{PLACEHOLDER, SealExecPlan};

/// The page-aligned ranges of the archive file at `kar` that the serve path reads, from its header and directory (about
/// a megabyte of reads, none of the payload). Refuses a file that is not a valid KAR archive of `expect_bytes`.
pub fn archive_serve_extents(
    kar: &std::path::Path,
    expect_bytes: u64,
) -> Result<Vec<leleka_model_format::kar::Extent>, String> {
    use leleka_model_format::kar::{KarInspection, PLE_PART_NAMES};
    let file =
        std::fs::File::open(kar).map_err(|e| format!("cannot open {}: {e}", kar.display()))?;
    let inspection = KarInspection::inspect(file)
        .map_err(|e| format!("{} is not a valid KAR archive: {e}", kar.display()))?;
    if inspection.summary().archive_bytes != expect_bytes {
        return Err(format!(
            "{} has {} bytes, expected {expect_bytes}",
            kar.display(),
            inspection.summary().archive_bytes
        ));
    }
    inspection
        .serve_reads(&PLE_PART_NAMES)
        .map(|reads| reads.extents)
        .map_err(|e| format!("cannot derive the sparse extents of {}: {e}", kar.display()))
}

const SEAL_EXEC_USAGE: &str = concat!(
    "usage: leleka seal-exec --file PATH [--expect-bytes N] [--sparse-ple] ",
    "-- COMMAND ARG... ({FD} marks the sealed descriptor)"
);

/// `--file PATH [--expect-bytes N] [--sparse-ple] -- COMMAND ARG...`
pub fn parse_seal_exec(args: &[String]) -> Result<SealExecPlan, String> {
    let usage = SEAL_EXEC_USAGE;
    let (mut file, mut expect_bytes, mut sparse_ple) = (None, None, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--" => break,
            "--file" => file = Some(path_value(args, &mut i)?),
            "--expect-bytes" => expect_bytes = Some(bytes_value(args, &mut i)?),
            "--sparse-ple" => sparse_ple = true,
            _ => return Err(usage.into()),
        }
        i += 1;
    }
    let command = seal_command(args, i)?;
    Ok(SealExecPlan {
        file: file.ok_or(usage)?,
        expect_bytes,
        sparse_ple,
        command,
    })
}

/// The value of `--file`: the next argument, which must not be empty.
fn path_value(args: &[String], i: &mut usize) -> Result<std::path::PathBuf, String> {
    *i += 1;
    args.get(*i)
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .ok_or_else(|| SEAL_EXEC_USAGE.to_owned())
}

/// The value of `--expect-bytes`: the next argument, a number of bytes.
fn bytes_value(args: &[String], i: &mut usize) -> Result<u64, String> {
    *i += 1;
    args.get(*i)
        .and_then(|v| v.parse::<u64>().ok())
        .ok_or_else(|| SEAL_EXEC_USAGE.to_owned())
}

/// The command after the `--` at `args[i]`, which must be there and not empty.
fn seal_command(args: &[String], i: usize) -> Result<Vec<String>, String> {
    let command: Vec<String> = args.get(i + 1..).unwrap_or_default().to_vec();
    if args.get(i).map(String::as_str) != Some("--") || command.is_empty() {
        return Err(SEAL_EXEC_USAGE.into());
    }
    Ok(command)
}

/// Replace every `{FD}` in `args`.
pub fn substitute(args: &[String], number: i32) -> Vec<String> {
    args.iter()
        .map(|arg| arg.replace(PLACEHOLDER, &number.to_string()))
        .collect()
}
