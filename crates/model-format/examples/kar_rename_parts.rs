//! Renames the two PLE partition names inside an existing KAR archive, in place, and back.
//!
//!   kar_rename_parts ARCHIVE old-to-new|new-to-old [--apply] [--recover] [--payload-crc] [--throttle-mib-s N]
//!
//! Without `--apply` nothing is written: the file is read once, in bounded buffers, and the report prints the SHA-256
//! it has and the SHA-256 it would have, plus the same pair for the digest of the serve extents, so both pins can be
//! committed before the file is touched. `--apply` measures the same pair first, then writes only the changed bytes
//! (100 of name and 36 of header), syncs them, reads them back, re-runs the reader over the result and re-hashes the
//! whole file to confirm the prediction it printed.
//!
//! `old-to-new` moves `per_layer_token_embd.weight#strata-part-…` to the names the reader asks for; `new-to-old`
//! moves them back, byte for byte. A rename is refused, and nothing is written, on any surprise. If an earlier
//! `--apply` was interrupted the report says so and names the state; `--recover` is the operator's word that the tool
//! may finish it, which is the one write that happens before the reader can validate the archive.
//!
//! Nothing here repacks or copies the archive: the only writes are the bytes that change.
use leleka_model_format::kar::{
    ArchiveState, Direction, Digests, Plan, PLE_PART_NAMES, PLE_PART_NAMES_LEGACY, apply, archive_sha256, digests,
    plan, verify_after,
};
use std::{
    fs::{File, OpenOptions},
    process::ExitCode,
    time::{Duration, Instant},
};

struct Options {
    path: String,
    direction: Direction,
    apply: bool,
    recover: bool,
    payload_crc: bool,
    throttle_mib_s: u64,
}

fn usage(problem: &str) -> ExitCode {
    if !problem.is_empty() {
        eprintln!("{problem}");
    }
    eprintln!(
        "usage: kar_rename_parts ARCHIVE old-to-new|new-to-old [--apply] [--recover] [--payload-crc] \
         [--throttle-mib-s N]"
    );
    if problem.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(2) }
}

fn parse_throttle(args: &mut impl Iterator<Item = String>) -> Result<u64, ExitCode> {
    match args.next().and_then(|value| value.parse().ok()).filter(|value| *value > 0) {
        Some(value) => Ok(value),
        None => Err(usage("--throttle-mib-s needs a positive number")),
    }
}

fn parse_options() -> Result<Options, ExitCode> {
    let (mut path, mut direction) = (None, None);
    let (mut apply, mut recover, mut payload_crc) = (false, false, false);
    let mut throttle_mib_s = 200u64;
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--apply" => apply = true,
            "--recover" => recover = true,
            "--payload-crc" => payload_crc = true,
            "--throttle-mib-s" => throttle_mib_s = parse_throttle(&mut args)?,
            "-h" | "--help" => return Err(usage("")),
            other if other.starts_with('-') => return Err(usage(&format!("unknown option {other}"))),
            other => {
                if path.is_none() {
                    path = Some(other.to_owned());
                } else if direction.is_none() {
                    let parsed = Direction::parse(other)
                        .ok_or_else(|| usage(&format!("direction must be old-to-new or new-to-old, not {other}")))?;
                    direction = Some(parsed);
                } else {
                    return Err(usage("one archive and one direction only"));
                }
            }
        }
    }
    let path = path.ok_or_else(|| usage("an archive path is required"))?;
    let direction = direction.ok_or_else(|| usage("a direction is required: old-to-new or new-to-old"))?;
    Ok(Options { path, direction, apply, recover, payload_crc, throttle_mib_s })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn state_line(state: ArchiveState) -> &'static str {
    match state {
        ArchiveState::Ready => "ready: both partitions carry the names this direction starts from",
        ArchiveState::AlreadyRenamed => {
            "already renamed: both partitions already carry the names this direction writes"
        }
        ArchiveState::TornHeader => {
            "TORN HEADER: the names are in one configuration but header[160..196] does not cover them"
        }
        ArchiveState::TornName => {
            "TORN NAME: one name span holds neither the name it starts from nor the name it becomes"
        }
    }
}

/// What would be written, before anything has been measured.
fn report(options: &Options, plan: &Plan) {
    println!("archive: {}", options.path);
    println!(
        "bytes={} payload_offset={} directory=[{}, +{}) names=[{}, +{}) tensors={}",
        plan.archive_bytes,
        plan.payload_offset,
        plan.directory_offset,
        plan.directory_bytes,
        plan.string_offset,
        plan.string_bytes,
        plan.tensor_count
    );
    println!("direction={} {}", options.direction.as_str(), state_line(plan.state));
    println!("legacy: {} | {}", PLE_PART_NAMES_LEGACY[0], PLE_PART_NAMES_LEGACY[1]);
    println!("pinned: {} | {}", PLE_PART_NAMES[0], PLE_PART_NAMES[1]);
    for patch in &plan.names {
        println!(
            "record {:>4}: bytes [{} +{})  {} -> {}",
            patch.record,
            patch.offset,
            patch.target.len(),
            String::from_utf8_lossy(&patch.current),
            String::from_utf8_lossy(&patch.target)
        );
    }
    println!(
        "header[160..192] directory digest {} -> {}",
        hex(&plan.header_digest_now),
        hex(&plan.header_digest_after)
    );
    println!("header[192..196] CRC-32 {:08x} -> {:08x}", plan.header_crc_now, plan.header_crc_after);
    println!("changed_bytes={}", changed_bytes(plan));
    if plan.extents.is_empty() {
        println!("serve extents: not derivable while the archive is torn, so the extents digests are not predicted");
    } else {
        let bytes: u64 = plan.extents.iter().map(|extent| extent.len).sum();
        println!("serve extents: {} extents, {bytes} bytes (a rename does not move them)", plan.extents.len());
    }
}

fn changed_bytes(plan: &Plan) -> usize {
    plan.regions.iter().map(|region| region.bytes.len()).sum()
}

/// A torn archive: what happened, and what the operator can now do about it.
fn torn_help(options: &Options, plan: &Plan) -> ExitCode {
    let opposite =
        match options.direction { Direction::OldToNew => "new-to-old", Direction::NewToOld => "old-to-new" };
    eprintln!(
        "this archive is the residue of an interrupted apply: {} name bytes and the 36 header bytes that cover them \
         are not in the same state.",
        plan.names[0].target.len() + plan.names[1].target.len()
    );
    eprintln!(
        "finish it: kar_rename_parts {} {} --apply --recover",
        options.path,
        options.direction.as_str()
    );
    eprintln!("undo it: kar_rename_parts {} {} --apply --recover", options.path, opposite);
    eprintln!(
        "--recover writes those bytes before the reader can validate the archive, which is why it is a separate word."
    );
    ExitCode::FAILURE
}

/// One bounded pass over the file: what the two outside digests are and what they become.
fn measure(options: &Options, plan: &Plan) -> Result<Digests, ExitCode> {
    let file = match File::open(&options.path) {
        Ok(file) => file,
        Err(error) => {
            eprintln!("cannot reopen {}: {error}", options.path);
            return Err(ExitCode::FAILURE);
        }
    };
    let (started, throttle) = (Instant::now(), options.throttle_mib_s);
    let mut done = 0u64;
    digests(&file, plan, |n| {
        done += n;
        let due = Duration::from_secs_f64(done as f64 / (throttle as f64 * 1_048_576.0));
        if let Some(wait) = due.checked_sub(started.elapsed()) {
            std::thread::sleep(wait);
        }
    })
    .map_err(|error| {
        eprintln!("the pass over the file failed: {error}");
        ExitCode::FAILURE
    })
    .inspect(|_| println!("read {done} bytes in {:.1}s", started.elapsed().as_secs_f64()))
}

fn print_digests(digests: &Digests) {
    println!("archive_sha256_now  = {}", hex(&digests.archive_now));
    println!("archive_sha256_after= {}", hex(&digests.archive_after));
    if let (Some(now), Some(after)) = (digests.extents_now, digests.extents_after) {
        println!("extents_sha256_now  = {}", hex(&now));
        println!("extents_sha256_after= {}", hex(&after));
        println!("const_line extents: pub const PLE_EXTENTS_SHA256: [u8; 32] = {after:?};");
    }
    println!("const_line archive: pub const ARCHIVE_SHA256_HEX: &str = \"{}\";", hex(&digests.archive_after));
}

fn main() -> ExitCode {
    let options = match parse_options() {
        Ok(options) => options,
        Err(code) => return code,
    };
    let file = match OpenOptions::new().read(true).write(options.apply).open(&options.path) {
        Ok(file) => file,
        Err(error) => {
            eprintln!("cannot open {}: {error}", options.path);
            return ExitCode::FAILURE;
        }
    };
    let plan = match plan(&file, options.direction) {
        Ok(plan) => plan,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
    report(&options, &plan);
    if matches!(plan.state, ArchiveState::TornHeader | ArchiveState::TornName) && !options.recover {
        return torn_help(&options, &plan);
    }
    if plan.state == ArchiveState::AlreadyRenamed {
        println!("\nnothing to do in this direction; run the opposite one to move them back");
        return ExitCode::SUCCESS;
    }
    let predicted = match measure(&options, &plan) {
        Ok(digests) => digests,
        Err(code) => return code,
    };
    print_digests(&predicted);
    if !options.apply {
        println!("\ndry run: nothing was written. Commit these digests, then re-run with --apply.");
        return ExitCode::SUCCESS;
    }
    if let Err(error) = apply(&file, &plan) {
        eprintln!("the write failed: {error}");
        eprintln!("the file may now be torn: re-run the dry run to see where it stands.");
        return ExitCode::FAILURE;
    }
    println!("\nwrote {} bytes and synced them", changed_bytes(&plan));
    if let Err(error) = verify_after(&file, &plan, options.payload_crc) {
        eprintln!("the reader does not accept the result: {error}");
        eprintln!("re-run the dry run to see where the file now stands.");
        return ExitCode::FAILURE;
    }
    println!("the reader accepts it: header CRC-32, directory digest and both partition names agree");
    if options.payload_crc {
        println!("every payload CRC-32 of the archive still matches");
    }
    match archive_sha256(&file, |_| {}) {
        Ok(actual) => {
            println!("archive_sha256_real = {}", hex(&actual));
            if actual == predicted.archive_after {
                println!("the file is what the dry run predicted; this is the digest to pin");
                return ExitCode::SUCCESS;
            }
            eprintln!(
                "the file hashed to {} but the dry run predicted {}",
                hex(&actual),
                hex(&predicted.archive_after)
            );
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("the file could not be re-hashed: {error}");
            ExitCode::FAILURE
        }
    }
}