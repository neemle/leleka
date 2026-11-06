//! Production launcher for `leleka-inference --kar-archive-fd`: copy one file into an irreversibly sealed
//! `memfd`, then replace this process with a command that inherits it.
//!
//! ```text
//! leleka-seal-exec --file PATH [--expect-bytes N] -- COMMAND ARG... {FD} ...
//! ```
//!
//! Every `{FD}` argument is replaced by the descriptor number. The descriptor is created without
//! close-on-exec, carries the `WRITE | GROW | SHRINK | SEAL` seals, and is the only thing this tool leaves
//! behind: the command, not the archive path, is what the operator audits. The whole file lives in RAM
//! (shmem) for as long as a process holds the descriptor. No Python is involved.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("leleka-seal-exec: sealed memfd archives require Linux");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
const HELP: &str = concat!(
    "leleka-seal-exec --file PATH [--expect-bytes N] -- COMMAND ARG... ",
    "({FD} in an argument is replaced by the sealed descriptor number)"
);

#[cfg(target_os = "linux")]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!("{HELP}");
        return;
    }
    match linux::run(&args) {
        Ok(never) => match never {},
        Err(error) => {
            eprintln!("leleka-seal-exec: {error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, fcntl_get_seals, memfd_create};
    use std::{
        convert::Infallible,
        fs::File,
        io::{Read, Write},
        os::{fd::AsRawFd, unix::process::CommandExt},
        path::PathBuf,
        process::Command,
    };

    pub const SEALS: SealFlags = SealFlags::from_bits_truncate(
        SealFlags::WRITE.bits()
            | SealFlags::GROW.bits()
            | SealFlags::SHRINK.bits()
            | SealFlags::SEAL.bits(),
    );
    const PLACEHOLDER: &str = "{FD}";
    const CHUNK: usize = 16 << 20;

    pub struct Plan {
        pub file: PathBuf,
        pub expect_bytes: Option<u64>,
        pub command: Vec<String>,
    }

    pub fn parse(args: &[String]) -> Result<Plan, String> {
        let mut file = None;
        let mut expect_bytes = None;
        let mut index = 0;
        while index < args.len() {
            match args[index].as_str() {
                "--file" if file.is_none() => {
                    file = Some(PathBuf::from(
                        args.get(index + 1).ok_or("--file needs a path")?,
                    ));
                    index += 2;
                }
                "--expect-bytes" if expect_bytes.is_none() => {
                    expect_bytes = Some(byte_pin(args.get(index + 1))?);
                    index += 2;
                }
                "--" => return finish_plan(file, expect_bytes, &args[index + 1..]),
                other => return Err(format!("unexpected argument {other:?}")),
            }
        }
        Err("missing -- before the command".into())
    }

    /// The operand of `--expect-bytes`: a positive integer.
    fn byte_pin(operand: Option<&String>) -> Result<u64, String> {
        operand
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| "--expect-bytes needs a positive integer".into())
    }

    /// The plan, once the `--` separator and the command behind it are in.
    fn finish_plan(
        file: Option<PathBuf>,
        expect_bytes: Option<u64>,
        command: &[String],
    ) -> Result<Plan, String> {
        let command = command.to_vec();
        if command.is_empty() || !command.iter().any(|arg| arg.contains(PLACEHOLDER)) {
            return Err("the command must be given after -- and use {FD} at least once".into());
        }
        Ok(Plan {
            file: file.ok_or("--file is required")?,
            expect_bytes,
            command,
        })
    }

    /// Copy `source` into a new sealed memfd. `expect_bytes` pins the exact length.
    pub fn sealed_copy(source: &mut File, expect_bytes: Option<u64>) -> Result<File, String> {
        let length = checked_length(source, expect_bytes)?;
        let memory = copy_into_memfd(source, length)?;
        seal(&memory)?;
        Ok(memory)
    }

    /// The length of the regular file `source`, which must equal `expect_bytes` when given.
    fn checked_length(source: &File, expect_bytes: Option<u64>) -> Result<u64, String> {
        let metadata = source
            .metadata()
            .map_err(|e| format!("cannot inspect the file: {e}"))?;
        if !metadata.is_file() {
            return Err("the archive must be a regular file".into());
        }
        if let Some(expected) = expect_bytes
            && metadata.len() != expected
        {
            return Err(format!(
                "the file has {} bytes, expected {expected}",
                metadata.len()
            ));
        }
        Ok(metadata.len())
    }

    /// Copy all of `source` (`length` bytes at the time of the check) into a fresh, still unsealed memfd.
    fn copy_into_memfd(source: &mut File, length: u64) -> Result<File, String> {
        // No MFD_CLOEXEC: the descriptor must survive the exec. Sealing needs MFD_ALLOW_SEALING.
        let fd = memfd_create("leleka-sealed-archive", MemfdFlags::ALLOW_SEALING)
            .map_err(|e| format!("memfd_create failed: {e}"))?;
        let mut memory = File::from(fd);
        let mut buffer = vec![0u8; CHUNK];
        let mut copied = 0u64;
        loop {
            let count = source
                .read(&mut buffer)
                .map_err(|e| format!("read failed: {e}"))?;
            if count == 0 {
                break;
            }
            memory
                .write_all(&buffer[..count])
                .map_err(|e| format!("write to memfd failed: {e}"))?;
            copied += count as u64;
        }
        if copied != length {
            return Err("the file changed while it was being copied".into());
        }
        Ok(memory)
    }

    /// Add every seal and check that the kernel applied all of them.
    fn seal(memory: &File) -> Result<(), String> {
        fcntl_add_seals(memory, SEALS).map_err(|e| format!("sealing failed: {e}"))?;
        if !fcntl_get_seals(memory)
            .map_err(|e| format!("cannot read seals: {e}"))?
            .contains(SEALS)
        {
            return Err("the kernel did not apply every seal".into());
        }
        Ok(())
    }

    pub fn run(args: &[String]) -> Result<Infallible, String> {
        let plan = parse(args)?;
        let mut source =
            File::open(&plan.file).map_err(|e| format!("cannot open the file: {e}"))?;
        let started = std::time::Instant::now();
        let memory = sealed_copy(&mut source, plan.expect_bytes)?;
        drop(source);
        let number = memory.as_raw_fd();
        if number < 3 {
            // A closed stdio slot would hand out 0..=2, which the consumer rejects and a child would treat as stdio.
            return Err(
                "the sealed descriptor landed on a standard stream; start with stdio open".into(),
            );
        }
        eprintln!(
            "leleka-seal-exec: sealed memfd fd={number} bytes={} in {:.1}s",
            memory.metadata().map(|m| m.len()).unwrap_or(0),
            started.elapsed().as_secs_f32()
        );
        let arguments: Vec<String> = plan.command[1..]
            .iter()
            .map(|arg| arg.replace(PLACEHOLDER, &number.to_string()))
            .collect();
        let error = Command::new(&plan.command[0]).args(arguments).exec();
        // `memory` stays open across a successful exec by design; only a failed exec returns here.
        Err(format!("cannot execute {:?}: {error}", plan.command[0]))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{
            io::{Seek, SeekFrom},
            os::unix::fs::MetadataExt,
        };

        fn temp_file(name: &str, bytes: &[u8]) -> (PathBuf, File) {
            let path = std::env::temp_dir()
                .join(format!("leleka-seal-exec-{}-{name}", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap();
            (path, file)
        }

        fn strings(items: &[&str]) -> Vec<String> {
            items.iter().map(|item| item.to_string()).collect()
        }

        #[test]
        fn copy_is_sealed_exact_and_unlinked() {
            let payload: Vec<u8> = (0..70_000u32).map(|n| (n % 251) as u8).collect();
            let (path, mut file) = temp_file("copy", &payload);
            let mut sealed = sealed_copy(&mut file, Some(payload.len() as u64)).unwrap();
            let meta = sealed.metadata().unwrap();
            // What leleka-inference's open_sealed_archive_fd demands: regular, unlinked, pinned size, all four seals.
            assert!(meta.is_file() && meta.nlink() == 0 && meta.len() == payload.len() as u64);
            assert!(fcntl_get_seals(&sealed).unwrap().contains(SEALS));
            sealed.seek(SeekFrom::Start(0)).unwrap();
            let mut back = Vec::new();
            sealed.read_to_end(&mut back).unwrap();
            assert_eq!(back, payload);
            // Sealed: neither a write nor growth nor shrinking is possible any more.
            assert!(sealed.write(b"x").is_err());
            assert!(sealed.set_len(1).is_err());
            assert!(sealed.set_len(payload.len() as u64 + 1).is_err());
            // The descriptor is inheritable (no close-on-exec).
            let flags = rustix::io::fcntl_getfd(&sealed).unwrap();
            assert!(!flags.contains(rustix::io::FdFlags::CLOEXEC));
            std::fs::remove_file(path).unwrap();
        }

        #[test]
        fn length_pin_and_non_files_are_refused() {
            let (path, mut file) = temp_file("pin", b"abc");
            assert!(sealed_copy(&mut file, Some(4)).is_err());
            assert!(sealed_copy(&mut file, Some(3)).is_ok());
            std::fs::remove_file(path).unwrap();
            let mut directory = File::open(std::env::temp_dir()).unwrap();
            assert!(sealed_copy(&mut directory, None).is_err());
        }

        #[test]
        fn arguments_need_file_separator_and_placeholder() {
            let plan = parse(&strings(&[
                "--file",
                "/a",
                "--expect-bytes",
                "7",
                "--",
                "cmd",
                "--fd",
                "{FD}",
            ]))
            .unwrap();
            assert_eq!(
                (plan.file, plan.expect_bytes),
                (PathBuf::from("/a"), Some(7))
            );
            assert_eq!(plan.command, strings(&["cmd", "--fd", "{FD}"]));
            for bad in [
                strings(&["--", "cmd", "{FD}"]),
                strings(&["--file", "/a", "--", "cmd"]),
                strings(&["--file", "/a", "cmd", "{FD}"]),
                strings(&["--file", "/a", "--expect-bytes", "0", "--", "cmd", "{FD}"]),
                strings(&["--file", "/a", "--file", "/b", "--", "cmd", "{FD}"]),
                strings(&["--file", "/a", "--"]),
            ] {
                assert!(parse(&bad).is_err(), "{bad:?}");
            }
        }

        #[test]
        fn exec_hands_the_sealed_descriptor_to_the_child() {
            // The child reads the descriptor through /proc, as leleka-inference does.
            let (path, _file) = temp_file("exec", b"payload-through-exec");
            let exe = std::env::current_exe().unwrap();
            // Re-run this test binary as the launcher: the exec'd `sh` cats /proc/self/fd/N.
            let output = Command::new(exe)
                .env("LELEKA_SEAL_EXEC_TEST_LAUNCH", path.to_str().unwrap())
                .env("LELEKA_SEAL_EXEC_TEST_SCRIPT", "cat /proc/self/fd/{FD}")
                .args([
                    "--exact",
                    "linux::tests::launch_child",
                    "--nocapture",
                    "--include-ignored",
                ])
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&output.stdout);
            assert!(
                text.contains("payload-through-exec"),
                "{text} / {}",
                String::from_utf8_lossy(&output.stderr)
            );
            std::fs::remove_file(path).unwrap();
        }

        /// Launched only by the test above (it replaces the test process with `sh -c`).
        #[test]
        #[ignore]
        fn launch_child() {
            let Ok(path) = std::env::var("LELEKA_SEAL_EXEC_TEST_LAUNCH") else {
                return;
            };
            let script = std::env::var("LELEKA_SEAL_EXEC_TEST_SCRIPT").unwrap();
            let args = strings(&["--file", &path, "--", "sh", "-c", &script]);
            let error = run(&args).unwrap_err();
            panic!("{error}");
        }
    }
}
