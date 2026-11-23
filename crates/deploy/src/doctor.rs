//! What `leleka doctor` concludes: for each thing the native route needs, whether it is there, and when it is not, the
//! one command that fixes it. Pure over plain inputs, so the advice is unit-tested.
use crate::{
    layout::{MTP_FILES, Paths},
    profile::{ARCHIVE_BYTES, SHARD_BYTES},
};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub what: &'static str,
    /// Empty when the item is fine.
    pub missing: Vec<String>,
    /// The command that fixes it (None when fine).
    pub fix: Option<String>,
}

impl Finding {
    pub fn ok(&self) -> bool {
        self.missing.is_empty()
    }
}

/// What is wrong with the model volume `paths.dirs.assets`, one line per missing or wrong file.
pub fn volume_missing(paths: &Paths) -> Vec<String> {
    let mut missing = Vec::new();
    for (index, expected) in SHARD_BYTES.iter().enumerate() {
        let path = paths.shard(index);
        match file_size(&path) {
            Some(len) if len == *expected => {}
            Some(len) => missing.push(format!(
                "{} has {len} bytes, expected {expected}",
                path.display()
            )),
            None => missing.push(format!("{} is missing", path.display())),
        }
    }
    missing.extend(archive_problem(paths));
    if file_size(&paths.kar_provenance()).is_none() {
        missing.push(format!("{} is missing", paths.kar_provenance().display()));
    }
    for name in MTP_FILES {
        if file_size(&paths.mtp_pack().join(name)).is_none_or(|len| len == 0) {
            missing.push(format!(
                "{} is missing",
                paths.mtp_pack().join(name).display()
            ));
        }
    }
    missing
}

/// The size of a regular file.
fn file_size(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len())
}

/// What is wrong with the archive file, if anything (an archive left inside `model\` is named as such).
fn archive_problem(paths: &Paths) -> Option<String> {
    match file_size(&paths.kar()) {
        Some(len) if len == ARCHIVE_BYTES => None,
        Some(len) => Some(format!(
            "{} has {len} bytes, expected {ARCHIVE_BYTES}",
            paths.kar().display()
        )),
        None => {
            let misplaced = paths.model_dir().join(crate::layout::KAR_NAME);
            if misplaced.is_file() {
                Some(format!(
                    "{} is inside model\\; it must be at the root of the volume",
                    misplaced.display()
                ))
            } else {
                Some(format!("{} is missing", paths.kar().display()))
            }
        }
    }
}

/// The pinned expert profile is at `data/expert-profile.bin` (the engine runs without the ranked VRAM tier otherwise,
/// much slower).
pub fn expert_profile_present(paths: &Paths) -> bool {
    use crate::expert_profile::{FileState, PINNED_SHA256, file_state};
    file_state(
        &paths.dirs.assets.join("data").join("expert-profile.bin"),
        PINNED_SHA256,
    ) == FileState::Valid
}

/// Everything `advise` looks at.
#[derive(Clone, Debug, Default)]
pub struct Inputs {
    /// The repository checkout that holds `scripts\windows\*.ps1`, when it was found from the executable.
    pub repo: Option<PathBuf>,
    pub gpu_found: bool,
    pub native_binaries_missing: Vec<String>,
    pub cublas_missing: Vec<&'static str>,
    pub volume_missing: Vec<String>,
    pub assets: PathBuf,
    pub wsl_found: bool,
    /// A distribution was chosen and it runs; `None`: not known.
    pub linux_leleka_found: Option<bool>,
}

fn script(repo: &Option<PathBuf>, name: &str) -> String {
    let path = match repo {
        Some(repo) => repo
            .join("scripts")
            .join("windows")
            .join(name)
            .display()
            .to_string(),
        None => format!("scripts\\windows\\{name}"),
    };
    format!("powershell -ExecutionPolicy Bypass -File {path}")
}

pub fn advise(inputs: &Inputs) -> Vec<Finding> {
    vec![
        gpu_finding(inputs),
        binaries_finding(inputs),
        cublas_finding(inputs),
        volume_finding(inputs),
        wsl_finding(inputs),
    ]
}

fn gpu_finding(inputs: &Inputs) -> Finding {
    Finding {
        what: "NVIDIA GPU and driver (nvidia-smi.exe)",
        missing: if inputs.gpu_found {
            vec![]
        } else {
            vec!["no GPU was listed by nvidia-smi.exe".into()]
        },
        fix: (!inputs.gpu_found).then(|| {
            "install the current NVIDIA Game Ready/Studio driver (>= 595), then rerun \
            `leleka doctor`"
                .to_owned()
        }),
    }
}

fn binaries_finding(inputs: &Inputs) -> Finding {
    Finding {
        what: "native programs (five .exe files next to leleka.exe or in dist\\bin)",
        missing: inputs.native_binaries_missing.clone(),
        fix: (!inputs.native_binaries_missing.is_empty())
            .then(|| script(&inputs.repo, "build-release.ps1")),
    }
}

fn cublas_finding(inputs: &Inputs) -> Finding {
    Finding {
        what: "CUDA 12 cuBLAS DLLs",
        missing: inputs
            .cublas_missing
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        fix: (!inputs.cublas_missing.is_empty()).then(|| script(&inputs.repo, "fetch-cublas.ps1")),
    }
}

fn volume_finding(inputs: &Inputs) -> Finding {
    Finding {
        what: "model volume",
        missing: inputs.volume_missing.clone(),
        fix: (!inputs.volume_missing.is_empty()).then(|| {
            format!(
                "{} -Dest {}",
                script(&inputs.repo, "stage-model.ps1"),
                inputs.assets.display()
            )
        }),
    }
}

fn wsl_finding(inputs: &Inputs) -> Finding {
    Finding {
        what: "WSL2 and the Linux leleka (route A only)",
        missing: match (inputs.wsl_found, inputs.linux_leleka_found) {
            (false, _) => vec!["wsl.exe was not found".into()],
            (true, Some(false)) => vec!["the Linux leleka was not found in the distribution".into()],
            _ => vec![],
        },
        fix: match (inputs.wsl_found, inputs.linux_leleka_found) {
            (false, _) => Some("wsl --install -d Ubuntu".into()),
            (true, Some(false)) => Some(
                "wsl -d Ubuntu -- bash -lc \"cd ~/leleka-src && cargo build --release --locked -p leleka-engine-host \
                --features sm86 --bin leleka-inference --bin leleka-daemon --bin leleka-cli --bin leleka-seal-exec && \
                cargo build --release --locked -p leleka-control-plane --bin leleka-api && \
                cargo build --release --locked -p leleka-deploy --bin leleka\" \
                (spec node windows.md, \"Linux binaries for route A\")".into(),
            ),
            _ => None,
        },
    }
}

/// The one command to run next for the native route, or `None` when it is ready to start.
pub fn next_command(inputs: &Inputs) -> Option<String> {
    let findings = advise(inputs);
    // Order matters: the programs, then cuBLAS, then the model (the staging script needs the first two).
    for what in ["native programs", "CUDA 12 cuBLAS DLLs", "model volume"] {
        if let Some(finding) = findings.iter().find(|f| f.what.starts_with(what))
            && !finding.ok()
        {
            return finding.fix.clone();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("leleka-doctor-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn an_empty_volume_misses_everything_and_a_misplaced_archive_is_named() {
        let dir = temp("volume");
        let paths = crate::layout::Dirs {
            prefix: dir.clone(),
            state: dir.clone(),
            assets: dir.clone(),
        }
        .paths();
        let missing = volume_missing(&paths);
        assert_eq!(missing.len(), 2 + 1 + 1 + MTP_FILES.len());
        assert!(missing.iter().all(|m| m.contains("missing")));
        // The archive in model\ (the layout of the older WSL volume) is recognised, by name, even though its size is
        // wrong here.
        std::fs::create_dir_all(paths.model_dir()).unwrap();
        std::fs::write(paths.model_dir().join(crate::layout::KAR_NAME), b"x").unwrap();
        assert!(
            volume_missing(&paths)
                .iter()
                .any(|m| m.contains("must be at the root"))
        );
        // A truncated shard is not "present".
        std::fs::write(paths.shard(0), b"short").unwrap();
        assert!(
            volume_missing(&paths)
                .iter()
                .any(|m| m.contains("has 5 bytes"))
        );
        assert!(!expert_profile_present(&paths));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_next_command_follows_the_dependency_order() {
        let mut inputs = Inputs {
            repo: Some(PathBuf::from(r"C:\src\leleka")),
            gpu_found: true,
            native_binaries_missing: vec!["leleka-inference.exe".into()],
            cublas_missing: vec!["cublas64_12.dll", "cublasLt64_12.dll"],
            volume_missing: vec!["model is missing".into()],
            assets: PathBuf::from(r"D:\leleka-assets"),
            wsl_found: true,
            linux_leleka_found: Some(true),
        };
        let next = next_command(&inputs).unwrap();
        assert!(
            next.contains("build-release.ps1") && next.contains(r"C:\src\leleka"),
            "{next}"
        );
        inputs.native_binaries_missing.clear();
        assert!(next_command(&inputs).unwrap().contains("fetch-cublas.ps1"));
        inputs.cublas_missing.clear();
        let next = next_command(&inputs).unwrap();
        assert!(
            next.contains("stage-model.ps1") && next.ends_with(r"-Dest D:\leleka-assets"),
            "{next}"
        );
        inputs.volume_missing.clear();
        assert_eq!(next_command(&inputs), None);
        // Route A findings are reported but never block the native route.
        inputs.wsl_found = false;
        assert_route_a_findings_never_block(&inputs);
    }

    fn assert_route_a_findings_never_block(inputs: &Inputs) {
        assert_eq!(next_command(inputs), None);
        let findings = advise(inputs);
        assert_eq!(
            findings.last().unwrap().fix.as_deref(),
            Some("wsl --install -d Ubuntu")
        );
        assert!(findings.iter().filter(|f| !f.ok()).count() == 1);
    }
}
