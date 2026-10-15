//! The client side of the NPU service protocol: starts the service process, owns the shared region, and runs
//! one matrix product at a time (`MM`). It loads nothing from OpenVINO; it only talks to the process that does.

use leleka_shm::Shared;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// Where the service and its OpenVINO files are.
#[derive(Clone, Debug)]
pub struct ServiceConfig {
    /// The `leleka-npu-service` executable.
    pub service: PathBuf,
    /// The unpacked OpenVINO archive (the folder that holds `runtime`).
    pub openvino_root: PathBuf,
    /// `NPU` normally; `CPU` or `GPU` to test without one.
    pub device: String,
    pub model: PathBuf,
}

/// A byte range of the shared region.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub offset: usize,
    pub bytes: usize,
}

/// The regions the prefill uses, each big enough for `max_rows` rows of the widest matrix (4096 columns).
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub input_a: Region,
    pub input_b: Region,
    pub out: [Region; 4],
    pub total: usize,
}

impl Layout {
    pub fn new(max_rows: usize) -> Self {
        // room after the widest result for the per-column scale shifts (one byte per column)
        let bytes = max_rows * 4096 * 2 + 4096;
        let at = |i: usize| Region {
            offset: i * bytes,
            bytes,
        };
        Self {
            input_a: at(0),
            input_b: at(1),
            out: [at(2), at(3), at(4), at(5)],
            total: 6 * bytes,
        }
    }
}

pub struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    shm: Shared,
    path: PathBuf,
    device_name: String,
    pub layout: Layout,
}

impl Client {
    pub fn start(config: &ServiceConfig, max_rows: usize) -> Result<Self, String> {
        let layout = Layout::new(max_rows);
        let path =
            std::env::temp_dir().join(format!("leleka-npu-{}-{}.shm", std::process::id(), nanos()));
        let shm = Shared::create(&path, layout.total)
            .map_err(|e| format!("cannot create the shared region: {e}"))?;
        let bin = config
            .openvino_root
            .join("runtime")
            .join("bin")
            .join("intel64")
            .join("Release");
        let tbb = config
            .openvino_root
            .join("runtime")
            .join("3rdparty")
            .join("tbb")
            .join("bin");
        let search = std::env::join_paths([bin.clone(), tbb].into_iter().chain(
            std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
        ))
        .map_err(|e| e.to_string())?;
        let spawned = Command::new(&config.service)
            .env("PATH", search)
            .arg("--openvino")
            .arg(bin.join(if cfg!(windows) {
                "openvino_c.dll"
            } else {
                "libopenvino_c.so"
            }))
            .arg("--model")
            .arg(&config.model)
            .arg("--shm")
            .arg(&path)
            .args(["--device", &config.device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn();
        let mut child = match spawned {
            Ok(c) => c,
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                return Err(format!("cannot start {}: {e}", config.service.display()));
            }
        };
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let mut stdout = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        let mut line = String::new();
        let ready = stdout.read_line(&mut line);
        match (ready, line.strip_prefix("READY ")) {
            (Ok(n), Some(name)) if n > 0 => {
                let device_name = name.trim().to_owned();
                Ok(Self {
                    child,
                    stdin,
                    stdout,
                    shm,
                    path,
                    device_name,
                    layout,
                })
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&path);
                Err(format!(
                    "the NPU service did not become ready (said {line:?})"
                ))
            }
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn region_path(&self) -> &Path {
        &self.path
    }

    fn ask(&mut self, line: &str) -> Result<String, String> {
        writeln!(self.stdin, "{line}")
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("the NPU service is gone: {e}"))?;
        let mut answer = String::new();
        match self.stdout.read_line(&mut answer) {
            Ok(0) | Err(_) => Err("the NPU service closed its output".into()),
            Ok(_) => Ok(answer.trim_end().to_owned()),
        }
    }

    /// Write half floats (as bits) into `region` at element 0.
    pub fn put(&self, region: Region, halves: &[u16]) -> Result<(), String> {
        let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        self.shm
            .write(region.offset, &bytes)
            .map_err(|e| e.to_string())
    }

    /// Read `count` half floats (as bits) from `region`.
    pub fn get(&self, region: Region, count: usize) -> Result<Vec<u16>, String> {
        let mut bytes = vec![0u8; count * 2];
        self.shm
            .read(region.offset, &mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect())
    }

    /// `out = input . W^T` for the tensor `name` (one `expert` of a stacked tensor; `cols` is the width of the
    /// result). Returns the per-column scale shifts when the service had to boost the weight's scales
    /// (divide column `c` of the result by `2^shifts[c]`), `None` otherwise.
    pub fn product(
        &mut self,
        name: &str,
        expert: Option<usize>,
        rows: usize,
        cols: usize,
        input: Region,
        out: Region,
    ) -> Result<Option<Vec<u8>>, String> {
        let e = expert.map_or("-".to_owned(), |e| e.to_string());
        let answer = self.ask(&format!(
            "MM {name} {e} {rows} {} {}",
            input.offset, out.offset
        ))?;
        let mut fields = answer.split_whitespace();
        if fields.next() != Some("OK") {
            return Err(format!("{name}: {answer}"));
        }
        if fields.nth(2) != Some("1") {
            return Ok(None);
        }
        let mut shifts = vec![0u8; cols];
        self.shm
            .read(out.offset + rows * cols * 2, &mut shifts)
            .map_err(|e| e.to_string())?;
        Ok(Some(shifts))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "QUIT");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.path);
    }
}

fn nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_do_not_overlap_and_fit_the_widest_matrix() {
        let l = Layout::new(1024);
        let all = [l.input_a, l.input_b, l.out[0], l.out[1], l.out[2], l.out[3]];
        for (i, a) in all.iter().enumerate() {
            assert_eq!(a.bytes, 1024 * 4096 * 2 + 4096);
            for b in &all[i + 1..] {
                assert!(a.offset + a.bytes <= b.offset);
            }
        }
        assert_eq!(l.total, 6 * (1024 * 4096 * 2 + 4096));
    }

    #[test]
    fn a_missing_service_is_an_error() {
        let config = ServiceConfig {
            service: PathBuf::from("definitely-not-a-service.exe"),
            openvino_root: PathBuf::from("nowhere"),
            device: "CPU".into(),
            model: PathBuf::from("none.gguf"),
        };
        assert!(Client::start(&config, 32).is_err());
    }
}
