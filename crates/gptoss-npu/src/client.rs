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
    /// Where the service keeps compiled graphs (default: a folder under the temporary directory).
    pub cache_dir: Option<PathBuf>,
}

/// A byte range of the shared region.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub offset: usize,
    pub bytes: usize,
}

/// The regions the prefill uses: those of the attention path are big enough for `max_rows` rows of the widest
/// matrix (4096 columns); the five of the expert path hold one row per (token, expert) entry.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub input_a: Region,
    pub input_b: Region,
    pub out: [Region; 4],
    /// Gathered activations, gate and up results, the activated values, down results (`max_entries` rows each).
    pub expert: [Region; 5],
    pub total: usize,
}

impl Layout {
    pub fn new(max_rows: usize, max_entries: usize) -> Self {
        // room after the widest result for the per-column scale shifts (one byte per column) and the gaps
        // between consecutive products of a batch
        let bytes = max_rows * 4096 * 2 + 4096;
        // the expert path is 2880 columns wide in gpt-oss; 3072 is the most it is given room for
        let entry_bytes = max_entries * 3072 * 2 + 64 * 1024;
        let at = |i: usize| Region {
            offset: i * bytes,
            bytes,
        };
        let expert_at = |i: usize| Region {
            offset: 6 * bytes + i * entry_bytes,
            bytes: entry_bytes,
        };
        Self {
            input_a: at(0),
            input_b: at(1),
            out: [at(2), at(3), at(4), at(5)],
            expert: [expert_at(0), expert_at(1), expert_at(2), expert_at(3), expert_at(4)],
            total: 6 * bytes + 5 * entry_bytes,
        }
    }
}

/// The tensor a product multiplies by: its `name` and, for a stacked tensor, the `expert`.
#[derive(Clone, Copy, Debug)]
pub struct ServiceTensor<'a> {
    pub name: &'a str,
    pub expert: Option<usize>,
}

/// Where a product reads its rows and writes its result.
#[derive(Clone, Copy, Debug)]
pub struct ProductRegions {
    pub input: Region,
    pub out: Region,
}

/// One product of a batch: `rows` rows from the byte offset `input` times the tensor, `cols` result columns
/// written at the byte offset `out`.
#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub expert: Option<usize>,
    pub rows: usize,
    pub cols: usize,
    pub input: usize,
    pub out: usize,
}

/// Bytes a product's result occupies, including the room for its column shifts, so that consecutive products
/// of a batch can be laid out one after the other.
pub fn out_stride(rows: usize, cols: usize) -> usize {
    (rows * cols * 2 + cols).next_multiple_of(64)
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

/// OpenVINO's runtime and TBB folders under its root.
fn openvino_dirs(root: &Path) -> (PathBuf, PathBuf) {
    let runtime = root.join("runtime");
    let bin = runtime.join("bin").join("intel64").join("Release");
    let tbb = runtime.join("3rdparty").join("tbb").join("bin");
    (bin, tbb)
}

/// The `PATH` for the service: the OpenVINO folders in front of the current one.
fn search_path(folders: [PathBuf; 2]) -> Result<std::ffi::OsString, String> {
    let current = std::env::var_os("PATH").unwrap_or_default();
    std::env::join_paths(folders.into_iter().chain(std::env::split_paths(&current))).map_err(|e| e.to_string())
}

/// The service process, ready to spawn: OpenVINO's folders on its `PATH`, the model, the shared region and the device.
fn service_command(config: &ServiceConfig, path: &Path) -> Result<Command, String> {
    let (bin, tbb) = openvino_dirs(&config.openvino_root);
    let search = search_path([bin.clone(), tbb])?;
    let library = if cfg!(windows) {
        "openvino_c.dll"
    } else {
        "libopenvino_c.so"
    };
    let cache_dir = config
        .cache_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("leleka-npu-cache"));
    let mut command = Command::new(&config.service);
    command
        .env("PATH", search)
        .arg("--openvino")
        .arg(bin.join(library))
        .arg("--model")
        .arg(&config.model)
        .arg("--shm")
        .arg(path)
        .args(["--device", &config.device])
        .arg("--cache-dir")
        .arg(cache_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    Ok(command)
}

/// Spawn the service; the region file is removed when it cannot start.
fn spawn_service(config: &ServiceConfig, path: &Path) -> Result<Child, String> {
    match service_command(config, path)?.spawn() {
        Ok(child) => Ok(child),
        Err(e) => {
            let _ = std::fs::remove_file(path);
            Err(format!("cannot start {}: {e}", config.service.display()))
        }
    }
}

impl Client {
    pub fn start(config: &ServiceConfig, max_rows: usize) -> Result<Self, String> {
        let layout = Layout::new(max_rows, max_rows * 4);
        let path = std::env::temp_dir().join(format!("leleka-npu-{}-{}.shm", std::process::id(), nanos()));
        let shm = Shared::create(&path, layout.total).map_err(|e| format!("cannot create the shared region: {e}"))?;
        let mut child = spawn_service(config, &path)?;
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
                Err(format!("the NPU service did not become ready (said {line:?})"))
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
        self.shm.write(region.offset, &bytes).map_err(|e| e.to_string())
    }

    /// Read `count` half floats (as bits) from `region`.
    pub fn get(&self, region: Region, count: usize) -> Result<Vec<u16>, String> {
        let mut bytes = vec![0u8; count * 2];
        self.shm.read(region.offset, &mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect())
    }

    /// Write half floats (as bits) at a byte offset of the shared region.
    pub fn put_at(&self, offset: usize, halves: &[u16]) -> Result<(), String> {
        let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        self.shm.write(offset, &bytes).map_err(|e| e.to_string())
    }

    /// Read `count` half floats (as bits) from a byte offset of the shared region.
    pub fn get_at(&self, offset: usize, count: usize) -> Result<Vec<u16>, String> {
        let mut bytes = vec![0u8; count * 2];
        self.shm.read(offset, &mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect())
    }

    /// Run several products in one round trip, so the service knows each one's successor and prepares its
    /// weights while the device runs the current one. Returns, per product, the column shifts when the
    /// service had to boost the weight's scales (see [`Client::product`]).
    pub fn products(&mut self, specs: &[Spec]) -> Result<Vec<Option<Vec<u8>>>, String> {
        let mut text = format!("BATCH {}\n", specs.len());
        for s in specs {
            let e = s.expert.map_or("-".to_owned(), |e| e.to_string());
            text.push_str(&format!("MM {} {e} {} {} {}\n", s.name, s.rows, s.input, s.out));
        }
        self.stdin
            .write_all(text.as_bytes())
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("the NPU service is gone: {e}"))?;
        let mut shifts = Vec::with_capacity(specs.len());
        let mut failure = None;
        for s in specs {
            let (shift, failed) = self.read_answer(s)?;
            if let Some(f) = failed {
                failure.get_or_insert(f);
            }
            shifts.push(shift);
        }
        match failure {
            Some(f) => Err(f),
            None => Ok(shifts),
        }
    }

    /// The service's answer to one product of a batch: its column shifts (when it boosted the weight's scales)
    /// and the failure text when it refused.
    fn read_answer(&mut self, s: &Spec) -> Result<(Option<Vec<u8>>, Option<String>), String> {
        let mut answer = String::new();
        match self.stdout.read_line(&mut answer) {
            Ok(0) | Err(_) => return Err("the NPU service closed its output".into()),
            Ok(_) => {}
        }
        let mut fields = answer.split_whitespace();
        if fields.next() != Some("OK") {
            return Ok((None, Some(format!("{}: {}", s.name, answer.trim_end()))));
        }
        if fields.nth(2) != Some("1") {
            return Ok((None, None));
        }
        let mut bytes = vec![0u8; s.cols];
        self.shm
            .read(s.out + s.rows * s.cols * 2, &mut bytes)
            .map_err(|e| e.to_string())?;
        Ok((Some(bytes), None))
    }

    /// `out = input . W^T` for the tensor `name` (one `expert` of a stacked tensor; `cols` is the width of the
    /// result). Returns the per-column scale shifts when the service had to boost the weight's scales
    /// (divide column `c` of the result by `2^shifts[c]`), `None` otherwise.
    pub fn product(
        &mut self,
        tensor: ServiceTensor,
        rows: usize,
        cols: usize,
        io: ProductRegions,
    ) -> Result<Option<Vec<u8>>, String> {
        let ServiceTensor { name, expert } = tensor;
        let ProductRegions { input, out } = io;
        let e = expert.map_or("-".to_owned(), |e| e.to_string());
        let answer = self.ask(&format!("MM {name} {e} {rows} {} {}", input.offset, out.offset))?;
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
    fn regions_do_not_overlap_and_fit_their_widest_use() {
        let l = Layout::new(1024, 4096);
        let mut all = vec![l.input_a, l.input_b, l.out[0], l.out[1], l.out[2], l.out[3]];
        all.extend(l.expert);
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert!(a.offset + a.bytes <= b.offset, "{a:?} overlaps {b:?}");
            }
        }
        assert!(all.iter().all(|r| r.offset + r.bytes <= l.total));
        assert!(l.out.iter().all(|r| r.bytes >= 1024 * 4096 * 2 + 4096));
        // the gate and up results of a whole batch (4 entries per token, 2880 columns) fit one expert region
        assert!(l.expert[1].bytes >= out_stride(4096, 2880));
    }

    #[test]
    fn strides_leave_room_for_the_column_shifts() {
        assert!(out_stride(3, 100) >= 3 * 100 * 2 + 100);
        assert_eq!(out_stride(3, 100) % 64, 0);
    }

    #[test]
    fn a_missing_service_is_an_error() {
        let config = ServiceConfig {
            service: PathBuf::from("definitely-not-a-service.exe"),
            openvino_root: PathBuf::from("nowhere"),
            device: "CPU".into(),
            model: PathBuf::from("none.gguf"),
            cache_dir: None,
        };
        assert!(Client::start(&config, 32).is_err());
    }
}
