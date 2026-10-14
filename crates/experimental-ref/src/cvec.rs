//! Control vectors (`--control-vector[-scaled]`, `--cvec-mode`, `--cvec-dir`; `kernels/cvec.{hpp,cu}`,
//! `load_control_vectors` in `generate.cpp`): GGUF parsing, the per-layer direction/scale tables, and the
//! kernel's application to the hyper-connection residual streams.
//!
//! After layer `l`'s FFN write, every one of the `hc` residual streams `h` of every token becomes
//! * project: `h <- h - s_l (h . v_l) v_l` with `v_l = d / |d|`, `s_l = |d|` (the steered component is removed
//!   or, for `s != 1`, scaled);
//! * add: `h <- h + d` (llama.cpp's stock additive vector)
//!   for `l` in `[first, last]`; `d` is the sum over files of `scale * direction.<src>` with `src = l` or one fixed
//!   layer (`single:L`, project mode). Layer 0 has no direction.
//!
//! EXPERIMENTAL: steering changes model output by design. Off unless a vector is loaded; a loaded one is
//! switched per request (`on`); with the switch off and no pending write the kernel does nothing.

/// Threads of the kernel block and the register capacity of one stream (`n_embd <= 256 * 16`).
pub const THREADS: usize = 256;
pub const MAXK: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CvecError {
    /// GGUF structure: bad magic, version, truncated header, duplicate tensor, bad dims, array too long, ...
    Gguf(String),
    /// `general.architecture` is not `controlvector`.
    NotAControlVector(String),
    /// A `direction.<l>` tensor is not `n_embd` f32.
    BadTensor { file: String, tensor: String, n_embd: i64 },
    NoDirections(String),
    /// `--cvec-dir single:L` names a layer the vector has no direction for.
    NoSingleDirection(i64),
    /// No layer in `[first, last]` is steered.
    NothingSteered { first: i64, last: i64 },
    UnsupportedEmbd,
    BadTables,
}

impl std::fmt::Display for CvecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(m) => write!(f, "{m}"),
            Self::NotAControlVector(p) => {
                write!(f, "{p}: not a control vector GGUF (general.architecture is not 'controlvector')")
            }
            Self::BadTensor { file, tensor, n_embd } => write!(f, "{file}: {tensor} must be {n_embd} f32"),
            Self::NoDirections(p) => write!(f, "{p}: no direction.<layer> tensors"),
            Self::NoSingleDirection(l) => write!(f, "--cvec-dir single:{l}: the vector has no direction for that layer"),
            Self::NothingSteered { first, last } => {
                write!(f, "the control vector has no direction in layers {first}..{last}")
            }
            Self::UnsupportedEmbd => f.write_str("control vector: unsupported n_embd"),
            Self::BadTables => f.write_str("control vector: bad table sizes"),
        }
    }
}
impl std::error::Error for CvecError {}

// ------------------------------------------------------------------------------------------------ GGUF

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub ggml_type: u32,
    /// Byte range of the tensor data in the file (checked to lie inside it).
    pub data: std::ops::Range<usize>,
}

impl GgufTensor {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufFile {
    pub architecture: Option<String>,
    pub model_hint: Option<String>,
    pub tensors: Vec<GgufTensor>,
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}
impl Cursor<'_> {
    fn need(&self, n: usize) -> Result<(), CvecError> {
        if self.at.checked_add(n).is_none_or(|e| e > self.b.len()) {
            return Err(CvecError::Gguf("GGUF: unexpected end of file in header".into()));
        }
        Ok(())
    }
    fn take(&mut self, n: usize) -> Result<&[u8], CvecError> {
        self.need(n)?;
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, CvecError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4")))
    }
    fn u64(&mut self) -> Result<u64, CvecError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8")))
    }
    fn string(&mut self) -> Result<String, CvecError> {
        let n = self.u64()?;
        let n = usize::try_from(n).map_err(|_| CvecError::Gguf("GGUF: unexpected end of file in header".into()))?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

enum Meta {
    Str(String),
    Uint(u64),
    Other,
}

fn read_value(c: &mut Cursor<'_>, t: u32, depth: u32) -> Result<Meta, CvecError> {
    if depth > 2 {
        return Err(CvecError::Gguf("GGUF: array nesting too deep".into()));
    }
    Ok(match t {
        0 | 1 | 7 => Meta::Uint(u64::from(c.take(1)?[0])),
        2 | 3 => Meta::Uint(u64::from(u16::from_le_bytes(c.take(2)?.try_into().expect("2")))),
        4 | 5 => Meta::Uint(u64::from(c.u32()?)),
        6 => {
            c.take(4)?;
            Meta::Other
        }
        8 => Meta::Str(c.string()?),
        10 | 11 => Meta::Uint(c.u64()?),
        12 => {
            c.take(8)?;
            Meta::Other
        }
        9 => {
            let elem = c.u32()?;
            let count = c.u64()?;
            if count > (1 << 24) {
                return Err(CvecError::Gguf("GGUF: implausible array length".into()));
            }
            for _ in 0..count {
                read_value(c, elem, depth + 1)?;
            }
            Meta::Other
        }
        _ => return Err(CvecError::Gguf("GGUF: unknown metadata value type".into())),
    })
}

/// Parse a GGUF v3 file's header (`GgufFile::parse` of `gguf_reader.hpp`), plus a check the Original lacks:
/// every tensor's data range must lie inside the file.
pub fn parse_gguf(bytes: &[u8]) -> Result<GgufFile, CvecError> {
    let mut c = Cursor { b: bytes, at: 0 };
    if c.u32()? != 0x4655_4747 {
        return Err(CvecError::Gguf("not a GGUF file (bad magic)".into()));
    }
    let version = c.u32()?;
    if version != 3 {
        return Err(CvecError::Gguf(format!("GGUF v{version}, this reader handles v3")));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    let (mut architecture, mut model_hint, mut alignment) = (None, None, 32u64);
    let mut seen_keys = std::collections::BTreeSet::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let t = c.u32()?;
        let v = read_value(&mut c, t, 0)?;
        if !seen_keys.insert(key.clone()) {
            continue; // emplace keeps the first
        }
        match (key.as_str(), v) {
            ("general.architecture", Meta::Str(s)) => architecture = Some(s),
            ("general.architecture", _) => architecture = Some(String::new()),
            ("controlvector.model_hint", Meta::Str(s)) => model_hint = Some(s),
            ("controlvector.model_hint", _) => model_hint = Some(String::new()),
            ("general.alignment", Meta::Uint(a)) if a != 0 => alignment = a,
            _ => {}
        }
    }
    let mut names = std::collections::BTreeSet::new();
    let mut infos = Vec::new();
    for _ in 0..n_tensors {
        let name = c.string()?;
        if !names.insert(name.clone()) {
            return Err(CvecError::Gguf(format!("GGUF: duplicate tensor name '{name}'")));
        }
        let nd = c.u32()?;
        if nd == 0 || nd > 4 {
            return Err(CvecError::Gguf(format!("GGUF: bad n_dims for {name}")));
        }
        let mut shape = Vec::new();
        for _ in 0..nd {
            shape.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        infos.push((name, shape, ggml_type, offset));
    }
    let data_start = (c.at as u64).div_ceil(alignment) * alignment;
    if data_start > bytes.len() as u64 {
        return Err(CvecError::Gguf("GGUF: data section starts past EOF".into()));
    }
    let mut tensors = Vec::new();
    for (name, shape, ggml_type, offset) in infos {
        let elements = shape.iter().try_fold(1u64, |a, d| a.checked_mul(*d));
        // only F32 tensors are read; their extent is checked, others keep an empty range
        let range = match (ggml_type, elements) {
            (0, Some(n)) => {
                let start = data_start.checked_add(offset);
                let end = start.and_then(|s| n.checked_mul(4).and_then(|b| s.checked_add(b)));
                match (start, end) {
                    (Some(s), Some(e)) if e <= bytes.len() as u64 => s as usize..e as usize,
                    _ => return Err(CvecError::Gguf(format!("GGUF: tensor {name} lies outside the file"))),
                }
            }
            _ => 0..0,
        };
        tensors.push(GgufTensor { name, shape, ggml_type, data: range });
    }
    Ok(GgufFile { architecture, model_hint, tensors })
}

// ---------------------------------------------------------------------------------------------- tables

/// `--cvec-mode`: 0 project, 1 add (llama.cpp's default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CvecMode {
    Project = 0,
    Add = 1,
}

/// The loader's options (`Options::cvec_*`): `first`/`last` of `<= 0` mean the defaults `1` / last layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CvecOptions {
    pub first: i64,
    pub last: i64,
    pub mode: CvecMode,
    /// `--cvec-dir single:L` (project mode only); `-1` = per-layer.
    pub single: i64,
}

impl Default for CvecOptions {
    fn default() -> Self {
        Self { first: -1, last: -1, mode: CvecMode::Add, single: -1 }
    }
}

/// The tables `cvec_upload` takes plus the description the engine keeps (`Cvec`).
#[derive(Clone, Debug, PartialEq)]
pub struct CvecTables {
    /// `n_layers * n_embd`: project = the unit `v_l`, add = `d_l`; zero rows elsewhere.
    pub dir: Vec<f32>,
    /// `n_layers`: project = `s_l`, add = 1; 0 = the layer is not steered.
    pub s: Vec<f32>,
    pub mode: CvecMode,
    pub first: i64,
    pub last: i64,
    pub n_embd: i64,
    pub hc: i64,
    pub steered: Vec<bool>,
    /// What `INFO` reports.
    pub summary: String,
}

impl CvecTables {
    /// `Cvec::covers`: layer `l`'s FFN write is followed by the vector (decided at load time).
    pub fn covers(&self, l: i64) -> bool {
        l >= self.first && l <= self.last && (l as usize) < self.steered.len() && l >= 0 && self.steered[l as usize]
    }
}

/// `load_control_vectors`: every file's `direction.<l>` times its scale, summed (f32 multiply then add), then the
/// project/add tables. `files` are `(label, bytes, scale)`. A `direction.<l>` with `l < 1` or `l >= n_layers` is
/// ignored (layer 0 has no vector; past the model is ignored, as in llama.cpp).
pub fn load_control_vectors(
    files: &[(String, Vec<u8>, f32)],
    n_layers: i64,
    n_embd: i64,
    hc: i64,
    o: &CvecOptions,
) -> Result<CvecTables, CvecError> {
    let (l_n, n) = (n_layers as usize, n_embd as usize);
    let mut data = vec![0.0f32; l_n * n];
    let mut have = vec![false; l_n];
    for (label, bytes, scale) in files {
        let f = parse_gguf(bytes)?;
        if f.architecture.as_deref() != Some("controlvector") {
            return Err(CvecError::NotAControlVector(label.clone()));
        }
        let mut found = 0;
        for t in &f.tensors {
            let Some(rest) = t.name.strip_prefix("direction.") else { continue };
            // std::strtol: an optional sign and leading digits, anything else stops the parse (0 if none)
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let l: i64 = digits.parse().unwrap_or(0);
            if l < 1 || l >= n_layers {
                continue;
            }
            if t.ggml_type != 0 || t.elements() != n as u64 {
                return Err(CvecError::BadTensor { file: label.clone(), tensor: t.name.clone(), n_embd });
            }
            let src = &bytes[t.data.clone()];
            for j in 0..n {
                let v = f32::from_le_bytes(src[j * 4..j * 4 + 4].try_into().expect("4"));
                data[l as usize * n + j] += *scale * v;
            }
            have[l as usize] = true;
            found += 1;
        }
        if found == 0 {
            return Err(CvecError::NoDirections(label.clone()));
        }
    }
    let first = if o.first <= 0 { 1 } else { o.first };
    let last = if o.last <= 0 || o.last >= n_layers { n_layers - 1 } else { o.last };
    let single = if o.mode == CvecMode::Project { o.single } else { -1 };
    if single >= 0 && (single >= n_layers || !have[single as usize]) {
        return Err(CvecError::NoSingleDirection(single));
    }
    let mut dir = vec![0.0f32; l_n * n];
    let mut s = vec![0.0f32; l_n];
    let mut steered = 0;
    for l in first..=last {
        let src = if single >= 0 { single } else { l };
        if src < 0 || src >= n_layers || !have[src as usize] {
            continue;
        }
        let d = &data[src as usize * n..(src as usize + 1) * n];
        match o.mode {
            CvecMode::Project => {
                let mut nrm = 0.0f64;
                for v in d {
                    nrm += f64::from(*v) * f64::from(*v);
                }
                let nrm = nrm.sqrt();
                if nrm <= 0.0 {
                    continue;
                }
                s[l as usize] = nrm as f32;
                for j in 0..n {
                    dir[l as usize * n + j] = (f64::from(d[j]) / nrm) as f32;
                }
            }
            CvecMode::Add => {
                s[l as usize] = 1.0;
                dir[l as usize * n..(l as usize + 1) * n].copy_from_slice(d);
            }
        }
        steered += 1;
    }
    if steered == 0 {
        return Err(CvecError::NothingSteered { first, last });
    }
    check_tables(&dir, &s, n_embd)?;
    let summary = format!(
        "{}:{}-{}{}",
        if o.mode == CvecMode::Project { "project" } else { "add" },
        first,
        last,
        if single >= 0 { format!(":single{single}") } else { String::new() }
    );
    let steered_flags = s.iter().map(|v| *v != 0.0).collect();
    Ok(CvecTables { dir, s, mode: o.mode, first, last, n_embd, hc, steered: steered_flags, summary })
}

/// The admission of `cvec_upload`.
pub fn check_tables(dir: &[f32], s: &[f32], n_embd: i64) -> Result<(), CvecError> {
    if n_embd < 1 || n_embd > (THREADS * MAXK) as i64 {
        return Err(CvecError::UnsupportedEmbd);
    }
    if s.is_empty() || dir.len() != s.len() * n_embd as usize {
        return Err(CvecError::BadTables);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------- kernel

/// The fused hyper-connection read's gate (`sigmoidf_`, `1 / (1 + __expf(-x))`). The device uses the fast
/// intrinsic; this is the libm result, so a pending write is exact only up to that intrinsic's error.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Butterfly sum over 32 lanes with `__shfl_xor_sync` offsets 16, 8, 4, 2, 1 (every lane ends with the same
/// value; lane 0's is returned).
pub fn warp_xor_sum(mut lanes: [f32; 32]) -> f32 {
    let mut o = 16;
    while o > 0 {
        let prev = lanes;
        for l in 0..32 {
            lanes[l] = prev[l] + prev[l ^ o];
        }
        o >>= 1;
    }
    lanes[0]
}

/// One `cvec_apply` over a batch: `R` is `T` rows of `r_ld` floats, each holding `hc` streams of `n`. With
/// `write`, the pending FFN write `R += bo * 2 sigmoid(inj / hc)` is applied first (`bo` rows of `bo_ld`,
/// `inj` rows of `inj_ld`). Literal twin of `cvec_kernel`'s per-thread dataflow, including the reduction tree.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)] // thread/k indices mirror the CUDA text
pub fn apply(
    r: &mut [f32],
    tables: &CvecTables,
    on: bool,
    layer: usize,
    t_count: usize,
    r_ld: usize,
    pending: Option<(&[f32], usize, &[f32], usize)>,
) {
    let (n, hc) = (tables.n_embd as usize, tables.hc as usize);
    let write = pending.is_some();
    let s = tables.s[layer];
    let steer = on && s != 0.0;
    if !steer && !write {
        return;
    }
    let v = &tables.dir[layer * n..(layer + 1) * n];
    for t in 0..t_count {
        for c in 0..hc {
            let base = t * r_ld + c * n;
            let (w, b) = match pending {
                Some((bo, bo_ld, inj, inj_ld)) => (2.0 * sigmoid(inj[t * inj_ld + c] / hc as f32), Some(&bo[t * bo_ld..][..n])),
                None => (0.0, None),
            };
            // per-thread registers
            let mut x = vec![[0.0f32; MAXK]; THREADS];
            let mut dots = [0.0f32; THREADS];
            for tid in 0..THREADS {
                let mut dot = 0.0f32;
                for k in 0..MAXK {
                    let d = tid + k * THREADS;
                    if d < n {
                        let mut xv = r[base + d];
                        if let Some(b) = b {
                            xv = b[d].mul_add(w, xv);
                        }
                        x[tid][k] = xv;
                        if steer && tables.mode == CvecMode::Project {
                            dot = xv.mul_add(v[d], dot);
                        }
                    }
                }
                dots[tid] = dot;
            }
            let mut dot = 0.0f32;
            if steer && tables.mode == CvecMode::Project {
                let mut part = [0.0f32; THREADS / 32];
                for (w_i, p) in part.iter_mut().enumerate() {
                    let mut lanes = [0.0f32; 32];
                    lanes.copy_from_slice(&dots[w_i * 32..w_i * 32 + 32]);
                    *p = warp_xor_sum(lanes);
                }
                let mut lanes = [0.0f32; 32];
                lanes[..THREADS / 32].copy_from_slice(&part);
                dot = warp_xor_sum(lanes) * s; // s (h . v)
            }
            for tid in 0..THREADS {
                for k in 0..MAXK {
                    let d = tid + k * THREADS;
                    if d < n {
                        let mut xv = x[tid][k];
                        if steer {
                            xv = if tables.mode == CvecMode::Project { (-dot).mul_add(v[d], xv) } else { xv + v[d] };
                        }
                        r[base + d] = xv;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- a tiny GGUF writer for the tests (v3, F32 tensors)
    fn gguf(arch: &str, hint: Option<&str>, tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
        let mut b = Vec::new();
        let s = |b: &mut Vec<u8>, t: &str| {
            b.extend_from_slice(&(t.len() as u64).to_le_bytes());
            b.extend_from_slice(t.as_bytes());
        };
        b.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(1 + u64::from(hint.is_some())).to_le_bytes());
        s(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        s(&mut b, arch);
        if let Some(h) = hint {
            s(&mut b, "controlvector.model_hint");
            b.extend_from_slice(&8u32.to_le_bytes());
            s(&mut b, h);
        }
        let mut off = 0u64;
        for (name, v) in tensors {
            s(&mut b, name);
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            off += (v.len() * 4).div_ceil(32) as u64 * 32;
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for (_, v) in tensors {
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            while b.len() % 32 != 0 {
                b.push(0);
            }
        }
        b
    }

    fn vec_of(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect()
    }

    #[test]
    fn parses_and_ignores_layer_zero_and_past_the_model() {
        let n = 8;
        let bytes = gguf("controlvector", Some("qwen4exp"), &[("direction.0", vec_of(n, 0.0)), ("direction.2", vec_of(n, 2.0)), ("direction.9", vec_of(n, 9.0))]);
        let f = parse_gguf(&bytes).unwrap();
        assert_eq!(f.architecture.as_deref(), Some("controlvector"));
        assert_eq!(f.model_hint.as_deref(), Some("qwen4exp"));
        assert_eq!(f.tensors.len(), 3);
        let t = load_control_vectors(&[("a.gguf".into(), bytes, 1.5)], 4, n as i64, 2, &CvecOptions::default()).unwrap();
        assert_eq!(t.summary, "add:1-3");
        assert!(t.covers(2) && !t.covers(1) && !t.covers(3) && !t.covers(0));
        let want = 1.5 * vec_of(n, 2.0)[3];
        assert_eq!(t.dir[2 * n + 3], want + 0.0);
    }

    #[test]
    fn project_mode_normalizes_and_scale_is_the_norm() {
        let n = 16;
        let d = vec_of(n, 1.0);
        let bytes = gguf("controlvector", None, &[("direction.1", d.clone())]);
        let o = CvecOptions { mode: CvecMode::Project, first: 1, last: 3, single: -1 };
        let t = load_control_vectors(&[("a".into(), bytes, 2.0)], 4, n as i64, 4, &o).unwrap();
        let nrm: f64 = d.iter().map(|v| f64::from(2.0 * v).powi(2)).sum::<f64>().sqrt();
        assert!((f64::from(t.s[1]) - nrm).abs() < 1e-5);
        let unit: f64 = (0..n).map(|j| f64::from(t.dir[n + j]).powi(2)).sum();
        assert!((unit - 1.0).abs() < 1e-6);
        assert_eq!(t.s[2], 0.0); // layer 2 has no direction
        assert_eq!(t.summary, "project:1-3");
    }

    #[test]
    fn single_layer_direction_steers_every_layer() {
        let n = 8;
        let bytes = gguf("controlvector", None, &[("direction.2", vec_of(n, 2.0))]);
        let o = CvecOptions { mode: CvecMode::Project, first: 1, last: 3, single: 2 };
        let t = load_control_vectors(&[("a".into(), bytes.clone(), 1.0)], 4, n as i64, 2, &o).unwrap();
        assert!(t.covers(1) && t.covers(2) && t.covers(3));
        assert_eq!(t.summary, "project:1-3:single2");
        let o = CvecOptions { single: 3, ..o };
        assert_eq!(
            load_control_vectors(&[("a".into(), bytes, 1.0)], 4, n as i64, 2, &o),
            Err(CvecError::NoSingleDirection(3))
        );
    }

    #[test]
    fn rejections() {
        let n = 8;
        let ok = gguf("controlvector", None, &[("direction.1", vec_of(n, 1.0))]);
        let load = |bytes: Vec<u8>, o: CvecOptions| load_control_vectors(&[("f".into(), bytes, 1.0)], 4, n as i64, 2, &o);
        let d = CvecOptions::default();
        assert!(matches!(load(gguf("llama", None, &[("direction.1", vec_of(n, 1.0))]), d), Err(CvecError::NotAControlVector(_))));
        assert!(matches!(load(gguf("controlvector", None, &[("direction.1", vec_of(n + 1, 1.0))]), d), Err(CvecError::BadTensor { .. })));
        assert!(matches!(load(gguf("controlvector", None, &[("foo", vec_of(n, 1.0))]), d), Err(CvecError::NoDirections(_))));
        assert!(matches!(load(ok[..20].to_vec(), d), Err(CvecError::Gguf(_))));
        let mut bad_magic = ok.clone();
        bad_magic[0] = 0;
        assert!(matches!(load(bad_magic, d), Err(CvecError::Gguf(_))));
        // steered layers outside the requested range
        let o = CvecOptions { first: 2, last: 3, ..d };
        assert_eq!(load(ok, o), Err(CvecError::NothingSteered { first: 2, last: 3 }));
        // a zero direction in project mode is skipped
        let zero = gguf("controlvector", None, &[("direction.1", vec![0.0; n])]);
        assert!(matches!(load(zero, CvecOptions { mode: CvecMode::Project, ..d }), Err(CvecError::NothingSteered { .. })));
        assert_eq!(check_tables(&[0.0; 10], &[0.0; 2], 5), Ok(()));
        assert_eq!(check_tables(&[0.0; 10], &[0.0; 2], 6), Err(CvecError::BadTables));
        assert_eq!(check_tables(&[], &[], 5), Err(CvecError::BadTables));
        assert_eq!(check_tables(&[0.0; 4097 * 2], &[0.0; 2], 4097), Err(CvecError::UnsupportedEmbd));
    }

    fn tables(mode: CvecMode, n: usize, hc: usize, layer: usize, l: usize, scale: f32) -> CvecTables {
        let mut dir = vec![0.0f32; l * n];
        let mut s = vec![0.0f32; l];
        let v = vec_of(n, 3.0);
        let nrm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        match mode {
            CvecMode::Project => {
                for j in 0..n {
                    dir[layer * n + j] = (f64::from(v[j]) / nrm) as f32;
                }
                s[layer] = scale; // s = 1 projects the direction out, s = 2 reflects the component
            }
            CvecMode::Add => {
                dir[layer * n..(layer + 1) * n].copy_from_slice(&v);
                s[layer] = 1.0;
            }
        }
        let steered = s.iter().map(|x| *x != 0.0).collect();
        CvecTables { dir, s, mode, first: 1, last: l as i64 - 1, n_embd: n as i64, hc: hc as i64, steered, summary: String::new() }
    }

    #[test]
    fn project_removes_the_component_and_add_adds() {
        let (n, hc, t_count) = (600usize, 3usize, 2usize);
        let r_ld = hc * n;
        let r0: Vec<f32> = (0..t_count * r_ld).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.3).collect();
        let tp = tables(CvecMode::Project, n, hc, 2, 4, 1.0);
        let mut r = r0.clone();
        apply(&mut r, &tp, true, 2, t_count, r_ld, None);
        for t in 0..t_count {
            for c in 0..hc {
                let after: f64 = (0..n).map(|j| f64::from(r[t * r_ld + c * n + j]) * f64::from(tp.dir[2 * n + j])).sum();
                assert!(after.abs() < 1e-3, "{after}");
            }
        }
        // off: unchanged
        let mut r = r0.clone();
        apply(&mut r, &tp, false, 2, t_count, r_ld, None);
        assert_eq!(r, r0);
        // a layer without a direction is untouched
        apply(&mut r, &tp, true, 1, t_count, r_ld, None);
        assert_eq!(r, r0);
        // add
        let ta = tables(CvecMode::Add, n, hc, 2, 4, 1.0);
        let mut r = r0.clone();
        apply(&mut r, &ta, true, 2, t_count, r_ld, None);
        for t in 0..t_count {
            for c in 0..hc {
                for j in 0..n {
                    assert_eq!(r[t * r_ld + c * n + j], r0[t * r_ld + c * n + j] + ta.dir[2 * n + j]);
                }
            }
        }
    }

    #[test]
    fn pending_write_is_applied_even_when_the_vector_is_off() {
        let (n, hc) = (300usize, 2usize);
        let r0: Vec<f32> = (0..hc * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let bo: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
        let inj = vec![0.5f32, -1.0];
        let tp = tables(CvecMode::Project, n, hc, 2, 4, 1.0);
        let mut r = r0.clone();
        apply(&mut r, &tp, false, 2, 1, hc * n, Some((&bo, n, &inj, hc)));
        for c in 0..hc {
            let w = 2.0 * sigmoid(inj[c] / hc as f32);
            for j in 0..n {
                assert_eq!(r[c * n + j], bo[j].mul_add(w, r0[c * n + j]));
            }
        }
    }

    #[test]
    fn warp_sum_is_a_butterfly_tree() {
        let mut lanes = [0.0f32; 32];
        for (i, l) in lanes.iter_mut().enumerate() {
            *l = (i + 1) as f32;
        }
        assert_eq!(warp_xor_sum(lanes), 528.0);
        // lanes >= 8 zero: the final reduction of 8 warp partials
        let mut p = [0.0f32; 32];
        for (i, l) in p.iter_mut().take(8).enumerate() {
            *l = 1.0 / (i as f32 + 3.0);
        }
        let want = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
        assert_eq!(warp_xor_sum(p), want);
    }
}
