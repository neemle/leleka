//! Control vectors (`include/strata/kernels/cvec.hpp`, `load_control_vectors` in
//! `src/program/generate.cpp`): a steering direction added to, or projected out of, the residual
//! stream after chosen layers, loaded from llama.cpp control-vector GGUF files.
//!
//! This is the host side: reading the files and building the `dir` / `s` tables the kernel
//! uploads. The tables are bit-exact against the Original's loader (golden fixture compiled from
//! the verbatim function, `oracle/gen_cvec_fixtures.cpp`). The device side
//! (`h <- h + d` / `h <- h - s (h.v) v`) is a kernel and stays with the engine.
//!
//! * `add`:     `d_l` = sum over files of `scale * direction.<l>`; the table row is `d_l`, `s_l = 1`.
//! * `project`: `v_l = d_l / |d_l|`, `s_l = |d_l|` (norm in `f64`).
//! * layer 0 has no direction; `direction.<l>` with `l >= n_layers` is ignored (as in llama.cpp).
//! * `single:L` (project mode only) uses layer `L`'s direction at every steered layer.

/// The tensor facts the loader needs.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorTensor {
    pub name: String,
    /// ggml type id (0 = F32).
    pub kind: u32,
    pub elements: u64,
    /// Present for F32 tensors.
    pub values: Vec<f32>,
}

/// A parsed control-vector GGUF.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorFile {
    pub architecture: Option<String>,
    pub model_hint: Option<String>,
    pub tensors: Vec<VectorTensor>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|end| *end <= self.bytes.len())
            .ok_or("GGUF file is truncated")?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.u64()?).map_err(|_| "GGUF string is too long")?;
        if len > 1 << 24 {
            return Err("GGUF string is too long".into());
        }
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }
}

/// Skip (or read, for strings) one metadata value of type `kind`.
fn value(cursor: &mut Cursor<'_>, kind: u32) -> Result<Option<String>, String> {
    let fixed = |bytes: usize, cursor: &mut Cursor<'_>| cursor.take(bytes).map(|_| None);
    match kind {
        0 | 1 | 7 => fixed(1, cursor),
        2 | 3 => fixed(2, cursor),
        4..=6 => fixed(4, cursor),
        10..=12 => fixed(8, cursor),
        8 => cursor.string().map(Some),
        9 => {
            let element = cursor.u32()?;
            let count = cursor.u64()?;
            if count > 1 << 28 {
                return Err("GGUF array is too long".into());
            }
            for _ in 0..count {
                value(cursor, element)?;
            }
            Ok(None)
        }
        other => Err(format!("unknown GGUF metadata type {other}")),
    }
}

/// Parse a GGUF v2/v3 file held in memory (little endian).
pub fn parse_gguf(bytes: &[u8]) -> Result<VectorFile, String> {
    let mut cursor = Cursor { bytes, at: 0 };
    if cursor.take(4)? != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    let version = cursor.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensors = cursor.u64()?;
    let entries = cursor.u64()?;
    if tensors > 1 << 20 || entries > 1 << 20 {
        return Err("GGUF header counts are implausible".into());
    }
    let mut file = VectorFile::default();
    let mut alignment = 32u64;
    for _ in 0..entries {
        let key = cursor.string()?;
        let kind = cursor.u32()?;
        if key == "general.alignment" && kind == 4 {
            alignment = u64::from(cursor.u32()?).max(1);
            continue;
        }
        let text = value(&mut cursor, kind)?;
        match key.as_str() {
            "general.architecture" => file.architecture = text,
            "controlvector.model_hint" => file.model_hint = text,
            _ => {}
        }
    }
    struct Info {
        name: String,
        kind: u32,
        elements: u64,
        offset: u64,
    }
    let mut infos = Vec::new();
    for _ in 0..tensors {
        let name = cursor.string()?;
        let dims = cursor.u32()?;
        if dims > 8 {
            return Err("GGUF tensor has too many dimensions".into());
        }
        let mut elements = 1u64;
        for _ in 0..dims {
            elements = elements
                .checked_mul(cursor.u64()?)
                .ok_or("GGUF tensor is too large")?;
        }
        let kind = cursor.u32()?;
        let offset = cursor.u64()?;
        infos.push(Info {
            name,
            kind,
            elements,
            offset,
        });
    }
    let data_start = (cursor.at as u64).div_ceil(alignment) * alignment;
    for info in infos {
        let mut values = Vec::new();
        if info.kind == 0 {
            let begin = data_start
                .checked_add(info.offset)
                .ok_or("GGUF tensor offset overflows")?;
            let len = info
                .elements
                .checked_mul(4)
                .ok_or("GGUF tensor is too large")?;
            let end = begin
                .checked_add(len)
                .ok_or("GGUF tensor offset overflows")?;
            let data = usize::try_from(begin)
                .ok()
                .zip(usize::try_from(end).ok())
                .and_then(|(b, e)| bytes.get(b..e))
                .ok_or("GGUF tensor data is truncated")?;
            values = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
        }
        file.tensors.push(VectorTensor {
            name: info.name,
            kind: info.kind,
            elements: info.elements,
            values,
        });
    }
    Ok(file)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Project,
    Add,
}

/// The loader's options (`--cvec-mode`, `--cvec-dir`, `--control-vector-layer-range`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// `<= 0`: layer 1 (layer 0 has no direction).
    pub first: i32,
    /// `<= 0` or `>= n_layers`: the last layer.
    pub last: i32,
    pub mode: Mode,
    /// `single:L` (project mode): layer L's direction at every steered layer; `-1` = per layer.
    pub single: i32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            first: -1,
            last: -1,
            mode: Mode::Add,
            single: -1,
        }
    }
}

/// What the kernel uploads.
#[derive(Clone, Debug, PartialEq)]
pub struct Tables {
    /// `n_layers * n_embd`: project = the unit `v_l`, add = `d_l`; zero rows elsewhere.
    pub dir: Vec<f32>,
    /// `n_layers`: project = `s_l`, add = 1, 0 = the layer is not steered.
    pub s: Vec<f32>,
    pub mode: Mode,
    pub first: i32,
    pub last: i32,
    pub steered: usize,
    /// What `INFO` reports: `project:1-47`, `add:2-3`, `project:1-47:single12`.
    pub summary: String,
    /// Non-fatal remarks (a vector made for another model).
    pub warnings: Vec<String>,
}

/// C `strtol(s, nullptr, 10)`: whitespace, sign, digits; no digits is 0.
fn strtol(text: &str) -> i64 {
    let trimmed = text.trim_start();
    let (negative, digits) = match trimmed.as_bytes().first() {
        Some(b'-') => (true, &trimmed[1..]),
        Some(b'+') => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let mut value: i64 = 0;
    for byte in digits.bytes().take_while(u8::is_ascii_digit) {
        value = value
            .saturating_mul(10)
            .saturating_add(i64::from(byte - b'0'));
    }
    if negative { -value } else { value }
}

/// `load_control_vectors`: `files` are `(label for messages, parsed file, scale)`.
pub fn build_tables(
    files: &[(String, VectorFile, f32)],
    n_layers: usize,
    n_embd: usize,
    options: Options,
) -> Result<Tables, String> {
    let (layers, width) = (n_layers as i64, n_embd as i64);
    let mut data = vec![0.0f32; n_layers * n_embd];
    let mut have = vec![false; n_layers];
    let mut warnings = Vec::new();
    for (label, file, scale) in files {
        if file.architecture.as_deref() != Some("controlvector") {
            return Err(format!(
                "{label}: not a control vector GGUF (general.architecture is not 'controlvector')"
            ));
        }
        if let Some(hint) = file.model_hint.as_deref()
            && hint != "qwen4exp"
        {
            warnings.push(format!("{label} was made for '{hint}', not qwen4exp"));
        }
        let mut found = 0;
        for tensor in &file.tensors {
            let Some(rest) = tensor.name.strip_prefix("direction.") else {
                continue;
            };
            let layer = strtol(rest);
            if layer < 1 || layer >= layers {
                continue; // layer 0 has no vector; past the model is ignored, as in llama.cpp
            }
            if tensor.kind != 0 || tensor.elements != n_embd as u64 {
                return Err(format!("{label}: {} must be {width} f32", tensor.name));
            }
            let row = &mut data[layer as usize * n_embd..(layer as usize + 1) * n_embd];
            for (target, source) in row.iter_mut().zip(&tensor.values) {
                *target += scale * source;
            }
            have[layer as usize] = true;
            found += 1;
        }
        if found == 0 {
            return Err(format!("{label}: no direction.<layer> tensors"));
        }
    }
    let first = if options.first <= 0 { 1 } else { options.first };
    let last = if options.last <= 0 || i64::from(options.last) >= layers {
        (layers - 1) as i32
    } else {
        options.last
    };
    let single = if options.mode == Mode::Project {
        options.single
    } else {
        -1
    };
    if single >= 0 && (i64::from(single) >= layers || !have[single as usize]) {
        return Err(format!(
            "--cvec-dir single:{single}: the vector has no direction for that layer"
        ));
    }
    let mut dir = vec![0.0f32; n_layers * n_embd];
    let mut s = vec![0.0f32; n_layers];
    let mut steered = 0;
    for layer in first..=last {
        let source = if single >= 0 { single } else { layer } as usize;
        if source >= n_layers || !have[source] || layer as usize >= n_layers {
            continue;
        }
        let d = &data[source * n_embd..(source + 1) * n_embd];
        let target = layer as usize;
        match options.mode {
            Mode::Project => {
                let norm = d
                    .iter()
                    .map(|v| f64::from(*v) * f64::from(*v))
                    .sum::<f64>()
                    .sqrt();
                if norm <= 0.0 {
                    continue;
                }
                s[target] = norm as f32;
                for (j, value) in d.iter().enumerate() {
                    dir[target * n_embd + j] = (f64::from(*value) / norm) as f32;
                }
            }
            Mode::Add => {
                s[target] = 1.0;
                dir[target * n_embd..(target + 1) * n_embd].copy_from_slice(d);
            }
        }
        steered += 1;
    }
    if steered == 0 {
        return Err(format!(
            "the control vector has no direction in layers {first}..{last}"
        ));
    }
    let summary = format!(
        "{}:{first}-{last}{}",
        if options.mode == Mode::Project {
            "project"
        } else {
            "add"
        },
        if single >= 0 {
            format!(":single{single}")
        } else {
            String::new()
        }
    );
    Ok(Tables {
        dir,
        s,
        mode: options.mode,
        first,
        last,
        steered,
        summary,
        warnings,
    })
}

/// `--control-vector-scaled FILE:SCALE[,FILE:SCALE...]`: the last colon splits, so a path with a
/// drive letter keeps it. `Err` is the engine's usage message.
pub fn parse_scaled_list(text: &str) -> Result<Vec<(String, f32)>, String> {
    let mut out = Vec::new();
    for item in text.split(',') {
        let bad = || format!("--control-vector-scaled: expected FILE:SCALE, got '{item}'");
        let (path, scale) = item.rsplit_once(':').ok_or_else(bad)?;
        if path.is_empty() {
            return Err(bad());
        }
        out.push((path.to_owned(), strtof_exact(scale).ok_or_else(bad)?));
    }
    Ok(out)
}

/// `strtof` that must consume the whole text and find at least one character.
fn strtof_exact(text: &str) -> Option<f32> {
    if text.is_empty() || text.trim() != text {
        return None;
    }
    text.parse::<f32>().ok()
}

/// `--cvec-dir per-layer|single:L`.
pub fn parse_dir(text: &str) -> Result<i32, String> {
    if text == "per-layer" {
        return Ok(-1);
    }
    if let Some(rest) = text.strip_prefix("single:") {
        return Ok(i32::try_from(strtol(rest)).unwrap_or(0));
    }
    Err(format!("--cvec-dir: per-layer or single:L, got '{text}'"))
}

/// `--cvec-mode add|project`.
pub fn parse_mode(text: &str) -> Result<Mode, String> {
    match text {
        "project" => Ok(Mode::Project),
        "add" => Ok(Mode::Add),
        other => Err(format!("--cvec-mode: add or project, got '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(layers: &[(u32, [f32; 3])]) -> VectorFile {
        VectorFile {
            architecture: Some("controlvector".into()),
            model_hint: Some("qwen4exp".into()),
            tensors: layers
                .iter()
                .map(|(layer, values)| VectorTensor {
                    name: format!("direction.{layer}"),
                    kind: 0,
                    elements: 3,
                    values: values.to_vec(),
                })
                .collect(),
        }
    }

    #[test]
    fn add_mode_sums_scaled_files() {
        let a = vector(&[(1, [1.0, 2.0, 3.0])]);
        let b = vector(&[(1, [10.0, 10.0, 10.0]), (2, [1.0, 0.0, 0.0])]);
        let tables = build_tables(
            &[("a".into(), a, 1.0), ("b".into(), b, 0.5)],
            4,
            3,
            Options::default(),
        )
        .unwrap();
        assert_eq!(&tables.dir[3..6], &[6.0, 7.0, 8.0]);
        assert_eq!(&tables.dir[6..9], &[0.5, 0.0, 0.0]);
        assert_eq!(tables.s, vec![0.0, 1.0, 1.0, 0.0]);
        assert_eq!(tables.summary, "add:1-3");
        assert_eq!(tables.steered, 2);
    }

    #[test]
    fn project_mode_stores_the_unit_vector_and_its_norm() {
        let tables = build_tables(
            &[("a".into(), vector(&[(1, [3.0, 4.0, 0.0])]), 1.0)],
            2,
            3,
            Options {
                mode: Mode::Project,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tables.s[1], 5.0);
        assert_eq!(&tables.dir[3..6], &[0.6f32, 0.8f32, 0.0]);
        assert_eq!(tables.summary, "project:1-1");
    }

    #[test]
    fn loader_errors_use_the_engines_words() {
        let ok = vector(&[(1, [1.0, 1.0, 1.0])]);
        let not_cvec = VectorFile {
            architecture: Some("llama".into()),
            ..ok.clone()
        };
        assert_eq!(
            build_tables(&[("f".into(), not_cvec, 1.0)], 4, 3, Options::default()).unwrap_err(),
            "f: not a control vector GGUF (general.architecture is not 'controlvector')"
        );
        let none = VectorFile {
            tensors: vec![],
            ..ok.clone()
        };
        assert_eq!(
            build_tables(&[("f".into(), none, 1.0)], 4, 3, Options::default()).unwrap_err(),
            "f: no direction.<layer> tensors"
        );
        assert_eq!(
            build_tables(
                &[("f".into(), ok.clone(), 1.0)],
                4,
                3,
                Options {
                    first: 3,
                    last: 3,
                    ..Default::default()
                }
            )
            .unwrap_err(),
            "the control vector has no direction in layers 3..3"
        );
        assert_eq!(
            build_tables(
                &[("f".into(), ok, 1.0)],
                4,
                3,
                Options {
                    mode: Mode::Project,
                    single: 2,
                    ..Default::default()
                }
            )
            .unwrap_err(),
            "--cvec-dir single:2: the vector has no direction for that layer"
        );
    }

    #[test]
    fn cli_values_parse_like_the_engine() {
        assert_eq!(
            parse_scaled_list("a.gguf:0.5,C:\\v.gguf:-2").unwrap(),
            vec![("a.gguf".to_owned(), 0.5), ("C:\\v.gguf".to_owned(), -2.0)]
        );
        for bad in ["a.gguf", ":1", "a.gguf:", "a.gguf:x", "a.gguf:1x"] {
            assert!(parse_scaled_list(bad).is_err(), "{bad}");
        }
        assert_eq!(parse_dir("per-layer"), Ok(-1));
        assert_eq!(parse_dir("single:12"), Ok(12));
        assert!(parse_dir("every").is_err());
        assert_eq!(parse_mode("project"), Ok(Mode::Project));
        assert!(parse_mode("x").is_err());
    }

    #[test]
    fn gguf_files_round_trip_through_the_parser() {
        let mut file = b"GGUF".to_vec();
        file.extend_from_slice(&3u32.to_le_bytes());
        file.extend_from_slice(&1u64.to_le_bytes());
        file.extend_from_slice(&1u64.to_le_bytes());
        let key = b"general.architecture";
        file.extend_from_slice(&(key.len() as u64).to_le_bytes());
        file.extend_from_slice(key);
        file.extend_from_slice(&8u32.to_le_bytes());
        file.extend_from_slice(&13u64.to_le_bytes());
        file.extend_from_slice(b"controlvector");
        let name = b"direction.1";
        file.extend_from_slice(&(name.len() as u64).to_le_bytes());
        file.extend_from_slice(name);
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&2u64.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&0u64.to_le_bytes());
        while !file.len().is_multiple_of(32) {
            file.push(0);
        }
        file.extend_from_slice(&1.5f32.to_le_bytes());
        file.extend_from_slice(&(-2.0f32).to_le_bytes());
        let parsed = parse_gguf(&file).unwrap();
        assert_eq!(parsed.architecture.as_deref(), Some("controlvector"));
        assert_eq!(parsed.tensors[0].values, vec![1.5, -2.0]);
        assert!(parse_gguf(&file[..file.len() - 1]).is_err());
        assert!(parse_gguf(b"GGUX").is_err());
        assert!(parse_gguf(&[]).is_err());
    }
}
