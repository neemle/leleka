//! Moved out of the parent module by STRA-338: fn build_tables, fn parse_scaled_list, fn strtof_exact, fn parse_dir, fn parse_mode.

#[allow(unused_imports)]
use super::*;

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
pub(super) fn strtof_exact(text: &str) -> Option<f32> {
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
