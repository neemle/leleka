//! Preflight of the experimental control-vector setting: every listed GGUF file is read and checked (absolute path,
//! finite scale, f32 direction tensors of one width) before the engine arguments that load it are built. A bad file
//! stops the start instead of failing inside the engine.

use super::{ControlVector, ControlVectorFile, fs};

use leleka_serving_policy::cvec::{Mode, VectorFile};

/// A control vector file must be an absolute path without separators of the argument list, with a finite scale.
fn check_entry(file: &ControlVectorFile) -> Result<(), String> {
    if !file.path.is_absolute() || file.path.to_str().is_none_or(|p| p.contains([',', '\n'])) {
        return Err("control_vector file paths must be absolute, without commas".into());
    }
    if !file.scale.is_finite() {
        return Err("control_vector scale must be finite".into());
    }
    Ok(())
}

/// The file read and parsed as a control vector GGUF.
fn read_vector(file: &ControlVectorFile) -> Result<VectorFile, String> {
    let metadata = fs::metadata(&file.path)
        .map_err(|error| format!("control_vector {}: {error}", file.path.display()))?;
    if !metadata.is_file() || metadata.len() > 256 * 1024 * 1024 {
        return Err(format!(
            "control_vector {} must be a regular file of at most 256 MiB",
            file.path.display()
        ));
    }
    let parsed = leleka_serving_policy::cvec::parse_gguf(
        &fs::read(&file.path)
            .map_err(|error| format!("control_vector {}: {error}", file.path.display()))?,
    )
    .map_err(|error| format!("control_vector {}: {error}", file.path.display()))?;
    if parsed.architecture.as_deref() != Some("controlvector") {
        return Err(format!(
            "control_vector {}: not a control vector GGUF (general.architecture is not 'controlvector')",
            file.path.display()
        ));
    }
    Ok(parsed)
}

/// One `direction.<layer>` tensor: F32, and of the same width as the others across all files.
fn check_direction(
    tensor: &leleka_serving_policy::cvec::VectorTensor,
    file: &ControlVectorFile,
    width: &mut Option<u64>,
) -> Result<(), String> {
    if tensor.kind != 0 {
        return Err(format!(
            "control_vector {}: {} must be f32",
            file.path.display(),
            tensor.name
        ));
    }
    if *width.get_or_insert(tensor.elements) != tensor.elements {
        return Err(format!(
            "control_vector {}: direction tensors differ in width",
            file.path.display()
        ));
    }
    Ok(())
}

/// The `direction.<layer>` tensors of a file: at least one, all checked.
fn check_directions(
    parsed: &VectorFile,
    file: &ControlVectorFile,
    width: &mut Option<u64>,
) -> Result<(), String> {
    let mut found = false;
    for tensor in parsed
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("direction."))
    {
        check_direction(tensor, file, width)?;
        found = true;
    }
    if !found {
        return Err(format!(
            "control_vector {}: no direction.<layer> tensors",
            file.path.display()
        ));
    }
    Ok(())
}
impl ControlVector {
    /// The engine arguments for this vector after checking the files (GGUF control vectors with
    /// F32 `direction.<layer>` tensors of one width), so a typo stops the start, not the load.
    pub(super) fn engine_args(&self) -> Result<Vec<String>, String> {
        if self.files.is_empty() || self.files.len() > 16 {
            return Err("control_vector.files needs 1 to 16 files".into());
        }
        let mode = self.checked_mode()?;
        let mut width: Option<u64> = None;
        let mut list = Vec::new();
        for file in &self.files {
            check_entry(file)?;
            check_directions(&read_vector(file)?, file, &mut width)?;
            list.push(format!("{}:{}", file.path.display(), file.scale));
        }
        Ok(self.arguments(&list, mode))
    }

    /// The `mode` and `dir` settings, which must agree: a single layer needs project mode.
    fn checked_mode(&self) -> Result<Mode, String> {
        let mode = match self.mode.as_deref() {
            None => Mode::Add,
            Some(text) => leleka_serving_policy::cvec::parse_mode(text)?,
        };
        let single = match self.dir.as_deref() {
            None => -1,
            Some(text) => leleka_serving_policy::cvec::parse_dir(text)?,
        };
        if single >= 0 && mode != Mode::Project {
            return Err("control_vector.dir single:L needs mode project".into());
        }
        Ok(mode)
    }

    /// The flags that carry the checked files, the mode, the direction layer and the layer range.
    fn arguments(&self, list: &[String], mode: Mode) -> Vec<String> {
        let mut args = vec!["--control-vector-scaled".to_owned(), list.join(",")];
        args.extend([
            "--cvec-mode".to_owned(),
            if mode == Mode::Project {
                "project"
            } else {
                "add"
            }
            .to_owned(),
        ]);
        if let Some(dir) = &self.dir {
            args.extend(["--cvec-dir".to_owned(), dir.clone()]);
        }
        if let Some([first, last]) = self.layer_range {
            args.extend([
                "--control-vector-layer-range".to_owned(),
                first.to_string(),
                last.to_string(),
            ]);
        }
        args
    }
}
