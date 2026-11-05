//! Moved out of the parent module by STRA-338: impl ControlVector.

#[allow(unused_imports)]
use super::*;

impl ControlVector {
    /// The engine arguments for this vector after checking the files (GGUF control vectors with
    /// F32 `direction.<layer>` tensors of one width), so a typo stops the start, not the load.
    pub(super) fn engine_args(&self) -> Result<Vec<String>, String> {
        if self.files.is_empty() || self.files.len() > 16 {
            return Err("control_vector.files needs 1 to 16 files".into());
        }
        let mode = match self.mode.as_deref() {
            None => leleka_serving_policy::cvec::Mode::Add,
            Some(text) => leleka_serving_policy::cvec::parse_mode(text)?,
        };
        let single = match self.dir.as_deref() {
            None => -1,
            Some(text) => leleka_serving_policy::cvec::parse_dir(text)?,
        };
        if single >= 0 && mode != leleka_serving_policy::cvec::Mode::Project {
            return Err("control_vector.dir single:L needs mode project".into());
        }
        let mut width: Option<u64> = None;
        let mut list = Vec::new();
        for file in &self.files {
            if !file.path.is_absolute()
                || file.path.to_str().is_none_or(|p| p.contains([',', '\n']))
            {
                return Err("control_vector file paths must be absolute, without commas".into());
            }
            if !file.scale.is_finite() {
                return Err("control_vector scale must be finite".into());
            }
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
            let mut found = false;
            for tensor in parsed
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("direction."))
            {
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
                found = true;
            }
            if !found {
                return Err(format!(
                    "control_vector {}: no direction.<layer> tensors",
                    file.path.display()
                ));
            }
            list.push(format!("{}:{}", file.path.display(), file.scale));
        }
        let mut args = vec!["--control-vector-scaled".to_owned(), list.join(",")];
        args.extend([
            "--cvec-mode".to_owned(),
            if mode == leleka_serving_policy::cvec::Mode::Project {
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
        Ok(args)
    }
}
