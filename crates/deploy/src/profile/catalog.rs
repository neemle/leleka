//! The built-in profiles, loading a profile file and picking the profile that fits a GPU.

use super::{BUILTIN, Gpu, Path, Profile};

impl Profile {
    pub fn builtin(name: &str) -> Option<Profile> {
        BUILTIN
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, text)| {
                let profile: Profile =
                    serde_json::from_str(text).expect("built-in profile JSON is valid");
                profile
            })
    }

    pub fn builtins() -> Vec<Profile> {
        BUILTIN
            .iter()
            .map(|(name, _)| Profile::builtin(name).expect("built-in"))
            .collect()
    }

    pub fn from_file(path: &Path) -> Result<Profile, String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("cannot read profile {}: {error}", path.display()))?;
        if bytes.len() > 64 * 1024 {
            return Err("profile file exceeds 64 KiB".into());
        }
        let profile: Profile = serde_json::from_slice(&bytes)
            .map_err(|error| format!("invalid profile {}: {error}", path.display()))?;
        profile.validate()?;
        Ok(profile)
    }

    /// True when the compute capability and VRAM of `gpu` fall inside the selection window.
    pub fn matches(&self, gpu: &Gpu) -> bool {
        let Some(sm) = gpu.sm else { return false };
        (self.select.sm_min..self.select.sm_max).contains(&sm)
            && (self.select.vram_mib_min..self.select.vram_mib_max).contains(&gpu.vram_total_mib)
    }
}

/// Resolve `--profile`: `auto` (or nothing), a built-in name, or a path to a JSON file.
pub fn resolve(spec: Option<&str>, gpu: Option<&Gpu>) -> Result<Profile, String> {
    let spec = spec.unwrap_or("auto");
    if spec != "auto" {
        return resolve_named(spec);
    }
    let gpu = gpu.ok_or(
        "no NVIDIA GPU was detected, so no profile can be selected automatically; pass --profile NAME|FILE",
    )?;
    let matches: Vec<Profile> = Profile::builtins()
        .into_iter()
        .filter(|profile| profile.matches(gpu))
        .collect();
    match matches.len() {
        1 => Ok(matches.into_iter().next().expect("one")),
        0 => Err(format!(
            "no built-in profile fits {} (sm_{}, {} MiB); built-in: {}; write a profile file from `leleka profiles \
            show NAME` and pass --profile FILE",
            gpu.name,
            gpu.sm.map_or("?".into(), |sm| sm.to_string()),
            gpu.vram_total_mib,
            BUILTIN
                .iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>()
                .join(", ")
        )),
        _ => Err("more than one built-in profile matches; pass --profile NAME".into()),
    }
}

/// A built-in profile by name, or a profile file.
fn resolve_named(spec: &str) -> Result<Profile, String> {
    if let Some(profile) = Profile::builtin(spec) {
        return Ok(profile);
    }
    if spec.contains('/') || spec.contains('\\') || spec.ends_with(".json") {
        return Profile::from_file(Path::new(spec));
    }
    let names: Vec<_> = BUILTIN.iter().map(|(name, _)| *name).collect();
    Err(format!(
        "unknown profile {spec:?}; built-in profiles: {}; or pass a JSON file (see `leleka profiles show NAME`)",
        names.join(", ")
    ))
}
