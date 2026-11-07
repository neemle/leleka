//! `MANIFEST.json` of a release tarball (written by `scripts/package-release.sh`): what was built, from which
//! commit, with which features, and the SHA-256 of every binary. `up` uses it to verify the binaries it installs
//! and to know whether the sm_86 companion PTX are inside.
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub version: String,
    pub git_commit: String,
    /// Cargo features the runtime binaries were built with (`sm86` among them for a two-architecture build).
    #[serde(default)]
    pub features: Vec<String>,
    /// Binary name -> lower-case hex SHA-256.
    #[serde(default)]
    pub binaries: BTreeMap<String, String>,
}

impl Manifest {
    pub fn has_sm86(&self) -> bool {
        self.features.iter().any(|f| f == "sm86")
    }

    pub fn parse(text: &str) -> Result<Manifest, String> {
        let manifest: Manifest =
            serde_json::from_str(text).map_err(|e| format!("invalid MANIFEST.json: {e}"))?;
        if manifest.schema_version != 1 {
            return Err(format!(
                "MANIFEST.json schema_version {} is not supported",
                manifest.schema_version
            ));
        }
        for (name, digest) in &manifest.binaries {
            if name.contains('/')
                || digest.len() != 64
                || !digest.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(format!(
                    "MANIFEST.json entry {name:?} is not a name and a SHA-256"
                ));
            }
        }
        Ok(manifest)
    }

    /// Look for `MANIFEST.json` next to `bin_dir` (`PREFIX/MANIFEST.json`) or inside it.
    pub fn find(bin_dir: &Path) -> Option<Result<Manifest, String>> {
        [
            bin_dir.parent().map(|p| p.join("MANIFEST.json")),
            Some(bin_dir.join("MANIFEST.json")),
        ]
        .into_iter()
        .flatten()
        .find(|path| path.is_file())
        .map(|path| {
            let text = std::fs::read_to_string(&path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            Manifest::parse(&text)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_features_and_digests() {
        let digest = "a".repeat(64);
        let text = format!(
            "{{\"schema_version\":1,\"version\":\"0.1.0\",\"git_commit\":\"abc\",\
            \"features\":[\"sm86\"],\"binaries\":{{\"leleka\":\"{digest}\"}},\"extra\":1}}"
        );
        let manifest = Manifest::parse(&text).unwrap();
        assert!(manifest.has_sm86());
        assert_eq!(manifest.binaries["leleka"], digest);
        assert!(Manifest::parse(r#"{"schema_version":2,"version":"","git_commit":""}"#).is_err());
        assert!(
            Manifest::parse(
                r#"{"schema_version":1,"version":"","git_commit":"","binaries":{"a/b":"00"}}"#
            )
            .is_err()
        );
        assert!(
            !Manifest::parse(r#"{"schema_version":1,"version":"","git_commit":""}"#)
                .unwrap()
                .has_sm86()
        );
    }
}
