//! The converter's output directory: the arm files and one JSON record per file under `records/`. A file appears
//! under its name only when it is whole; a record only after its file. Nothing else is written or removed.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

const RECORDS: &str = "records";

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

pub struct OutDir {
    root: PathBuf,
}

impl OutDir {
    pub fn open(root: &Path) -> Result<Self, String> {
        fs::create_dir_all(root.join(RECORDS)).map_err(|error| format!("{}: {error}", root.display()))?;
        Ok(Self { root: root.to_path_buf() })
    }

    pub fn write(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let (part, whole) = (self.root.join(format!("{name}.part")), self.root.join(name));
        fs::write(&part, bytes)
            .and_then(|()| fs::rename(&part, &whole))
            .map_err(|error| format!("{}: {error}", whole.display()))
    }

    pub fn write_record(&self, name: &str, record: &Value) -> Result<(), String> {
        self.write(&format!("{RECORDS}/{name}.json"), record.to_string().as_bytes())
    }

    /// True once the file was made; it may have been moved elsewhere since.
    pub fn has_record(&self, name: &str) -> bool {
        self.root.join(RECORDS).join(format!("{name}.json")).is_file()
    }

    pub fn records(&self) -> Result<Vec<Value>, String> {
        let dir = self.root.join(RECORDS);
        let entries = fs::read_dir(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
        let mut records = Vec::new();
        for entry in entries {
            let path = entry.map_err(|error| error.to_string())?.path();
            if path.extension().is_some_and(|extension| extension == "json") {
                let text = fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
                records.push(serde_json::from_slice(&text).map_err(|error| format!("{}: {error}", path.display()))?);
            }
        }
        Ok(records)
    }
}
