//! `Config::load`: the entry point without an explicit file path; the file is then chosen by `STRATA_CONFIG`.

use super::Config;

impl Config {
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_path(None)
    }
}
