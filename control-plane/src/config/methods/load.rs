//! Moved out of the parent module by STRA-338: impl Config.

#[allow(unused_imports)]
use super::*;

impl Config {
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_path(None)
    }
}
