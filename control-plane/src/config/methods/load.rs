//! Methods of `Config`: `load`.
//! Split out of `methods` to keep its files under the line limit.

use super::Config;

impl Config {
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_path(None)
    }
}
