//! Unit tests of the expert-usage table handling: the embedded table, the "expert tier ON/OFF" report and the sources
//! the table is taken from, over a small fixture table whose digest stands in for the pinned one.

use super::*;
use std::cell::RefCell;

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "leleka-expert-profile-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A small stand-in for the table; the real digest is pinned, tests pin the digest of this fixture instead.
const FIXTURE: &[u8] = b"STRP\x01\x00\x00\x00 a small fixture, not a routing table";

fn fixture_digest() -> String {
    sha256_hex(FIXTURE)
}

fn config(assets: &Path, expert_tier: bool, with_env: bool) -> RunConfig {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.expert_profile_sha256 = Some(fixture_digest());
    let dirs = crate::layout::Dirs {
        prefix: assets.join("p"),
        state: assets.join("s"),
        assets: assets.to_path_buf(),
    };
    let ports = crate::config::Ports {
        api: "127.0.0.1:8081".into(),
        engine: "127.0.0.1:18766".into(),
        daemon: "127.0.0.1:18080".into(),
    };
    let mut env = BTreeMap::new();
    if with_env {
        env.insert(
            PROFILE_ENV.to_owned(),
            assets.join("data/expert-profile.bin").display().to_string(),
        );
        env.insert(SLOTS_ENV.to_owned(), "auto".to_owned());
    }
    let mut config = RunConfig::new(&dirs, ports, 0, profile, env);
    config.expert_tier = expert_tier;
    config
}

mod embedded_table;
mod report;
mod sources;
