//! The profiles a process can choose from: the shipped ones and the operator's files, and the choice by model digest
//! and measured host.

use crate::kernel_set::GpuGeneration;
use crate::profile::{ModelProfile, ProfileError};

/// The profile files shipped with the binary, for a host with no profile directory.
pub const SHIPPED: [&str; 4] = [
    include_str!("../profiles/flash-next-sm120-32g.yaml"),
    include_str!("../profiles/flash-next-sm86-16g.yaml"),
    include_str!("../profiles/qwen4-35b-sm120-32g.yaml"),
    include_str!("../profiles/qwen4-35b-sm86-16g.yaml"),
];

#[derive(Clone, Copy, Debug)]
pub struct MeasuredHost {
    pub compute_capability: (i32, i32),
    pub vram_mib: u32,
    pub ram_gib: u32,
}

#[derive(Clone, Debug)]
pub struct Catalog {
    /// In the order of preference: the operator's files before the shipped ones.
    profiles: Vec<ModelProfile>,
}

impl Catalog {
    pub fn shipped() -> Self {
        let parse = |text| ModelProfile::parse(text).expect("a shipped profile is valid (tested)");
        Self { profiles: SHIPPED.map(parse).into() }
    }

    /// Prefer an operator's profile over the shipped ones; one with a shipped id replaces it.
    pub fn add(&mut self, text: &str) -> Result<(), ProfileError> {
        let profile = ModelProfile::parse(text)?;
        self.profiles.retain(|other| other.id != profile.id);
        self.profiles.insert(0, profile);
        Ok(())
    }

    pub fn profiles(&self) -> &[ModelProfile] {
        &self.profiles
    }

    /// The first profile that pins these shard digests (hex, in shard order).
    pub fn by_digests(&self, digests: &[&str]) -> Option<&ModelProfile> {
        self.profiles.iter().find(|profile| pins(profile, digests))
    }

    /// The profile for this model on this host.
    pub fn select(&self, digests: &[&str], host: MeasuredHost) -> Option<&ModelProfile> {
        let (major, minor) = host.compute_capability;
        let generation = GpuGeneration::of_compute_capability(major, minor)?;
        self.profiles.iter().filter(|profile| pins(profile, digests)).find(|profile| {
            let wanted = profile.host;
            wanted.gpu_generation == generation
                && (wanted.vram_mib_min..=wanted.vram_mib_max).contains(&host.vram_mib)
                && host.ram_gib >= wanted.ram_gib_min
        })
    }
}

fn pins(profile: &ModelProfile, digests: &[&str]) -> bool {
    profile
        .model
        .as_ref()
        .is_some_and(|model| model.shards.iter().map(|shard| shard.sha256.as_str()).eq(digests.iter().copied()))
}
