//! KAR-backed routed-expert weight SOURCE (levels 2..=5, optional overlay).
//!
//! An operator-supplied, SHA-256-pinned KAR-2 archive (plus an optional
//! higher-precision overlay archive) supplies the routed `ffn_{gate,up,down}_exps`
//! matrices of every layer in place of the GGUF/MMQ expert path. Each routed
//! expert FFN is decoded on demand: the level planner selects archive and level
//! per class policy, the stager reads exactly the byte ranges the window needs
//! from the retained, verified descriptor, and the closed CUDA program
//! (`leleka_cuda_driver::kar_decode_levels_gpu`) decodes to a bounded F32
//! scratch, multiplies, applies SwiGLU and returns `hidden` finite values.
//!
//! Fail-closed conventions kept from the neighbouring sources:
//! - the whole archive (SHA-256 pin and every payload CRC) is verified on the
//!   retained descriptor before any record is trusted; the file length is
//!   rechecked on every read;
//! - the complete layer/role/shape/level map is validated at load, not lazily;
//! - scratch is checked against both an operator budget and the context's
//!   remaining device budget before any allocation;
//! - the CUDA program refuses to load while its PTX pin is zero.
//!
//! Not verified on a GPU: see `docs/experiments/2026-10-14-kar-levels-gpu-port.md`.
#![allow(dead_code)]

use super::kar_levels::{
    ArchiveSlot, ArchiveView, ClassLevels, GpuRows, KarLevelSelector, KarLevelsError, LevelPolicy,
    ScratchBytes,
};
use leleka_cuda_driver::Context;
use leleka_model_format::kar::KarInspection;
use leleka_model_format::kar_levels::{expert_scratch, stage_window};
use sha2::{Digest, Sha256};
use std::{fmt, fs::File, path::PathBuf};

pub(crate) const LAYERS: u32 = 48;
pub(crate) const EXPERTS: u32 = 512;
pub(crate) const HIDDEN: u64 = 2560;
pub(crate) const FF: u64 = 640;

/// A pinned archive on the local filesystem. Never sourced from RPCs.
pub struct KarArchiveRef {
    pub path: PathBuf,
    pub sha256: [u8; 32],
}
/// Runtime levels (2..=5) per archive; the source serves only routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KarExpertLevels {
    pub base: u8,
    pub overlay: u8,
}
/// Operator-owned immutable inputs. The overlay is the already
/// provenance-verified output of `strata-next model resolve-kar-overlay`.
pub struct KarExpertSourceConfig {
    pub base: KarArchiveRef,
    pub overlay: Option<KarArchiveRef>,
    pub levels: KarExpertLevels,
    /// Upper bound on device scratch of one expert FFN (aligned bytes).
    pub scratch_budget_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum KarSourceError {
    Config(&'static str),
    Open,
    Verify,
    Layout(&'static str),
    Level(KarLevelsError),
    Read,
    HostAllocation,
    Budget,
    Unsupported,
    Device(&'static str),
    NonFinite,
}
impl fmt::Display for KarSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "KAR expert source: {self:?}")
    }
}
impl std::error::Error for KarSourceError {}
impl From<KarLevelsError> for KarSourceError {
    fn from(error: KarLevelsError) -> Self {
        Self::Level(error)
    }
}
type Result<T> = std::result::Result<T, KarSourceError>;

pub(crate) struct KarExpertSource {
    selector: KarLevelSelector,
    base: KarInspection,
    overlay: Option<KarInspection>,
    scratch_budget: u64,
    identity: [u8; 32],
}

impl KarExpertSource {
    /// Verify and map both archives. Everything fallible and everything
    /// shape-related happens here; nothing is validated lazily on first use.
    pub(crate) fn open(config: &KarExpertSourceConfig) -> Result<Self> {
        let levels = ClassLevels::uniform(config.levels.base)
            .and_then(|base| Ok((base, ClassLevels::uniform(config.levels.overlay)?)))
            .map_err(KarSourceError::Level)?;
        if config.scratch_budget_bytes == 0 {
            return Err(KarSourceError::Config(
                "KAR scratch budget must be positive",
            ));
        }
        let (base, base_view) = open_archive(&config.base)?;
        let (overlay, overlay_view) = match &config.overlay {
            Some(reference) => {
                let (inspection, view) = open_archive(reference)?;
                (Some(inspection), Some(view))
            }
            None => (None, None),
        };
        let selector = KarLevelSelector::new(
            base_view,
            overlay_view,
            LevelPolicy {
                base: levels.0,
                overlay: levels.1,
            },
        )?;
        let source = Self {
            selector,
            base,
            overlay,
            scratch_budget: config.scratch_budget_bytes,
            identity: config_identity_digest(config),
        };
        source.validate_map()?;
        Ok(source)
    }

    /// 48 layers x gate/up/down, exact shapes, plannable first and last expert.
    fn validate_map(&self) -> Result<()> {
        Ok(self
            .selector
            .validate_expert_map(LAYERS, EXPERTS, HIDDEN, FF)?)
    }

    /// Identity of this source: archive pins, overlay presence and levels.
    pub(crate) fn identity_digest(&self) -> &[u8; 32] {
        &self.identity
    }
    pub(crate) fn layer_count(&self) -> u32 {
        LAYERS
    }
    pub(crate) fn expert_count(&self) -> u32 {
        EXPERTS
    }
    pub(crate) fn scratch_budget(&self) -> u64 {
        self.scratch_budget
    }

    /// Plan the three matrices of one routed expert at their policy levels.
    pub(crate) fn plan_expert(&self, layer: u32, expert: u32) -> Result<[GpuRows; 3]> {
        if layer >= LAYERS || expert >= EXPERTS {
            return Err(KarSourceError::Layout("KAR expert index outside the map"));
        }
        Ok(self.selector.plan_expert(layer, expert)?)
    }

    /// Stage one planned matrix from the archive that serves it.
    pub(crate) fn stage(&self, rows: &GpuRows) -> Result<Vec<u8>> {
        match rows.window.slot {
            ArchiveSlot::Base => stage_window(&self.base, &rows.window.plan),
            ArchiveSlot::Overlay => stage_window(
                self.overlay.as_ref().ok_or(KarSourceError::Layout(
                    "overlay-served record without an overlay archive",
                ))?,
                &rows.window.plan,
            ),
        }
        .map_err(KarSourceError::Level)
    }

    /// Admission against the operator budget and the context's remaining
    /// device budget; performed before any allocation or launch.
    pub(crate) fn admit_scratch(
        &self,
        rows: &[GpuRows; 3],
        available_device: u64,
    ) -> Result<ScratchBytes> {
        let scratch = expert_scratch(rows);
        if scratch.aligned > self.scratch_budget || scratch.aligned > available_device {
            return Err(KarSourceError::Budget);
        }
        Ok(scratch)
    }

    /// Compute one routed expert FFN (`hidden` finite outputs). Linux CUDA only.
    pub(crate) fn routed_mlp(
        &self,
        context: &Context<'_>,
        layer: u32,
        expert: u32,
        input: &[f32],
    ) -> Result<Box<[f32]>> {
        if input.len() as u64 != HIDDEN || input.iter().any(|v| !v.is_finite()) {
            return Err(KarSourceError::NonFinite);
        }
        let rows = self.plan_expert(layer, expert)?;
        let available = context
            .budget_bytes()
            .saturating_sub(context.allocated_bytes()) as u64;
        self.admit_scratch(&rows, available)?;
        let packets = [
            self.stage(&rows[0])?,
            self.stage(&rows[1])?,
            self.stage(&rows[2])?,
        ];
        run_device(context, &rows, &packets, input)
    }
}

fn open_archive(reference: &KarArchiveRef) -> Result<(KarInspection, ArchiveView)> {
    let file = File::open(&reference.path).map_err(|_| KarSourceError::Open)?;
    if !file.metadata().map_err(|_| KarSourceError::Open)?.is_file() {
        return Err(KarSourceError::Open);
    }
    let mut inspection = KarInspection::inspect(file).map_err(|_| KarSourceError::Open)?;
    // Full SHA-256 pin + every payload CRC on the retained descriptor.
    inspection
        .verify_archive(&reference.sha256)
        .map_err(|_| KarSourceError::Verify)?;
    let view = ArchiveView::from_inspection(&inspection, reference.sha256)
        .map_err(|_| KarSourceError::Layout("KAR nested record directory is invalid"))?;
    Ok((inspection, view))
}

pub(crate) fn config_identity_digest(config: &KarExpertSourceConfig) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"leleka-kar-expert-source-v1\n");
    digest.update(config.base.sha256);
    match &config.overlay {
        Some(overlay) => {
            digest.update([1]);
            digest.update(overlay.sha256);
        }
        None => digest.update([0]),
    }
    digest.update([config.levels.base, config.levels.overlay]);
    digest.finalize().into()
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn run_device(
    context: &Context<'_>,
    rows: &[GpuRows; 3],
    packets: &[Vec<u8>; 3],
    input: &[f32],
) -> Result<Box<[f32]>> {
    use super::kar_levels::{driver_geometry, driver_shape};
    use leleka_cuda_driver::kar_decode_levels::KarDecodeError;
    use leleka_cuda_driver::kar_decode_levels_gpu::{KarDecodeLevels, KarMatrix};
    let matrix = |i: usize| -> Result<KarMatrix<'_>> {
        // The driver derives the launch geometry independently; any
        // disagreement with the planner is drift and must never launch.
        let geometry = driver_geometry(&rows[i].window.plan).ok_or(KarSourceError::Layout(
            "planner and driver geometry disagree",
        ))?;
        Ok(KarMatrix {
            geometry,
            shape: driver_shape(&rows[i]),
            packet: &packets[i],
        })
    };
    let map = |error: KarDecodeError| match error {
        KarDecodeError::Unpinned => KarSourceError::Unsupported,
        KarDecodeError::NonFinite => KarSourceError::NonFinite,
        KarDecodeError::DeviceStatus(_) => KarSourceError::Device("device status"),
        KarDecodeError::Invalid(reason) => KarSourceError::Device(reason),
        KarDecodeError::Driver(leleka_cuda_driver::Error::BudgetExceeded)
        | KarDecodeError::Driver(leleka_cuda_driver::Error::HostAllocation) => {
            KarSourceError::Budget
        }
        KarDecodeError::Driver(_) => KarSourceError::Device("driver"),
    };
    let (gate, up, down) = (matrix(0)?, matrix(1)?, matrix(2)?);
    let program = KarDecodeLevels::open(context).map_err(map)?;
    program
        .expert_mlp_to_host(&gate, &up, &down, input)
        .map(Vec::into_boxed_slice)
        .map_err(map)
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
fn run_device(
    _: &Context<'_>,
    _: &[GpuRows; 3],
    _: &[Vec<u8>; 3],
    _: &[f32],
) -> Result<Box<[f32]>> {
    Err(KarSourceError::Unsupported)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(overlay: bool, base_level: u8, overlay_level: u8) -> KarExpertSourceConfig {
        KarExpertSourceConfig {
            base: KarArchiveRef {
                path: PathBuf::from("/nonexistent/base.kar"),
                sha256: [1; 32],
            },
            overlay: overlay.then(|| KarArchiveRef {
                path: PathBuf::from("/nonexistent/overlay.kar"),
                sha256: [2; 32],
            }),
            levels: KarExpertLevels {
                base: base_level,
                overlay: overlay_level,
            },
            scratch_budget_bytes: 1 << 20,
        }
    }

    #[test]
    fn identity_digest_binds_pins_overlay_presence_and_levels() {
        let base = config_identity_digest(&config(false, 2, 3));
        assert_ne!(base, config_identity_digest(&config(true, 2, 3)));
        assert_ne!(base, config_identity_digest(&config(false, 3, 3)));
        assert_ne!(
            config_identity_digest(&config(true, 2, 3)),
            config_identity_digest(&config(true, 2, 4))
        );
        assert_eq!(base, config_identity_digest(&config(false, 2, 3)));
    }

    #[test]
    fn open_fails_closed_before_touching_files_on_bad_policy_or_budget() {
        for bad in [(1u8, 3u8), (2, 6), (0, 0), (9, 2)] {
            assert!(matches!(
                KarExpertSource::open(&config(false, bad.0, bad.1)),
                Err(KarSourceError::Level(_))
            ));
        }
        let mut zero = config(false, 2, 3);
        zero.scratch_budget_bytes = 0;
        assert_eq!(
            KarExpertSource::open(&zero).err(),
            Some(KarSourceError::Config(
                "KAR scratch budget must be positive"
            ))
        );
        // A missing archive is an Open failure, never a panic or partial source.
        assert_eq!(
            KarExpertSource::open(&config(false, 2, 3)).err(),
            Some(KarSourceError::Open)
        );
    }
}
