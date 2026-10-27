//! Process-wide serving context: the cell count every context-linear buffer is sized from, and the RoPE
//! scaling constants the analytic rotation kernels take as arguments.
//!
//! This mirrors the Original, where `rope_scaling_set()` is "called once from the engine's startup ... before
//! any graph exists" because the K already in the cache is stored post-RoPE and "a mid-run change would mix two
//! scalings in one cache". The same holds for the cell count: sessions, host mappings and page tables are
//! sized from it. Call [`configure_serving_context`] once before creating any [`crate::Context`] user; an
//! unconfigured process behaves exactly as before (`262144` cells, identity RoPE).

use crate::{Error, Result};
use leleka_context::{
    geometry::{QsaGeometry, TRAINED_CELLS},
    rope_scaling::{RopeKernelArgs, RopeScaling},
};
use std::sync::OnceLock;

/// The context the model was trained over, in cells.
pub const TRAINED_CONTEXT_CELLS: usize = TRAINED_CELLS;
/// The largest context the charter requires, in cells.
pub const MAX_CONTEXT_CELLS: usize = leleka_context::geometry::MAX_CELLS;
/// Rotated dimensions of the QSA layers (`QsaShapes::n_rot`).
const N_ROT: i32 = 64;

/// What [`configure_serving_context`] fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServingContext {
    pub geometry: QsaGeometry,
    pub rope: RopeScaling,
    pub rope_args: RopeKernelArgs,
}

impl ServingContext {
    /// The unconfigured default: `262144` cells and the identity RoPE.
    pub fn trained() -> Self {
        Self {
            geometry: QsaGeometry::TRAINED,
            rope: RopeScaling::default(),
            rope_args: RopeKernelArgs::default(),
        }
    }
    /// Whether any RoPE argument differs from the identity the committed PTX bakes.
    pub fn rope_is_scaled(&self) -> bool {
        self.rope_args != RopeKernelArgs::default()
    }
}

static SERVING: OnceLock<ServingContext> = OnceLock::new();

/// Fix the serving context for this process. The first call wins; a later call must request the same values.
/// `cells` must be a positive multiple of 4 no larger than [`MAX_CONTEXT_CELLS`], the scaling must satisfy
/// `rope_scaling_invalid`, and a context past the trained one requires an active scaling (the stock angles are
/// out of spec there, `setup.py`).
pub fn configure_serving_context(cells: usize, rope: &RopeScaling) -> Result<()> {
    let geometry = QsaGeometry::new(cells)
        .map_err(|_| Error::InvalidDriverValue("serving context cell count"))?;
    rope.validate()
        .map_err(|_| Error::InvalidDriverValue("serving context rope scaling"))?;
    if cells > TRAINED_CELLS && rope.kind == leleka_context::rope_scaling::RopeScalingType::None {
        return Err(Error::InvalidDriverValue(
            "contexts past the trained one need RoPE scaling",
        ));
    }
    let wanted = ServingContext {
        geometry,
        rope: *rope,
        rope_args: rope.kernel_args(N_ROT),
    };
    let got = SERVING.get_or_init(|| wanted);
    if *got == wanted {
        Ok(())
    } else {
        Err(Error::InvalidDriverValue(
            "serving context already configured differently",
        ))
    }
}

/// The configured serving context, or the trained default when none was configured.
pub fn serving_context() -> ServingContext {
    SERVING
        .get()
        .copied()
        .unwrap_or_else(ServingContext::trained)
}

/// The geometry every context-linear size is derived from.
pub(crate) fn geometry() -> QsaGeometry {
    serving_context().geometry
}

/// The resident KV window (cells per QSA layer kept in VRAM, `--kv-resident`) of the default configuration.
pub const KV_RESIDENT_DEFAULT_CELLS: usize = leleka_context::geometry::KV_RESIDENT_DEFAULT_CELLS;
/// `qsa_kv_resident_min()`.
pub const KV_RESIDENT_MIN_CELLS: usize = leleka_context::geometry::KV_RESIDENT_MIN_CELLS;

static KV_RESIDENT: OnceLock<usize> = OnceLock::new();

/// Fix the resident KV window of the streamed QSA layers for this process (`--kv-resident N`, the Original's
/// `qsa_set_kv_resident` before any state exists). `0` keeps the whole context resident; a positive count is
/// raised to `qsa_kv_resident_min()` (20480) and rounded up to whole pages. The first call wins; a later call
/// must request the same count. Every owner sizes its pool from the value when it is created and launches
/// with its own slot count, so an owner created before this call keeps the default window consistently.
pub fn configure_kv_resident(cells: usize) -> Result<()> {
    geometry()
        .resident_pages_for(cells)
        .map_err(|_| Error::InvalidDriverValue("resident KV window"))?;
    if *KV_RESIDENT.get_or_init(|| cells) == cells {
        Ok(())
    } else {
        Err(Error::InvalidDriverValue(
            "resident KV window already configured differently",
        ))
    }
}

/// The configured resident KV window in cells (the default 32768 when none was configured).
pub fn kv_resident_cells() -> usize {
    KV_RESIDENT
        .get()
        .copied()
        .unwrap_or(KV_RESIDENT_DEFAULT_CELLS)
}

/// Resident pages (VRAM slots) a new streamed QSA owner allocates.
pub(crate) fn kv_resident_pages() -> Result<usize> {
    geometry()
        .resident_pages_for(kv_resident_cells())
        .map_err(|_| Error::InvalidDriverValue("resident KV window"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_context::rope_scaling::RopeScalingType;

    #[test]
    fn unconfigured_process_is_the_trained_identity() {
        let c = ServingContext::trained();
        assert_eq!(c.geometry.cells(), 262_144);
        assert!(!c.rope_is_scaled());
    }

    #[test]
    fn the_default_resident_window_is_the_frozen_8192_page_pool() {
        assert_eq!(KV_RESIDENT_DEFAULT_CELLS, 32_768);
        assert!(geometry().resident_pages_for(KV_RESIDENT_DEFAULT_CELLS) == Ok(8192));
        assert!(configure_kv_resident(MAX_CONTEXT_CELLS + 4).is_err());
    }

    /// Wherever the Original streams a layer (`kv_plan` mode 1, golden-tested in `leleka-experimental-ref`)
    /// the Rust owner allocates exactly its slot count.
    #[test]
    fn resident_pages_are_the_originals_kv_plan_slots() {
        use leleka_experimental_ref::{
            kv_stream::{PlanSwitches, StreamMode, kv_plan},
            layout::QsaShapes,
        };
        let shapes = QsaShapes::real();
        let mut streamed = 0;
        for cells in [8_192usize, 40_960, 65_536, 262_144, 393_216, 524_288] {
            let g = QsaGeometry::new(cells).unwrap();
            for resident in [1usize, 20_480, 20_481, 32_768, 100_000, 262_144] {
                let p = kv_plan(&shapes, cells as i64, 0, resident as i64, PlanSwitches::default());
                if p.mode == StreamMode::Streamed {
                    assert_eq!(g.resident_pages_for(resident), Ok(p.slots as usize), "{cells} {resident}");
                    streamed += 1;
                }
            }
        }
        assert!(streamed > 10);
    }

    #[test]
    fn refuses_past_trained_without_scaling_and_bad_counts() {
        assert!(configure_serving_context(524_288, &RopeScaling::default()).is_err());
        assert!(configure_serving_context(3, &RopeScaling::default()).is_err());
        assert!(configure_serving_context(0, &RopeScaling::default()).is_err());
        let bad = RopeScaling {
            kind: RopeScalingType::YaRN,
            factor: 0.5,
            ..RopeScaling::default()
        };
        assert!(configure_serving_context(524_288, &bad).is_err());
    }
}
