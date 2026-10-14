//! Pure KAR level selection for the CUDA expert/dense decode path.
//!
//! Given the NESTED records of an already verified base archive, an optional
//! higher-precision overlay archive, and a per-tensor-class level policy, this
//! module resolves for one tensor exactly which archive supplies it, at which
//! runtime level (2..=5), which archive byte ranges the stager must copy for a
//! bounded window or expert matrix, the resulting device launch geometry, and
//! the scratch bytes it costs against a budget.
//!
//! It performs no I/O, owns no CUDA state and verifies nothing about archive
//! contents: archive identity, payload CRCs and overlay provenance (see
//! `strata-next model resolve-kar-overlay`) are the loader's responsibility
//! and must have succeeded before records are handed in. An overlay replaces a
//! base record by name; it is never an additive residual.
//!
//! Nothing here claims a speed or quality outcome; levels are policy inputs
//! and lower tensor error alone does not pass the model-quality gate.
#![allow(dead_code)]

use leleka_cuda_driver::kar_decode_levels::{
    DecodeGeometry, MAX_LEVEL, MIN_LEVEL, MultiplyGeometry, STATUS_BYTES,
};
use leleka_model_format::kar::{KarInspection, KarNestedRecord};
use leleka_model_format::kar_kernel_model::{self as model, KernelModelError, RowPlan, WindowPlan};
use std::{collections::BTreeMap, fmt};

/// Granularity `cuMemAlloc` budgets are accounted at here (a conservative
/// planning constant, not a measured allocator property).
pub(crate) const SCRATCH_ALIGN: u64 = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum KarLevelsError {
    Policy(&'static str),
    UnknownTensor(String),
    /// The kernel-model planner refused the window (level/dial/range/layout).
    Window {
        tensor: String,
        reason: KernelModelError,
    },
    Overlay(&'static str),
    /// Planner output disagrees with the driver's own geometry derivation.
    GeometryMismatch(String),
    Budget {
        needed: u64,
        available: u64,
    },
}
impl fmt::Display for KarLevelsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Policy(reason) | Self::Overlay(reason) => f.write_str(reason),
            Self::UnknownTensor(name) => write!(f, "KAR tensor {name} is not a NESTED record"),
            Self::Window { tensor, reason } => write!(f, "{tensor}: {reason}"),
            Self::GeometryMismatch(name) => {
                write!(f, "{name}: planner and driver geometry disagree")
            }
            Self::Budget { needed, available } => write!(
                f,
                "KAR scratch needs {needed} bytes but only {available} remain"
            ),
        }
    }
}
impl std::error::Error for KarLevelsError {}
type Result<T> = std::result::Result<T, KarLevelsError>;

// ------------------------------------------------------------------ classes

/// Tensor classes a level policy distinguishes. Classification is by the
/// GGUF-style tensor name suffix and is deliberately coarse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum TensorClass {
    RoutedExpert,
    SharedExpert,
    DenseFfn,
    Attention,
    Embedding,
    Output,
    Other,
}
impl TensorClass {
    pub(crate) const ALL: [TensorClass; 7] = [
        Self::RoutedExpert,
        Self::SharedExpert,
        Self::DenseFfn,
        Self::Attention,
        Self::Embedding,
        Self::Output,
        Self::Other,
    ];
    pub(crate) fn classify(name: &str) -> Self {
        let tail = name.rsplit('.').nth(1).unwrap_or(name);
        if tail.ends_with("_exps") {
            Self::RoutedExpert
        } else if tail.ends_with("_shexp") {
            Self::SharedExpert
        } else if matches!(tail, "ffn_gate" | "ffn_up" | "ffn_down") {
            Self::DenseFfn
        } else if tail.starts_with("attn_") || tail.starts_with("ssm_") {
            Self::Attention
        } else if tail.ends_with("token_embd") {
            Self::Embedding
        } else if name == "output.weight" {
            Self::Output
        } else {
            Self::Other
        }
    }
    fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|c| *c == self)
            .expect("class is in ALL")
    }
}

/// A level per class with a fallback. Every level is bounded to 2..=5 at
/// construction, so an unrepresentable policy cannot exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClassLevels {
    default: u8,
    per_class: [Option<u8>; 7],
}
impl ClassLevels {
    pub(crate) fn uniform(level: u8) -> Result<Self> {
        check_level(level)?;
        Ok(Self {
            default: level,
            per_class: [None; 7],
        })
    }
    pub(crate) fn with(mut self, class: TensorClass, level: u8) -> Result<Self> {
        check_level(level)?;
        self.per_class[class.index()] = Some(level);
        Ok(self)
    }
    pub(crate) fn level_for(&self, class: TensorClass) -> u8 {
        self.per_class[class.index()].unwrap_or(self.default)
    }
}
fn check_level(level: u8) -> Result<()> {
    if (MIN_LEVEL..=MAX_LEVEL).contains(&u32::from(level)) {
        Ok(())
    } else {
        Err(KarLevelsError::Policy("KAR policy level must be 2..=5"))
    }
}

/// Levels for tensors served from the base archive and from the overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelPolicy {
    pub base: ClassLevels,
    pub overlay: ClassLevels,
}

// ----------------------------------------------------------------- archives

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ArchiveSlot {
    Base,
    Overlay,
}

/// NESTED records of one archive the loader has already verified.
pub(crate) struct ArchiveView {
    sha256: [u8; 32],
    archive_bytes: u64,
    records: BTreeMap<String, KarNestedRecord>,
}
impl ArchiveView {
    /// `records` must come from an archive whose payload CRCs and full SHA-256
    /// were verified by the caller; this only re-validates record layouts.
    pub(crate) fn from_records(
        sha256: [u8; 32],
        archive_bytes: u64,
        records: Vec<KarNestedRecord>,
    ) -> Result<Self> {
        let mut map = BTreeMap::new();
        for record in records {
            let section_end = record
                .section_offset
                .checked_add(record.section_bytes)
                .ok_or(KarLevelsError::Overlay("KAR section overflows"))?;
            if record.validate().is_err() || section_end > archive_bytes {
                return Err(KarLevelsError::Overlay(
                    "KAR record layout is invalid or outside its archive",
                ));
            }
            if map.insert(record.name.clone(), record).is_some() {
                return Err(KarLevelsError::Overlay("duplicate KAR record name"));
            }
        }
        Ok(Self {
            sha256,
            archive_bytes,
            records: map,
        })
    }
    pub(crate) fn from_inspection(
        inspection: &KarInspection,
        sha256: [u8; 32],
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let records = inspection.nested_records()?;
        Ok(Self::from_records(
            sha256,
            inspection.summary().archive_bytes,
            records,
        )?)
    }
    pub(crate) fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }
}

// ----------------------------------------------------------------- selector

pub(crate) struct KarLevelSelector {
    base: ArchiveView,
    overlay: Option<ArchiveView>,
    policy: LevelPolicy,
}

impl KarLevelSelector {
    /// Overlay records must replace same-named base records with identical
    /// shape; anything else is a mapping the resolver should have rejected.
    pub(crate) fn new(
        base: ArchiveView,
        overlay: Option<ArchiveView>,
        policy: LevelPolicy,
    ) -> Result<Self> {
        if let Some(overlay) = &overlay {
            if overlay.sha256 == base.sha256 {
                return Err(KarLevelsError::Overlay(
                    "overlay archive is the base archive",
                ));
            }
            for (name, replacement) in &overlay.records {
                let Some(original) = base.records.get(name) else {
                    return Err(KarLevelsError::Overlay(
                        "overlay record has no base record to replace",
                    ));
                };
                if original.dimensions != replacement.dimensions
                    || original.n_elements != replacement.n_elements
                {
                    return Err(KarLevelsError::Overlay(
                        "overlay record shape differs from its base record",
                    ));
                }
            }
        }
        Ok(Self {
            base,
            overlay,
            policy,
        })
    }

    /// Which archive serves `name` and at which level, per class policy.
    pub(crate) fn resolve(&self, name: &str) -> Result<Selection<'_>> {
        let class = TensorClass::classify(name);
        let (slot, record, level) = match self.overlay.as_ref().and_then(|o| o.records.get(name)) {
            Some(record) => (
                ArchiveSlot::Overlay,
                record,
                self.policy.overlay.level_for(class),
            ),
            None => {
                let record = self
                    .base
                    .records
                    .get(name)
                    .ok_or_else(|| KarLevelsError::UnknownTensor(name.to_owned()))?;
                (ArchiveSlot::Base, record, self.policy.base.level_for(class))
            }
        };
        Ok(Selection {
            class,
            slot,
            level,
            record,
        })
    }

    pub(crate) fn archive(&self, slot: ArchiveSlot) -> Option<&ArchiveView> {
        match slot {
            ArchiveSlot::Base => Some(&self.base),
            ArchiveSlot::Overlay => self.overlay.as_ref(),
        }
    }

    /// Compressed bytes if every named tensor stayed resident at its selected
    /// level (the libkar `kar_reserve` prefix), checked against a budget.
    pub(crate) fn resident_bytes<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
        budget: u64,
    ) -> Result<u64> {
        let mut total = 0u64;
        for name in names {
            total = total
                .checked_add(self.resolve(name)?.resident_prefix_bytes()?)
                .ok_or(KarLevelsError::Budget {
                    needed: u64::MAX,
                    available: budget,
                })?;
        }
        if total > budget {
            return Err(KarLevelsError::Budget {
                needed: total,
                available: budget,
            });
        }
        Ok(total)
    }
}

/// One resolved tensor: archive, level and record. Cheap to copy around.
#[derive(Clone, Copy)]
pub(crate) struct Selection<'a> {
    pub class: TensorClass,
    pub slot: ArchiveSlot,
    pub level: u8,
    pub record: &'a KarNestedRecord,
}

impl Selection<'_> {
    fn window_error(&self, reason: KernelModelError) -> KarLevelsError {
        KarLevelsError::Window {
            tensor: self.record.name.clone(),
            reason,
        }
    }

    /// Bytes the whole level-`level` prefix of this record occupies when kept
    /// resident compressed (section start through the last used plane).
    pub(crate) fn resident_prefix_bytes(&self) -> Result<u64> {
        let r = self.record;
        if !(r.planes_min..=r.planes_max).contains(&self.level) {
            return Err(self.window_error(KernelModelError::Rejected(
                "KAR level is outside the record's certified dial",
            )));
        }
        r.planes_offset
            .checked_sub(r.section_offset)
            .and_then(|prefix| {
                prefix.checked_add(u64::from(self.level) * u64::from(r.plane_stride_bytes))
            })
            .filter(|bytes| *bytes <= r.section_bytes)
            .ok_or(KarLevelsError::Overlay("invalid KAR resident prefix size"))
    }

    /// Bounded flat element window `[start, start + count)`.
    pub(crate) fn window(&self, start: u64, count: u64) -> Result<GpuWindow> {
        let plan = model::plan_window(self.record, self.level, start, count)
            .map_err(|reason| self.window_error(reason))?;
        GpuWindow::new(self.slot, &self.record.name, plan)
    }

    /// `rows` complete rows from `first_row`, ready for the F32 multiply.
    pub(crate) fn rows(&self, first_row: u64, rows: u64, tokens: u32) -> Result<GpuRows> {
        let plan = model::plan_rows(self.record, self.level, first_row, rows)
            .map_err(|reason| self.window_error(reason))?;
        GpuRows::new(self.slot, &self.record.name, plan, tokens)
    }

    /// One expert matrix of a `[cols, rows, experts]` record.
    pub(crate) fn expert(&self, expert: u64, tokens: u32) -> Result<GpuRows> {
        let (first, rows) =
            model::expert_rows(self.record, expert).map_err(|reason| self.window_error(reason))?;
        self.rows(first, rows, tokens)
    }
}

// ---------------------------------------------------------------- GPU plans

fn align(bytes: u64) -> u64 {
    bytes.div_ceil(SCRATCH_ALIGN) * SCRATCH_ALIGN
}

/// Everything needed to stage and launch one decode window.
#[derive(Clone, Debug)]
pub(crate) struct GpuWindow {
    pub slot: ArchiveSlot,
    pub plan: WindowPlan,
    pub geometry: DecodeGeometry,
}
impl GpuWindow {
    fn new(slot: ArchiveSlot, name: &str, plan: WindowPlan) -> Result<Self> {
        // The driver derives the same layout independently; any disagreement
        // is a planner/driver drift and must never reach a launch.
        let geometry = DecodeGeometry::for_window(
            u32::from(plan.level),
            plan.group,
            plan.start,
            u64::from(plan.count),
        )
        .map_err(|_| KarLevelsError::GeometryMismatch(name.to_owned()))?;
        if !geometry_matches(&geometry, &plan) || geometry.validate().is_err() {
            return Err(KarLevelsError::GeometryMismatch(name.to_owned()));
        }
        Ok(Self {
            slot,
            plan,
            geometry,
        })
    }
    /// Archive bytes the stager copies into the packet (no padding).
    pub(crate) fn staged_source_bytes(&self) -> u64 {
        self.plan.staged_source_bytes()
    }
    /// Device scratch for decode only: packet + F32 output + status word.
    pub(crate) fn scratch(&self) -> ScratchBytes {
        ScratchBytes::of(&[
            u64::from(self.geometry.packet_bytes),
            u64::from(self.geometry.count) * 4,
            STATUS_BYTES as u64,
        ])
    }
}

/// A whole-row window plus the multiply geometry and its extra buffers.
#[derive(Clone, Debug)]
pub(crate) struct GpuRows {
    pub window: GpuWindow,
    pub multiply: MultiplyGeometry,
}
impl GpuRows {
    fn new(slot: ArchiveSlot, name: &str, plan: RowPlan, tokens: u32) -> Result<Self> {
        let multiply = MultiplyGeometry {
            columns: plan.columns,
            rows: plan.rows,
            tokens,
        };
        multiply.validate().map_err(|_| {
            KarLevelsError::Policy("KAR multiply shape is outside the bounded geometry")
        })?;
        Ok(Self {
            window: GpuWindow::new(slot, name, plan.window)?,
            multiply,
        })
    }
    /// packet + decoded F32 weights + input + output + status, each aligned.
    pub(crate) fn scratch(&self) -> ScratchBytes {
        ScratchBytes::of(&[
            u64::from(self.window.geometry.packet_bytes),
            self.multiply.weights_len() as u64,
            self.multiply.input_len() as u64,
            self.multiply.output_len() as u64,
            STATUS_BYTES as u64,
        ])
    }
}

fn geometry_matches(g: &DecodeGeometry, plan: &WindowPlan) -> bool {
    let p = &plan.params;
    g.level == p.level
        && g.group == p.group
        && g.count == p.count
        && g.head32 == p.head32
        && g.head_group == p.head_group
        && g.scales_offset == p.scales_offset
        && g.planes_offset == p.planes_offset
        && g.plane_stride_words == p.plane_stride_words
        && g.window_words == p.window_words
        && g.window_groups == p.window_groups
        && g.packet_bytes == p.packet_bytes
}

// ------------------------------------------------------------------- budget

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScratchBytes {
    /// Sum of the raw buffer sizes.
    pub raw: u64,
    /// Sum with each buffer rounded up to `SCRATCH_ALIGN`.
    pub aligned: u64,
}
impl ScratchBytes {
    fn of(buffers: &[u64]) -> Self {
        Self {
            raw: buffers.iter().sum(),
            aligned: buffers.iter().map(|b| align(*b)).sum(),
        }
    }
}

/// Simple additive scratch ledger. Reuse across sequential windows is modeled
/// by `peak`, concurrent use by reserving each window.
#[derive(Debug)]
pub(crate) struct ScratchBudget {
    limit: u64,
    reserved: u64,
}
impl ScratchBudget {
    pub(crate) fn new(limit: u64) -> Self {
        Self { limit, reserved: 0 }
    }
    pub(crate) fn remaining(&self) -> u64 {
        self.limit - self.reserved
    }
    pub(crate) fn reserve(&mut self, scratch: ScratchBytes) -> Result<()> {
        let available = self.remaining();
        if scratch.aligned > available {
            return Err(KarLevelsError::Budget {
                needed: scratch.aligned,
                available,
            });
        }
        self.reserved += scratch.aligned;
        Ok(())
    }
    pub(crate) fn release(&mut self, scratch: ScratchBytes) {
        self.reserved = self.reserved.saturating_sub(scratch.aligned);
    }
    /// Largest single-window requirement when one scratch set is reused.
    pub(crate) fn peak(scratch: impl IntoIterator<Item = ScratchBytes>) -> u64 {
        scratch.into_iter().map(|s| s.aligned).max().unwrap_or(0)
    }
}

#[cfg(test)]
#[path = "../../tests/kar_levels/mod.rs"]
mod tests;
