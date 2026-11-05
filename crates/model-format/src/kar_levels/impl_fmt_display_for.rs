//! Moved out of the parent module by STRA-338: impl fmt_Display_for, impl std_error_Error, impl TensorClass, impl ClassLevels, fn check_level, impl ArchiveView ....

#[allow(unused_imports)]
use super::*;

impl fmt::Display for KarLevelsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Policy(reason) | Self::Overlay(reason) => f.write_str(reason),
            Self::UnknownTensor(name) => write!(f, "KAR tensor {name} is not a NESTED record"),
            Self::Window { tensor, reason } => write!(f, "{tensor}: {reason}"),
            Self::Read => f.write_str("KAR archive range read failed"),
            Self::HostAllocation => f.write_str("KAR host packet allocation failed"),
            Self::Layout(reason) => f.write_str(reason),
            Self::NonFinite => f.write_str("KAR expert computation produced a non-finite value"),
            Self::Budget { needed, available } => write!(
                f,
                "KAR scratch needs {needed} bytes but only {available} remain"
            ),
        }
    }
}
impl std::error::Error for KarLevelsError {}
impl TensorClass {
    pub const ALL: [TensorClass; 7] = [
        Self::RoutedExpert,
        Self::SharedExpert,
        Self::DenseFfn,
        Self::Attention,
        Self::Embedding,
        Self::Output,
        Self::Other,
    ];
    pub fn classify(name: &str) -> Self {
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
    pub(super) fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|c| *c == self)
            .expect("class is in ALL")
    }
}
impl ClassLevels {
    pub fn uniform(level: u8) -> Result<Self> {
        check_level(level)?;
        Ok(Self {
            default: level,
            per_class: [None; 7],
        })
    }
    pub fn with(mut self, class: TensorClass, level: u8) -> Result<Self> {
        check_level(level)?;
        self.per_class[class.index()] = Some(level);
        Ok(self)
    }
    pub fn level_for(&self, class: TensorClass) -> u8 {
        self.per_class[class.index()].unwrap_or(self.default)
    }
}
pub(super) fn check_level(level: u8) -> Result<()> {
    if (MIN_LEVEL..=MAX_LEVEL).contains(&level) {
        Ok(())
    } else {
        Err(KarLevelsError::Policy("KAR policy level must be 2..=5"))
    }
}
impl ArchiveView {
    /// `records` must come from an archive whose payload CRCs and full SHA-256
    /// were verified by the caller; this only re-validates record layouts.
    pub fn from_records(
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
    pub fn from_inspection(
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
    pub fn records(&self) -> impl Iterator<Item = &KarNestedRecord> {
        self.records.values()
    }
    pub fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }
    pub fn archive_bytes(&self) -> u64 {
        self.archive_bytes
    }
}

impl KarLevelSelector {
    /// Overlay records must replace same-named base records with identical
    /// shape; anything else is a mapping the resolver should have rejected.
    pub fn new(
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
    pub fn resolve(&self, name: &str) -> Result<Selection<'_>> {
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

    pub fn archive(&self, slot: ArchiveSlot) -> Option<&ArchiveView> {
        match slot {
            ArchiveSlot::Base => Some(&self.base),
            ArchiveSlot::Overlay => self.overlay.as_ref(),
        }
    }

    /// Compressed bytes if every named tensor stayed resident at its selected
    /// level (the libkar `kar_reserve` prefix), checked against a budget.
    pub fn resident_bytes<'a>(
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
