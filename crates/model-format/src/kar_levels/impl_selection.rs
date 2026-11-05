//! Moved out of the parent module by STRA-338: impl Selection, fn align, impl GpuWindow, impl RowShape, impl GpuRows, impl ScratchBytes ....

#[allow(unused_imports)]
use super::*;


impl Selection<'_> {
    pub(super) fn window_error(&self, reason: KernelModelError) -> KarLevelsError {
        KarLevelsError::Window {
            tensor: self.record.name.clone(),
            reason,
        }
    }

    /// Bytes the whole level-`level` prefix of this record occupies when kept
    /// resident compressed (section start through the last used plane).
    pub fn resident_prefix_bytes(&self) -> Result<u64> {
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
    pub fn window(&self, start: u64, count: u64) -> Result<GpuWindow> {
        let plan = model::plan_window(self.record, self.level, start, count)
            .map_err(|reason| self.window_error(reason))?;
        Ok(GpuWindow::new(self.slot, plan))
    }

    /// `rows` complete rows from `first_row`, ready for the F32 multiply.
    pub fn rows(&self, first_row: u64, rows: u64, tokens: u32) -> Result<GpuRows> {
        let plan = model::plan_rows(self.record, self.level, first_row, rows)
            .map_err(|reason| self.window_error(reason))?;
        GpuRows::new(self.slot, plan, tokens)
    }

    /// One expert matrix of a `[cols, rows, experts]` record.
    pub fn expert(&self, expert: u64, tokens: u32) -> Result<GpuRows> {
        let (first, rows) =
            model::expert_rows(self.record, expert).map_err(|reason| self.window_error(reason))?;
        self.rows(first, rows, tokens)
    }
}

// ---------------------------------------------------------------- GPU plans

pub(super) fn align(bytes: u64) -> u64 {
    bytes.div_ceil(SCRATCH_ALIGN) * SCRATCH_ALIGN
}
impl GpuWindow {
    pub(super) fn new(slot: ArchiveSlot, plan: WindowPlan) -> Self {
        Self { slot, plan }
    }
    /// Archive bytes the stager copies into the packet (no padding).
    pub fn staged_source_bytes(&self) -> u64 {
        self.plan.staged_source_bytes()
    }
    /// Device scratch for decode only: packet + F32 output + status word.
    pub fn scratch(&self) -> ScratchBytes {
        ScratchBytes::of(&[
            u64::from(self.plan.params.packet_bytes),
            u64::from(self.plan.params.count) * 4,
            STATUS_BYTES,
        ])
    }
}
impl RowShape {
    pub fn weights_bytes(&self) -> u64 {
        u64::from(self.columns) * u64::from(self.rows) * 4
    }
    pub fn input_bytes(&self) -> u64 {
        u64::from(self.columns) * u64::from(self.tokens) * 4
    }
    pub fn output_bytes(&self) -> u64 {
        u64::from(self.rows) * u64::from(self.tokens) * 4
    }
}
impl GpuRows {
    pub(super) fn new(slot: ArchiveSlot, plan: RowPlan, tokens: u32) -> Result<Self> {
        if tokens == 0 || tokens > MAX_TOKENS {
            return Err(KarLevelsError::Policy("KAR multiply tokens must be 1..=8"));
        }
        Ok(Self {
            window: GpuWindow::new(slot, plan.window),
            shape: RowShape {
                columns: plan.columns,
                rows: plan.rows,
                tokens,
            },
        })
    }
    /// packet + decoded F32 weights + input + output + status, each aligned.
    pub fn scratch(&self) -> ScratchBytes {
        ScratchBytes::of(&[
            u64::from(self.window.plan.params.packet_bytes),
            self.shape.weights_bytes(),
            self.shape.input_bytes(),
            self.shape.output_bytes(),
            STATUS_BYTES,
        ])
    }
}
impl ScratchBytes {
    pub fn of(buffers: &[u64]) -> Self {
        Self {
            raw: buffers.iter().sum(),
            aligned: buffers.iter().map(|b| align(*b)).sum(),
        }
    }
}
impl ScratchBudget {
    pub fn new(limit: u64) -> Self {
        Self { limit, reserved: 0 }
    }
    pub fn remaining(&self) -> u64 {
        self.limit - self.reserved
    }
    pub fn reserve(&mut self, scratch: ScratchBytes) -> Result<()> {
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
    pub fn release(&mut self, scratch: ScratchBytes) {
        self.reserved = self.reserved.saturating_sub(scratch.aligned);
    }
    /// Largest single-window requirement when one scratch set is reused.
    pub fn peak(scratch: impl IntoIterator<Item = ScratchBytes>) -> u64 {
        scratch.into_iter().map(|s| s.aligned).max().unwrap_or(0)
    }
}

/// GGUF-style tensor name of one routed-expert bank (`role` 0 gate, 1 up, 2 down).
pub fn expert_tensor_name(layer: u32, role: usize) -> String {
    format!("blk.{layer}.{}.weight", EXPERT_ROLES[role])
}

impl KarLevelSelector {
    /// Every layer x gate/up/down bank exists with exactly `[hidden, ff,
    /// experts]` (down: `[ff, hidden, experts]`) and the first and last expert
    /// are plannable at the selected level. Called at load, never lazily.
    pub fn validate_expert_map(
        &self,
        layers: u32,
        experts: u32,
        hidden: u64,
        ff: u64,
    ) -> Result<()> {
        for layer in 0..layers {
            for role in 0..3 {
                let selection = self.resolve(&expert_tensor_name(layer, role))?;
                let want = if role == 2 {
                    [ff, hidden, u64::from(experts)]
                } else {
                    [hidden, ff, u64::from(experts)]
                };
                if selection.record.dimensions != want {
                    return Err(KarLevelsError::Layout("KAR expert tensor shape differs"));
                }
                for expert in [0, u64::from(experts) - 1] {
                    selection.expert(expert, 1)?;
                }
            }
        }
        Ok(())
    }

    /// Plan the three matrices of one routed expert at their policy levels.
    pub fn plan_expert(&self, layer: u32, expert: u32) -> Result<[GpuRows; 3]> {
        let plan = |role| -> Result<GpuRows> {
            self.resolve(&expert_tensor_name(layer, role))?
                .expert(u64::from(expert), 1)
        };
        Ok([plan(0)?, plan(1)?, plan(2)?])
    }
}
#[cfg(any(unix, windows))]
impl RangeSource for KarInspection {
    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> std::result::Result<(), KarError> {
        KarInspection::read_exact_at(self, offset, out)
    }
}
impl RangeSource for [u8] {
    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> std::result::Result<(), KarError> {
        let end = offset
            .checked_add(out.len() as u64)
            .filter(|end| *end <= self.len() as u64)
            .ok_or(KarError::Range("image read exceeds the archive"))?;
        out.copy_from_slice(&self[offset as usize..end as usize]);
        Ok(())
    }
}

/// Copy exactly the planned archive ranges into a zeroed packet.
pub fn stage_window<S: RangeSource + ?Sized>(source: &S, plan: &WindowPlan) -> Result<Vec<u8>> {
    let len = plan.packet_bytes() as usize;
    let mut packet = Vec::new();
    packet
        .try_reserve_exact(len)
        .map_err(|_| KarLevelsError::HostAllocation)?;
    packet.resize(len, 0);
    for range in plan.ranges() {
        let (at, size) = (range.packet_offset as usize, range.len as usize);
        let slot = packet.get_mut(at..at + size).ok_or(KarLevelsError::Layout(
            "KAR packet range escapes its packet",
        ))?;
        source
            .read_exact_at(range.archive_offset, slot)
            .map_err(|_| KarLevelsError::Read)?;
    }
    Ok(packet)
}
