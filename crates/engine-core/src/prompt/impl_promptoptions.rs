//! Moved out of the parent module by STRA-338: impl PromptOptions, fn request_capacity, fn choose_auto_capacity, impl PromptPlan, impl Iterator_for_PromptPlan, fn drive.

#[allow(unused_imports)]
use super::*;

impl PromptOptions {
    pub const fn original_mode17(context_tokens: usize) -> Self {
        Self {
            context_tokens,
            prompt_cache: true,
            turn_token: Some(248045),
            root_min: 2048,
            short_read: 64,
            force_batched: false,
            verify_width: 4,
            auto_max: 8192,
            grid: 0,
        }
    }
}

/// Pure requested capacity. This is not physical/cache admission.
pub fn request_capacity(tokens: usize, configured: usize) -> Result<usize> {
    if tokens == 0 || configured == 0 {
        return Ok(0);
    }
    let rounded = match tokens.checked_add(255) {
        Some(value) => (value / 256).checked_mul(256).ok_or(PlanError::Overflow)?,
        // Exact Original overflow fallback: leave tokens unrounded.
        None => tokens,
    };
    Ok(rounded.min(configured))
}

/// Original auto ladder and actual cache-slot loan test. The callback must
/// inspect the real cache; a returned number does not mint device storage.
pub fn choose_auto_capacity(
    context_tokens: usize,
    auto_max: usize,
    cache_slots: usize,
    lend_percent: usize,
    mut actual_lend_slots: impl FnMut(usize) -> Result<usize>,
) -> Result<Option<usize>> {
    if ![8192, 16384, 32768].contains(&auto_max) || lend_percent > 100 {
        return Err(PlanError::InvalidInput);
    }
    for candidate in [32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256] {
        if candidate > 8192 && (candidate > auto_max || candidate > context_tokens) {
            continue;
        }
        let slots = actual_lend_slots(candidate)?;
        let retained = slots.checked_add(128).ok_or(PlanError::Overflow)?;
        let used = slots.checked_mul(100).ok_or(PlanError::Overflow)?;
        let allowance = lend_percent.checked_mul(cache_slots).ok_or(PlanError::Overflow)?;
        if retained <= cache_slots && used <= allowance {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}
impl<'a> PromptPlan<'a> {
    /// [`PromptPlan::new`] for a context that must also fit the serving context's `serving_cells` (the runtime passes
    /// the driver's cell count; the pure crate does not read the driver).
    pub fn new_in_context(
        serving_cells: u64,
        prompt: &'a [u32],
        resume: usize,
        reread_to: Option<usize>,
        embedding_rows: Option<&'a [bool]>,
        options: PromptOptions,
        admitted_capacity: usize,
    ) -> Result<Self> {
        if options.context_tokens as u64 > serving_cells {
            return Err(PlanError::InvalidInput);
        }
        Self::new(prompt, resume, reread_to, embedding_rows, options, admitted_capacity)
    }
    /// `resume` and `reread_to` are scheduler operands, not certificates.
    /// Existing real session/draft restore must authenticate them first.
    pub fn new(
        prompt: &'a [u32],
        resume: usize,
        reread_to: Option<usize>,
        embedding_rows: Option<&'a [bool]>,
        options: PromptOptions,
        admitted_capacity: usize,
    ) -> Result<Self> {
        if prompt.is_empty()
            || prompt.len() > options.context_tokens
            || resume >= prompt.len()
            || prompt.iter().any(|id| *id >= 248320)
            || ![8192, 16384, 32768].contains(&options.auto_max)
            || ![256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 32768].contains(&admitted_capacity)
            || admitted_capacity > options.auto_max
            || !(1..=4).contains(&options.verify_width)
            || embedding_rows.is_some_and(|rows| rows.len() != prompt.len())
            || reread_to.is_some_and(|end| end == 0 || end > resume)
            || (options.grid != 0 && (options.grid % 256 != 0 || options.grid > admitted_capacity))
        {
            return Err(PlanError::InvalidInput);
        }
        let last = prompt.len() - 1;
        let read_from = if reread_to.is_some() { 0 } else { resume };
        let turn = if options.prompt_cache {
            options.turn_token.and_then(|id| (resume + 1..prompt.len()).rev().find(|index| prompt[*index] == id))
        } else {
            None
        };
        let root = if options.prompt_cache && options.root_min > 0 && read_from == 0 {
            options.turn_token.and_then(|id| {
                // FIRST boundary only; a later boundary cannot substitute for
                // an undersized original system root.
                (1..turn.unwrap_or(0)).find(|index| prompt[*index] == id).filter(|index| *index >= options.root_min)
            })
        } else {
            None
        };
        Ok(Self {
            prompt,
            embedding_rows,
            options,
            admitted_capacity,
            boundaries: [reread_to.unwrap_or(0), root.unwrap_or(0), turn.unwrap_or(0), last],
            turn,
            root,
            segment: 0,
            position: read_from,
            end: read_from,
            path: None,
            seed_done: false,
        })
    }
    pub fn prompt(&self) -> &'a [u32] {
        self.prompt
    }
    pub(super) fn next_segment(&mut self) {
        while self.segment < self.boundaries.len() {
            let end = self.boundaries[self.segment];
            self.segment += 1;
            if end <= self.position {
                continue;
            }
            let len = end - self.position;
            let has_picture =
                self.embedding_rows.is_some_and(|rows| rows[self.position..end].iter().any(|present| *present));
            let windows = !self.options.force_batched && len <= self.options.short_read && !has_picture;
            self.end = end;
            self.path = Some(if windows {
                PromptPath::Verify
            } else {
                // Input bounds make request_capacity overflow impossible here.
                PromptPath::Batched {
                    capacity: request_capacity(len, self.admitted_capacity).expect("bounded admitted prompt capacity"),
                }
            });
            return;
        }
        self.path = None;
    }
}
impl Iterator for PromptPlan<'_> {
    type Item = PromptAction;
    fn next(&mut self) -> Option<Self::Item> {
        if self.position == self.end {
            self.next_segment();
        }
        if let Some(path) = self.path {
            let width = match path {
                PromptPath::Batched { capacity } => capacity,
                PromptPath::Verify => self.options.verify_width,
                PromptPath::FinalSeed => unreachable!("seed is outside conditioning segments"),
            };
            let mut count = width.min(self.end - self.position);
            if self.options.grid != 0 && matches!(path, PromptPath::Batched { .. }) {
                count = count.min(self.options.grid - self.position % self.options.grid);
            }
            let first = self.position;
            self.position += count;
            return Some(PromptAction {
                first,
                count,
                path,
                checkpoint_after: self.position == self.end
                    && (Some(self.end) == self.turn || Some(self.end) == self.root),
            });
        }
        if self.seed_done {
            return None;
        }
        self.seed_done = true;
        Some(PromptAction {
            first: self.prompt.len() - 1,
            count: 1,
            path: PromptPath::FinalSeed,
            checkpoint_after: false,
        })
    }
}
/// The prompt scheduler caller: walks a plan to its end, checking the contract the Original relies on between
/// `generate.cpp` and `Prefill::run` (contiguous positions, `count <= capacity`, one final seed, checkpoints only on
/// segment ends) and delegating every action to the runner. Stops at the first runner error.
pub fn drive<R: PromptRunner>(
    plan: PromptPlan<'_>,
    admitted_capacity: usize,
    runner: &mut R,
) -> core::result::Result<DriveSummary, DriveError<R::Error>> {
    let mut summary = DriveSummary::default();
    let mut cursor: Option<usize> = None;
    for action in plan {
        if runner.cancelled() {
            return Err(DriveError::Cancelled { at: action.first });
        }
        if action.count == 0 || action.first.checked_add(action.count).is_none() {
            return Err(DriveError::Contract("empty or overflowing action"));
        }
        if cursor.is_some_and(|expected| expected != action.first) {
            return Err(DriveError::Contract("plan positions are not contiguous"));
        }
        if cursor.is_none() {
            summary.first = action.first;
        }
        let end = action.first + action.count;
        match action.path {
            PromptPath::Batched { capacity } => {
                if action.count > capacity || capacity > admitted_capacity {
                    return Err(DriveError::Contract("batched chunk exceeds the admitted capacity"));
                }
                runner.batched(&action).map_err(DriveError::Runner)?;
                summary.batched_chunks += 1;
                summary.batched_rows += action.count;
            }
            PromptPath::Verify => {
                runner.verify_window(&action).map_err(DriveError::Runner)?;
                summary.verify_windows += 1;
                summary.verify_rows += action.count;
            }
            PromptPath::FinalSeed => {
                if summary.final_seed || action.count != 1 {
                    return Err(DriveError::Contract("the final seed is one row, once"));
                }
                runner.final_seed(&action).map_err(DriveError::Runner)?;
                summary.final_seed = true;
            }
        }
        if action.checkpoint_after {
            if matches!(action.path, PromptPath::FinalSeed) {
                return Err(DriveError::Contract("checkpoint after the final seed"));
            }
            runner.checkpoint(end).map_err(DriveError::Runner)?;
            summary.checkpoints += 1;
        }
        cursor = Some(end);
        summary.end = end;
    }
    if !summary.final_seed {
        return Err(DriveError::Contract("the plan never reached the final seed"));
    }
    Ok(summary)
}
