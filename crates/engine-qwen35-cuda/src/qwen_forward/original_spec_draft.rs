//! Original MtpDrafter::capture_round/draft scheduling. No target residual is invented here.
use super::contract::{Error, Result};
use super::original_spec_policy::MAX_T;
use super::token_memo::PrefixMemo;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftPick {
    pub(crate) token: i32,
    pub(crate) probability: f32,
}
#[derive(Clone, Copy)]
pub(crate) struct DraftBatch {
    ids: [i32; MAX_T],
    probabilities: [f32; MAX_T],
    n: usize,
}
impl DraftBatch {
    pub(crate) fn empty() -> Self {
        Self { ids: [0; MAX_T], probabilities: [0.0; MAX_T], n: 0 }
    }
    pub(crate) fn ids(&self) -> &[i32] {
        &self.ids
    }
    pub(crate) fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }
    pub(crate) fn produced(&self) -> usize {
        self.n
    }
    fn push(&mut self, p: DraftPick, vocabulary: u32) -> Result<()> {
        if p.token < 0 || p.token as u32 >= vocabulary {
            return Err(Error::InvalidToken);
        }
        if !p.probability.is_finite() || !(0.0..=1.0).contains(&p.probability) {
            return Err(Error::NonFinite);
        }
        if self.n == MAX_T {
            return Err(Error::InvalidDimension);
        }
        self.ids[self.n] = p.token;
        self.probabilities[self.n] = p.probability;
        self.n += 1;
        Ok(())
    }
}

/// The verified window row a draft is seeded from: the row, its cell `p + row` and the target output at that cell.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TargetSeedRow {
    pub(crate) row: usize,
    pub(crate) cell: i64,
    pub(crate) token: i32,
}

/// Implemented only by Root's actual draft/cache/verification owner adapter.
/// `Verified` retains ALL T real target residual rows and their actual target
/// predictions. Neither an ID list nor this trait is a finite/origin certificate.
/// Each operation validates actual binding, row/context/epoch and retains its
/// real inputs until launch/event drain; no future TargetStepOrigin is minted.
pub(crate) trait OriginalDraftEngine<Verified> {
    /// Same-stream all-T K/V-only catch-up, paired with verified target outputs,
    /// INCLUDING rejected suffix rows. These cells are provisional overwrite,
    /// never published as the committed target/draft checkpoint prefix.
    fn replay_target_kv(&mut self, verified: &Verified, p: i64, outputs: &[i32]) -> Result<()>;
    /// Select the real residual row a and target output a at cell p+a, run full
    /// draft layer, overwrite that KV cell identically, retain resulting R/token.
    fn full_target_seed(&mut self, verified: &Verified, seed: TargetSeedRow, coupled: bool) -> Result<DraftPick>;
    /// Consume the previous ACTUAL draft R/token held by this adapter. Cell is
    /// p+a+j; sampler counter is cell+1, not the current target window row.
    fn full_chain_step(&mut self, cell: i64, j: usize, previous_token: i32, coupled: bool) -> Result<DraftPick>;
    /// Stage exact request sampling params/history; no-op for uncoupled mode.
    fn stage_coupled_history(&mut self, consumed: &[i32], next: i32) -> Result<()>;
    /// All actual commands/events/ABI/registered resources must be drained even
    /// after callback failure. Transport uncertainty fences real owner/Context.
    fn drain_draft(&mut self) -> Result<()>;
    /// Adaptive speculative window: the chain length cap and the confidence floor of the NEXT draft stage (before
    /// `full_target_seed`). Engines with a fixed chain keep the default (nothing to apply).
    fn set_draft_plan(&mut self, _max_drafts: usize, _min_p: f32) -> Result<()> {
        Ok(())
    }
}

/// The verified target window a draft is seeded from: the first cell, the accepted row, the target outputs, the
/// controller's consumed tokens and the part of them already range-checked.
pub(crate) struct VerifiedWindow<'a> {
    pub(crate) first_cell: i64,
    pub(crate) accepted: usize,
    pub(crate) outputs: &'a [i32],
    pub(crate) consumed: &'a [i32],
    pub(crate) vetted: &'a mut PrefixMemo,
}

/// How a draft samples: the confidence floor that cuts the chain, and whether sampling is coupled to the history.
#[derive(Clone, Copy)]
pub(crate) struct DraftSampling {
    pub(crate) min_p: f32,
    pub(crate) coupled: bool,
}

/// The part of a verified window the seed and chain read: the first cell, the accepted row, the target outputs and
/// the consumed tokens.
#[derive(Clone, Copy)]
struct SeedWindow<'a> {
    first_cell: i64,
    accepted: usize,
    outputs: &'a [i32],
    consumed: &'a [i32],
}

pub(crate) struct DraftPreparation {
    max_t: usize,
    max_drafts: usize,
    vocabulary: u32,
}
impl DraftPreparation {
    pub(crate) fn new(max_t: usize, max_drafts: usize, vocabulary: u32) -> Result<Self> {
        if !(1..=MAX_T).contains(&max_t) || max_drafts > max_t - 1 || vocabulary == 0 || vocabulary > 262144 {
            return Err(Error::InvalidDimension);
        }
        Ok(Self { max_t, max_drafts, vocabulary })
    }
    /// Target receipts stay borrowed until catch-up, selection, chain and drain
    /// complete. Ordinary confidence truncation leaves the rest of IDs/probs 0.
    pub(crate) fn after_verified<V, E: OriginalDraftEngine<V>>(
        &self,
        engine: &mut E,
        verified: &V,
        window: VerifiedWindow<'_>,
        sampling: DraftSampling,
    ) -> Result<DraftBatch> {
        let VerifiedWindow { first_cell: p, accepted: a, outputs, consumed, vetted } = window;
        self.check_verified(p, a, outputs, consumed, vetted, sampling.min_p)?;
        let window = SeedWindow { first_cell: p, accepted: a, outputs, consumed };
        let result = self.seed_and_chain(engine, verified, window, sampling);
        let drain = engine.drain_draft();
        // Preserves stage primary; adapter must retain/poison uncertainty even
        // when an earlier finite/admission error is returned to the caller.
        drain_after(result, drain)
    }
    fn check_verified(
        &self,
        p: i64,
        a: usize,
        outputs: &[i32],
        consumed: &[i32],
        vetted: &mut PrefixMemo,
        min_p: f32,
    ) -> Result<()> {
        if outputs.is_empty()
            || outputs.len() > self.max_t
            || a >= outputs.len()
            || p < 0
            || p.checked_add(outputs.len() as i64)
                .is_none_or(|end| end > (crate::qwen_forward::contract::serving_cells() as i64))
            || !min_p.is_finite()
        {
            return Err(Error::InvalidDimension);
        }
        // `consumed` only grows within a request: `vetted` remembers the part already range-checked (`token_memo`)
        if outputs.iter().any(|&v| v < 0 || v as u32 >= self.vocabulary)
            || !vetted.in_range(consumed, self.vocabulary as i32)
        {
            return Err(Error::InvalidToken);
        }
        Ok(())
    }
    fn seed_and_chain<V, E: OriginalDraftEngine<V>>(
        &self,
        engine: &mut E,
        verified: &V,
        window: SeedWindow<'_>,
        sampling: DraftSampling,
    ) -> Result<DraftBatch> {
        let SeedWindow { first_cell: p, accepted: a, outputs, consumed } = window;
        let DraftSampling { min_p, coupled } = sampling;
        if coupled {
            engine.stage_coupled_history(consumed, outputs[a])?;
        }
        engine.replay_target_kv(verified, p, outputs)?;
        let cell = p.checked_add(a as i64).ok_or(Error::Overflow)?;
        let mut batch = DraftBatch::empty();
        let seed = TargetSeedRow { row: a, cell, token: outputs[a] };
        batch.push(engine.full_target_seed(verified, seed, coupled)?, self.vocabulary)?;
        self.chain(&mut batch, cell, min_p, |next_cell, j, previous| {
            engine.full_chain_step(next_cell, j, previous, coupled)
        })?;
        Ok(batch)
    }
    /// The confidence-gated chain after the seed: step j runs at cell + j while the previous probability holds `min_p`.
    fn chain(
        &self,
        batch: &mut DraftBatch,
        cell: i64,
        min_p: f32,
        mut step: impl FnMut(i64, usize, i32) -> Result<DraftPick>,
    ) -> Result<()> {
        let mut j = 1;
        while j < (self.max_t - 1).min(self.max_drafts) && batch.probabilities[j - 1] >= min_p {
            let next_cell = cell.checked_add(j as i64).ok_or(Error::Overflow)?;
            batch.push(step(next_cell, j, batch.ids[j - 1])?, self.vocabulary)?;
            j += 1;
        }
        Ok(())
    }
}

/// The drain outcome only surfaces when the draft itself succeeded.
fn drain_after(result: Result<DraftBatch>, drain: Result<()>) -> Result<DraftBatch> {
    match result {
        Err(e) => Err(e),
        Ok(b) => {
            drain?;
            Ok(b)
        }
    }
}

/// Exact Original record geometry: token + step[4] + head positions[24].
/// These are scheduling inputs only; no typed readiness capability is created.
pub(crate) struct PrefillRecords {
    records: Box<[i32]>,
    rows: usize,
    cell0: i64,
}
impl PrefillRecords {
    pub(crate) fn new(next_tokens: &[i32], cell0: i64, vocabulary: u32) -> Result<Self> {
        let n = next_tokens.len();
        Self::check_geometry(n, cell0, vocabulary)?;
        if next_tokens.iter().any(|&v| v < 0 || v as u32 >= vocabulary) {
            return Err(Error::InvalidToken);
        }
        let rec = Self::build_records(next_tokens, cell0)?;
        Ok(Self { records: rec.into_boxed_slice(), rows: n, cell0 })
    }
    fn check_geometry(n: usize, cell0: i64, vocabulary: u32) -> Result<()> {
        if n == 0
            || (n as i64) > (crate::qwen_forward::contract::serving_cells() as i64)
            || cell0 < 0
            || cell0
                .checked_add(n as i64)
                .is_none_or(|end| end > (crate::qwen_forward::contract::serving_cells() as i64))
            || vocabulary == 0
            || vocabulary > 262144
        {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn build_records(next_tokens: &[i32], cell0: i64) -> Result<Vec<i32>> {
        let n = next_tokens.len();
        let count = n.checked_mul(29).ok_or(Error::Overflow)?;
        let mut rec = Vec::new();
        rec.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
        rec.resize(count, 0);
        rec[..n].copy_from_slice(next_tokens);
        for i in 0..n {
            Self::fill_row(&mut rec, n, i, cell0)?;
        }
        Ok(rec)
    }
    fn fill_row(rec: &mut [i32], n: usize, i: usize, cell0: i64) -> Result<()> {
        let cell =
            i32::try_from(cell0.checked_add(i as i64).ok_or(Error::Overflow)?).map_err(|_| Error::InvalidPosition)?;
        let next = cell.checked_add(1).ok_or(Error::Overflow)?;
        rec[n + i * 4..n + (i + 1) * 4].copy_from_slice(&[cell, next, next / 4, next]);
        rec[5 * n + i * 24..5 * n + (i + 1) * 24].fill(cell);
        Ok(())
    }
    pub(crate) fn tokens(&self) -> &[i32] {
        &self.records[..self.rows]
    }
    pub(crate) fn steps(&self) -> &[i32] {
        &self.records[self.rows..5 * self.rows]
    }
    pub(crate) fn positions(&self) -> &[i32] {
        &self.records[5 * self.rows..]
    }
    pub(crate) fn bytes(&self) -> usize {
        self.records.len() * 4
    }
    pub(crate) fn groups(&self, max_t: usize, cell0: i64, window: i64, prompt_len: i64) -> Result<PrefillGroups> {
        if !(1..=MAX_T).contains(&max_t)
            || cell0 != self.cell0
            || !(0..=(crate::qwen_forward::contract::serving_cells() as i64)).contains(&window)
            || !(0..=(crate::qwen_forward::contract::serving_cells() as i64)).contains(&prompt_len)
        {
            return Err(Error::InvalidDimension);
        }
        let first_needed = if window > 0 && prompt_len > 0 { prompt_len - window - 64 } else { 0 };
        Ok(PrefillGroups { next: 0, rows: self.rows, max_t, cell0, first_needed })
    }
}
pub(crate) struct PrefillGroups {
    next: usize,
    rows: usize,
    max_t: usize,
    cell0: i64,
    first_needed: i64,
}
impl Iterator for PrefillGroups {
    type Item = (usize, usize);
    fn next(&mut self) -> Option<Self::Item> {
        while self.next < self.rows {
            let c = self.next;
            let t = self.max_t.min(self.rows - c);
            self.next += t;
            if self.cell0 + c as i64 + t as i64 <= self.first_needed {
                continue;
            }
            return Some((c, t));
        }
        None
    }
}

/// Literal draft_first for the CLI/current-residual entry. This is separate
/// from serve's first T1 verify window; a prompt receipt never relabels a
/// speculative catch-up residual as a committed first seed.
pub(crate) trait OriginalFirstDraftEngine<Seed> {
    /// Retain the authentic current target seed and stage it T times exactly
    /// like draft_first; repeated rows write only cells the next round replaces.
    fn replay_first_seed_kv(&mut self, seed: &Seed, t: usize, cell: i64, token: i32) -> Result<()>;
    fn full_first_seed(&mut self, seed: &Seed, cell: i64, token: i32, coupled: bool) -> Result<DraftPick>;
    fn first_chain_step(&mut self, cell: i64, j: usize, previous_token: i32, coupled: bool) -> Result<DraftPick>;
    fn drain_first_seed(&mut self) -> Result<()>;
}
impl DraftPreparation {
    pub(crate) fn from_committed_seed<S, E: OriginalFirstDraftEngine<S>>(
        &self,
        engine: &mut E,
        seed: &S,
        cell: i64,
        token: i32,
        min_p: f32,
        coupled: bool,
    ) -> Result<DraftBatch> {
        if cell < 0
            || cell
                .checked_add(self.max_t as i64)
                .is_none_or(|end| end > (crate::qwen_forward::contract::serving_cells() as i64))
            || token < 0
            || token as u32 >= self.vocabulary
            || !min_p.is_finite()
        {
            return Err(Error::InvalidDimension);
        }
        let result = self.first_seed_and_chain(engine, seed, cell, token, min_p, coupled);
        let drain = engine.drain_first_seed();
        drain_after(result, drain)
    }
    fn first_seed_and_chain<S, E: OriginalFirstDraftEngine<S>>(
        &self,
        engine: &mut E,
        seed: &S,
        cell: i64,
        token: i32,
        min_p: f32,
        coupled: bool,
    ) -> Result<DraftBatch> {
        engine.replay_first_seed_kv(seed, self.max_t, cell, token)?;
        let mut batch = DraftBatch::empty();
        batch.push(engine.full_first_seed(seed, cell, token, coupled)?, self.vocabulary)?;
        self.chain(&mut batch, cell, min_p, |next, j, previous| engine.first_chain_step(next, j, previous, coupled))?;
        Ok(batch)
    }
}

/// Executes Original E-4 batched prompt K/V warming schedule: one complete
/// input-record upload, K/V-only graphs in original order, single final drain.
/// The adapter loans genuine whole prompt residuals and validated next tokens;
/// this scheduler cannot mint or advance target/session causal metadata.
pub(crate) trait OriginalPrefillDraftEngine<Prompt> {
    fn upload_prefill_records(&mut self, prompt: &Prompt, records: &PrefillRecords) -> Result<()>;
    fn append_prefill_group(
        &mut self,
        prompt: &Prompt,
        records: &PrefillRecords,
        first: usize,
        rows: usize,
    ) -> Result<()>;
    fn drain_prefill(&mut self) -> Result<()>;
}
pub(crate) fn prefill_draft<P, E: OriginalPrefillDraftEngine<P>>(
    engine: &mut E,
    prompt: &P,
    records: &PrefillRecords,
    max_t: usize,
    cell0: i64,
    window: i64,
    prompt_len: i64,
) -> Result<()> {
    let groups = records.groups(max_t, cell0, window, prompt_len)?;
    let result = (|| {
        engine.upload_prefill_records(prompt, records)?;
        for (first, rows) in groups {
            engine.append_prefill_group(prompt, records, first, rows)?;
        }
        Ok(())
    })();
    let drain = engine.drain_prefill();
    match result {
        Err(e) => Err(e),
        Ok(()) => drain,
    }
}
