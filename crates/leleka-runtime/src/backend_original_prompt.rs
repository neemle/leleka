//! Original serve prompt scheduling, not a session/checkpoint capability.
//! Caller authenticates resume/reread and executes real target+draft transactions.
//! Source: pinned generate.cpp request_chunk/windows_ok/turn-root/segment loops.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PlanError {
    InvalidInput,
    Overflow,
}
type Result<T> = core::result::Result<T, PlanError>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PromptOptions {
    pub context_tokens: usize,
    pub prompt_cache: bool,
    pub turn_token: Option<u32>,
    pub root_min: usize,
    pub short_read: usize,
    pub force_batched: bool,
    pub verify_width: usize,
    pub auto_max: usize,
    /// Prefix cache: every batched chunk ends on a multiple of `grid` (0 = off, the Original's cuts). The state
    /// after such a chunk is a pure function of the tokens before it, whichever request read them, so it can be
    /// shared between sessions and a request resumed from it reads exactly the chunks a full read would.
    pub grid: usize,
}
impl PromptOptions {
    pub(crate) const fn original_mode17(context_tokens: usize) -> Self {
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
pub(crate) fn request_capacity(tokens: usize, configured: usize) -> Result<usize> {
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
pub(crate) fn choose_auto_capacity(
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PromptPath {
    Batched { capacity: usize },
    Verify,
    /// Original first decode window: the actual last prompt token alone.
    FinalSeed,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PromptAction {
    pub first: usize,
    pub count: usize,
    pub path: PromptPath,
    /// Only at the actual segment end, after real completed commit/drain.
    pub checkpoint_after: bool,
}

/// At most four conditioning segments, followed by one real target seed.
/// No allocations, guessed retained prefix, output tokens or session mutation.
pub(crate) struct PromptPlan<'a> {
    prompt: &'a [u32],
    embedding_rows: Option<&'a [bool]>,
    options: PromptOptions,
    admitted_capacity: usize,
    boundaries: [usize; 4],
    turn: Option<usize>,
    root: Option<usize>,
    segment: usize,
    position: usize,
    end: usize,
    path: Option<PromptPath>,
    seed_done: bool,
}
impl<'a> PromptPlan<'a> {
    /// `resume` and `reread_to` are scheduler operands, not certificates.
    /// Existing real session/draft restore must authenticate them first.
    pub(crate) fn new(
        prompt: &'a [u32],
        resume: usize,
        reread_to: Option<usize>,
        embedding_rows: Option<&'a [bool]>,
        options: PromptOptions,
        admitted_capacity: usize,
    ) -> Result<Self> {
        if prompt.is_empty()
            || prompt.len() > options.context_tokens
            || options.context_tokens as u64 > crate::qwen_forward::contract::serving_cells()
            || resume >= prompt.len()
            || prompt.iter().any(|id| *id >= 248320)
            || ![8192, 16384, 32768].contains(&options.auto_max)
            || ![256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 32768]
                .contains(&admitted_capacity)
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
            options.turn_token.and_then(|id| {
                (resume + 1..prompt.len()).rev().find(|index| prompt[*index] == id)
            })
        } else {
            None
        };
        let root = if options.prompt_cache && options.root_min > 0 && read_from == 0 {
            options.turn_token.and_then(|id| {
                // FIRST boundary only; a later boundary cannot substitute for
                // an undersized original system root.
                (1..turn.unwrap_or(0)).find(|index| prompt[*index] == id)
                    .filter(|index| *index >= options.root_min)
            })
        } else {
            None
        };
        Ok(Self {
            prompt, embedding_rows, options, admitted_capacity,
            boundaries: [reread_to.unwrap_or(0), root.unwrap_or(0), turn.unwrap_or(0), last],
            turn, root, segment: 0, position: read_from, end: read_from,
            path: None, seed_done: false,
        })
    }
    pub(crate) fn prompt(&self) -> &'a [u32] { self.prompt }
    fn next_segment(&mut self) {
        while self.segment < self.boundaries.len() {
            let end = self.boundaries[self.segment];
            self.segment += 1;
            if end <= self.position { continue; }
            let len = end - self.position;
            let has_picture = self.embedding_rows.is_some_and(|rows| {
                rows[self.position..end].iter().any(|present| *present)
            });
            let windows = !self.options.force_batched && len <= self.options.short_read && !has_picture;
            self.end = end;
            self.path = Some(if windows { PromptPath::Verify } else {
                // Input bounds make request_capacity overflow impossible here.
                PromptPath::Batched {
                    capacity: request_capacity(len, self.admitted_capacity)
                        .expect("bounded admitted prompt capacity"),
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
        if self.position == self.end { self.next_segment(); }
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
                first, count, path,
                checkpoint_after: self.position == self.end
                    && (Some(self.end) == self.turn || Some(self.end) == self.root),
            });
        }
        if self.seed_done { return None; }
        self.seed_done = true;
        Some(PromptAction {
            first: self.prompt.len() - 1, count: 1,
            path: PromptPath::FinalSeed, checkpoint_after: false,
        })
    }
}

/// What the serving owner executes for each action of a [`PromptPlan`]. The Original's `Prefill::run` chunks a
/// `Batched` action internally (`for c0 += m.T`); here one action is one chunk, `count <= capacity`, so the owner
/// runs exactly one `OriginalPromptExecutor::forward` + publish per action.
pub(crate) trait PromptRunner {
    type Error;
    /// `should_stop()` of the Original, checked before every action.
    fn cancelled(&mut self) -> bool;
    /// `Prefill::run` over `action.first .. action.first + action.count` (a real target+draft transaction).
    fn batched(&mut self, action: &PromptAction) -> core::result::Result<(), Self::Error>;
    /// Short segments: verifier windows of at most `verify_width` rows.
    fn verify_window(&mut self, action: &PromptAction) -> core::result::Result<(), Self::Error>;
    /// The last prompt token alone, left to the first decode window.
    fn final_seed(&mut self, action: &PromptAction) -> core::result::Result<(), Self::Error>;
    /// Only at a real segment end (`checkpoint_after`), after the completed commit/drain; `end` is the first
    /// position NOT covered by the checkpointed prefix.
    fn checkpoint(&mut self, end: usize) -> core::result::Result<(), Self::Error>;
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DriveSummary {
    pub batched_chunks: usize,
    pub batched_rows: usize,
    pub verify_windows: usize,
    pub verify_rows: usize,
    pub checkpoints: usize,
    pub final_seed: bool,
    /// First position the plan covered, and one past the last (the prompt length).
    pub first: usize,
    pub end: usize,
}
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum DriveError<E> {
    Cancelled { at: usize },
    /// The plan skipped or repeated positions, or a batched action exceeds the admitted capacity.
    Contract(&'static str),
    Runner(E),
}
/// The prompt scheduler caller: walks a plan to its end, checking the contract the Original relies on between
/// `generate.cpp` and `Prefill::run` (contiguous positions, `count <= capacity`, one final seed, checkpoints only on
/// segment ends) and delegating every action to the runner. Stops at the first runner error.
pub(crate) fn drive<R: PromptRunner>(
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

#[cfg(test)]
mod tests {
    use super::*;

    // Independent literal Original control flow FIRST; no session/device proof.
    fn original(tokens: &[u32], resume: usize, reread: Option<usize>, pictures: Option<&[bool]>, o: PromptOptions, cap: usize) -> Vec<PromptAction> {
        let n = tokens.len();
        let mut turn = None;
        if o.prompt_cache {
            for i in (resume + 1..n).rev() {
                if Some(tokens[i]) == o.turn_token { turn = Some(i); break; }
            }
        }
        let from = if reread.is_some() { 0 } else { resume };
        let mut root = None;
        if o.prompt_cache && o.root_min > 0 && from == 0 {
            for i in 1..turn.unwrap_or(0) {
                if Some(tokens[i]) == o.turn_token {
                    if i >= o.root_min { root = Some(i); }
                    break;
                }
            }
        }
        let mut actions = Vec::new();
        let mut at = from;
        for to in [reread.unwrap_or(0), root.unwrap_or(0), turn.unwrap_or(0), n - 1] {
            if to <= at { continue; }
            let windows = !o.force_batched && to - at <= o.short_read
                && !pictures.is_some_and(|p| p[at..to].iter().any(|v| *v));
            let capacity = ((to - at + 255) / 256 * 256).min(cap);
            while at < to {
                let count = (if windows { o.verify_width } else { capacity }).min(to - at);
                let first = at;
                at += count;
                actions.push(PromptAction { first, count,
                    path: if windows { PromptPath::Verify } else { PromptPath::Batched { capacity } },
                    checkpoint_after: at == to && (Some(to) == turn || Some(to) == root) });
            }
        }
        actions.push(PromptAction { first: n - 1, count: 1, path: PromptPath::FinalSeed, checkpoint_after: false });
        actions
    }
    #[test]
    fn original_first_prompt_boundaries_windows_capacity_and_final_seed() {
        let o = PromptOptions::original_mode17(262144);
        // Sanitized IDs reproduce only known turn-boundary positions; no model
        // payload, tokenizer output or expected greedy output is embedded.
        let mut frame = vec![17; 202];
        for i in [0, 17, 195] { frame[i] = 248045; }
        let baseline = original(&frame, 0, None, None, o, 8192);
        let candidate: Vec<_> = PromptPlan::new(&frame, 0, None, None, o, 8192).unwrap().collect();
        assert_eq!(baseline, candidate);
        assert_eq!(candidate.iter().map(|a| (a.first, a.count, a.path)).collect::<Vec<_>>(), vec![
            (0,195,PromptPath::Batched {capacity:256}), (195,4,PromptPath::Verify),
            (199,2,PromptPath::Verify), (201,1,PromptPath::FinalSeed)]);
        for n in [1, 64, 65, 256, 8193, 16386] {
            let mut tokens = vec![7; n];
            if n > 70 { tokens[n - 7] = 248045; }
            for resume in [0, n.saturating_sub(8)] {
                for reread in [None, (resume > 0).then_some(resume)] {
                    for cache in [false,true] {
                        for forced in [false,true] {
                            let options = PromptOptions { prompt_cache:cache, force_batched:forced, root_min:64, ..o };
                            let baseline = original(&tokens,resume,reread,None,options,8192);
                            let candidate:Vec<_> = PromptPlan::new(&tokens,resume,reread,None,options,8192).unwrap().collect();
                            assert_eq!(baseline,candidate);
                            assert_eq!(candidate.last().unwrap().first,n-1);
                            assert!(candidate.iter().all(|a|a.count>0 && a.first+a.count<=n));
                        }
                    }
                }
            }
        }
        let mut pictures = vec![false;202]; pictures[199]=true;
        let baseline = original(&frame,0,None,Some(&pictures),o,8192);
        assert_eq!(baseline,PromptPlan::new(&frame,0,None,Some(&pictures),o,8192).unwrap().collect::<Vec<_>>());
        let mut visited=Vec::new();
        assert_eq!(choose_auto_capacity(262144,8192,1000,85,|cap| { visited.push(cap); Ok(if cap>=4096 {900}else{600}) }).unwrap(),Some(3072));
        assert_eq!(visited,vec![8192,6144,4096,3072]);
        assert_eq!(request_capacity(195,8192),Ok(256));
        assert_eq!(request_capacity(8193,8192),Ok(8192));
        assert_eq!(request_capacity(usize::MAX,8192),Ok(8192));
        for options in [PromptOptions {root_min:1,..o}, PromptOptions {short_read:0,..o}] {
            let baseline=original(&frame,0,None,None,options,8192);
            assert_eq!(baseline,PromptPlan::new(&frame,0,None,None,options,8192).unwrap().collect::<Vec<_>>());
        }
        assert!(PromptPlan::new(&frame,202,None,None,o,8192).is_err());
        assert!(PromptPlan::new(&frame,0,Some(1),None,o,8192).is_err());
        assert!(PromptPlan::new(&frame,0,None,Some(&pictures[..201]),o,8192).is_err());
        assert!(PromptPlan::new(&frame,0,None,None,o,0).is_err());
        assert!(choose_auto_capacity(262144,8192,128,85,|_|Ok(1)).unwrap().is_none());
    }

    struct Recorder {
        log: Vec<(&'static str, usize, usize)>,
        stop_after: Option<usize>,
        fail_on: Option<&'static str>,
    }
    impl PromptRunner for Recorder {
        type Error = &'static str;
        fn cancelled(&mut self) -> bool { self.stop_after.is_some_and(|n| self.log.len() >= n) }
        fn batched(&mut self, a: &PromptAction) -> core::result::Result<(), Self::Error> {
            if self.fail_on == Some("batched") { return Err("batched failed"); }
            self.log.push(("batched", a.first, a.count)); Ok(())
        }
        fn verify_window(&mut self, a: &PromptAction) -> core::result::Result<(), Self::Error> { self.log.push(("verify", a.first, a.count)); Ok(()) }
        fn final_seed(&mut self, a: &PromptAction) -> core::result::Result<(), Self::Error> { self.log.push(("seed", a.first, a.count)); Ok(()) }
        fn checkpoint(&mut self, end: usize) -> core::result::Result<(), Self::Error> { self.log.push(("checkpoint", end, 0)); Ok(()) }
    }

    #[test]
    fn drive_executes_a_plan_in_order_with_checkpoints_and_the_final_seed() {
        let o = PromptOptions::original_mode17(262144);
        let mut frame = vec![17; 202];
        for i in [0, 17, 195] { frame[i] = 248045; }
        let plan = PromptPlan::new(&frame, 0, None, None, o, 8192).unwrap();
        let mut r = Recorder { log: vec![], stop_after: None, fail_on: None };
        let s = drive(plan, 8192, &mut r).unwrap();
        assert_eq!(r.log, vec![("batched", 0, 195), ("checkpoint", 195, 0), ("verify", 195, 4), ("verify", 199, 2), ("seed", 201, 1)]);
        assert_eq!((s.batched_chunks, s.batched_rows, s.verify_windows, s.verify_rows, s.checkpoints, s.final_seed, s.first, s.end),
                   (1, 195, 2, 6, 1, true, 0, 202));
        // a long segment is cut into admitted-capacity chunks
        let long = vec![7; 20000];
        let plan = PromptPlan::new(&long, 0, None, None, o, 8192).unwrap();
        let mut r = Recorder { log: vec![], stop_after: None, fail_on: None };
        let s = drive(plan, 8192, &mut r).unwrap();
        assert_eq!(r.log.iter().map(|e| (e.0, e.2)).collect::<Vec<_>>(), vec![("batched", 8192), ("batched", 8192), ("batched", 3615), ("seed", 1)]);
        assert_eq!((s.batched_rows, s.end), (19999, 20000));
        // resume from a cached prefix: positions start there and stay contiguous
        let plan = PromptPlan::new(&long, 12000, None, None, o, 8192).unwrap();
        let mut r = Recorder { log: vec![], stop_after: None, fail_on: None };
        let s = drive(plan, 8192, &mut r).unwrap();
        assert_eq!(s.first, 12000);
        assert_eq!(r.log.first().map(|e| e.1), Some(12000));
    }

    #[test]
    fn drive_stops_on_cancel_runner_error_and_contract_violations() {
        let o = PromptOptions::original_mode17(262144);
        let tokens = vec![7; 20000];
        let mut r = Recorder { log: vec![], stop_after: Some(1), fail_on: None };
        assert_eq!(drive(PromptPlan::new(&tokens, 0, None, None, o, 8192).unwrap(), 8192, &mut r), Err(DriveError::Cancelled { at: 8192 }));
        assert_eq!(r.log.len(), 1);
        let mut r = Recorder { log: vec![], stop_after: None, fail_on: Some("batched") };
        assert_eq!(drive(PromptPlan::new(&tokens, 0, None, None, o, 8192).unwrap(), 8192, &mut r), Err(DriveError::Runner("batched failed")));
        // an executor built for a smaller capacity than the plan was admitted with
        let mut r = Recorder { log: vec![], stop_after: None, fail_on: None };
        assert_eq!(drive(PromptPlan::new(&tokens, 0, None, None, o, 8192).unwrap(), 4096, &mut r),
                   Err(DriveError::Contract("batched chunk exceeds the admitted capacity")));
        assert!(r.log.is_empty());
    }
}

#[cfg(test)]
mod grid_tests {
    use super::*;

    fn cuts(tokens: &[u32], resume: usize, o: PromptOptions, capacity: usize) -> Vec<(usize, usize)> {
        PromptPlan::new(tokens, resume, None, None, o, capacity)
            .unwrap()
            .filter(|a| a.path != PromptPath::FinalSeed)
            .map(|a| (a.first, a.count))
            .collect()
    }

    #[test]
    fn a_grid_puts_every_chunk_end_but_the_last_on_a_multiple_and_a_resume_on_the_grid_reads_the_same_chunks() {
        let o = PromptOptions { grid: 512, prompt_cache: false, turn_token: None, root_min: 0, force_batched: true, ..PromptOptions::original_mode17(262144) };
        let mut tokens = vec![7u32; 5000];
        // turn tokens must not add cuts (the prefix cache has no turn/root cuts)
        tokens[300] = 248_045;
        tokens[3000] = 248_045;
        for capacity in [512, 1024, 2048, 8192] {
            let full = cuts(&tokens, 0, o, capacity);
            let (last, rest) = full.split_last().unwrap();
            assert!(rest.iter().all(|(first, count)| (first + count) % 512 == 0), "{capacity}: {full:?}");
            assert_eq!(last.0 + last.1, 4999);
            assert!(full.iter().all(|(_, count)| *count <= capacity.min(512)));
            // contiguous
            assert!(full.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
            // resuming on any grid point reads exactly the remaining chunks of the full read
            for resume in [512usize, 1024, 2560, 4608] {
                let read = cuts(&tokens, resume, o, capacity);
                let expected: Vec<_> = full.iter().copied().filter(|(first, _)| *first >= resume).collect();
                assert_eq!(read, expected, "capacity {capacity} resume {resume}");
            }
        }
        // a prompt that ends inside a block has a short last chunk, and a short prompt a single one
        assert_eq!(cuts(&tokens[..700], 0, o, 2048), vec![(0, 512), (512, 187)]);
        assert_eq!(cuts(&tokens[..100], 0, o, 2048), vec![(0, 99)]);
    }

    #[test]
    fn a_grid_must_be_a_multiple_of_256_within_the_admitted_capacity() {
        let tokens = vec![1u32; 3000];
        for (grid, capacity, ok) in [(0, 1024, true), (256, 1024, true), (1024, 1024, true), (2048, 1024, false), (300, 2048, false), (512, 256, false)] {
            let o = PromptOptions { grid, force_batched: true, ..PromptOptions::original_mode17(262144) };
            assert_eq!(PromptPlan::new(&tokens, 0, None, None, o, capacity).is_ok(), ok, "grid {grid} capacity {capacity}");
        }
    }

    #[test]
    fn grid_zero_is_the_originals_plan() {
        let o = PromptOptions { force_batched: true, ..PromptOptions::original_mode17(262144) };
        let tokens = vec![3u32; 5000];
        assert_eq!(cuts(&tokens, 0, o, 2048), vec![(0, 2048), (2048, 2048), (4096, 903)]);
        assert_eq!(cuts(&tokens, 1000, o, 2048), vec![(1000, 2048), (3048, 1951)]);
    }
}
