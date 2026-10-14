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
            let count = width.min(self.end - self.position);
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
}
