//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;

// Independent literal Original control flow FIRST; no session/device proof.
fn original_turn(tokens: &[u32], resume: usize, o: PromptOptions) -> Option<usize> {
    let mut turn = None;
    if o.prompt_cache {
        for i in (resume + 1..tokens.len()).rev() {
            if Some(tokens[i]) == o.turn_token {
                turn = Some(i);
                break;
            }
        }
    }
    turn
}

fn original_root(tokens: &[u32], from: usize, turn: Option<usize>, o: PromptOptions) -> Option<usize> {
    let mut root = None;
    if o.prompt_cache && o.root_min > 0 && from == 0 {
        for i in 1..turn.unwrap_or(0) {
            if Some(tokens[i]) == o.turn_token {
                if i >= o.root_min {
                    root = Some(i);
                }
                break;
            }
        }
    }
    root
}

struct OriginalSegment<'a> {
    pictures: Option<&'a [bool]>,
    o: PromptOptions,
    cap: usize,
    turn: Option<usize>,
    root: Option<usize>,
}

fn original_segment(actions: &mut Vec<PromptAction>, at: &mut usize, to: usize, seg: &OriginalSegment) {
    let (o, pictures) = (seg.o, seg.pictures);
    let windows =
        !o.force_batched && to - *at <= o.short_read && !pictures.is_some_and(|p| p[*at..to].iter().any(|v| *v));
    let capacity = ((to - *at + 255) / 256 * 256).min(seg.cap);
    while *at < to {
        let count = (if windows { o.verify_width } else { capacity }).min(to - *at);
        let first = *at;
        *at += count;
        actions.push(PromptAction {
            first,
            count,
            path: if windows { PromptPath::Verify } else { PromptPath::Batched { capacity } },
            checkpoint_after: *at == to && (Some(to) == seg.turn || Some(to) == seg.root),
        });
    }
}

fn original(tokens: &[u32], resume: ResumePoint, pictures: Option<&[bool]>, limits: PlanLimits) -> Vec<PromptAction> {
    let ResumePoint { resume, reread_to: reread } = resume;
    let PlanLimits { options: o, admitted_capacity: cap } = limits;
    let n = tokens.len();
    let turn = original_turn(tokens, resume, o);
    let from = if reread.is_some() { 0 } else { resume };
    let root = original_root(tokens, from, turn, o);
    let seg = OriginalSegment { pictures, o, cap, turn, root };
    let mut actions = Vec::new();
    let mut at = from;
    for to in [reread.unwrap_or(0), root.unwrap_or(0), turn.unwrap_or(0), n - 1] {
        if to <= at {
            continue;
        }
        original_segment(&mut actions, &mut at, to, &seg);
    }
    actions.push(PromptAction { first: n - 1, count: 1, path: PromptPath::FinalSeed, checkpoint_after: false });
    actions
}

fn sanitized_frame() -> Vec<u32> {
    // Sanitized IDs reproduce only known turn-boundary positions; no model
    // payload, tokenizer output or expected greedy output is embedded.
    let mut frame = vec![17; 202];
    for i in [0, 17, 195] {
        frame[i] = 248045;
    }
    frame
}

fn assert_plan_matches_original(frame: &[u32], options: PromptOptions) {
    let baseline = original(frame, ResumePoint::START, None, PlanLimits::new(options, 8192));
    assert_eq!(
        baseline,
        PromptPlan::new(frame, ResumePoint::START, None, PlanLimits::new(options, 8192)).unwrap().collect::<Vec<_>>()
    );
}

fn assert_first_frame_plan(frame: &[u32], o: PromptOptions) {
    let baseline = original(frame, ResumePoint::START, None, PlanLimits::new(o, 8192));
    let candidate: Vec<_> =
        PromptPlan::new(frame, ResumePoint::START, None, PlanLimits::new(o, 8192)).unwrap().collect();
    assert_eq!(baseline, candidate);
    assert_eq!(
        candidate.iter().map(|a| (a.first, a.count, a.path)).collect::<Vec<_>>(),
        vec![
            (0, 195, PromptPath::Batched { capacity: 256 }),
            (195, 4, PromptPath::Verify),
            (199, 2, PromptPath::Verify),
            (201, 1, PromptPath::FinalSeed)
        ]
    );
}

fn assert_sweep_case_matches_original(tokens: &[u32], resume: usize, reread: Option<usize>, options: PromptOptions) {
    let n = tokens.len();
    let baseline = original(tokens, ResumePoint { resume, reread_to: reread }, None, PlanLimits::new(options, 8192));
    let candidate: Vec<_> =
        PromptPlan::new(tokens, ResumePoint { resume, reread_to: reread }, None, PlanLimits::new(options, 8192))
            .unwrap()
            .collect();
    assert_eq!(baseline, candidate);
    assert_eq!(candidate.last().unwrap().first, n - 1);
    assert!(candidate.iter().all(|a| a.count > 0 && a.first + a.count <= n));
}

fn sweep_options(o: PromptOptions) -> Vec<PromptOptions> {
    let mut all = Vec::new();
    for cache in [false, true] {
        for forced in [false, true] {
            all.push(PromptOptions { prompt_cache: cache, force_batched: forced, root_min: 64, ..o });
        }
    }
    all
}

fn assert_sweep_matches_original(o: PromptOptions) {
    for n in [1, 64, 65, 256, 8193, 16386] {
        let mut tokens = vec![7; n];
        if n > 70 {
            tokens[n - 7] = 248045;
        }
        for resume in [0, n.saturating_sub(8)] {
            for reread in [None, (resume > 0).then_some(resume)] {
                for options in sweep_options(o) {
                    assert_sweep_case_matches_original(&tokens, resume, reread, options);
                }
            }
        }
    }
}

fn assert_auto_capacity_and_request_capacity() {
    let mut visited = Vec::new();
    assert_eq!(
        choose_auto_capacity(262144, 8192, 1000, 85, |cap| {
            visited.push(cap);
            Ok(if cap >= 4096 { 900 } else { 600 })
        })
        .unwrap(),
        Some(3072)
    );
    assert_eq!(visited, vec![8192, 6144, 4096, 3072]);
    assert_eq!(request_capacity(195, 8192), Ok(256));
    assert_eq!(request_capacity(8193, 8192), Ok(8192));
    assert_eq!(request_capacity(usize::MAX, 8192), Ok(8192));
}

fn assert_invalid_plans_are_refused(frame: &[u32], pictures: &[bool], o: PromptOptions) {
    assert!(PromptPlan::new(frame, ResumePoint::at(202), None, PlanLimits::new(o, 8192)).is_err());
    assert!(
        PromptPlan::new(frame, ResumePoint { resume: 0, reread_to: Some(1) }, None, PlanLimits::new(o, 8192)).is_err()
    );
    assert!(PromptPlan::new(frame, ResumePoint::START, Some(&pictures[..201]), PlanLimits::new(o, 8192)).is_err());
    assert!(PromptPlan::new(frame, ResumePoint::START, None, PlanLimits::new(o, 0)).is_err());
    assert!(choose_auto_capacity(262144, 8192, 128, 85, |_| Ok(1)).unwrap().is_none());
}

#[test]
fn original_first_prompt_boundaries_windows_capacity_and_final_seed() {
    let o = PromptOptions::original_mode17(262144);
    let frame = sanitized_frame();
    assert_first_frame_plan(&frame, o);
    assert_sweep_matches_original(o);
    let mut pictures = vec![false; 202];
    pictures[199] = true;
    let baseline = original(&frame, ResumePoint::START, Some(&pictures), PlanLimits::new(o, 8192));
    assert_eq!(
        baseline,
        PromptPlan::new(&frame, ResumePoint::START, Some(&pictures), PlanLimits::new(o, 8192))
            .unwrap()
            .collect::<Vec<_>>()
    );
    assert_auto_capacity_and_request_capacity();
    for options in [PromptOptions { root_min: 1, ..o }, PromptOptions { short_read: 0, ..o }] {
        assert_plan_matches_original(&frame, options);
    }
    assert_invalid_plans_are_refused(&frame, &pictures, o);
}

struct Recorder {
    log: Vec<(&'static str, usize, usize)>,
    stop_after: Option<usize>,
    fail_on: Option<&'static str>,
}
impl PromptRunner for Recorder {
    type Error = &'static str;
    fn cancelled(&mut self) -> bool {
        self.stop_after.is_some_and(|n| self.log.len() >= n)
    }
    fn batched(&mut self, a: &PromptAction) -> core::result::Result<(), Self::Error> {
        if self.fail_on == Some("batched") {
            return Err("batched failed");
        }
        self.log.push(("batched", a.first, a.count));
        Ok(())
    }
    fn verify_window(&mut self, a: &PromptAction) -> core::result::Result<(), Self::Error> {
        self.log.push(("verify", a.first, a.count));
        Ok(())
    }
    fn final_seed(&mut self, a: &PromptAction) -> core::result::Result<(), Self::Error> {
        self.log.push(("seed", a.first, a.count));
        Ok(())
    }
    fn checkpoint(&mut self, end: usize) -> core::result::Result<(), Self::Error> {
        self.log.push(("checkpoint", end, 0));
        Ok(())
    }
}

fn recorded_drive(tokens: &[u32], resume: usize, o: PromptOptions) -> (Recorder, DriveSummary) {
    let plan = PromptPlan::new(tokens, ResumePoint::at(resume), None, PlanLimits::new(o, 8192)).unwrap();
    let mut r = Recorder { log: vec![], stop_after: None, fail_on: None };
    let s = drive(plan, 8192, &mut r).unwrap();
    (r, s)
}

fn assert_the_frame_is_driven_in_order(o: PromptOptions) {
    let (r, s) = recorded_drive(&sanitized_frame(), 0, o);
    assert_eq!(
        r.log,
        vec![("batched", 0, 195), ("checkpoint", 195, 0), ("verify", 195, 4), ("verify", 199, 2), ("seed", 201, 1)]
    );
    assert_eq!(
        (
            s.batched_chunks,
            s.batched_rows,
            s.verify_windows,
            s.verify_rows,
            s.checkpoints,
            s.final_seed,
            s.first,
            s.end
        ),
        (1, 195, 2, 6, 1, true, 0, 202)
    );
}

#[test]
fn drive_executes_a_plan_in_order_with_checkpoints_and_the_final_seed() {
    let o = PromptOptions::original_mode17(262144);
    assert_the_frame_is_driven_in_order(o);
    // a long segment is cut into admitted-capacity chunks
    let long = vec![7; 20000];
    let (r, s) = recorded_drive(&long, 0, o);
    assert_eq!(
        r.log.iter().map(|e| (e.0, e.2)).collect::<Vec<_>>(),
        vec![("batched", 8192), ("batched", 8192), ("batched", 3615), ("seed", 1)]
    );
    assert_eq!((s.batched_rows, s.end), (19999, 20000));
    // resume from a cached prefix: positions start there and stay contiguous
    let (r, s) = recorded_drive(&long, 12000, o);
    assert_eq!(s.first, 12000);
    assert_eq!(r.log.first().map(|e| e.1), Some(12000));
}

#[test]
fn drive_stops_on_cancel_runner_error_and_contract_violations() {
    let o = PromptOptions::original_mode17(262144);
    let tokens = vec![7; 20000];
    let mut r = Recorder { log: vec![], stop_after: Some(1), fail_on: None };
    assert_eq!(
        drive(PromptPlan::new(&tokens, ResumePoint::START, None, PlanLimits::new(o, 8192)).unwrap(), 8192, &mut r),
        Err(DriveError::Cancelled { at: 8192 })
    );
    assert_eq!(r.log.len(), 1);
    let mut r = Recorder { log: vec![], stop_after: None, fail_on: Some("batched") };
    assert_eq!(
        drive(PromptPlan::new(&tokens, ResumePoint::START, None, PlanLimits::new(o, 8192)).unwrap(), 8192, &mut r),
        Err(DriveError::Runner("batched failed"))
    );
    // an executor built for a smaller capacity than the plan was admitted with
    let mut r = Recorder { log: vec![], stop_after: None, fail_on: None };
    assert_eq!(
        drive(PromptPlan::new(&tokens, ResumePoint::START, None, PlanLimits::new(o, 8192)).unwrap(), 4096, &mut r),
        Err(DriveError::Contract("batched chunk exceeds the admitted capacity"))
    );
    assert!(r.log.is_empty());
}
