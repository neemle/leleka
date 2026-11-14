//! Shared by the Original serve smokes: first-request A/B arms for the expert tier (static or adaptive residency, with
//! or without the prompt-routing seed `LELEKA_ORIGINAL_SERVE_SEED`) inside ONE process.
//!
//! An arm is a `+`-joined spec: `static` | `adaptive` (the adaptive tier's `adapt_every`, 0 for static) plus optional
//! `seed` / `seed=N` (max swaps), `keep=F` (resident credit), `usage=F` (the prompt's counts added to the adaptive
//! counts) and `every=N`. `static+seed`, `adaptive`, `static+seed=512+keep=1`. Before every request of an arm the stack
//! is put in a first-request state (`reset_expert_tier`: starting profile set, empty adaptive counts, fresh
//! controller), so a request never sees the placement an earlier request adapted; the arms of one prompt run back to
//! back, the order reversed on alternate prompts (ABBA drift balance).
use crate::qwen_forward::{original_serve_request::ServeRequest, original_serve_stack::OriginalServeStack};

#[derive(Clone, Debug)]
pub(super) struct ArmSpec {
    pub label: String,
    pub adapt_every: u32,
    pub seed_swaps: usize,
    pub keep: f32,
    pub usage: f32,
    pub decay: f32,
}

/// One `+`-joined arm spec.
fn parse_arm(label: &str) -> ArmSpec {
    let mut arm = ArmSpec { label: label.to_owned(), adapt_every: 0, seed_swaps: 0, keep: 0.0, usage: 0.0, decay: 1.0 };
    for token in label.split('+') {
        apply_token(&mut arm, label, token);
    }
    arm
}

/// One `name` or `name=value` token of an arm spec.
fn apply_token(arm: &mut ArmSpec, label: &str, token: &str) {
    let (name, value) = token.split_once('=').map_or((token, None), |(n, v)| (n, Some(v)));
    let num =
        |v: Option<&str>| v.map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("arm {label}: bad number in {token}")));
    match name {
        "static" => arm.adapt_every = 0,
        "adaptive" => arm.adapt_every = 4,
        "every" => arm.adapt_every = num(value).expect("every=N") as u32,
        "seed" => {
            arm.seed_swaps =
                num(value).map_or(crate::qwen_forward::original_serve_seed::DEFAULT_SEED_SWAPS, |n| n as usize)
        }
        "keep" => arm.keep = num(value).expect("keep=F") as f32,
        "usage" => arm.usage = num(value).expect("usage=F") as f32,
        "id" => {}
        "decay" => arm.decay = num(value).expect("decay=F") as f32,
        other => panic!("arm {label}: unknown token {other}"),
    }
}

/// `LELEKA_..._ARMS` text: comma-separated arm specs.
pub(super) fn parse_arms(text: &str) -> Vec<ArmSpec> {
    text.split(',').map(str::trim).filter(|s| !s.is_empty()).map(parse_arm).collect()
}

/// The arms of prompt number `k`: as listed, reversed on odd prompts.
pub(super) fn arms_for(arms: &[ArmSpec], k: usize) -> Vec<ArmSpec> {
    let mut seq = arms.to_vec();
    if k % 2 == 1 {
        seq.reverse();
    }
    seq
}

#[allow(dead_code)]
pub(super) struct ArmRun {
    pub tokens: Vec<i32>,
}

fn rate(hit: &[[u64; 3]], rounds: usize, which: usize) -> String {
    match hit.get(rounds.wrapping_sub(1)) {
        Some(m) if rounds > 0 => {
            let all = (m[0] + m[1] + m[2]).max(1) as f64;
            format!("{:.1}", 100.0 * m[which] as f64 / all)
        }
        _ => "na".to_owned(),
    }
}

/// What one timed serve of an arm produced.
struct TimedServe {
    out: Vec<i32>,
    rounds: usize,
    ttft: std::time::Duration,
    decode_tps: f64,
}

/// Serve `request` collecting the emitted tokens and the time to the first round.
fn timed_serve(stack: &mut OriginalServeStack<'_, '_>, arm: &ArmSpec, request: &ServeRequest, tag: &str) -> TimedServe {
    let started = std::time::Instant::now();
    let mut first: Option<std::time::Duration> = None;
    let mut out = Vec::new();
    let served = stack.serve(
        request,
        &mut |round| {
            if first.is_none() {
                first = Some(started.elapsed());
            }
            out.extend_from_slice(round);
            Ok(())
        },
        &mut || false,
    );
    let total = started.elapsed();
    let outcome =
        served.unwrap_or_else(|e| panic!("arm {} {tag} failed: {e:?} health={:?}", arm.label, stack.health()));
    let ttft = first.unwrap_or(total);
    let decode_s = (total - ttft).as_secs_f64();
    let decode_tps = if out.len() > 1 && decode_s > 0.0 { (out.len() - 1) as f64 / decode_s } else { 0.0 };
    TimedServe { out, rounds: outcome.rounds, ttft, decode_tps }
}

/// The prompt-routing seed of the last request as one token, `none` without a seed.
fn seed_note(stack: &OriginalServeStack<'_, '_>) -> String {
    stack.last_seed().map_or("none".to_owned(), |s| {
        format!("rows{}:swaps{}:plan{:.1}ms:queue{:.1}ms", s.rows, s.planned, s.plan_ms, s.queue_ms)
    })
}

/// The `DBG arm` line of one served arm; `reset` is (swaps restored, reset ms).
fn arm_line(
    stack: &OriginalServeStack<'_, '_>,
    (arm, tag, max_context_note): (&ArmSpec, &str, &str),
    run: &TimedServe,
    (restored, reset_ms): (usize, f64),
) -> String {
    let (prompt_ms, decode_ms) = stack.last_timing();
    let marks = stack.round_marks();
    let seed = seed_note(stack);
    let (produced, ttft_ms, decode_tps) = (run.out.len(), run.ttft.as_secs_f64() * 1e3, run.decode_tps);
    format!(
        "DBG arm {} {tag} {max_context_note} produced={produced} rounds={} ttft_ms={ttft_ms:.1} \
         prompt_ms={prompt_ms:.1} decode_ms={decode_ms:.1} decode_tok_s={decode_tps:.2} \
         vram%@4={} @8={} @16={} @32={} @all={} pcie%@8={} @all={} seed={seed} reset_swaps={restored} \
         reset_ms={reset_ms:.0} adaptations_total={}",
        arm.label,
        run.rounds,
        rate(&marks, 4, 0),
        rate(&marks, 8, 0),
        rate(&marks, 16, 0),
        rate(&marks, 32, 0),
        rate(&marks, marks.len(), 0),
        rate(&marks, 8, 1),
        rate(&marks, marks.len(), 1),
        stack.expert_tier_stats().map_or(0, |s| s.adaptations),
    )
}

/// The `DBG arm` and `DBG arm-output` lines of one served arm.
fn print_arm_lines(
    stack: &OriginalServeStack<'_, '_>,
    labels: (&ArmSpec, &str, &str),
    run: &TimedServe,
    reset: (usize, f64),
) {
    eprintln!("{}", arm_line(stack, labels, run, reset));
    eprintln!(
        "DBG arm-output {} {}: {}",
        labels.0.label,
        labels.1,
        run.out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ")
    );
}

/// Apply `arm`, bring the tier to a first-request state, serve `request` and print the `DBG arm` lines.
pub(super) fn serve_arm(
    stack: &mut OriginalServeStack<'_, '_>,
    arm: &ArmSpec,
    request: &ServeRequest,
    tag: &str,
    max_context_note: &str,
) -> ArmRun {
    {
        let tier = stack.expert_tier_mut();
        tier.adapt_every = arm.adapt_every;
        tier.seed_swaps = arm.seed_swaps;
        tier.seed_keep = arm.keep;
        tier.seed_usage = arm.usage;
        tier.seed_decay = arm.decay;
    }
    let reset_started = std::time::Instant::now();
    let restored = stack.reset_expert_tier().unwrap_or_else(|e| panic!("reset_expert_tier failed: {e:?}"));
    let reset_ms = reset_started.elapsed().as_secs_f64() * 1e3;
    let run = timed_serve(stack, arm, request, tag);
    print_arm_lines(stack, (arm, tag, max_context_note), &run, (restored, reset_ms));
    ArmRun { tokens: run.out }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_specs_name_the_adaptive_tier_and_the_seed() {
        let arms = parse_arms("static, static+seed ,adaptive+seed=512+keep=1.5+usage=0.25,every=8");
        assert_eq!(arms.len(), 4);
        assert_eq!((arms[0].adapt_every, arms[0].seed_swaps), (0, 0));
        assert_eq!(
            (arms[1].adapt_every, arms[1].seed_swaps),
            (0, crate::qwen_forward::original_serve_seed::DEFAULT_SEED_SWAPS)
        );
        assert_eq!((arms[2].adapt_every, arms[2].seed_swaps, arms[2].keep, arms[2].usage), (4, 512, 1.5, 0.25));
        assert_eq!(arms[3].adapt_every, 8);
        assert_eq!(arms_for(&arms, 0)[0].label, "static");
        assert_eq!(arms_for(&arms, 1)[0].label, "every=8");
    }

    #[test]
    fn the_hit_rate_of_the_first_rounds_needs_that_many_rounds() {
        let marks = [[1, 0, 9], [3, 0, 17], [6, 2, 22]];
        assert_eq!(rate(&marks, 2, 0), "15.0");
        assert_eq!(rate(&marks, 3, 1), "6.7");
        assert_eq!(rate(&marks, 8, 0), "na");
        assert_eq!(rate(&[], 0, 0), "na");
    }
}
