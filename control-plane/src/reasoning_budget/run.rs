//! Moved out of the parent module by STRA-338: fn run.

#[allow(unused_imports)]
use super::*;

/// The generation loop of `Service.run`. `cancel` is polled where Python reads `cancel.is_set()`.
pub fn run<E: TokenEngine, C: TokenCodec>(
    engine: &mut E,
    codec: &C,
    request: &RunRequest<'_>,
    cancel: &dyn Fn() -> bool,
) -> Result<Run, String> {
    let mut budget = if request.thinking {
        request.budget
    } else {
        None
    };
    let mut scan = ReasoningScan {
        reasoning: request.thinking,
        held: String::new(),
    };
    let mut detok = Utf8Stream::default();
    let (mut prompt, mut thought, mut n) = (request.prompt.to_vec(), 0u64, 0usize);
    let mut finish = Finish::Length;
    let (mut raw_ids, mut text, mut wrapped_after) = (Vec::new(), String::new(), None);
    loop {
        let mut segment = Vec::new();
        let mut wrap = false;
        {
            let tokens = engine.generate(&prompt, request.max_new.saturating_sub(n));
            for token in tokens {
                let token = token?;
                n += 1;
                if request.stop_ids.contains(&token) {
                    finish = Finish::Stop;
                    raw_ids.push(token);
                    break;
                }
                raw_ids.push(token);
                segment.push(token);
                let delta = detok.push(&codec.token_bytes(token));
                scan.feed(&delta);
                text.push_str(&delta);
                if budget.is_some() && scan.reasoning {
                    thought += 1;
                    // at a clean point: no tag held back, no character split across tokens
                    if thought >= budget.unwrap_or(u64::MAX)
                        && scan.held.is_empty()
                        && !detok.pending()
                    {
                        wrap = true;
                        break;
                    }
                }
            }
        }
        if !wrap || cancel() {
            break;
        }
        budget = None;
        let extra = codec.wrap_up_ids();
        if request
            .max_new
            .saturating_sub(n)
            .saturating_sub(extra.len())
            < 1
        {
            break; // no room left to answer: "length", as without a budget
        }
        wrapped_after = Some(thought);
        for &token in &extra {
            n += 1;
            raw_ids.push(token);
            let delta = detok.push(&codec.token_bytes(token));
            scan.feed(&delta);
            text.push_str(&delta);
        }
        prompt.extend_from_slice(&segment);
        prompt.extend_from_slice(&extra);
    }
    if cancel() {
        finish = Finish::Cancel;
    }
    Ok(Run {
        finish,
        completion_tokens: n,
        generated: raw_ids,
        wrapped_after,
        text,
    })
}
