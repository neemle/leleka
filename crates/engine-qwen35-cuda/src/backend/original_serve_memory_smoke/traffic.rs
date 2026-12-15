//! The mixed traffic of the soak and the leak scenarios: sessions that grow by tool turns, big prompts,
//! unshared prompts, cancels and requests the governor must refuse.
use super::{Admission, Mem, RequestShape, ServeError};

/// What the traffic has done so far.
#[derive(Default)]
pub(super) struct Tally {
    pub(super) served: usize,
    pub(super) cancelled: usize,
    pub(super) refused: usize,
    pub(super) bigs: usize,
    pub(super) fresh: usize,
}
/// One request of a mixed workload: its kind (`normal`, `cancel`, `big` ...) and its index.
#[derive(Clone, Copy)]
pub(super) struct TrafficRequest<'a> {
    pub(super) kind: &'a str,
    pub(super) request_index: usize,
}
impl Mem<'_, '_> {
    /// `n` sessions that share the system text and each start their own task.
    pub(super) fn sessions(&mut self, n: usize) -> Vec<Vec<u32>> {
        (0..n)
            .map(|s| {
                let mut p = self.system.clone();
                p.extend(self.tok(&format!("<|im_start|>user\nTask {s}: fix the failing tests.\n")));
                p.extend(self.filler(1, 1500));
                p
            })
            .collect()
    }
    /// A request that cannot fit the pinned K/V image: refused up front, nothing allocated; with `serve` the
    /// engine is also asked and must refuse it as well.
    pub(super) fn overlong(&mut self, i: usize, refused: &mut usize, serve: bool) {
        let prompt_len = self.max_context + 16;
        let shape =
            RequestShape { prompt_tokens: prompt_len as u64, max_new_tokens: 16, max_context: self.max_context as u64 };
        match self.governor.admit(&shape) {
            Admission::Refuse(r) if r.status == 400 => *refused += 1,
            other => self.failed.push(format!("overlong {i} not refused with 400: {other:?}")),
        }
        if serve {
            let prompt = vec![1u32; prompt_len];
            match self.serve(&prompt, 16, None, None) {
                Err(ServeError::Refused(_)) => {}
                other => self.failed.push(format!("overlong {i} reached the engine: {:?}", other.map(|o| o.0.len()))),
            }
        }
    }
    /// A prompt of about `target` tokens.
    pub(super) fn big(&mut self, i: usize, target: usize, served: &mut usize) {
        let prompt = self.prompt_for(&format!("<|im_start|>user\nBig {i}.\n"), 1, target);
        match self.serve(&prompt, 8, None, None) {
            Ok(_) => *served += 1,
            Err(e) => self.failed.push(format!("big {i}: {e:?}")),
        }
    }
    /// An unshared session: its own task text, 8k..30k tokens, never seen again.
    pub(super) fn fresh(&mut self, req: usize, served: &mut usize) {
        let size = 8000 + (self.rng.next() as usize % 22_000);
        let mut prompt = self.tok(&format!(
            "<|im_start|>system\nIndependent agent {req}.<|im_end|>\n<|im_start|>user\nUnshared task {req}.\n"
        ));
        let size = size.min(self.max_context.saturating_sub(2000));
        prompt.extend(self.filler((req % 2) as u8, size));
        prompt.extend(self.tok("<|im_end|>\n<|im_start|>assistant\n"));
        match self.serve(&prompt, 12, None, None) {
            Ok(_) => *served += 1,
            Err(e) => self.failed.push(format!("fresh {req}: {e:?}")),
        }
    }
    /// A cancelled request (in the prefill probes or after the first round); a cancel that did not happen is fine.
    fn cancel_request(&mut self, i: usize, prompt: &[u32], cancelled: &mut usize) -> Result<(), ServeError> {
        let r = if i.is_multiple_of(2) {
            self.serve(prompt, 32, Some(3), None)
        } else {
            self.serve(prompt, 64, None, Some(1))
        };
        match r {
            Err(ServeError::Cancelled) => {
                *cancelled += 1;
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(e) => Err(e),
        }
    }
    /// The next turn of a session: a tool call and its response; `cancel` cuts the request short.
    pub(super) fn session_turn(&mut self, turn: TrafficRequest<'_>, session: &mut Vec<u32>, cap: usize, t: &mut Tally) {
        let TrafficRequest { kind, request_index: i } = turn;
        let grow = 300 + (self.rng.unit().powi(3) * 9000.0) as usize;
        let mut next = std::mem::take(session);
        next.extend(self.tok(
            "<tool_call>shell {\"cmd\": \"cargo test\"}</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n",
        ));
        next.extend(self.filler((i % 2) as u8, grow));
        next.extend(self.tok("\n</tool_response><|im_end|>\n<|im_start|>assistant\n"));
        if next.len() > cap {
            // keep sessions bounded: start over with a fresh task (prefix churn)
            next = self.system.clone();
            next.extend(self.tok(&format!("<|im_start|>user\nTask {i}.\n")));
            next.extend(self.filler(1, 1500));
        }
        let result = if kind == "cancel" {
            self.cancel_request(i, &next, &mut t.cancelled)
        } else {
            self.serve(&next, 12, None, None).map(|_| t.served += 1)
        };
        if let Err(e) = result {
            self.failed.push(format!("{kind} {i}: {e:?}"));
        }
        *session = next;
    }
}
