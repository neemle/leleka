//! The parity corpus of the main smoke: every line of `LELEKA_SMOKE_PROMPTS` is tokenized with the verified
//! tokenizer, served greedily for `LELEKA_SMOKE_MAX_NEW` tokens (default 64) and printed as ids so the Original
//! can be run on the same ids.
#[cfg(all(test, target_arch = "x86_64"))]
use super::original_serve_arms;
use super::{ServeError, ServeRequest, Smoke, Tokenizer, agent_sampler, env, env_or, report_timing};
use crate::qwen_forward::{
    original_serve_engine::ServeOutcome,
    original_serve_request::{RequestSampling, original_stop_tokens},
};

/// One corpus line: its ids and the forced text (teacher forcing) of the quality gate, if any.
struct Line {
    index: usize,
    ids: Vec<u32>,
    truth: Option<Vec<i32>>,
    forced_passes: usize,
    max_new: usize,
}
/// One timed pass over a line.
struct Pass {
    out: Vec<i32>,
    first: Option<std::time::Duration>,
    total: std::time::Duration,
    served: Result<ServeOutcome, ServeError>,
}
fn joined<T: ToString>(items: &[T], separator: &str) -> String {
    items.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(separator)
}
/// LELEKA_SMOKE_PROMPT_IDS: a file of comma-separated token IDs, one prompt per line, instead of the text lines
fn arm_prompts(tokenizer: &Tokenizer, text: &str) -> Vec<Vec<u32>> {
    match env::var_os("LELEKA_SMOKE_PROMPT_IDS") {
        Some(ids) => std::fs::read_to_string(ids)
            .expect("prompt id file unreadable")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split(',').map(|t| t.trim().parse().expect("token id")).collect())
            .collect(),
        None => text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| tokenizer.encode(l, true).expect("corpus tokenization failed"))
            .collect(),
    }
}
fn arm_order(prompts: usize) -> Vec<usize> {
    env::var("LELEKA_SMOKE_ORDER")
        .map(|v| v.split(',').map(|t| t.trim().parse().expect("LELEKA_SMOKE_ORDER: indices")).collect())
        .unwrap_or_else(|_| (0..prompts).collect())
}
/// LELEKA_SMOKE_FORCE_DIR=dir (quality gate): `dir/c<index>.truth` is the comma-separated
/// token list of this prompt followed by the tokens another engine produced for it. The first
/// LELEKA_SMOKE_FORCE_PASSES (default 1) passes of this prompt decode along that text (teacher forcing: the
/// picks are replaced by the text's tokens, the logits and the `LELEKA_TRACE_LOGPROBS` rows are the port's own);
/// later passes are free. A forced pass produces exactly the forced tokens.
fn forced_truth(index: usize, ids: &[u32]) -> Option<Vec<i32>> {
    env::var_os("LELEKA_SMOKE_FORCE_DIR").and_then(|dir| {
        let file = std::path::Path::new(&dir).join(format!("c{index}.truth"));
        let text = std::fs::read_to_string(&file).ok()?;
        let sequence: Vec<i32> = text.trim().split(',').map(|t| t.trim().parse().expect("forced token id")).collect();
        assert!(
            sequence.len() > ids.len() && sequence[..ids.len()].iter().zip(ids).all(|(a, &b)| *a == b as i32),
            "{}: the forced sequence must start with the tokenized prompt and extend it",
            file.display()
        );
        Some(sequence)
    })
}
impl Smoke<'_, '_> {
    /// Runs the corpus when `LELEKA_SMOKE_PROMPTS` is set; true when it ran the arms, which ends the smoke.
    pub(super) fn corpus(&mut self) -> bool {
        let Some(path) = env::var_os("LELEKA_SMOKE_PROMPTS") else { return false };
        let max_new: usize = env_or("LELEKA_SMOKE_MAX_NEW", 64);
        let text = std::fs::read_to_string(path).expect("prompt corpus unreadable");
        // LELEKA_SMOKE_REPEAT serves every prompt N times (default 1) so warm timings are visible next to the
        // first request.
        let repeat: usize = env_or("LELEKA_SMOKE_REPEAT", 1).max(1);
        // LELEKA_SMOKE_ARMS (see backend_original_serve_arms.rs): first-request A/B of the expert tier's policies; each
        // prompt of LELEKA_SMOKE_ORDER (default: file order) is served once per arm from a first-request tier state,
        // LELEKA_SMOKE_REPEAT times over the whole order. Replaces the plain corpus loop.
        if let Ok(arms) = env::var("LELEKA_SMOKE_ARMS") {
            self.arms_corpus(&arms, &text, max_new, repeat);
            return true;
        }
        self.plain_corpus(&text, max_new, repeat);
        false
    }
    fn arms_corpus(&mut self, arms: &str, text: &str, max_new: usize, repeat: usize) {
        let arms = original_serve_arms::parse_arms(arms);
        let prompts = arm_prompts(self.tokenizer, text);
        let order = arm_order(prompts.len());
        let min_p: f32 = env_or("LELEKA_SMOKE_MIN_P", 0.0);
        for rep in 0..repeat {
            for (k, &index) in order.iter().enumerate() {
                if rep == 0 {
                    let ids = &prompts[index];
                    eprintln!("DBG corpus {index} prompt_ids ({}): {}", ids.len(), joined(ids, ","));
                }
                self.arm_prompt(&arms, (index, prompts[index].as_slice()), (k + rep, rep), (max_new, min_p));
            }
        }
    }
    /// Serves one prompt once per arm; `turn` is the position in the order plus the repetition.
    fn arm_prompt(
        &mut self,
        arms: &[original_serve_arms::ArmSpec],
        (index, ids): (usize, &[u32]),
        (turn, rep): (usize, usize),
        (max_new, min_p): (usize, f32),
    ) {
        for arm in original_serve_arms::arms_for(arms, turn) {
            let stop = original_stop_tokens(self.eos);
            let request = ServeRequest::greedy(ids.iter().map(|&t| t as i32).collect(), max_new, 7, min_p, stop);
            let tag = format!("p{index} rep{rep}");
            let note = format!("prompt={}", ids.len());
            original_serve_arms::serve_arm(&mut self.stack, &arm, &request, &tag, &note);
        }
    }
    /// LELEKA_SPEC_ARMS (see OriginalServeSettings::arms_from_environment): pass p of prompt i is served by arm
    /// (p + i) % arms, so a prompt meets every arm (LELEKA_SMOKE_REPEAT = arms x repetitions) in a rotated order.
    fn plain_corpus(&mut self, text: &str, max_new: usize, repeat: usize) {
        let spec_arms = self.stack.spec_arms();
        for (index, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let line = self.corpus_line(index, line, max_new);
            for pass in 0..repeat {
                self.corpus_pass(&line, pass, &spec_arms);
            }
        }
    }
    fn corpus_line(&self, index: usize, line: &str, max_new: usize) -> Line {
        // `@file:PATH` stands for the whole content of that file (a source file to rewrite: code with its newlines)
        let file_text;
        let line = match line.trim().strip_prefix("@file:") {
            Some(path) => {
                file_text = std::fs::read_to_string(path.trim()).expect("@file prompt unreadable");
                file_text.as_str()
            }
            None => line,
        };
        // LELEKA_SMOKE_CHAT=1: each line is one user turn of a Qwen chat (thinking off), the shape an agent request has
        // (a turn checkpoint at the last <|im_start|>, a resume on the repeated pass).
        let chat = env::var("LELEKA_SMOKE_CHAT").is_ok_and(|v| v == "1");
        let turn = if chat {
            format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", line.trim())
        } else {
            line.to_owned()
        };
        let ids = self.tokenizer.encode(&turn, true).expect("corpus tokenization failed");
        eprintln!("DBG corpus {index} prompt_ids ({}): {}", ids.len(), joined(&ids, ","));
        let truth = forced_truth(index, &ids);
        let forced_passes: usize = env_or("LELEKA_SMOKE_FORCE_PASSES", 1);
        Line { index, ids, truth, forced_passes, max_new }
    }
    fn corpus_request(&self, ids: &[u32], max_new: usize) -> ServeRequest {
        let min_p: f32 = self.stack.spec_arm_min_p().unwrap_or_else(|| env_or("LELEKA_SMOKE_MIN_P", 0.0));
        // LELEKA_SMOKE_SAMPLED=1: the corpus is served with the sampling head and a penalty window (an agent-style
        // request: temperature 0.7, top-k 20, top-p 0.95, repeat penalty 1.1 over 64, fixed seed) instead of greedy.
        let sampled = env::var("LELEKA_SMOKE_SAMPLED").is_ok_and(|v| v == "1");
        let sampler = agent_sampler();
        ServeRequest::new(
            ids.iter().map(|&t| t as i32).collect(),
            max_new,
            RequestSampling {
                plan: sampled.then_some(&sampler),
                entropy: 7,
                path: crate::qwen_forward::original_serve_config::sampler_path_in(
                    &crate::settings::Settings::from_environment(),
                ),
            },
            min_p,
            original_stop_tokens(self.eos),
        )
    }
    fn timed_serve(&mut self, request: &ServeRequest) -> Pass {
        let started = std::time::Instant::now();
        let mut first: Option<std::time::Duration> = None;
        let mut out = Vec::new();
        let served = self.stack.serve(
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
        Pass { out, first, total: started.elapsed(), served }
    }
    fn corpus_pass(&mut self, line: &Line, pass: usize, spec_arms: &[String]) {
        let (index, ids) = (line.index, &line.ids);
        if !spec_arms.is_empty() {
            assert!(self.stack.select_spec_arm(&spec_arms[(pass + index) % spec_arms.len()]));
        }
        let forced = line.truth.as_ref().filter(|_| pass < line.forced_passes);
        crate::qwen_forward::quality_force::set(forced.cloned());
        eprintln!("DBG corpus {index} pass={pass} begin forced={}", forced.is_some());
        let max_new = forced.map_or(line.max_new, |t| t.len() - ids.len());
        let request = self.corpus_request(ids, max_new);
        let run = self.timed_serve(&request);
        crate::qwen_forward::quality_force::set(None);
        if let (Some(t), Ok(_)) = (forced, &run.served) {
            eprintln!(
                "DBG corpus {index} pass={pass} forced: produced {} of {} forced tokens, stopped as forced: {}",
                run.out.len(),
                t.len() - ids.len(),
                run.out.iter().zip(&t[ids.len()..]).all(|(a, b)| a == b)
            );
        }
        self.report_pass(line, pass, spec_arms.is_empty(), &run);
    }
    fn report_pass(&self, line: &Line, pass: usize, no_spec_arms: bool, run: &Pass) {
        let (index, out) = (line.index, &run.out);
        let outcome = match &run.served {
            Ok(outcome) => outcome,
            Err(e) => {
                eprintln!("DBG corpus {index} pass={pass} FAILED {e:?} health={:?}", self.stack.health());
                return;
            }
        };
        if pass == 0 && no_spec_arms {
            let output = joined(out, " ");
            eprintln!("DBG corpus {index} output ({} tokens, rounds {}): {output}", out.len(), outcome.rounds);
        } else {
            eprintln!(
                "DBG corpus {index} output pass={pass} arm={} ({} tokens, rounds {}): {}",
                self.stack.spec_arm(),
                out.len(),
                outcome.rounds,
                joined(out, " ")
            );
        }
        self.report_timing_line(line, pass, run, outcome.rounds);
        report_timing(&self.stack, &format!("corpus {index} pass {pass}"), out.len());
    }
    fn report_timing_line(&self, line: &Line, pass: usize, run: &Pass, rounds: usize) {
        let out = &run.out;
        let ttft = run.first.unwrap_or(run.total);
        let decode_s = (run.total - ttft).as_secs_f64();
        let decode_tps = if out.len() > 1 && decode_s > 0.0 { (out.len() - 1) as f64 / decode_s } else { 0.0 };
        eprintln!(
            "DBG corpus {} timing pass={pass} arm={} prompt={} produced={} rounds={rounds} ttft_ms={:.1} \
             total_ms={:.1} decode_tok_s={:.2}",
            line.index,
            self.stack.spec_arm(),
            line.ids.len(),
            out.len(),
            ttft.as_secs_f64() * 1e3,
            run.total.as_secs_f64() * 1e3,
            decode_tps
        );
    }
}
