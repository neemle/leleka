//! Run-time tuning of the Original serve path: the settings an operator changes on a running engine, which reopens the serve
//! stack (not the weights, the CUDA context or the KAR binding) with new values. `docs/deploy.md`, "Changing the runtime settings".
//!
//! The document is a JSON object whose members are all optional; an absent member keeps its current value. What can change without
//! reloading the model: the context length, the prefill chunk, the resident K/V window, the prefix cache (host RAM budget, request-end
//! checkpoints, block, retention), the CPU expert workers (1..=15, the native pool's limit) and the draft-probability floor. What cannot:
//! the VRAM budget (fixed when the CUDA context is created) and the resident K/V window (`kv_resident`, configured once per process,
//! live job 9r1); those take a restart (`leleka up`).
use crate::backend::{OriginalServeOptions, PrefixCacheOptions, PrefixTail};
use serde::Deserialize;
use serde_json::{Value, json};

/// The admitted prefill chunk sizes of the Original path (`OriginalServeOptions::validate`).
const CAPACITIES: [usize; 8] = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192];
/// QSA K/V cells per layer kept in VRAM when `--kv-resident` is not given.
const DEFAULT_KV_RESIDENT: usize = 32_768;
/// The context ceiling of the Original serve path.
pub const MAX_CONTEXT_TOKENS: u32 = 262_144;

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Tuning {
    /// Tokens of context the engine serves (prompt plus output of one request).
    pub context_tokens: Option<u32>,
    /// Prompt chunk of the batched prefill; also the default prefix-cache block.
    pub prefill_capacity: Option<usize>,
    /// QSA K/V cells kept in VRAM per layer (0 = the whole context; at least 20480 otherwise). Fixed for the life of the process:
    /// only the value already in force is accepted; a different one needs a restart.
    pub kv_resident: Option<usize>,
    /// Host-RAM budget of the prefix cache: `"auto"`, `"off"` (or `"0"`), or a size in MiB.
    pub prefix_cache_mib: Option<String>,
    /// Request-end checkpoints: `"off"`, `"prompt"` or `"reply"`.
    pub prefix_cache_tail: Option<String>,
    /// Tokens per prefix block and chunk-grid step (a multiple of 256; 0 = the prefill chunk).
    pub prefix_cache_block: Option<usize>,
    /// Minutes an unused cached session is kept (0 = no time limit).
    pub prefix_retention_min: Option<u64>,
    /// CPU expert workers (1..=15: the native pool refuses more).
    pub cpu_workers: Option<i32>,
    /// Draft-probability floor of a speculative window (0..=1).
    pub spec_min_p: Option<f32>,
}

impl Tuning {
    pub fn parse(text: &str) -> Result<Tuning, String> {
        let tuning: Tuning =
            serde_json::from_str(text).map_err(|error| format!("invalid settings document: {error}"))?;
        if tuning == Tuning::default() {
            return Err(
                "the settings document changes nothing (members: context_tokens, prefill_capacity, kv_resident, \
                prefix_cache_mib, prefix_cache_tail, prefix_cache_block, prefix_retention_min, cpu_workers, spec_min_p)"
                    .into(),
            );
        }
        Ok(tuning)
    }

    /// Apply to the current options and context; returns the names of the members that changed value. Nothing is modified on error.
    pub fn apply(
        &self,
        options: &mut OriginalServeOptions,
        context_tokens: &mut u32,
    ) -> Result<Vec<&'static str>, String> {
        let mut applied = Applied { next: options.clone(), context: *context_tokens, changed: Vec::new() };
        self.apply_context(&mut applied)?;
        self.apply_capacity(&mut applied)?;
        self.check_kv_resident(&applied)?;
        self.apply_workers(&mut applied)?;
        self.apply_spec_min_p(&mut applied)?;
        self.apply_prefix(&mut applied)?;
        // a block larger than the (possibly new) prefill chunk is refused by the stack;
        // catch it here with a clear message
        let chunk = applied.next.prefill_capacity.unwrap_or(2048);
        if let Some(prefix) = &applied.next.prefix_cache {
            if prefix.block_tokens > chunk {
                return Err(format!(
                    "prefix_cache_block {} is larger than the prefill chunk {chunk}",
                    prefix.block_tokens
                ));
            }
        }
        applied.next.validate_for_tuning()?;
        *options = applied.next;
        *context_tokens = applied.context;
        Ok(applied.changed)
    }

    fn apply_context(&self, applied: &mut Applied) -> Result<(), String> {
        if let Some(tokens) = self.context_tokens {
            if !(1..=MAX_CONTEXT_TOKENS).contains(&tokens) {
                return Err(format!("context_tokens must be 1..={MAX_CONTEXT_TOKENS}"));
            }
            if tokens != applied.context {
                applied.changed.push("context_tokens");
            }
            applied.context = tokens;
        }
        Ok(())
    }

    fn apply_capacity(&self, applied: &mut Applied) -> Result<(), String> {
        if let Some(capacity) = self.prefill_capacity {
            if !CAPACITIES.contains(&capacity) {
                return Err(format!("prefill_capacity must be one of {CAPACITIES:?}"));
            }
            if Some(capacity) != applied.next.prefill_capacity {
                applied.changed.push("prefill_capacity");
            }
            applied.next.prefill_capacity = Some(capacity);
        }
        Ok(())
    }

    fn check_kv_resident(&self, applied: &Applied) -> Result<(), String> {
        if let Some(cells) = self.kv_resident {
            if cells != 0 && cells < 20_480 {
                return Err("kv_resident must be 0 (the whole context) or at least 20480".into());
            }
            let in_force = applied.next.kv_resident.unwrap_or(DEFAULT_KV_RESIDENT);
            if cells != in_force {
                return Err(format!(
                    "kv_resident is fixed for the life of the process (now {in_force}); \
                     change it with a restart (`leleka up --kv-resident`)"
                ));
            }
        }
        Ok(())
    }

    fn apply_workers(&self, applied: &mut Applied) -> Result<(), String> {
        if let Some(workers) = self.cpu_workers {
            if !(1..=15).contains(&workers) {
                return Err("cpu_workers must be 1..=15 (the native expert pool refuses more)".into());
            }
            if Some(workers) != applied.next.cpu_workers {
                applied.changed.push("cpu_workers");
            }
            applied.next.cpu_workers = Some(workers);
        }
        Ok(())
    }

    fn apply_spec_min_p(&self, applied: &mut Applied) -> Result<(), String> {
        if let Some(p) = self.spec_min_p {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err("spec_min_p must be within 0..=1".into());
            }
            if p != applied.next.spec_min_p {
                applied.changed.push("spec_min_p");
            }
            applied.next.spec_min_p = p;
        }
        Ok(())
    }

    fn apply_prefix(&self, applied: &mut Applied) -> Result<(), String> {
        let touches_prefix = self.prefix_cache_mib.is_some()
            || self.prefix_cache_tail.is_some()
            || self.prefix_cache_block.is_some()
            || self.prefix_retention_min.is_some();
        if !touches_prefix {
            return Ok(());
        }
        let before = applied.next.prefix_cache.clone();
        let prefix = self.prefix_members(before.clone().unwrap_or_default())?;
        let off = prefix.budget_bytes == Some(0);
        applied.next.prefix_cache = if off { None } else { Some(prefix) };
        if applied.next.prefix_cache != before {
            self.note_prefix_members(&mut applied.changed);
        }
        Ok(())
    }

    /// The prefix options with the members the document names replaced.
    fn prefix_members(&self, mut prefix: PrefixCacheOptions) -> Result<PrefixCacheOptions, String> {
        if let Some(text) = &self.prefix_cache_mib {
            prefix.budget_bytes = prefix_budget(text)?;
        }
        if let Some(tail) = &self.prefix_cache_tail {
            prefix.tail = prefix_tail(tail)?;
        }
        if let Some(block) = self.prefix_cache_block {
            prefix.block_tokens = prefix_block(block)?;
        }
        if let Some(minutes) = self.prefix_retention_min {
            prefix.retention_s = Some(minutes.saturating_mul(60));
        }
        Ok(prefix)
    }

    fn note_prefix_members(&self, changed: &mut Vec<&'static str>) {
        for (given, name) in [
            (self.prefix_cache_mib.is_some(), "prefix_cache_mib"),
            (self.prefix_cache_tail.is_some(), "prefix_cache_tail"),
            (self.prefix_cache_block.is_some(), "prefix_cache_block"),
            (self.prefix_retention_min.is_some(), "prefix_retention_min"),
        ] {
            if given {
                changed.push(name);
            }
        }
    }
}

/// The working copy of an `apply`: nothing reaches the caller's options until every member passed.
struct Applied {
    next: OriginalServeOptions,
    context: u32,
    changed: Vec<&'static str>,
}

/// The request-end checkpoint mode named by the document.
fn prefix_tail(tail: &str) -> Result<PrefixTail, String> {
    match tail {
        "off" => Ok(PrefixTail::Off),
        "prompt" => Ok(PrefixTail::Prompt),
        "reply" => Ok(PrefixTail::Reply),
        _ => Err("prefix_cache_tail must be off, prompt or reply".into()),
    }
}

/// The prefix block size named by the document: a multiple of 256, at most 8192.
fn prefix_block(block: usize) -> Result<usize, String> {
    if block % 256 != 0 || block > 8192 {
        return Err("prefix_cache_block must be a multiple of 256, at most 8192 (0 = the prefill chunk)".into());
    }
    Ok(block)
}

/// The host-RAM budget of the prefix cache: `"auto"`, `"off"` (or `"0"`), or a size in MiB.
fn prefix_budget(text: &str) -> Result<Option<u64>, String> {
    Ok(match text.trim().to_ascii_lowercase().as_str() {
        "auto" => None,
        "off" | "0" => Some(0),
        mib => Some(
            mib.parse::<u64>()
                .ok()
                .filter(|m| *m <= 1 << 30)
                .ok_or("prefix_cache_mib must be \"auto\", \"off\" or a size in MiB")?
                << 20,
        ),
    })
}

/// The reported name of a request-end checkpoint mode.
fn tail_name(tail: &PrefixTail) -> &'static str {
    match tail {
        PrefixTail::Off => "off",
        PrefixTail::Prompt => "prompt",
        PrefixTail::Reply => "reply",
    }
}

/// The prefix-cache members of the reported settings.
fn describe_prefix(p: &PrefixCacheOptions, prefix_budget_bytes: Option<u64>) -> Value {
    json!({
        "budget_mib": prefix_budget_bytes.map(|b| b >> 20),
        "requested": p.budget_bytes.map_or(json!("auto"), |b| json!(b >> 20)),
        "tail": tail_name(&p.tail),
        "block_tokens": p.block_tokens,
        "retention_min": p.retention_s.map_or(60, |s| s / 60),
    })
}

/// The settings an engine reports (`telemetry.settings`, the reply of a reconfigure).
pub fn describe(
    options: &OriginalServeOptions,
    context_tokens: u32,
    cpu_workers_effective: i32,
    prefix_budget_bytes: Option<u64>,
) -> Value {
    let prefix = options.prefix_cache.as_ref().map(|p| describe_prefix(p, prefix_budget_bytes));
    json!({
        "context_tokens": context_tokens,
        "prefill_capacity": options.prefill_capacity.unwrap_or(2048),
        "kv_resident": options.kv_resident.unwrap_or(DEFAULT_KV_RESIDENT),
        "cpu_workers": cpu_workers_effective,
        "spec_min_p": options.spec_min_p,
        "prefix_cache": prefix,
        "conversation_cache": options.prompt_cache,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> (OriginalServeOptions, u32) {
        let options = OriginalServeOptions {
            prefix_cache: Some(PrefixCacheOptions {
                tail: PrefixTail::Off,
                budget_bytes: None,
                block_tokens: 0,
                retention_s: None,
            }),
            ..OriginalServeOptions::default()
        };
        (options, 262_144)
    }

    #[test]
    fn an_empty_or_unknown_document_is_refused() {
        assert!(Tuning::parse("{}").is_err());
        assert!(Tuning::parse("{\"context\": 5}").unwrap_err().contains("unknown field"));
        assert!(Tuning::parse("not json").is_err());
    }

    #[test]
    fn values_apply_and_the_changed_members_are_named() {
        let (mut options, mut context) = base();
        let tuning = Tuning::parse(r#"{"context_tokens":65536,"prefix_cache_tail":"reply","prefix_cache_mib":"20480","prefill_capacity":8192,"prefix_cache_block":8192,"prefix_retention_min":30,"cpu_workers":8,"spec_min_p":0.5}"#).unwrap();
        let changed = tuning.apply(&mut options, &mut context).unwrap();
        assert_eq!(context, 65_536);
        assert_eq!(options.prefill_capacity, Some(8192));
        assert_eq!(options.cpu_workers, Some(8));
        assert_eq!(options.spec_min_p, 0.5);
        let prefix = options.prefix_cache.as_ref().unwrap();
        assert_eq!(
            (prefix.tail, prefix.budget_bytes, prefix.block_tokens, prefix.retention_s),
            (PrefixTail::Reply, Some(20_480 << 20), 8192, Some(1800))
        );
        for name in [
            "context_tokens",
            "prefill_capacity",
            "cpu_workers",
            "spec_min_p",
            "prefix_cache_mib",
            "prefix_cache_tail",
            "prefix_cache_block",
            "prefix_retention_min",
        ] {
            assert!(changed.contains(&name), "{name} in {changed:?}");
        }
        // the same document again changes nothing
        assert!(tuning.apply(&mut options, &mut context).unwrap().is_empty());
    }

    #[test]
    fn invalid_values_change_nothing() {
        for bad in [
            r#"{"context_tokens":0}"#,
            r#"{"context_tokens":300000}"#,
            r#"{"prefill_capacity":5000}"#,
            r#"{"kv_resident":1000}"#,
            r#"{"kv_resident":0}"#, // fixed per process: only the value in force is accepted
            r#"{"cpu_workers":0}"#,
            r#"{"cpu_workers":16}"#,
            r#"{"spec_min_p":1.5}"#,
            r#"{"prefix_cache_tail":"always"}"#,
            r#"{"prefix_cache_mib":"lots"}"#,
            r#"{"prefix_cache_block":300}"#,
            r#"{"prefix_cache_block":8192}"#, // larger than the default 2048 chunk
        ] {
            let (mut options, mut context) = base();
            let before = (options.clone().prefill_capacity, context);
            let result = Tuning::parse(bad).and_then(|t| t.apply(&mut options, &mut context));
            assert!(result.is_err(), "{bad}");
            assert_eq!((options.prefill_capacity, context), before, "{bad} must change nothing");
        }
    }

    #[test]
    fn the_resident_kv_window_is_accepted_only_at_the_value_in_force() {
        let (mut options, mut context) = base();
        let changed = Tuning::parse(r#"{"kv_resident":32768,"context_tokens":100000}"#)
            .unwrap()
            .apply(&mut options, &mut context)
            .unwrap();
        assert_eq!(changed, vec!["context_tokens"]);
        options.kv_resident = Some(40_960);
        assert!(
            Tuning::parse(r#"{"kv_resident":32768}"#)
                .unwrap()
                .apply(&mut options, &mut context)
                .unwrap_err()
                .contains("restart")
        );
        assert!(
            Tuning::parse(r#"{"kv_resident":40960,"prefill_capacity":4096}"#)
                .unwrap()
                .apply(&mut options, &mut context)
                .is_ok()
        );
    }

    #[test]
    fn the_prefix_cache_can_be_switched_off_and_back_on() {
        let (mut options, mut context) = base();
        Tuning::parse(r#"{"prefix_cache_mib":"off"}"#).unwrap().apply(&mut options, &mut context).unwrap();
        assert!(options.prefix_cache.is_none());
        let changed = Tuning::parse(r#"{"prefix_cache_mib":"auto","prefix_cache_tail":"prompt"}"#)
            .unwrap()
            .apply(&mut options, &mut context)
            .unwrap();
        assert_eq!(options.prefix_cache.as_ref().unwrap().tail, PrefixTail::Prompt);
        assert!(changed.contains(&"prefix_cache_mib"));
    }

    #[test]
    fn describe_reports_the_defaults_the_engine_applies() {
        let (options, context) = base();
        let doc = describe(&options, context, 16, Some(13 << 30));
        assert_eq!(doc["prefill_capacity"], 2048);
        assert_eq!(doc["kv_resident"], 32768);
        assert_eq!(doc["prefix_cache"]["requested"], "auto");
        assert_eq!(doc["prefix_cache"]["budget_mib"], 13 * 1024);
        assert_eq!(doc["prefix_cache"]["retention_min"], 60);
    }
}
