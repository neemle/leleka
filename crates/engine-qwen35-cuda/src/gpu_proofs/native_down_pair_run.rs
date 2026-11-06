//! Runs a `Proof` on the one loaded owner: generation, ordered teardown, the cleanup artifacts that survive a
//! failed generation, and the assertions that follow every attempted teardown.
use super::*;
use crate::qwen_forward::owner_wall_profile::{self, Sample};

const SCOPE: &str =
    "six fixed producer categories during actual owner generation; excludes loading, preload and helper";
const WALL_COUNTS: &str =
    "attempted mixed scalar/group/role/drain invocations, including errors; not products or tokens";
const WALL_OVERHEAD: &str = "one Instant pair and bounded TLS accounting per armed invocation; \
    diagnostic run has instrumentation overhead";

fn counters_json(c: &OwnerCounters) -> Value {
    json!({"actual_queued_shared_tail_rows":c.shared_tail_rows,"actual_mtp_input_completions":c.mtp_input,
        "actual_compact_head_completions":c.compact_head,"actual_gr_batch_inject_completions":c.gr_batch,
        "actual_lru_index":{"victim_lookups":c.lru.0,"metadata_updates":c.lru.1,"removals":c.lru.2,
            "metadata_bytes":c.lru_metadata_bytes},
        "actual_router_scratch_rows":c.router_rows,
        "actual_router_scratch_reuses":c.router_rows.map(|rows| rows.saturating_sub(1))})
}
/// The keys of `extra` added to the object `base`.
pub(super) fn merged(mut base: Value, extra: Value) -> Value {
    let (Some(target), Some(source)) = (base.as_object_mut(), extra.as_object()) else {
        panic!("JSON objects required")
    };
    target.extend(source.iter().map(|(key, value)| (key.clone(), value.clone())));
    base
}
/// The witness keys of the teardown added to the object `base`.
pub(super) fn with_counters(base: Value, td: &Teardown) -> Value {
    merged(base, counters_json(&td.head.counters))
}
fn sample_json(sample: &Sample) -> Value {
    json!({"label":sample.label,"attempted_scope_count":sample.count,
        "inclusive_owner_wall_ns":sample.total_ns,"max_scope_ns":sample.max_ns})
}
fn owner_wall_json(root: &std::path::Path, hardware: &Value, td: &Teardown, bounds: Option<(Value, Value)>) -> Value {
    let wall = &td.owner_wall;
    let rows = wall.as_ref().ok().map(|samples| samples.iter().map(sample_json).collect::<Vec<_>>());
    let (before, after) = bounds.unzip();
    json!({"schema":1,"valid":wall.is_ok(),"error":wall.as_ref().err(),"rows":rows,
        "metadata":hardware,"owner_output_directory":root,"cache_before":before,"cache_after":after,
        "scope":SCOPE,"drained_after_all_attempted_teardown":true,"counts":WALL_COUNTS,
        "clock":"inclusive CPU owner wall with existing completion waits; not GPU service time",
        "nested_totals_not_additive":true,"complete_request_accounting":false,"overhead":WALL_OVERHEAD,
        "additional_cuda_calls":0,"additional_tensor_reads":0,"performance_acceptance":false})
}
fn cleanup_json(td: &Teardown, generation_succeeded: bool) -> Value {
    let h = &td.head;
    let base = json!({"oracle_disabled":h.oracle_disabled,"moe_closed":h.moe_closed,
        "dense_closed":h.dense_closed,"synchronized":td.synchronized,"allocated":td.allocated,
        "context_closed":td.context_closed,"generation_succeeded":generation_succeeded,
        "actual_pinned_profile":h.facts.json});
    with_counters(base, td)
}
/// The artifacts that are written even when the generation failed.
fn save_cleanup<P: Proof>(root: &std::path::Path, hardware: &Value, td: &Teardown, report: Option<&P::Report>) {
    let bounds = report.map(P::cache_bounds);
    save(root, "OWNER-WALL.json", &owner_wall_json(root, hardware, td, bounds));
    if let Some(r) = &td.bank_after {
        save(root, "BANK-COPIES.json", &bank_json(r));
    }
    save(root, "CLEANUP.json", &cleanup_json(td, report.is_some()));
}
/// Synchronizes and closes the Context, then releases the binding and drains the owner wall profile.
fn seal(
    head: Witnessed,
    context: Rc<leleka_cuda_driver::Context<'_>>,
    binding: ModelBinding,
    inherited: InheritedKarArchive,
) -> Teardown {
    let synchronized = context.synchronize().is_ok();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(c) => Some(c.close()),
        Err(c) => {
            drop(c);
            None
        }
    };
    let bank_after = binding.resident_expert_source_report().ok().flatten();
    drop(binding);
    drop(inherited);
    let owner_wall = owner_wall_profile::drain();
    let context_closed = matches!(&closed, Some(Ok(())));
    Teardown { head, synchronized, allocated, context_closed, bank_after, owner_wall }
}
fn assert_torn(td: &Teardown) {
    let h = &td.head;
    assert!(h.oracle_disabled && h.moe_closed && h.dense_closed && td.synchronized);
    assert_eq!(td.allocated, 0);
    assert!(td.context_closed);
    assert!(td.owner_wall.is_ok(), "actual owner wall profile drain failed");
}
/// Quality assertions follow every attempted teardown and preserve a primary
/// generation panic/error. There is no Native call or historical timing ratio.
fn assert_witnesses(h: &Witnessed) {
    for (ok, message) in &h.facts.checks {
        assert!(*ok, "{message}");
    }
    let c = &h.counters;
    assert!(c.gr_batch > 0, "actual retained GR batch injection did not complete");
    assert!(c.compact_head > 0, "actual compact full-vocabulary head did not complete");
    assert!(c.mtp_input > 0, "actual completed MTP input queue was not executed");
    assert!(c.shared_tail_rows > 0, "actual queued target shared tail was not executed");
    assert!(c.router_rows.is_some_and(|rows| rows > 1), "actual router scratch was not reused");
    assert!(c.lru.0 > 0 && c.lru.1 > 0 && c.lru.2 > 0, "actual indexed lookup/update/removal path was not exercised");
    assert!(
        c.lru_metadata_bytes.is_some_and(|bytes| bytes > 0 && bytes <= 16 * 1024 * 1024),
        "bounded actual index metadata charge missing"
    );
    if let Some((ok, message)) = &h.dense_check {
        assert!(*ok, "{message}");
    }
}
/// Rethrows a generation panic first, then a cleanup panic, once the cleanup artifacts are written.
fn unwind_after_cleanup<R>(candidate: std::thread::Result<R>, cleanup: std::thread::Result<()>) -> R {
    let report = match candidate {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    if let Err(secondary) = cleanup {
        resume_unwind(secondary);
    }
    report
}
pub(super) fn run<P: Proof>(proof: &P) {
    let Host { root, hardware, baseline, tokenizer, eos, case, binding, inherited, profile } = Host::admit(proof);
    // Reuse the already verified bound tokenizer; no long request or Native inference.
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = json!(driver.version());
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let mut owner = Owner::load(proof, &binding, context.as_ref(), profile);
    let ctx = RunCtx { binding: &binding, tokenizer: &tokenizer, context: &context, eos, case: &case };
    let candidate = catch_unwind(AssertUnwindSafe(|| proof.generate(&mut owner, &ctx)));
    let head = owner.teardown(proof, &binding);
    let td = seal(head, context, binding, inherited);
    let cleanup = catch_unwind(AssertUnwindSafe(|| {
        save_cleanup::<P>(&root, &hardware, &td, candidate.as_ref().ok());
    }));
    let mut report = unwind_after_cleanup(candidate, cleanup);
    let recorded = proof.record(&root, &report);
    assert_torn(&td);
    proof.after_teardown(&mut report);
    assert_witnesses(&td.head);
    proof.conclude(Finish { root, hardware, baseline, case, driver_version, report, recorded, td });
}
