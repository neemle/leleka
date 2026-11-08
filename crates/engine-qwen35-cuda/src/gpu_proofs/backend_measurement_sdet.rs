//! Independent bookkeeping proof only; no model, timing or throughput oracle.
use super::measurement::{
    CacheCounts, CacheSpan, EvaluationMeasurement, EvaluationObserver, MeasurementFailure, Recorder, RequestEnding,
    notify,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn counts(values: [u64; 8]) -> CacheCounts {
    CacheCounts {
        expert_hits: values[0],
        expert_misses: values[1],
        expert_source_bytes: values[2],
        expert_upload_bytes: values[3],
        expert_eviction_bytes: values[4],
        dense_hits: values[5],
        dense_source_bytes: values[6],
        dense_upload_bytes: values[7],
    }
}

/// The counters before and after a request, each filled with one value per field.
fn cache_span(before: [u64; 8], after: [u64; 8]) -> CacheSpan {
    CacheSpan { before: counts(before), after: counts(after) }
}

/// How a request ended, as the recorder is told: completed, stopped, terminal published.
fn request_ending(completed: bool, stopped: bool, published: bool) -> RequestEnding {
    RequestEnding { is_completed: completed, is_stopped: stopped, is_terminal_published: published }
}

fn finished_one() -> Recorder {
    let mut record = Recorder::new(&[4, 5, 4], 1);
    record.prefilled();
    record.token(7);
    record.decoded();
    record
}

/// The one recorded window is the anchor with its two accepted drafts, flagged as ended by the authoritative EOS.
fn assert_framed_window(measured: &EvaluationMeasurement) {
    assert_eq!(measured.windows.len(), 1);
    let window = measured.windows[0];
    assert_eq!(window.verified_ids, [7, 8, 9, 0]);
    assert_eq!(window.verified_count, 3);
    assert_eq!(window.accepted_non_eos_drafts, 2);
    assert_eq!(window.draft_steps, 3);
    assert!(window.authoritative_eos);
}

/// The verifier emits anchor7 plus matched drafts8/9; authoritative EOS13 is an output token.
fn framed_eos_is_an_output_token_not_a_draft() {
    // The verifier emits anchor7 plus matched drafts8/9; authoritative EOS13
    // is an output token, never an accepted draft or a persistent target ID.
    let mut record = Recorder::new(&[4, 5, 4], 4);
    record.retained(2);
    record.prefilled();
    record.window(3, &[7, 8, 9], true);
    for token in [7, 8, 9, 13] {
        record.token(token);
    }
    record.decoded();
    let measured = record
        .finish(
            cache_span([11, 12, 13, 14, 15, 16, 17, 18], [12, 12, 33, 34, 15, 18, 17, 18]),
            request_ending(true, true, true),
            Some((3, 4, 2)),
        )
        .expect("literal complete framed measurement");
    assert_eq!(measured.input_token_ids, [4, 5, 4]);
    assert_eq!(measured.output_token_ids, [7, 8, 9, 13]);
    assert_eq!(measured.retained_prefix_tokens, 2);
    assert!(measured.completed && measured.stopped && measured.terminal_published);
    assert_framed_window(&measured);
    assert_eq!(measured.cache_before.expert_source_bytes, 13);
    assert_eq!(measured.cache_after.expert_source_bytes, 33);
}

/// Every bound of the recorder refuses with `Bounds`.
fn out_of_bounds_recordings_are_refused() {
    let oversized = vec![0; 262145];
    let mut bounds = vec![Recorder::new(&oversized, 1), Recorder::new(&[4], 4097)];
    let mut invalid_retained = finished_one();
    invalid_retained.retained(4);
    bounds.push(invalid_retained);
    let mut invalid_id = Recorder::new(&[4, 5, 4], 1);
    invalid_id.prefilled();
    invalid_id.token(248320);
    invalid_id.decoded();
    bounds.push(invalid_id);
    let mut excess_output = finished_one();
    excess_output.token(8);
    bounds.push(excess_output);
    let mut invalid_window = finished_one();
    invalid_window.window(3, &[7, 8, 9, 10, 11], false);
    bounds.push(invalid_window);
    let mut unverified_drafts = finished_one();
    unverified_drafts.window(2, &[7, 8, 9, 10], false);
    bounds.push(unverified_drafts);
    for record in bounds {
        assert_eq!(
            record.finish(cache_span([0; 8], [0; 8]), request_ending(true, false, true), None).err(),
            Some(MeasurementFailure::Bounds)
        );
    }
}

/// A complete event stream must reconcile usage; failures never become a measurement.
fn usage_must_reconcile_and_incomplete_recordings_fail() {
    // A complete event stream must exactly reconcile input/output/retained
    // usage; failures never become a successful measurement by default.
    for usage in [None, Some((2, 1, 0)), Some((3, 2, 0)), Some((3, 1, 1))] {
        assert_eq!(
            finished_one().finish(cache_span([0; 8], [0; 8]), request_ending(true, false, true), usage).err(),
            Some(MeasurementFailure::Incomplete)
        );
    }
    let missing = Recorder::new(&[4, 5, 4], 1);
    let mut no_decode = Recorder::new(&[4, 5, 4], 1);
    no_decode.prefilled();
    no_decode.token(7);
    let mut twice_prefilled = finished_one();
    twice_prefilled.prefilled();
    for record in [missing, no_decode, twice_prefilled] {
        assert_eq!(
            record.finish(cache_span([0; 8], [0; 8]), request_ending(false, false, false), Some((3, 1, 0))).err(),
            Some(MeasurementFailure::Incomplete)
        );
    }
}

/// A rewound cache counter fails; the outcome flags describe, never invent.
fn rewound_counters_fail_and_flags_never_invent_completion() {
    for field in 0..8 {
        let mut rewound = [10; 8];
        rewound[field] = 9;
        assert_eq!(
            finished_one()
                .finish(cache_span([10; 8], rewound), request_ending(true, false, true), Some((3, 1, 0)))
                .err(),
            Some(MeasurementFailure::CounterRewind)
        );
    }

    let unpublished = finished_one()
        .finish(cache_span([0; 8], [0; 8]), request_ending(false, false, false), Some((3, 1, 0)))
        .expect("flags describe outcome, never invent completion");
    assert!(!unpublished.completed && !unpublished.stopped && !unpublished.terminal_published);
}

/// A refusing or panicking observer cannot unwind or block later delivery.
fn callback_failures_are_isolated() {
    let deliveries = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&deliveries);
    let accepting: EvaluationObserver = Arc::new(move |result| {
        assert!(matches!(result, Err(MeasurementFailure::Incomplete)));
        seen.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });
    assert!(notify(&accepting, Err(MeasurementFailure::Incomplete)));
    assert_eq!(deliveries.load(Ordering::SeqCst), 1);
    let refusing: EvaluationObserver = Arc::new(|_| Err(()));
    assert!(!notify(&refusing, Err(MeasurementFailure::Bounds)));
    let panicking: EvaluationObserver = Arc::new(|_| panic!("synthetic observer panic"));
    assert!(!notify(&panicking, Err(MeasurementFailure::Incomplete)));
    // A caught callback failure leaves later independent delivery possible.
    assert!(notify(&accepting, Err(MeasurementFailure::Incomplete)));
    assert_eq!(deliveries.load(Ordering::SeqCst), 2);
}

#[test]
fn measurement_framed_eos_bounds_usage_rewind_and_callback_isolation() {
    framed_eos_is_an_output_token_not_a_draft();
    out_of_bounds_recordings_are_refused();
    usage_must_reconcile_and_incomplete_recordings_fail();
    rewound_counters_fail_and_flags_never_invent_completion();
    callback_failures_are_isolated();
}
