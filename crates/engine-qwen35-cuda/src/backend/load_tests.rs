//! What the phase functions of the Load (STRA-338 S5b) must keep from the code they replaced: the policy flags, the
//! execution gates and the weight-cache log line, each compared with the expressions of the former `serve_load`.
use super::*;
use crate::qwen_forward::dense_weight_cache::DenseCacheCounters;
use crate::qwen_forward::moe_weight_cache::WeightCacheCounters;

/// The expressions of the former `serve_load`: queued owners, streamed spill, retained scratch, resident owners,
/// adaptive slots.
fn former_flags(policy: OptimizedOwnerPolicy) -> [bool; 5] {
    use OptimizedOwnerPolicy::*;
    let config = OptimizedBackendConfig {
        ranked_profile: None,
        policy,
    };
    let optimized = Some(&config);
    [
        optimized.is_some_and(|options| options.policy != Original),
        optimized.is_some_and(|options| {
            matches!(
                options.policy,
                StreamedSpill | RetainedScratch | ResidentOwners | AdaptiveSlots
            )
        }),
        optimized.is_some_and(|options| {
            matches!(
                options.policy,
                RetainedScratch | ResidentOwners | AdaptiveSlots
            )
        }),
        optimized.is_some_and(|options| matches!(options.policy, ResidentOwners | AdaptiveSlots)),
        optimized.is_some_and(|options| options.policy == AdaptiveSlots),
    ]
}

#[test]
fn policy_flags_match_the_expressions_of_the_former_serve_load() {
    use OptimizedOwnerPolicy::*;
    for policy in [
        Original,
        QueuedOwners,
        StreamedSpill,
        RetainedScratch,
        ResidentOwners,
        AdaptiveSlots,
    ] {
        let config = OptimizedBackendConfig {
            ranked_profile: None,
            policy,
        };
        let f = PolicyFlags::of(Some(&config));
        let flags = [
            f.queued_owners,
            f.streamed_spill,
            f.retained_scratch,
            f.resident_owners,
            f.adaptive_slots,
        ];
        assert_eq!(flags, former_flags(policy));
    }
    let none = PolicyFlags::of(None);
    assert!(!(none.queued_owners || none.streamed_spill || none.retained_scratch));
    assert!(!(none.resident_owners || none.adaptive_slots));
}

/// The three sequential checks of the former `serve_load`, with the booleans they were made of.
fn former_gate(
    execution: EvaluationExecution,
    kar_mtp: bool,
    observed: bool,
    gguf_ple: bool,
) -> Option<&'static str> {
    use EvaluationExecution::*;
    let resident_mmq = matches!(
        execution,
        ExperimentalResidentMmq | ExperimentalNativeResidentMmq | ExperimentalNativeIntegerIq3Mmq
    );
    if resident_mmq && (!kar_mtp || !observed) {
        return Some("resident MMQ evaluation requires explicit KAR PLE MTP Load");
    }
    if execution == ExperimentalNativeIntegerIq3Windowed256RetainedGr && !gguf_ple && !kar_mtp {
        return Some("IQ3 windowed256 retained GR experiment requires explicit KAR PLE MTP Load");
    }
    if execution == ExperimentalWindowed256RetainedGr && (!kar_mtp || !observed) {
        return Some("windowed256 retained GR evaluation requires explicit KAR PLE MTP Load");
    }
    None
}

#[test]
fn execution_gates_match_the_former_sequential_checks() {
    use EvaluationExecution::*;
    let executions = [
        Native,
        ExperimentalResidentMmq,
        ExperimentalNativeResidentMmq,
        ExperimentalNativeIntegerIq3Mmq,
        ExperimentalWindowed256RetainedGr,
        ExperimentalNativeIntegerIq3Windowed256RetainedGr,
    ];
    for execution in executions {
        for bits in 0..8u8 {
            let (kar_mtp, observed, gguf_ple) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
            assert_eq!(
                execution_gate_message(execution, kar_mtp, observed, gguf_ple),
                former_gate(execution, kar_mtp, observed, gguf_ple),
                "gate differs at bits {bits}"
            );
        }
    }
}

fn moe(
    hits: u64,
    misses: u64,
    read_bytes: u64,
    upload_bytes: u64,
    eviction_bytes: u64,
) -> WeightCacheCounters {
    WeightCacheCounters {
        hits,
        misses,
        read_bytes,
        upload_bytes,
        eviction_bytes,
    }
}

fn dense(hits: u64, read_bytes: u64, upload_bytes: u64) -> DenseCacheCounters {
    DenseCacheCounters {
        hits,
        read_bytes,
        upload_bytes,
        matrices: 9,
    }
}

#[test]
fn generation_cache_line_keeps_its_text() {
    let before = Counters {
        moe: moe(1, 2, 3, 100, 4),
        dense: dense(5, 6, 7),
    };
    let after = Counters {
        moe: moe(11, 5, 30, 250, 9),
        dense: dense(8, 6, 70),
    };
    assert_eq!(
        generation_cache_line(before, after, (40, 12345), "completed"),
        "leleka-weight-cache phase=generation outcome=completed hits=10 misses=3 source_bytes=27 \
         upload_bytes=150 eviction_bytes=5 dense_hits=3 dense_source_bytes=0 dense_upload_bytes=63 \
         resident_main_bytes=201 resident_dense_bytes=70 resident_mtp_bytes=40 context_allocated_bytes=12345"
    );
}

#[test]
fn generation_cache_line_reads_a_counter_that_went_down_as_zero() {
    let before = Counters {
        moe: moe(1, 2, 3, 100, 4),
        dense: dense(5, 6, 7),
    };
    let after = Counters {
        moe: moe(11, 5, 30, 250, 9),
        dense: dense(8, 6, 70),
    };
    assert_eq!(
        generation_cache_line(after, before, (400, 1), "failed"),
        "leleka-weight-cache phase=generation outcome=failed hits=0 misses=0 source_bytes=0 \
         upload_bytes=0 eviction_bytes=0 dense_hits=0 dense_source_bytes=0 dense_upload_bytes=0 \
         resident_main_bytes=0 resident_dense_bytes=7 resident_mtp_bytes=400 context_allocated_bytes=1"
    );
}
