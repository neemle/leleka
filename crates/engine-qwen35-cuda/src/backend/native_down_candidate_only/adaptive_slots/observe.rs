//! What the adaptive owners reported before and during their ordered teardown.
use super::{AdaptiveOwners, ModelBinding, Value, bank_report_json, json};
#[cfg(feature = "preview-path")]
use super::{DenseWeightCache, MoeWeightCache};

/// A completion counter as the artifacts record it, and whether it is positive.
pub(super) struct Count {
    pub(super) json: Value,
    pub(super) positive: bool,
}

pub(super) fn counted(count: u64) -> Count {
    Count { json: json!(count), positive: count > 0 }
}

pub(super) fn counted_result<E>(count: Result<u64, E>) -> Count {
    match count {
        Ok(count) => counted(count),
        Err(_) => Count { json: Value::Null, positive: false },
    }
}

/// A witness as the artifacts record it, and whether it is consistent.
pub(super) type Witnessed = (Option<Value>, bool);

/// The strata adaptive witness as the artifacts record it, and whether it is internally consistent.
pub(super) fn adaptive_witness_json(moe: &MoeWeightCache<'_>, binding: &ModelBinding, preload_ns: u128) -> Witnessed {
    let witness = moe.strata_adaptive_witness(binding);
    let json = witness.as_ref().ok().map(|w| {
        json!({
            "policy":"strata-frequency-slots-4-96-gain1.5-decay0.7","initial_slots":w.initial_slots,
            "resident_slots":w.resident_slots,"pending_swaps":w.pending_swaps,"verified_windows":w.verified_windows,
            "routed_occurrences":w.routed_occurrences,"resident_occurrences":w.resident_occurrences,
            "cpu_occurrences":w.cpu_occurrences,
            "cpu_occurrences_metric":"nonresident eligibility, including ephemeral GPU share; not executed CPU count",
            "preload_upload_bytes":w.preload_upload_bytes,"completed_swap_upload_bytes":w.completed_swap_upload_bytes,
            "completed_swaps":w.completed_swaps,"raw_slot_bytes":w.raw_slot_bytes,"preload_ns":preload_ns,
            "physical_layout":"three-whole-raw-Gate-Up-Down-owners-per-slot",
            "native_ephemeral_pcie_share_ported":false,"normal_defaults_changed":false
        })
    });
    let valid = witness.as_ref().is_ok_and(|w| {
        w.initial_slots > 0
            && w.resident_slots <= w.initial_slots
            && w.pending_swaps <= 96
            && w.verified_windows > 0
            && w.routed_occurrences > 0
            && w.resident_occurrences.checked_add(w.cpu_occurrences) == Some(w.routed_occurrences)
            && w.preload_upload_bytes > 0
            && w.raw_slot_bytes <= 24 * 1024 * 1024 * 1024
    });
    (json, valid)
}

/// One role's counters as the artifacts record them.
macro_rules! role_row {
    ($name:expr, $c:expr) => {
        json!({"role":$name,
            "hits":$c.hits,"fills":$c.fills,"source_read_bytes":$c.source_read_bytes,
            "upload_bytes":$c.upload_bytes,"evictions":$c.evictions,"eviction_bytes":$c.eviction_bytes})
    };
}

/// The shared permanent witness as the artifacts record it, and whether every shared role kept its entries.
pub(super) fn shared_witness_json(moe: &MoeWeightCache<'_>) -> Witnessed {
    let witness = moe.strata_adaptive_shared_witness();
    let role_names =
        ["routed_gate", "routed_up", "routed_down", "shared_gate", "shared_up", "shared_down", "shared_scalar"];
    let json = witness.as_ref().ok().map(|w| json!({
        "descriptors":w.descriptors,"bytes":w.bytes,
        "roles":w.roles.iter().enumerate().map(|(i,c)| role_row!(role_names[i], c)).collect::<Vec<_>>(),
        "preload_roles":w.preload_roles.iter().enumerate().map(|(i,c)| role_row!(role_names[i], c)).collect::<Vec<_>>(),
        "request_roles":w.request_roles.iter().enumerate().map(|(i,c)| role_row!(role_names[i], c)).collect::<Vec<_>>(),
        "inclusive_hits":w.inclusive_hits,"inclusive_misses":w.inclusive_misses,
        "inclusive_source_read_bytes":w.inclusive_source_read_bytes,
        "inclusive_upload_bytes":w.inclusive_upload_bytes,"inclusive_eviction_bytes":w.inclusive_eviction_bytes,
        "successful_bytes_reconcile":w.successful_bytes_reconcile,
        "adaptive_raw_slot_traffic_reported_separately":true,
        "counter_scope":"actual-shared-quartets; routed role fields exclude adaptive raw slots"
    }));
    let valid = witness.as_ref().is_ok_and(|w| {
        w.descriptors == 192 && w.roles[3..].iter().all(|role| role.evictions == 0 && role.eviction_bytes == 0)
    });
    (json, valid)
}

/// What the MoE cache reported before it was closed.
pub(super) struct MoeObservation {
    pub(super) shared_tail: Count,
    pub(super) resident_queue: Count,
    pub(super) output_reuse: Count,
    pub(super) ephemeral: Count,
    pub(super) adaptive: Witnessed,
    pub(super) shared: Witnessed,
    pub(super) mtp_input: Count,
}

pub(super) fn observe_moe(moe: &MoeWeightCache<'_>, binding: &ModelBinding, preload_ns: u128) -> MoeObservation {
    MoeObservation {
        shared_tail: counted(moe.test_shared_tail_witness()),
        resident_queue: counted(moe.test_routed_resident_queue_completions()),
        output_reuse: counted(moe.test_routed_output_reuse_completions()),
        ephemeral: counted_result(moe.test_ephemeral_routed_completions()),
        adaptive: adaptive_witness_json(moe, binding, preload_ns),
        shared: shared_witness_json(moe),
        mtp_input: counted(moe.test_mtp_input_completions()),
    }
}

/// What the dense cache reported before it was closed.
pub(super) struct DenseObservation {
    pub(super) router_rows: Value,
    pub(super) router_reuses: Value,
    pub(super) router_reused: bool,
    pub(super) gr_batch: Count,
    pub(super) retained_scratch: Value,
    pub(super) retained_scratch_valid: bool,
}

pub(super) fn observe_dense(dense: &DenseWeightCache<'_>) -> DenseObservation {
    let router_rows = dense.test_router_witness();
    let gr_batch = counted(dense.test_gr_batch_completions());
    let retained = dense.test_retained_scratch_witness();
    DenseObservation {
        router_rows: json!(router_rows.as_ref().ok()),
        router_reuses: json!(router_rows.as_ref().ok().map(|rows| rows.saturating_sub(1))),
        router_reused: router_rows.as_ref().is_ok_and(|rows| *rows > 1),
        gr_batch,
        retained_scratch: json!(
            retained.as_ref().ok().map(|(bytes, rows)| json!({"bytes":bytes,"completed_qsa_rows":rows}))
        ),
        retained_scratch_valid: retained.is_ok_and(|(bytes, rows)| bytes == 149504 && rows > 1),
    }
}

/// What the ordered teardown of the device owners reported and observed.
pub(super) struct AdaptiveClosed {
    pub(super) disabled: bool,
    pub(super) moe_closed: bool,
    pub(super) dense_closed: bool,
    pub(super) moe: MoeObservation,
    pub(super) dense: DenseObservation,
    pub(super) compact_head: Count,
}

/// Close the owners in order, reading each witness just before its owner goes.
pub(super) fn close_owners(binding: &ModelBinding, owners: AdaptiveOwners<'_>, preload_ns: u128) -> AdaptiveClosed {
    let AdaptiveOwners { output, kar, dense, moe } = owners;
    let disabled = crate::qwen_forward::oracle_capture::disable(&output).is_ok();
    let observed_moe = observe_moe(&moe, binding, preload_ns);
    let moe_closed = moe.close().is_ok();
    let observed_dense = observe_dense(&dense);
    let dense_closed = dense.close().is_ok();
    drop(kar);
    let compact_head = counted(output.test_compact_completions());
    drop(output);
    AdaptiveClosed { disabled, moe_closed, dense_closed, moe: observed_moe, dense: observed_dense, compact_head }
}

/// The resident bank report after the run, when the binding still holds one.
pub(super) fn bank_copies_json(binding: &ModelBinding) -> Option<Value> {
    match binding.resident_expert_source_report() {
        Ok(Some(r)) => Some(bank_report_json(&r)),
        _ => None,
    }
}
