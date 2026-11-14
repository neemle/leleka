//! Tests of KV layouts: per-cell byte figures per format, pool arrays summing to them, 16-byte alignment, array
//! order, block bytes, uint4 copy run lengths, and the format selection rules of the Original.

use super::*;

const S: QsaShapes = QsaShapes::real();

#[test]
fn per_cell_bytes_are_the_documented_figures() {
    // Identical to crates/context memory_plan.rs (branch claude/port-rope) golden `kv_pool_bytes` rows.
    assert_eq!(KvFormat::Fp16.bytes_per_cell(&S), 2048);
    assert_eq!(KvFormat::Int8.bytes_per_cell(&S), 1056);
    assert_eq!(KvFormat::Int8Rotated.bytes_per_cell(&S), 1056);
    assert_eq!(KvFormat::Q4_0.bytes_per_cell(&S), 576);
    assert_eq!(KvFormat::K8V4.bytes_per_cell(&S), 816);
    assert_eq!(KvFormat::Int8Keyless.bytes_per_cell(&S), 528);
}

#[test]
fn pool_arrays_sum_to_the_per_cell_cost() {
    for fmt in KvFormat::ALL {
        for slots in [1u64, 7, 5120] {
            let cells = slots * S.page_size as u64;
            let sum: u64 = pool_arrays(fmt, &S, slots).iter().map(|a| a.bytes).sum();
            assert_eq!(sum, cells * fmt.bytes_per_cell(&S), "{fmt:?} {slots}");
            // the Original's closed form stays within its `+ 64` slack plus the 4 x 16 cursor slack
            let closed = kv_pool_bytes(fmt, &S, slots);
            let arena = pool_arena_bytes(fmt, &S, slots);
            assert!(arena <= closed + 4 * 16 && arena >= sum, "{fmt:?} {slots} {arena} {closed}");
        }
    }
}

#[test]
fn arrays_are_16_byte_aligned_and_disjoint() {
    for fmt in KvFormat::ALL {
        let a = pool_arrays(fmt, &S, 3);
        for w in a.windows(2) {
            assert!(w[0].offset + w[0].bytes <= w[1].offset);
        }
        assert!(a.iter().all(|x| x.offset % 16 == 0));
    }
}

#[test]
fn array_order_matches_qsa_state_init() {
    let names = |f| pool_arrays(f, &S, 1).iter().map(|a| a.name).collect::<Vec<_>>();
    assert_eq!(names(KvFormat::K8V4), ["k_q", "k_scale", "v_q4"]);
    assert_eq!(names(KvFormat::Q4_0), ["k_q4", "v_q4"]);
    assert_eq!(names(KvFormat::Int8), ["k_q", "v_q", "k_scale", "v_scale"]);
    assert_eq!(names(KvFormat::Int8Keyless), ["v_q", "v_scale"]);
    assert_eq!(names(KvFormat::Fp16), ["k_pool", "v_pool"]);
}

#[test]
fn block_bytes_follow_kv_stream_cu() {
    // a block is one page (4 cells): cells x per-cell bytes for the formats that stream
    for fmt in [KvFormat::Fp16, KvFormat::Int8, KvFormat::Q4_0, KvFormat::Int8Keyless] {
        let sf = StreamFormat::of(fmt).unwrap();
        assert_eq!(kv_block_bytes(&S, sf), 4 * fmt.bytes_per_cell(&S), "{fmt:?}");
        assert_eq!(
            stream_runs(&S, sf).iter().map(|r| r.1).sum::<u64>(),
            kv_block_bytes(&S, sf)
        );
    }
    assert_eq!(kv_block_bytes(&S, StreamFormat::Int8), 4224); // the "4,224 B in int8" of kv_stream.hpp
    assert!(StreamFormat::of(KvFormat::K8V4).is_none());
}

#[test]
fn stream_run_lengths_are_multiples_of_16_for_the_uint4_copy() {
    for fmt in [StreamFormat::F16, StreamFormat::Int8, StreamFormat::Q4, StreamFormat::ValueInt8] {
        assert!(stream_runs(&S, fmt).iter().all(|r| r.1 % 16 == 0), "{fmt:?}");
    }
}

fn req(kv: &'static str) -> KvRequest<'static> {
    KvRequest {
        kv,
        kv_rot: false,
        keyless_routing: false,
        kv_resident: 0,
        gpu_stages: false,
        diagnostic_dumps: false,
    }
}

#[test]
fn selection_rules_are_those_of_generate_cpp() {
    assert_eq!(select_format(&req("fp16")), Ok(KvFormat::Fp16));
    assert_eq!(select_format(&req("q4")), Ok(KvFormat::Q4_0));
    assert_eq!(select_format(&req("q4_0")), Ok(KvFormat::Q4_0));
    assert_eq!(select_format(&req("k8v4")), Ok(KvFormat::K8V4));
    assert_eq!(select_format(&req("bf16")), Err(KvSelectionError::UnknownFormat));
    assert_eq!(
        select_format(&KvRequest { kv_rot: true, ..req("int8") }),
        Ok(KvFormat::Int8Rotated)
    );
    assert_keyless_selection_rules();
    assert_resident_selection_rules();
}

fn assert_keyless_selection_rules() {
    let keyless = KvRequest { keyless_routing: true, ..req("int8") };
    assert_eq!(select_format(&keyless), Ok(KvFormat::Int8Keyless));
    for bad in [
        KvRequest { kv: "fp16", ..keyless },
        KvRequest { kv: "q4_0", ..keyless },
        KvRequest { gpu_stages: true, ..keyless },
        KvRequest { diagnostic_dumps: true, ..keyless },
        KvRequest { kv_rot: true, ..keyless },
    ] {
        assert_eq!(select_format(&bad), Err(KvSelectionError::KeylessRequiresPlainInt8));
    }
}

fn assert_resident_selection_rules() {
    assert_eq!(
        select_format(&KvRequest { kv_resident: -1, ..req("int8") }),
        Err(KvSelectionError::NegativeResident)
    );
    assert_eq!(
        select_format(&KvRequest { kv_resident: 20480, ..req("k8v4") }),
        Err(KvSelectionError::K8V4NotStreamable)
    );
    assert_eq!(
        select_format(&KvRequest { kv_resident: 20480, ..req("q4_0") }),
        Ok(KvFormat::Q4_0)
    );
}

#[test]
fn experimental_flags() {
    assert!(!KvFormat::Fp16.is_experimental() && !KvFormat::Int8.is_experimental());
    for f in [KvFormat::Int8Rotated, KvFormat::Q4_0, KvFormat::K8V4, KvFormat::Int8Keyless] {
        assert!(f.is_experimental(), "{f:?}");
    }
    assert!(KvFormat::K8V4.rotates_v() && !KvFormat::K8V4.rotates_k());
    assert!(KvFormat::K8V4.rotates_output() && !KvFormat::K8V4.rotates_query());
    assert!(KvFormat::Q4_0.rotates_query() && KvFormat::Q4_0.rotates_output());
    assert!(!KvFormat::Int8Keyless.has_k_store());
    assert_eq!(KvFormat::ALL.map(KvFormat::attention_mode), [0, 1, 1, 2, 3, 4]);
}
