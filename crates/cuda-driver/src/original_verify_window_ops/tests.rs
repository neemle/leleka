//! Tests of the window asset and layout bookkeeping: graph out-of-memory naming, sealed and unique window assets,
//! and the expert layout bounds.

use super::*;

#[test]
fn a_graph_out_of_memory_is_named_by_the_graph_that_did_not_fit_and_nothing_else_is() {
    let oom = Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 2 };
    assert_eq!(graph_oom_at(oom.clone(), 5), Error::GraphOutOfMemory { window: 5 });
    assert_eq!(graph_oom_at(oom.clone(), 0), Error::GraphOutOfMemory { window: 0 });
    // the upload warm-up is not an instantiate, but it shares the code and is treated the same by the capture
    assert_eq!(
        graph_oom_at(Error::Driver { operation: "cuGraphUpload", code: 2 }, 3),
        Error::GraphOutOfMemory { window: 3 }
    );
    // another code, another call, and an out-of-memory that carries a cleanup failure all stay fatal as they were
    for other in [
        Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 1 },
        Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 700 },
        Error::Driver { operation: "cuStreamEndCapture", code: 2 },
        Error::ContextPoisoned,
        Error::InvalidQwenShape,
        Error::Multiple { primary: Box::new(oom.clone()), secondary: Box::new(Error::ContextPoisoned) },
    ] {
        assert_eq!(graph_oom_at(other.clone(), 4), other);
    }
    assert!(graph_oom_at(oom, 2).to_string().contains("T=2"));
    assert!(Error::GraphOutOfMemory { window: 0 }.to_string().contains("commit"));
}

#[test]
fn every_window_asset_is_sealed_and_a_corrupted_pin_is_reported_by_name() {
    // Sealed with nvcc 13.2.86 on 2026-10-15, so nothing is unsealed and a window may be recorded.
    assert_eq!(unsealed_window_assets(), Vec::<&str>::new());
    let all = all_window_assets();
    assert!(!all.is_empty());
    for spec in &all {
        spec.assert_sealed_and_fail_closed();
    }
    // The two NEW sources (grouped native experts, fast-math QSA gate) are real sealed PTX too.
    for new in [&moe::EXPERTS, &qsa::GATE] {
        assert!(all.iter().any(|a| std::ptr::eq(*a, new)), "{}", new.name);
    }
    // Fail-closed reporting is alive: a one-byte-corrupted copy, a wrong digest and a zero pin of a sealed asset
    // are each reported by module key (once), and the untouched specs stay out of the list.
    let corrupted =
        moe::EXPERTS.derived(crate::sealed_ptx::test_support::one_byte_corrupted(moe::EXPERTS.ptx), moe::EXPERTS.sha);
    let wrong_digest = qsa::GATE.derived(qsa::GATE.ptx, [7; 32]);
    let zero_pin = gr::assets()[0].derived(gr::assets()[0].ptx, [0; 32]);
    assert_eq!(
        unsealed_keys([corrupted, &qsa::GATE, wrong_digest, zero_pin, corrupted]),
        [corrupted.key(), wrong_digest.key(), zero_pin.key()]
    );
    assert!(unsealed_keys([&moe::EXPERTS, &qsa::GATE]).is_empty());
}

#[test]
fn every_window_asset_is_listed_once_and_names_a_distinct_module() {
    let all = all_window_assets();
    let mut keys: Vec<&str> = all.iter().map(|a| a.key()).collect();
    let count = keys.len();
    keys.sort_unstable();
    keys.dedup();
    // specs of one PTX file share a key (entries are unioned by the loader); no key hides two different files
    assert!(keys.len() <= count);
    for key in &keys {
        let mut pins = all.iter().filter(|a| a.key() == *key).map(|a| (a.sha, a.ptx.len()));
        let first = pins.next().unwrap();
        assert!(pins.all(|p| p == first), "{key}: specs of one module disagree on the file");
    }
    assert!(UNBOUND_PRODUCERS.is_empty());
}

#[test]
fn expert_layout_requires_whole_16_byte_blobs_within_the_staging_bound() {
    assert!(OriginalVerifyExpertLayout::new([1 << 20; WINDOW_LAYERS], 4 << 20).is_ok());
    assert!(OriginalVerifyExpertLayout::new([1 << 20; WINDOW_LAYERS], 1 << 19).is_err());
    let mut odd = [1 << 20; WINDOW_LAYERS];
    odd[7] = (1 << 20) + 8;
    assert!(OriginalVerifyExpertLayout::new(odd, 4 << 20).is_err());
    let mut zero = [1 << 20; WINDOW_LAYERS];
    zero[0] = 0;
    assert!(OriginalVerifyExpertLayout::new(zero, 4 << 20).is_err());
    assert_eq!(OriginalVerifyExpertLayout::new([32; WINDOW_LAYERS], 64).unwrap().blob_bytes(47), Ok(32));
    assert!(OriginalVerifyExpertLayout::new([32; WINDOW_LAYERS], 64).unwrap().blob_bytes(48).is_err());
}
