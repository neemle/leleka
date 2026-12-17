//! Pins the verifier assembly fallback: a graph out-of-memory names the widest window worth recording, assembly is
//! retried with narrower windows until one fits, any other failure stops at once, and the PLE image has nine slots.

use super::{Error, ServeFailure, Stage, assemble_with_window_fallback, place_owners, window_cap_after};
use leleka_cuda_driver::Error as D;

#[test]
fn owners_are_placed_only_when_one_pair_arrives_per_slot() {
    // no owners for no slots, and slots without their owners (a model with more layers than owners) are refused
    assert!(place_owners(&[], Vec::new(), Vec::new()).is_some_and(|owners| owners.iter().all(Option::is_none)));
    assert!(place_owners(&[3, 7], Vec::new(), Vec::new()).is_none());
    assert!(place_owners(&[48], Vec::new(), Vec::new()).is_none());
}

#[test]
fn a_graph_out_of_memory_names_the_widest_window_worth_recording() {
    // window T=6 of 8 did not fit: 1..=5 were recorded and fit
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 6 }, 8), Some(5));
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 3 }, 8), Some(2));
    // the commit graph (window 0) is recorded after every window: the widest window goes
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 0 }, 8), Some(7));
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 0 }, 4), Some(3));
    // nothing wide enough is left (a width of one is no speculation), and a window past max_t is clamped
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 2 }, 8), None);
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 1 }, 8), None);
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 0 }, 2), None);
    assert_eq!(window_cap_after(&D::GraphOutOfMemory { window: 9 }, 4), Some(3));
    // every other failure, including a plain out-of-memory the driver did not classify, is not retried
    for other in [
        D::HostAllocation,
        D::ContextPoisoned,
        D::InvalidQwenShape,
        D::Driver { operation: "cuGraphInstantiateWithFlags", code: 2 },
    ] {
        assert_eq!(window_cap_after(&other, 8), None, "{other:?}");
    }
    assert!(ServeFailure::from(D::GraphOutOfMemory { window: 6 }).describe().contains("T=6"));
}

#[test]
fn the_assembly_is_repeated_with_narrower_windows_until_one_fits() {
    assert_narrows_until_one_fits();
    assert_fits_at_once();
}

fn assert_narrows_until_one_fits() {
    // 8 and 6 do not fit, 5 does
    let mut tried = Vec::new();
    let mut notes = Vec::new();
    let (used, outcome) = assemble_with_window_fallback(
        8,
        |t| {
            tried.push(t);
            match t {
                8 => Err(("oom at 8", window_cap_after(&D::GraphOutOfMemory { window: 7 }, t))),
                6 => Err(("oom at 6", window_cap_after(&D::GraphOutOfMemory { window: 0 }, t))),
                t => Ok(t * 10),
            }
        },
        |failed, next| notes.push((failed, next)),
    );
    assert_eq!((used, outcome), (5, Ok(50)));
    assert_eq!(tried, [8, 6, 5]);
    assert_eq!(notes, [(8, 6), (6, 5)]);
}

fn assert_fits_at_once() {
    // it fits at once: one attempt, nothing noted
    let mut calls = 0;
    let (used, outcome) = assemble_with_window_fallback::<_, &str>(
        8,
        |t| {
            calls += 1;
            Ok(t)
        },
        |_, _| panic!("no retry"),
    );
    assert_eq!((used, outcome, calls), (8, Ok(8), 1));
}

#[test]
fn the_fallback_stops_at_the_floor_on_any_other_failure_and_never_loops() {
    // nothing fits down to the floor: the last failure comes back, with the width it was tried at
    let (used, outcome) = assemble_with_window_fallback::<(), _>(
        8,
        |t| Err((format!("oom at {t}"), window_cap_after(&D::GraphOutOfMemory { window: t }, t))),
        |_, _| {},
    );
    assert_eq!((used, outcome), (2, Err("oom at 2".to_string())));
    // a failure that is not an out-of-memory is returned at once, with no retry
    let mut calls = 0;
    let (used, outcome) = assemble_with_window_fallback::<(), _>(
        8,
        |_| {
            calls += 1;
            Err(("broken", None))
        },
        |_, _| panic!("no retry"),
    );
    assert_eq!((used, outcome, calls), (8, Err("broken"), 1));
    // a cap that does not narrow the window (a bug somewhere) is not followed
    let (used, outcome) =
        assemble_with_window_fallback::<(), _>(4, |_| Err(("same", Some(4))), |_, _| panic!("no retry"));
    assert_eq!((used, outcome), (4, Err("same")));
}

#[test]
fn driver_refusals_keep_their_words_and_a_stable_class() {
    let unbound = leleka_cuda_driver::Error::InvalidDriverValue("Original verifier producer unbound: router");
    let failure = ServeFailure::from(unbound);
    assert_eq!(failure.error, Error::Unsupported(Stage::Executor));
    assert_eq!(failure.detail.as_deref(), Some("Original verifier producer unbound: router"));
    assert!(failure.describe().contains("router"));
    let sealed = ServeFailure::from(leleka_cuda_driver::Error::UnsupportedQwenOperation);
    assert_eq!(sealed.error, Error::Unsupported(Stage::Session));
    assert!(sealed.detail.as_deref().is_some_and(|d| d.contains("unsealed")));
    let plain = ServeFailure::from(leleka_cuda_driver::Error::ContextMismatch);
    assert_eq!((plain.error, plain.detail), (Error::IdentityMismatch, None));
    assert_eq!(ServeFailure::from(Error::NonFinite).describe(), "NonFinite");
}

// STRA-507: the engine log carried only `CudaExecution`, which names no call and no CUDA code. The same line has to
// say what the driver said.
#[test]
fn a_cuda_execution_failure_names_the_call_the_code_and_the_phase() {
    let lost = ServeFailure::from(D::Driver { operation: "cuGraphExecDestroy", code: 700 });
    assert_eq!(lost.error, Error::CudaExecution);
    let line = lost.in_phase("decode.disassemble").describe();
    assert!(line.starts_with("CudaExecution: "), "{line}");
    assert!(line.contains("call=cuGraphExecDestroy"), "{line}");
    assert!(line.contains("cuda_code=700"), "{line}");
    assert!(line.contains("cuda_error=Driver"), "{line}");
    assert!(line.ends_with("phase=decode.disassemble"), "{line}");
    // a cleanup that failed behind the failure that matters is named too, the primary first
    let both = ServeFailure::from(D::Multiple {
        primary: Box::new(D::Driver { operation: "cuStreamSynchronize", code: 700 }),
        secondary: Box::new(D::InvalidDriverValue("Verifier release timeout")),
    });
    let line = both.describe();
    assert!(line.contains("call=cuStreamSynchronize cuda_code=700"), "{line}");
    assert!(line.contains("subsequent=cuda_error=InvalidDriverValue"), "{line}");
    // a class the driver already explained keeps its own detail and gains no CUDA fields
    assert_eq!(ServeFailure::from(D::ContextMismatch).detail, None);
    // a failure with no driver behind it gains only the phase, never a CUDA field
    assert_eq!(
        ServeFailure::from(Error::IdentityMismatch).in_phase("verifier.close").describe(),
        "IdentityMismatch: phase=verifier.close"
    );
}

#[test]
fn the_ple_history_image_is_nine_slots_of_the_channel_width() {
    let bytes = |dims| leleka_cuda_driver::OriginalHcShape::of(dims).unwrap().ple_history_bytes();
    assert_eq!(bytes(leleka_cuda_driver::FLASH_NEXT.geometry.dims()), 368_640);
    assert_eq!(bytes(leleka_cuda_driver::QWEN4_35B.geometry.dims()), 9 * 8192 * 4);
}
