//! ONE changed asynchronous transport proof, not expert/model/CPU-overlap proof.
use super::*;

#[test]
fn bounded_host_capacity_admission_has_no_completion_shortcut() {
    assert!(matches!(
        admit_count_and_capacities(&[], 100),
        Err(Error::InvalidSize)
    ));
    assert!(matches!(
        admit_count_and_capacities(&[(1, 1); 7], 100),
        Err(Error::InvalidSize)
    ));
    assert!(matches!(
        admit_count_and_capacities(&[(1, 0)], 100),
        Err(Error::InvalidSize)
    ));
    assert!(matches!(
        admit_count_and_capacities(&[(0, 0)], 100),
        Err(Error::InvalidSize)
    ));
    assert!(matches!(
        admit_count_and_capacities(&[(1, usize::MAX), (1, 1)], usize::MAX),
        Err(Error::BudgetExceeded)
    ));
    assert!(matches!(
        admit_count_and_capacities(&[(10, 16), (10, 16), (10, 16)], 47),
        Err(Error::BudgetExceeded)
    ));
    assert!(admit_count_and_capacities(&[(10, 16), (10, 16), (10, 16)], 48).is_ok());
}

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[test]
#[ignore = "Root-only genuine registered triplet event transport proof"]
fn original_three_copies_first_owned_event_triplet_bytes_guards_and_cleanup() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_OWNED_ASYNC_COPY").as_deref(),
        Ok("yes")
    );
    let driver = crate::Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(16 * 1024 * 1024).unwrap();
    let foreign = device.create_context(16 * 1024 * 1024).unwrap();
    let mut compared = 0usize;
    let mut receipts = 0usize;
    let mut refusals = 0usize;
    let result = (|| -> Result<()> {
        let sizes = [262_144usize, 524_288, 786_432];
        for round in 0..3u32 {
            let mut pairs = Vec::new();
            pairs
                .try_reserve_exact(3)
                .map_err(|_| Error::HostAllocation)?;
            let mut expected = Vec::new();
            expected
                .try_reserve_exact(3)
                .map_err(|_| Error::HostAllocation)?;
            let mut pointers = [0usize; 3];
            for (role, bytes) in sizes.into_iter().enumerate() {
                let mut source = Vec::new();
                source
                    .try_reserve_exact(bytes)
                    .map_err(|_| Error::HostAllocation)?;
                for i in 0..bytes / 4 {
                    let word = if round == 2 {
                        [0, 0x8000_0000, 1, 0x7f80_0000, 0xff80_0000, 0x7fc0_0042][i % 6]
                    } else {
                        (i as u32)
                            .wrapping_mul(0x9e37_79b9)
                            .wrapping_add(round + role as u32)
                    };
                    source.extend_from_slice(&word.to_le_bytes());
                }
                // Original borrowed synchronous copy FIRST on the same complete
                // bytes; no candidate-derived expected outputs or ready flags.
                let mut original = context.allocate(bytes)?;
                original.copy_from(&source)?;
                let reference = original.copy_to_owned(bytes)?;
                original.release()?;
                if reference != source {
                    return Err(Error::InvalidDriverValue("original byte reference"));
                }
                expected.push(reference);
                pointers[role] = source.as_ptr() as usize;
                pairs.push((context.allocate(bytes)?, source));
            }
            let pending = context.copy_owned_batch_async(pairs)?;
            let receipt = if round == 1 {
                match pending.poll()? {
                    OwnedCopyPoll::Complete(receipt) => receipt,
                    OwnedCopyPoll::Pending(pending) => pending.wait()?,
                }
            } else {
                pending.wait()?
            };
            if receipt.len() != 3 {
                return Err(Error::InvalidDriverValue("receipt pair count"));
            }
            receipts += 1;
            let mut completion_error = Ok(());
            for (i, pair) in receipt.into_pairs().into_iter().enumerate() {
                if let Some((destination, source)) = pair {
                    let observed = destination.copy_to_owned(sizes[i]);
                    if source.as_ptr() as usize != pointers[i] {
                        completion_error = combine(
                            completion_error,
                            Err(Error::InvalidDriverValue("staging ownership")),
                        );
                    }
                    match observed {
                        Ok(bytes) if bytes == expected[i] && source == expected[i] => {
                            compared += bytes.len()
                        }
                        Ok(_) => {
                            completion_error = combine(
                                completion_error,
                                Err(Error::InvalidDriverValue("async byte equality")),
                            )
                        }
                        Err(error) => completion_error = combine(completion_error, Err(error)),
                    }
                    completion_error = combine(completion_error, destination.release());
                }
            }
            completion_error?;
        }
        // Genuine foreign allocation and exact whole-byte shape admission.
        let invalid =
            context.copy_owned_batch_async(vec![(foreign.allocate(4096)?, vec![0; 4096])]);
        if !matches!(invalid, Err(Error::ContextMismatch)) {
            return Err(Error::InvalidDriverValue("foreign refusal"));
        }
        drop(invalid);
        refusals += 1;
        let invalid =
            context.copy_owned_batch_async(vec![(context.allocate(4096)?, vec![0; 4095])]);
        if !matches!(
            invalid,
            Err(Error::ShapeMismatch {
                expected: 4096,
                actual: 4095
            })
        ) {
            return Err(Error::InvalidDriverValue("extent refusal"));
        }
        drop(invalid);
        refusals += 1;
        // Real abandoned pending owner explicitly drains without publication.
        context
            .copy_owned_batch_async(vec![(context.allocate(262_144)?, vec![7; 262_144])])?
            .close()?;
        Ok(())
    })();
    let sync = context.synchronize();
    let foreign_sync = foreign.synchronize();
    let allocated = context.allocated_bytes();
    let foreign_allocated = foreign.allocated_bytes();
    let foreign_close = foreign.close();
    let close = context.close();
    // All owned cleanup is attempted before any numerical/assertion gate.
    assert!(result.is_ok(), "transport {result:?}");
    assert!(sync.is_ok() && foreign_sync.is_ok() && foreign_close.is_ok() && close.is_ok());
    assert_eq!((allocated, foreign_allocated), (0, 0));
    assert_eq!((compared, receipts, refusals), (4_718_592, 3, 2));
    println!(
        "owned_async_copy original_first=true complete_bytes={compared} receipts={receipts} refusals={refusals} abandoned_pending_drained=true allocated=0 overlap_not_measured=true injected_cuda_faults=false"
    );
}

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[test]
#[ignore = "Root-only: poison while a registered copy is pending must retain, not free"]
fn poison_while_pending_retains_registered_owners_and_preserves_the_primary_error() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_OWNED_ASYNC_COPY").as_deref(),
        Ok("yes")
    );
    let driver = crate::Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(16 * 1024 * 1024).unwrap();
    let bytes = 262_144usize;
    let mut source = Vec::new();
    source.try_reserve_exact(bytes).unwrap();
    source.resize(bytes, 0x5a);
    let before = context.allocated_bytes();
    let pairs = vec![(context.allocate(bytes).unwrap(), source)];
    let charged = context.allocated_bytes();
    assert_eq!(charged, before + bytes);
    let mut pending = context.copy_owned_batch_async(pairs).unwrap();
    assert!(pending.attempted && pending.recorded);
    // Another failure poisons the Context while this registered copy is still outstanding.
    context.poisoned.set(true);
    // The primary error is preserved ...
    assert!(matches!(pending.observe(true), Err(Error::ContextPoisoned)));
    // ... and ownership has moved to retention BEFORE Drop runs: no destination, host Vec,
    // registration, stream, event or ABI handle is left for drain_and_close()/Drop to free.
    assert!(pending.pairs.iter().all(Option::is_none));
    assert!(pending.api.is_none());
    assert!(pending.stream.is_none());
    assert!(pending.event.is_none());
    assert!(pending.registered.iter().all(|registered| !registered));
    assert!(!pending.recorded);
    // The retained destination stays charged: forgotten buffers are never credited back.
    assert_eq!(context.allocated_bytes(), charged);
    drop(pending);
    assert_eq!(context.allocated_bytes(), charged);
}
