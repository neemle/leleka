//! Pins the expert-row collection and finite checks: completed tiles keep all rows, a late failure withholds the
//! candidate, and a non-finite last expert output is refused while a signed zero is retained.

#[cfg(test)]
use super::collect_rows;
use super::{DEVICE_PEAK, Error, FF, N, admit_budget};
#[test]
fn completed_tiles_keep_all_rows_and_late_failure_withholds_candidate() {
    let values = collect_rows(N, |first, count| {
        Ok((first..first + count).map(|i| i as f32).collect::<Vec<_>>().into_boxed_slice())
    })
    .unwrap();
    assert_eq!(values[0], 0.0);
    assert_eq!(values[639], 639.0);
    assert_eq!(values[2559], 2559.0);
    for error in [Error::InputRead, Error::InputAllocation, Error::CudaExecution] {
        let mut calls = 0;
        let result = collect_rows(N, |first, count| {
            calls += 1;
            if first == 2496 { Err(error) } else { Ok(vec![1.0; count].into_boxed_slice()) }
        });
        assert_eq!(result, Err(error));
        assert_eq!(calls, 40);
    }
    assert_eq!(collect_rows(639, |_, _| unreachable!()), Err(Error::InvalidDimension));
}
#[test]
fn nonfinite_last_expert_output_refuses_and_signedzero_is_retained() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let result = collect_rows(N, |first, count| {
            let mut values = vec![-0.0; count];
            if first == 2496 {
                values[63] = bad;
            }
            Ok(values.into_boxed_slice())
        });
        assert_eq!(result, Err(Error::NonFinite));
    }
    let zeros = collect_rows(FF, |_, count| Ok(vec![-0.0; count].into_boxed_slice())).unwrap();
    assert!(zeros.iter().all(|v| v.to_bits() == 0x80000000));
    assert_eq!(admit_budget(1, DEVICE_PEAK + 1), Ok(()));
    assert_eq!(admit_budget(1, DEVICE_PEAK), Err(Error::InputAllocation));
    assert_eq!(admit_budget(usize::MAX, usize::MAX), Err(Error::Overflow));
}
