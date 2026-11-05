//! Moved out of the parent file by STRA-338 (same module path as before).

#[test]
fn checked_subspan_refuses_empty_wrap_and_outside_allocation() {
    use crate::Error;
    let h = super::BufferHandle::synthetic(4096);
    assert!(h.checked_subspan(1024, 0, 1024).is_ok());
    assert!(h.checked_subspan(1024, 1023, 1).is_ok());
    for (offset, bytes) in [(0, 0), (1024, 1), (1023, 2), (usize::MAX, 1)] {
        assert!(matches!(
            h.checked_subspan(1024, offset, bytes),
            Err(Error::InvalidSize)
        ));
    }
    assert!(
        super::BufferHandle::synthetic(u64::MAX - 2)
            .checked_subspan(4, 0, 1)
            .is_err()
    );
    assert!(
        super::BufferHandle::synthetic(0)
            .checked_subspan(4, 0, 1)
            .is_err()
    );
}

use super::*;
#[test]
fn matvec_address_extents() {
    assert_eq!(
        BufferHandle(0).validate_extent(4),
        Err(Error::InvalidMatvecShape)
    );
    assert_eq!(
        BufferHandle(1).validate_extent(0),
        Err(Error::InvalidMatvecShape)
    );
    assert_eq!(
        BufferHandle(u64::MAX - 3).validate_extent(4),
        Err(Error::InvalidMatvecShape)
    );
    assert_eq!(BufferHandle(u64::MAX - 4).validate_extent(4), Ok(()));
}
#[test]
fn matvec_raw_storage_survives_owner_moves() {
    let arguments = MatvecArguments::new(
        BufferHandle(11),
        BufferHandle(22),
        BufferHandle(33),
        129,
        u32::MAX,
    );
    let pointer = arguments.storage.as_ptr();
    let moved = vec![arguments].pop().unwrap();
    let churn: Vec<_> = (0..1024).map(|_| Box::new([0xdeadbeefu64; 8])).collect();
    std::hint::black_box(&churn);
    assert_eq!(moved.storage.as_ptr(), pointer);
    // SAFETY: the still-owned raw allocation and every initialized field
    // pointer remain live. Read exactly their documented scalar widths.
    unsafe {
        for (i, expected) in [11u64, 22, 33].into_iter().enumerate() {
            assert_eq!(*(*pointer).parameters[i].cast::<u64>(), expected);
        }
        assert_eq!(*(*pointer).parameters[3].cast::<u32>(), 129);
        assert_eq!(*(*pointer).parameters[4].cast::<u32>(), u32::MAX);
    }
}
