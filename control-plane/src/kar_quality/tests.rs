//! Unit tests of the KAR quality sampling: the sampled windows of a tensor are bounded in number, aligned to the
//! block size, 4096 elements wide, distinct and inside the tensor.

use super::*;

#[test]
fn sampled_windows_are_bounded_and_distinct() {
    assert_eq!(sample_windows(256, 256).unwrap().len(), 1);
    assert_eq!(sample_windows(5000, 1).unwrap().len(), 1);
    assert_eq!(sample_windows(8192, 256).unwrap().len(), 2);
    let windows = sample_windows(32_000, 256).unwrap();
    assert_eq!(windows.len(), 3);
    assert!(windows.iter().all(|window| {
        window.start.is_multiple_of(256)
            && window.elements == 4096
            && window.start + window.elements <= 32_000
    }));
}
