//! Isolated pure-content memo proof; never loads a driver or launches PTX.
use super::*;
use std::cell::Cell;

fn checked(asset: &Asset, operation: Operation, memo: &OnceLock<PtxProof>, calls: &Cell<usize>) -> Result<()> {
    asset.validate_with_memo(operation, memo, |ptx| {
        calls.set(calls.get() + 1);
        inspect_ptx(ptx) // The real ASCII/NUL/length/SHA validator, not a stub.
    })
}

fn assert_a_warm_memo_is_inspected_once(
    base: &Asset,
    operation: Operation,
    memo: &OnceLock<PtxProof>,
    calls: &Cell<usize>,
) {
    assert_eq!(checked(base, operation, memo, calls), Ok(()));
    for _ in 0..3 {
        assert_eq!(checked(base, operation, memo, calls), Ok(()));
    }
    assert_eq!(calls.get(), 1);
    let proof = memo.get().unwrap();
    assert!(std::ptr::eq(proof.ptx, base.ptx));
    assert_eq!(proof.digest, inspect_ptx(base.ptx).unwrap());
}

fn assert_a_distinct_allocation_is_fully_checked(
    base: &Asset,
    operation: Operation,
    memo: &OnceLock<PtxProof>,
    calls: &Cell<usize>,
) {
    // Distinct allocation with identical bytes cannot inherit the first proof.
    // Tiny intentional static test allocation: Asset's real contract is static
    // immutable bytes. It is not a GPU resource or a production asset.
    let other: &'static [u8] = Box::leak(base.ptx.to_vec().into_boxed_slice());
    assert!(!std::ptr::eq(other, base.ptx));
    assert_eq!(other, base.ptx);
    let distinct = Asset { operation, ptx: other, receipt: base.receipt, pin: base.pin };
    assert_eq!(checked(&distinct, operation, memo, calls), Ok(()));
    assert_eq!(calls.get(), 2);
    // A one-slot memo still holds the original allocation. The distinct one
    // must remain fully checked on a later call rather than trusting equalSHA.
    assert_eq!(checked(&distinct, operation, memo, calls), Ok(()));
    assert_eq!(calls.get(), 3);
    assert_eq!(checked(base, operation, memo, calls), Ok(()));
    assert_eq!(calls.get(), 3);
}

fn corrupt_receipt_field(case: u32, receipt: &mut Receipt) {
    match case {
        7 => receipt.source_sha256 = [0; 32],
        8 => receipt.oracle_sha256 = [0; 32],
        9 => receipt.compiler = "",
        10 => receipt.compiler_flags = "",
        11 => receipt.qualification_receipt = "",
        12 => receipt.comparison = "",
        _ => unreachable!(),
    }
}

fn corrupt_receipt(case: u32, receipt: &mut Receipt) {
    match case {
        0 => receipt.ptx_sha256 = [0xa5; 32],
        4 => receipt.abi_version = 2,
        5 => receipt.topology = [512, 11, 1],
        6 => receipt.version = 2,
        _ => corrupt_receipt_field(case, receipt),
    }
}

/// The asset and the requested operation of one refused case.
fn corrupted(case: u32, operation: Operation) -> (Asset, Operation) {
    let mut asset = mock_asset(operation);
    let mut request = operation;
    match case {
        1 => asset.receipt.source_sha256 = [3; 32], // receipt/pin mismatch
        2 => asset.operation = Operation::MtpS2DownFull,
        3 => request = Operation::MtpS2DownFull,
        _ => {
            corrupt_receipt(case, &mut asset.receipt);
            asset.pin = asset.receipt;
        }
    }
    (asset, request)
}

fn assert_warm_refusals_never_rescan(base: &Asset, memo: &OnceLock<PtxProof>, calls: &Cell<usize>) {
    for case in 0..13 {
        let (asset, request) = corrupted(case, base.operation);
        assert_eq!(checked(&asset, request, memo, calls), Err(Error::UnsupportedQwenOperation), "warm case {case}");
        assert_eq!(calls.get(), 3, "metadata and memo hash refusal must not rescan");
        assert!(std::ptr::eq(memo.get().unwrap().ptx, base.ptx));
        assert_eq!(memo.get().unwrap().digest, base.receipt.ptx_sha256);
    }
}

fn assert_malformed_ptx_is_refused_and_not_memoised(operation: Operation) {
    let malformed: [&'static [u8]; 5] = [b"", b"\0", b"XY", b"X\0Y\0", b"\xff\0"];
    for bytes in malformed {
        let mut asset = mock_asset(operation);
        asset.ptx = bytes;
        asset.receipt.ptx_sha256 = sha256(&bytes[..bytes.len().saturating_sub(1)]);
        asset.pin = asset.receipt;
        let fresh = OnceLock::new();
        let count = Cell::new(0);
        assert_eq!(checked(&asset, operation, &fresh, &count), Err(Error::UnsupportedQwenOperation));
        assert_eq!(count.get(), 1);
        assert!(fresh.get().is_none());
    }
}

fn assert_a_failed_check_does_not_poison_the_memo(base: &Asset, operation: Operation) {
    let mut wrong_hash = mock_asset(operation);
    wrong_hash.receipt.ptx_sha256 = [0x5a; 32];
    wrong_hash.pin = wrong_hash.receipt;
    let fresh = OnceLock::new();
    let count = Cell::new(0);
    assert_eq!(checked(&wrong_hash, operation, &fresh, &count), Err(Error::UnsupportedQwenOperation));
    assert_eq!(count.get(), 1);
    assert!(fresh.get().is_none());
    // Failure did not reserve/poison the content proof: the first valid asset
    // must inspect once and then warm without another inspector invocation.
    assert_eq!(checked(base, operation, &fresh, &count), Ok(()));
    assert_eq!(checked(base, operation, &fresh, &count), Ok(()));
    assert_eq!(count.get(), 2);
}

#[test]
fn immutable_ptx_memo_rechecks_metadata_and_refuses_failed_content() {
    let operation = Operation::RouteTop10;
    let memo = OnceLock::new();
    let calls = Cell::new(0);
    let base = mock_asset(operation);
    assert_a_warm_memo_is_inspected_once(&base, operation, &memo, &calls);
    assert_a_distinct_allocation_is_fully_checked(&base, operation, &memo, &calls);
    assert_warm_refusals_never_rescan(&base, &memo, &calls);
    assert_malformed_ptx_is_refused_and_not_memoised(operation);
    assert_a_failed_check_does_not_poison_the_memo(&base, operation);
}
