//! Isolated pure-content memo proof; never loads a driver or launches PTX.
use super::*;
use std::cell::Cell;

fn checked(
    asset: &Asset,
    operation: Operation,
    memo: &OnceLock<PtxProof>,
    calls: &Cell<usize>,
) -> Result<()> {
    asset.validate_with_memo(operation, memo, |ptx| {
        calls.set(calls.get() + 1);
        inspect_ptx(ptx) // The real ASCII/NUL/length/SHA validator, not a stub.
    })
}

#[test]
fn immutable_ptx_memo_rechecks_metadata_and_refuses_failed_content() {
    let operation = Operation::RouteTop10;
    let memo = OnceLock::new();
    let calls = Cell::new(0);
    let base = mock_asset(operation);
    assert_eq!(checked(&base, operation, &memo, &calls), Ok(()));
    for _ in 0..3 {
        assert_eq!(checked(&base, operation, &memo, &calls), Ok(()));
    }
    assert_eq!(calls.get(), 1);
    let proof = memo.get().unwrap();
    assert!(std::ptr::eq(proof.ptx, base.ptx));
    assert_eq!(proof.digest, inspect_ptx(base.ptx).unwrap());
    // Distinct allocation with identical bytes cannot inherit the first proof.
    // Tiny intentional static test allocation: Asset's real contract is static
    // immutable bytes. It is not a GPU resource or a production asset.
    let other: &'static [u8] = Box::leak(base.ptx.to_vec().into_boxed_slice());
    assert!(!std::ptr::eq(other, base.ptx));
    assert_eq!(other, base.ptx);
    let distinct = Asset {
        operation,
        ptx: other,
        receipt: base.receipt,
        pin: base.pin,
    };
    assert_eq!(checked(&distinct, operation, &memo, &calls), Ok(()));
    assert_eq!(calls.get(), 2);
    // A one-slot memo still holds the original allocation. The distinct one
    // must remain fully checked on a later call rather than trusting equalSHA.
    assert_eq!(checked(&distinct, operation, &memo, &calls), Ok(()));
    assert_eq!(calls.get(), 3);
    assert_eq!(checked(&base, operation, &memo, &calls), Ok(()));
    assert_eq!(calls.get(), 3);
    for case in 0..13 {
        let mut asset = mock_asset(operation);
        let mut request = operation;
        match case {
            0 => {
                asset.receipt.ptx_sha256 = [0xa5; 32];
                asset.pin = asset.receipt;
            }
            1 => asset.receipt.source_sha256 = [3; 32], // receipt/pin mismatch
            2 => asset.operation = Operation::MtpS2DownFull,
            3 => request = Operation::MtpS2DownFull,
            4 => {
                asset.receipt.abi_version = 2;
                asset.pin = asset.receipt;
            }
            5 => {
                asset.receipt.topology = [512, 11, 1];
                asset.pin = asset.receipt;
            }
            6 => {
                asset.receipt.version = 2;
                asset.pin = asset.receipt;
            }
            7 => {
                asset.receipt.source_sha256 = [0; 32];
                asset.pin = asset.receipt;
            }
            8 => {
                asset.receipt.oracle_sha256 = [0; 32];
                asset.pin = asset.receipt;
            }
            9 => {
                asset.receipt.compiler = "";
                asset.pin = asset.receipt;
            }
            10 => {
                asset.receipt.compiler_flags = "";
                asset.pin = asset.receipt;
            }
            11 => {
                asset.receipt.qualification_receipt = "";
                asset.pin = asset.receipt;
            }
            12 => {
                asset.receipt.comparison = "";
                asset.pin = asset.receipt;
            }
            _ => unreachable!(),
        }
        assert_eq!(
            checked(&asset, request, &memo, &calls),
            Err(Error::UnsupportedQwenOperation),
            "warm case {case}"
        );
        assert_eq!(
            calls.get(),
            3,
            "metadata and memo hash refusal must not rescan"
        );
        assert!(std::ptr::eq(memo.get().unwrap().ptx, base.ptx));
        assert_eq!(memo.get().unwrap().digest, base.receipt.ptx_sha256);
    }
    let malformed: [&'static [u8]; 5] = [b"", b"\0", b"XY", b"X\0Y\0", b"\xff\0"];
    for bytes in malformed {
        let mut asset = mock_asset(operation);
        asset.ptx = bytes;
        asset.receipt.ptx_sha256 = sha256(&bytes[..bytes.len().saturating_sub(1)]);
        asset.pin = asset.receipt;
        let fresh = OnceLock::new();
        let count = Cell::new(0);
        assert_eq!(
            checked(&asset, operation, &fresh, &count),
            Err(Error::UnsupportedQwenOperation)
        );
        assert_eq!(count.get(), 1);
        assert!(fresh.get().is_none());
    }
    let mut wrong_hash = mock_asset(operation);
    wrong_hash.receipt.ptx_sha256 = [0x5a; 32];
    wrong_hash.pin = wrong_hash.receipt;
    let fresh = OnceLock::new();
    let count = Cell::new(0);
    assert_eq!(
        checked(&wrong_hash, operation, &fresh, &count),
        Err(Error::UnsupportedQwenOperation)
    );
    assert_eq!(count.get(), 1);
    assert!(fresh.get().is_none());
    // Failure did not reserve/poison the content proof: the first valid asset
    // must inspect once and then warm without another inspector invocation.
    assert_eq!(checked(&base, operation, &fresh, &count), Ok(()));
    assert_eq!(checked(&base, operation, &fresh, &count), Ok(()));
    assert_eq!(count.get(), 2);
}
