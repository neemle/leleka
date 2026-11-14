//! Test-only mock asset for CPU-side dispatch tests (never reaches CUDA) and the pinned PTX of the Q6/GR previews.
//! The preview entry points check the PTX digest and are kept out of the production asset map.

use super::{Error, Result, inspect_ptx};
#[cfg(test)]
use super::{Asset, H, HC, N, Operation, Receipt, sha256};

#[cfg(test)]
pub(in super::super) fn mock_asset(operation: Operation) -> Asset {
    // CPU only: these bytes are never registered in the production map and
    // never sent to CUDA. The mock owns lookup/launch interpretation.
    let ptx = b"// STRA172 private CPU mock\n\0";
    let receipt = Receipt {
        version: 1,
        source_sha256: [1; 32],
        ptx_sha256: sha256(&ptx[..ptx.len() - 1]),
        oracle_sha256: [2; 32],
        compiler: "CPU mock only",
        compiler_flags: "CPU mock; no CUDA compilation",
        qualification_receipt: "private CPU mock; never production admission",
        comparison: "private control flow only; no numerical proof",
        abi_version: 1,
        topology: if operation == Operation::RouteTop10 { [512, 10, 1] } else { [N as u32, HC as u32, H as u32] },
    };
    Asset { operation, ptx, receipt, pin: receipt }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(crate) fn q6_batch_preview_ptx() -> Result<&'static [u8]> {
    const PTX: &[u8] = concat!(include_str!("../q6_batch_preview.ptx"), "\0").as_bytes();
    const PIN: [u8; 32] = [
        106, 77, 67, 228, 26, 69, 217, 159, 187, 170, 227, 145, 112, 56, 226, 129, 241, 29, 4, 55, 14, 2, 89, 234, 112,
        38, 129, 20, 66, 150, 222, 121,
    ];
    if inspect_ptx(PTX)? != PIN {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(PTX)
}

// Candidate-only experiment entry; never joins the production asset map.
pub(in super::super) fn gr_batch_preview_ptx() -> Result<&'static [u8]> {
    const PTX: &[u8] = concat!(include_str!("../gr_batch_preview.ptx"), "\0").as_bytes();
    const PIN: [u8; 32] = [
        0xc8, 0x56, 0xb6, 0xf5, 0x2d, 0x41, 0xd7, 0xe8, 0xf8, 0x8d, 0x7c, 0x63, 0xed, 0x68, 0x3b, 0x94, 0x73, 0x10,
        0x08, 0x87, 0x10, 0xf6, 0x62, 0xbc, 0xad, 0x0a, 0xfc, 0xed, 0x3e, 0xf6, 0x5c, 0xac,
    ];
    if inspect_ptx(PTX)? != PIN {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(PTX)
}
