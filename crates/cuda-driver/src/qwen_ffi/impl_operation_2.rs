//! Moved out of the parent module by STRA-338: impl Operation, fn kar_ple_layout, fn bf16_layout, fn inspect_ptx, impl Asset, fn ple_asset ....

#[allow(unused_imports)]
use super::*;


impl Operation {
    pub(in super::super) fn has_epsilon(self) -> bool {
        matches!(self, Self::Norm | Self::GdnQk | Self::GdnOutNorm)
    }
}

pub(in super::super) fn kar_ple_layout(operation: Operation, value: u32) -> Result<Layout> {
    let (bytes, align, count, outputs, grid, block, parameter) = match operation {
        Operation::KarPleScatter if (1..=16).contains(&value) => (
            [67_108_864, value as usize * 56, 0, 0, 0, 0, 0, 0, 0],
            [1, 4, 1, 1, 1, 1, 1, 1, 0],
            2,
            1,
            value,
            64,
            2,
        ),
        Operation::KarPleDecode if (1..=65_535).contains(&value) => (
            [67_108_864, 64, value as usize * 8, 10_240, 0, 0, 0, 0, 0],
            [1, 4, 2, 4, 1, 1, 1, 1, 0],
            4,
            8,
            16,
            256,
            4,
        ),
        _ => return Err(Error::InvalidQwenShape),
    };
    Ok(Layout {
        bytes,
        align,
        count,
        outputs,
        rows: 16,
        columns: 160,
        grid,
        grid_y: 1,
        grid_z: 1,
        shared_bytes: 0,
        integer: Some((value, parameter)),
        block,
        block_y: 1,
        projection: false,
    })
}

pub(in super::super) fn bf16_layout(rows: usize, columns: usize) -> Result<Layout> {
    let invalid = Error::InvalidBf16ProjectionShape;
    if rows == 0
        || columns == 0
        || rows > i32::MAX as usize
        || columns > i32::MAX as usize
        || !columns.is_multiple_of(2)
    {
        return Err(invalid);
    }
    let weights = rows
        .checked_mul(columns)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| invalid.clone())?;
    let activation = columns.checked_mul(4).ok_or_else(|| invalid.clone())?;
    let output = rows.checked_mul(4).ok_or_else(|| invalid.clone())?;
    for bytes in [weights, activation, output] {
        crate::valid_size(bytes).map_err(|_| invalid.clone())?;
    }
    let mut block = 32;
    let mut best = columns.div_ceil(64);
    for candidate in (64..=256).step_by(32) {
        let iterations = columns.div_ceil(2 * candidate);
        if iterations < best {
            best = iterations;
            block = candidate;
        }
    }
    Ok(Layout {
        bytes: [weights, activation, output, 0, 0, 0, 0, 0, 0],
        align: [4, 8, 4, 1, 1, 1, 1, 1, 0],
        count: 3,
        outputs: 4,
        rows: rows as u32,
        columns: columns as u32,
        grid: rows as u32,
        grid_y: 1,
        shared_bytes: 0,
        integer: None,
        grid_z: 1,
        block: block as u32,
        block_y: 1,
        projection: true,
    })
}

pub(super) fn inspect_ptx(ptx: &'static [u8]) -> Result<[u8; 32]> {
    if ptx.len() < 2
        || ptx.last() != Some(&0)
        || ptx[..ptx.len() - 1].contains(&0)
        || !ptx.is_ascii()
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(sha256(&ptx[..ptx.len() - 1]))
}
impl Asset {
    pub(in super::super) fn validate(&self, operation: Operation) -> Result<()> {
        self.validate_with_memo(operation, &PTX_PROOFS[operation as usize], inspect_ptx)
    }
    pub(super) fn validate_with_memo(
        &self,
        operation: Operation,
        memo: &OnceLock<PtxProof>,
        inspect: impl FnOnce(&'static [u8]) -> Result<[u8; 32]>,
    ) -> Result<()> {
        if self.operation != operation
            || self.receipt != self.pin
            || self.receipt.version != 1
            || self.receipt.abi_version != 1
            || self.receipt.topology
                != if operation == Operation::RouteTop10 {
                    [512, 10, 1]
                } else {
                    [N as u32, HC as u32, H as u32]
                }
            || self.receipt.source_sha256 == [0; 32]
            || self.receipt.oracle_sha256 == [0; 32]
            || self.receipt.compiler.is_empty()
            || self.receipt.compiler_flags.is_empty()
            || self.receipt.qualification_receipt.is_empty()
            || self.receipt.comparison.is_empty()
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        // Slice pointer equality includes length. Equal bytes at another
        // allocation do not inherit this proof. The static allocation cannot
        // change through safe Rust while retained by this immutable reference.
        if let Some(proof) = memo.get().filter(|proof| std::ptr::eq(proof.ptx, self.ptx)) {
            return if proof.digest == self.receipt.ptx_sha256 {
                Ok(())
            } else {
                Err(Error::UnsupportedQwenOperation)
            };
        }
        let digest = inspect(self.ptx)?;
        if digest != self.receipt.ptx_sha256 {
            return Err(Error::UnsupportedQwenOperation);
        }
        // A racing initializer may have retained another allocation. This
        // invocation still has its own complete successful validation, and a
        // later call uses the proof only if its exact allocation matches.
        let _ = memo.set(PtxProof {
            ptx: self.ptx,
            digest,
        });
        Ok(())
    }
}
pub(super) const fn ple_asset(operation: Operation) -> Asset {
    Asset {
        operation,
        ptx: concat!(include_str!("../ple_fixed.ptx"), "\0").as_bytes(),
        receipt: PLE_RECEIPT,
        pin: PLE_RECEIPT,
    }
}
pub(super) const fn gr_asset(operation: Operation) -> Asset {
    Asset {
        operation,
        ptx: concat!(include_str!("../gr_fixed.ptx"), "\0").as_bytes(),
        receipt: GR_RECEIPT,
        pin: GR_RECEIPT,
    }
}
pub(super) const fn gdn_asset(operation: Operation) -> Asset {
    Asset {
        operation,
        ptx: concat!(include_str!("../gdn_fixed.ptx"), "\0").as_bytes(),
        receipt: GDN_RECEIPT,
        pin: GDN_RECEIPT,
    }
}
pub(super) const fn moe_asset(operation: Operation) -> Asset {
    Asset {
        operation,
        ptx: concat!(include_str!("../moe_fixed.ptx"), "\0").as_bytes(),
        receipt: MOE_RECEIPT,
        pin: MOE_RECEIPT,
    }
}
pub(super) const fn qsa_asset(operation: Operation) -> Asset {
    let (ptx, receipt) = match operation {
        Operation::QsaSplit
        | Operation::QsaNormQ
        | Operation::QsaNormK
        | Operation::QsaNormIndexQ
        | Operation::QsaRopeQ
        | Operation::QsaRopeK
        | Operation::QsaRopeIndexQ
        | Operation::QsaIndexAppend
        | Operation::QsaPackKv => (
            concat!(include_str!("../../assets/qwen_qsa_native.ptx"), "\0").as_bytes(),
            QSA_NATIVE_RECEIPT,
        ),
        Operation::QsaBlockScores | Operation::QsaBlockTopk => (
            concat!(include_str!("../../assets/qwen_qsa_select.ptx"), "\0").as_bytes(),
            QSA_SELECT_RECEIPT,
        ),
        Operation::QsaAttend => (
            concat!(include_str!("../../assets/qwen_qsa_attention.ptx"), "\0").as_bytes(),
            QSA_ATTENTION_RECEIPT,
        ),
        Operation::QsaGate => (
            concat!(
                include_str!("../../assets/qwen_qsa_attention_native.ptx"),
                "\0"
            )
            .as_bytes(),
            QSA_GATE_RECEIPT,
        ),
        _ => panic!("not a fixed QSA operation"),
    };
    Asset {
        operation,
        ptx,
        receipt,
        pin: receipt,
    }
}
