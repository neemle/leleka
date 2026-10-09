//! Private fixed GR ABI. No executable or entry name comes from a caller.
use crate::{Error, Result, ffi};
use std::{
    ffi::{CStr, c_void},
    ptr::NonNull,
};

pub(super) const N: usize = 2560;
pub(super) const HC: usize = 4;
pub(super) const H: usize = 320;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Operation {
    Down,
    Up,
    InjectProjection,
    Norm,
    DownSilu,
    LayerGate,
    FinalGate,
    InjectResidual,
    Bf16,
    RouteTop10,
}
pub(super) const OPERATIONS: [Operation; 10] = [
    Operation::Down,
    Operation::Up,
    Operation::InjectProjection,
    Operation::Norm,
    Operation::DownSilu,
    Operation::LayerGate,
    Operation::FinalGate,
    Operation::InjectResidual,
    Operation::Bf16,
    Operation::RouteTop10,
];

impl Operation {
    pub(super) fn entry(self) -> &'static CStr {
        match self {
            Self::Down | Self::Up | Self::InjectProjection | Self::Bf16 => c"leleka_bf16_f32_mmvf",
            Self::Norm => c"leleka_gr_norm_f32",
            Self::DownSilu => c"leleka_gr_down_silu_hc_f32",
            Self::LayerGate => c"leleka_gr_gate_mean_layer_fused_f32",
            Self::FinalGate => c"leleka_gr_gate_mean_final_unfused_f32",
            Self::InjectResidual => c"leleka_gr_inject_residual_f32",
            Self::RouteTop10 => c"leleka_moe_route_top10",
        }
    }
    pub(super) fn layout(self) -> Layout {
        if self == Self::RouteTop10 {
            return Layout {
                bytes: [2048, 40, 40, 0],
                align: [4; 4],
                count: 3,
                outputs: 6,
                rows: 512,
                columns: 1,
                grid: 1,
                block: 32,
                block_y: 8,
                projection: false,
            };
        }
        match self {
            Self::Down => return bf16_layout(H, HC * N).expect("fixed down geometry"),
            Self::Up => return bf16_layout(HC * N, H).expect("fixed up geometry"),
            Self::InjectProjection => {
                return bf16_layout(HC, HC * N).expect("fixed inject geometry");
            }
            _ => (),
        }
        if self == Self::Bf16 {
            // Only a private CPU fixture uses this minimal layout. Public
            // BF16 calls always supply the fully checked actual dimensions.
            return bf16_layout(1, 2).expect("fixed minimal BF16 geometry");
        }
        // Native indices and geometry are bounded constants, never supplied by
        // a caller. Each projection uses W:u64,X:u64,Y:u64,M:u32,N:u32.
        // Other entries use their ordered buffer pointers, then epsilon only
        // for Norm; fixed N/HC/H live in the qualified executable contract.
        let (bytes, align, count, outputs, rows, columns, block) = match self {
            Self::Down | Self::Up | Self::InjectProjection => {
                unreachable!("checked fixed MMVF geometry above")
            }
            Self::Norm => (
                [4 * HC * N, 4 * HC * N, 4 * HC * N, 0],
                [4; 4],
                3,
                4,
                HC,
                N,
                1024,
            ),
            Self::DownSilu => ([4 * H, 4 * H, 0, 0], [4; 4], 2, 2, H, 1, 256),
            Self::LayerGate | Self::FinalGate => (
                [4 * HC * N, 4 * HC * N, 4 * HC * N, 4 * N],
                [4; 4],
                4,
                12,
                N,
                HC,
                256,
            ),
            Self::InjectResidual => (
                [4 * HC * N, 4 * N, 4 * HC, 4 * HC * N],
                [4; 4],
                4,
                8,
                HC * N,
                1,
                256,
            ),
            Self::Bf16 => unreachable!("minimal checked geometry above"),
            Self::RouteTop10 => unreachable!("fixed router geometry above"),
        };
        let projection = matches!(self, Self::Down | Self::Up | Self::InjectProjection);
        let grid = if projection || self == Self::Norm {
            rows
        } else {
            rows.div_ceil(block)
        };
        Layout {
            bytes,
            align,
            count,
            outputs,
            rows: rows as u32,
            columns: columns as u32,
            grid: grid as u32,
            block: block as u32,
            block_y: 1,
            projection,
        }
    }
}

pub(super) fn bf16_layout(rows: usize, columns: usize) -> Result<Layout> {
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
        bytes: [weights, activation, output, 0],
        align: [4, 8, 4, 1],
        count: 3,
        outputs: 4,
        rows: rows as u32,
        columns: columns as u32,
        grid: rows as u32,
        block: block as u32,
        block_y: 1,
        projection: true,
    })
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub bytes: [usize; 4],
    pub align: [u64; 4],
    pub count: usize,
    pub outputs: u8,
    pub rows: u32,
    pub columns: u32,
    pub grid: u32,
    pub block: u32,
    pub block_y: u32,
    pub projection: bool,
}

/// Immutable producer receipt. Only the closed map below can admit production
/// bytes. Its pin is separately frozen; computing a hash is not qualification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Receipt {
    pub version: u32,
    pub source_sha256: [u8; 32],
    // Frozen file bytes excluding the single ABI-only terminating NUL.
    pub ptx_sha256: [u8; 32],
    pub oracle_sha256: [u8; 32],
    pub compiler: &'static str,
    pub compiler_flags: &'static str,
    pub qualification_receipt: &'static str,
    pub comparison: &'static str,
    pub abi_version: u32,
    pub topology: [u32; 3],
}
pub(super) struct Asset {
    pub operation: Operation,
    pub ptx: &'static [u8],
    pub receipt: Receipt,
    pub pin: Receipt,
}
impl Asset {
    pub(super) fn validate(&self, operation: Operation) -> Result<()> {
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
            || self.ptx.len() < 2
            || self.ptx.last() != Some(&0)
            || self.ptx[..self.ptx.len() - 1].contains(&0)
            || !self.ptx.is_ascii()
            || sha256(&self.ptx[..self.ptx.len() - 1]) != self.receipt.ptx_sha256
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(())
    }
}
// Finite router component admission. This is not a full-model capability.
const ROUTE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x4b, 0xd2, 0xc9, 0xc4, 0xe1, 0x0b, 0x9a, 0xa0, 0xbc, 0xc2, 0xb1, 0xa8, 0x60, 0xf6, 0x7d,
        0xb0, 0x4f, 0x01, 0xd1, 0x7f, 0x59, 0xc9, 0x3b, 0xde, 0xa0, 0xae, 0x42, 0x67, 0x90, 0xd6,
        0x73, 0x73,
    ],
    ptx_sha256: [
        0x48, 0x04, 0xcc, 0xad, 0xee, 0x77, 0xaa, 0xbd, 0xa8, 0x80, 0xfb, 0xc0, 0xa5, 0xb3, 0x4f,
        0x10, 0xe8, 0x58, 0x51, 0xc1, 0x69, 0xea, 0xa8, 0x96, 0xf3, 0x31, 0x4b, 0xed, 0x64, 0x78,
        0xe2, 0x25,
    ],
    oracle_sha256: [
        0x00, 0x6c, 0xde, 0x3f, 0xa5, 0xbc, 0xdb, 0x72, 0x1c, 0x8e, 0x8d, 0x8a, 0x7b, 0xdc, 0x10,
        0x94, 0xb1, 0xd2, 0xff, 0x09, 0xec, 0x7b, 0xdc, 0x9b, 0x3a, 0x18, 0x55, 0xe4, 0x94, 0xd8,
        0xd3, 0x9e,
    ],
    compiler: "NVCC 12.8.93; CUDA 12.8.1; GCC 13.3",
    compiler_flags: "-ptx -O3 -std=c++17 -arch=compute_120; no --use_fast_math",
    qualification_receipt: "STRA-166 b31a40ef-50b1-4ece-8d9d-1467c1feb388",
    comparison: "RTX5090 driver595.91.07: five synthetic cases, 50 IDs and 50 F32 weight bits exact against unchanged native oracle; model quality unqualified",
    abi_version: 1,
    topology: [512, 10, 1],
};
const ROUTE_ASSET: Asset = Asset {
    operation: Operation::RouteTop10,
    ptx: concat!(include_str!("moe_route_top10.ptx"), "\0").as_bytes(),
    receipt: ROUTE_RECEIPT,
    pin: ROUTE_RECEIPT,
};
pub(super) fn asset(operation: Operation) -> Option<&'static Asset> {
    // Remaining GR/BF16 producers have not delivered complete qualification.
    match operation {
        Operation::Down
        | Operation::Up
        | Operation::InjectProjection
        | Operation::Norm
        | Operation::DownSilu
        | Operation::LayerGate
        | Operation::FinalGate
        | Operation::InjectResidual
        | Operation::Bf16 => None,
        Operation::RouteTop10 => Some(&ROUTE_ASSET),
    }
}

struct Storage {
    addresses: [u64; 4],
    rows: u32,
    columns: u32,
    epsilon: f32,
    parameters: [*mut c_void; 5],
}
pub(super) struct Arguments {
    storage: NonNull<Storage>,
    layout: Layout,
    operation: Operation,
    #[cfg(test)]
    drop_observer: Option<std::rc::Rc<std::cell::Cell<usize>>>,
}
impl Arguments {
    #[cfg(test)]
    pub(super) fn new(operation: Operation, handles: [ffi::BufferHandle; 4], epsilon: f32) -> Self {
        let layout = operation.layout();
        Self::with_layout(operation, layout, handles, epsilon)
    }
    pub(super) fn with_layout(
        operation: Operation,
        layout: Layout,
        handles: [ffi::BufferHandle; 4],
        epsilon: f32,
    ) -> Self {
        let storage = Box::into_raw(Box::new(Storage {
            addresses: handles.map(ffi::BufferHandle::qwen_address),
            rows: layout.rows,
            columns: layout.columns,
            epsilon,
            parameters: [std::ptr::null_mut(); 5],
        }));
        // SAFETY: uniquely raw-owned stable allocation. No Box/reference
        // retagging occurs after these self-referential field addresses form.
        unsafe {
            for i in 0..layout.count {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            if layout.projection {
                (*storage).parameters[3] = (&raw mut (*storage).rows).cast();
                (*storage).parameters[4] = (&raw mut (*storage).columns).cast();
            } else if operation == Operation::Norm {
                (*storage).parameters[3] = (&raw mut (*storage).epsilon).cast();
            }
        }
        Self {
            storage: NonNull::new(storage).expect("Box allocation is non-null"),
            layout,
            operation,
            #[cfg(test)]
            drop_observer: None,
        }
    }
    pub(super) fn layout(&self) -> Layout {
        self.layout
    }
    pub(super) fn operation(&self) -> Operation {
        self.operation
    }
    #[cfg(test)]
    pub(super) fn observe_drop(mut self, observer: std::rc::Rc<std::cell::Cell<usize>>) -> Self {
        self.drop_observer = Some(observer);
        self
    }
    pub(super) fn parameters(&mut self) -> *mut *mut c_void {
        // SAFETY: caller owns this storage until completed launch+restore, or
        // forgets it permanently on uncertainty. No references are formed.
        unsafe { (&raw mut (*self.storage.as_ptr()).parameters).cast() }
    }
}
impl Drop for Arguments {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(observer) = &self.drop_observer {
            observer.set(observer.get() + 1);
        }
        // SAFETY: exactly one owner, dropped only before launch or after known
        // completion/restoration; ambiguous completion forgets this owner.
        unsafe {
            drop(Box::from_raw(self.storage.as_ptr()));
        }
    }
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_length = (bytes.len() as u64).wrapping_mul(8).to_be_bytes();
    let blocks = bytes.len() / 64 + if bytes.len() % 64 < 56 { 1 } else { 2 };
    for block in 0..blocks {
        let mut data = [0u8; 64];
        for (i, b) in data.iter_mut().enumerate() {
            let position = block * 64 + i;
            *b = if position < bytes.len() {
                bytes[position]
            } else if position == bytes.len() {
                0x80
            } else if position >= blocks * 64 - 8 {
                bit_length[position - (blocks * 64 - 8)]
            } else {
                0
            };
        }
        let mut w = [0u32; 64];
        for (i, chunk) in data.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            w[i] = w[i - 16]
                .wrapping_add(x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3))
                .wrapping_add(w[i - 7])
                .wrapping_add(y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10));
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let t1 = h
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (old, new) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *old = old.wrapping_add(new);
        }
    }
    let mut out = [0u8; 32];
    for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        chunk.copy_from_slice(&value.to_be_bytes());
    }
    out
}

#[cfg(test)]
pub(super) fn mock_asset(operation: Operation) -> Asset {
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
        topology: if operation == Operation::RouteTop10 {
            [512, 10, 1]
        } else {
            [N as u32, HC as u32, H as u32]
        },
    };
    Asset {
        operation,
        ptx,
        receipt,
        pin: receipt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qwen_hash_known_vectors_and_padding_boundaries() {
        let hex = |bytes: &[u8]| {
            sha256(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        assert_eq!(
            hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
    #[test]
    fn qwen_raw_abi_remains_stable_after_moves() {
        for op in OPERATIONS {
            let handles = [11, 22, 33, 44].map(ffi::BufferHandle::synthetic);
            let args = Arguments::new(op, handles, 1e-6);
            let pointer = args.storage.as_ptr();
            let mut moved = vec![args].pop().unwrap();
            let churn: Vec<_> = (0..64).map(|_| Box::new([0xdeadu64; 16])).collect();
            std::hint::black_box(churn);
            assert_eq!(pointer, moved.storage.as_ptr());
            let layout = op.layout();
            let table = moved.parameters();
            // SAFETY: read exactly the live owner's initialized scalar fields;
            // private ABI pointer table is valid across the owner moves above.
            unsafe {
                for (i, expected) in [11u64, 22, 33, 44].iter().enumerate().take(layout.count) {
                    assert_eq!(*(*table.add(i)).cast::<u64>(), *expected);
                }
                if layout.projection {
                    assert_eq!(*(*table.add(3)).cast::<u32>(), layout.rows);
                    assert_eq!(*(*table.add(4)).cast::<u32>(), layout.columns);
                } else if op == Operation::Norm {
                    assert_eq!(
                        (*(*table.add(3)).cast::<f32>()).to_bits(),
                        1e-6f32.to_bits()
                    );
                }
            }
        }
    }
    #[test]
    fn qwen_router_has_exact_three_pointer_abi_and_32_by_8_geometry() {
        let op = Operation::RouteTop10;
        let layout = op.layout();
        assert_eq!(op.entry(), c"leleka_moe_route_top10");
        assert_eq!(layout.bytes, [2048, 40, 40, 0]);
        assert_eq!((layout.grid, layout.block, layout.block_y), (1, 32, 8));
        assert_eq!(layout.count, 3);
        assert!(!layout.projection);
        let mut args = Arguments::new(op, [11, 22, 33, 44].map(ffi::BufferHandle::synthetic), 0.0);
        let parameters = args.parameters();
        // SAFETY: read the initialized private table while its owner is live.
        // The exact router ABI has no hidden scalar/status/count arguments.
        unsafe {
            assert!((*parameters.add(3)).is_null());
            assert!((*parameters.add(4)).is_null());
        }
        assert!(asset(op).is_none());
    }
}
