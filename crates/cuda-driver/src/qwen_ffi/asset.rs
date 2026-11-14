//! Sealed PTX asset lookup per Qwen operation, the launch-argument block handed to the driver, and a SHA-256.
//! Arguments owns heap storage whose parameter array points at its own fields; the digest pins the PTX in receipts.

use super::{
    Arguments, Asset, BF16_ASSETS, GDN_ASSETS, GR_ASSETS, KAR_PLE_ASSETS, Layout, MOE_ASSETS, MTP_DENSE_ASSETS,
    MTP_EXTENDED_ASSETS, MTP_INPUT_ASSETS, MTP_S2_FULL_ASSETS, NonNull, Operation, PLE_ASSETS, PLE_VALUE_FULL_ASSET,
    QSA_ASSETS, ROUTE_ASSET, Storage, c_void, ffi,
};

/// The sealed asset of an operation, found in the group that holds it.
pub(in super::super) fn asset(operation: Operation) -> Option<&'static Asset> {
    const GROUPS: [fn(Operation) -> Option<&'static Asset>; 8] = [
        asset_group_0,
        asset_group_1,
        asset_group_2,
        asset_group_3,
        asset_group_4,
        asset_group_5,
        asset_group_6,
        asset_group_7,
    ];
    GROUPS.iter().find_map(|group| group(operation))
}
fn asset_group_0(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::MtpS2GateUpFull => Some(&MTP_S2_FULL_ASSETS[0]),
        Operation::MtpS2DownFull => Some(&MTP_S2_FULL_ASSETS[1]),
        Operation::MtpGrAttentionDown => Some(&MTP_EXTENDED_ASSETS[0]),
        Operation::MtpGrAttentionUp => Some(&MTP_EXTENDED_ASSETS[1]),
        Operation::MtpGrMlpDown => Some(&MTP_EXTENDED_ASSETS[2]),
        Operation::MtpGrMlpUp => Some(&MTP_EXTENDED_ASSETS[3]),
        Operation::MtpQuant2560 => Some(&MTP_EXTENDED_ASSETS[4]),
        Operation::MtpQuant640 => Some(&MTP_EXTENDED_ASSETS[5]),
        _ => None,
    }
}
fn asset_group_1(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::MtpS2GateUp => Some(&MTP_EXTENDED_ASSETS[6]),
        Operation::MtpS2Down => Some(&MTP_EXTENDED_ASSETS[7]),
        Operation::MtpS2Swiglu => Some(&MTP_EXTENDED_ASSETS[8]),
        Operation::MtpEmbeddingNorm => Some(&MTP_INPUT_ASSETS[0]),
        Operation::MtpHiddenNorm => Some(&MTP_INPUT_ASSETS[1]),
        Operation::MtpBroadcast => Some(&MTP_INPUT_ASSETS[2]),
        Operation::MtpDenseChunk => Some(&MTP_DENSE_ASSETS[0]),
        Operation::MtpDenseMerge => Some(&MTP_DENSE_ASSETS[1]),
        _ => None,
    }
}
fn asset_group_2(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::KarPleScatter => Some(&KAR_PLE_ASSETS[0]),
        Operation::KarPleDecode => Some(&KAR_PLE_ASSETS[1]),
        Operation::Down => Some(&BF16_ASSETS[0]),
        Operation::Up => Some(&BF16_ASSETS[1]),
        Operation::InjectProjection => Some(&BF16_ASSETS[2]),
        Operation::Bf16 => Some(&BF16_ASSETS[3]),
        Operation::PleValueFull => Some(&PLE_VALUE_FULL_ASSET),
        Operation::PleValue => Some(&PLE_ASSETS[0]),
        _ => None,
    }
}
fn asset_group_3(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::PleNorm => Some(&PLE_ASSETS[1]),
        Operation::PleGate => Some(&PLE_ASSETS[2]),
        Operation::PleBroadcast => Some(&PLE_ASSETS[3]),
        Operation::PleConv => Some(&PLE_ASSETS[4]),
        Operation::PleResidual => Some(&PLE_ASSETS[5]),
        Operation::Norm => Some(&GR_ASSETS[0]),
        Operation::DownSilu => Some(&GR_ASSETS[1]),
        Operation::LayerGate => Some(&GR_ASSETS[2]),
        _ => None,
    }
}
fn asset_group_4(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::FinalGate => Some(&GR_ASSETS[3]),
        Operation::InjectResidual => Some(&GR_ASSETS[4]),
        Operation::GdnConv => Some(&GDN_ASSETS[0]),
        Operation::GdnQk => Some(&GDN_ASSETS[1]),
        Operation::GdnBeta => Some(&GDN_ASSETS[2]),
        Operation::GdnGate => Some(&GDN_ASSETS[3]),
        Operation::GdnStep => Some(&GDN_ASSETS[4]),
        Operation::GdnOutNorm => Some(&GDN_ASSETS[5]),
        _ => None,
    }
}
fn asset_group_5(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::RouteTop10 => Some(&ROUTE_ASSET),
        Operation::MoeSwiglu => Some(&MOE_ASSETS[0]),
        Operation::MoeSharedScalar => Some(&MOE_ASSETS[1]),
        Operation::MoeSharedScale => Some(&MOE_ASSETS[2]),
        Operation::MoeCombine => Some(&MOE_ASSETS[3]),
        Operation::QsaSplit => Some(&QSA_ASSETS[0]),
        Operation::QsaNormQ => Some(&QSA_ASSETS[1]),
        Operation::QsaNormK => Some(&QSA_ASSETS[2]),
        _ => None,
    }
}
fn asset_group_6(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::QsaNormIndexQ => Some(&QSA_ASSETS[3]),
        Operation::QsaRopeQ => Some(&QSA_ASSETS[4]),
        Operation::QsaRopeK => Some(&QSA_ASSETS[5]),
        Operation::QsaRopeIndexQ => Some(&QSA_ASSETS[6]),
        Operation::QsaIndexAppend => Some(&QSA_ASSETS[7]),
        Operation::QsaPackKv => Some(&QSA_ASSETS[8]),
        Operation::QsaBlockScores => Some(&QSA_ASSETS[9]),
        Operation::QsaBlockTopk => Some(&QSA_ASSETS[10]),
        _ => None,
    }
}
fn asset_group_7(operation: Operation) -> Option<&'static Asset> {
    match operation {
        Operation::QsaAttend => Some(&QSA_ASSETS[11]),
        Operation::QsaGate => Some(&QSA_ASSETS[12]),
        _ => None,
    }
}
/// Point the launch parameter array of `storage` at its own fields.
fn wire_parameters(storage: *mut Storage, operation: Operation, layout: &Layout) {
    // SAFETY: uniquely raw-owned stable allocation. No Box/reference
    // retagging occurs after these self-referential field addresses form.
    unsafe {
        for i in 0..layout.count {
            let parameter = i + usize::from(layout.integer.is_some_and(|(_, index)| index <= i));
            (*storage).parameters[parameter] = (&raw mut (*storage).addresses[i]).cast();
        }
        if let Some((_, index)) = layout.integer {
            (*storage).parameters[index] = (&raw mut (*storage).integer).cast();
        }
        if operation == Operation::MtpDenseChunk {
            (*storage).parameters[6] = (&raw mut (*storage).rows).cast();
            (*storage).parameters[7] = (&raw mut (*storage).columns).cast();
        } else if layout.projection {
            (*storage).parameters[3] = (&raw mut (*storage).rows).cast();
            (*storage).parameters[4] = (&raw mut (*storage).columns).cast();
        } else if operation.has_epsilon() {
            (*storage).parameters[layout.count] = (&raw mut (*storage).epsilon).cast();
        }
    }
}
impl Arguments {
    #[cfg(test)]
    pub(in super::super) fn new(operation: Operation, handles: [ffi::BufferHandle; 9], epsilon: f32) -> Self {
        let layout = operation.layout();
        let mut full = [handles[0]; 9];
        full.copy_from_slice(&handles);
        Self::with_layout(operation, layout, full, epsilon)
    }
    pub(in super::super) fn with_layout(
        operation: Operation,
        layout: Layout,
        handles: [ffi::BufferHandle; 9],
        epsilon: f32,
    ) -> Self {
        let storage = Box::into_raw(Box::new(Storage {
            addresses: handles.map(ffi::BufferHandle::qwen_address),
            rows: layout.rows,
            columns: layout.columns,
            epsilon,
            integer: layout.integer.map_or(0, |(value, _)| value),
            parameters: [std::ptr::null_mut(); 10],
        }));
        wire_parameters(storage, operation, &layout);
        Self {
            storage: NonNull::new(storage).expect("Box allocation is non-null"),
            layout,
            operation,
            #[cfg(test)]
            drop_observer: None,
        }
    }
    pub(in super::super) fn layout(&self) -> Layout {
        self.layout
    }
    pub(in super::super) fn operation(&self) -> Operation {
        self.operation
    }
    #[cfg(test)]
    pub(in super::super) fn observe_drop(mut self, observer: std::rc::Rc<std::cell::Cell<usize>>) -> Self {
        self.drop_observer = Some(observer);
        self
    }
    pub(in super::super) fn parameters(&mut self) -> *mut *mut c_void {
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

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];
pub(crate) fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let bit_length = (bytes.len() as u64).wrapping_mul(8).to_be_bytes();
    let blocks = bytes.len() / 64 + if bytes.len() % 64 < 56 { 1 } else { 2 };
    for block in 0..blocks {
        let w = sha256_schedule(&sha256_block(bytes, (block, blocks), bit_length));
        sha256_compress(&mut state, &w);
    }
    let mut out = [0u8; 32];
    for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        chunk.copy_from_slice(&value.to_be_bytes());
    }
    out
}
/// The padded 64-byte block `block` of `blocks`: the message, a 0x80 byte, zeros and the bit length.
fn sha256_block(bytes: &[u8], (block, blocks): (usize, usize), bit_length: [u8; 8]) -> [u8; 64] {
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
    data
}
/// The 64-word message schedule of a block.
fn sha256_schedule(data: &[u8; 64]) -> [u32; 64] {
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
    w
}
/// The 64 rounds over one scheduled block, added into `state`.
fn sha256_compress(state: &mut [u32; 8], w: &[u32; 64]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let t1 = h
            .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
            .wrapping_add((e & f) ^ (!e & g))
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let t2 =
            (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add((a & b) ^ (a & c) ^ (b & c));
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (old, new) in state.iter_mut().zip([a, b, c, d, e, f, g, h, 0]) {
        *old = old.wrapping_add(new);
    }
}
