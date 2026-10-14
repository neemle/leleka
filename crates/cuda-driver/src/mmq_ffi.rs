//! Closed ABI storage for immutable upstream MMQ entries; owned through sync.
use super::*;
use crate::mmq::Layout;
use std::ffi::c_void;
#[repr(C)]
struct Storage {
    addresses: [u64; 7],
    wide: [i64; 5],
    integers: [i32; 11],
    divisors: [[u32; 3]; 6],
    parameters: [*mut c_void; 24],
}
struct Owned(std::ptr::NonNull<Storage>);
impl Owned {
    fn new() -> Self {
        let p = Box::into_raw(Box::new(Storage {
            addresses: [0; 7],
            wide: [0; 5],
            integers: [0; 11],
            divisors: [[0; 3]; 6],
            parameters: [std::ptr::null_mut(); 24],
        }));
        Self(std::ptr::NonNull::new(p).expect("Box is non-null"))
    }
    fn parameters(&mut self) -> *mut *mut c_void {
        // SAFETY: stable uniquely owned storage, retained by caller through completion.
        unsafe { (&raw mut (*self.0.as_ptr()).parameters).cast() }
    }
}
impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: owner is reconstructed once after completion; facade forgets on uncertainty.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) }
    }
}
fn fastdiv(d: u32) -> [u32; 3] {
    let l = 32 - (d - 1).leading_zeros();
    [
        (((1u64 << 32) * ((1u64 << l) - u64::from(d)) / u64::from(d)) + 1) as u32,
        l,
        d,
    ]
}
pub(crate) struct MmqQuantArguments(Owned);
impl MmqQuantArguments {
    pub(crate) fn new(input: BufferHandle, packed: BufferHandle, l: Layout) -> Self {
        let owner = Owned::new();
        // SAFETY: private construction admits closed shape, matching exact 11-param ABI.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..3].copy_from_slice(&[input.0, 0, packed.0]);
            s.wide = [
                i64::from(l.columns),
                i64::from(l.columns),
                i64::from(l.columns * l.tokens),
                i64::from(l.columns * l.tokens),
                i64::from(l.padded_columns),
            ];
            s.integers[..3].copy_from_slice(&[l.tokens as i32, 1, 0]);
            for i in 0..3 {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
            }
            for i in 0..5 {
                s.parameters[i + 3] = (&raw mut s.wide[i]).cast();
            }
            for i in 0..3 {
                s.parameters[i + 8] = (&raw mut s.integers[i]).cast();
            }
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}
pub(crate) struct MmqArguments(Owned);
impl MmqArguments {
    pub(crate) fn new(
        weights: BufferHandle,
        packed: BufferHandle,
        output: BufferHandle,
        tmp: Option<BufferHandle>,
        l: Layout,
    ) -> Self {
        let owner = Owned::new();
        // SAFETY: private exact upstream 24-param ABI, null unused one-expert inputs.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses = [
                weights.0,
                packed.0,
                0,
                0,
                output.0,
                tmp.map_or(0, |p| p.0),
                0,
            ];
            s.divisors = [
                fastdiv(l.columns / l.qk),
                fastdiv(1),
                fastdiv(1),
                fastdiv(1),
                fastdiv(1),
                fastdiv(1),
            ];
            s.integers = [
                l.rows as i32,
                l.tokens as i32,
                (l.columns / l.qk) as i32,
                l.tokens as i32,
                l.rows as i32,
                (l.rows * l.columns / l.qk) as i32,
                (l.payload / 4) as i32,
                (l.rows * l.tokens) as i32,
                (l.rows * l.columns / l.qk) as i32,
                (l.payload / 4) as i32,
                (l.rows * l.tokens) as i32,
            ];
            for i in 0..7 {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
            }
            s.parameters[7] = (&raw mut s.divisors[0]).cast();
            for i in 0..5 {
                s.parameters[i + 8] = (&raw mut s.integers[i]).cast();
            }
            s.parameters[13] = (&raw mut s.divisors[1]).cast();
            s.parameters[14] = (&raw mut s.divisors[2]).cast();
            for i in 0..3 {
                s.parameters[i + 15] = (&raw mut s.integers[i + 5]).cast();
            }
            s.parameters[18] = (&raw mut s.divisors[3]).cast();
            s.parameters[19] = (&raw mut s.divisors[4]).cast();
            for i in 0..3 {
                s.parameters[i + 20] = (&raw mut s.integers[i + 8]).cast();
            }
            s.parameters[23] = (&raw mut s.divisors[5]).cast();
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}
pub(crate) struct MmqFixupArguments(Owned);
impl MmqFixupArguments {
    pub(crate) fn new(output: BufferHandle, tmp: BufferHandle, l: Layout) -> Self {
        let owner = Owned::new();
        // SAFETY: private exact 13-param fixed fixup ABI; same original divisors and strides.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..4].copy_from_slice(&[0, 0, output.0, tmp.0]);
            s.divisors[..4].copy_from_slice(&[
                fastdiv(l.columns / l.qk),
                fastdiv(1),
                fastdiv(1),
                fastdiv(1),
            ]);
            s.integers[..5].copy_from_slice(&[
                l.rows as i32,
                l.tokens as i32,
                l.rows as i32,
                (l.rows * l.tokens) as i32,
                (l.rows * l.tokens) as i32,
            ]);
            for i in 0..4 {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
            }
            s.parameters[4] = (&raw mut s.divisors[0]).cast();
            for i in 0..3 {
                s.parameters[i + 5] = (&raw mut s.integers[i]).cast();
            }
            s.parameters[8] = (&raw mut s.divisors[1]).cast();
            s.parameters[9] = (&raw mut s.integers[3]).cast();
            s.parameters[10] = (&raw mut s.divisors[2]).cast();
            s.parameters[11] = (&raw mut s.integers[4]).cast();
            s.parameters[12] = (&raw mut s.divisors[3]).cast();
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}

// Exact integer helper ABI; private owned storage retained through completion.
pub(crate) struct MmqResidentArguments(Owned);
impl MmqResidentArguments {
    pub(crate) fn native_resident_d4(
        source: BufferHandle,
        out: BufferHandle,
        status: BufferHandle,
        columns: u32,
        tokens: u32,
    ) -> Self {
        let owner = Owned::new();
        // SAFETY: fixed three-pointer/two-u32 ABI, closed admitted extents, stable owned Box.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..3].copy_from_slice(&[source.0, out.0, status.0]);
            s.integers[..2].copy_from_slice(&[columns as i32, tokens as i32]);
            for i in 0..3 {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
            }
            for i in 0..2 {
                s.parameters[i + 3] = (&raw mut s.integers[i]).cast();
            }
        }
        Self(owner)
    }

    pub(crate) fn zero(out: BufferHandle, words: u32) -> Self {
        let owner = Owned::new();
        // SAFETY: two fixed ABI fields in stable Box; no borrowed stack args.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[0] = out.0;
            s.integers[0] = words as i32;
            s.parameters[0] = (&raw mut s.addresses[0]).cast();
            s.parameters[1] = (&raw mut s.integers[0]).cast();
        }
        Self(owner)
    }
    pub(crate) fn finite(
        source: BufferHandle,
        status: BufferHandle,
        mode: u32,
        amount: u32,
        tail: u32,
    ) -> Self {
        let owner = Owned::new();
        // SAFETY: fixed five-param pointer/pointer/u32/u32/u32 ABI in stable Box.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..2].copy_from_slice(&[source.0, status.0]);
            s.integers[..3].copy_from_slice(&[mode as i32, amount as i32, tail as i32]);
            for i in 0..2 {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
            }
            for i in 0..3 {
                s.parameters[i + 2] = (&raw mut s.integers[i]).cast();
            }
        }
        Self(owner)
    }
    pub(crate) fn gather(
        source: BufferHandle,
        ids: BufferHandle,
        out: BufferHandle,
        total: u32,
        group: u32,
        blocks: u32,
    ) -> Self {
        let owner = Owned::new();
        // SAFETY: fixed six-param ABI and closed checked row/block layout, stable Box.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..3].copy_from_slice(&[source.0, ids.0, out.0]);
            s.integers[..3].copy_from_slice(&[total as i32, group as i32, blocks as i32]);
            for i in 0..3 {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
                s.parameters[i + 3] = (&raw mut s.integers[i]).cast();
            }
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}

// Exact new IQ3 raw-dot/reducer ABI. No caller-selected kernels or parameter counts.
pub(crate) struct Iq3NativeIntegerArguments(Owned);
impl Iq3NativeIntegerArguments {
    pub(crate) fn dot(
        weights: BufferHandle,
        packed: BufferHandle,
        dots: BufferHandle,
        tokens: u32,
    ) -> Self {
        Self::new([weights.0, packed.0, dots.0, 0], 3, tokens)
    }
    pub(crate) fn reduce(
        weights: BufferHandle,
        packed: BufferHandle,
        dots: BufferHandle,
        output: BufferHandle,
        tokens: u32,
    ) -> Self {
        Self::new([weights.0, packed.0, dots.0, output.0], 4, tokens)
    }
    fn new(addresses: [u64; 4], pointers: usize, tokens: u32) -> Self {
        let owner = Owned::new();
        // SAFETY: fixed private 3-/4-pointer plus u32 ABI, admitted closed extents.
        // Box pointees remain stable through queue launch, synchronize and context pop.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..4].copy_from_slice(&addresses);
            s.integers[0] = tokens as i32;
            for i in 0..pointers {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
            }
            s.parameters[pointers] = (&raw mut s.integers[0]).cast();
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}

impl MmqQuantArguments {
    pub(crate) fn original_indexed(
        input: BufferHandle,
        ids: Option<BufferHandle>,
        packed: BufferHandle,
        l: Layout,
    ) -> Self {
        let owner = Self::new(input, packed, l);
        // SAFETY: same original non-scatter ABI. IDs are a genuine admitted owner;
        // its exact rows all index the retained whole activation matrix.
        unsafe {
            (*owner.0.0.as_ptr()).addresses[1] = ids.map_or(0, |h| h.0);
            (*owner.0.0.as_ptr()).integers[2] = 1;
        }
        owner
    }
}
impl MmqArguments {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn original_group(
        weights: BufferHandle,
        packed: BufferHandle,
        ids: BufferHandle,
        bounds: BufferHandle,
        output: BufferHandle,
        tmp: Option<BufferHandle>,
        l: Layout,
        experts: u32,
        max_rows: u32,
        width: u32,
    ) -> Self {
        let owner = Self::new(weights, packed, output, tmp, l);
        // SAFETY: literal Original Product -> mmq_args, channel expert stride
        // includes Gate followed by Up; no per-expert padding. Stable exact ABI.
        unsafe {
            let s = &mut *owner.0.0.as_ptr();
            s.addresses[2] = ids.0;
            s.addresses[3] = bounds.0;
            s.divisors[2] = fastdiv(experts);
            s.divisors[5] = fastdiv(max_rows.div_ceil(width));
            s.integers[6] = 0;
            s.integers[7] = 0;
            s.integers[8] = 0;
            s.integers[9] = 0;
            s.integers[10] = 0;
        }
        owner
    }
}
impl MmqFixupArguments {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn original_group(
        ids: BufferHandle,
        bounds: BufferHandle,
        output: BufferHandle,
        tmp: BufferHandle,
        l: Layout,
        experts: u32,
        max_rows: u32,
        width: u32,
    ) -> Self {
        let owner = Self::new(output, tmp, l);
        // SAFETY: same ids/bounds, channel count and ntx as the exact preceding
        // Original stream-K producer. Both destination channel/sample strides0.
        unsafe {
            let s = &mut *owner.0.0.as_ptr();
            s.addresses[0] = ids.0;
            s.addresses[1] = bounds.0;
            s.divisors[1] = fastdiv(experts);
            s.divisors[3] = fastdiv(max_rows.div_ceil(width));
            s.integers[3] = 0;
            s.integers[4] = 0;
        }
        owner
    }
}
pub(crate) struct MmqOriginalSwigluArguments(Owned);
impl MmqOriginalSwigluArguments {
    pub(crate) fn new(gu: BufferHandle, hidden: BufferHandle, rows: u32) -> Self {
        let owner = Owned::new();
        // SAFETY: literal Original split-GU float kernel, fixed n_ff640 and
        // interleaved=false, stable pointer/pointer/i64/i64/bool ABI.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..2].copy_from_slice(&[gu.0, hidden.0]);
            s.wide[..2].copy_from_slice(&[i64::from(rows), 640]);
            s.integers[0] = 0;
            s.parameters[0] = (&raw mut s.addresses[0]).cast();
            s.parameters[1] = (&raw mut s.addresses[1]).cast();
            s.parameters[2] = (&raw mut s.wide[0]).cast();
            s.parameters[3] = (&raw mut s.wide[1]).cast();
            s.parameters[4] = (&raw mut s.integers[0]).cast();
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}

pub(crate) struct MmqOriginalGatherArguments(Owned);
impl MmqOriginalGatherArguments {
    pub(crate) fn new(
        raw: [BufferHandle; 3],
        gu: BufferHandle,
        down: BufferHandle,
        gu_bytes: usize,
        down_bytes: usize,
    ) -> Self {
        let owner = Owned::new();
        // SAFETY: literal Original copy16 pointer/i64 ABI. All actual whole
        // inputs and closed destination subspans admitted before construction.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..5].copy_from_slice(&[raw[0].0, raw[1].0, gu.0, raw[2].0, down.0]);
            s.wide[..3].copy_from_slice(&[
                (gu_bytes / 16) as i64,
                (gu_bytes / 16) as i64,
                (down_bytes / 16) as i64,
            ]);
            s.parameters[0] = (&raw mut s.addresses[0]).cast();
            s.parameters[1] = (&raw mut s.wide[0]).cast();
            s.parameters[2] = (&raw mut s.addresses[1]).cast();
            s.parameters[3] = (&raw mut s.wide[1]).cast();
            s.parameters[4] = (&raw mut s.addresses[2]).cast();
            s.parameters[5] = (&raw mut s.addresses[3]).cast();
            s.parameters[6] = (&raw mut s.wide[2]).cast();
            s.parameters[7] = (&raw mut s.addresses[4]).cast();
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}
