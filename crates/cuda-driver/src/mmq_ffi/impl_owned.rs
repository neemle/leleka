//! Moved out of the parent module by STRA-338: impl Owned, impl Drop_for_Owned, fn fastdiv, impl MmqQuantArguments, impl MmqArguments, impl MmqFixupArguments.

#[allow(unused_imports)]
use super::*;

impl Owned {
    pub(super) fn new() -> Self {
        let p = Box::into_raw(Box::new(Storage {
            addresses: [0; 7],
            wide: [0; 5],
            integers: [0; 11],
            divisors: [[0; 3]; 6],
            parameters: [std::ptr::null_mut(); 24],
        }));
        Self(std::ptr::NonNull::new(p).expect("Box is non-null"))
    }
    pub(super) fn parameters(&mut self) -> *mut *mut c_void {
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
pub(super) fn fastdiv(d: u32) -> [u32; 3] {
    let l = 32 - (d - 1).leading_zeros();
    [
        (((1u64 << 32) * ((1u64 << l) - u64::from(d)) / u64::from(d)) + 1) as u32,
        l,
        d,
    ]
}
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
