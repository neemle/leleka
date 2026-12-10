//! Parameter blocks for the resident MMQ and native IQ3 launches: resident d4, zero, finite check, gather, IQ3
//! dot / reduce, Original indexed quantize, grouped MMQ, fixup and SwiGLU, each laid out in its kernel's ABI order.

use super::{
    BufferHandle, Iq3NativeIntegerArguments, Layout, MmqArguments, MmqFixupArguments, MmqGatherShape, MmqGroupBuffers,
    MmqGroupRouting, MmqGroupShape, MmqOriginalSwigluArguments, MmqQuantArguments, MmqResidentArguments, Owned, c_void,
    fastdiv,
};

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
    pub(crate) fn finite(source: BufferHandle, status: BufferHandle, mode: u32, amount: u32, tail: u32) -> Self {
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
    pub(crate) fn gather(source: BufferHandle, ids: BufferHandle, out: BufferHandle, shape: MmqGatherShape) -> Self {
        let MmqGatherShape { total, group, blocks } = shape;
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
impl Iq3NativeIntegerArguments {
    pub(crate) fn dot(weights: BufferHandle, packed: BufferHandle, dots: BufferHandle, tokens: u32) -> Self {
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
    pub(super) fn new(addresses: [u64; 4], pointers: usize, tokens: u32) -> Self {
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
    pub(crate) fn original_group(
        buffers: MmqGroupBuffers,
        routing: MmqGroupRouting,
        l: Layout,
        shape: MmqGroupShape,
    ) -> Self {
        let MmqGroupBuffers { weights, packed, output, tmp } = buffers;
        let MmqGroupRouting { ids, bounds } = routing;
        let MmqGroupShape { experts, max_rows, width } = shape;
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
    pub(crate) fn original_group(
        routing: MmqGroupRouting,
        output: BufferHandle,
        tmp: BufferHandle,
        l: Layout,
        shape: MmqGroupShape,
    ) -> Self {
        let MmqGroupRouting { ids, bounds } = routing;
        let MmqGroupShape { experts, max_rows, width } = shape;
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
impl MmqOriginalSwigluArguments {
    pub(crate) fn new(gu: BufferHandle, hidden: BufferHandle, rows: u32) -> Self {
        let owner = Owned::new();
        let ff = i64::from(crate::mmq::resident::original_group::GroupWidths::active().ff());
        // SAFETY: Original split-GU float kernel, n_ff of the active kernel set and
        // interleaved=false, stable pointer/pointer/i64/i64/bool ABI.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..2].copy_from_slice(&[gu.0, hidden.0]);
            s.wide[..2].copy_from_slice(&[i64::from(rows), ff]);
            s.integers[0] = 0;
            s.parameters[0] = (&raw mut s.addresses[0]).cast();
            s.parameters[1] = (&raw mut s.addresses[1]).cast();
            s.parameters[2] = (&raw mut s.wide[0]).cast();
            s.parameters[3] = (&raw mut s.wide[1]).cast();
            s.parameters[4] = (&raw mut s.integers[0]).cast();
        }
        Self(owner)
    }
    /// The x extent of the launch grid of `rows` rows: one thread per feed-forward value, 256 a block.
    pub(crate) fn grid_x(rows: u32) -> u32 {
        rows.saturating_mul(crate::mmq::resident::original_group::GroupWidths::active().ff()).div_ceil(256)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}

#[cfg(test)]
mod swiglu_width_tests {
    use super::*;
    use crate::{FLASH_NEXT, QWEN4_35B};

    /// The `n_ff` the SwiGLU kernel is given and the grid it is launched with, under one kernel set.
    fn width_and_grid(set: &'static leleka_model_profile::KernelSet, rows: u32) -> (i64, u32) {
        crate::arch_ptx::with_thread_kernel_set(set, || {
            let args = MmqOriginalSwigluArguments::new(BufferHandle(4096), BufferHandle(8192), rows);
            // SAFETY: the owner was just built by `new`, nothing else holds it.
            let (n_ff, row_count) = unsafe { ((*args.0.0.as_ptr()).wide[1], (*args.0.0.as_ptr()).wide[0]) };
            assert_eq!(row_count, i64::from(rows));
            (n_ff, MmqOriginalSwigluArguments::grid_x(rows))
        })
    }

    #[test]
    fn flash_next_keeps_640() {
        assert_eq!(width_and_grid(&FLASH_NEXT, 100), (640, 250));
    }

    #[test]
    fn qwen4_uses_512_and_the_grid_follows() {
        // 512 is what the old literal 640 got wrong: Gate/Up rows are 2 * 512 apart, not 2 * 640
        assert_eq!(width_and_grid(&QWEN4_35B, 100), (512, 200));
        assert_eq!(width_and_grid(&QWEN4_35B, 1), (512, 2));
    }
}
