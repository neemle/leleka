//! Argument groups that the experimental KV launches repeat: the page-shape scalars and runs of null pointers.

#[allow(unused_imports)]
use super::*;

impl<'g, 'c> Call<'g, 'c> {
    /// `kv_heads`, `head_dim` and `page_size` of the pool shape, as three i32 scalars.
    pub(in crate::experimental_gpu) fn shape_scalars(self, shape: &KvShape) -> Self {
        self.i32(shape.kv_heads as i32).i32(shape.head_dim as i32).i32(shape.page_size as i32)
    }

    /// `n` null pointer arguments.
    pub(in crate::experimental_gpu) fn nulls(mut self, n: usize) -> Self {
        for _ in 0..n {
            self = self.null();
        }
        self
    }
}
