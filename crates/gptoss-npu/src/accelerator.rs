//! The `PrefillAccelerator` hook of the NPU prefill and its column and half-precision helpers.

use super::{Dispatch, Model, ModelError, NpuPrefill, PrefillAccelerator, PrefillJob, PrefillSpan, State, half, par};

impl PrefillAccelerator for NpuPrefill {
    fn prefill(
        &mut self,
        model: &Model,
        state: &mut State,
        span: PrefillSpan,
        progress: &mut dyn FnMut(f64) -> bool,
    ) -> Result<Option<Vec<f32>>, ModelError> {
        let job = PrefillJob { model, cache: state, span, all_hidden: false };
        self.prefill_part(job, progress)
    }

    fn admit(&mut self, model: &Model, tokens: usize) -> bool {
        let Some(probe) = self.memory_probe.as_ref() else {
            return true;
        };
        let Some(available) = probe() else {
            return true;
        };
        let needed = self.estimate_bytes(model, tokens);
        let admitted = available >= needed;
        if !admitted {
            eprintln!(
                "leleka-gptoss-npu: NPU prefill of {tokens} tokens needs about {} MiB and {} MiB are available; using \
                    the CPU for this prompt",
                needed >> 20,
                available >> 20
            );
        }
        admitted
    }
}

/// Divide column `c` of the `width`-wide rows in `values` by `2^shifts[c]`.
pub(super) fn scale_columns(values: &mut [f32], width: usize, shifts: &[u8]) {
    let factors: Vec<f32> = shifts.iter().map(|s| 2f32.powi(-i32::from(*s))).collect();
    par::for_chunks(values, width * 16, |_, chunk| {
        for row in chunk.chunks_exact_mut(width) {
            for (v, f) in row.iter_mut().zip(&factors) {
                *v *= f;
            }
        }
    });
}

/// Half-precision activations for the device. With `q8` the values first go through the CPU decoder's own 8-bit
/// activation quantisation (Q8_0 blocks, scale rounded to half) and back, so the product sees the same rounded
/// activations the CPU decoder and llama.cpp compute with and the paths differ only by the device's arithmetic.
pub(super) fn halves_of(dispatch: &Dispatch, values: &[f32], q8: bool) -> Vec<u16> {
    let mut halves = vec![0u16; values.len()];
    let chunk = 4096; // a multiple of the 32-value block
    par::for_chunks(&mut halves, chunk, |i, out| {
        let src = &values[i * chunk..i * chunk + out.len()];
        if !q8 {
            dispatch.f32_to_f16(src, out).expect("equal lengths");
            return;
        }
        let mut blocks = vec![0u8; src.len() / 32 * 34];
        dispatch.quantize_q8_0(src, &mut blocks).expect("quantize");
        let mut back = vec![0.0f32; src.len()];
        for (block, row) in blocks
            .as_chunks::<34>()
            .0
            .iter()
            .zip(back.as_chunks_mut::<32>().0.iter_mut())
        {
            let mut scale = [0.0f32];
            half::to_f32(&[u16::from_le_bytes([block[0], block[1]])], &mut scale);
            for (v, q) in row.iter_mut().zip(&block[2..]) {
                *v = f32::from(*q as i8) * scale[0];
            }
        }
        dispatch.f32_to_f16(&back, out).expect("equal lengths");
    });
    halves
}
