//! Device scratch size of one expert FFN (three packets, one F32 matrix and intermediates) and the CPU reference
//! of the same gate/up/SwiGLU/down pipeline that GPU smokes compare against.

use super::{GpuRows, KarLevelsError, Result, STATUS_BYTES, ScratchBytes, model};

/// Device scratch of one expert FFN as the closed CUDA program allocates it:
/// three packets, one reused F32 weight matrix, input, gate/up/act
/// intermediates, output and the status word, each rounded to the granularity.
pub fn expert_scratch(rows: &[GpuRows; 3]) -> ScratchBytes {
    let weights = rows.iter().map(|r| r.shape.weights_bytes()).max().unwrap_or(0);
    let hidden = u64::from(rows[0].shape.columns) * 4;
    let ff = u64::from(rows[0].shape.rows) * 4;
    let mut buffers: Vec<u64> = rows.iter().map(|r| u64::from(r.window.plan.params.packet_bytes)).collect();
    buffers.extend([weights, hidden, ff, ff, ff, hidden, STATUS_BYTES]);
    ScratchBytes::of(&buffers)
}

/// CPU transcription of what the device pipeline computes for one expert, built
/// from the kernel model (decode, F32 multiply, SwiGLU). It is the reference a
/// GPU smoke compares against; the SwiGLU stage differs from the device `expf`
/// by libm rounding only, so a device comparison uses a stated tolerance there.
pub fn cpu_reference_mlp(rows: &[GpuRows; 3], packets: &[Vec<u8>; 3], input: &[f32]) -> Result<Vec<f32>> {
    let apply = |index: usize, x: &[f32]| -> Result<Vec<f32>> {
        let r = &rows[index];
        let mut weights = vec![0f32; r.window.plan.params.count as usize];
        if model::kernel_decode(&r.window.plan.params, &packets[index], &mut weights) != 0 {
            return Err(KarLevelsError::NonFinite);
        }
        let mut out = vec![0f32; r.shape.rows as usize];
        if model::kernel_multiply(&weights, x, model::MultiplyDims::new(r.shape.columns, r.shape.rows, 1), &mut out)
            != 0
        {
            return Err(KarLevelsError::NonFinite);
        }
        Ok(out)
    };
    let gate = apply(0, input)?;
    let up = apply(1, input)?;
    let mut act = vec![0f32; gate.len()];
    if model::kernel_swiglu(&gate, &up, &mut act) != 0 {
        return Err(KarLevelsError::NonFinite);
    }
    apply(2, &act)
}
