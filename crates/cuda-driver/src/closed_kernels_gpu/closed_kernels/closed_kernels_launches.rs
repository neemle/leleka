//! The launch entry points of ClosedKernels: short FlashAttention step, quiet-NaN poison fill and the S / S2 GEMV.
//! Each checks its operands (FlashBuffers, s_gemv_operands) and builds one Launch; opening and running are elsewhere.

use super::{
    ClosedKernels, DeviceBuffer, Error, ExperimentalError, FLASH_SHORT, FlashStepBuffers, Geometry, Operand,
    POISON_F32, Plan, Program, Result, Role, SForm, SGemvBuffers, SGemvDims, device_arena, flash, flash_bytes,
    flash_slots, invalid, poison_slots, s_gemv_entry_index, s_gemv_slots, s_operand_bytes,
};

use crate::closed_kernels::FlashBytes;

/// The buffers of one short FlashAttention step.
struct FlashBuffers<'a, 'b> {
    q: &'a DeviceBuffer<'b>,
    k: &'a DeviceBuffer<'b>,
    v: &'a DeviceBuffer<'b>,
    step: &'a DeviceBuffer<'b>,
    mask: Option<&'a DeviceBuffer<'b>>,
    out: &'a DeviceBuffer<'b>,
    status: &'a DeviceBuffer<'b>,
}

impl<'a, 'b> FlashBuffers<'a, 'b> {
    /// `native_flash_attn::admit` over the buffers' device addresses; returns `(grid, block, dynamic_shared)`.
    fn admit(&self, capacity: i64, idx_top_k: i64, max_context: i32) -> Result<([u32; 3], [u32; 3], u32)> {
        let address = |b: &DeviceBuffer<'_>| -> Result<usize> {
            let handle = b.handle.ok_or(Error::ContextPoisoned)?;
            usize::try_from(handle.qwen_address()).or_else(|_| invalid("device address exceeds usize"))
        };
        let launch = flash::admit(&flash::Arguments {
            n_head: flash::HEADS as i64,
            n_head_kv: flash::KV_HEADS as i64,
            head_dim: flash::HEAD_DIM as i64,
            idx_block: 4,
            idx_top_k,
            capacity,
            max_context,
            stream_present: true,
            q: address(self.q)?,
            k: address(self.k)?,
            v: address(self.v)?,
            step: address(self.step)?,
            output: address(self.out)?,
            status: address(self.status)?,
            mask: self.mask.map(address).transpose()?,
        })
        .map_err(|e| ExperimentalError::Invalid(e.message()))?;
        Ok((launch.grid, launch.block, launch.dynamic_shared))
    }

    /// The operands of the step, each with the bytes its role must hold (the mask last, when there is one).
    fn operands(&self, bytes: &FlashBytes) -> Vec<Operand<'a, 'b>> {
        let mut operands = vec![
            Operand { role: Role::Q, buffer: self.q, min: bytes.q, offset: 0, writes: false },
            Operand { role: Role::K, buffer: self.k, min: bytes.kv, offset: 0, writes: false },
            Operand { role: Role::V, buffer: self.v, min: bytes.kv, offset: 0, writes: false },
            Operand { role: Role::Step, buffer: self.step, min: bytes.step, offset: 0, writes: false },
            Operand { role: Role::Out, buffer: self.out, min: bytes.out, offset: 0, writes: true },
            Operand { role: Role::Status, buffer: self.status, min: bytes.status, offset: 0, writes: true },
        ];
        if let Some(mask) = self.mask {
            operands.push(Operand { role: Role::Mask, buffer: mask, min: bytes.mask, offset: 0, writes: false });
        }
        operands
    }
}

/// The operands of an S-form GEMV: `x`, `codes`, `scales`, `y` and (when the form has one) the offset.
fn s_gemv_operands<'a, 'b>(
    plan: &Plan,
    form: &SForm,
    dims: SGemvDims,
    buffers: SGemvBuffers<'a, 'b>,
) -> Result<Vec<Operand<'a, 'b>>> {
    let SGemvDims { n_in, n_out } = dims;
    let SGemvBuffers { x, codes, scales, offset, y } = buffers;
    let y: &'a DeviceBuffer<'b> = y;
    let bytes = s_operand_bytes(plan.kernel, form, n_in, n_out)?;
    if bytes.offset.is_some() != offset.is_some() {
        return invalid("the S-form has an offset exactly when an offset buffer is passed");
    }
    let mut operands = vec![
        Operand { role: Role::X, buffer: x, min: bytes.x, offset: 0, writes: false },
        Operand { role: Role::Codes, buffer: codes, min: bytes.codes, offset: 0, writes: false },
        Operand { role: Role::Scales, buffer: scales, min: bytes.scales, offset: 0, writes: false },
        Operand { role: Role::Y, buffer: y, min: bytes.y, offset: 0, writes: true },
    ];
    if let (Some(buffer), Some(min)) = (offset, bytes.offset) {
        operands.push(Operand { role: Role::Offset, buffer, min, offset: 0, writes: false });
    }
    Ok(operands)
}

impl<'c> ClosedKernels<'c> {
    // --------------------------------------------------------------------------- short FlashAttention

    /// `native_flash_attn_short_step`: one query, Q 24x256 f32, K/V 2x256 f16 cells (`capacity` of them each), device
    /// `step` record `{pos, n_kv, n_bid, width}`, optional additive f16 mask of 256 logits. `out` is 24x256 f32 and
    /// `status` one i32 (0 = success, 1 = the step record is not a valid short step: `out` is then NaN). Launch
    /// geometry is the Original's `<<<24, dim3(32, 4)>>>`; the argument admission is `native_flash_attn::admit`
    /// verbatim (`idx_top_k` is the QSA index's top-k, which the Original also checks).
    pub fn native_flash_attn_short(
        &self,
        buffers: FlashStepBuffers<'_, '_>,
        capacity: i64,
        idx_top_k: i64,
        max_context: i32,
    ) -> Result<()> {
        let FlashStepBuffers { q, k, v, step, mask, out, status } = buffers;
        self.expect(Program::NativeFlashAttn)?;
        let bytes = flash_bytes(capacity)?;
        let buffers = FlashBuffers { q, k, v, step, mask, out, status };
        let (grid, block, shared) = buffers.admit(capacity, idx_top_k, max_context)?;
        let operands = buffers.operands(&bytes);
        let slots = flash_slots(max_context, mask.is_some());
        let launch = self.build(FLASH_SHORT, Geometry { grid, block, shared }, &slots, &operands)?;
        self.run(vec![launch])
    }

    // ------------------------------------------------------------------------------- poison fill

    /// The constructor loop of `DeviceArena` with `poison = true`: fill the buffer with the quiet-NaN pattern
    /// `0x7fc00000`, in slices of at most `0x7FFFFFFF` blocks of 256 threads, under one drain.
    pub fn poison_f32(&self, buffer: &mut DeviceBuffer<'_>) -> Result<()> {
        self.expect(Program::DevicePoison)?;
        let plan = device_arena::poison_launches(buffer.bytes as u64, device_arena::POISON_MAX_BLOCKS);
        if plan.is_empty() {
            return invalid("poison needs at least one float");
        }
        let mut launches = Vec::with_capacity(plan.len());
        for slice in plan {
            let operands = [Operand {
                role: Role::Poison,
                buffer,
                min: buffer.bytes as u64,
                offset: slice.float_offset * 4,
                writes: true,
            }];
            let grid = [u32::try_from(slice.blocks).or_else(|_| invalid("poison slice exceeds the grid"))?, 1, 1];
            let geometry = Geometry { grid, block: [device_arena::POISON_THREADS as u32, 1, 1], shared: 0 };
            launches.push(self.build(POISON_F32, geometry, &poison_slots(slice.n_floats)?, &operands)?);
        }
        self.run(launches)
    }

    // -------------------------------------------------------------------------------- S-form GEMVs

    /// Launch a planned S-form GEMV (`plan_s_gemv*` of `s_gemv_legacy`) over admitted operands: fp16, `block_q8_K` or
    /// `block_q8_0` activation `x` (as the plan's kernel reads it), the packed `codes`, `scales` and (when the form has
    /// one) `offset`, and `y` of `n_out` floats.
    pub fn s_gemv(&self, plan: &Plan, form: &SForm, dims: SGemvDims, buffers: SGemvBuffers<'_, '_>) -> Result<()> {
        self.expect(Program::SGemvLegacy)?;
        let SGemvDims { n_in, n_out } = dims;
        let has_offset = buffers.offset.is_some();
        let operands = s_gemv_operands(plan, form, dims, buffers)?;
        let slots = s_gemv_slots(plan, form, n_in, n_out, has_offset);
        let geometry =
            Geometry { grid: plan.launch.grid, block: plan.launch.block, shared: plan.launch.dynamic_shared };
        let launch = self.build(s_gemv_entry_index(plan.kernel), geometry, &slots, &operands)?;
        self.run(vec![launch])
    }

    /// The S2 kernels (`plan_s2_gemv*`): the 2-bit, group-64 form without offsets.
    pub fn s2_gemv(&self, plan: &Plan, dims: SGemvDims, buffers: SGemvBuffers<'_, '_>) -> Result<()> {
        self.s_gemv(plan, &SForm::default(), dims, buffers)
    }
}
