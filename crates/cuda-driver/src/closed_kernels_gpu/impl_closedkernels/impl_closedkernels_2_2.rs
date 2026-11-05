//! Moved out of the parent module by STRA-338: impl ClosedKernels (2).

#[allow(unused_imports)]
use super::*;



impl<'c> ClosedKernels<'c> {

    // --------------------------------------------------------------------------- short FlashAttention

    /// `native_flash_attn_short_step`: one query, Q 24x256 f32, K/V 2x256 f16 cells (`capacity` of them each), device
    /// `step` record `{pos, n_kv, n_bid, width}`, optional additive f16 mask of 256 logits. `out` is 24x256 f32 and
    /// `status` one i32 (0 = success, 1 = the step record is not a valid short step: `out` is then NaN). Launch
    /// geometry is the Original's `<<<24, dim3(32, 4)>>>`; the argument admission is `native_flash_attn::admit`
    /// verbatim (`idx_top_k` is the QSA index's top-k, which the Original also checks).
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn native_flash_attn_short(
        &self,
        q: &DeviceBuffer<'_>,
        k: &DeviceBuffer<'_>,
        v: &DeviceBuffer<'_>,
        step: &DeviceBuffer<'_>,
        mask: Option<&DeviceBuffer<'_>>,
        capacity: i64,
        idx_top_k: i64,
        max_context: i32,
        out: &mut DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::NativeFlashAttn)?;
        let bytes = flash_bytes(capacity)?;
        let address = |b: &DeviceBuffer<'_>| -> Result<usize> {
            let handle = b.handle.ok_or(Error::ContextPoisoned)?;
            usize::try_from(handle.qwen_address())
                .or_else(|_| invalid("device address exceeds usize"))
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
            q: address(q)?,
            k: address(k)?,
            v: address(v)?,
            step: address(step)?,
            output: address(out)?,
            status: address(status)?,
            mask: mask.map(address).transpose()?,
        })
        .map_err(|e| ExperimentalError::Invalid(e.message()))?;
        let mut operands = vec![
            Operand {
                role: Role::Q,
                buffer: q,
                min: bytes.q,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::K,
                buffer: k,
                min: bytes.kv,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::V,
                buffer: v,
                min: bytes.kv,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Step,
                buffer: step,
                min: bytes.step,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Out,
                buffer: out,
                min: bytes.out,
                offset: 0,
                writes: true,
            },
            Operand {
                role: Role::Status,
                buffer: status,
                min: bytes.status,
                offset: 0,
                writes: true,
            },
        ];
        if let Some(mask) = mask {
            operands.push(Operand {
                role: Role::Mask,
                buffer: mask,
                min: bytes.mask,
                offset: 0,
                writes: false,
            });
        }
        let slots = flash_slots(max_context, mask.is_some());
        let launch = self.build(
            FLASH_SHORT,
            launch.grid,
            launch.block,
            launch.dynamic_shared,
            &slots,
            &operands,
        )?;
        self.run(vec![launch])
    }

    // ------------------------------------------------------------------------------- poison fill

    /// The constructor loop of `DeviceArena` with `poison = true`: fill the buffer with the quiet-NaN pattern
    /// `0x7fc00000`, in slices of at most `0x7FFFFFFF` blocks of 256 threads, under one drain.
    pub fn poison_f32(&self, buffer: &mut DeviceBuffer<'_>) -> Result<()> {
        self.expect(Program::DevicePoison)?;
        let plan =
            device_arena::poison_launches(buffer.bytes as u64, device_arena::POISON_MAX_BLOCKS);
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
            let grid = [
                u32::try_from(slice.blocks)
                    .or_else(|_| invalid("poison slice exceeds the grid"))?,
                1,
                1,
            ];
            launches.push(self.build(
                POISON_F32,
                grid,
                [device_arena::POISON_THREADS as u32, 1, 1],
                0,
                &poison_slots(slice.n_floats)?,
                &operands,
            )?);
        }
        self.run(launches)
    }

    // -------------------------------------------------------------------------------- S-form GEMVs

    /// Launch a planned S-form GEMV (`plan_s_gemv*` of `s_gemv_legacy`) over admitted operands: fp16, `block_q8_K` or
    /// `block_q8_0` activation `x` (as the plan's kernel reads it), the packed `codes`, `scales` and (when the form has
    /// one) `offset`, and `y` of `n_out` floats.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn s_gemv(
        &self,
        plan: &Plan,
        form: &SForm,
        n_in: i64,
        n_out: i64,
        x: &DeviceBuffer<'_>,
        codes: &DeviceBuffer<'_>,
        scales: &DeviceBuffer<'_>,
        offset: Option<&DeviceBuffer<'_>>,
        y: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::SGemvLegacy)?;
        let bytes = s_operand_bytes(plan.kernel, form, n_in, n_out)?;
        if bytes.offset.is_some() != offset.is_some() {
            return invalid("the S-form has an offset exactly when an offset buffer is passed");
        }
        let mut operands = vec![
            Operand {
                role: Role::X,
                buffer: x,
                min: bytes.x,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Codes,
                buffer: codes,
                min: bytes.codes,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Scales,
                buffer: scales,
                min: bytes.scales,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Y,
                buffer: y,
                min: bytes.y,
                offset: 0,
                writes: true,
            },
        ];
        if let (Some(buffer), Some(min)) = (offset, bytes.offset) {
            operands.push(Operand {
                role: Role::Offset,
                buffer,
                min,
                offset: 0,
                writes: false,
            });
        }
        let slots = s_gemv_slots(plan, form, n_in, n_out, offset.is_some());
        let launch = self.build(
            s_gemv_entry_index(plan.kernel),
            plan.launch.grid,
            plan.launch.block,
            plan.launch.dynamic_shared,
            &slots,
            &operands,
        )?;
        self.run(vec![launch])
    }

    /// The S2 kernels (`plan_s2_gemv*`): the 2-bit, group-64 form without offsets.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn s2_gemv(
        &self,
        plan: &Plan,
        n_in: i64,
        n_out: i64,
        x: &DeviceBuffer<'_>,
        codes: &DeviceBuffer<'_>,
        scales: &DeviceBuffer<'_>,
        y: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.s_gemv(
            plan,
            &SForm::default(),
            n_in,
            n_out,
            x,
            codes,
            scales,
            None,
            y,
        )
    }
}
