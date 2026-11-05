//! Moved out of the parent module by STRA-338: impl HostGemm, impl GdnGemm_for_HostGemm, fn upload, fn read, impl Fixture, fn mismatch.

#[allow(unused_imports)]
use super::*;

impl HostGemm {
    pub(super) fn run(
        &self,
        bf16: bool,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        let mut xb = vec![0u8; x.len()];
        x.copy_to(&mut xb)?;
        let mut wb = vec![0u8; w.len()];
        w.copy_to(&mut wb)?;
        let mut yb = vec![0u8; y.len()];
        y.copy_to(&mut yb)?;
        let value = |bits: u16| {
            if bf16 {
                bf_value(bits)
            } else {
                f16_value(bits)
            }
        };
        let xh = halves_of(&xb);
        let wh = halves_of(&wb);
        let mut out = words_of(&yb);
        let GemmShape {
            tokens,
            rows,
            depth,
            ldy,
            y_offset,
            beta,
        } = shape;
        if xh.len() < tokens * depth || wh.len() < rows * depth || out.len() < tokens * ldy {
            return Err(Error::InvalidQwenShape);
        }
        for t in 0..tokens {
            for n in 0..rows {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += value(xh[t * depth + (7 * n + k) % depth])
                        * value(wh[n * depth + (3 * k + n) % depth]);
                }
                let at = t * ldy + y_offset + n;
                out[at] = acc + beta * out[at];
            }
        }
        if self.poison.z && rows == ZV {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
        }
        if self.poison.ab && rows == HV {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
        }
        y.context
            .driver
            .api
            .copy_from(y.handle.ok_or(Error::ContextPoisoned)?, &bytes_of(&out))?;
        let mut captured = self.captured.borrow_mut();
        if !bf16 {
            captured.scratch.push((rows, wh[..rows * depth].to_vec()));
        }
        captured.x.push((depth, xb));
        captured.y.push((rows, out));
        Ok(())
    }
}
impl GdnGemm for HostGemm {
    fn stream(&self) -> GdnStream {
        // The host stand-in copies synchronously on the default stream.
        GdnStream::default_stream()
    }
    fn f16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.run(false, x, w, y, shape)
    }
    fn bf16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.run(true, x, w, y, shape)
    }
}

// ---------------------------------------------------------------- buffers
pub(super) fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()).map(|()| unreachable!()),
    }
}
pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.len()];
    buffer.copy_to(&mut out)?;
    Ok(out)
}
impl<'a> Fixture<'a> {
    pub(super) fn new(context: &'a Context<'_>, tokens: usize, poison: Poison) -> Result<Self> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        let mut dt = vec![-2.0f32; HV];
        if poison.dt {
            dt[0] = f32::INFINITY;
        }
        let host_mixed = pattern(tokens * N, 1, 37, 1.0 / 32.0, 0.5);
        let host_history = pattern(HISTORY_WORDS, 2, 13, 1.0 / 128.0, 0.04);
        let host_conv_w: Vec<f32> = (0..4 * C)
            .map(|i| [0.25, 0.5, -0.25, 0.125][i % 4])
            .collect();
        let host_a = vec![-1.0f32; HV];
        let host_gamma = pattern(S, 3, 7, 1.0 / 16.0, 0.0)
            .iter()
            .map(|v| v + 0.5)
            .collect::<Vec<_>>();
        let mut host_state = pattern(STATE_WORDS, 4, 19, 1.0 / 2048.0, 0.004);
        if poison.state {
            host_state[STATE_WORDS - 1] = f32::from_bits(0x7fc0_0001);
        }
        let bf16_weights = |salt: usize| -> Vec<u8> {
            pattern(HV * N, salt, 11, 1.0 / 64.0, 0.08)
                .into_iter()
                .flat_map(|v| bf_bits(v).to_le_bytes())
                .collect()
        };
        Ok(Self {
            mixed: upload(context, &bytes_of(&host_mixed))?,
            mixed_h: blank(tokens * N * 2)?,
            mixed_bf: blank(tokens * N * 2)?,
            mixed_bf_lo: blank(tokens * N * 2)?,
            qkv_w: upload(context, &q8_0(C, N, 1).0)?,
            z_w: upload(context, &q8_0(ZV, N, 2).0)?,
            out_w: upload(context, &q8_0(N, ZV, 3).0)?,
            alpha_w: upload(context, &bf16_weights(5))?,
            beta_w: upload(context, &bf16_weights(6))?,
            scratch: blank(C * N * 2)?,
            qkv: blank(tokens * C * 4)?,
            z: blank(tokens * ZV * 4)?,
            ab: blank(tokens * 2 * HV * 4)?,
            dt: upload(context, &bytes_of(&dt))?,
            a: upload(context, &bytes_of(&host_a))?,
            gate: blank(tokens * HV * 4)?,
            beta: blank(tokens * HV * 4)?,
            history: upload(context, &bytes_of(&host_history))?,
            conv_w: upload(context, &bytes_of(&host_conv_w))?,
            next_history: blank(HISTORY_WORDS * 4)?,
            h: blank(tokens * C * 4)?,
            state: upload(context, &bytes_of(&host_state))?,
            next_state: blank(STATE_WORDS * 4)?,
            y: blank(tokens * ZV * 4)?,
            gamma: upload(context, &bytes_of(&host_gamma))?,
            y16: blank(tokens * ZV * 2)?,
            bo: blank(tokens * N * 4)?,
            host_mixed,
            host_history,
            host_conv_w,
            host_dt: dt,
            host_a,
            host_gamma,
            host_state,
        })
    }
    pub(super) fn release(self) -> Result<()> {
        let mut result = Ok(());
        for buffer in [
            self.mixed,
            self.mixed_h,
            self.mixed_bf,
            self.mixed_bf_lo,
            self.qkv_w,
            self.z_w,
            self.out_w,
            self.alpha_w,
            self.beta_w,
            self.scratch,
            self.qkv,
            self.z,
            self.ab,
            self.dt,
            self.a,
            self.gate,
            self.beta,
            self.history,
            self.conv_w,
            self.next_history,
            self.h,
            self.state,
            self.next_state,
            self.y,
            self.gamma,
            self.y16,
            self.bo,
        ] {
            result = combine(result, buffer.release());
        }
        result
    }
}

pub(super) fn mismatch<T>(what: &'static str) -> Result<T> {
    Err(Error::InvalidDriverValue(what))
}
