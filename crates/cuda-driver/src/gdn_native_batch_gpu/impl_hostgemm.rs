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
        let (xb, wb, yb) = (read(x)?, read(w)?, read(y)?);
        let (xh, wh) = (halves_of(&xb), halves_of(&wb));
        let mut out = words_of(&yb);
        host_gemm(bf16, shape, [&xh, &wh], &mut out)?;
        let GemmShape { tokens, rows, depth, ldy, .. } = shape;
        if (self.poison.z && rows == ZV) || (self.poison.ab && rows == HV) {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
        }
        y.context.driver.api.copy_from(y.handle.ok_or(Error::ContextPoisoned)?, &bytes_of(&out))?;
        let mut captured = self.captured.borrow_mut();
        if !bf16 {
            captured.scratch.push((rows, wh[..rows * depth].to_vec()));
        }
        captured.x.push((depth, xb));
        captured.y.push((rows, out));
        Ok(())
    }
}

/// The host stand-in of one adapter GEMM: a four-term strided dot per output word, added onto `beta * out`.
fn host_gemm(bf16: bool, shape: GemmShape, [xh, wh]: [&[u16]; 2], out: &mut [f32]) -> Result<()> {
    let value = |bits: u16| {
        if bf16 { bf_value(bits) } else { f16_value(bits) }
    };
    let GemmShape { tokens, rows, depth, ldy, y_offset, beta } = shape;
    if xh.len() < tokens * depth || wh.len() < rows * depth || out.len() < tokens * ldy {
        return Err(Error::InvalidQwenShape);
    }
    for t in 0..tokens {
        for n in 0..rows {
            let mut acc = 0f32;
            for k in 0..4 {
                acc += value(xh[t * depth + (7 * n + k) % depth]) * value(wh[n * depth + (3 * k + n) % depth]);
            }
            let at = t * ldy + y_offset + n;
            out[at] = acc + beta * out[at];
        }
    }
    Ok(())
}
impl GdnGemm for HostGemm {
    fn stream(&self) -> GdnStream {
        // The host stand-in copies synchronously on the default stream.
        GdnStream::default_stream()
    }
    fn f16(&self, x: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>, y: &DeviceBuffer<'_>, shape: GemmShape) -> Result<()> {
        self.run(false, x, w, y, shape)
    }
    fn bf16(&self, x: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>, y: &DeviceBuffer<'_>, shape: GemmShape) -> Result<()> {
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
        let host = HostInputs::new(tokens, poison);
        let inp = FixtureInputs::new(context, tokens, &host)?;
        let out = FixtureOutputs::new(context, tokens)?;
        Ok(Self { inp, out, host })
    }
    pub(super) fn release(self) -> Result<()> {
        combine(self.inp.release(), self.out.release())
    }
}
impl HostInputs {
    fn new(tokens: usize, poison: Poison) -> Self {
        let mut dt = vec![-2.0f32; HV];
        if poison.dt {
            dt[0] = f32::INFINITY;
        }
        let mut state = pattern(STATE_WORDS, 4, 19, 1.0 / 2048.0, 0.004);
        if poison.state {
            state[STATE_WORDS - 1] = f32::from_bits(0x7fc0_0001);
        }
        Self {
            mixed: pattern(tokens * N, 1, 37, 1.0 / 32.0, 0.5),
            history: pattern(HISTORY_WORDS, 2, 13, 1.0 / 128.0, 0.04),
            conv_w: (0..4 * C).map(|i| [0.25, 0.5, -0.25, 0.125][i % 4]).collect(),
            dt,
            a: vec![-1.0f32; HV],
            gamma: pattern(S, 3, 7, 1.0 / 16.0, 0.0).iter().map(|v| v + 0.5).collect(),
            state,
        }
    }
}
impl<'a> FixtureInputs<'a> {
    fn new(context: &'a Context<'_>, tokens: usize, host: &HostInputs) -> Result<Self> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        let bf16_weights = |salt: usize| -> Vec<u8> {
            pattern(HV * N, salt, 11, 1.0 / 64.0, 0.08).into_iter().flat_map(|v| bf_bits(v).to_le_bytes()).collect()
        };
        Ok(Self {
            mixed: upload(context, &bytes_of(&host.mixed))?,
            mixed_h: blank(tokens * N * 2)?,
            mixed_bf: blank(tokens * N * 2)?,
            mixed_bf_lo: blank(tokens * N * 2)?,
            qkv_w: upload(context, &q8_0(C, N, 1).0)?,
            z_w: upload(context, &q8_0(ZV, N, 2).0)?,
            out_w: upload(context, &q8_0(N, ZV, 3).0)?,
            alpha_w: upload(context, &bf16_weights(5))?,
            beta_w: upload(context, &bf16_weights(6))?,
            scratch: blank(C * N * 2)?,
            dt: upload(context, &bytes_of(&host.dt))?,
            a: upload(context, &bytes_of(&host.a))?,
            history: upload(context, &bytes_of(&host.history))?,
            conv_w: upload(context, &bytes_of(&host.conv_w))?,
            state: upload(context, &bytes_of(&host.state))?,
            gamma: upload(context, &bytes_of(&host.gamma))?,
        })
    }
    fn release(self) -> Result<()> {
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
            self.dt,
            self.a,
            self.history,
            self.conv_w,
            self.state,
            self.gamma,
        ] {
            result = combine(result, buffer.release());
        }
        result
    }
}
impl<'a> FixtureOutputs<'a> {
    fn new(context: &'a Context<'_>, tokens: usize) -> Result<Self> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        Ok(Self {
            qkv: blank(tokens * C * 4)?,
            z: blank(tokens * ZV * 4)?,
            ab: blank(tokens * 2 * HV * 4)?,
            gate: blank(tokens * HV * 4)?,
            beta: blank(tokens * HV * 4)?,
            next_history: blank(HISTORY_WORDS * 4)?,
            h: blank(tokens * C * 4)?,
            next_state: blank(STATE_WORDS * 4)?,
            y: blank(tokens * ZV * 4)?,
            y16: blank(tokens * ZV * 2)?,
            bo: blank(tokens * N * 4)?,
        })
    }
    fn release(self) -> Result<()> {
        let mut result = Ok(());
        for buffer in [
            self.qkv,
            self.z,
            self.ab,
            self.gate,
            self.beta,
            self.next_history,
            self.h,
            self.next_state,
            self.y,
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
