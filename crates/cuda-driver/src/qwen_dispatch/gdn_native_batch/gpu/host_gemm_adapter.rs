//! Host stand-in for the closed cuBLAS GEMM adapter in the GDN prefill GPU smoke test (it records every call and can
//! poison an output word), plus the Fixture of uploaded inputs and blank outputs and the buffer upload/read helpers.

use super::{
    C, Context, DeviceBuffer, Error, Fixture, FixtureInputs, FixtureOutputs, GdnGemm, GdnStream, GemmShape,
    HISTORY_WORDS, HV, HostGemm, HostInputs, N, Poison, Result, S, STATE_WORDS, ZV, bf_bits, bf_value, bytes_of,
    combine, f16_value, halves_of, pattern, q8_0, words_of,
};

impl HostGemm {
    pub(super) fn run(&self, bf16: bool, [x, w, y]: [&DeviceBuffer<'_>; 3], shape: GemmShape) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        let (xb, wb, yb) = (read(x)?, read(w)?, read(y)?);
        let (xh, wh) = (halves_of(&xb), halves_of(&wb));
        let mut out = words_of(&yb);
        host_gemm(bf16, shape, [&xh, &wh], &mut out)?;
        self.poison_output(shape, &mut out);
        y.context.driver.api.copy_from(y.handle.ok_or(Error::ContextPoisoned)?, &bytes_of(&out))?;
        self.capture(shape, (!bf16).then_some(&wh[..]), xb, out);
        Ok(())
    }
    /// The configured NaN in the last output word of the Z and the alpha/beta projections.
    fn poison_output(&self, shape: GemmShape, out: &mut [f32]) {
        let GemmShape { tokens, rows, ldy, .. } = shape;
        if (self.poison.z && rows == ZV) || (self.poison.ab && rows == HV) {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
        }
    }
    /// Records the call: the FP16 matrix (`Some` for F16 calls only), the input image and the output words.
    fn capture(&self, shape: GemmShape, wh: Option<&[u16]>, xb: Vec<u8>, out: Vec<f32>) {
        let GemmShape { rows, depth, .. } = shape;
        let mut captured = self.captured.borrow_mut();
        if let Some(wh) = wh {
            captured.scratch.push((rows, wh[..rows * depth].to_vec()));
        }
        captured.x.push((depth, xb));
        captured.y.push((rows, out));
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
        self.run(false, [x, w, y], shape)
    }
    fn bf16(&self, x: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>, y: &DeviceBuffer<'_>, shape: GemmShape) -> Result<()> {
        self.run(true, [x, w, y], shape)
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
        let [mixed, mixed_h, mixed_bf, mixed_bf_lo] = Self::upload_images(context, tokens, host)?;
        let [qkv_w, z_w, out_w, alpha_w, beta_w, scratch] = Self::upload_weights(context)?;
        let [dt, a, history, conv_w, state, gamma] = Self::upload_host_words(context, host)?;
        Ok(Self {
            mixed,
            mixed_h,
            mixed_bf,
            mixed_bf_lo,
            qkv_w,
            z_w,
            out_w,
            alpha_w,
            beta_w,
            scratch,
            dt,
            a,
            history,
            conv_w,
            state,
            gamma,
        })
    }
    /// The mixed input and its three (blank) image buffers.
    fn upload_images(context: &'a Context<'_>, tokens: usize, host: &HostInputs) -> Result<[DeviceBuffer<'a>; 4]> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        Ok([
            upload(context, &bytes_of(&host.mixed))?,
            blank(tokens * N * 2)?,
            blank(tokens * N * 2)?,
            blank(tokens * N * 2)?,
        ])
    }
    /// The three Q8_0 projections, the alpha and beta weights and the blank dequantization scratch.
    fn upload_weights(context: &'a Context<'_>) -> Result<[DeviceBuffer<'a>; 6]> {
        let bf16_weights = |salt: usize| -> Vec<u8> {
            pattern(HV * N, salt, 11, 1.0 / 64.0, 0.08).into_iter().flat_map(|v| bf_bits(v).to_le_bytes()).collect()
        };
        Ok([
            upload(context, &q8_0(C, N, 1).0)?,
            upload(context, &q8_0(ZV, N, 2).0)?,
            upload(context, &q8_0(N, ZV, 3).0)?,
            upload(context, &bf16_weights(5))?,
            upload(context, &bf16_weights(6))?,
            upload(context, &vec![0; C * N * 2])?,
        ])
    }
    /// The dt, a, history, convolution weights, state and gamma words.
    fn upload_host_words(context: &'a Context<'_>, host: &HostInputs) -> Result<[DeviceBuffer<'a>; 6]> {
        Ok([
            upload(context, &bytes_of(&host.dt))?,
            upload(context, &bytes_of(&host.a))?,
            upload(context, &bytes_of(&host.history))?,
            upload(context, &bytes_of(&host.conv_w))?,
            upload(context, &bytes_of(&host.state))?,
            upload(context, &bytes_of(&host.gamma))?,
        ])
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
        let [qkv, z, ab, gate, beta] = Self::blank_projections(context, tokens)?;
        let [next_history, h, next_state, y, y16, bo] = Self::blank_program(context, tokens)?;
        Ok(Self { qkv, z, ab, gate, beta, next_history, h, next_state, y, y16, bo })
    }
    /// The blank projection outputs and the gate and beta buffers.
    fn blank_projections(context: &'a Context<'_>, tokens: usize) -> Result<[DeviceBuffer<'a>; 5]> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        Ok([
            blank(tokens * C * 4)?,
            blank(tokens * ZV * 4)?,
            blank(tokens * 2 * HV * 4)?,
            blank(tokens * HV * 4)?,
            blank(tokens * HV * 4)?,
        ])
    }
    /// The blank outputs of the recurrence program: history, convolution, state, normalized output and Out input.
    fn blank_program(context: &'a Context<'_>, tokens: usize) -> Result<[DeviceBuffer<'a>; 6]> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        Ok([
            blank(HISTORY_WORDS * 4)?,
            blank(tokens * C * 4)?,
            blank(STATE_WORDS * 4)?,
            blank(tokens * ZV * 4)?,
            blank(tokens * ZV * 2)?,
            blank(tokens * N * 4)?,
        ])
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
