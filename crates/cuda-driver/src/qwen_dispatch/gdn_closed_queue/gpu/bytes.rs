//! GPU test fixtures of the GDN row queue: a Row of whole device owners with deterministic (optionally NaN-tailed)
//! inputs, the scalar reference sequence, the queued programs (own or retained QKV row) and upload/readback helpers.

use super::{
    CHANNELS, Context, DeviceBuffer, EPSILON, GdnConvBuffers, GdnOutNormBuffers, GdnRecurrenceBuffers,
    GdnRowCompletion, GdnRowPrefix, GdnRowQueue, HISTORY, Poison, Result, Row, STATE, VALUES, combine,
};
use crate::{GdnConvResult, GdnGates, GdnOutNormInput, GdnStepProducts, GdnStepResult};

pub(super) fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn upload<'a>(context: &'a Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(values.len() * 4)?;
    match buffer.copy_from(&bytes(values)) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()).map(|()| unreachable!()),
    }
}
pub(super) fn blank<'a>(context: &'a Context<'_>, words: usize) -> Result<DeviceBuffer<'a>> {
    upload(context, &vec![0.0; words])
}
pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.len()];
    buffer.copy_to(&mut out)?;
    Ok(out)
}
pub(super) fn pattern(count: usize, salt: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count).map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset).collect()
}
impl<'a> Row<'a> {
    /// The convolution owners of this row over the given QKV owner (the row's own or a retained columns owner).
    pub(super) fn conv_buffers<'s>(&'s self, qkv: &'s DeviceBuffer<'s>) -> GdnConvBuffers<'s> {
        GdnConvBuffers {
            history: &self.history,
            qkv,
            weights: &self.weights,
            next_history: &self.next_history,
            raw: &self.raw,
            h: &self.h,
        }
    }
    /// The recurrence owners of this row writing `next_state`.
    pub(super) fn recurrence_buffers<'s>(&'s self, next_state: &'s DeviceBuffer<'s>) -> GdnRecurrenceBuffers<'s> {
        GdnRecurrenceBuffers {
            state: &self.state,
            qk: &self.qk,
            h: &self.h,
            gate: &self.gate,
            beta: &self.sigmoid,
            next_state,
            readout: &self.readout,
        }
    }
    /// The output-norm owners of this row.
    pub(super) fn out_norm_buffers(&self) -> GdnOutNormBuffers<'_> {
        GdnOutNormBuffers { readout: &self.readout, z: &self.z, gamma: &self.gamma, normalized: &self.normalized }
    }
    pub(super) fn new(context: &'a Context<'_>, salt: usize, poison: Poison) -> Result<Self> {
        let (host_alpha, host_weights, host_state, host_z) = Self::host_inputs(salt, poison);
        let [history, qkv, weights, alpha, beta_raw] = Self::upload_front(context, salt, [&host_weights, &host_alpha])?;
        let [dt, a, gamma, z, state] = Self::upload_constants(context, [&host_z, &host_state])?;
        let [next_history, raw, h, qk, sigmoid] = Self::blank_products(context)?;
        let [gate, next_state, readout, normalized] = Self::blank_tail(context)?;
        Ok(Self {
            history,
            qkv,
            weights,
            alpha,
            beta_raw,
            dt,
            a,
            gamma,
            z,
            state,
            next_history,
            raw,
            h,
            qk,
            sigmoid,
            gate,
            next_state,
            readout,
            normalized,
        })
    }
    /// The history, QKV, convolution weights, alpha and raw beta uploads; `host` holds the weights and alpha words.
    fn upload_front(context: &'a Context<'_>, salt: usize, host: [&[f32]; 2]) -> Result<[DeviceBuffer<'a>; 5]> {
        Ok([
            upload(context, &pattern(HISTORY, salt, 13, 1.0 / 256.0, 0.0234))?,
            upload(context, &pattern(CHANNELS, salt + 1, 29, 1.0 / 64.0, 0.21))?,
            upload(context, host[0])?,
            upload(context, host[1])?,
            upload(context, &pattern(48, salt + 3, 11, 1.0 / 16.0, 0.3))?,
        ])
    }
    /// The dt, a and gamma constants, then the Z and state uploads; `host` holds the Z and state words.
    fn upload_constants(context: &'a Context<'_>, host: [&[f32]; 2]) -> Result<[DeviceBuffer<'a>; 5]> {
        Ok([
            upload(context, &[-2.0; 48])?,
            upload(context, &[1.0; 48])?,
            upload(context, &[1.0; 128])?,
            upload(context, host[0])?,
            upload(context, host[1])?,
        ])
    }
    /// The next history, the convolution outputs, the retained QK slot and the sigmoid.
    fn blank_products(context: &'a Context<'_>) -> Result<[DeviceBuffer<'a>; 5]> {
        Ok([
            blank(context, HISTORY)?,
            blank(context, CHANNELS)?,
            blank(context, CHANNELS)?,
            // The retained QK slot keeps a preset positive-zero tail.
            blank(context, CHANNELS)?,
            blank(context, 48)?,
        ])
    }
    /// The gate, the next state, the readout and the normalized output.
    fn blank_tail(context: &'a Context<'_>) -> Result<[DeviceBuffer<'a>; 4]> {
        Ok([blank(context, 48)?, blank(context, STATE)?, blank(context, VALUES)?, blank(context, VALUES)?])
    }
    /// The host words of the alpha, convolution weights, state and Z inputs, each with its optional NaN tail.
    fn host_inputs(salt: usize, poison: Poison) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let nan = f32::from_bits(0x7fc0_0001);
        let mut alpha = pattern(48, salt, 17, 1.0 / 32.0, 0.25);
        if poison.alpha {
            alpha[47] = nan;
        }
        let mut weights = (0..4 * CHANNELS).map(|i| [0.25, 0.5, -0.25, 0.125][(i + salt) % 4]).collect::<Vec<f32>>();
        if poison.conv_weights {
            weights[4 * CHANNELS - 1] = nan;
        }
        let mut state = pattern(STATE, salt, 19, 1.0 / 512.0, 0.0175);
        if poison.state {
            state[STATE - 1] = nan;
        }
        let mut z = pattern(VALUES, salt + 2, 23, 1.0 / 64.0, 0.17);
        if poison.z {
            z[VALUES - 1] = nan;
        }
        (alpha, weights, state, z)
    }
    pub(super) fn release(self) -> Result<()> {
        let mut result = Ok(());
        for buffer in [
            self.history,
            self.qkv,
            self.weights,
            self.alpha,
            self.beta_raw,
            self.dt,
            self.a,
            self.gamma,
            self.z,
            self.state,
            self.next_history,
            self.raw,
            self.h,
            self.qk,
            self.sigmoid,
            self.gate,
            self.next_state,
            self.readout,
            self.normalized,
        ] {
            result = combine(result, buffer.release());
        }
        result
    }
    /// The whole result set that must be bit-identical between both paths.
    pub(super) fn products(&self) -> Result<Vec<Vec<u8>>> {
        [
            &self.next_history,
            &self.raw,
            &self.h,
            &self.qk,
            &self.sigmoid,
            &self.gate,
            &self.next_state,
            &self.readout,
            &self.normalized,
        ]
        .into_iter()
        .map(read)
        .collect()
    }
}

/// Independent original sequence: every launch separately completed.
pub(super) fn scalar(context: &Context<'_>, row: &mut Row<'_>) -> Result<()> {
    let conv = GdnConvResult { next_history: &mut row.next_history, raw: &mut row.raw, activated: &mut row.h };
    context.gdn_conv_silu_f32(&row.history, &row.qkv, &row.weights, conv)?;
    context.gdn_qk_l2_f32(&row.h, &mut row.qk, EPSILON)?;
    context.gdn_beta_sigmoid_f32(&row.beta_raw, &mut row.sigmoid)?;
    context.gdn_gate_softplus_f32(&row.alpha, &row.dt, &row.a, &mut row.gate)?;
    let products = GdnStepProducts { qk_normalized: &row.qk, conv_activated: &row.h };
    let gates = GdnGates { gate: &row.gate, beta: &row.sigmoid };
    let result = GdnStepResult { next_state: &mut row.next_state, output: &mut row.readout };
    context.gdn_step_from_products_f32(&row.state, products, gates, result)?;
    let readout = GdnOutNormInput { readout: &row.readout, z: &row.z };
    context.gdn_out_norm_f32(readout, &row.gamma, &mut row.normalized, EPSILON)
}

pub(super) fn queued<'q>(queue: &'q mut GdnRowQueue<'_>, row: &'q Row<'_>) -> Result<GdnRowCompletion> {
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu(row.conv_buffers(&row.qkv))?;
    queue_after_conv(&mut prefix, row)?;
    prefix.finish()
}

/// The stages that follow the convolution in both queued programs.
fn queue_after_conv<'l>(prefix: &mut GdnRowPrefix<'l, '_>, row: &'l Row<'_>) -> Result<()> {
    prefix.qk_l2(&row.h, &row.qk, EPSILON)?;
    prefix.beta_sigmoid(&row.beta_raw, &row.sigmoid)?;
    prefix.gate_softplus(&row.alpha, &row.dt, &row.a, &row.gate)?;
    prefix.recurrence(row.recurrence_buffers(&row.next_state))?;
    prefix.scan_z(&row.z)?;
    prefix.out_norm(row.out_norm_buffers(), EPSILON)?;
    prefix.fetch_next_history(&row.next_history)
}

/// Same program as `queued`, but QKV is row `index` of a retained batched
/// projection output (`tokens x 10,240` words), scanned as the first stage.
pub(super) fn queued_columns<'q>(
    queue: &'q mut GdnRowQueue<'_>,
    row: &'q Row<'_>,
    columns: &'q DeviceBuffer<'_>,
    index: usize,
) -> Result<GdnRowCompletion> {
    let mut prefix = queue.begin()?;
    prefix.scan_qkv_columns(columns, index)?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu_columns(row.conv_buffers(columns), index)?;
    queue_after_conv(&mut prefix, row)?;
    prefix.finish()
}

/// Batched host image: row `used` is the row's own QKV, every other row differs.
pub(super) fn column_image(salt: usize, tokens: usize, used: usize) -> Vec<f32> {
    let mut image = Vec::with_capacity(tokens * CHANNELS);
    for row in 0..tokens {
        let source = if row == used { salt + 1 } else { salt + 40 + row };
        image.extend(pattern(CHANNELS, source, 29, 1.0 / 64.0, 0.21));
    }
    image
}
