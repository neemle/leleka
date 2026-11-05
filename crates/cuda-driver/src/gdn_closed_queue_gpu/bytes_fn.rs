//! Moved out of the parent module by STRA-338: fn bytes, fn upload, fn blank, fn read, fn pattern, impl Row ....

#[allow(unused_imports)]
use super::*;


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
    (0..count)
        .map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset)
        .collect()
}
impl<'a> Row<'a> {
    pub(super) fn new(context: &'a Context<'_>, salt: usize, poison: Poison) -> Result<Self> {
        let nan = f32::from_bits(0x7fc0_0001);
        let mut alpha = pattern(48, salt, 17, 1.0 / 32.0, 0.25);
        if poison.alpha {
            alpha[47] = nan;
        }
        let mut weights = (0..4 * CHANNELS)
            .map(|i| [0.25, 0.5, -0.25, 0.125][(i + salt) % 4])
            .collect::<Vec<f32>>();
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
        Ok(Self {
            history: upload(context, &pattern(HISTORY, salt, 13, 1.0 / 256.0, 0.0234))?,
            qkv: upload(context, &pattern(CHANNELS, salt + 1, 29, 1.0 / 64.0, 0.21))?,
            weights: upload(context, &weights)?,
            alpha: upload(context, &alpha)?,
            beta_raw: upload(context, &pattern(48, salt + 3, 11, 1.0 / 16.0, 0.3))?,
            dt: upload(context, &[-2.0; 48])?,
            a: upload(context, &[1.0; 48])?,
            gamma: upload(context, &[1.0; 128])?,
            z: upload(context, &z)?,
            state: upload(context, &state)?,
            next_history: blank(context, HISTORY)?,
            raw: blank(context, CHANNELS)?,
            h: blank(context, CHANNELS)?,
            // The retained QK slot keeps a preset positive-zero tail.
            qk: blank(context, CHANNELS)?,
            sigmoid: blank(context, 48)?,
            gate: blank(context, 48)?,
            next_state: blank(context, STATE)?,
            readout: blank(context, VALUES)?,
            normalized: blank(context, VALUES)?,
        })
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
    context.gdn_conv_silu_f32(
        &row.history,
        &row.qkv,
        &row.weights,
        &mut row.next_history,
        &mut row.raw,
        &mut row.h,
    )?;
    context.gdn_qk_l2_f32(&row.h, &mut row.qk, EPSILON)?;
    context.gdn_beta_sigmoid_f32(&row.beta_raw, &mut row.sigmoid)?;
    context.gdn_gate_softplus_f32(&row.alpha, &row.dt, &row.a, &mut row.gate)?;
    context.gdn_step_from_products_f32(
        &row.state,
        &row.qk,
        &row.h,
        &row.gate,
        &row.sigmoid,
        &mut row.next_state,
        &mut row.readout,
    )?;
    context.gdn_out_norm_f32(
        &row.readout,
        &row.z,
        &row.gamma,
        &mut row.normalized,
        EPSILON,
    )
}

pub(super) fn queued<'q>(queue: &'q mut GdnRowQueue<'_>, row: &'q Row<'_>) -> Result<GdnRowCompletion> {
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu(
        &row.history,
        &row.qkv,
        &row.weights,
        &row.next_history,
        &row.raw,
        &row.h,
    )?;
    prefix.qk_l2(&row.h, &row.qk, EPSILON)?;
    prefix.beta_sigmoid(&row.beta_raw, &row.sigmoid)?;
    prefix.gate_softplus(&row.alpha, &row.dt, &row.a, &row.gate)?;
    prefix.recurrence(
        &row.state,
        &row.qk,
        &row.h,
        &row.gate,
        &row.sigmoid,
        &row.next_state,
        &row.readout,
    )?;
    prefix.scan_z(&row.z)?;
    prefix.out_norm(&row.readout, &row.z, &row.gamma, &row.normalized, EPSILON)?;
    prefix.fetch_next_history(&row.next_history)?;
    prefix.finish()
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
    prefix.conv_silu_columns(
        &row.history,
        columns,
        index,
        &row.weights,
        &row.next_history,
        &row.raw,
        &row.h,
    )?;
    prefix.qk_l2(&row.h, &row.qk, EPSILON)?;
    prefix.beta_sigmoid(&row.beta_raw, &row.sigmoid)?;
    prefix.gate_softplus(&row.alpha, &row.dt, &row.a, &row.gate)?;
    prefix.recurrence(
        &row.state,
        &row.qk,
        &row.h,
        &row.gate,
        &row.sigmoid,
        &row.next_state,
        &row.readout,
    )?;
    prefix.scan_z(&row.z)?;
    prefix.out_norm(&row.readout, &row.z, &row.gamma, &row.normalized, EPSILON)?;
    prefix.fetch_next_history(&row.next_history)?;
    prefix.finish()
}

/// Batched host image: row `used` is the row's own QKV, every other row differs.
pub(super) fn column_image(salt: usize, tokens: usize, used: usize) -> Vec<f32> {
    let mut image = Vec::with_capacity(tokens * CHANNELS);
    for row in 0..tokens {
        let source = if row == used {
            salt + 1
        } else {
            salt + 40 + row
        };
        image.extend(pattern(CHANNELS, source, 29, 1.0 / 64.0, 0.21));
    }
    image
}
