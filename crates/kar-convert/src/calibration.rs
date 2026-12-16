//! What the engine dumped of a layer's router input (`LELEKA_CALIB_MOE_DIR`), and each expert's share of it.

use std::path::Path;

use leleka_kar_codec::f16_bits_to_f32;

/// Experts a row is routed to.
const USED: usize = 8;

/// The dumped rows of one layer.
pub struct LayerRows {
    pub cols: usize,
    /// Rows x `cols`.
    pub input: Vec<f32>,
    /// Rows x `USED`.
    experts: Vec<u32>,
    router_weights: Vec<f32>,
}

/// The rows one expert multiplies, with the weight of each.
pub struct ExpertRows {
    /// Rows x cols.
    pub input: Vec<f32>,
    pub weights: Vec<f32>,
    /// The dump row of every row.
    pub rows: Vec<usize>,
    /// The router weight of every row.
    pub router_weights: Vec<f32>,
}

fn words(path: &Path) -> Result<Vec<[u8; 4]>, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(bytes.as_chunks::<4>().0.to_vec())
}

impl LayerRows {
    pub fn read(dir: &Path, layer: usize, cols: usize) -> Result<Self, String> {
        let file = |suffix: &str| dir.join(format!("blk.{layer}.{suffix}"));
        let x = std::fs::read(file("x")).map_err(|error| format!("{}: {error}", file("x").display()))?;
        let halves = x.as_chunks::<2>().0;
        let input: Vec<f32> = halves.iter().map(|pair| f16_bits_to_f32(u16::from_le_bytes(*pair))).collect();
        let experts: Vec<u32> = words(&file("ids"))?.into_iter().map(u32::from_le_bytes).collect();
        let router_weights: Vec<f32> = words(&file("w"))?.into_iter().map(f32::from_le_bytes).collect();
        let rows = input.len() / cols;
        if rows == 0
            || input.len() != rows * cols
            || experts.len() != rows * USED
            || router_weights.len() != rows * USED
        {
            return Err(format!("{}: the dump of layer {layer} does not fit {cols} columns", dir.display()));
        }
        if input.iter().any(|v| !v.is_finite()) || router_weights.iter().any(|v| !v.is_finite()) {
            return Err(format!("{}: the dump of layer {layer} holds non-finite values", dir.display()));
        }
        Ok(Self { cols, input, experts, router_weights })
    }

    pub fn rows(&self) -> usize {
        self.input.len() / self.cols
    }

    /// Every expert's rows; a row's weight is its router weight to the power `power`.
    pub fn per_expert(&self, experts: usize, power: f32) -> Result<Vec<ExpertRows>, String> {
        let empty =
            || ExpertRows { input: Vec::new(), weights: Vec::new(), rows: Vec::new(), router_weights: Vec::new() };
        let mut out: Vec<ExpertRows> = (0..experts).map(|_| empty()).collect();
        for (at, (&expert, &weight)) in self.experts.iter().zip(&self.router_weights).enumerate() {
            let row = at / USED;
            let of = out.get_mut(expert as usize).ok_or("an expert number past the layer's experts")?;
            of.input.extend_from_slice(&self.input[row * self.cols..(row + 1) * self.cols]);
            of.weights.push(weight.powf(power));
            of.rows.push(row);
            of.router_weights.push(weight);
        }
        Ok(out)
    }

    /// The weight of every dump row over all its experts.
    pub fn row_weights(&self, power: f32) -> Vec<f32> {
        self.router_weights.as_chunks::<USED>().0.iter().map(|w| w.iter().map(|w| w.powf(power)).sum()).collect()
    }
}
