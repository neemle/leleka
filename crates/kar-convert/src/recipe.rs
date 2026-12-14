//! How an arm chooses its codes, written `name:diag:alpha:damp:tau:power` or `name:carry:damp:power`, then any of the
//! options `own=rows` and `fix=lambda`.
//!
//! `diag`: column `j` of an expert counts `(m_j / mean m)^alpha + damp`, where `m_j` is the second moment of the input
//! that multiplies it, over the expert's calibration rows blended with `tau` rows of the layer's moments.
//! `carry`: with `h` the second-moment matrix of the input, each block of 256 columns is aimed at its weights plus what
//! the errors of the blocks before it leave to repair, and counts by the diagonal of its own part of `h`'s factor;
//! `damp` is added to the diagonal of `h` in units of its mean.
//! `own`: under `carry`, gate and up take every expert's own `h`, blended with that many rows of the layer's.
//! `fix`: down is aimed at what makes up for the error of the input gate and up give it (`weighted::compensated`).
//! `power`: a calibration row counts its router weight to this power.

/// The column weighting of an arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weighting {
    Diagonal { alpha: f32, damp: f32, tau: f32 },
    Carried { damp: f64, own: Option<f64> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    /// The suffix of the arm's files.
    pub name: String,
    pub weighting: Weighting,
    pub power: f32,
    /// The ridge of the compensation of down, in mean diagonals.
    pub fix: Option<f64>,
}

impl Recipe {
    pub fn parse(text: &str) -> Result<Self, String> {
        let number = |s: &str| s.parse::<f32>().map_err(|_| format!("{text}: {s} is not a number"));
        let mut parts: Vec<&str> = text.split(':').collect();
        let (mut own, mut fix) = (None, None);
        while let Some((key, value)) = parts.last().and_then(|part| part.split_once('=')) {
            match key {
                "own" => own = Some(f64::from(number(value)?)),
                "fix" => fix = Some(f64::from(number(value)?)),
                _ => return Err(format!("{text}: unknown option {key}")),
            }
            parts.pop();
        }
        let (name, weighting, power) = match parts[..] {
            [name, "diag", alpha, damp, tau, power] => {
                let weighting = Weighting::Diagonal { alpha: number(alpha)?, damp: number(damp)?, tau: number(tau)? };
                (name, weighting, number(power)?)
            }
            [name, "carry", damp, power] => {
                (name, Weighting::Carried { damp: f64::from(number(damp)?), own }, number(power)?)
            }
            _ => return Err(format!("{text}: expected name:diag:alpha:damp:tau:power or name:carry:damp:power")),
        };
        Ok(Self { name: name.to_string(), weighting, power, fix })
    }
}

#[cfg(test)]
mod tests {
    use super::{Recipe, Weighting};

    #[test]
    fn a_recipe_is_read_from_its_text() {
        let diag = Recipe::parse("tr1w:diag:1:0.5:32:2").unwrap();
        assert_eq!(diag.weighting, Weighting::Diagonal { alpha: 1.0, damp: 0.5, tau: 32.0 });
        let carried = Recipe::parse("tr1q:carry:0.5:2").unwrap();
        assert_eq!((carried.weighting, carried.fix), (Weighting::Carried { damp: 0.5, own: None }, None));
        let both = Recipe::parse("tr1q:carry:0.5:2:own=64:fix=1").unwrap();
        assert_eq!((both.weighting, both.fix), (Weighting::Carried { damp: 0.5, own: Some(64.0) }, Some(1.0)));
        assert!(Recipe::parse("tr1w:diag:1").is_err());
    }
}
