//! How an arm chooses its codes, written `name:diag:alpha:damp:tau:power` or `name:carry:damp:power[:own=rows]`.
//!
//! `diag`: column `j` of an expert counts `(m_j / mean m)^alpha + damp`, where `m_j` is the second moment of the input
//! that multiplies it, over the expert's calibration rows blended with `tau` rows of the layer's moments.
//! `carry`: with `h` the second-moment matrix of the input, each block of 256 columns is aimed at its weights plus what
//! the errors of the blocks before it leave to repair, and counts by the diagonal of its own part of `h`'s factor;
//! `damp` is added to the diagonal of `h` in units of its mean.
//! `power`: a calibration row counts its router weight to this power.

/// The column weighting of an arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weighting {
    Diagonal { alpha: f32, damp: f32, tau: f32 },
    /// `own`: gate and up take every expert's own second moments, blended with that many rows of the layer's, instead
    /// of one matrix for the whole layer.
    Carried { damp: f64, own: Option<f64> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    /// The suffix of the arm's files.
    pub name: String,
    pub weighting: Weighting,
    pub power: f32,
}

impl Recipe {
    pub fn parse(text: &str) -> Result<Self, String> {
        let number = |s: &str| s.parse::<f32>().map_err(|_| format!("{text}: {s} is not a number"));
        let parts: Vec<&str> = text.split(':').collect();
        let carried = |damp: &str, own: Option<f64>| -> Result<Weighting, String> {
            Ok(Weighting::Carried { damp: f64::from(number(damp)?), own })
        };
        let (name, weighting, power) = match parts[..] {
            [name, "diag", alpha, damp, tau, power] => {
                let weighting = Weighting::Diagonal { alpha: number(alpha)?, damp: number(damp)?, tau: number(tau)? };
                (name, weighting, number(power)?)
            }
            [name, "carry", damp, power] => (name, carried(damp, None)?, number(power)?),
            [name, "carry", damp, power, own] => {
                let rows = own.strip_prefix("own=").ok_or_else(|| format!("{text}: {own} is not own=<rows>"))?;
                (name, carried(damp, Some(f64::from(number(rows)?)))?, number(power)?)
            }
            _ => return Err(format!("{text}: expected name:diag:alpha:damp:tau:power or name:carry:damp:power")),
        };
        Ok(Self { name: name.to_string(), weighting, power })
    }
}

#[cfg(test)]
mod tests {
    use super::{Recipe, Weighting};

    #[test]
    fn a_recipe_is_read_from_its_text() {
        let diag = Recipe::parse("tr1w:diag:1:0.5:32:2").unwrap();
        assert_eq!(diag.weighting, Weighting::Diagonal { alpha: 1.0, damp: 0.5, tau: 32.0 });
        let carried = Recipe::parse("tr1q:carry:0.5:2").unwrap().weighting;
        assert_eq!(carried, Weighting::Carried { damp: 0.5, own: None });
        let own = Recipe::parse("tr1q:carry:0.5:2:own=64").unwrap().weighting;
        assert_eq!(own, Weighting::Carried { damp: 0.5, own: Some(64.0) });
        assert!(Recipe::parse("tr1w:diag:1").is_err());
    }
}
