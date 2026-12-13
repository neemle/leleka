//! How an arm chooses its codes, written `name:diag:alpha:damp:tau:power` or `name:carry:damp:power`.
//!
//! `diag`: column `j` of an expert counts `(m_j / mean m)^alpha + damp`, where `m_j` is the second moment of the input
//! that multiplies it, over the expert's calibration rows blended with `tau` rows of the layer's moments.
//! `carry`: with `h` the second-moment matrix of the input, each block of 256 columns is aimed at its weights plus what
//! the errors of the blocks before it leave to repair, and counts by the diagonal of its own part of `h`'s factor;
//! `damp` is added to the diagonal of `h` in units of its mean.
//! `name:shape:damp:power:rank:iterations` is `carry` whose block also shapes its error by the `rank` leading
//! directions of its own part of the factor, over `iterations` searches.
//! `power`: a calibration row counts its router weight to this power.

/// The column weighting of an arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weighting {
    Diagonal { alpha: f32, damp: f32, tau: f32 },
    /// `own`: gate and up take every expert's own second moments, blended with that many rows of the layer's.
    /// `down`: another `damp` for down.
    Carried { damp: f64, down: Option<f64>, own: Option<f64>, shaping: Option<Shaped> },
}

/// How a block shapes its own error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaped {
    pub rank: usize,
    pub iterations: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    /// The suffix of the arm's files.
    pub name: String,
    pub weighting: Weighting,
    pub power: f32,
    /// `carry` and `shape`: a weight also counts `1 + large * (its size over its block's root mean square)^2`.
    pub large: f32,
    /// `carry`: the power of a neuron's activity multipliers on gate and up (`crate::activity`); 0 leaves them out.
    pub active: f32,
}

impl Recipe {
    pub fn parse(text: &str) -> Result<Self, String> {
        let number = |s: &str| s.parse::<f32>().map_err(|_| format!("{text}: {s} is not a number"));
        // Trailing `key=value` options belong to `carry` and `shape`.
        let mut parts: Vec<&str> = text.split(':').collect();
        let (mut own, mut down, mut large, mut active) = (None, None, 0.0, 0.0);
        while let Some((key, value)) = parts.last().and_then(|part| part.split_once('=')) {
            match key {
                "own" => own = Some(f64::from(number(value)?)),
                "down" => down = Some(f64::from(number(value)?)),
                "large" => large = number(value)?,
                "active" => active = number(value)?,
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
                let weighting = Weighting::Carried { damp: f64::from(number(damp)?), down, own, shaping: None };
                (name, weighting, number(power)?)
            }
            [name, "shape", damp, power, rank, iterations] => {
                let count = |s: &str| s.parse::<u32>().map_err(|_| format!("{text}: {s} is not a count"));
                let shaping = Some(Shaped { rank: count(rank)? as usize, iterations: count(iterations)? });
                let weighting = Weighting::Carried { damp: f64::from(number(damp)?), down, own, shaping };
                (name, weighting, number(power)?)
            }
            _ => {
                return Err(format!(
                    "{text}: expected name:diag:alpha:damp:tau:power, name:carry:damp:power or \
                     name:shape:damp:power:rank:iterations"
                ));
            }
        };
        Ok(Self { name: name.to_string(), weighting, power, large, active })
    }
}

#[cfg(test)]
mod tests {
    use super::{Recipe, Shaped, Weighting};

    #[test]
    fn a_recipe_is_read_from_its_text() {
        let diag = Recipe::parse("tr1w:diag:1:0.5:32:2").unwrap();
        assert_eq!(diag.weighting, Weighting::Diagonal { alpha: 1.0, damp: 0.5, tau: 32.0 });
        let carried = Recipe::parse("tr1q:carry:0.5:2").unwrap().weighting;
        assert_eq!(carried, Weighting::Carried { damp: 0.5, down: None, own: None, shaping: None });
        let shaped = Recipe::parse("tr1q:shape:0.5:2:4:8:own=64:down=2").unwrap().weighting;
        let shaping = Some(Shaped { rank: 4, iterations: 8 });
        assert_eq!(shaped, Weighting::Carried { damp: 0.5, down: Some(2.0), own: Some(64.0), shaping });
        assert!(Recipe::parse("tr1w:diag:1").is_err());
    }
}
