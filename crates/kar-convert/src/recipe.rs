//! How an arm chooses its codes, written `name:diag:alpha:damp:tau:power` or `name:carry:damp:power`.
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
    Carried { damp: f64 },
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
        let (name, weighting, power) = match parts[..] {
            [name, "diag", alpha, damp, tau, power] => {
                let weighting = Weighting::Diagonal { alpha: number(alpha)?, damp: number(damp)?, tau: number(tau)? };
                (name, weighting, number(power)?)
            }
            [name, "carry", damp, power] => {
                (name, Weighting::Carried { damp: f64::from(number(damp)?) }, number(power)?)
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
        assert_eq!(Recipe::parse("tr1q:carry:0.5:2").unwrap().weighting, Weighting::Carried { damp: 0.5 });
        assert!(Recipe::parse("tr1w:diag:1").is_err());
    }
}
