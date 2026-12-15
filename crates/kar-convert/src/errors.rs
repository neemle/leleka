//! Squared errors against the maker's weights, summed for relative L2 = sqrt(error / norm).

use crate::parallel;

const PART: usize = 1 << 20;

/// The sum of `(a - b)^2`.
pub fn squared_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "the same weights");
    let part = |n: usize| {
        let range = n * PART..(n * PART + PART).min(a.len());
        let pairs = a[range.clone()].iter().zip(&b[range]);
        pairs.map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum::<f64>()
    };
    parallel::map(a.len().div_ceil(PART), part).iter().sum()
}

pub fn squared_norm(a: &[f32]) -> f64 {
    a.iter().map(|&x| f64::from(x).powi(2)).sum()
}
