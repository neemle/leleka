//! The little dense linear algebra the weighted encoders need. The accumulators are arrays, so the compiler
//! vectorises them without reassociating a sum.

use crate::parallel;

const LANES: usize = 32;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    let ((a_body, a_tail), (b_body, b_tail)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in a_body.iter().zip(b_body) {
        for i in 0..LANES {
            sums[i] += x[i] * y[i];
        }
    }
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f32>() + tail
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.0f64; 16];
    let ((a_body, a_tail), (b_body, b_tail)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in a_body.iter().zip(b_body) {
        for i in 0..16 {
            sums[i] += x[i] * y[i];
        }
    }
    let tail: f64 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f64>() + tail
}

/// `x` (n rows of `cols`) times the transpose of `matrix` (r rows of `cols`): n rows of r.
pub fn times_transposed(x: &[f32], matrix: &[f32], cols: usize) -> Vec<f32> {
    let rows = matrix.len() / cols;
    let mut out = vec![0.0f32; x.len() / cols * rows];
    for (x, out) in x.chunks_exact(cols).zip(out.chunks_exact_mut(rows)) {
        for (out, m) in out.iter_mut().zip(matrix.chunks_exact(cols)) {
            *out = dot(x, m);
        }
    }
    out
}

/// The sum of `weight * x x^T` over the rows of `x`, divided by the sum of the weights: `cols x cols`.
pub fn second_moment_matrix(x: &[f32], weights: &[f32], cols: usize, split_over_threads: bool) -> Vec<f64> {
    let rows = weights.len();
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    // Columns of x, each row scaled by the root of its weight.
    let mut columns = vec![0.0f32; rows * cols];
    for (r, (row, &weight)) in x.chunks_exact(cols).zip(weights).enumerate() {
        let root = weight.sqrt();
        for (c, &value) in row.iter().enumerate() {
            columns[c * rows + r] = value * root;
        }
    }
    let mut out = vec![0.0f64; cols * cols];
    if total <= 0.0 {
        return out;
    }
    let column = |c: usize| &columns[c * rows..(c + 1) * rows];
    let line = |i: usize| (0..=i).map(|j| f64::from(dot(column(i), column(j))) / total).collect::<Vec<f64>>();
    let lines = if split_over_threads { parallel::map(cols, line) } else { (0..cols).map(line).collect() };
    for (i, line) in lines.into_iter().enumerate() {
        for (j, value) in line.into_iter().enumerate() {
            out[i * cols + j] = value;
            out[j * cols + i] = value;
        }
    }
    out
}

/// Orthonormalises the rows in place.
fn orthonormalise(vectors: &mut [f32], cols: usize) {
    for n in 0..vectors.len() / cols {
        let (before, rest) = vectors.split_at_mut(n * cols);
        let row = &mut rest[..cols];
        for other in before.chunks_exact(cols) {
            let along = dot(row, other);
            row.iter_mut().zip(other).for_each(|(v, &o)| *v -= along * o);
        }
        let length = dot(row, row).sqrt().max(f32::MIN_POSITIVE);
        row.iter_mut().for_each(|v| *v /= length);
    }
}

/// The `rank` leading eigenvectors (rows) and eigenvalues of a symmetric positive-semidefinite `n x n` matrix, by
/// orthogonal iteration.
pub fn leading_directions(h: &[f32], n: usize, rank: usize, sweeps: usize) -> (Vec<f32>, Vec<f32>) {
    let mut vectors: Vec<f32> = (0..rank * n).map(|i| ((i * 7919 + 13) % 101) as f32 / 101.0 - 0.5).collect();
    for _ in 0..sweeps {
        orthonormalise(&mut vectors, n);
        vectors = times_transposed(&vectors, h, n);
    }
    orthonormalise(&mut vectors, n);
    let images = times_transposed(&vectors, h, n);
    let values = vectors.chunks_exact(n).zip(images.chunks_exact(n)).map(|(v, hv)| dot(v, hv)).collect();
    (vectors, values)
}

/// An importance `d` of mean 1 and directions `v_r` (rank x n) with which `sum d e^2 + sum_r (v_r . e)^2` is about
/// proportional to `|L e|^2`: the leading directions of `L^T L` beyond the mean of the rest of its spectrum, and what
/// of its diagonal they leave.
pub fn shaped_metric(l: &[f32], n: usize, rank: usize) -> (Vec<f32>, Vec<f32>) {
    let columns: Vec<f32> = (0..n).flat_map(|i| (0..n).map(move |k| l[k * n + i])).collect();
    let s = times_transposed(&columns, &columns, n);
    let trace: f32 = (0..n).map(|i| s[i * n + i]).sum();
    let (mut vectors, values) = leading_directions(&s, n, rank, 40);
    let floor = ((trace - values.iter().sum::<f32>()) / (n - rank) as f32).max(trace * 1e-6 / n as f32);
    let mut diagonal: Vec<f32> = (0..n).map(|i| s[i * n + i]).collect();
    for (vector, value) in vectors.chunks_exact_mut(n).zip(values) {
        let gain = (value - floor).max(0.0).sqrt();
        vector.iter_mut().for_each(|v| *v *= gain);
        diagonal.iter_mut().zip(vector.iter()).for_each(|(d, &v)| *d -= v * v);
    }
    let smallest = floor * 0.1;
    diagonal.iter_mut().for_each(|d| *d = d.max(smallest));
    let mean = diagonal.iter().sum::<f32>() / n as f32;
    diagonal.iter_mut().for_each(|d| *d /= mean);
    let root = mean.sqrt();
    vectors.iter_mut().for_each(|v| *v /= root);
    (diagonal, vectors)
}

/// The lower-triangular `L` with `L L^T = h` of a symmetric positive-definite `n x n` matrix.
fn cholesky(h: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (above, row) = l.split_at(i * n);
            let other = if i == j { &row[..j] } else { &above[j * n..j * n + j] };
            let rest = h[i * n + j] - dot_f64(&row[..j], other);
            if i == j {
                if rest <= 0.0 {
                    return Err(format!("cholesky: not positive definite at {i}"));
                }
                l[i * n + i] = rest.sqrt();
            } else {
                l[i * n + j] = rest / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// The lower-triangular `L` with `L^T L = h + damp * mean(diag h) * I`, so that `e^T h e` is about `|L e|^2` and row
/// `i` of `L e` needs only the errors up to `i`.
pub fn trailing_factor(h: &[f64], n: usize, damp: f64) -> Result<Vec<f32>, String> {
    let mean = (0..n).map(|i| h[i * n + i]).sum::<f64>() / n as f64;
    let add = if mean > 0.0 { damp * mean } else { 1.0 };
    // Cholesky of the matrix with rows and columns in reverse order.
    let mut reversed = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            reversed[i * n + j] = h[(n - 1 - i) * n + (n - 1 - j)];
        }
        reversed[i * n + i] += add;
    }
    let m = cholesky(&reversed, n)?;
    let mut l = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..=i {
            l[i * n + j] = m[(n - 1 - j) * n + (n - 1 - i)] as f32;
        }
    }
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::trailing_factor;

    #[test]
    fn the_trailing_factor_gives_back_the_matrix() {
        let h = [4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0];
        let l = trailing_factor(&h, 3, 0.0).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let product: f32 = (0..3).map(|k| l[k * 3 + i] * l[k * 3 + j]).sum();
                assert!((f64::from(product) - h[i * 3 + j]).abs() < 1e-5);
            }
        }
        assert_eq!((l[1], l[2], l[5]), (0.0, 0.0, 0.0));
    }
}
