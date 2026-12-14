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

/// The `x` with `l l^T x = b`, for the lower-triangular `l` of an `n x n` matrix.
fn solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 0..n {
        x[i] = (x[i] - dot_f64(&l[i * n..i * n + i], &x[..i])) / l[i * n + i];
    }
    for i in (0..n).rev() {
        x[i] /= l[i * n + i];
        let value = x[i];
        x[..i].iter_mut().zip(&l[i * n..i * n + i]).for_each(|(x, &l)| *x -= l * value);
    }
    x
}

/// The `n x n` matrix `M` with which `M z` predicts `missing` from `z` with the smallest weighted squared error, held
/// back by a ridge of `lambda` mean diagonals. `z` and `missing` are rows x `n`.
pub fn ridge(z: &[f32], missing: &[f32], weights: &[f32], n: usize, lambda: f64) -> Result<Vec<f32>, String> {
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    if total <= 0.0 {
        return Ok(vec![0.0; n * n]);
    }
    let mut a = second_moment_matrix(z, weights, n, false);
    let mean = (0..n).map(|i| a[i * n + i]).sum::<f64>() / n as f64;
    (0..n).for_each(|i| a[i * n + i] += (lambda * mean).max(f64::MIN_POSITIVE));
    let l = cholesky(&a, n)?;
    let mut cross = vec![0.0f64; n * n];
    for ((z, missing), &weight) in z.chunks_exact(n).zip(missing.chunks_exact(n)).zip(weights) {
        for (row, &e) in cross.chunks_exact_mut(n).zip(missing) {
            let scaled = f64::from(weight) * f64::from(e) / total;
            row.iter_mut().zip(z).for_each(|(c, &z)| *c += scaled * f64::from(z));
        }
    }
    Ok(cross.chunks_exact(n).flat_map(|row| solve(&l, n, row)).map(|v| v as f32).collect())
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
