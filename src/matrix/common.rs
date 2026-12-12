use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Matrix order used by both CPU tests. Fixed so results are comparable
/// between machines rather than tuned to this one.
pub const N_CPU: usize = 256;

/// Matrix size for multi-core / GPU cache-bound modes (fits in any L3 ≥ 4 MB).
pub const N_MULTI: usize = 512;

/// Returns N such that 3 × N² × 4 bytes ≈ 80% of `available_bytes`.
pub fn target_size_for_ram(available_bytes: u64) -> usize {
    let target = (available_bytes as f64 * 0.8) as u64;
    let n = ((target / (3 * 4)) as f64).sqrt() as usize;
    // Round down to a multiple of 64 for better alignment.
    (n / 64) * 64
}

/// Generate a seeded N×N f32 matrix. Shared by CPU and GPU paths.
pub fn seeded_matrix(n: usize, seed: u64) -> Array2<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    Array2::from_shape_fn((n, n), |_| rng.r#gen::<f32>())
}

/// One CPU GEMM worker: fixed seeded inputs and a preallocated output buffer,
/// so allocation stays outside the timed section. Deliberately independent per
/// worker; see the measurement design for why the multiply is not split.
pub struct CpuKernel {
    a: Array2<f32>,
    b: Array2<f32>,
    c: Array2<f32>,
}

impl CpuKernel {
    /// Build a kernel over seeded matrices of size `n`. `seed` selects the
    /// matrix contents and does not affect timing.
    pub fn new(n: usize, seed: u64) -> Self {
        Self {
            a: seeded_matrix(n, seed),
            b: seeded_matrix(n, seed.wrapping_add(1)),
            c: Array2::zeros((n, n)),
        }
    }

    /// Compute C = A*B once, overwriting the internal output buffer.
    pub fn multiply(&mut self) {
        self.c.assign(&self.a.dot(&self.b));
    }
}

/// Straightforward triple-loop N×N multiply, used only for verification.
///
/// `a` is `m × k` and `b` must be `k × n`; returns the `m × n` product and
/// panics when the inner dimensions disagree.
pub fn gemm_naive(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
    let (m, k) = a.dim();
    let (k2, n) = b.dim();
    assert_eq!(k, k2, "inner dimensions of A and B must match");

    let mut c = Array2::<f32>::zeros((m, n));
    for i in 0..m {
        for p in 0..k {
            let a_ip = a[[i, p]];
            for j in 0..n {
                c[[i, j]] += a_ip * b[[p, j]];
            }
        }
    }
    c
}

/// Largest absolute elementwise difference between two equally shaped arrays.
///
/// Panics when the shapes differ.
pub fn max_abs_diff(x: &Array2<f32>, y: &Array2<f32>) -> f32 {
    assert_eq!(x.dim(), y.dim(), "arrays must have the same shape");

    x.iter()
        .zip(y.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_naive_multiplies_by_identity() {
        let a = seeded_matrix(8, 42);
        let identity = Array2::<f32>::from_shape_fn((8, 8), |(i, j)| {
            if i == j { 1.0 } else { 0.0 }
        });

        let product = gemm_naive(&a, &identity);
        assert!(max_abs_diff(&product, &a) <= 1e-6);
    }

    #[test]
    fn max_abs_diff_of_identical_arrays_is_zero() {
        let a = seeded_matrix(4, 42);
        assert_eq!(max_abs_diff(&a, &a), 0.0);
    }

    #[test]
    fn max_abs_diff_reports_largest_elementwise_difference() {
        let x = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Array2::from_shape_vec((2, 2), vec![1.0, 5.0, 0.0, 4.0]).unwrap();
        assert_eq!(max_abs_diff(&x, &y), 3.0);
    }

    #[test]
    fn cpu_kernel_matches_gemm_naive_at_64() {
        let mut kernel = CpuKernel::new(64, 42);
        kernel.multiply();

        let expected = gemm_naive(&kernel.a, &kernel.b);
        let difference = max_abs_diff(&kernel.c, &expected);
        assert!(difference <= 1e-2, "difference was {difference}");
    }
}
