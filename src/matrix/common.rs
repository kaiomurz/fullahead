use std::time::{Duration, Instant};

use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Matrix size for single-core cache-bound modes (fits in any L2 ≥ 256 KB).
pub const N_SINGLE: usize = 128;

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

/// Run a single N×N f32 matrix multiply on a rayon thread-pool of `num_threads`
/// threads and return the wall-clock duration of the `.dot()` call.
pub fn bench_cpu(n: usize, seed: u64, num_threads: usize) -> Duration {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("failed to build rayon thread pool");

    let a = seeded_matrix(n, seed);
    let b = seeded_matrix(n, seed.wrapping_add(1));

    pool.install(|| {
        let start = Instant::now();
        let _c = a.dot(&b);
        start.elapsed()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_matmul_takes_nonzero_time() {
        let d = bench_cpu(32, 42, 1);
        assert!(d.as_nanos() > 0, "expected nonzero duration");
    }
}
