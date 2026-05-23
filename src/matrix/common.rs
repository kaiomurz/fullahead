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

/// Like `bench_cpu` but runs for `budget` seconds then extrapolates to the full N×N cost.
///
/// Both A and B are fully allocated so the real RAM footprint is present.
/// Rows are computed one at a time; each row reads all of B, maintaining genuine
/// RAM pressure.  A CHUNK of 1 row ensures the budget check fires after every
/// row, so the actual wall time never overshoots by more than one row's worth.
/// After the budget expires the elapsed time is scaled by `N / rows_done`, so
/// `BenchResult::from_duration` reports the correct throughput as if the full
/// multiply had been timed.
///
/// `update` is called with short stage labels ("allocating…", "benchmarking…")
/// to allow the caller to update a progress spinner.
pub fn bench_cpu_timed(
    n: usize,
    num_threads: usize,
    budget: Duration,
    update: impl Fn(&str),
) -> (Duration, f64) {
    update("allocating…");
    // Zero-fill: pages are committed by the OS lazily and faulted in on first
    // access during the multiply, producing real RAM-bandwidth pressure.
    let a = Array2::<f32>::zeros((n, n));
    let b = Array2::<f32>::zeros((n, n));

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("failed to build rayon thread pool");

    // Set the stage message before entering the pool so `update` is not
    // captured by the closure (avoiding a Send requirement on the callback).
    update("benchmarking…");
    pool.install(|| {
        let start = Instant::now();
        let mut rows_done = 0usize;

        while rows_done < n {
            // Each single-row slice reads all of B → real RAM-bandwidth pressure.
            let a_row = a.slice(ndarray::s![rows_done..rows_done + 1, ..]);
            let _c_row = a_row.dot(&b);
            rows_done += 1;
            if start.elapsed() >= budget {
                break;
            }
        }

        let elapsed = start.elapsed();
        // GFLOPS from actual measured work: 2 × rows_done × N² FLOPs / elapsed.
        // This is the true observed throughput — no extrapolation needed.
        let gflops = 2.0 * rows_done as f64 * (n as f64).powi(2) / elapsed.as_secs_f64() / 1e9;
        (elapsed, gflops)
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
