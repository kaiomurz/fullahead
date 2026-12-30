use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::matrix::common::{CpuKernel, N_CPU};
use crate::measure::{Measured, Metric, measure};

/// Number of timed samples collected per CPU test.
const SAMPLES: usize = 3;

/// Fixed seed for the per-worker matrices. Contents do not affect GEMM timing,
/// so a fixed seed keeps this runner independent of the CLI seed.
const CPU_SEED: u64 = 42;

/// Run one sustained CPU test with `threads` workers and return GFLOPS
/// statistics.
///
/// After one untimed warmup, every worker drives its own independent N×N kernel
/// until `seconds` elapse, with no per-round barrier between workers. `seconds`
/// is the per-sample budget. `update` receives short stage labels so the caller
/// can refresh a progress spinner. Returns three samples with their min, median
/// and max.
pub fn run(threads: usize, seconds: f64, update: impl Fn(&str)) -> Measured {
    assert!(threads > 0, "cpu::run requires at least one worker");

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("failed to build rayon thread pool");

    let mut kernels: Vec<CpuKernel> = (0..threads)
        .map(|i| CpuKernel::new(N_CPU, CPU_SEED.wrapping_add(i as u64 * 2)))
        .collect();

    // Warm up data and caches once, outside every timed sample.
    pool.install(|| kernels.par_iter_mut().for_each(|kernel| kernel.multiply()));

    let mut sample_index = 0usize;
    measure(
        Metric::Gflops,
        SAMPLES,
        || {},
        || {
            update(&format!("sample {}/{}…", sample_index + 1, SAMPLES));
            sample_index += 1;

            let start = Instant::now();
            let deadline = start + Duration::from_secs_f64(seconds);
            let multiplies = run_until(&pool, &mut kernels, deadline);
            let elapsed = start.elapsed().as_secs_f64();
            gflops(multiplies, elapsed)
        },
    )
}

/// Keep every worker multiplying its own kernel until `deadline`, then return
/// the total number of completed N×N multiplies across all workers.
fn run_until(pool: &rayon::ThreadPool, kernels: &mut [CpuKernel], deadline: Instant) -> u64 {
    let completed = AtomicU64::new(0);
    pool.install(|| {
        kernels.par_iter_mut().for_each(|kernel| {
            let mut local = 0u64;
            while Instant::now() < deadline {
                kernel.multiply();
                local += 1;
            }
            completed.fetch_add(local, Ordering::Relaxed);
        })
    });
    completed.load(Ordering::Relaxed)
}

/// Throughput in GFLOPS for `multiplies` N×N multiplies completed in `elapsed`
/// seconds.
fn gflops(multiplies: u64, elapsed: f64) -> f64 {
    multiplies as f64 * 2.0 * (N_CPU as f64).powi(3) / elapsed / 1e9
}
