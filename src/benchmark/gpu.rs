use std::time::Duration;

use crate::benchmark::BenchResult;
use crate::hardware::HardwareInfo;
use crate::matrix::common::{N_MULTI, seeded_matrix, target_size_for_ram};
use crate::matrix::gpu::{GpuContext, gpu_matmul, gpu_matmul_streaming};

/// Tile height used for out-of-core GPU streaming (RAM-stress mode).
const STREAM_TILE_ROWS: usize = 64;

/// Run the GPU benchmark.
///
/// - Normal mode   : single `gpu_matmul` call with N = `N_MULTI`.
/// - RAM-stress mode: `gpu_matmul_streaming` with N ≈ 80% of available RAM,
///                   tiles of `STREAM_TILE_ROWS` rows, using a dedicated rayon pool.
pub fn run(
    gpu_ctx: &GpuContext,
    hw: &HardwareInfo,
    ram_stress: bool,
    seed: u64,
    update: impl Fn(&str),
) -> BenchResult {
    if ram_stress {
        let n = target_size_for_ram(hw.available_ram);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(hw.logical_cores)
            .build()
            .expect("failed to build rayon pool for GPU streaming");
        let duration = gpu_matmul_streaming(
            gpu_ctx,
            n,
            STREAM_TILE_ROWS,
            &pool,
            seed,
            Duration::from_secs(10),
            |stage| update(&format!("gpu (RAM stress) — {stage}")),
        );
        BenchResult::from_duration("gpu (RAM stress)", n, duration)
    } else {
        let n = N_MULTI;
        let a = seeded_matrix(n, seed);
        let b = seeded_matrix(n, seed.wrapping_add(1));
        update("gpu — uploading matrices…");
        let duration = gpu_matmul(gpu_ctx, &a, &b);
        BenchResult::from_duration("gpu", n, duration)
    }
}
