use std::time::Duration;

use crate::benchmark::BenchResult;
use crate::hardware::HardwareInfo;
use crate::matrix::common::{N_MULTI, seeded_matrix, target_size_for_ram};
use crate::matrix::gpu::{GpuContext, gpu_matmul, gpu_matmul_streaming};

/// Square tile side used for GPU streaming (RAM-stress mode).
/// Each dispatch transfers 2 × TILE × N × 4 bytes (~5.6 MB at TILE=64, N=23 000).
const STREAM_TILE_SIZE: usize = 64;

/// Run the GPU benchmark.
///
/// - Normal mode   : single `gpu_matmul` call with N = `N_MULTI`.
/// - RAM-stress mode: `gpu_matmul_streaming` tiles both A and B so no single
///                   upload exceeds a few MB, avoiding a multi-GiB PCIe stall.
pub fn run(
    gpu_ctx: &GpuContext,
    hw: &HardwareInfo,
    ram_stress: bool,
    seed: u64,
    update: impl Fn(&str),
) -> BenchResult {
    if ram_stress {
        let n = target_size_for_ram(hw.available_ram);
        let (elapsed, gflops) = gpu_matmul_streaming(
            gpu_ctx,
            n,
            STREAM_TILE_SIZE,
            seed,
            Duration::from_secs(10),
            |stage| update(&format!("gpu (RAM stress) — {stage}")),
        );
        BenchResult::new("gpu (RAM stress)", n, elapsed, gflops)
    } else {
        let n = N_MULTI;
        let a = seeded_matrix(n, seed);
        let b = seeded_matrix(n, seed.wrapping_add(1));
        update("gpu — uploading matrices…");
        let duration = gpu_matmul(gpu_ctx, &a, &b);
        BenchResult::from_duration("gpu", n, duration)
    }
}
