use crate::benchmark::BenchResult;
use crate::hardware::HardwareInfo;
use crate::matrix::common::{N_SINGLE, bench_cpu, target_size_for_ram};

/// Run the single-core CPU benchmark.
///
/// - Normal mode   : N = `N_SINGLE` (128) — fits comfortably in L2 cache.
/// - RAM-stress mode: N chosen so 3 × N² × 4 bytes ≈ 80% of available RAM.
pub fn run(hw: &HardwareInfo, ram_stress: bool, seed: u64) -> BenchResult {
    let n = if ram_stress {
        target_size_for_ram(hw.available_ram)
    } else {
        N_SINGLE
    };

    let duration = bench_cpu(n, seed, 1);
    let label = if ram_stress {
        "single-core (RAM stress)"
    } else {
        "single-core"
    };
    BenchResult::from_duration(label, n, duration)
}
