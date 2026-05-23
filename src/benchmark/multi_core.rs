use crate::benchmark::BenchResult;
use crate::hardware::HardwareInfo;
use crate::matrix::common::{N_MULTI, bench_cpu, target_size_for_ram};

/// Run the multi-core CPU benchmark using all logical cores.
///
/// - Normal mode   : N = `N_MULTI` (512).
/// - RAM-stress mode: N chosen so 3 × N² × 4 bytes ≈ 80% of available RAM.
pub fn run(hw: &HardwareInfo, ram_stress: bool, seed: u64) -> BenchResult {
    let n = if ram_stress {
        target_size_for_ram(hw.available_ram)
    } else {
        N_MULTI
    };

    let duration = bench_cpu(n, seed, hw.logical_cores);
    let label = if ram_stress {
        "multi-core (RAM stress)"
    } else {
        "multi-core"
    };
    BenchResult::from_duration(label, n, duration)
}
