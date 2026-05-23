use std::time::Duration;

use crate::benchmark::BenchResult;
use crate::hardware::HardwareInfo;
use crate::matrix::common::{N_MULTI, bench_cpu, bench_cpu_timed, target_size_for_ram};

const STRESS_BUDGET: Duration = Duration::from_secs(10);

/// Run the multi-core CPU benchmark using all logical cores.
///
/// - Normal mode   : N = `N_MULTI` (512).
/// - RAM-stress mode: N chosen so 3 × N² × 4 bytes ≈ 80% of available RAM;
///                   runs for `STRESS_BUDGET` seconds then extrapolates.
///
/// `update` receives short stage labels ("allocating…", "benchmarking…") so
/// the caller can update a progress spinner.
pub fn run(hw: &HardwareInfo, ram_stress: bool, seed: u64, update: impl Fn(&str)) -> BenchResult {
    let n = if ram_stress {
        target_size_for_ram(hw.available_ram)
    } else {
        N_MULTI
    };

    let label = if ram_stress {
        "multi-core (RAM stress)"
    } else {
        "multi-core"
    };
    if ram_stress {
        let (elapsed, gflops) = bench_cpu_timed(n, hw.logical_cores, STRESS_BUDGET, |stage| {
            update(&format!("multi-core (RAM stress) — {stage}"))
        });
        BenchResult::new(label, n, elapsed, gflops)
    } else {
        BenchResult::from_duration(label, n, bench_cpu(n, seed, hw.logical_cores))
    }
}
