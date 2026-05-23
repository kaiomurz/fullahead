use std::time::Duration;

pub mod gpu;
pub mod multi_core;
pub mod single_core;

/// Result from a single benchmark mode.
pub struct BenchResult {
    pub mode: &'static str,
    pub matrix_n: usize,
    pub duration: Duration,
    pub gflops: f64,
}

impl BenchResult {
    /// Compute GFLOPS for a standard N×N matmul: 2N³ floating-point operations.
    pub fn from_duration(mode: &'static str, n: usize, duration: Duration) -> Self {
        let ops = 2.0 * (n as f64).powi(3);
        let secs = duration.as_secs_f64();
        let gflops = if secs > 0.0 { ops / secs / 1e9 } else { 0.0 };
        Self { mode, matrix_n: n, duration, gflops }
    }

    /// Build a result with a pre-computed GFLOPS value (used for timed/partial runs
    /// where GFLOPS is derived from actual rows/tiles done, not from `duration`).
    pub fn new(mode: &'static str, n: usize, duration: Duration, gflops: f64) -> Self {
        Self { mode, matrix_n: n, duration, gflops }
    }
}

impl std::fmt::Display for BenchResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "  {:<26}  {:<8}  {:>10.3} s  {:>7.3} GFLOPS",
            self.mode,
            format!("N={}", self.matrix_n),
            self.duration.as_secs_f64(),
            self.gflops,
        )
    }
}
