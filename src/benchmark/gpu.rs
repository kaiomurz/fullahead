use crate::matrix::gpu::GpuContext;
use crate::measure::Measured;

/// Per-sample budget for the sustained GPU tests.
const SAMPLE_SECONDS: f64 = 10.0;

/// Largest difference between the GPU and CPU matmul accepted as correct.
const VERIFY_TOLERANCE: f32 = 1e-2;

/// Matrix order used for the GPU-vs-CPU correctness check.
const VERIFY_N: usize = 64;

/// Run the GPU suite against an acquired context.
///
/// Verifies the matmul kernel against the CPU reference before any timing and
/// panics with the measured difference when it exceeds [`VERIFY_TOLERANCE`],
/// because a wrong number is worse than no number. `seed` selects the seeded
/// inputs and `update` receives short stage labels so the caller can refresh a
/// progress spinner. Returns the compute measurement followed by the bandwidth
/// measurement.
pub fn run(ctx: &GpuContext, seed: u64, update: impl Fn(&str)) -> (Measured, Measured) {
    update("verifying matmul…");
    let difference = ctx.verify_gemm(VERIFY_N, seed);
    assert!(
        difference <= VERIFY_TOLERANCE,
        "GPU matmul verification failed at N={VERIFY_N}: largest difference {difference}"
    );

    let n = ctx.gpu_n();
    let compute = ctx.gemm(n, seed, SAMPLE_SECONDS, |stage| {
        update(&format!("compute — {stage}"))
    });
    let bandwidth = ctx.bandwidth(SAMPLE_SECONDS, |stage| {
        update(&format!("bandwidth — {stage}"))
    });

    (compute, bandwidth)
}
