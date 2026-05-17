pub mod gpu;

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
