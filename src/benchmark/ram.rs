use std::time::Instant;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rayon::prelude::*;

use crate::measure::{Measured, Metric, measure, repeat_until};

/// Nominal working-set size per array. Fixed so runs are comparable.
pub const RAM_TARGET_BYTES: u64 = 1 << 30;

/// Smallest working set that still measures DRAM rather than cache.
pub const RAM_MIN_BYTES: u64 = 256 << 20;

/// Dependent accesses per latency sample.
pub const LATENCY_HOPS: u64 = 50_000_000;

/// Number of timed samples collected per RAM test.
const SAMPLES: usize = 3;

/// Elements processed per parallel chunk in the bandwidth kernels.
const CHUNK_ELEMENTS: usize = 64 * 1024;

/// Bytes in one cache-line slot of the latency chase.
const SLOT_BYTES: usize = 64;

/// `u32` words per latency slot; the chase index lives at the start of each.
const SLOT_WORDS: usize = SLOT_BYTES / std::mem::size_of::<u32>();

/// Cache-resident working set for the latency test.
const CACHE_RESIDENT_BYTES: usize = 512 * 1024;

/// Dependent accesses used once as the latency warmup.
const LATENCY_WARMUP_HOPS: u64 = 1_000_000;

/// Untimed warmup budget per bandwidth kernel, long enough to settle clocks
/// before the first sample.
const BANDWIDTH_WARMUP_SECONDS: f64 = 3.0;

/// Seed for the latency permutation, so every run walks the same cycle.
const CHASE_SEED: u64 = 42;

/// Results of one RAM suite run.
pub struct RamResults {
    /// Size of each bandwidth array in bytes.
    pub buffer_bytes: usize,
    /// Streaming read bandwidth.
    pub read: Measured,
    /// Triad bandwidth.
    pub triad: Measured,
    /// DRAM latency per dependent access.
    pub latency_dram: Measured,
    /// Cache-resident latency per dependent access.
    pub latency_cache: Measured,
}

/// Working-set size in bytes, or None when available memory is too small to
/// test without risking swap.
///
/// `available` is the currently available RAM in bytes. Leaves roughly half of
/// it free because the triad touches three arrays. Returns
/// `min(RAM_TARGET_BYTES, available / 6)` rounded down to a 4096-byte multiple,
/// or None when `available / 6` is below `RAM_MIN_BYTES`.
pub fn buffer_bytes(available: u64) -> Option<usize> {
    const GRANULARITY: u64 = 4096;

    if available / 6 < RAM_MIN_BYTES {
        return None;
    }

    let bytes = RAM_TARGET_BYTES.min(available / 6);
    Some(((bytes / GRANULARITY) * GRANULARITY) as usize)
}

/// Run the RAM bandwidth and latency suite.
///
/// `available` is the currently available RAM in bytes and `seconds` is the
/// per-sample budget for the bandwidth tests. `update` receives short stage
/// labels so the caller can refresh a progress spinner. Returns None when
/// [`buffer_bytes`] reports that the machine cannot host the workload safely.
pub fn run(available: u64, seconds: f64, update: impl Fn(&str)) -> Option<RamResults> {
    let buffer_bytes = buffer_bytes(available)?;
    let elements = buffer_bytes / std::mem::size_of::<f32>();

    let (read, triad) = bandwidth(buffer_bytes, elements, seconds, &update);
    let (latency_dram, latency_cache) = latency(buffer_bytes, &update);

    Some(RamResults {
        buffer_bytes,
        read,
        triad,
        latency_dram,
        latency_cache,
    })
}

/// Measure streaming-read and triad bandwidth over three arrays of
/// `buffer_bytes` bytes.
///
/// `elements` is the length of each array in `f32` words and `seconds` is the
/// per-sample budget. Returns the read and triad statistics in GB/s.
fn bandwidth(
    buffer_bytes: usize,
    elements: usize,
    seconds: f64,
    update: &impl Fn(&str),
) -> (Measured, Measured) {
    let mut a = vec![0f32; elements];
    let mut b = vec![0f32; elements];
    let mut c = vec![0f32; elements];

    update("filling buffers…");
    fill_pattern(&mut a, 1);
    fill_pattern(&mut b, 2);
    fill_pattern(&mut c, 3);

    // Warm up both kernels before the first timed sample.
    let start = Instant::now();
    repeat_until(start, BANDWIDTH_WARMUP_SECONDS, || {
        std::hint::black_box(read_pass(&a));
    });
    let start = Instant::now();
    repeat_until(start, BANDWIDTH_WARMUP_SECONDS, || {
        triad_pass(&mut a, &b, &c);
    });

    let read = measure(
        Metric::Gbs,
        SAMPLES,
        || {},
        || {
            update("read sample…");
            let start = Instant::now();
            let passes = repeat_until(start, seconds, || {
                std::hint::black_box(read_pass(&a));
            });
            let elapsed = start.elapsed().as_secs_f64();
            gbs(passes, buffer_bytes, elapsed)
        },
    );

    let triad = measure(
        Metric::Gbs,
        SAMPLES,
        || {},
        || {
            update("triad sample…");
            let start = Instant::now();
            let passes = repeat_until(start, seconds, || {
                triad_pass(&mut a, &b, &c);
            });
            let elapsed = start.elapsed().as_secs_f64();
            gbs(passes, buffer_bytes * 3, elapsed)
        },
    );

    (read, triad)
}

/// Measure cache-resident and DRAM latency with a single dependent pointer
/// chase.
///
/// `buffer_bytes` is the DRAM working-set size per array. Returns the DRAM
/// statistics followed by the cache-resident statistics, both in nanoseconds
/// per dependent access.
fn latency(buffer_bytes: usize, update: &impl Fn(&str)) -> (Measured, Measured) {
    update("building latency chase…");
    let cache_lines = CACHE_RESIDENT_BYTES / SLOT_BYTES;
    let cache_data = padded_chase(&build_chase(cache_lines));
    let dram_lines = buffer_bytes / SLOT_BYTES;
    let dram_data = padded_chase(&build_chase(dram_lines));

    walk_ns(&cache_data, LATENCY_WARMUP_HOPS);
    let latency_cache = measure(
        Metric::Nanoseconds,
        SAMPLES,
        || {},
        || {
            update("cache latency sample…");
            walk_ns(&cache_data, LATENCY_HOPS)
        },
    );

    walk_ns(&dram_data, LATENCY_WARMUP_HOPS);
    let latency_dram = measure(
        Metric::Nanoseconds,
        SAMPLES,
        || {},
        || {
            update("DRAM latency sample…");
            walk_ns(&dram_data, LATENCY_HOPS)
        },
    );

    (latency_dram, latency_cache)
}

/// Streaming read of `data`, summed into `f64` and consumed through
/// `black_box` so the compiler cannot delete the loop.
///
/// Eight independent accumulators break the serial add dependency, so the
/// kernel is limited by memory rather than by `f64` add latency.
fn read_pass(data: &[f32]) -> f64 {
    let sum = data
        .par_chunks(CHUNK_ELEMENTS)
        .map(|chunk| {
            let mut acc = [0.0f64; 8];
            let mut groups = chunk.chunks_exact(acc.len());
            for group in &mut groups {
                for (lane, &value) in acc.iter_mut().zip(group) {
                    *lane += value as f64;
                }
            }
            let tail: f64 = groups.remainder().iter().map(|&value| value as f64).sum();
            acc.iter().sum::<f64>() + tail
        })
        .reduce(|| 0.0, |left, right| left + right);
    std::hint::black_box(sum)
}

/// Triad pass `a = b + 3.0 * c` over equal-length slices, consumed through
/// `black_box` so the compiler cannot delete the writes.
fn triad_pass(a: &mut [f32], b: &[f32], c: &[f32]) {
    a.par_chunks_mut(CHUNK_ELEMENTS)
        .zip(b.par_chunks(CHUNK_ELEMENTS))
        .zip(c.par_chunks(CHUNK_ELEMENTS))
        .for_each(|((a_chunk, b_chunk), c_chunk)| {
            for ((out, &x), &y) in a_chunk.iter_mut().zip(b_chunk).zip(c_chunk) {
                *out = x + 3.0 * y;
            }
        });
    std::hint::black_box(a);
}

/// Bytes per second for `passes` passes, expressed as GB/s.
fn gbs(passes: u64, bytes_per_pass: usize, elapsed: f64) -> f64 {
    passes as f64 * bytes_per_pass as f64 / elapsed / 1e9
}

/// Build a single-cycle pointer chase over `lines` cache-line slots.
///
/// Shuffles `0..lines`, links each entry to the next and closes the loop, so
/// every access depends on the previous one and no prefetcher can help.
fn build_chase(lines: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..lines as u32).collect();
    let mut rng = StdRng::seed_from_u64(CHASE_SEED);
    order.shuffle(&mut rng);

    let mut chase = vec![0u32; lines];
    for i in 0..lines {
        chase[order[i] as usize] = order[(i + 1) % lines];
    }
    chase
}

/// Expand a logical chase into one `u32` per cache-line slot, leaving the rest
/// of each 64-byte slot unused so every hop touches a fresh cache line.
fn padded_chase(chase: &[u32]) -> Vec<u32> {
    let mut data = vec![0u32; chase.len() * SLOT_WORDS];
    for (slot, &next) in chase.iter().enumerate() {
        data[slot * SLOT_WORDS] = next;
    }
    data
}

/// Walk `hops` dependent accesses through `data` and return nanoseconds per
/// access. `data` is padded, so the chase index sits at the start of each slot.
fn walk_ns(data: &[u32], hops: u64) -> f64 {
    let mut index = 0usize;
    let start = Instant::now();
    for _ in 0..hops {
        index = data[index * SLOT_WORDS] as usize;
    }
    let elapsed = start.elapsed();
    std::hint::black_box(index);
    elapsed.as_nanos() as f64 / hops as f64
}

/// Fill `data` with seeded non-zero values, committing every page before any
/// timing so page faults are not charged to the bandwidth result.
fn fill_pattern(data: &mut [f32], seed: u64) {
    let scale = 1.0 / (1u64 << 24) as f32;
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    for value in data.iter_mut() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = (state >> 40) as f32 * scale;
        *value = 1.0 + unit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_bytes_rejects_too_little_memory() {
        assert_eq!(buffer_bytes(RAM_MIN_BYTES * 6 - 1), None);
    }

    #[test]
    fn buffer_bytes_uses_minimum_when_only_just_enough() {
        assert_eq!(
            buffer_bytes(RAM_MIN_BYTES * 6),
            Some(RAM_MIN_BYTES as usize)
        );
    }

    #[test]
    fn buffer_bytes_is_capped_at_target() {
        assert_eq!(buffer_bytes(24 << 30), Some(RAM_TARGET_BYTES as usize));
    }

    #[test]
    fn buffer_bytes_rounds_down_to_page_multiple() {
        let available = 6 * ((300 << 20) + 1000);
        assert_eq!(buffer_bytes(available), Some(300 << 20));
    }

    #[test]
    fn build_chase_forms_a_single_cycle_over_every_slot() {
        let lines = 1000;
        let chase = build_chase(lines);
        assert_eq!(chase.len(), lines);

        let mut seen = vec![false; lines];
        let mut index = 0usize;
        for _ in 0..lines {
            assert!(!seen[index], "slot {index} visited twice");
            seen[index] = true;
            index = chase[index] as usize;
        }

        assert_eq!(index, 0, "cycle did not close");
        assert!(seen.iter().all(|&visited| visited));
    }
}
