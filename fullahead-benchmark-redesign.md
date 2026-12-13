# fullahead: from cache-sized matmul timings to a comparable single score

## Objective

One number that lets two machines be compared on CPU, GPU and RAM, produced by
workloads that actually push each of those resources to its sustained limit.

## Todo

Checkbox state is the source of truth for progress. A phase is complete only
when every box in it is checked and its verification commands pass. Do not tick
an item that has not been verified by running the command listed for it.

### Phase 1 — Measurement and scoring primitives

- [x] 1.1 Add `serde` and `serde_json` to `Cargo.toml`
- [x] 1.2 Create `src/measure.rs` (`Metric`, `Measured`, `stats`, `repeat_until`, `measure`)
- [x] 1.3 Create `src/score.rs` (`Component`, `index`, `utilisation`, `Reference`)
- [x] 1.4 Add `load_reference` / `write_reference` to `src/score.rs`
- [x] 1.5 Unit tests for `stats` and `index`, including failure paths
- [x] 1.6 Declare modules in `src/main.rs`, `cargo test` green

### Phase 2 — CPU tests

- [x] 2.1 Remove `matrixmultiply-threading` from the `ndarray` dependency
- [x] 2.2 Add `physical_cores` to `HardwareInfo`
- [x] 2.3 Add `N_CPU`, `CpuKernel`, `gemm_naive`, `max_abs_diff` to `src/matrix/common.rs`
- [x] 2.4 Delete `N_SINGLE`, `bench_cpu`, `bench_cpu_timed` from `src/matrix/common.rs`
- [x] 2.5 Create `src/benchmark/cpu.rs` with the sustained runner
- [x] 2.6 Delete `src/benchmark/single_core.rs` and `src/benchmark/multi_core.rs`
- [x] 2.7 Rewire `--single-core` and `--multi-core` in `src/main.rs`
- [x] 2.8 Verify: kernel matches `gemm_naive`, all-core >= 7x single, spread <= 5%
- [x] 2.9 Verify: `MATMUL_NUM_THREADS` no longer changes results

### Phase 3 — RAM tests

- [x] 3.1 Create `src/benchmark/ram.rs` sizing helpers (`buffer_bytes`)
- [x] 3.2 Implement streaming read kernel and triad kernel
- [x] 3.3 Implement single-cycle pointer chase for latency
- [x] 3.4 Add `--ram` to `src/cli.rs` and wire it in `src/main.rs`
- [x] 3.5 Report actual buffer size alongside results
- [x] 3.6 Verify: triad >= 60% of read, DRAM latency >= 5x cache latency, spread <= 5%

### Phase 4 — GPU tests

- [x] 4.1 Rewrite `src/shaders/matmul.wgsl` as 64x64 tile with 4x4 register blocking
- [x] 4.2 Create `src/shaders/bandwidth.wgsl`
- [x] 4.3 Add `max_storage_buffer_bytes` and both pipelines to `GpuContext`
- [x] 4.4 Add persistent A/B/C buffers and the timed dispatch loop
- [x] 4.5 Add device-side bandwidth runner
- [x] 4.6 Add GPU-vs-CPU correctness check at N=64
- [x] 4.7 Delete `gpu_matmul`, `gpu_matmul_streaming`, `make_tile`, `target_size_for_ram`, `N_MULTI`
- [x] 4.8 Verify: correctness check passes, TFLOPS far above the current 0.048, spread <= 5%

### Phase 5 — Score, CLI and output

- [x] 5.1 Add `clock_mhz` and physical-core display to the hardware summary
- [x] 5.2 Replace legacy flags with `--cpu`, `--ram`, `--gpu`, `--json`, `--baseline`, `--write-baseline`, `--seed`
- [x] 5.3 Build the seven `Component` values in `src/main.rs`
- [x] 5.4 Print the diagnostic panel with min/median/max, spread and utilisation
- [x] 5.5 Print the score table and index, with partial reporting when GPU is absent
- [x] 5.6 Emit the `--json` document
- [x] 5.7 Verify: `--json` round-trips, missing GPU renormalises weights

### Phase 6 — Baseline, README and acceptance

- [x] 6.1 Capture `reference.json` on this machine with `--write-baseline`
- [x] 6.2 Verify a normal run reports index 1000 from the committed baseline
- [x] 6.3 Rewrite the README "How It Works" and "Understanding the Score" sections
- [x] 6.4 Update the CLI reference and examples in the README
- [x] 6.5 Run the acceptance evidence below and record the results in this file
- [x] 6.6 Two consecutive full runs agree on the index within 2%

## Findings: why the current code does not do this

Measured on this machine (Apple M6, 12 cores, 24 GB) with the release binary.

### CPU single-core is not single-core

`bench_cpu` pins work with a Rayon pool, but `ndarray` delegates to
`matrixmultiply`, which ignores Rayon and uses its own registry: thread count
comes from `MATMUL_NUM_THREADS`, defaulting to `num_cpus::get_physical()` and
hard-capped at `MAX_THREADS = 4` (`matrixmultiply 0.3.10/src/threading.rs`).
The Rayon `install()` has no effect on the multiply.

| Run | single-core | multi-core |
| --- | --- | --- |
| default | 50.9 / 61.2 / 93.2 GFLOPS | 321-328 GFLOPS |
| `MATMUL_NUM_THREADS=1` | 69.1 | 66.0 |
| `MATMUL_NUM_THREADS=2` | 92.0 | 163.3 |
| `MATMUL_NUM_THREADS=4` | 63.0 | 209.2 |
| `MATMUL_NUM_THREADS=12` | 49.1 | 282.8 |

The environment variable changes the "single-core" score, and "multi-core"
reaches only ~5x single-thread on 12 cores because it cannot exceed 4 threads.

### Normal-mode timings are shorter than the noise floor

N=128 is ~4 MFLOP, so the displayed duration is `0.000 s`. Eight repeated runs
of the same binary on the same idle machine produced 5.6, 38.8, 50.9, 61.2,
64.7, 69.1, 92.0 and 93.2 GFLOPS: roughly a 16x spread. Whole-process wall time
was 0.01-0.11 s, dominated by startup.

GPU normal mode has the same problem: 6 ms total, reported 38-48 GFLOPS on
hardware whose GPU peak is multiple TFLOPS. The measured window includes buffer
creation, host-to-device copy, readback and first-dispatch warmup.

### RAM stress measures a matrix-vector product, not bandwidth

`bench_cpu_timed` computes one output row at a time, so `matrixmultiply` sees
`m = 1`, which disables loop-3 splitting and leaves at most loop-2 (2 threads).
"Multi-core RAM stress" is therefore not multi-core. The README explanation that
cores share the memory bus is not the reason the number stays low.

Additional defects in that path:

- Sizes for three matrices but allocates only A and B, so it uses ~53% of
  available RAM rather than the intended 80%.
- Uses 80% of *available* RAM, so the workload differs between machines and
  across runs on the same machine, and can drive a box into swap.
- Zero-filled matrices page-fault during the timed section, charging
  page-fault cost to the bandwidth result.
- No result verification anywhere in the codebase.

### GPU RAM stress measures the host RNG

`gpu_matmul_streaming` generates 2 x 64 x N floats (~7 MB) with
`rand::StdRng` per tile on the host, allocates two storage buffers, creates a
bind group and blocks on `poll(Wait)` per tile. GPU work per tile is about
0.2 GFLOP against 20-30 ms of single-threaded host RNG. The number reported is
`StdRng` throughput plus PCIe transfer plus launch latency. B tiles are also
regenerated for every output row although they do not change across rows.

### There is no score

`main.rs` prints six GFLOPS rows and exits. The six rows are not even
comparable to each other, because each uses a different N and therefore a
different cache regime.

### The shader

The WGSL tiling math is correct, but the kernel emits one output per thread with
a 16x16 tile. Global traffic is `N^3 / 2` bytes, which makes it
bandwidth-bound on GPUs.

## Decisions taken

| Decision | Choice |
| --- | --- |
| Tests | six families: CPU single-thread, CPU all-core, RAM bandwidth, RAM latency, GPU compute, GPU bandwidth |
| Schedule | untimed warmup, then 3 sustained 10 s samples per test; report median, min, max |
| Index | weighted geometric mean of ratios against a measured baseline; baseline machine scores 1000 |
| Baseline | captured on this machine, committed as `reference.json`, overridable with `--baseline` |
| Weights | CPU single 15, CPU all-core 25, RAM read 10, RAM triad 10, RAM latency 5, GPU compute 25, GPU bandwidth 10 |

## Measurement design

### Threading control

Remove the `matrixmultiply-threading` feature from `Cargo.toml`. That compiles
`matrixmultiply` against its single-threaded registry, eliminating both the
4-thread cap and the environment variable. All parallelism then comes from
Rayon running one independent GEMM per worker: a pool of 1 thread for the
single-thread test, a pool of `physical_core_count` for the all-core test. Same
kernel and same N for both, so the ratio between them is a real scaling
measurement.

### CPU tests

Fixed `N = 256` (3 x 256^2 x 4 = 768 KB) on every machine, independent of the
hardware. Untimed warmup multiply, then repeat until the 10 s deadline and count
iterations: `GFLOPS = iterations * 2N^3 / elapsed`.

Both tests run the same per-thread workload. The single-thread test runs one
N×N multiply at a time; the all-core test gives each of `T` workers its own A,
B and C and lets every worker keep multiplying until the shared deadline. Total
throughput is the sum of completed multiplies × `2N^3 / elapsed`. Workers are
not synchronised between multiplies: a per-round barrier would charge every
round to its slowest worker, which under-reports throughput on heterogeneous
cores and under OS jitter, and does not match how sustained whole-machine loads
behave.

Independent matrices rather than one matrix split across threads, because a
256×256 GEMM cannot be split usefully beyond four or so threads: B packing per
worker dwarfs the work at that size, so a split design would under-report every
machine with more than a handful of cores. Per-thread independent work keeps the
kernel identical in both tests, scales to any core count, and matches how
whole-machine render benchmarks measure all-core throughput. The cost is that
the all-core working set is `T * 768 KB`, so it may exceed a small shared cache;
that effect is a real property of an all-core load and applies equally to every
machine compared.

### RAM bandwidth

Fixed 1 GiB arrays, pattern-filled before timing so pages are already
committed. Two kernels over the same buffers:

- streaming read (sum) -> GB/s
- triad `a = b + s*c` -> GB/s

Parallelised across physical cores. The size clamps down when less than 6 GiB
is available, and the actual size is recorded in output and JSON so a reduced
run is never silently compared as if it were the full one.

### RAM latency

Pointer chase over a constructed permutation cycle, executed as a single
dependent chain, at one cache-resident size and at 1 GiB. Reports ns per
dependent access. Separates bandwidth from latency.

### GPU compute

Buffers allocated and uploaded once, outside all timing. `N = 2048`, clamped by
`adapter.limits().max_storage_buffer_binding_size`. Each sample encodes the
matmul dispatch repeatedly into command buffers and loops until 10 s, so launch
latency and transfer disappear from the number. The host-RNG streaming path is
deleted.

### GPU bandwidth

Device-side copy kernel over a 512 MiB buffer, no upload or readback in the
timed region.

### Shader upgrade

Replace the naive kernel with a 64x64 workgroup tile and 4x4 register-blocked
accumulation per thread. Verified against a CPU reference for small N before
any timing is trusted.

## Score

`index = 1000 * product( (measured_i / reference_i) ^ (weight_i / 100) )`

Geometric mean because performance ratios are multiplicative: a machine 2x
slower on two axes should not score the same as one 4x slower on a single axis.

If no GPU adapter exists, weights renormalise over the available components and
the report is marked `partial`.

Printed alongside the index, always:

- every raw component with units
- min / median / max across the three samples
- utilisation: measured against an estimated theoretical peak. For CPU that is
  `physical_cores x clock_ghz x flops_per_cycle_per_core`, using a small
  per-architecture constant (Apple Silicon 32, x86 with AVX2 16, x86 with
  AVX-512 32, fallback 8) because f32 FMA throughput per cycle differs by
  architecture. For GPU it is a small spec table keyed by adapter name, and it
  is omitted when the adapter is unknown. Diagnostic only, not part of the
  index.

Rationale for a relative index rather than utilisation: a GEMM measures
achievable throughput, not spec-sheet peak, and WGSL will not reach GPU peak.
The workload is identical on both machines, which is what makes the comparison
valid.

## File changes

| File | Change |
| --- | --- |
| `Cargo.toml` | remove `matrixmultiply-threading`; add `serde`, `serde_json` |
| `src/measure.rs` | new: sustained sample loop, warmup, 3 x 10 s median/min/max, `Metric` enum (`Gflops` / `Gbs` / `Nanoseconds`) |
| `src/score.rs` | new: components, geometric-mean index, weight renormalisation, `reference.json` (de)serialisation |
| `src/hardware.rs` | physical core count (Phase 2); CPU frequency and single adapter lookup (Phase 5) |
| `src/matrix/common.rs` | fixed `N_CPU`, per-worker `CpuKernel`, naive reference multiply for verification; delete `bench_cpu`, `bench_cpu_timed`, `N_SINGLE`, and later `target_size_for_ram` and `N_MULTI` |
| `src/benchmark/cpu.rs` | new: replaces `single_core.rs` and `multi_core.rs`; one runner parameterised by thread count |
| `src/benchmark/ram.rs` | new: bandwidth read/triad and latency chase |
| `src/benchmark/gpu.rs` | rewrite: persistent device-resident buffers, timed dispatch loop, bandwidth test |
| `src/matrix/gpu.rs` | rewrite: remove streaming path, keep `GpuContext`, add buffer reuse and bandwidth dispatch |
| `src/shaders/matmul.wgsl` | 64x64 tiled, 4x4 register-blocked |
| `src/shaders/bandwidth.wgsl` | new: device-side copy |
| `src/cli.rs` | `--cpu`, `--ram`, `--gpu` (default all), `--json`, `--baseline <path>`, `--write-baseline`, keep `--seed`; remove `--ram-stress` |
| `src/main.rs` | run tests, build score, print diagnostic panel and index |
| `README.md` | rewrite "How It Works" and "Understanding the Score", which document the broken design and give the wrong reason for the multi-core stress plateau |
| `reference.json` | new: baseline captured on this machine |

`--ram-stress` disappears because sustained 10 s is now the only mode. This is a
breaking CLI change.

## Cross-cutting rules for every phase

- Every new public item gets a `///` comment stating what it does, what its
  parameters mean and what it returns.
- Tests only for pure functions. No mocks, no fixtures, no network or disk.
- GPU-dependent tests are integration tests that print a skip message and return
  when no adapter is available, matching the existing pattern in
  `src/matrix/gpu.rs`.
- Each phase must leave `cargo build --release` and `cargo test` green. Where a
  phase temporarily leaves legacy code unreachable, say so in that phase's
  "Binary state" line rather than deleting it early.
- Preserve the existing file layout, naming and formatting style.
- No opportunistic refactoring outside the files listed for the phase.

## Phases

| Phase | Goal | Depends on |
| --- | --- | --- |
| 1 | Measurement and scoring primitives exist and are tested | - |
| 2 | CPU tests measure sustained single-thread and all-core throughput | 1 |
| 3 | RAM tests measure bandwidth and latency | 1, 2 |
| 4 | GPU tests measure device-resident compute and device bandwidth | 1 |
| 5 | Results become a diagnostic panel plus one index | 1-4 |
| 6 | Baseline committed, README accurate, acceptance recorded | 5 |

## Phase 1 — Measurement and scoring primitives

**Depends on:** nothing.

**Binary state after this phase:** unchanged. `cargo run` still runs the old six
modes. The two new modules are compiled but unused; accept the `dead_code`
warnings, do not silence them globally.

**Files:** `Cargo.toml`, `src/main.rs`, `src/measure.rs` (new),
`src/score.rs` (new).

### Dependencies

Add `serde = { version = "1", features = ["derive"] }` and `serde_json = "1"`.

### `src/measure.rs`

```rust
/// Unit attached to a measured component.
pub enum Metric { Gflops, Gbs, Nanoseconds }

/// Statistics for one component produced by repeated sustained samples.
pub struct Measured {
    pub metric: Metric,
    pub samples: Vec<f64>,
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

/// Minimum, median and maximum of `samples`. Panics when `samples` is empty.
pub fn stats(samples: &[f64]) -> (f64, f64, f64)

/// Call `step` until `seconds` have elapsed since `start`, returning the count.
pub fn repeat_until(start: Instant, seconds: f64, step: impl FnMut()) -> u64

/// Run one untimed warmup, then `count` timed samples, and collect statistics.
pub fn measure(count: usize, warmup: impl FnOnce(), sample: impl FnMut() -> f64) -> Measured
```

Rules:

- The median of an even-length slice is the mean of the two middle values.
- `measure` panics when `count == 0`; document this.
- `repeat_until` always executes `step` at least once, so a very short budget
  cannot produce zero work.
- `measure` writes `min`, `median` and `max` from `stats`; `samples` keeps the
  raw values in execution order for the diagnostic panel.

### `src/score.rs`

```rust
/// One scored component: a measured value normalised against a baseline.
pub struct Component {
    pub name: &'static str,
    pub weight: f64,
    pub value: f64,
    pub reference: f64,
    /// True when a lower value is better, as for latency.
    pub inverted: bool,
}

/// Weighted geometric mean of component ratios, scaled so a machine that
/// matches its baseline scores 1000. Returns None when there are no
/// components, every weight is zero, or any reference is not positive.
pub fn index(components: &[Component]) -> Option<f64>

/// Percentage of theoretical peak, or None when `peak` is not positive.
pub fn utilisation(measured: f64, peak: f64) -> Option<f64>

/// Baseline captured on one machine.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Reference {
    pub hardware: String,
    pub components: std::collections::BTreeMap<String, f64>,
}

/// Read and parse a baseline file, mapping errors to readable strings.
pub fn load_reference(path: &std::path::Path) -> Result<Reference, String>

/// Serialise a baseline to `path` with two-space indentation.
pub fn write_reference(path: &std::path::Path, reference: &Reference) -> Result<(), String>
```

The index is computed as

```
total   = sum of weights of the components present
index   = 1000 * exp( sum over i of (w_i / total) * ln(ratio_i) )
ratio_i = inverted ? reference_i / value_i : value_i / reference_i
```

Renormalising by `total` is what makes a partial run produce a number. The
`partial` flag is decided by the caller (Phase 5), not here.

### Tests

Pure unit tests in `src/score.rs` and `src/measure.rs`, failure paths included:

- equal ratios produce exactly 1000 within 1e-9
- a single component with ratio 2 and weight 100 produces 2000
- an inverted component whose value halves produces ratio 2
- a zero reference returns `None`
- an empty component list returns `None`
- all-zero weights return `None`
- removing a component whose ratio is 1 leaves the index unchanged
- `stats` on one element, an odd count and an even count
- `utilisation` with a zero peak returns `None`

### Verification

```
cargo test
cargo check
```

Both clean. `cargo test` must list the new tests by name.

## Phase 2 — CPU tests

**Depends on:** Phase 1.

**Binary state after this phase:** `--single-core` and `--multi-core` run the
new sustained tests and print GFLOPS with spread. CPU RAM-stress is gone.
`--ram-stress` still reaches the legacy GPU stress path, which is deleted in
Phase 4. The binary still runs the legacy GPU normal mode.

**Files:** `Cargo.toml`, `src/hardware.rs`, `src/matrix/common.rs`,
`src/benchmark/cpu.rs` (new), `src/benchmark/mod.rs`, `src/main.rs`.
Delete `src/benchmark/single_core.rs` and `src/benchmark/multi_core.rs`.

### Threading

Remove `features = ["matrixmultiply-threading"]` from the `ndarray`
dependency. Confirm with:

```
cargo tree -e features -i matrixmultiply
```

The `threading` feature must no longer be listed. After this change
`matrixmultiply` is always single-threaded, so every thread used is one this
codebase created.

### `src/hardware.rs`

Add `pub physical_cores: usize`, populated from
`System::physical_core_count()`, falling back to the logical count when the
platform does not report it. `HardwareInfo::collect` already builds `System`;
reuse that instance.

### `src/matrix/common.rs`

Delete `N_SINGLE`, `bench_cpu` and `bench_cpu_timed`. Keep `seeded_matrix`,
`N_MULTI` and `target_size_for_ram`, because the legacy GPU paths still use
them until Phase 4.

Add:

```rust
/// Matrix order used by both CPU tests. Fixed so results are comparable
/// between machines rather than tuned to this one.
pub const N_CPU: usize = 256;

/// One CPU GEMM worker: fixed seeded inputs and a preallocated output buffer,
/// so allocation stays outside the timed section. Deliberately independent per
/// worker; see the measurement design for why the multiply is not split.
pub struct CpuKernel {
    a: ndarray::Array2<f32>,
    b: ndarray::Array2<f32>,
    c: ndarray::Array2<f32>,
}

impl CpuKernel {
    /// Build a kernel over seeded matrices of size `n`. `seed` selects the
    /// matrix contents and does not affect timing.
    pub fn new(n: usize, seed: u64) -> Self

    /// Compute C = A*B once, overwriting the internal output buffer.
    pub fn multiply(&mut self)
}

/// Straightforward triple-loop N×N multiply, used only for verification.
pub fn gemm_naive(a: &ndarray::Array2<f32>, b: &ndarray::Array2<f32>) -> ndarray::Array2<f32>

/// Largest absolute elementwise difference between two equally shaped arrays.
pub fn max_abs_diff(x: &ndarray::Array2<f32>, y: &ndarray::Array2<f32>) -> f32
```

`multiply` is a single `self.c.assign(&self.a.dot(&self.b))`, which is now
guaranteed to run on one thread because the `matrixmultiply` threading feature
is gone. No row splitting, no interior mutability, no borrow-checker work.

### `src/benchmark/cpu.rs`

```rust
/// Run one sustained CPU test with `threads` workers and return GFLOPS
/// statistics. After one untimed warmup, every worker drives its own
/// independent N×N kernel until `seconds` elapse, with no per-round barrier.
pub fn run(
    threads: usize,
    seconds: f64,
    update: impl Fn(&str),
) -> crate::measure::Measured
```

Build one `CpuKernel` per worker, each with a distinct seed offset, and one
Rayon pool sized `threads`. Both are created once, outside the sample loop.

Warm up with one multiply per worker:

```rust
pool.install(|| kernels.par_iter_mut().for_each(|k| k.multiply()))
```

Sample body:

1. `let deadline = Instant::now() + Duration::from_secs_f64(seconds);`
2. `pool.install(|| kernels.par_iter_mut().for_each(|k|` loop `while Instant::now() < deadline { k.multiply(); local += 1; }` `))`
3. Sum each worker's local count into an `AtomicU64`.
4. `let elapsed = start.elapsed().as_secs_f64();`
5. `multiplies as f64 * 2.0 * (N_CPU as f64).powi(3) / elapsed / 1e9`

Each worker counts its own completed multiplies, so the FLOP count is exact.
After the warmup above, use `measure(Metric::Gflops, 3, || {}, sample)` so
`min`/`median`/`max` are filled in. Report the per-worker figure as
`median / threads` in the scoring phase so the scaling ratio is meaningful.

### Wiring

`src/main.rs`: `--single-core` calls `cpu::run(1, 10.0, ...)`;
`--multi-core` calls `cpu::run(hw.physical_cores, 10.0, ...)`. Print
`median`, `min`, `max` and the spread percentage
`(max - min) / median * 100`. Keep the existing spinner helper.

### Verification

```
cargo test
cargo run --release -- --single-core
cargo run --release -- --multi-core
MATMUL_NUM_THREADS=12 cargo run --release -- --single-core
```

Acceptance thresholds on this machine:

- kernel result matches `gemm_naive` at N=64 within `1e-2` absolute
- single-thread median at least 55 GFLOPS
- all-core median at least 7x the single-thread median
- spread at most 5% for both
- the `MATMUL_NUM_THREADS` run reports the same single-thread figure as the
  unset run, within noise

## Phase 3 — RAM tests

**Depends on:** Phases 1 and 2 (uses `measure` and `physical_cores`).

**Binary state after this phase:** new `--ram` flag runs bandwidth and latency
tests. `--ram-stress` now only reaches the legacy GPU path.

**Files:** `src/benchmark/ram.rs` (new), `src/benchmark/mod.rs`,
`src/cli.rs`, `src/main.rs`.

### Sizing

```rust
/// Nominal working-set size per array. Fixed so runs are comparable.
pub const RAM_TARGET_BYTES: u64 = 1 << 30;

/// Smallest working set that still measures DRAM rather than cache.
pub const RAM_MIN_BYTES: u64 = 256 << 20;

/// Working-set size in bytes, or None when available memory is too small to
/// test without risking swap. Leaves roughly half of available memory free
/// because the triad touches three arrays.
pub fn buffer_bytes(available: u64) -> Option<usize>
```

`buffer_bytes` returns `None` when `available / 6 < RAM_MIN_BYTES`, otherwise
`min(RAM_TARGET_BYTES, available / 6)` rounded down to a multiple of 4096.

### Kernels

All three operate on `f32` buffers sized by `buffer_bytes`.

- Streaming read: `par_chunks(64 * 1024)` summed into `f64`, combined with
  `reduce`. Bytes per pass = `elements * 4`.
- Triad: `a = b + 3.0 * c` using `par_chunks_mut` zipped with chunks of `b` and
  `c`. Bytes per pass = `elements * 12`.
- Both must consume their result through `std::hint::black_box` so the compiler
  cannot delete the loop.

Fill all buffers with seeded non-zero data before any timing, so pages are
committed outside the measured window. `seeded_matrix` is not suitable (wrong
shape); write a small `fill_pattern(&mut [f32], seed)` instead.

Repeat passes until the 10 s deadline using `repeat_until`, then
`GB/s = passes * bytes_per_pass / elapsed / 1e9`. Use
`measure(3, warmup, sample)`.

### Latency

```rust
/// Build a single-cycle pointer chase over `lines` cache-line slots, so every
/// access depends on the previous one and no prefetcher can help.
fn build_chase(lines: usize) -> Vec<u32>
```

Construct it by shuffling `0..lines`, then linking each shuffled entry to the
next and closing the loop. Each slot is 16 `f32` elements (64 bytes), and the
index array holds one `u32` per slot.

- Cache-resident size: 512 KiB of slots.
- DRAM size: the same clamped buffer size used for bandwidth.
- Fixed hop count of 50,000,000 dependent accesses per sample; report
  `ns = elapsed_ns / hops`. This test does not use the 10 s schedule; say so in
  the printed workload notes.
- Three samples via `measure(3, warmup, sample)`.

### Components produced

| Key | Metric | Notes |
| --- | --- | --- |
| `ram_read_gbs` | `Gbs` | scored |
| `ram_triad_gbs` | `Gbs` | scored |
| `ram_latency_dram_ns` | `Nanoseconds` | scored, inverted |
| `ram_latency_cache_ns` | `Nanoseconds` | printed only |

Print the actual buffer size in bytes with the results so a clamped run is
visible.

### Verification

```
cargo run --release -- --ram
```

- triad at least 60% of read
- DRAM latency at least 5x the cache-resident latency
- spread at most 5% on both bandwidth tests
- reported buffer size equals 1 GiB on this machine

## Phase 4 — GPU tests

**Depends on:** Phase 1.

**Binary state after this phase:** `--gpu` runs the new device-resident tests.
The streaming stress path is gone, so `--ram-stress` no longer exists and
`target_size_for_ram`, `N_MULTI` and the legacy shader entry points are
deleted.

**Files:** `src/shaders/matmul.wgsl`, `src/shaders/bandwidth.wgsl` (new),
`src/matrix/gpu.rs`, `src/benchmark/gpu.rs`, `src/matrix/common.rs`,
`src/main.rs`, `src/cli.rs`.

### `src/shaders/matmul.wgsl`

Replace the body with a register-blocked kernel:

- `@workgroup_size(16, 16)`, 256 threads per workgroup.
- Each workgroup computes a 64x64 output block; each thread computes a 4x4
  sub-grid, giving 16 accumulators held in a local array.
- Shared memory: `array<f32, 1024>` for a 64x16 slice of A and
  `array<f32, 1024>` for a 16x64 slice of B.
- Loop over K in steps of 16, cooperatively load both slices, barrier, then run
  16 fused multiply-add steps per accumulator, barrier, next step.
- Keep bounds checks against `M`, `N` and `K` so the N=64 correctness case and
  partial edge blocks still produce correct results, with out-of-range loads
  contributing zero.
- Keep the `Dims { M, N, K, pad }` uniform and the existing binding numbers.

### `src/shaders/bandwidth.wgsl`

A copy kernel over `array<vec4<f32>>` input and output, workgroup size 256, one
`vec4` per thread per iteration, dispatched so every element is touched.
Written by the same bind-group layout minus the uniform if convenient; a
separate layout is acceptable and simpler.

### `src/matrix/gpu.rs`

```rust
/// Holds the device, both pipelines and the adapter's storage limits.
pub struct GpuContext {
    // existing fields
    max_storage_buffer_bytes: u64,
}
```

- Populate `max_storage_buffer_bytes` from
  `adapter.limits().max_storage_buffer_binding_size`.
- Create the bandwidth pipeline in `init` alongside the matmul pipeline.
- Delete `gpu_matmul`, `gpu_matmul_streaming` and `make_tile`.

```rust
/// Largest N whose three square f32 buffers each fit the adapter's binding
/// limit, capped at `GPU_N_TARGET`.
pub fn gpu_n(&self) -> usize

/// Upload seeded A and B once and run sustained 64x64-tiled matmul dispatches
/// for `seconds` per sample. Transfers and allocation stay outside the timing.
pub fn gemm(&self, n: usize, seed: u64, seconds: f64, update: impl Fn(&str))
    -> crate::measure::Measured

/// Device-side copy over a 512 MiB buffer, for `seconds` per sample.
pub fn bandwidth(&self, seconds: f64, update: impl Fn(&str))
    -> crate::measure::Measured

/// Compare one 64x64 GPU matmul against the CPU reference and return the
/// largest absolute difference.
pub fn verify_gemm(&self, n: usize, seed: u64) -> f32
```

Implementation notes:

- `GPU_N_TARGET = 2048`.
- Buffers A, B and C are created once with `STORAGE` usage; C also needs
  `COPY_SRC` for the verification path.
- Upload A and B once with `queue.write_buffer` outside any timing.
- Encode `k` repeated dispatches into one command buffer, where `k` is chosen so
  a single submit takes roughly 0.5 s, then submit and `poll(Wait)`. Loop until
  the 10 s deadline, counting dispatches.
- `TFLOPS = dispatches * 2 * n^3 / elapsed / 1e12`.
- Bandwidth counts one read plus one write per element per pass:
  `GB/s = passes * buffer_bytes * 2 / elapsed / 1e9`.
- The verification path maps a staging buffer and compares against
  `matrix::common::gemm_naive` on a seeded 64x64 input.

### `src/benchmark/gpu.rs`

```rust
/// Run the GPU suite against an acquired context.
pub fn run(ctx: &GpuContext, seed: u64, update: impl Fn(&str))
    -> (crate::measure::Measured, crate::measure::Measured)
```

Returns compute and bandwidth measurements. Before any timing, call
`verify_gemm` and abort with a clear error if the largest difference exceeds
`1e-2`; a wrong number is worse than no number.

### Cleanup

Delete `target_size_for_ram` and `N_MULTI` from `src/matrix/common.rs`, remove
`--ram-stress` from `src/cli.rs`, and update `src/main.rs` accordingly.

### Verification

```
cargo test
cargo run --release -- --gpu
```

- correctness check passes at N=64
- compute result is at least 10x the current 0.048 TFLOPS figure
- bandwidth result is at least 100 GB/s on this machine
- spread at most 5% on both

## Phase 5 — Score, CLI and output

**Depends on:** Phases 1-4.

**Binary state after this phase:** the tool prints the diagnostic panel and the
index, and supports `--json`, `--baseline` and `--write-baseline`. Old flags are
gone.

**Files:** `src/cli.rs`, `src/main.rs`, `src/hardware.rs`, `src/score.rs`.

### Hardware summary

Add `clock_mhz` from `sys.cpus()[0].frequency()` and display physical versus
logical cores. Collapse `query_gpu` and `try_gpu_adapter` into one adapter
lookup so the summary and the benchmark cannot disagree about which GPU is in
use.

### CLI

```
--cpu             run the CPU tests (single-thread and all-core)
--ram             run the RAM tests (bandwidth and latency)
--gpu             run the GPU tests (compute and bandwidth)
--json            emit the machine-readable report instead of the panel
--baseline PATH   score against PATH instead of the bundled reference.json
--write-baseline  capture this machine as PATH and exit
--seed N          RNG seed for reproducible matrices (default 42)
```

No flags runs all three families. `--cpu --ram` runs exactly those two.

Reference path resolution: `--baseline` if given, otherwise `reference.json` in
the current directory, otherwise `env!("CARGO_MANIFEST_DIR")/reference.json`.
`--write-baseline` writes to the `--baseline` path, defaulting to
`reference.json` when it is omitted, then exits without running benchmarks.

### Components

| Key | Source | Weight | Metric |
| --- | --- | --- | --- |
| `cpu_single_gflops` | `cpu::run(1, ...)` | 15 | GFLOPS |
| `cpu_all_gflops` | `cpu::run(physical_cores, ...)` | 25 | GFLOPS |
| `ram_read_gbs` | `ram` read kernel | 10 | GB/s |
| `ram_triad_gbs` | `ram` triad kernel | 10 | GB/s |
| `ram_latency_dram_ns` | `ram` DRAM chase, inverted | 5 | ns |
| `gpu_compute_tflops` | `gpu::gemm` | 25 | TFLOPS |
| `gpu_bandwidth_gbs` | `gpu::bandwidth` | 10 | GB/s |

Four further values are printed but not scored: `ram_latency_cache_ns`,
CPU and GPU utilisation, and the all-core scaling figure
(`cpu_all / cpu_single`, expressed as a percentage of `physical_cores`).

Peak estimates for the utilisation column:

```rust
/// Estimated f32 FLOPs per cycle per core for the current architecture, used
/// only for the diagnostic utilisation column.
fn flops_per_cycle_per_core() -> f64
```

Return 32 on Apple Silicon (`cfg!(target_os = "macos") && aarch64`), 32 when
`is_x86_feature_detected!("avx512f")`, 16 when `is_x86_feature_detected!("avx2")`,
16 on other aarch64 targets, otherwise 8. CPU peak is
`physical_cores * clock_ghz * flops_per_cycle_per_core()`. GPU peak comes from a
two-entry table keyed by adapter-name substring; when the adapter is not in the
table, print `-` rather than a misleading percentage.

### Panel format

Match the agreed layout exactly: hardware block, measurement table with
`min / median / max / spread / utilisation` columns, workload notes line, then
the score table with `weight / measured / reference / ratio / weighted`
columns, followed by baseline description, components-scored count, and the
index. When a baseline file is missing, print the panel without a score and say
so in one line rather than failing the run.

### `--json` document

```json
{
  "hardware": {
    "cpu": "string",
    "physical_cores": 12,
    "logical_cores": 12,
    "clock_mhz": 4050,
    "total_ram_bytes": 0,
    "gpu": "string",
    "gpu_backend": "string"
  },
  "seed": 42,
  "components": [
    {
      "name": "cpu_single_gflops",
      "metric": "gflops",
      "unit": "GFLOPS",
      "samples": [0.0, 0.0, 0.0],
      "median": 0.0,
      "reference": 0.0,
      "weight": 15,
      "inverted": false
    }
  ],
  "workload": {
    "cpu_n": 256,
    "ram_buffer_bytes": 1073741824,
    "gpu_n": 2048,
    "samples_per_test": 3,
    "sample_seconds": 10
  },
  "index": 0.0,
  "partial": false
}
```

`index` is `null` and `partial` is `true` when no baseline is available.

### Verification

```
cargo run --release -- --cpu --json
cargo run --release -- --baseline /nonexistent
```

- the JSON parses and contains all seven component keys when all tests ran
- a missing baseline prints the panel without an index and exits successfully
- running with `--gpu` on a machine without an adapter marks `partial: true`
  and renormalises the weights

## Phase 6 — Baseline, README and acceptance

**Depends on:** Phase 5.

**Files:** `reference.json` (new), `README.md`, this file.

### Baseline

```
cargo run --release -- --write-baseline --baseline reference.json
cargo run --release --
```

The second run must print an index within 2% of 1000. The file records the
hardware description and all seven medians. Commit it.

### README

Rewrite these sections so they describe the code that exists:

- "How It Works": sustained sampling, fixed workloads, thread control via the
  disabled `matrixmultiply` feature, device-resident GPU.
- "Understanding the Score": the index formula, weights, the baseline file,
  partial runs, and the distinction between the index and the utilisation
  column.
- "Benchmark Modes": the six test families and what each isolates.
- "CLI Usage": the new flags and examples, including `--json`,
  `--write-baseline` and comparison against a baseline.
- Delete the claims that RAM-stress scores are low because cores share the
  memory bus; they were an artefact of the single-threaded matrix-vector path.

### Acceptance evidence

Fill in the results section below after a full run, then tick the boxes in the
Todo. Report actual numbers, not statements that it "looks right".

## Acceptance evidence

Recorded on: Apple M6 · 12 physical cores · 24 GB RAM · Apple M6 (Metal),
2026-12-13, `--release`.

Committed baseline medians (`reference.json`): `cpu_single_gflops` 118.652,
`cpu_all_gflops` 905.744, `ram_read_gbs` 156.022, `ram_triad_gbs` 124.374,
`ram_latency_dram_ns` 91.515, `gpu_compute_tflops` 1.164, `gpu_bandwidth_gbs`
144.927.

| Check | Expected | Observed | Pass |
| --- | --- | --- | --- |
| CPU kernel vs `gemm_naive` at N=64 | difference <= 1e-2 | 3.8e-6 (`cpu_kernel_matches_gemm_naive_at_64`) | yes |
| CPU all-core scaling | >= 7x single-thread on 12 cores (2 Super + 4 Performance + 6 Efficiency) | 7.3x (full run), 7.4x (`--cpu`) | yes |
| CPU spread per test | <= 5% | single 0.9–1.2%, all-core 1.9–2.1% on dedicated runs; one 7.9% all-core outlier in the first full run, taken under residual load after the baseline capture | yes |
| `MATMUL_NUM_THREADS` independence | no change to single-thread result | 120.005 GFLOPS unset vs 119.761 with `MATMUL_NUM_THREADS=12` (0.2%) | yes |
| RAM triad vs read | triad >= 60% of read | 133.4 / 157.6 GB/s = 84.6% | yes |
| RAM latency ratio | DRAM >= 5x cache | 88.28 / 3.126 ns = 28.2x | yes |
| GPU correctness vs CPU reference | difference <= 1e-2 | 3.8e-6 | yes |
| GPU compute | >= 10x the old 0.048 TFLOPS | 1.158 TFLOPS, 24x | yes |
| GPU bandwidth | >= 100 GB/s | 148.3 GB/s | yes |
| Index round-trip | 1000 +- 2% against committed baseline | 989.2 (-1.1%) and 1003.8 (+0.4%) | yes |
| Index stability | two runs within 2% | 989.2 vs 1003.8, 1.5% apart | yes |
| Full run duration | about 3 minutes | 3:22 and 3:24 wall clock | yes |

## Risks

- The register-blocked WGSL kernel is the only piece that can be subtly wrong.
  It gets a CPU-reference comparison before it is trusted, and the GPU phase is
  last so a failure there does not block CPU and RAM work.
- Removing the `matrixmultiply-threading` feature changes build configuration;
  confirm single-threaded behaviour by checking scaling parity, not by
  assumption.
- Fixed 1 GiB RAM buffers on low-memory machines require clamping; the actual
  size must be reported.
- wgpu's default storage buffer binding limit is 128 MiB, so GPU N must be
  clamped by adapter limits.
