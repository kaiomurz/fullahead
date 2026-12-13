# fullahead

A full-system performance benchmarking tool for CPU, RAM, and GPU, written in Rust.

`fullahead` pushes each of those resources to its sustained limit and reduces the
results to **one number** — an index where the machine the committed baseline was
captured on scores 1000. The raw measurements are printed alongside the index so
two machines can be compared on CPU compute, memory bandwidth and latency, and GPU
throughput.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
  - [Quiet Period](#quiet-period)
  - [Sustained Sampling](#sustained-sampling)
  - [Fixed Workloads](#fixed-workloads)
  - [Thread Control](#thread-control)
  - [CPU Tests](#cpu-tests)
  - [RAM Tests](#ram-tests)
  - [GPU Tests](#gpu-tests)
- [Understanding the Score](#understanding-the-score)
  - [The Index Formula](#the-index-formula)
  - [Weights](#weights)
  - [The Baseline File](#the-baseline-file)
  - [Partial Runs](#partial-runs)
  - [Utilisation](#utilisation)
- [Benchmark Modes](#benchmark-modes)
- [CLI Usage](#cli-usage)
  - [Flags](#flags)
  - [Examples](#examples)
- [Building & Installing](#building--installing)

---

## Overview

`fullahead` runs six test families and reduces them to one index:

| Family        | Test                  | Unit   | What it isolates           |
| ------------- | --------------------- | ------ | -------------------------- |
| CPU compute   | single-thread GEMM    | GFLOPS | one core at full clock     |
| CPU compute   | all-core GEMM         | GFLOPS | whole-package throughput   |
| RAM           | streaming read (sum)  | GB/s   | read bandwidth             |
| RAM           | triad (`a = b + 3c`)  | GB/s   | read/write bandwidth       |
| RAM           | pointer chase         | ns     | DRAM latency               |
| GPU           | device-resident GEMM  | TFLOPS | GPU compute                |
| GPU           | device-side copy      | GB/s   | GPU memory bandwidth       |

The hardware summary printed at startup shows the detected CPU, physical and
logical core count, clock, RAM, and GPU so scores can be correlated across
machines.

---

## How It Works

### Quiet Period

Before any test runs, `fullahead` prints a short note on stderr and waits for
Enter, so you can close other applications and let the machine idle. Background
load inflates the spread and lowers the score, so this is the one control that
keeps a run representative.

The pause is skipped automatically when stdin is not a terminal, so scripts and
pipelines never block. Pass `--no-wait` to skip it in an interactive terminal
as well. The note goes to stderr, which keeps the `--json` document on stdout
clean.

### Sustained Sampling

Each test runs one **untimed warmup**, then **three samples of 10 seconds**. The
median is the score; `min`, `max` and the spread percentage are printed for
diagnosis. A sustained window is long enough that clocks settle and launch
overhead, first-dispatch warmup and page faults are amortised away — a single
cache-sized multiply runs in microseconds and is dominated by noise.

### Fixed Workloads

Workload sizes are fixed so a result is comparable between machines rather than
tuned to one of them:

| Test            | Size                                            |
| --------------- | ----------------------------------------------- |
| CPU             | `N = 256` (768 KB working set)                  |
| RAM bandwidth   | 1 GiB per array, clamped to available memory    |
| RAM latency     | 1 GiB DRAM, 512 KiB cache-resident              |
| GPU compute     | `N = 2048`, clamped by the adapter limit        |
| GPU bandwidth   | 512 MiB                                         |

The actual RAM buffer size and GPU order are printed and emitted in the JSON, so
a clamped run is never silently compared as if it were the full one.

### Thread Control

The `matrixmultiply-threading` feature is **disabled**. `matrixmultiply` — the
backend behind `ndarray`'s `.dot()` — is therefore always single-threaded, and
`MATMUL_NUM_THREADS` no longer changes any result. Every thread the benchmark
uses is one this codebase created through a Rayon pool:

- the single-thread test uses a pool of **1** worker,
- the all-core test uses a pool of **`physical_core_count`** workers.

Each worker drives its own independent N×N kernel with its own A, B and C. The
same kernel runs in both tests, so the ratio between them is a real scaling
measurement. Workers are not synchronised between multiplies; a per-round
barrier would charge every round to its slowest worker and under-report
throughput on heterogeneous cores.

### CPU Tests

A `CpuKernel` holds fixed seeded inputs and a preallocated output buffer, so
allocation stays outside the timed section. After the warmup, every worker keeps
multiplying until the shared deadline and counts its own completions, giving an
exact FLOP count:

```
GFLOPS = multiplies × 2N³ / elapsed / 10⁹
```

### RAM Tests

Three fixed-size `f32` buffers are filled with seeded non-zero data **before**
any timing, so every page is already committed and page faults are not charged
to the result.

- **Read**: a chunked sum parallelised across physical cores, consumed through
  `black_box`.
- **Triad**: `a = b + 3.0 * c`, parallelised the same way.
- **Latency**: a single-cycle pointer chase over 64-byte slots, executed as one
  dependent chain so no prefetcher can help. Reported in nanoseconds per
  dependent access, at a cache-resident size and at the DRAM size. The latency
  test runs a fixed 50,000,000 dependent accesses per sample rather than the
  10-second schedule.

Sizes clamp down when the machine has too little memory, leaving roughly half of
available RAM free because the triad touches three arrays.

### GPU Tests

`GpuContext` creates the device, both pipelines and the bind-group layouts once.
For the compute test, A and B are uploaded **once, outside all timing**, and a
64×64-tiled, 4×4-register-blocked WGSL kernel is dispatched repeatedly into
command buffers until the 10-second budget expires, so launch latency and
transfer disappear from the number. The bandwidth test copies a 512 MiB buffer
device-side with no upload or readback in the timed region.

Before any timing, the matmul kernel is compared against the CPU reference at
`N = 64`. A wrong number is worse than no number, so the run aborts if the
largest difference exceeds `1e-2`.

---

## Understanding the Score

### The Index Formula

Each scored component is a ratio against the baseline for the same workload and
unit. The index is their weighted geometric mean, scaled so a machine that
matches its baseline scores 1000:

```
index   = 1000 × exp( Σ (wᵢ / total) × ln(ratioᵢ) )
ratioᵢ  = valueᵢ / referenceᵢ            (higher is better)
ratioᵢ  = referenceᵢ / valueᵢ            (inverted, e.g. latency)
total   = Σ wᵢ over the components present
```

The geometric mean is used because performance ratios are multiplicative: a
machine 2× slower on two axes should not score the same as one 4× slower on a
single axis.

### Weights

| Component              | Weight | Unit   | Notes              |
| ---------------------- | ------ | ------ | ------------------ |
| `cpu_single_gflops`    | 15     | GFLOPS |                    |
| `cpu_all_gflops`       | 25     | GFLOPS |                    |
| `ram_read_gbs`         | 10     | GB/s   |                    |
| `ram_triad_gbs`        | 10     | GB/s   |                    |
| `ram_latency_dram_ns`  | 5      | ns     | inverted           |
| `gpu_compute_tflops`   | 25     | TFLOPS |                    |
| `gpu_bandwidth_gbs`    | 10     | GB/s   |                    |

Four further values are printed but **not scored**: the cache-resident latency,
the CPU and GPU utilisation figures, and the all-core scaling
(`cpu_all / cpu_single`, as a percentage of physical cores).

### The Baseline File

The baseline is captured on one machine and committed as `reference.json`. It
records the machine description and the median of each scored component.

The run scores against, in order of precedence:

1. the path given to `--baseline`,
2. `reference.json` in the current directory,
3. `reference.json` bundled with the crate.

`--write-baseline` captures the current machine to the `--baseline` path (or
`reference.json` in the current directory) and exits without scoring. When no
baseline file can be read, the panel is printed without an index and the run
exits successfully.

### Partial Runs

When a test family is not run — for example `--cpu` on its own, or `--gpu` on a
machine with no adapter — the index is computed over the components that are
present and the weights are **renormalised** over them. The run is marked
`partial`, and the score table reports how many of the seven components were
scored.

### Utilisation

The utilisation column is **diagnostic only** and is not part of the index. It
compares the measured value against an *estimated* theoretical peak: for the CPU
`physical_cores × clock_ghz × flops_per_cycle_per_core` using a per-architecture
constant (Apple Silicon 32, x86 AVX2 16, x86 AVX-512 32, fallback 8), and for the
GPU a small spec table keyed by adapter name. Because WGSL will not reach GPU
peak and a GEMM measures achievable rather than spec-sheet throughput, the
utilisation can be far below 100%; it is a sanity check, not a grade. When the
adapter is unknown the column prints `-`.

---

## Benchmark Modes

Six test families; no flags runs all of them.

- **CPU single-thread** — one Rayon worker, independent N=256 GEMMs. Isolates
  one core at full clock.
- **CPU all-core** — `physical_core_count` Rayon workers, each with its own
  N=256 kernel. Measures whole-package throughput; the ratio to single-thread is
  the scaling figure.
- **RAM bandwidth read** — chunked parallel sum over 1 GiB. Read bandwidth only.
- **RAM bandwidth triad** — `a = b + 3c` over 1 GiB. Adds write traffic to the
  read stream.
- **RAM latency** — a dependent pointer chase at a cache-resident size and at
  1 GiB. Separates latency from bandwidth.
- **GPU compute** — device-resident 64×64-tiled GEMM, verified against the CPU
  reference before timing.
- **GPU bandwidth** — device-side copy over 512 MiB.

---

## CLI Usage

### Flags

| Flag              | Description                                                          |
| ----------------- | -------------------------------------------------------------------- |
| `--cpu`           | Run the CPU tests (single-thread and all-core)                       |
| `--ram`           | Run the RAM tests (bandwidth and latency)                            |
| `--gpu`           | Run the GPU tests (compute and bandwidth)                            |
| `--json`          | Emit the machine-readable report instead of the panel                |
| `--baseline PATH` | Score against PATH instead of the bundled `reference.json`           |
| `--write-baseline`| Capture this machine as a baseline and exit                          |
| `--no-wait`       | Skip the pre-run quiet-period pause                                    |
| `--seed <N>`      | RNG seed for reproducible matrices (default: 42)                     |
| `--help`          | Print help                                                           |
| `--version`       | Print version                                                        |

No test-family flag runs all three families. `--cpu --ram` runs exactly those
two and produces a partial (renormalised) index. `--json`, `--baseline` and
`--write-baseline` are modifiers.

### Examples

```bash
# Full run: CPU, RAM and GPU, scored against the committed baseline
fullahead

# CPU only, partial index
fullahead --cpu

# CPU and RAM only
fullahead --cpu --ram

# Machine-readable report
fullahead --cpu --json

# Capture this machine as a baseline
fullahead --write-baseline --baseline my-machine.json

# Compare against a different baseline
fullahead --baseline my-machine.json

# Reproducible matrices with a different seed
fullahead --cpu --seed 1234
```

The `--json` document contains the hardware block, the seed, every measured
component with its raw samples, median, reference, weight and inverted flag, the
workload sizes, the index, and a `partial` flag. `index` is `null` and `partial`
is `true` when no baseline is available.

---

## Building & Installing

**Prerequisites:** Rust toolchain (1.75+), a working GPU driver (Vulkan, Metal,
or DX12 for GPU modes — CPU and RAM modes work without a GPU).

```bash
# Clone and build
git clone https://github.com/you/fullahead
cd fullahead
cargo build --release

# Run directly
cargo run --release -- --cpu

# Or install to ~/.cargo/bin
cargo install --path .
fullahead --help
```

The `--release` flag is important for representative scores; the debug build runs
significantly slower due to disabled optimisations.
