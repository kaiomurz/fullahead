# fullahead

A full-system performance benchmarking tool for CPU, RAM, and GPU, written in Rust.

`fullahead` measures compute throughput using matrix multiplication — the most
hardware-representative workload for floating-point performance — and reports
results in **GFLOPS** (billions of floating-point operations per second).  Each
benchmark mode targets a different hardware bottleneck so you can profile
single-core speed, multi-core scaling, memory bandwidth, and GPU throughput
independently.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
  - [Normal Mode](#normal-mode)
  - [RAM Stress Mode](#ram-stress-mode)
  - [Timed Sampling & Extrapolation](#timed-sampling--extrapolation)
- [Understanding the Score](#understanding-the-score)
  - [GFLOPS Formula](#gflops-formula)
  - [The Roofline Model: Compute vs Memory Bandwidth](#the-roofline-model-compute-vs-memory-bandwidth)
  - [Why RAM Stress Scores Are Much Lower](#why-ram-stress-scores-are-much-lower)
  - [Why Multi-Core RAM Stress Barely Beats Single-Core RAM Stress](#why-multi-core-ram-stress-barely-beats-single-core-ram-stress)
- [Benchmark Modes](#benchmark-modes)
  - [Single-Core](#single-core)
  - [Multi-Core](#multi-core)
  - [GPU](#gpu)
- [CLI Usage](#cli-usage)
  - [Flags](#flags)
  - [Examples](#examples)
- [Building & Installing](#building--installing)

---

## Overview

`fullahead` runs N×N single-precision (f32) matrix multiplications and times
them.  The matrix size N is chosen according to the mode:

| Mode                 | N                              | Working set | Hardware target        |
| -------------------- | ------------------------------ | ----------- | ---------------------- |
| Single-core          | 128                            | ~192 KB     | L1/L2 cache + 1 core   |
| Multi-core           | 512                            | ~3 MB       | L3 cache + all cores   |
| GPU                  | 512                            | ~3 MB       | GPU VRAM + all cores   |
| Any + `--ram-stress` | ~80% of available RAM / √(3×4) | Main RAM    | Memory bus + cores/GPU |

The hardware-info header printed at startup shows the detected CPU, core count,
RAM, and GPU so you can correlate scores across machines.

---

## How It Works

### Normal Mode

A pair of N×N f32 matrices A and B are generated from a seeded RNG, then C = A·B
is computed once.  The wall-clock time of that single multiply is what gets
reported.

Matrix sizes are chosen to sit comfortably inside a specific cache level:

- **Single-core** (N=128): 3 × 128² × 4 bytes = 192 KB — fits in any L2 cache ≥ 256 KB.
  The benchmark is fully compute-bound; every memory access is a cache hit.
- **Multi-core / GPU** (N=512): 3 × 512² × 4 bytes ≈ 3 MB — fits in any L3 cache ≥ 4 MB.
  All cores share the working set through L3, so performance scales nearly
  linearly with core count.

### RAM Stress Mode

When `--ram-stress` is given, N is chosen so that the three matrices (A, B, C)
together occupy roughly 80% of the machine's *available* RAM:

```
target_bytes = available_ram × 0.8
N = floor( sqrt( target_bytes / (3 × 4) ) / 64 ) × 64
```

The `/64` rounding aligns N to a cache-line-friendly boundary.

At this size the working set vastly exceeds all CPU caches.  Every row of the
multiply must stream B — an N×N matrix — entirely from main RAM.  The benchmark
therefore measures **memory bandwidth** rather than raw compute throughput.

### Timed Sampling & Extrapolation

A full N×N multiply at RAM-filling sizes would take hours.  Instead,
`fullahead` uses a **timed sampling** approach:

1. Allocate A and B in full (zero-filled via `mmap`, so pages are faulted in on
   first access — preserving real RAM pressure).
2. Compute C one row at a time for exactly **10 seconds**.
3. After the budget expires, extrapolate:

$$T_{\text{full}} = T_{\text{elapsed}} \times \frac{N}{k}$$

where $k$ is the number of rows completed.  The GFLOPS calculation is then:

$$\text{GFLOPS} = \frac{2N^3}{T_{\text{full}} \times 10^9} = \frac{2kN^2}{T_{\text{elapsed}} \times 10^9}$$

The scaling factor cancels out — the reported GFLOPS is simply the true measured
throughput over the rows that were actually computed.  There is no hidden
approximation; it is the same number you would get if you ran the full multiply,
because each row is statistically identical in cost.

Computing one row at a time (rather than batches) ensures the budget check fires
frequently enough that the actual wall time never overshoots 10 seconds by more
than the duration of a single row.

---

## Understanding the Score

### GFLOPS Formula

For a standard N×N matrix multiplication C = A·B, each output element requires N
multiplications and N additions, giving 2N operations.  With N² output elements:

$$\text{FLOPs} = 2N^3$$

Dividing by wall time and scaling to billions:

$$\text{GFLOPS} = \frac{2N^3}{T \times 10^9}$$

A higher GFLOPS means the hardware completed more floating-point work per second.

### The Roofline Model: Compute vs Memory Bandwidth

Any processor has two fundamental limits:

- **Peak compute**: the maximum FLOPS the arithmetic units can sustain (e.g. 100 GFLOPS theoretical for a modern CPU).
- **Peak memory bandwidth**: the maximum rate at which data can be moved between RAM and the CPU (e.g. 50 GB/s for DDR5).

For a given algorithm the *arithmetic intensity* is the ratio of FLOPs to bytes
transferred.  A single row of a RAM-filling N×N matmul reads N² floats of B (4N²
bytes) and performs 2N² FLOPs, giving an arithmetic intensity of:

$$I = \frac{2N^2}{4N^2} = 0.5 \text{ FLOP/byte}$$

At 50 GB/s bandwidth that ceiling is $0.5 \times 50 = 25$ GFLOPS — but in
practice write traffic, cache-miss penalties, and page-fault overhead (for
first-touch allocations) reduce this further, typically to **0.1–0.5 GFLOPS**
sustained on a single core.

In contrast, a cache-resident multiply (N=128, fits in L2) can sustain 2–10
GFLOPS because the data is read from cache at hundreds of GB/s, not from RAM.

The large difference between the normal and RAM-stress scores for the same CPU and
core count is not a measurement error — it is the roofline model at work, directly
showing the gap between compute capacity and memory bandwidth.

### Why RAM Stress Scores Are Much Lower

Typical observed values on a modern desktop (16-core CPU, DDR5):

| Mode                     | GFLOPS |
| ------------------------ | ------ |
| single-core              | ~2.0   |
| single-core (RAM stress) | ~0.2   |
| multi-core               | ~25.0  |
| multi-core (RAM stress)  | ~0.4   |

The 10× drop from single-core normal to single-core RAM stress reflects the
~10× gap between L2 cache bandwidth and DDR5 bandwidth on a per-core basis.

The same system with faster RAM (e.g. DDR5-6400 versus DDR5-4800) or more RAM
channels (e.g. quad-channel workstation versus dual-channel desktop) will score
proportionally higher on RAM stress modes while the normal-mode scores remain
unchanged.  This is exactly the property that makes RAM stress mode useful for
comparing systems.

### Why Multi-Core RAM Stress Barely Beats Single-Core RAM Stress

Adding more cores does not increase memory bandwidth.  All cores share the same
memory bus.  When every core is streaming a different row of B from RAM
simultaneously, they compete for the same limited bandwidth.  Total throughput
saturates at roughly the single-channel bandwidth ceiling regardless of core count.

In normal mode (cache-resident data) cores do not compete — each core works on
independent cache lines — so multi-core scales nearly linearly.  In RAM stress mode
it only scales weakly because the memory bus is the shared bottleneck.

A machine with more RAM channels (or higher-frequency RAM) will show a larger gap
between single-core and multi-core RAM stress scores, because it has more bandwidth
to distribute across cores.

---

## Benchmark Modes

### Single-Core

```
fullahead --single-core
fullahead --single-core --ram-stress
```

Uses a rayon thread-pool pinned to **1 thread**.  The ndarray `.dot()` call
executes entirely on that one thread, isolating single-core performance.

Normal mode (N=128) measures peak cache-resident single-core GFLOPS.
RAM stress mode measures single-core memory bandwidth.

### Multi-Core

```
fullahead --multi-core
fullahead --multi-core --ram-stress
```

Uses a rayon thread-pool with **all logical cores**.  The `matrixmultiply`
backend (compiled with its `threading` feature) parallelises the inner
multiply across the pool automatically.

Normal mode (N=512) scales with core count.  RAM stress mode reveals the
memory bandwidth ceiling shared by all cores.

### GPU

```
fullahead --gpu
fullahead --gpu --ram-stress
```

Dispatches a tiled WGSL compute shader via `wgpu`.  The CPU-side rayon pool
(all logical cores) pre-generates input tiles concurrently with GPU dispatch,
keeping the GPU fed.

Normal mode uploads 512×512 matrices to GPU VRAM and times the shader dispatch
end-to-end (including host→device copy and device→host readback).

RAM stress mode streams the large matrix in 64-row tiles, keeping B resident on
the GPU and uploading A tile-by-tile.  The per-tile loop runs for 10 seconds then
extrapolates using the same formula as the CPU path.

---

## CLI Usage

### Flags

| Flag            | Description                                                                 |
| --------------- | --------------------------------------------------------------------------- |
| `--single-core` | Run the single-core CPU benchmark                                           |
| `--multi-core`  | Run the multi-core CPU benchmark (all logical cores)                        |
| `--gpu`         | Run the GPU benchmark                                                       |
| `--ram-stress`  | Use RAM-filling matrix sizes and timed sampling instead of cache-sized runs |
| `--seed <N>`    | Set the RNG seed for reproducible matrix generation (default: 42)           |
| `--help`        | Print help                                                                  |
| `--version`     | Print version                                                               |

**Combining flags:**

- Hardware-type flags (`--single-core`, `--multi-core`, `--gpu`) select which
  modes to run.
- `--ram-stress` is a modifier: combined with a type flag it runs only that type
  in stress mode; used alone it runs all three types in stress mode.
- No flags at all runs all six combinations (3 types × normal + stress).

### Examples

```bash
# Run all 6 combinations (normal + RAM stress for each of single, multi, GPU)
fullahead

# Single-core cache benchmark only
fullahead --single-core

# Single-core RAM bandwidth benchmark only
fullahead --single-core --ram-stress

# All three types, normal mode only (no RAM stress)
fullahead --single-core --multi-core --gpu

# All three types, RAM stress only
fullahead --ram-stress

# Multi-core normal + multi-core RAM stress
fullahead --multi-core --ram-stress

# Reproducible run with a different seed
fullahead --single-core --seed 1234
```

---

## Building & Installing

**Prerequisites:** Rust toolchain (1.75+), a working GPU driver (Vulkan, Metal,
or DX12 for GPU modes — CPU modes work without a GPU).

```bash
# Clone and build
git clone https://github.com/you/fullahead
cd fullahead
cargo build --release

# Run directly
cargo run --release -- --single-core

# Or install to ~/.cargo/bin
cargo install --path .
fullahead --help
```

The `--release` flag is important for representative scores; the debug build runs
significantly slower due to disabled optimisations.
