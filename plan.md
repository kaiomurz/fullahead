# Plan: fullahead Hardware Benchmarking CLI Tool

> **TL;DR:** The repo is a blank stub (Hello World + empty deps). Build all 6 benchmark modes from scratch using ndarray for CPU matmul, wgpu+WGSL for GPU, rayon for parallelism, clap for CLI, indicatif for progress bars, and sysinfo for hardware discovery. Six phases, each independently verifiable with `cargo build`.

---

## Phase 1 — Project Setup

1. Update `Cargo.toml` with all dependencies: `clap` (v4 derive), `sysinfo`, `rayon`, `wgpu`, `indicatif`, `ndarray`, `rand`, `pollster`, `bytemuck`.
2. Create the source file skeleton (empty modules, compile-checked):
   - `src/cli.rs`, `src/hardware.rs`, `src/progress.rs`
   - `src/matrix/mod.rs`, `src/matrix/gpu.rs`
   - `src/benchmark/mod.rs`, `src/benchmark/single_core.rs`, `src/benchmark/multi_core.rs`, `src/benchmark/gpu.rs`
   - `src/shaders/matmul.wgsl`
3. Update `src/main.rs` to declare all modules.

**Verify:** `cargo check` passes.

---

## Phase 2 — CLI & Hardware Discovery

4. Implement `src/cli.rs` with `#[derive(Parser)]`: flags `--single-core`, `--multi-core`, `--gpu`, `--ram-stress`; option `--seed <u64>` (default 42); if no mode flag is set, all 6 modes run.
5. Implement `src/hardware.rs` — `HardwareInfo` struct + `Display`:
   - CPU name, logical core count, total/available RAM via `sysinfo::System`.
   - GPU adapter name and backend via wgpu adapter enumeration.
   - L2/L3 cache sizes from sysinfo if available, otherwise fall back to 256 KB / 8 MB heuristics.

**Verify:** Binary prints hardware summary block on startup.

---

## Phase 3 — Matrix Sizing & CPU Matmul

6. In `src/matrix/mod.rs`:
   - `target_size_for_cache(cache_bytes) -> usize` — N where 3×N²×4 bytes fits in cache.
   - `target_size_for_ram(ram_bytes) -> usize` — same for 80% of total RAM.
   - `bench_single_core_cache(n, seed) -> Duration` — seeded ndarray `.dot()`, 1 rayon thread.
   - `bench_multi_core_cache(n, seed) -> Duration` — same using full rayon pool.
   - Add `rand` for seeded matrix generation.

**Verify:** Unit test: small-N matmul returns `Duration > 0`.

---

## Phase 4 — WGSL Shader & GPU Infrastructure

7. Write `src/shaders/matmul.wgsl` — tiled 16×16 workgroup matrix multiply; storage buffers for A, B, C; uniforms for dims.
8. In `src/matrix/gpu.rs`:
   - `GpuContext` struct: holds `Device`, `Queue`, compiled pipeline.
   - `GpuContext::new(adapter)` — async init via `pollster::block_on`.
   - `gpu_matmul(ctx, a, b, n, k, m) -> Duration` — upload → dispatch → readback → return wall time.
   - `gpu_matmul_streaming(ctx, n_full, tile_rows, rayon_pool)` — tiles A rows, overlaps rayon tile prep with GPU dispatch to implement mode 6 out-of-core streaming.

**Verify:** Small GPU matmul (N=64) runs without wgpu validation errors.

---

## Phase 5 — Benchmark Runners

9. `src/benchmark/single_core.rs` — `run(hw, ram_stress, seed, mp) -> BenchResult`: sizes matrix for L2/L3 or 80% RAM, pins to 1 rayon thread, returns GFLOPS.
10. `src/benchmark/multi_core.rs` — same structure, uses full rayon global pool.
11. `src/benchmark/gpu.rs` — `run(hw, gpu_ctx, ram_stress, seed, mp) -> BenchResult`: routes to direct `gpu_matmul` (no-stress) or `gpu_matmul_streaming` (RAM stress).
12. `src/benchmark/mod.rs` — `BenchResult { label, matrix_size, duration, gflops }` + `Display`. GFLOPS = 2×N³ / seconds.

**Verify:** `cargo run -- --single-core` prints a result row.

---

## Phase 6 — Orchestration, Output & Progress

13. `src/progress.rs` — `make_spinner(mp, label) -> ProgressBar` helper; spinner style with elapsed finish message.
14. Final `src/main.rs`: parse args → print hardware summary → build `MultiProgress` → determine active modes → run each in sequence → print result rows. If wgpu adapter is unavailable, warn and skip GPU modes.

**Verify:** `cargo run` (no flags) runs all 6 modes, shows 6 progress bars, 6 result rows.

---

## Relevant Files

| File                           | Role                                  |
| ------------------------------ | ------------------------------------- |
| `Cargo.toml`                   | Add all deps                          |
| `src/main.rs`                  | Entry, orchestration                  |
| `src/cli.rs`                   | clap CLI                              |
| `src/hardware.rs`              | HardwareInfo discovery & display      |
| `src/matrix/mod.rs`            | CPU matmul, matrix sizing, seeded RNG |
| `src/matrix/gpu.rs`            | GpuContext, gpu_matmul, streaming     |
| `src/benchmark/mod.rs`         | BenchResult, GFLOPS calc              |
| `src/benchmark/single_core.rs` | Modes 1 & 4                           |
| `src/benchmark/multi_core.rs`  | Modes 2 & 5                           |
| `src/benchmark/gpu.rs`         | Modes 3 & 6                           |
| `src/progress.rs`              | indicatif helpers                     |
| `src/shaders/matmul.wgsl`      | WGSL tiled compute shader             |

---

## Verification Checklist

1. `cargo check` — clean after Phase 1
2. `cargo build` — clean after each phase
3. `cargo run -- --single-core` — hardware summary + 1 result row
4. `cargo run -- --multi-core` — multi-core result, all logical cores used
5. `cargo run -- --gpu` — GPU result, or clear skip warning if no GPU
6. `cargo run -- --ram-stress` — all modes with ~80% RAM matrix sizing
7. `cargo run` (no flags) — all 6 modes in sequence
8. `cargo run -- --seed 12345` — reproducible output with custom seed

---

## Dependencies

```toml
clap = { version = "4", features = ["derive"] }
sysinfo = "0.30"
rayon = "1"
wgpu = "0.20"
indicatif = "0.17"
ndarray = "0.16"
rand = "0.8"
pollster = "0.3"
bytemuck = { version = "1", features = ["derive"] }