# fullahead

`fullahead` is a Rust CLI that benchmarks CPU compute, RAM bandwidth/latency and
GPU compute/bandwidth on one machine. It prints the raw measurements and reduces
them to a single weighted index, where a machine matching the baseline scores
1000.

## Layout

- `src/cli.rs` — clap flags. No family flag means run all three families.
- `src/main.rs` — orchestration: adapter lookup, quiet pause, benchmark calls,
  weights, baseline read/write, text panel and `--json` report.
- `src/hardware.rs` — `HardwareInfo` from `sysinfo` plus the shared wgpu adapter.
- `src/benchmark/cpu.rs` — single-thread and all-core GEMM loops.
- `src/benchmark/ram.rs` — read, triad and pointer-chase latency samplers.
- `src/benchmark/gpu.rs` — GPU compute and bandwidth benchmark loops.
- `src/matrix/common.rs` — CPU kernel, seeded matrices, naive GEMM for checks.
- `src/matrix/gpu.rs` — `GpuContext`, pipelines and bind groups.
- `src/shaders/*.wgsl` — WGSL shaders, embedded with `include_str!`.
- `src/measure.rs` — `Metric`, `Measured`, `stats`, sample helpers.
- `src/score.rs` — weighted geometric mean index, `Reference` I/O.
- `reference.json` — committed baseline from the reference machine.
- `tools/formula-renderer/` — workspace member with the pure Homebrew formula
  renderer and its thin CLI.
- `scripts/update-tap.sh` — commits the rendered formula to the Homebrew tap.
- `RELEASING.md` — release preconditions and ordered release checklist.
- `README.md` and `fullahead-benchmark-redesign.md` — design notes; check them
  against the code, not the reverse.

## How the pieces connect

`Cli::parse` → `hardware::gpu_adapter` (one lookup shared by the summary and the
GPU benchmark) → `HardwareInfo::collect` → `wait_for_quiet` → each selected
`benchmark` module returns `Measured` samples → `main` assigns each component a
name, weight and inverted flag → `build_components` matches them against the
baseline → `score::index` → panel or JSON output.

The baseline path is `--baseline PATH`, else `reference.json` in the working
directory, else the copy bundled beside `Cargo.toml`. `--write-baseline` writes
the median of every positive-weight component and exits.

## Invariants and gotchas

- Scored components and weights: `cpu_single_gflops` 15, `cpu_all_gflops` 25,
  `ram_read_gbs` 10, `ram_triad_gbs` 10, `ram_latency_dram_ns` 5 (inverted),
  `gpu_compute_tflops` 25, `gpu_bandwidth_gbs` 10. `ram_latency_cache_ns` has
  weight 0 and is diagnostic only.
- Fixed sizes keep machines comparable: CPU N=256, GPU N targets 2048, RAM
  arrays target 1 GiB capped at `available / 6` with a 256 MiB minimum.
- Each test collects 3 samples and reports the median; time-budgeted tests use
  a 10 s budget per sample. Keep allocation and warmup outside timed sections.
- The index is None when no baseline matches, every weight is zero, or any
  reference is not positive. Partial runs renormalise over present weights.
- The GPU matmul is verified against a tolerance before timing; keep that check.
- The quiet-period pause is skipped when stdin is not a terminal or `--no-wait`
  is passed, so `--json` output stays clean on stdout.
- On macOS `sysinfo` can report zero available RAM; `main` falls back to total
  RAM there. Do not remove that fallback.
- `--seed` defaults to 42 and selects GPU matrix contents; CPU and RAM latency
  seeds are hardcoded to 42. Seeds must not affect timing. Shader edits need a
  rebuild because they are embedded.

## Build and verification

Run `cargo fmt --check`, `cargo clippy --workspace --all-targets`,
`cargo test --workspace` and `cargo build --release` for code changes. Benchmark
numbers vary with machine load; do not run full benchmarks to verify a
refactoring. Do not change `reference.json` unless the task asks to recapture the
baseline.
