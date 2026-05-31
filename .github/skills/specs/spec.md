# Specification: Hardware Benchmarking CLI Tool (Finalized Design)

## Goal
A highly portable, cross-platform command-line tool written in Rust to benchmark system performance using standardized Matrix Multiplication workloads across different hardware scopes.

## Supported OS
- Windows (DirectX 12 backend for GPU)
- macOS (Metal backend for GPU)
- Linux (Vulkan backend for GPU)


## CLI Modes & Test Suites

The CLI supports running all tests by default, or any combination of the following six benchmark modes:

1. **Single-core CPU (no RAM stress):**
	- Fixed N=128 matrix (~192 KB total), fits in any L2 ≥ 256 KB
	- 1 thread, measures pure single-core IPC/clock speed
2. **Multi-core CPU (no RAM stress):**
	- Fixed N=512 matrix (~3 MB total), fits in any L3 ≥ 4 MB
	- All logical cores, measures multithreading efficiency
3. **Multi-core CPU + GPU (no RAM stress):**
	- Fixed N=512 matrix (~3 MB total), fits in any L3/VRAM
	- All logical cores + GPU, measures CPU-GPU coordination
4. **Single-core CPU (RAM stress):**
	- N sized so 3 × N² × 4 bytes ≈ 80% of available RAM
	- 1 thread, stresses memory bus
5. **Multi-core CPU (RAM stress):**
	- N sized so 3 × N² × 4 bytes ≈ 80% of available RAM
	- All logical cores, stresses memory bus
6. **Multi-core CPU + GPU (RAM stress):**
	- N sized so 3 × N² × 4 bytes ≈ 80% of available RAM; exceeds VRAM
	- Out-of-core, multi-threaded streaming from RAM to GPU

### CLI Flags
- By default, all tests run in sequence.
- Users can select any combination of tests via flags (e.g., `--single-core`, `--multi-core`, `--gpu`, `--ram-stress`).
- `--ram-stress` is a global flag that increases matrix size for selected tests.
- No machine-readable output; all output is human-readable.

## Implementation Details

- **Matrix Multiplication:**
	- Use an existing Rust library (e.g., ndarray or nalgebra) for CPU tests.
	- Use a custom WGSL compute shader for GPU tests via wgpu.
- **Out-of-Core Streaming:**
	- Dynamically determine tile/chunk size based on VRAM and PCIe bandwidth.
	- Use multi-threading (rayon) to overlap CPU, memory, and GPU work.
- **Hardware Discovery:**
	- Print a hardware summary (CPU name, logical core count, total/available RAM, GPU name and backend) at the start of the run. Cache sizes are not detected; fixed conservative matrix sizes are used instead.
	- Results are printed below the hardware summary.
- **Error Handling:**
	- Print a clear warning and skip unsupported tests, but continue running the rest.
- **Progress Indication:**
	- Use indicatif to show a progress bar for each test.
- **Random Seed:**
	- Use a fixed seed by default for reproducibility; allow override with `--seed`.
- **Threading:**
	- Multi-core tests always use all available logical cores.
- **Matrix Sizing:**
	- Use fixed conservative matrix sizes for cache-bound tests: N=128 for single-core modes (fits in any L2 ≥ 256 KB) and N=512 for multi-core/GPU modes (fits in any L3 ≥ 4 MB). No cache detection is performed.
	- For RAM-stress modes, size N dynamically so that 3 × N² × 4 bytes ≈ 80% of available RAM at startup, using sysinfo. No cache detection is performed.
- **Correctness:**
	- No correctness checks; focus is on performance only.
- **Result Persistence:**
	- No result persistence; all output is to the console.

## Dependencies to Use
- `clap` (v4) - CLI parsing
- `sysinfo` - Hardware and RAM discovery
- `rayon` - Data parallelism and thread pooling
- `wgpu` - Cross-platform GPU compute (WGSL shader)
- `indicatif` - Console progress bars
- `ndarray` or `nalgebra` - Matrix multiplication (CPU)