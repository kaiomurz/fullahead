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
	- Matrix fits in L2/L3 cache
	- 1 thread, measures pure single-core IPC/clock speed
2. **Multi-core CPU (no RAM stress):**
	- Matrix fits in L3 cache
	- All logical cores, measures multithreading efficiency
3. **Multi-core CPU + GPU (no RAM stress):**
	- Matrix fits in L3 cache/VRAM
	- All logical cores + GPU, measures CPU-GPU coordination
4. **Single-core CPU (RAM stress):**
	- Matrix targets ~80% of system RAM
	- 1 thread, stresses memory bus
5. **Multi-core CPU (RAM stress):**
	- Matrix targets ~80% of system RAM
	- All logical cores, stresses memory bus
6. **Multi-core CPU + GPU (RAM stress):**
	- Matrix exceeds VRAM, fits in ~80% of system RAM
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
	- Print a hardware summary (CPU, RAM, GPU, VRAM) at the start of the run.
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
	- Auto-tune matrix sizes to fit L2/L3 cache or 80% of RAM as appropriate.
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