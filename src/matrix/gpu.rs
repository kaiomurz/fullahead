use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

const TILE_SIZE: u32 = 16;

// ──────────────────────────── Dims uniform ────────────────────────────────

/// Must exactly match the WGSL `Dims` struct layout (M, N, K, pad).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

// ─────────────────────────── GpuContext ───────────────────────────────────

/// Holds the wgpu device, queue, compiled compute pipeline, and bind-group layout.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GpuContext {
    /// Synchronously initialise the GPU context from a wgpu `Adapter`.
    pub fn new(adapter: &wgpu::Adapter) -> Self {
        pollster::block_on(Self::init(adapter))
    }

    async fn init(adapter: &wgpu::Adapter) -> Self {
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("fullahead"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                },
                None,
            )
            .await
            .expect("failed to acquire wgpu device");

        let shader_src = include_str!("../shaders/matmul.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matmul_bgl"),
            entries: &[
                entry_storage_ro(0), // A
                entry_storage_ro(1), // B
                entry_storage_rw(2), // C
                entry_uniform(3),    // dims
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matmul_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
        });

        Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
        }
    }
}

// ──────────────────────── BindGroupLayout helpers ─────────────────────────

fn entry_storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn entry_storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn entry_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

// ────────────────────────── Tile generator ────────────────────────────────

/// Generate a flat row-major `rows × cols` f32 tile from a seeded RNG.
fn make_tile(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..rows * cols).map(|_| rng.r#gen::<f32>()).collect()
}

// ─────────────────────────── Public API ───────────────────────────────────

/// Run a single N×N GPU matmul.
///
/// Times from buffer upload through GPU sync (wall time includes H→D copy,
/// dispatch, and device poll).
pub fn gpu_matmul(ctx: &GpuContext, a: &Array2<f32>, b: &Array2<f32>) -> Duration {
    let (m, k) = a.dim();
    let (k2, n) = b.dim();
    assert_eq!(k, k2, "inner dimensions of A and B must match");

    // Flatten to row-major — ndarray standard C-layout iterates row-major.
    let a_flat: Vec<f32> = a.iter().cloned().collect();
    let b_flat: Vec<f32> = b.iter().cloned().collect();

    let start = Instant::now();

    let buf_a = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("A"),
            contents: bytemuck::cast_slice(&a_flat),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let buf_b = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("B"),
            contents: bytemuck::cast_slice(&b_flat),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let c_bytes = (m * n * std::mem::size_of::<f32>()) as u64;
    let buf_c = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("C"),
        size: c_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("C_readback"),
        size: c_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let dims = Dims {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        _pad: 0,
    };
    let buf_dims = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dims"),
            contents: bytemuck::bytes_of(&dims),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("matmul_bg"),
        layout: &ctx.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_c.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buf_dims.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("matmul_enc"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("matmul_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let wg_x = (n as u32 + TILE_SIZE - 1) / TILE_SIZE;
        let wg_y = (m as u32 + TILE_SIZE - 1) / TILE_SIZE;
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    encoder.copy_buffer_to_buffer(&buf_c, 0, &buf_readback, 0, c_bytes);
    ctx.queue.submit(std::iter::once(encoder.finish()));
    let _ = ctx.device.poll(wgpu::Maintain::Wait);

    start.elapsed()
}

/// Stream a large N×N matmul through GPU using square (T×T) output tiles.
///
/// Both A and B are tiled: each dispatch computes
///   A_tile (T×N) × B_tile (N×T) → C_tile (T×T)
/// where T = `tile_size`.  This avoids any single large upload — each
/// iteration transfers only 2 × T×N × 4 bytes (~5.6 MB per tile at T=64,
/// N=23 000) rather than a multi-gigabyte full-B matrix over PCIe.
///
/// FLOP accounting is consistent with a full N×N multiply:
///   (N/T)² tiles × 2T²N FLOPs/tile = 2N³ total FLOPs
///
/// Stops after `budget` and returns `(actual_elapsed, gflops)` computed from
/// the tiles that were actually dispatched — no extrapolation in the return value.
///
/// `update` is called with stage labels so the caller can update a spinner.
pub fn gpu_matmul_streaming(
    ctx: &GpuContext,
    n_full: usize,
    tile_size: usize,
    seed: u64,
    budget: Duration,
    update: impl Fn(&str),
) -> (Duration, f64) {
    // n_full is a multiple of tile_size (guaranteed by target_size_for_ram rounding to 64).
    let num_tiles_per_dim = (n_full + tile_size - 1) / tile_size;
    let total_tiles = num_tiles_per_dim * num_tiles_per_dim;

    // C tile is small (tile_size × tile_size); pre-allocate once and reuse.
    let c_bytes = (tile_size * tile_size * std::mem::size_of::<f32>()) as u64;
    let buf_c = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("C_tile"),
        size: c_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    update("benchmarking tiles…");
    let start = Instant::now();
    let mut tiles_done = 0usize;

    'outer: for row in 0..num_tiles_per_dim {
        for col in 0..num_tiles_per_dim {
            let actual_tile_rows = tile_size.min(n_full - row * tile_size);
            let actual_tile_cols = tile_size.min(n_full - col * tile_size);

            // A tile: actual_tile_rows × n_full  (~5.6 MB at T=64, N=23 000)
            // B tile: n_full × actual_tile_cols  (~5.6 MB)
            let a_flat = make_tile(actual_tile_rows, n_full, seed.wrapping_add(row as u64));
            let b_flat = make_tile(
                n_full,
                actual_tile_cols,
                seed.wrapping_add(num_tiles_per_dim as u64 + col as u64),
            );

            let buf_a = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("A_tile"),
                    contents: bytemuck::cast_slice(&a_flat),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let buf_b = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("B_tile"),
                    contents: bytemuck::cast_slice(&b_flat),
                    usage: wgpu::BufferUsages::STORAGE,
                });

            let dims = Dims {
                m: actual_tile_rows as u32,
                n: actual_tile_cols as u32,
                k: n_full as u32,
                _pad: 0,
            };
            let buf_dims = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("dims"),
                    contents: bytemuck::bytes_of(&dims),
                    usage: wgpu::BufferUsages::UNIFORM,
                });

            // Resize buf_c if this is a partial tile (edge of matrix).
            let this_c_bytes =
                (actual_tile_rows * actual_tile_cols * std::mem::size_of::<f32>()) as u64;
            let active_buf_c = if this_c_bytes == c_bytes {
                &buf_c
            } else {
                // Edge tile: allocate a correctly-sized buffer just for this dispatch.
                &ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("C_tile_edge"),
                    size: this_c_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };

            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("matmul_bg_tile"),
                layout: &ctx.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: active_buf_c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_dims.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("tile_enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tile_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                let wg_x = (actual_tile_cols as u32 + TILE_SIZE - 1) / TILE_SIZE;
                let wg_y = (actual_tile_rows as u32 + TILE_SIZE - 1) / TILE_SIZE;
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            ctx.queue.submit(std::iter::once(encoder.finish()));
            let _ = ctx.device.poll(wgpu::Maintain::Wait);

            tiles_done += 1;
            if start.elapsed() >= budget {
                break 'outer;
            }
        }
    }

    let elapsed = start.elapsed();
    // GFLOPS from actual measured work: each tile is A(T×N)·B(N×T) → 2T²N FLOPs.
    let gflops = 2.0 * tiles_done as f64 * (tile_size as f64).powi(2) * n_full as f64
        / elapsed.as_secs_f64()
        / 1e9;
    let _ = total_tiles; // kept for documentation; no longer used in scaling
    (elapsed, gflops)
}

// ──────────────────────────────── Tests ───────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::common::seeded_matrix;

    fn try_get_adapter() -> Option<wgpu::Adapter> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
    }

    #[test]
    fn small_gpu_matmul_nonzero_duration() {
        let Some(adapter) = try_get_adapter() else {
            eprintln!("no wgpu adapter — skipping GPU matmul test");
            return;
        };
        let ctx = GpuContext::new(&adapter);
        let a = seeded_matrix(64, 42);
        let b = seeded_matrix(64, 43);
        let d = gpu_matmul(&ctx, &a, &b);
        assert!(d.as_nanos() > 0, "expected nonzero GPU duration");
    }
}
