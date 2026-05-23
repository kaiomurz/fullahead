use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::ThreadPool;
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

/// Stream a large N×N matmul through GPU in row-tiles, overlapping CPU tile
/// generation (via `rayon_pool`) with GPU dispatch.
///
/// B is kept resident on the GPU for the entire run; A is streamed in
/// `tile_rows`-row chunks.  Stops after `budget` has elapsed and returns a
/// duration extrapolated to the full N×N cost at the observed throughput.
///
/// `update` is called with stage labels ("uploading B…", "benchmarking tiles…")
/// so the caller can update a progress spinner.
pub fn gpu_matmul_streaming(
    ctx: &GpuContext,
    n_full: usize,
    tile_rows: usize,
    rayon_pool: &ThreadPool,
    seed: u64,
    budget: Duration,
    update: impl Fn(&str),
) -> Duration {
    let num_tiles = (n_full + tile_rows - 1) / tile_rows;

    // Upload B once and keep it on the GPU for all tiles.
    update("uploading B to GPU…");
    let b_flat = make_tile(n_full, n_full, seed.wrapping_add(1));
    let buf_b = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("B_full"),
            contents: bytemuck::cast_slice(&b_flat),
            usage: wgpu::BufferUsages::STORAGE,
        });
    drop(b_flat);

    // Pre-allocate C / readback at max tile size (reused each iteration).
    let max_tile_bytes = (tile_rows * n_full * std::mem::size_of::<f32>()) as u64;
    let buf_c = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("C_tile"),
        size: max_tile_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("C_readback"),
        size: max_tile_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Channel with capacity 1 keeps the rayon producer at most one tile ahead.
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(1);

    // Kick off generation of tile 0 before starting the clock.
    {
        let rows0 = tile_rows.min(n_full);
        let tx0 = tx.clone();
        rayon_pool.spawn(move || {
            let _ = tx0.send(make_tile(rows0, n_full, seed));
        });
    }

    update("benchmarking tiles…");
    let start = Instant::now();
    let mut tiles_done = 0usize;

    for tile_idx in 0..num_tiles {
        let actual_rows = tile_rows.min(n_full - tile_idx * tile_rows);
        let tile_bytes = (actual_rows * n_full * std::mem::size_of::<f32>()) as u64;

        // Receive the tile prepared by rayon (blocks briefly if not ready yet).
        let tile_data = rx.recv().expect("tile generator closed prematurely");

        // While we upload + dispatch current tile, rayon prepares the next one.
        if tile_idx + 1 < num_tiles {
            let next_rows = tile_rows.min(n_full - (tile_idx + 1) * tile_rows);
            let next_seed = seed.wrapping_add(tile_idx as u64 + 2);
            let tx_next = tx.clone();
            rayon_pool.spawn(move || {
                let _ = tx_next.send(make_tile(next_rows, n_full, next_seed));
            });
        }

        let buf_a = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("A_tile"),
                contents: bytemuck::cast_slice(&tile_data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let dims = Dims {
            m: actual_rows as u32,
            n: n_full as u32,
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
                label: Some("tile_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tile_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ctx.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let wg_x = (n_full as u32 + TILE_SIZE - 1) / TILE_SIZE;
            let wg_y = (actual_rows as u32 + TILE_SIZE - 1) / TILE_SIZE;
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        encoder.copy_buffer_to_buffer(&buf_c, 0, &buf_readback, 0, tile_bytes);
        ctx.queue.submit(std::iter::once(encoder.finish()));
        let _ = ctx.device.poll(wgpu::Maintain::Wait);
        tiles_done += 1;
        if start.elapsed() >= budget {
            break;
        }
    }

    let elapsed = start.elapsed();
    // Scale to what the full N×N would take at the same per-tile throughput.
    let scale = num_tiles as f64 / tiles_done as f64;
    Duration::from_secs_f64(elapsed.as_secs_f64() * scale)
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
