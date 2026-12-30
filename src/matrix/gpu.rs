use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use ndarray::Array2;
use wgpu::util::DeviceExt;

use crate::matrix::common::{gemm_naive, max_abs_diff, seeded_matrix};
use crate::measure::{Measured, Metric, measure};

/// Side of the square output block computed by one matmul workgroup. Must match
/// the `BM` / `BN` constants in `matmul.wgsl`.
const TILE_SIZE: u32 = 64;

/// Largest matmul order the compute test will use, whatever the adapter allows.
const GPU_N_TARGET: usize = 2048;

/// Nominal size of each buffer used by the bandwidth copy test.
const GPU_BANDWIDTH_BYTES: u64 = 512 << 20;

/// Bytes in one `vec4<f32>`, the element type of the copy kernel.
const VEC4_BYTES: u64 = 16;

/// Target wall time for one submitted batch of dispatches. Batching amortises
/// launch latency over enough work that it does not dominate the sample.
const BATCH_SECONDS: f64 = 0.5;

/// Number of timed samples collected per GPU test.
const SAMPLES: usize = 3;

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

/// Holds the wgpu device, queue, both compute pipelines, their bind-group
/// layouts, and the adapter's storage-buffer binding limit.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bandwidth_pipeline: wgpu::ComputePipeline,
    bandwidth_bgl: wgpu::BindGroupLayout,
    max_storage_buffer_bytes: u64,
}

impl GpuContext {
    /// Synchronously initialise the GPU context from a wgpu `Adapter`.
    pub fn new(adapter: &wgpu::Adapter) -> Self {
        pollster::block_on(Self::init(adapter))
    }

    async fn init(adapter: &wgpu::Adapter) -> Self {
        let max_storage_buffer_bytes = adapter.limits().max_storage_buffer_binding_size as u64;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("fullahead"),
                    required_features: wgpu::Features::empty(),
                    // Request everything the adapter reports so the bandwidth
                    // buffers can exceed wgpu's conservative default binding
                    // limit.
                    required_limits: adapter.limits(),
                },
                None,
            )
            .await
            .expect("failed to acquire wgpu device");

        let matmul_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/matmul.wgsl").into()),
        });
        let bandwidth_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bandwidth"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/bandwidth.wgsl").into()),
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
        let bandwidth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bandwidth_bgl"),
            entries: &[
                entry_storage_ro(0), // src
                entry_storage_rw(1), // dst
            ],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("matmul_pl"),
                    bind_group_layouts: &[&bind_group_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &matmul_shader,
            entry_point: "main",
            compilation_options: Default::default(),
        });
        let bandwidth_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bandwidth"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("bandwidth_pl"),
                    bind_group_layouts: &[&bandwidth_bgl],
                    push_constant_ranges: &[],
                }),
            ),
            module: &bandwidth_shader,
            entry_point: "main",
            compilation_options: Default::default(),
        });

        Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            bandwidth_pipeline,
            bandwidth_bgl,
            max_storage_buffer_bytes,
        }
    }

    /// Largest N whose three square f32 buffers each fit the adapter's binding
    /// limit, capped at [`GPU_N_TARGET`] and rounded down to a whole 64-row
    /// tile so no dispatch is partly out of range.
    pub fn gpu_n(&self) -> usize {
        let by_limit = ((self.max_storage_buffer_bytes / 4) as f64).sqrt() as usize;
        let capped = by_limit.min(GPU_N_TARGET);
        let aligned = (capped / TILE_SIZE as usize) * TILE_SIZE as usize;
        aligned.max(TILE_SIZE as usize)
    }

    /// Upload seeded A and B once and run sustained 64×64-tiled matmul
    /// dispatches for `seconds` per sample.
    ///
    /// `n` is the matrix order, `seed` selects the matrix contents, and
    /// `seconds` is the per-sample budget. Allocation, upload and the warmup
    /// all stay outside the timed window. `update` receives short stage labels
    /// so the caller can refresh a progress spinner. Returns three TFLOPS
    /// samples with their min, median and max.
    pub fn gemm(&self, n: usize, seed: u64, seconds: f64, update: impl Fn(&str)) -> Measured {
        assert!(n > 0, "gemm requires a positive order");

        let bytes = (n * n * std::mem::size_of::<f32>()) as u64;

        update("uploading matrices…");
        let a_flat: Vec<f32> = seeded_matrix(n, seed).iter().cloned().collect();
        let b_flat: Vec<f32> = seeded_matrix(n, seed.wrapping_add(1))
            .iter()
            .cloned()
            .collect();

        let buf_a = upload_buffer(&self.device, "A", bytes);
        let buf_b = upload_buffer(&self.device, "B", bytes);
        let buf_c = storage_buffer(&self.device, "C", bytes, true);
        self.queue
            .write_buffer(&buf_a, 0, bytemuck::cast_slice(&a_flat));
        self.queue
            .write_buffer(&buf_b, 0, bytemuck::cast_slice(&b_flat));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul_bg"),
            layout: &self.bind_group_layout,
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
                    resource: dims_buffer(&self.device, n).as_entire_binding(),
                },
            ],
        });

        // One untimed warmup dispatch, then size the batch from a single timed
        // dispatch so a submit takes roughly BATCH_SECONDS.
        submit_matmul(self, &bind_group, n, 1);
        let start = Instant::now();
        submit_matmul(self, &bind_group, n, 1);
        let batch = batch_size(start.elapsed().as_secs_f64());

        let mut sample_index = 0usize;
        measure(
            Metric::Tflops,
            SAMPLES,
            || {},
            || {
                update(&format!("sample {}/{}…", sample_index + 1, SAMPLES));
                sample_index += 1;

                let start = Instant::now();
                let deadline = start + Duration::from_secs_f64(seconds);
                let mut dispatches = 0u64;
                while Instant::now() < deadline {
                    submit_matmul(self, &bind_group, n, batch);
                    dispatches += batch;
                }
                let elapsed = start.elapsed().as_secs_f64();
                dispatches as f64 * 2.0 * (n as f64).powi(3) / elapsed / 1e12
            },
        )
    }

    /// Size in bytes of each buffer used by [`GpuContext::bandwidth`], after
    /// clamping to the adapter's binding limit and rounding down to a whole
    /// `vec4`.
    pub fn bandwidth_buffer_bytes(&self) -> u64 {
        (GPU_BANDWIDTH_BYTES.min(self.max_storage_buffer_bytes) / VEC4_BYTES) * VEC4_BYTES
    }

    /// Device-side copy over a [`GPU_BANDWIDTH_BYTES`]-sized buffer, for
    /// `seconds` per sample.
    ///
    /// The buffer is clamped to the adapter's binding limit and rounded down to
    /// a whole `vec4`. Nothing is uploaded or read back inside the timed
    /// window. `update` receives short stage labels. Returns three GB/s samples
    /// with their min, median and max, counting one read plus one write per
    /// element.
    pub fn bandwidth(&self, seconds: f64, update: impl Fn(&str)) -> Measured {
        let bytes = self.bandwidth_buffer_bytes();
        let src = storage_buffer(&self.device, "bw_src", bytes, false);
        let dst = storage_buffer(&self.device, "bw_dst", bytes, false);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bandwidth_bg"),
            layout: &self.bandwidth_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst.as_entire_binding(),
                },
            ],
        });

        let vec4_count = bytes / VEC4_BYTES;
        let workgroups = ((vec4_count + 255) / 256).min(65535) as u32;

        submit_copy(self, &bind_group, workgroups, 1);
        let start = Instant::now();
        submit_copy(self, &bind_group, workgroups, 1);
        let batch = batch_size(start.elapsed().as_secs_f64());

        let mut sample_index = 0usize;
        measure(
            Metric::Gbs,
            SAMPLES,
            || {},
            || {
                update(&format!("sample {}/{}…", sample_index + 1, SAMPLES));
                sample_index += 1;

                let start = Instant::now();
                let deadline = start + Duration::from_secs_f64(seconds);
                let mut passes = 0u64;
                while Instant::now() < deadline {
                    submit_copy(self, &bind_group, workgroups, batch);
                    passes += batch;
                }
                let elapsed = start.elapsed().as_secs_f64();
                passes as f64 * bytes as f64 * 2.0 / elapsed / 1e9
            },
        )
    }

    /// Compare one `n`×`n` GPU matmul against the CPU reference and return the
    /// largest absolute difference.
    ///
    /// `seed` selects the seeded A and B inputs, matching the seed used by
    /// [`seeded_matrix`]. Intended for small `n`, where a CPU reference is
    /// cheap.
    pub fn verify_gemm(&self, n: usize, seed: u64) -> f32 {
        assert!(n > 0, "verify_gemm requires a positive order");

        let bytes = (n * n * std::mem::size_of::<f32>()) as u64;
        let a = seeded_matrix(n, seed);
        let b = seeded_matrix(n, seed.wrapping_add(1));
        let expected = gemm_naive(&a, &b);
        let a_flat: Vec<f32> = a.iter().cloned().collect();
        let b_flat: Vec<f32> = b.iter().cloned().collect();

        let buf_a = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("verify_A"),
                contents: bytemuck::cast_slice(&a_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let buf_b = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("verify_B"),
                contents: bytemuck::cast_slice(&b_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let buf_c = storage_buffer(&self.device, "verify_C", bytes, true);
        let buf_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("verify_staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("verify_bg"),
            layout: &self.bind_group_layout,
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
                    resource: dims_buffer(&self.device, n).as_entire_binding(),
                },
            ],
        });

        submit_matmul(self, &bind_group, n, 1);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("verify_enc"),
            });
        encoder.copy_buffer_to_buffer(&buf_c, 0, &buf_staging, 0, bytes);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = buf_staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::Maintain::Wait);

        let actual: Vec<f32> = {
            let view = slice.get_mapped_range();
            bytemuck::cast_slice(&view).to_vec()
        };
        buf_staging.unmap();

        let actual = Array2::from_shape_vec((n, n), actual).expect("readback shape mismatch");
        max_abs_diff(&actual, &expected)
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

// ────────────────────────── Buffer helpers ────────────────────────────────

/// Create an unmapped storage buffer of `size` bytes. `copy_src` adds
/// `COPY_SRC` so the buffer can be read back for verification.
fn storage_buffer(device: &wgpu::Device, label: &str, size: u64, copy_src: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Create a storage buffer that accepts `queue.write_buffer` uploads.
fn upload_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Build the `n`×`n` `Dims` uniform buffer.
fn dims_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    let dims = Dims {
        m: n as u32,
        n: n as u32,
        k: n as u32,
        _pad: 0,
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dims"),
        contents: bytemuck::bytes_of(&dims),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

// ────────────────────────── Dispatch helpers ──────────────────────────────

/// Dispatches per submit that come closest to [`BATCH_SECONDS`], at least one.
fn batch_size(single_dispatch_seconds: f64) -> u64 {
    (BATCH_SECONDS / single_dispatch_seconds.max(1e-9))
        .round()
        .max(1.0) as u64
}

/// Encode `count` matmul dispatches into one command buffer, submit it and wait.
fn submit_matmul(ctx: &GpuContext, bind_group: &wgpu::BindGroup, n: usize, count: u64) {
    let workgroups = (n as u32 + TILE_SIZE - 1) / TILE_SIZE;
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
        pass.set_bind_group(0, bind_group, &[]);
        for _ in 0..count {
            pass.dispatch_workgroups(workgroups, workgroups, 1);
        }
    }
    ctx.queue.submit(std::iter::once(encoder.finish()));
    let _ = ctx.device.poll(wgpu::Maintain::Wait);
}

/// Encode `count` copy dispatches into one command buffer, submit it and wait.
fn submit_copy(ctx: &GpuContext, bind_group: &wgpu::BindGroup, workgroups: u32, count: u64) {
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bandwidth_enc"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bandwidth_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.bandwidth_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        for _ in 0..count {
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
    }
    ctx.queue.submit(std::iter::once(encoder.finish()));
    let _ = ctx.device.poll(wgpu::Maintain::Wait);
}

// ──────────────────────────────── Tests ───────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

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
    fn gpu_gemm_matches_cpu_reference() {
        let Some(adapter) = try_get_adapter() else {
            eprintln!("no wgpu adapter — skipping GPU matmul verification");
            return;
        };
        let ctx = GpuContext::new(&adapter);
        let difference = ctx.verify_gemm(64, 42);
        eprintln!("GPU vs CPU matmul difference at N=64: {difference}");
        assert!(difference <= 1e-2, "difference was {difference}");
    }
}
