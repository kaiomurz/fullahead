use std::fmt;
use sysinfo::System;

const L2_FALLBACK: u64 = 256 * 1024; // 256 KB
const L3_FALLBACK: u64 = 8 * 1024 * 1024; // 8 MB

pub struct HardwareInfo {
    pub cpu_name: String,
    pub logical_cores: usize,
    pub total_ram: u64,
    pub available_ram: u64,
    pub l2_cache: u64,
    pub l3_cache: u64,
    pub gpu_name: String,
    pub gpu_backend: String,
}

impl HardwareInfo {
    pub fn collect() -> Self {
        let mut sys = System::new_all();
        sys.refresh_all();

        let cpu_name = sys
            .cpus()
            .first()
            .map(|c| c.brand().to_string())
            .unwrap_or_else(|| "Unknown CPU".to_string());

        let logical_cores = sys.cpus().len();
        let total_ram = sys.total_memory();
        let available_ram = sys.available_memory();

        // sysinfo 0.30 doesn't expose cache sizes; use heuristics.
        let l2_cache = L2_FALLBACK;
        let l3_cache = L3_FALLBACK;

        let (gpu_name, gpu_backend) = Self::query_gpu();

        HardwareInfo {
            cpu_name,
            logical_cores,
            total_ram,
            available_ram,
            l2_cache,
            l3_cache,
            gpu_name,
            gpu_backend,
        }
    }

    fn query_gpu() -> (String, String) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }));

        match adapter {
            Some(a) => {
                let info = a.get_info();
                (info.name.clone(), format!("{:?}", info.backend))
            }
            None => ("None".to_string(), "N/A".to_string()),
        }
    }
}

fn bytes_to_human(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.1} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    }
}

impl fmt::Display for HardwareInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== Hardware Summary ===")?;
        writeln!(f, "  CPU            : {}", self.cpu_name)?;
        writeln!(f, "  Logical cores  : {}", self.logical_cores)?;
        writeln!(f, "  Total RAM      : {}", bytes_to_human(self.total_ram))?;
        writeln!(
            f,
            "  Available RAM  : {}",
            bytes_to_human(self.available_ram)
        )?;
        writeln!(
            f,
            "  L2 cache       : {} (heuristic)",
            bytes_to_human(self.l2_cache)
        )?;
        writeln!(
            f,
            "  L3 cache       : {} (heuristic)",
            bytes_to_human(self.l3_cache)
        )?;
        writeln!(f, "  GPU            : {}", self.gpu_name)?;
        write!(f, "  GPU backend    : {}", self.gpu_backend)
    }
}
