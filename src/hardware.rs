use std::fmt;
use sysinfo::System;

pub struct HardwareInfo {
    pub cpu_name: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub total_ram: u64,
    pub available_ram: u64,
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
        let physical_cores = sys.physical_core_count().unwrap_or(logical_cores);
        let total_ram = sys.total_memory();
        let available_ram = sys.available_memory();

        let (gpu_name, gpu_backend) = Self::query_gpu();

        HardwareInfo {
            cpu_name,
            physical_cores,
            logical_cores,
            total_ram,
            available_ram,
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

/// Try to acquire a high-performance wgpu adapter.
/// Returns `None` if no suitable GPU is found.
pub fn try_gpu_adapter() -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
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
        writeln!(f, "  GPU            : {}", self.gpu_name)?;
        write!(f, "  GPU backend    : {}", self.gpu_backend)
    }
}
