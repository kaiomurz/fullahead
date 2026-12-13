use std::fmt;
use sysinfo::System;

pub struct HardwareInfo {
    pub cpu_name: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    /// Nominal CPU clock in MHz, zero when the platform does not report it.
    pub clock_mhz: u64,
    pub total_ram: u64,
    pub available_ram: u64,
    pub gpu_name: String,
    pub gpu_backend: String,
}

impl HardwareInfo {
    /// Collect the machine summary.
    ///
    /// `adapter` is the single wgpu adapter lookup shared with the GPU
    /// benchmark, so the summary and the benchmark cannot disagree about which
    /// GPU is in use. Pass `None` when no adapter was found.
    pub fn collect(adapter: Option<&wgpu::Adapter>) -> Self {
        let mut sys = System::new_all();
        sys.refresh_all();

        let cpu_name = sys
            .cpus()
            .first()
            .map(|c| c.brand().to_string())
            .unwrap_or_else(|| "Unknown CPU".to_string());

        let logical_cores = sys.cpus().len();
        let physical_cores = sys.physical_core_count().unwrap_or(logical_cores);
        let clock_mhz = sys.cpus().first().map(|c| c.frequency()).unwrap_or(0);
        let total_ram = sys.total_memory();
        let available_ram = sys.available_memory();

        let (gpu_name, gpu_backend) = match adapter {
            Some(adapter) => {
                let info = adapter.get_info();
                (info.name.clone(), format!("{:?}", info.backend))
            }
            None => ("None".to_string(), "N/A".to_string()),
        };

        HardwareInfo {
            cpu_name,
            physical_cores,
            logical_cores,
            clock_mhz,
            total_ram,
            available_ram,
            gpu_name,
            gpu_backend,
        }
    }

    /// One-line machine description, stored in a captured baseline and shown
    /// in the score panel.
    pub fn describe(&self) -> String {
        format!(
            "{} · {} physical cores · {} RAM · {} ({})",
            self.cpu_name,
            self.physical_cores,
            bytes_to_human(self.total_ram),
            self.gpu_name,
            self.gpu_backend
        )
    }
}

/// Acquire a high-performance wgpu adapter, or `None` when no suitable GPU is
/// present.
///
/// This is the only adapter lookup in the program: the result is passed to both
/// [`HardwareInfo::collect`] and the GPU benchmark.
pub fn gpu_adapter() -> Option<wgpu::Adapter> {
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
        writeln!(f, "  Physical cores : {}", self.physical_cores)?;
        writeln!(f, "  Logical cores  : {}", self.logical_cores)?;
        writeln!(f, "  Clock          : {} MHz", self.clock_mhz)?;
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
