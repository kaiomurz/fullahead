use std::path::PathBuf;

use clap::Parser;

/// fullahead — Full system performance benchmarking tool
#[derive(Parser, Debug)]
#[command(author, version, about)]
pub struct Cli {
    /// Run the CPU tests (single-thread and all-core)
    #[arg(long)]
    pub cpu: bool,

    /// Run the RAM tests (bandwidth and latency)
    #[arg(long)]
    pub ram: bool,

    /// Run the GPU tests (compute and bandwidth)
    #[arg(long)]
    pub gpu: bool,

    /// Emit the machine-readable report instead of the panel
    #[arg(long)]
    pub json: bool,

    /// Score against PATH instead of the bundled reference.json
    #[arg(long, value_name = "PATH")]
    pub baseline: Option<PathBuf>,

    /// Capture this machine as a baseline and exit
    #[arg(long)]
    pub write_baseline: bool,

    /// Skip the pre-run quiet-period pause
    #[arg(long)]
    pub no_wait: bool,

    /// Random seed for reproducible matrices
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

impl Cli {
    /// Returns true if no test family flag was set (run all families).
    pub fn run_all(&self) -> bool {
        !self.cpu && !self.ram && !self.gpu
    }
}
