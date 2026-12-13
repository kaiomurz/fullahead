use clap::Parser;

/// fullahead — Full system performance benchmarking tool
#[derive(Parser, Debug)]
#[command(author, version, about)]
pub struct Cli {
    /// Run single-core CPU benchmark
    #[arg(long)]
    pub single_core: bool,

    /// Run multi-core CPU benchmark
    #[arg(long)]
    pub multi_core: bool,

    /// Run RAM bandwidth and latency tests
    #[arg(long)]
    pub ram: bool,

    /// Run GPU benchmark
    #[arg(long)]
    pub gpu: bool,

    /// Run all modes with ~80% RAM matrix sizing
    #[arg(long)]
    pub ram_stress: bool,

    /// Random seed for reproducible matrix generation
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

impl Cli {
    /// Returns true if no specific mode flag was set (run all modes).
    pub fn run_all(&self) -> bool {
        !self.single_core && !self.multi_core && !self.ram && !self.gpu && !self.ram_stress
    }
}
