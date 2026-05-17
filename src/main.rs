mod cli;
mod hardware;
mod progress;
mod matrix;
mod benchmark;

use clap::Parser;

fn main() {
    let _args = cli::Cli::parse();
    let hw = hardware::HardwareInfo::collect();
    println!("{}", hw);
}
