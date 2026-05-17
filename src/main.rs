mod benchmark;
mod cli;
mod hardware;
mod matrix;
mod progress;

use clap::Parser;

fn main() {
    let _args = cli::Cli::parse();
    let hw = hardware::HardwareInfo::collect();
    println!("{}", hw);
}
