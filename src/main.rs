mod benchmark;
mod cli;
mod hardware;
mod matrix;
mod measure;
mod progress;
mod score;

use clap::Parser;
use indicatif::MultiProgress;

/// Per-sample budget for the sustained CPU tests.
const SAMPLE_SECONDS: f64 = 10.0;

fn main() {
    let args = cli::Cli::parse();
    let hw = hardware::HardwareInfo::collect();
    println!("{hw}\n");

    // Attempt GPU setup once; reuse for all GPU modes.
    let gpu_adapter = hardware::try_gpu_adapter();
    let gpu_ctx = gpu_adapter
        .as_ref()
        .map(|a| matrix::gpu::GpuContext::new(a));

    if gpu_ctx.is_none() {
        eprintln!("Warning: no GPU adapter found — GPU modes will be skipped.\n");
    }

    // ── Determine which modes to run ────────────────────────────────────────
    //
    // Flags: --single-core / --multi-core / --ram / --gpu.
    // No flags runs every mode.

    let run_all = args.run_all();

    let type_single = run_all || args.single_core;
    let type_multi = run_all || args.multi_core;
    let type_ram = run_all || args.ram;
    let type_gpu = (run_all || args.gpu) && gpu_ctx.is_some();

    // ── Run benchmarks ──────────────────────────────────────────────────────

    let mp = MultiProgress::new();
    let mut cpu_results: Vec<(&'static str, measure::Measured)> = Vec::new();
    let mut ram_results: Option<benchmark::ram::RamResults> = None;
    let mut gpu_results: Option<(measure::Measured, measure::Measured)> = None;

    if type_single {
        let started = std::time::Instant::now();
        let pb = progress::make_spinner(&mp, "single-core …");
        let m = benchmark::cpu::run(1, SAMPLE_SECONDS, |s| {
            pb.set_message(format!("single-core — {s}"))
        });
        pb.finish_with_message(format!(
            "single-core — done in {:.3} s",
            started.elapsed().as_secs_f64()
        ));
        cpu_results.push(("single-core", m));
    }

    if type_multi {
        let started = std::time::Instant::now();
        let pb = progress::make_spinner(&mp, "multi-core …");
        let m = benchmark::cpu::run(hw.physical_cores, SAMPLE_SECONDS, |s| {
            pb.set_message(format!("multi-core — {s}"))
        });
        pb.finish_with_message(format!(
            "multi-core — done in {:.3} s",
            started.elapsed().as_secs_f64()
        ));
        cpu_results.push(("multi-core", m));
    }

    if type_ram {
        let started = std::time::Instant::now();
        let pb = progress::make_spinner(&mp, "ram …");
        // sysinfo can report zero available memory on macOS when compressed
        // pages outnumber free, inactive and purgeable pages. On that platform
        // fall back to the total size so the fixed, capped workload can run;
        // elsewhere a zero reading means the machine is genuinely exhausted.
        let ram_available = if hw.available_ram > 0 {
            hw.available_ram
        } else if cfg!(target_os = "macos") {
            hw.total_ram
        } else {
            0
        };
        match benchmark::ram::run(ram_available, SAMPLE_SECONDS, |s| {
            pb.set_message(format!("ram — {s}"))
        }) {
            Some(r) => {
                pb.finish_with_message(format!(
                    "ram — done in {:.3} s",
                    started.elapsed().as_secs_f64()
                ));
                ram_results = Some(r);
            }
            None => {
                pb.finish_with_message("ram — skipped (not enough available memory)");
                eprintln!("Warning: not enough available RAM for the RAM tests; skipping.");
            }
        }
    }

    if type_gpu {
        let ctx = gpu_ctx.as_ref().unwrap();
        let started = std::time::Instant::now();
        let pb = progress::make_spinner(&mp, "gpu …");
        let measured = benchmark::gpu::run(ctx, args.seed, |s| {
            pb.set_message(format!("gpu — {s}"))
        });
        pb.finish_with_message(format!(
            "gpu — done in {:.3} s",
            started.elapsed().as_secs_f64()
        ));
        gpu_results = Some(measured);
    }

    // ── Print results table ─────────────────────────────────────────────────

    if cpu_results.is_empty() && ram_results.is_none() && gpu_results.is_none() {
        eprintln!("No benchmark modes were selected.");
        return;
    }

    if !cpu_results.is_empty() {
        println!("\n=== CPU Results ===");
        println!(
            "  {:<18}  {:>14}  {:>10}  {:>10}  {:>8}",
            "Mode", "Median GFLOPS", "Min", "Max", "Spread"
        );
        println!("  {}", "-".repeat(68));
        for (label, m) in &cpu_results {
            let spread = if m.median > 0.0 {
                (m.max - m.min) / m.median * 100.0
            } else {
                0.0
            };
            println!(
                "  {:<18}  {:>14.1}  {:>10.1}  {:>10.1}  {:>7.1}%",
                label, m.median, m.min, m.max, spread
            );
        }
    }

    if let Some(ram) = &ram_results {
        println!("\n=== RAM Results ===");
        println!(
            "  Buffer size    : {} bytes ({:.2} GiB) per array",
            ram.buffer_bytes,
            ram.buffer_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!(
            "  {:<26}  {:>10}  {:>10}  {:>10}  {:>8}",
            "Test", "Median", "Min", "Max", "Spread"
        );
        println!("  {}", "-".repeat(72));

        let print_row = |label: &str, m: &measure::Measured| {
            let spread = if m.median > 0.0 {
                (m.max - m.min) / m.median * 100.0
            } else {
                0.0
            };
            println!(
                "  {:<26}  {:>10.3}  {:>10.3}  {:>10.3}  {:>7.1}%",
                label, m.median, m.min, m.max, spread
            );
        };

        print_row("Read (GB/s)", &ram.read);
        print_row("Triad (GB/s)", &ram.triad);
        print_row("Latency cache (ns)", &ram.latency_cache);
        print_row("Latency DRAM (ns)", &ram.latency_dram);
        println!(
            "\n  Note: latency uses {} dependent accesses per sample, not the {:.0} s schedule.",
            benchmark::ram::LATENCY_HOPS, SAMPLE_SECONDS
        );
    }

    if let Some((compute, bandwidth)) = &gpu_results {
        println!("\n=== GPU Results ===");
        if let Some(ctx) = &gpu_ctx {
            println!("  Compute order  : N={}", ctx.gpu_n());
            println!(
                "  Bandwidth size : {} bytes ({:.2} MiB) per buffer",
                ctx.bandwidth_buffer_bytes(),
                ctx.bandwidth_buffer_bytes() as f64 / (1024.0 * 1024.0)
            );
        }
        println!(
            "  {:<22}  {:>12}  {:>12}  {:>12}  {:>8}",
            "Test", "Median", "Min", "Max", "Spread"
        );
        println!("  {}", "-".repeat(74));

        let print_row = |label: &str, m: &measure::Measured| {
            let spread = if m.median > 0.0 {
                (m.max - m.min) / m.median * 100.0
            } else {
                0.0
            };
            println!(
                "  {:<22}  {:>12.4}  {:>12.4}  {:>12.4}  {:>7.1}%",
                label, m.median, m.min, m.max, spread
            );
        };

        print_row("Compute (TFLOPS)", compute);
        print_row("Bandwidth (GB/s)", bandwidth);
    }
}
