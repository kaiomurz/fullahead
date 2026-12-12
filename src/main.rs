mod benchmark;
mod cli;
mod hardware;
mod matrix;
mod measure;
mod progress;
mod score;

use clap::Parser;
use indicatif::MultiProgress;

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
    // Hardware-type flags: --single-core / --multi-core / --gpu
    // Variant flag:        --ram-stress  (modifies those types, or enables all
    //                                    three types when used alone)
    // No flags:            run all 6 combinations

    let run_all = args.run_all();
    let any_type = args.single_core || args.multi_core || args.gpu;

    // When --ram-stress is the only flag, treat it as "all types, stress mode".
    let stress_only = args.ram_stress && !any_type && !run_all;

    let type_single = run_all || args.single_core || stress_only;
    let type_multi = run_all || args.multi_core || stress_only;
    let type_gpu = (run_all || args.gpu || stress_only) && gpu_ctx.is_some();

    let do_normal = run_all || !args.ram_stress;
    let do_stress = run_all || args.ram_stress;

    // ── Run benchmarks ──────────────────────────────────────────────────────

    let mp = MultiProgress::new();
    let mut results: Vec<benchmark::BenchResult> = Vec::new();

    macro_rules! bench {
        ($label:expr, $f:expr) => {{
            let pb = progress::make_spinner(&mp, concat!($label, " …"));
            let r = $f(|s: &str| pb.set_message(s.to_string()));
            pb.finish_with_message(format!(
                "{} — done in {:.3} s",
                $label,
                r.duration.as_secs_f64()
            ));
            results.push(r);
        }};
    }

    if type_single {
        if do_normal {
            bench!("single-core", |upd| benchmark::single_core::run(
                &hw, false, args.seed, upd
            ));
        }
        if do_stress {
            bench!("single-core (RAM stress)", |upd| {
                benchmark::single_core::run(&hw, true, args.seed, upd)
            });
        }
    }

    if type_multi {
        if do_normal {
            bench!("multi-core", |upd| benchmark::multi_core::run(
                &hw, false, args.seed, upd
            ));
        }
        if do_stress {
            bench!("multi-core (RAM stress)", |upd| benchmark::multi_core::run(
                &hw, true, args.seed, upd
            ));
        }
    }

    if type_gpu {
        let ctx = gpu_ctx.as_ref().unwrap();
        if do_normal {
            bench!("gpu", |upd| benchmark::gpu::run(
                ctx, &hw, false, args.seed, upd
            ));
        }
        if do_stress {
            bench!("gpu (RAM stress)", |upd| benchmark::gpu::run(
                ctx, &hw, true, args.seed, upd
            ));
        }
    }

    // ── Print results table ─────────────────────────────────────────────────

    if results.is_empty() {
        eprintln!("No benchmark modes were selected.");
        return;
    }

    println!("\n=== Benchmark Results ===");
    println!(
        "  {:<26}  {:<8}  {:>12}  {:>14}",
        "Mode", "N", "Time (s)", "GFLOPS"
    );
    println!("  {}", "-".repeat(68));
    for r in &results {
        println!("{r}");
    }
}
