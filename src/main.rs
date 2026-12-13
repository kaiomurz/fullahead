mod benchmark;
mod cli;
mod hardware;
mod matrix;
mod measure;
mod progress;
mod score;

use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use clap::Parser;
use indicatif::MultiProgress;
use serde::Serialize;

/// Per-sample budget for the sustained tests.
const SAMPLE_SECONDS: f64 = 10.0;

/// Timed samples collected per test family.
const SAMPLES_PER_TEST: usize = 3;

/// Number of scored components in a complete run, used to detect partial runs.
const TOTAL_COMPONENTS: usize = 7;

/// One measured component, ready for the panel and the score.
struct Measurement {
    /// Stable key used in the score table, the baseline file and the JSON.
    name: &'static str,
    /// Three sustained samples with their statistics and unit.
    measured: measure::Measured,
    /// Share of the index. Zero marks a component that is printed but not
    /// scored, such as the cache-resident latency.
    weight: f64,
    /// True when a lower value is better, as for latency.
    inverted: bool,
    /// Percentage of estimated peak, when a peak is known.
    utilisation: Option<f64>,
}

/// Workload description shown in the panel notes and the JSON document.
struct Workload {
    /// Matrix order used by both CPU tests, zero when they did not run.
    cpu_n: usize,
    /// Working-set size per RAM array in bytes, zero when RAM tests did not run.
    ram_buffer_bytes: usize,
    /// Matrix order used by the GPU compute test, zero when it did not run.
    gpu_n: usize,
    /// Physical core count, used to express the all-core scaling.
    physical_cores: usize,
    /// All-core throughput divided by single-thread throughput.
    scaling: Option<f64>,
}

fn main() {
    let args = cli::Cli::parse();

    // One adapter lookup, shared by the summary and the GPU benchmark.
    let adapter = hardware::gpu_adapter();
    let hw = hardware::HardwareInfo::collect(adapter.as_ref());
    let gpu_ctx = adapter.as_ref().map(matrix::gpu::GpuContext::new);

    let run_all = args.run_all();
    let type_cpu = run_all || args.cpu;
    let type_ram = run_all || args.ram;
    let type_gpu = run_all || args.gpu;

    if type_gpu && gpu_ctx.is_none() {
        eprintln!("Warning: no GPU adapter found — GPU tests will be skipped.");
    }

    wait_for_quiet(args.no_wait);

    let mp = MultiProgress::new();
    let mut measurements: Vec<Measurement> = Vec::new();
    let mut ram_buffer_bytes = 0usize;
    let mut scaling = None;

    if type_cpu {
        let single = run_cpu(1, "single-thread", &mp);
        let all = run_cpu(hw.physical_cores, "all-core", &mp);

        if single.median > 0.0 {
            scaling = Some(all.median / single.median);
        }

        measurements.push(Measurement {
            name: "cpu_single_gflops",
            utilisation: score::utilisation(single.median, score::cpu_peak_gflops(1, hw.clock_mhz)),
            measured: single,
            weight: 15.0,
            inverted: false,
        });
        measurements.push(Measurement {
            name: "cpu_all_gflops",
            utilisation: score::utilisation(
                all.median,
                score::cpu_peak_gflops(hw.physical_cores, hw.clock_mhz),
            ),
            measured: all,
            weight: 25.0,
            inverted: false,
        });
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
                ram_buffer_bytes = r.buffer_bytes;
                measurements.push(Measurement {
                    name: "ram_read_gbs",
                    utilisation: None,
                    measured: r.read,
                    weight: 10.0,
                    inverted: false,
                });
                measurements.push(Measurement {
                    name: "ram_triad_gbs",
                    utilisation: None,
                    measured: r.triad,
                    weight: 10.0,
                    inverted: false,
                });
                measurements.push(Measurement {
                    name: "ram_latency_dram_ns",
                    utilisation: None,
                    measured: r.latency_dram,
                    weight: 5.0,
                    inverted: true,
                });
                measurements.push(Measurement {
                    name: "ram_latency_cache_ns",
                    utilisation: None,
                    measured: r.latency_cache,
                    weight: 0.0,
                    inverted: false,
                });
            }
            None => {
                pb.finish_with_message("ram — skipped (not enough available memory)");
                eprintln!("Warning: not enough available RAM for the RAM tests; skipping.");
            }
        }
    }

    if type_gpu {
        if let Some(ctx) = gpu_ctx.as_ref() {
            let started = std::time::Instant::now();
            let pb = progress::make_spinner(&mp, "gpu …");
            let (compute, bandwidth) = benchmark::gpu::run(ctx, args.seed, |s| {
                pb.set_message(format!("gpu — {s}"))
            });
            pb.finish_with_message(format!(
                "gpu — done in {:.3} s",
                started.elapsed().as_secs_f64()
            ));
            measurements.push(Measurement {
                name: "gpu_compute_tflops",
                utilisation: None,
                measured: compute,
                weight: 25.0,
                inverted: false,
            });
            measurements.push(Measurement {
                name: "gpu_bandwidth_gbs",
                utilisation: None,
                measured: bandwidth,
                weight: 10.0,
                inverted: false,
            });
        }
    }

    if measurements.is_empty() {
        eprintln!("No tests ran.");
        return;
    }

    let workload = Workload {
        cpu_n: if type_cpu { matrix::common::N_CPU } else { 0 },
        ram_buffer_bytes,
        gpu_n: if type_gpu {
            gpu_ctx.as_ref().map(|c| c.gpu_n()).unwrap_or(0)
        } else {
            0
        },
        physical_cores: hw.physical_cores,
        scaling,
    };

    // ── Capture a baseline instead of reporting a score ─────────────────────

    if args.write_baseline {
        let path = write_path(&args.baseline);
        let reference = score::Reference {
            hardware: hw.describe(),
            components: measurements
                .iter()
                .filter(|m| m.weight > 0.0)
                .map(|m| (m.name.to_string(), m.measured.median))
                .collect(),
        };
        match score::write_reference(&path, &reference) {
            Ok(()) => println!(
                "Wrote baseline for {} to {} ({} components).",
                hw.describe(),
                path.display(),
                reference.components.len()
            ),
            Err(reason) => {
                eprintln!("Error: {reason}");
                std::process::exit(1);
            }
        }
        return;
    }

    // ── Score against the baseline, if one is available ─────────────────────

    let path = baseline_path(&args.baseline);
    let (baseline, baseline_error) = match score::load_reference(&path) {
        Ok(reference) => (Some(reference), None),
        Err(reason) => (None, Some(reason)),
    };

    let components = build_components(&measurements, baseline.as_ref());
    let index = score::index(&components);
    let partial = baseline.is_none() || measurements.len() < TOTAL_COMPONENTS;

    // ── Report ──────────────────────────────────────────────────────────────

    if args.json {
        print_json(
            &hw,
            args.seed,
            &measurements,
            baseline.as_ref(),
            &workload,
            index,
            partial,
        );
    } else {
        println!("{hw}\n");
        print_measurements(&measurements);
        print_workload(&workload);
        print_score(
            &components,
            index,
            &path,
            baseline.as_ref(),
            baseline_error.as_deref(),
        );
    }
}

/// Run one sustained CPU test with a spinner, returning its statistics.
///
/// `threads` is the worker count and `label` names the test in the spinner.
fn run_cpu(threads: usize, label: &str, mp: &MultiProgress) -> measure::Measured {
    let started = std::time::Instant::now();
    let pb = progress::make_spinner(mp, &format!("cpu {label} …"));
    let measured = benchmark::cpu::run(threads, SAMPLE_SECONDS, |stage| {
        pb.set_message(format!("cpu {label} — {stage}"))
    });
    pb.finish_with_message(format!(
        "cpu {label} — done in {:.3} s",
        started.elapsed().as_secs_f64()
    ));
    measured
}

/// Pair every scored measurement with its baseline reference.
///
/// Components with weight zero and components missing from the baseline are
/// left out, so the index only covers what both runs share.
fn build_components(
    measurements: &[Measurement],
    baseline: Option<&score::Reference>,
) -> Vec<score::Component> {
    let Some(baseline) = baseline else {
        return Vec::new();
    };

    measurements
        .iter()
        .filter(|m| m.weight > 0.0)
        .filter_map(|m| {
            baseline
                .components
                .get(m.name)
                .map(|&reference| score::Component {
                    name: m.name,
                    weight: m.weight,
                    value: m.measured.median,
                    reference,
                    inverted: m.inverted,
                })
        })
        .collect()
}

/// Path the run scores against: `explicit` when given, otherwise a
/// `reference.json` beside the working directory, otherwise the one bundled
/// with the crate.
fn baseline_path(explicit: &Option<PathBuf>) -> PathBuf {
    if let Some(path) = explicit {
        return path.clone();
    }
    let local = PathBuf::from("reference.json");
    if local.exists() {
        local
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("reference.json")
    }
}

/// Path `--write-baseline` captures to: `explicit` when given, otherwise
/// `reference.json` in the working directory.
fn write_path(explicit: &Option<PathBuf>) -> PathBuf {
    explicit
        .clone()
        .unwrap_or_else(|| PathBuf::from("reference.json"))
}

/// Short unit label for a metric, used in the panel and the JSON.
fn metric_unit(metric: &measure::Metric) -> &'static str {
    match metric {
        measure::Metric::Gflops => "GFLOPS",
        measure::Metric::Tflops => "TFLOPS",
        measure::Metric::Gbs => "GB/s",
        measure::Metric::Nanoseconds => "ns",
    }
}

/// Machine-readable metric name, used in the JSON document.
fn metric_name(metric: &measure::Metric) -> &'static str {
    match metric {
        measure::Metric::Gflops => "gflops",
        measure::Metric::Tflops => "tflops",
        measure::Metric::Gbs => "gbs",
        measure::Metric::Nanoseconds => "nanoseconds",
    }
}

/// Print the measurement table with min, median, max, spread and utilisation.
fn print_measurements(measurements: &[Measurement]) {
    println!("\n=== Measurements ===");
    println!(
        "  {:<21}  {:<7}  {:>10}  {:>10}  {:>10}  {:>8}  {:>11}",
        "Component", "unit", "min", "median", "max", "spread", "utilisation"
    );
    println!("  {}", "-".repeat(92));

    for m in measurements {
        let spread = if m.measured.median > 0.0 {
            (m.measured.max - m.measured.min) / m.measured.median * 100.0
        } else {
            0.0
        };
        let utilisation = match m.utilisation {
            Some(percent) => format!("{percent:.1}%"),
            None => "-".to_string(),
        };
        println!(
            "  {:<21}  {:<7}  {:>10.3}  {:>10.3}  {:>10.3}  {:>7.1}%  {:>11}",
            m.name,
            metric_unit(&m.measured.metric),
            m.measured.min,
            m.measured.median,
            m.measured.max,
            spread,
            utilisation
        );
    }
}

/// Print the workload notes line and the figures that are not scored.
fn print_workload(workload: &Workload) {
    let mut parts = Vec::new();
    if workload.cpu_n > 0 {
        parts.push(format!("CPU N={}", workload.cpu_n));
    }
    if workload.ram_buffer_bytes > 0 {
        parts.push(format!("RAM buffer {} bytes", workload.ram_buffer_bytes));
    }
    if workload.gpu_n > 0 {
        parts.push(format!("GPU N={}", workload.gpu_n));
    }
    parts.push(format!(
        "{} samples × {:.0} s",
        SAMPLES_PER_TEST, SAMPLE_SECONDS
    ));

    println!("\n  Notes: {}", parts.join(" · "));
    if workload.ram_buffer_bytes > 0 {
        println!(
            "         Latency: {} dependent accesses per sample",
            benchmark::ram::LATENCY_HOPS
        );
    }
    if let Some(ratio) = workload.scaling {
        let percent = if workload.physical_cores > 0 {
            ratio / workload.physical_cores as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "         All-core scaling: {ratio:.1}x single-thread ({percent:.0}% of {} physical cores)",
            workload.physical_cores
        );
    }
}

/// Print the score table, the baseline description and the index.
///
/// When no index can be produced, prints one line explaining why instead of
/// failing the run.
fn print_score(
    components: &[score::Component],
    index: Option<f64>,
    path: &Path,
    baseline: Option<&score::Reference>,
    error: Option<&str>,
) {
    println!("\n=== Score ===");

    let Some(index) = index else {
        match error {
            Some(reason) => println!("  {reason}"),
            None => println!(
                "  No scored component matched the baseline at {}.",
                path.display()
            ),
        }
        println!("  Run with --write-baseline to capture a baseline for this machine.");
        return;
    };

    let total: f64 = components.iter().map(|c| c.weight).sum();
    println!(
        "  {:<21}  {:>7}  {:>10}  {:>10}  {:>8}  {:>9}",
        "Component", "weight", "measured", "reference", "ratio", "weighted"
    );
    println!("  {}", "-".repeat(71));

    for component in components {
        let ratio = if component.inverted {
            component.reference / component.value
        } else {
            component.value / component.reference
        };
        // Factor this component contributes, so the weighted values multiply
        // to index / 1000.
        let weighted = ratio.powf(component.weight / total);
        println!(
            "  {:<21}  {:>7.0}  {:>10.3}  {:>10.3}  {:>8.3}  {:>9.4}",
            component.name,
            component.weight,
            component.value,
            component.reference,
            ratio,
            weighted
        );
    }

    if let Some(baseline) = baseline {
        println!(
            "\n  Baseline   : {} ({})",
            baseline.hardware,
            path.display()
        );
    }
    println!(
        "  Scored     : {} of {} components{}",
        components.len(),
        TOTAL_COMPONENTS,
        if components.len() < TOTAL_COMPONENTS {
            " (partial — weights renormalised)"
        } else {
            ""
        }
    );
    println!("  Index      : {index:.1}");
}

// ──────────────────────────── JSON document ────────────────────────────────

/// Machine-readable report emitted by `--json`.
#[derive(Serialize)]
struct JsonReport {
    hardware: JsonHardware,
    seed: u64,
    components: Vec<JsonComponent>,
    workload: JsonWorkload,
    index: Option<f64>,
    partial: bool,
}

/// Hardware block of the JSON report.
#[derive(Serialize)]
struct JsonHardware {
    cpu: String,
    physical_cores: usize,
    logical_cores: usize,
    clock_mhz: u64,
    total_ram_bytes: u64,
    gpu: String,
    gpu_backend: String,
}

/// One measured component in the JSON report.
#[derive(Serialize)]
struct JsonComponent {
    name: &'static str,
    metric: &'static str,
    unit: &'static str,
    samples: Vec<f64>,
    median: f64,
    /// Baseline value, or 0.0 when no baseline is available.
    reference: f64,
    weight: f64,
    inverted: bool,
}

/// Workload block of the JSON report.
#[derive(Serialize)]
struct JsonWorkload {
    cpu_n: usize,
    ram_buffer_bytes: usize,
    gpu_n: usize,
    samples_per_test: usize,
    sample_seconds: f64,
}

/// Emit the JSON report, including every scored component measured this run.
fn print_json(
    hw: &hardware::HardwareInfo,
    seed: u64,
    measurements: &[Measurement],
    baseline: Option<&score::Reference>,
    workload: &Workload,
    index: Option<f64>,
    partial: bool,
) {
    let components: Vec<JsonComponent> = measurements
        .iter()
        .filter(|m| m.weight > 0.0)
        .map(|m| JsonComponent {
            name: m.name,
            metric: metric_name(&m.measured.metric),
            unit: metric_unit(&m.measured.metric),
            samples: m.measured.samples.clone(),
            median: m.measured.median,
            reference: baseline
                .and_then(|b| b.components.get(m.name).copied())
                .unwrap_or(0.0),
            weight: m.weight,
            inverted: m.inverted,
        })
        .collect();

    let report = JsonReport {
        hardware: JsonHardware {
            cpu: hw.cpu_name.clone(),
            physical_cores: hw.physical_cores,
            logical_cores: hw.logical_cores,
            clock_mhz: hw.clock_mhz,
            total_ram_bytes: hw.total_ram,
            gpu: hw.gpu_name.clone(),
            gpu_backend: hw.gpu_backend.clone(),
        },
        seed,
        components,
        workload: JsonWorkload {
            cpu_n: workload.cpu_n,
            ram_buffer_bytes: workload.ram_buffer_bytes,
            gpu_n: workload.gpu_n,
            samples_per_test: SAMPLES_PER_TEST,
            sample_seconds: SAMPLE_SECONDS,
        },
        index,
        partial,
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("report is serialisable")
    );
}

// ──────────────────────────── Quiet period ────────────────────────────────

/// True when the run should pause for the user before timing starts.
///
/// `interactive` is true when stdin is a terminal and `no_wait` is the value of
/// the `--no-wait` flag. A run pauses only when a human is present and did not
/// ask to skip.
fn should_pause(interactive: bool, no_wait: bool) -> bool {
    interactive && !no_wait
}

/// Ask the user to quiet the machine before timing starts.
///
/// Writes advice to stderr and waits for Enter. Returns at once, without
/// pausing, when `no_wait` is set or stdin is not a terminal, so scripts and
/// pipelines never block. The advice goes to stderr because `--json` writes the
/// report document to stdout.
fn wait_for_quiet(no_wait: bool) {
    if !should_pause(std::io::stdin().is_terminal(), no_wait) {
        return;
    }
    eprintln!("For representative results, close other applications and leave the machine idle.");
    eprintln!("Press Enter to start…");
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_requires_a_terminal_and_no_skip_flag() {
        assert!(should_pause(true, false));
        assert!(!should_pause(true, true));
        assert!(!should_pause(false, false));
        assert!(!should_pause(false, true));
    }
}
