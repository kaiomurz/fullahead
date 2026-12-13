use std::collections::BTreeMap;
use std::path::Path;

/// One scored component: a measured value normalised against a baseline.
pub struct Component {
    /// Stable key used in output and in the baseline file.
    pub name: &'static str,
    /// Share of the index this component contributes.
    pub weight: f64,
    /// Measured value in the component's own unit.
    pub value: f64,
    /// Baseline value for the same component and unit.
    pub reference: f64,
    /// True when a lower value is better, as for latency.
    pub inverted: bool,
}

/// Weighted geometric mean of component ratios, scaled so a machine that
/// matches its baseline scores 1000. Returns None when there are no
/// components, every weight is zero, or any reference is not positive.
pub fn index(components: &[Component]) -> Option<f64> {
    let total: f64 = components.iter().map(|c| c.weight).sum();
    if components.is_empty() || total <= 0.0 {
        return None;
    }

    let mut weighted = 0.0;
    for component in components {
        if component.reference <= 0.0 {
            return None;
        }
        let ratio = if component.inverted {
            component.reference / component.value
        } else {
            component.value / component.reference
        };
        weighted += (component.weight / total) * ratio.ln();
    }

    Some(1000.0 * weighted.exp())
}

/// Percentage of theoretical peak, or None when `peak` is not positive.
pub fn utilisation(measured: f64, peak: f64) -> Option<f64> {
    if peak > 0.0 {
        Some(measured / peak * 100.0)
    } else {
        None
    }
}

/// Estimated single-precision peak in GFLOPS for `cores` cores running at
/// `clock_mhz`, used only for the diagnostic utilisation column.
///
/// Returns 0.0 when `cores` is zero or the clock is unknown.
pub fn cpu_peak_gflops(cores: usize, clock_mhz: u64) -> f64 {
    let clock_ghz = clock_mhz as f64 / 1000.0;
    cores as f64 * clock_ghz * flops_per_cycle_per_core()
}

/// Estimated f32 FLOPs per cycle per core for the current architecture, used
/// only for the diagnostic utilisation column.
///
/// Apple Silicon and AVX-512 are assumed to sustain two 512-bit FMA units per
/// core, AVX2 one 256-bit unit, and anything else a conservative fallback.
fn flops_per_cycle_per_core() -> f64 {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        32.0
    } else if cfg!(target_arch = "aarch64") {
        16.0
    } else {
        x86_flops_per_cycle()
    }
}

/// FLOPs per cycle per core on x86, from the detected SIMD width.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn x86_flops_per_cycle() -> f64 {
    if is_x86_feature_detected!("avx512f") {
        32.0
    } else if is_x86_feature_detected!("avx2") {
        16.0
    } else {
        8.0
    }
}

/// FLOPs per cycle per core on architectures without runtime SIMD detection.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn x86_flops_per_cycle() -> f64 {
    8.0
}

/// Baseline captured on one machine.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Reference {
    /// Human-readable description of the machine the baseline was captured on.
    pub hardware: String,
    /// Median of each scored component, keyed by component name.
    pub components: BTreeMap<String, f64>,
}

/// Read and parse a baseline file, mapping errors to readable strings.
pub fn load_reference(path: &Path) -> Result<Reference, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read baseline {}: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("cannot parse baseline {}: {e}", path.display()))
}

/// Serialise a baseline to `path` with two-space indentation.
pub fn write_reference(path: &Path, reference: &Reference) -> Result<(), String> {
    let text = serde_json::to_string_pretty(reference)
        .map_err(|e| format!("cannot serialise baseline: {e}"))?;
    std::fs::write(path, text)
        .map_err(|e| format!("cannot write baseline {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a component whose measured value is `value` times its reference.
    fn component(name: &'static str, weight: f64, value: f64, ratio: f64) -> Component {
        Component { name, weight, value, reference: value / ratio, inverted: false }
    }

    #[test]
    fn equal_ratios_produce_exactly_one_thousand() {
        let components = [
            component("cpu_single_gflops", 15.0, 60.0, 1.0),
            component("ram_read_gbs", 10.0, 90.0, 1.0),
            component("gpu_compute_tflops", 25.0, 3.0, 1.0),
        ];
        let index = index(&components).unwrap();
        assert!((index - 1000.0).abs() < 1e-9, "index was {index}");
    }

    #[test]
    fn doubling_a_single_weighted_component_doubles_the_index() {
        let components = [component("cpu_single_gflops", 100.0, 120.0, 2.0)];
        let index = index(&components).unwrap();
        assert!((index - 2000.0).abs() < 1e-9, "index was {index}");
    }

    #[test]
    fn inverted_component_halving_its_value_doubles_the_ratio() {
        let components = [Component {
            name: "ram_latency_dram_ns",
            weight: 100.0,
            value: 50.0,
            reference: 100.0,
            inverted: true,
        }];
        let index = index(&components).unwrap();
        assert!((index - 2000.0).abs() < 1e-9, "index was {index}");
    }

    #[test]
    fn zero_reference_returns_none() {
        let components = [Component {
            name: "cpu_single_gflops",
            weight: 15.0,
            value: 60.0,
            reference: 0.0,
            inverted: false,
        }];
        assert!(index(&components).is_none());
    }

    #[test]
    fn empty_component_list_returns_none() {
        assert!(index(&[]).is_none());
    }

    #[test]
    fn all_zero_weights_return_none() {
        let components = [
            Component { name: "cpu_single_gflops", weight: 0.0, value: 60.0, reference: 60.0, inverted: false },
            Component { name: "ram_read_gbs", weight: 0.0, value: 90.0, reference: 90.0, inverted: false },
        ];
        assert!(index(&components).is_none());
    }

    #[test]
    fn neutral_component_with_weight_pulls_the_index_toward_one_thousand() {
        let without = index(&[
            component("cpu_single_gflops", 15.0, 120.0, 2.0),
            component("ram_read_gbs", 10.0, 45.0, 0.5),
        ])
        .unwrap();
        let with = index(&[
            component("cpu_single_gflops", 15.0, 120.0, 2.0),
            component("ram_read_gbs", 10.0, 45.0, 0.5),
            component("gpu_compute_tflops", 25.0, 3.0, 1.0),
        ])
        .unwrap();

        assert!(with < without, "with {with}, without {without}");
        assert!(with > 1000.0, "with {with}");
    }

    #[test]
    fn zero_weight_neutral_component_leaves_the_index_unchanged() {
        let without = index(&[
            component("cpu_single_gflops", 15.0, 120.0, 2.0),
            component("ram_read_gbs", 10.0, 45.0, 0.5),
        ])
        .unwrap();
        let with = index(&[
            component("cpu_single_gflops", 15.0, 120.0, 2.0),
            component("ram_read_gbs", 10.0, 45.0, 0.5),
            Component {
                name: "gpu_compute_tflops",
                weight: 0.0,
                value: 3.0,
                reference: 3.0,
                inverted: false,
            },
        ])
        .unwrap();

        assert!(
            (without - with).abs() < 1e-9,
            "with {with}, without {without}"
        );
    }

    #[test]
    fn utilisation_of_zero_peak_returns_none() {
        assert!(utilisation(60.0, 0.0).is_none());
    }

    #[test]
    fn utilisation_reports_percentage_of_peak() {
        assert_eq!(utilisation(50.0, 200.0), Some(25.0));
    }

    #[test]
    fn cpu_peak_is_zero_without_cores_or_clock() {
        assert_eq!(cpu_peak_gflops(0, 4000), 0.0);
        assert_eq!(cpu_peak_gflops(8, 0), 0.0);
    }

    #[test]
    fn cpu_peak_scales_with_cores_and_clock() {
        let one_core = cpu_peak_gflops(1, 1000);
        assert!(one_core > 0.0, "peak was {one_core}");
        assert_eq!(cpu_peak_gflops(4, 1000), one_core * 4.0);
        assert_eq!(cpu_peak_gflops(1, 2000), one_core * 2.0);
    }
}
