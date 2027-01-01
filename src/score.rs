use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Committed default baseline compiled into the binary at build time.
const EMBEDDED_REFERENCE: &str = include_str!("../reference.json");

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

/// Baseline captured on one machine.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Reference {
    /// Human-readable description of the machine the baseline was captured on.
    pub hardware: String,
    /// Median of each scored component, keyed by component name.
    pub components: BTreeMap<String, f64>,
}

/// Where the baseline used for scoring comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BaselineSource {
    /// A baseline file at the given path.
    File(PathBuf),
    /// The committed `reference.json` compiled into the binary.
    Embedded,
}

impl BaselineSource {
    /// Label for the baseline source shown in the text panel.
    ///
    /// Returns the path display for file sources and
    /// `embedded reference.json` for the embedded source.
    pub fn label(&self) -> String {
        match self {
            BaselineSource::File(path) => path.display().to_string(),
            BaselineSource::Embedded => "embedded reference.json".to_string(),
        }
    }
}

/// Choose the baseline source without reading any file.
///
/// `explicit` is the `--baseline` argument and `local_exists` reports whether
/// `reference.json` exists in the working directory. Precedence is explicit
/// path, then local file, then the embedded baseline. The selected source is
/// kept even if its file later fails to read or parse.
pub fn baseline_source(explicit: Option<&Path>, local_exists: bool) -> BaselineSource {
    if let Some(path) = explicit {
        BaselineSource::File(path.to_path_buf())
    } else if local_exists {
        BaselineSource::File(PathBuf::from("reference.json"))
    } else {
        BaselineSource::Embedded
    }
}

/// Parse baseline JSON text, naming `label` in any error.
pub fn parse_reference(text: &str, label: &str) -> Result<Reference, String> {
    serde_json::from_str(text).map_err(|e| format!("cannot parse baseline {label}: {e}"))
}

/// Load and parse the baseline selected by `source`.
///
/// Reads the file for `File` sources or uses the embedded text for `Embedded`.
/// Returns a readable error when the file cannot be read or the JSON is
/// invalid; it never retries another source.
pub fn load_baseline(source: &BaselineSource) -> Result<Reference, String> {
    match source {
        BaselineSource::File(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("cannot read baseline {}: {e}", path.display()))?;
            parse_reference(&text, &path.display().to_string())
        }
        BaselineSource::Embedded => parse_reference(EMBEDDED_REFERENCE, &source.label()),
    }
}

/// Serialise a baseline to `path` with two-space indentation.
pub fn write_reference(path: &Path, reference: &Reference) -> Result<(), String> {
    let text = serde_json::to_string_pretty(reference)
        .map_err(|e| format!("cannot serialise baseline: {e}"))?;
    std::fs::write(path, text).map_err(|e| format!("cannot write baseline {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a component whose measured value is `value` times its reference.
    fn component(name: &'static str, weight: f64, value: f64, ratio: f64) -> Component {
        Component {
            name,
            weight,
            value,
            reference: value / ratio,
            inverted: false,
        }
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
            Component {
                name: "cpu_single_gflops",
                weight: 0.0,
                value: 60.0,
                reference: 60.0,
                inverted: false,
            },
            Component {
                name: "ram_read_gbs",
                weight: 0.0,
                value: 90.0,
                reference: 90.0,
                inverted: false,
            },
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
    fn explicit_baseline_overrides_local_and_embedded() {
        let source = baseline_source(Some(Path::new("custom.json")), true);
        assert_eq!(source, BaselineSource::File(PathBuf::from("custom.json")));
    }

    #[test]
    fn local_reference_overrides_embedded() {
        let source = baseline_source(None, true);
        assert_eq!(
            source,
            BaselineSource::File(PathBuf::from("reference.json"))
        );
    }

    #[test]
    fn embedded_baseline_is_selected_when_neither_exists() {
        let source = baseline_source(None, false);
        assert_eq!(source, BaselineSource::Embedded);
    }

    #[test]
    fn embedded_source_label_is_explicit() {
        assert_eq!(BaselineSource::Embedded.label(), "embedded reference.json");
    }

    #[test]
    fn file_source_label_is_the_path_display() {
        let path = Path::new("some/dir/reference.json");
        assert_eq!(
            BaselineSource::File(path.to_path_buf()).label(),
            path.display().to_string()
        );
    }

    #[test]
    fn embedded_baseline_parses_and_matches_committed_file() {
        let embedded =
            load_baseline(&BaselineSource::Embedded).expect("embedded baseline must parse");
        let committed_text =
            std::fs::read_to_string("reference.json").expect("committed reference.json must exist");
        let committed = parse_reference(&committed_text, "reference.json")
            .expect("committed reference.json must parse");

        assert_eq!(embedded.hardware, committed.hardware);
        assert_eq!(embedded.components, committed.components);
    }

    #[test]
    fn malformed_json_error_names_the_label() {
        let Err(error) = parse_reference("{ not json", "bad.json") else {
            panic!("malformed JSON must fail");
        };
        assert!(
            error.starts_with("cannot parse baseline bad.json:"),
            "error was {error}"
        );
    }

    #[test]
    fn unreadable_file_source_reports_read_error() {
        let source = BaselineSource::File(PathBuf::from("no-such-baseline-file.json"));
        let Err(error) = load_baseline(&source) else {
            panic!("missing baseline file must fail");
        };
        assert!(
            error.starts_with("cannot read baseline no-such-baseline-file.json:"),
            "error was {error}"
        );
    }
}
