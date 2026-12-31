//! Thin command-line interface for the formula renderer.
//!
//! Reads release metadata from a JSON file and writes the rendered formula to
//! an output file or stdout.

use fullahead_formula_renderer::{Metadata, render_formula};
use std::env;
use std::fs;
use std::path::PathBuf;

const USAGE: &str = "Usage: fullahead-formula-renderer --metadata <path> [--output <path>]";

/// Parsed command-line arguments for the renderer.
struct CliArgs {
    metadata: PathBuf,
    output: Option<PathBuf>,
}

/// Parses renderer arguments.
///
/// `args` excludes the program name. Returns a usage error for unknown flags,
/// missing values or a missing `--metadata` argument.
fn parse_args(mut args: impl Iterator<Item = String>) -> Result<CliArgs, String> {
    let mut metadata = None;
    let mut output = None;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--metadata" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --metadata".to_owned())?;
                metadata = Some(PathBuf::from(value));
            }
            "--output" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --output".to_owned())?;
                output = Some(PathBuf::from(value));
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    let metadata = metadata.ok_or_else(|| "missing required --metadata argument".to_owned())?;
    Ok(CliArgs { metadata, output })
}

/// Reads metadata, renders the formula and writes it to the requested output.
fn run() -> Result<(), String> {
    let args = parse_args(env::args().skip(1))?;
    let input = fs::read_to_string(&args.metadata)
        .map_err(|error| format!("cannot read '{}': {error}", args.metadata.display()))?;
    let metadata = Metadata::from_json_str(&input).map_err(|error| error.to_string())?;
    let formula = render_formula(&metadata).map_err(|error| error.to_string())?;
    match args.output {
        Some(path) => fs::write(&path, formula)
            .map_err(|error| format!("cannot write '{}': {error}", path.display())),
        None => {
            print!("{formula}");
            Ok(())
        }
    }
}

/// Entry point. Prints errors to stderr and returns exit status 1 on failure.
fn main() {
    if env::args().nth(1).as_deref() == Some("--help") {
        println!("{USAGE}");
        return;
    }
    if let Err(error) = run() {
        eprintln!("error: {error}");
        eprintln!("{USAGE}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_required_and_optional_arguments() {
        let args = parse_args(
            ["--metadata", "metadata.json", "--output", "fullahead.rb"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("arguments must parse");
        assert_eq!(args.metadata, PathBuf::from("metadata.json"));
        assert_eq!(args.output, Some(PathBuf::from("fullahead.rb")));

        let args = parse_args(
            ["--metadata", "metadata.json"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("metadata-only arguments must parse");
        assert_eq!(args.output, None);
    }

    #[test]
    fn rejects_missing_or_unknown_arguments() {
        assert!(parse_args(std::iter::empty()).is_err());
        assert!(parse_args(["--metadata"].into_iter().map(str::to_owned)).is_err());
        assert!(parse_args(["--nope"].into_iter().map(str::to_owned)).is_err());
    }
}
