//! Pure renderer for the fullahead Homebrew formula.
//!
//! The renderer maps release metadata for three supported target triples to a
//! deterministic formula. Validation happens before any formula text is built.

use std::fmt;

/// macOS arm64 target triple.
pub const TARGET_MACOS_ARM64: &str = "aarch64-apple-darwin";
/// Linux x86_64 target triple.
pub const TARGET_LINUX_X86_64: &str = "x86_64-unknown-linux-gnu";
/// Linux arm64 target triple.
pub const TARGET_LINUX_ARM64: &str = "aarch64-unknown-linux-gnu";

/// Required target triples in their fixed formula order.
pub const REQUIRED_TARGETS: [&str; 3] =
    [TARGET_MACOS_ARM64, TARGET_LINUX_X86_64, TARGET_LINUX_ARM64];

const FORMULA_DESC: &str = "Full system performance monitor — CPU, GPU, RAM";
const HOMEPAGE: &str = "https://github.com/kaiomurz/fullahead";
const LICENSE: &str = "MIT";

/// One release asset entry from the release metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    /// Target triple the asset was built for.
    pub target: String,
    /// Public download URL for the asset.
    pub url: String,
    /// SHA-256 checksum of the asset as 64 hexadecimal characters.
    pub sha256: String,
}

/// Input metadata needed to render one formula.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metadata {
    /// Release version without a leading `v`.
    pub version: String,
    /// Assets attached to the release.
    pub assets: Vec<Asset>,
}

/// Errors produced by metadata parsing or formula rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    /// The metadata JSON could not be parsed or had the wrong shape.
    InvalidMetadata(String),
    /// The release version was empty or was not valid SemVer.
    InvalidVersion(String),
    /// A required target was absent from the metadata.
    MissingTarget(String),
    /// A required target appeared more than once.
    DuplicateTarget(String),
    /// A required target had a checksum that was not 64 hex characters.
    InvalidChecksum { target: String, value: String },
}

impl fmt::Display for RenderError {
    /// Formats the error for a CLI or test reader.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMetadata(message) => {
                write!(formatter, "invalid release metadata: {message}")
            }
            Self::InvalidVersion(version) => {
                write!(formatter, "invalid release version '{version}'")
            }
            Self::MissingTarget(target) => {
                write!(formatter, "missing required target '{target}'")
            }
            Self::DuplicateTarget(target) => {
                write!(formatter, "duplicate required target '{target}'")
            }
            Self::InvalidChecksum { target, value } => write!(
                formatter,
                "invalid sha256 '{value}' for target '{target}': expected 64 hex characters"
            ),
        }
    }
}

impl std::error::Error for RenderError {}

impl Metadata {
    /// Parses release metadata from a JSON document.
    ///
    /// `input` is the complete JSON text. Returns [`RenderError::InvalidMetadata`]
    /// when the document is not valid JSON or does not match the metadata shape.
    pub fn from_json_str(input: &str) -> Result<Self, RenderError> {
        let value: serde_json::Value = serde_json::from_str(input)
            .map_err(|error| RenderError::InvalidMetadata(error.to_string()))?;
        let object = value
            .as_object()
            .ok_or_else(|| RenderError::InvalidMetadata("root must be an object".into()))?;
        let version = object
            .get("version")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| RenderError::InvalidMetadata("version must be a string".into()))?
            .to_owned();
        let asset_values = object
            .get("assets")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| RenderError::InvalidMetadata("assets must be an array".into()))?;
        let mut assets = Vec::with_capacity(asset_values.len());
        for (index, asset_value) in asset_values.iter().enumerate() {
            let asset_object = asset_value.as_object().ok_or_else(|| {
                RenderError::InvalidMetadata(format!("assets[{index}] must be an object"))
            })?;
            let field = |name: &str| -> Result<String, RenderError> {
                asset_object
                    .get(name)
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        RenderError::InvalidMetadata(format!(
                            "assets[{index}].{name} must be a string"
                        ))
                    })
            };
            assets.push(Asset {
                target: field("target")?,
                url: field("url")?,
                sha256: field("sha256")?,
            });
        }
        Ok(Self { version, assets })
    }
}

/// Renders the Homebrew formula for `metadata`.
///
/// `metadata` must contain exactly one asset for each target in
/// [`REQUIRED_TARGETS`] with a 64-character hexadecimal SHA-256 checksum, and a
/// valid SemVer version. Returns deterministic formula text ending in a newline,
/// or a [`RenderError`] when validation fails.
pub fn render_formula(metadata: &Metadata) -> Result<String, RenderError> {
    if !is_valid_semver(&metadata.version) {
        return Err(RenderError::InvalidVersion(metadata.version.clone()));
    }

    let mut selected = Vec::with_capacity(REQUIRED_TARGETS.len());
    for target in REQUIRED_TARGETS {
        let mut matches = metadata
            .assets
            .iter()
            .filter(|asset| asset.target == target);
        let asset = matches
            .next()
            .ok_or_else(|| RenderError::MissingTarget(target.to_owned()))?;
        if matches.next().is_some() {
            return Err(RenderError::DuplicateTarget(target.to_owned()));
        }
        if !is_sha256_hex(&asset.sha256) {
            return Err(RenderError::InvalidChecksum {
                target: target.to_owned(),
                value: asset.sha256.clone(),
            });
        }
        selected.push(asset);
    }

    let macos = selected[0];
    let linux_x86_64 = selected[1];
    let linux_arm64 = selected[2];
    Ok(format!(
        "class Fullahead < Formula\n\
         \x20 desc \"{FORMULA_DESC}\"\n\
         \x20 homepage \"{HOMEPAGE}\"\n\
         \x20 license \"{LICENSE}\"\n\
         \n\
         \x20 on_macos do\n\
         \x20   on_arm do\n\
         \x20     url \"{macos_url}\"\n\
         \x20     sha256 \"{macos_sha}\"\n\
         \x20   end\n\
         \x20 end\n\
         \n\
         \x20 on_linux do\n\
         \x20   on_intel do\n\
         \x20     url \"{linux_x86_64_url}\"\n\
         \x20     sha256 \"{linux_x86_64_sha}\"\n\
         \x20   end\n\
         \x20   on_arm do\n\
         \x20     url \"{linux_arm64_url}\"\n\
         \x20     sha256 \"{linux_arm64_sha}\"\n\
         \x20   end\n\
         \x20 end\n\
         \n\
         \x20 def install\n\
         \x20   bin.install \"fullahead\"\n\
         \x20 end\n\
         \n\
         \x20 test do\n\
         \x20   system bin/\"fullahead\", \"--version\"\n\
         \x20 end\n\
         end\n",
        macos_url = macos.url,
        macos_sha = macos.sha256,
        linux_x86_64_url = linux_x86_64.url,
        linux_x86_64_sha = linux_x86_64.sha256,
        linux_arm64_url = linux_arm64.url,
        linux_arm64_sha = linux_arm64.sha256,
    ))
}

/// Checks whether `value` is a 64-character hexadecimal SHA-256 string.
fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Checks whether `value` follows Semantic Versioning 2.0.0.
fn is_valid_semver(value: &str) -> bool {
    if value.is_empty() {
        return false;
    }
    let (without_build, build) = match value.split_once('+') {
        Some((version, build)) => (version, Some(build)),
        None => (value, None),
    };
    if let Some(build) = build
        && !valid_identifiers(build, true)
    {
        return false;
    }
    let (core, prerelease) = match without_build.split_once('-') {
        Some((core, prerelease)) => (core, Some(prerelease)),
        None => (without_build, None),
    };
    if let Some(prerelease) = prerelease
        && !valid_identifiers(prerelease, false)
    {
        return false;
    }
    valid_core(core)
}

/// Checks the `MAJOR.MINOR.PATCH` numeric part of SemVer 2.0.0.
fn valid_core(core: &str) -> bool {
    let parts: Vec<&str> = core.split('.').collect();
    parts.len() == 3
        && parts.iter().all(|part| {
            !part.is_empty()
                && part.bytes().all(|byte| byte.is_ascii_digit())
                && (part == &"0" || !part.starts_with('0'))
        })
}

/// Checks dot-separated prerelease or build identifiers.
///
/// `numeric_leading_zero` allows leading zeros in all-numeric identifiers, which
/// SemVer permits only in build metadata.
fn valid_identifiers(value: &str, numeric_leading_zero: bool) -> bool {
    !value.is_empty()
        && value.split('.').all(|identifier| {
            if identifier.is_empty()
                || !identifier
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            {
                return false;
            }
            if numeric_leading_zero || !identifier.bytes().all(|byte| byte.is_ascii_digit()) {
                return true;
            }
            identifier == "0" || !identifier.starts_with('0')
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MACOS_SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const LINUX_X86_SHA: &str = "2222222222222222222222222222222222222222222222222222222222222222";
    const LINUX_ARM_SHA: &str = "3333333333333333333333333333333333333333333333333333333333333333";

    /// Builds complete metadata with distinct URLs and checksums.
    fn metadata() -> Metadata {
        Metadata {
            version: "0.2.0".into(),
            assets: vec![
                Asset {
                    target: TARGET_MACOS_ARM64.into(),
                    url: "https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-aarch64-apple-darwin.tar.gz".into(),
                    sha256: MACOS_SHA.into(),
                },
                Asset {
                    target: TARGET_LINUX_X86_64.into(),
                    url: "https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-x86_64-unknown-linux-gnu.tar.gz".into(),
                    sha256: LINUX_X86_SHA.into(),
                },
                Asset {
                    target: TARGET_LINUX_ARM64.into(),
                    url: "https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-aarch64-unknown-linux-gnu.tar.gz".into(),
                    sha256: LINUX_ARM_SHA.into(),
                },
            ],
        }
    }

    #[test]
    fn renders_complete_formula_without_a_template() {
        let rendered = render_formula(&metadata()).expect("metadata must render");
        assert_eq!(
            rendered,
            "class Fullahead < Formula\n  desc \"Full system performance monitor — CPU, GPU, RAM\"\n  homepage \"https://github.com/kaiomurz/fullahead\"\n  license \"MIT\"\n\n  on_macos do\n    on_arm do\n      url \"https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-aarch64-apple-darwin.tar.gz\"\n      sha256 \"1111111111111111111111111111111111111111111111111111111111111111\"\n    end\n  end\n\n  on_linux do\n    on_intel do\n      url \"https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-x86_64-unknown-linux-gnu.tar.gz\"\n      sha256 \"2222222222222222222222222222222222222222222222222222222222222222\"\n    end\n    on_arm do\n      url \"https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-aarch64-unknown-linux-gnu.tar.gz\"\n      sha256 \"3333333333333333333333333333333333333333333333333333333333333333\"\n    end\n  end\n\n  def install\n    bin.install \"fullahead\"\n  end\n\n  test do\n    system bin/\"fullahead\", \"--version\"\n  end\nend\n"
        );
    }

    #[test]
    fn rendering_is_deterministic() {
        let first = render_formula(&metadata()).expect("first render must succeed");
        let second = render_formula(&metadata()).expect("second render must succeed");
        assert_eq!(first.as_bytes(), second.as_bytes());
    }

    #[test]
    fn emits_each_input_checksum() {
        let rendered = render_formula(&metadata()).expect("metadata must render");
        assert!(rendered.contains(&format!("sha256 \"{MACOS_SHA}\"")));
        assert!(rendered.contains(&format!("sha256 \"{LINUX_X86_SHA}\"")));
        assert!(rendered.contains(&format!("sha256 \"{LINUX_ARM_SHA}\"")));
    }

    #[test]
    fn changing_one_checksum_changes_only_that_checksum() {
        let original = render_formula(&metadata()).expect("original must render");
        let mut changed_metadata = metadata();
        changed_metadata.assets[1].sha256 =
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into();
        let changed = render_formula(&changed_metadata).expect("changed must render");
        assert_ne!(original, changed);
        assert!(original.contains(&format!("sha256 \"{LINUX_X86_SHA}\"")));
        assert!(!changed.contains(&format!("sha256 \"{LINUX_X86_SHA}\"")));
        assert!(changed.contains(&format!("sha256 \"{MACOS_SHA}\"")));
        assert!(changed.contains(&format!("sha256 \"{LINUX_ARM_SHA}\"")));
    }

    #[test]
    fn missing_required_target_is_rejected() {
        let mut incomplete = metadata();
        incomplete
            .assets
            .retain(|asset| asset.target != TARGET_LINUX_ARM64);
        assert_eq!(
            render_formula(&incomplete),
            Err(RenderError::MissingTarget(TARGET_LINUX_ARM64.into()))
        );
    }

    #[test]
    fn duplicate_required_target_is_rejected() {
        let mut duplicated = metadata();
        duplicated.assets.push(duplicated.assets[0].clone());
        assert_eq!(
            render_formula(&duplicated),
            Err(RenderError::DuplicateTarget(TARGET_MACOS_ARM64.into()))
        );
    }

    #[test]
    fn invalid_checksum_is_rejected() {
        for bad_value in [
            "abc",
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        ] {
            let mut invalid = metadata();
            invalid.assets[0].sha256 = bad_value.into();
            assert_eq!(
                render_formula(&invalid),
                Err(RenderError::InvalidChecksum {
                    target: TARGET_MACOS_ARM64.into(),
                    value: bad_value.into(),
                })
            );
        }
    }

    #[test]
    fn empty_and_invalid_versions_are_rejected() {
        for bad_version in ["", "1.2", "01.2.3", "1.2.3-", "1.2.3+", "v1.2.3"] {
            let mut invalid = metadata();
            invalid.version = bad_version.into();
            assert_eq!(
                render_formula(&invalid),
                Err(RenderError::InvalidVersion(bad_version.into()))
            );
        }
    }

    #[test]
    fn accepts_prerelease_and_build_versions() {
        for version in ["0.2.0-rc1", "1.0.0-alpha.1+build.5", "2.0.0+001"] {
            let mut valid = metadata();
            valid.version = version.into();
            assert!(render_formula(&valid).is_ok(), "{version} must be valid");
        }
    }

    #[test]
    fn parses_json_metadata_and_reports_malformed_documents() {
        let json = r#"{
            "version": "0.2.0",
            "assets": [
                {"target": "aarch64-apple-darwin", "url": "https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-aarch64-apple-darwin.tar.gz", "sha256": "1111111111111111111111111111111111111111111111111111111111111111"},
                {"target": "x86_64-unknown-linux-gnu", "url": "https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-x86_64-unknown-linux-gnu.tar.gz", "sha256": "2222222222222222222222222222222222222222222222222222222222222222"},
                {"target": "aarch64-unknown-linux-gnu", "url": "https://github.com/kaiomurz/fullahead/releases/download/v0.2.0/fullahead-v0.2.0-aarch64-unknown-linux-gnu.tar.gz", "sha256": "3333333333333333333333333333333333333333333333333333333333333333"}
            ]
        }"#;
        assert_eq!(
            Metadata::from_json_str(json).expect("valid JSON"),
            metadata()
        );
        assert!(matches!(
            Metadata::from_json_str("{}"),
            Err(RenderError::InvalidMetadata(_))
        ));
        assert!(matches!(
            Metadata::from_json_str("["),
            Err(RenderError::InvalidMetadata(_))
        ));
    }
}
