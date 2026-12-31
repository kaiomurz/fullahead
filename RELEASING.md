# Releasing fullahead

This checklist covers the external setup and ordered steps for cutting a release
that publishes `fullahead` to crates.io and updates the Homebrew formula.

## Release preconditions

Complete these external actions before the first release.

| ID | Action | Owner | Needed by | Notes |
| --- | --- | --- | --- | --- |
| E1 | Create the public repository `kaiomurz/homebrew-tap`. | Agent | Before the tap update can be tested | The tap must be public, otherwise every user needs `HOMEBREW_GITHUB_API_TOKEN` before `brew install` works. |
| E2 | Initialise the tap with a README so it has a default branch. | Agent | Before the first tag | An empty repository has no branch for the formula commit. This is performed with E1. |
| E3 | Create a fine-grained personal access token: resource owner `kaiomurz`; repository access "Only select repositories" → `kaiomurz/homebrew-tap`; repository permission `Contents: Read and write`; `Metadata: Read-only` is added automatically. Grant nothing else. | User | Before the first tag | Browser-only; GitHub has no API for token generation. Suggested name `fullahead-homebrew-tap`. |
| E4 | Store that token as the repository secret `HOMEBREW_TAP_TOKEN` in `kaiomurz/fullahead` under Settings → Secrets and variables → Actions. | User | Before the first tag | Never share the secret value with the agent. |
| E5 | Confirm that the tap repository and the `HOMEBREW_TAP_TOKEN` secret both exist. | User | Before the first tag | Without either, the tap-update job fails. |
| E6 | Set the `Cargo.toml` version to a value above the published `0.1.0`, currently planned as `1.0.0`, and tag that exact version as `v1.0.0`. | User | Before the first release | `fullahead` 0.1.0 already exists on crates.io. The tag must equal the `Cargo.toml` version exactly, and `Cargo.toml` must hold valid semver, so `v1.0` fails the check against `1.0.0`. The version bump itself is outside this feature's scope. |
| E7 | Rotate `HOMEBREW_TAP_TOKEN` before it expires. | User | Ongoing | An expired token fails the tap-update job. Fine-grained tokens expire, so this is a recurring duty. |
| E8 | After the first release, perform the post-release check: on macOS and Linux run `brew install kaiomurz/tap/fullahead` followed by `fullahead --help`. | User | After the first release | This cannot run inside the feature workflow because the workflow must not run CI/CD. |
| E9 | Nothing is required for Windows or Intel macOS beyond a working Rust toolchain. | n/a | n/a | `cargo install fullahead` already works from crates.io, and the Windows compile gate is pipeline-side only. |
| E10 | Confirm that the `CARGO_REGISTRY_TOKEN` repository secret exists and is valid in `kaiomurz/fullahead`. | User | Before the first tag | The tag-driven crates.io publish has very likely never run. The agent cannot read repository secrets. |

## Version and tag rules

- Ensure this feature is merged to `master`, so the new pipeline exists in the
  tagged commit. The feature must be merged before the planned `v1.0.0` tag if
  that release is to exercise the new pipeline.
- Set `Cargo.toml` to a valid semver version above the last published version
  (`0.1.0`). The planned first release is `1.0.0`.
- Create the tag `v<version>` on the version-bump commit and push it. The tag
  text must equal the `Cargo.toml` version exactly after the leading `v`.
- Any `v*` tag triggers the release pipeline, including tags with a pre-release
  suffix such as `v0.2.0-rc1`. Pre-release tags therefore reach Homebrew users as
  the installed version; this is accepted knowingly.
- The pipeline fails before publishing anything when the tag version and the
  `Cargo.toml` version do not match.

## Ordered release steps

| Order | Step | Related action or requirement |
| --- | --- | --- |
| 1 | Ensure this feature is merged to `master`, so the new pipeline exists in the tagged commit. | Merge-order constraint |
| 2 | Ensure `kaiomurz/homebrew-tap` exists, is public, and has a default branch. | E1, E2 |
| 3 | Ensure `HOMEBREW_TAP_TOKEN` exists, has not expired, and is scoped to `Contents: Read and write` on that tap repository only. | E3, E4, E7 |
| 4 | Ensure `CARGO_REGISTRY_TOKEN` exists and is valid. | E10 |
| 5 | Set the `Cargo.toml` version to the release version: valid semver, above the last published version. Planned value `1.0.0`. | E6, R7 |
| 6 | Optional local pre-check: render the formula from the intended metadata and run `brew audit --strict` and `brew style` on it. | R11, AC7 |
| 7 | Commit the version bump. | E6 |
| 8 | Create the tag `v<version>` on that commit and push it. The tag text must equal the `Cargo.toml` version exactly. | E6, R10 |
| 9 | Let the pipeline run: version check, three binary builds, release asset upload, Windows compile gate, formula render and lint, crates.io publish, then the tap update. | R3, R4, R7, R11, R12, R14 |
| 10 | On macOS and Linux run `brew install kaiomurz/tap/fullahead` followed by `fullahead --help`. On Windows run `cargo install fullahead`. | E8, AC12 |
| 11 | If the binaries uploaded but the tap update failed, re-run only the failed job. Do not delete or move the tag or the existing release assets. | NFR4 |

## Pipeline order

The release workflow runs these jobs in order:

- `prepare` validates the tag against `Cargo.toml`, runs formatting, Clippy,
  workspace tests and the release build, then ensures the GitHub Release exists.
- `build` runs the three-platform matrix for `aarch64-apple-darwin`,
  `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`, packages each
  binary as `fullahead-<tag>-<triple>.tar.gz` and uploads it to the release
  without `--clobber`.
- `windows` compiles the release binary on `windows-latest`.
- `formula` downloads the three published assets, computes their SHA-256
  checksums, renders the formula, checks the tag version, validates the Ruby
  syntax, runs `brew audit --strict` and `brew style`, and uploads the formula
  artifact. A lint failure stops the pipeline before publish and tap update.
- `publish` publishes the crate to crates.io exactly once, after all binary
  builds and the Windows compile gate succeed.
- `tap` runs `scripts/update-tap.sh` with `HOMEBREW_TAP_TOKEN` to commit only
  `Formula/fullahead.rb` to `kaiomurz/homebrew-tap`.

## Post-release checks and recovery

- On macOS and Linux, run `brew install kaiomurz/tap/fullahead` followed by
  `fullahead --help`.
- On Windows, run `cargo install fullahead`.
- If the binaries uploaded but the tap update failed, re-run only the failed tap
  job. Do not delete or move the tag or the existing release assets.
- Rotate `HOMEBREW_TAP_TOKEN` before it expires. An expired or missing token
  fails the tap-update job.

## Operational notes

- The Windows compile gate first executes in CI; it cannot be tested on a
  maintainer machine before the first tag.
- The runner labels `macos-15`, `ubuntu-22.04` and `ubuntu-22.04-arm` sit inside
  GitHub deprecation windows and will need revisiting around 2027. The Linux
  glibc floor is 2.35, matching Homebrew on Linux's own floor.
- The post-publish `brew install` smoke test is not part of the pipeline.
