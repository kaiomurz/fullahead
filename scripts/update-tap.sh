#!/usr/bin/env bash
# Update Formula/fullahead.rb in the Homebrew tap repository.
#
# Usage: scripts/update-tap.sh <formula-file> [tap-remote]
#
# Parameters:
#   formula-file  Rendered formula to commit as Formula/fullahead.rb.
#   tap-remote    Git remote for the tap; defaults to the GitHub tap URL.
#
# Returns exit status 0 when the formula is already current or the commit was
# pushed, and non-zero with a message on stderr for invalid input, a missing
# HOMEBREW_TAP_TOKEN for an HTTPS remote, or a Git failure.

set -euo pipefail

usage() {
  echo "Usage: scripts/update-tap.sh <formula-file> [tap-remote]" >&2
}

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  usage
  exit 1
fi

formula_file="$1"
tap_remote="${2:-https://github.com/kaiomurz/homebrew-tap.git}"

if [ ! -f "$formula_file" ]; then
  echo "error: formula file '$formula_file' does not exist" >&2
  exit 1
fi

if [[ "$tap_remote" == https://* ]]; then
  if [ -z "${HOMEBREW_TAP_TOKEN:-}" ]; then
    echo "error: HOMEBREW_TAP_TOKEN must be set for an https:// tap remote" >&2
    exit 1
  fi
  remote_host="${tap_remote#https://}"
  remote_host="${remote_host%%/*}"
  if [ -z "$remote_host" ]; then
    echo "error: could not determine the host for tap remote '$tap_remote'" >&2
    exit 1
  fi
  basic_auth="$(printf 'x-access-token:%s' "$HOMEBREW_TAP_TOKEN" | base64 | tr -d '\n')"
  export GIT_CONFIG_COUNT=1
  export GIT_CONFIG_KEY_0="http.https://${remote_host}/.extraheader"
  export GIT_CONFIG_VALUE_0="AUTHORIZATION: basic ${basic_auth}"
  unset basic_auth remote_host
fi

workdir="$(mktemp -d)"
cleanup() {
  rm -rf "$workdir"
}
trap cleanup EXIT

git clone --quiet "$tap_remote" "$workdir"
mkdir -p "$workdir/Formula"
cp "$formula_file" "$workdir/Formula/fullahead.rb"
git -C "$workdir" add -- Formula/fullahead.rb

if git -C "$workdir" diff --cached --quiet; then
  echo "Formula is already up to date; no commit created."
  exit 0
fi

staged_paths="$(git -C "$workdir" diff --cached --name-only)"
if [ "$staged_paths" != "Formula/fullahead.rb" ]; then
  echo "error: refusing to commit unexpected staged paths: $staged_paths" >&2
  exit 1
fi

git -C "$workdir" \
  -c user.name="github-actions[bot]" \
  -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
  commit --quiet -m "Update fullahead formula"
git -C "$workdir" push --quiet origin HEAD
echo "Updated Formula/fullahead.rb in the tap."
