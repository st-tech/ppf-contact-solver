#!/bin/bash
# File: .github/workflows/scripts/release/bundles.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Name and label the bundle archives a release carries.
#
#   bundles.sh <dir> <version> [--all]
#
# <dir> holds the archives the platform builds uploaded (their `*-bundle-*`
# artifacts, merged). Each archive is given its label, and `<name>#<label>`
# lines, the form `gh release create/upload` takes, are printed on stdout,
# relative to <dir>; everything else goes to stderr. The Windows arm64 build
# cannot know the version, so its archive gets it here. With --all, every one
# of the five platforms must be present; without it, any non-empty subset will
# do (a release.yml run may build only some platforms).
# Used by release.yml and full-deploy.yml.

set -euo pipefail

USAGE="usage: bundles.sh <dir> <version> [--all]"
DIR="${1:?$USAGE}"
VERSION="${2:?$USAGE}"
ALL="${3:-}"
exec 3>&1 1>&2
NAME="ppf-contact-solver"

cd "$DIR"
if [ -f "${NAME}-windows-arm64.zip" ]; then
  mv "${NAME}-windows-arm64.zip" "${NAME}-${VERSION}-windows-arm64.zip"
fi
declare -A LABEL=(
  ["linux-x86_64.tar.gz"]="Linux (x86_64, CPU, NVIDIA or AMD driver)"
  ["linux-aarch64.tar.gz"]="Linux (aarch64, CPU or NVIDIA driver)"
  ["win64.zip"]="Windows (x86_64, CPU, NVIDIA or AMD driver)"
  ["windows-arm64.zip"]="Windows (aarch64, CPU)"
  ["macos-arm64.zip"]="macOS (aarch64, CPU or Metal)"
)
ASSETS=()
for file in "${NAME}"-*; do
  [ -f "$file" ] || continue
  matched=""
  for suffix in "${!LABEL[@]}"; do
    case "$file" in
      *"-${suffix}") matched="$suffix"; break ;;
    esac
  done
  if [ -z "$matched" ]; then
    echo "ERROR: $file matches no label row, so this release would"
    echo "       carry an asset nobody can identify. Add a row to"
    echo "       bundles.sh, or fix the name the bundler wrote."
    exit 1
  fi
  ASSETS+=("$file#${LABEL[$matched]}")
  echo "  $file"
  echo "      ${LABEL[$matched]}"
done
if [ "${#ASSETS[@]}" -eq 0 ]; then
  echo "ERROR: no archive was downloaded, so there is nothing to"
  echo "       publish. Every selected platform's build must upload"
  echo "       its bundle artifact."
  exit 1
fi
if [ "$ALL" = "--all" ]; then
  for suffix in "${!LABEL[@]}"; do
    [ -f "${NAME}-${VERSION}-${suffix}" ] \
      || { echo "ERROR: no ${NAME}-${VERSION}-${suffix}; every platform must be built"; exit 1; }
  done
fi
echo "${#ASSETS[@]} archive(s) labeled."
printf '%s\n' "${ASSETS[@]}" >&3
