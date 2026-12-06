#!/bin/bash
# File: .github/workflows/scripts/release/publish.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Publish the labeled archives as the GitHub release <version>.
#
#   publish.sh <dir> <version>
#
# The archives in <dir> are named and labeled by bundles.sh. The release is
# created on the existing tag <version> (tag.sh). If it already exists (a
# re-run), only the archives it does not carry yet, by name and size, are
# uploaded; the rest are left alone.
# Needs GH_TOKEN and GITHUB_REPOSITORY.
# Used by release.yml and full-deploy.yml.

set -euo pipefail
# Every gh command below acts on this repository.
export GH_REPO="$GITHUB_REPOSITORY"

USAGE="usage: publish.sh <dir> <version>"
DIR="${1:?$USAGE}"
VERSION="${2:?$USAGE}"

mapfile -t ASSETS < <(bash "$(dirname "$0")/bundles.sh" "$DIR" "$VERSION")
[ "${#ASSETS[@]}" -gt 0 ] || exit 1
cd "$DIR"
if gh release view "$VERSION" >/dev/null 2>&1; then
  mapfile -t PRESENT < <(
    gh release view "$VERSION" \
      --json assets \
      --jq '.assets[] | select(.state == "uploaded") | "\(.name)\t\(.size)"'
  )
  MISSING=()
  for asset in "${ASSETS[@]}"; do
    name="${asset%%#*}"
    size="$(stat -c %s "$name")"
    skip=0
    for row in "${PRESENT[@]}"; do
      [ "$row" = "$name"$'\t'"$size" ] && { skip=1; break; }
    done
    if [ "$skip" = "1" ]; then
      echo "Already published, left untouched: $name ($size bytes)"
    else
      MISSING+=("$asset")
    fi
  done
  if [ "${#MISSING[@]}" -eq 0 ]; then
    echo "Release $VERSION already carries every archive; nothing to upload."
  else
    echo "Release $VERSION exists; adding ${#MISSING[@]} archive(s) to it."
    gh release upload "$VERSION" "${MISSING[@]}"
  fi
else
  gh release create "$VERSION" \
    --verify-tag \
    --title "ZOZO's Contact Solver $VERSION" \
    --generate-notes \
    "${ASSETS[@]}"
fi
