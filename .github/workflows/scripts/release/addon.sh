#!/bin/bash
# File: .github/workflows/scripts/release/addon.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Publish a built Blender extension, or check it is ready to be.
#
#   addon.sh check|publish <packages dir> <tag> <manifest version> <zip>
#
# <packages dir> is what release-extension.yml builds: the zip <zip> and an
# index.json whose archive_url already names the dated release <tag>.
# `check` confirms both are there and publishes nothing. `publish` checks the
# same, then makes two releases:
#   * <tag> (addon-YYYY-MM-DD-HHMM), the immutable dated release holding the
#     zip, on a tag at $GITHUB_SHA (tag.sh); a re-run uploads the zip to it
#     again. The release names no target: GITHUB_TOKEN is refused one on a
#     commit the branch has been pushed past;
#   * addon-latest, a fixed mutable tag whose release holds only index.json,
#     replaced in place each time, giving users a permanent URL (printed at
#     the end). Its archive_url points at the dated release, so historical
#     snapshots stay installable.
# Needs GH_TOKEN, GITHUB_REPOSITORY and GITHUB_SHA to publish.
# Used by release-extension.yml and full-deploy.yml.

set -euo pipefail

USAGE="usage: addon.sh check|publish <packages dir> <tag> <version> <zip>"
MODE="${1:?$USAGE}"
DIR="${2:?$USAGE}"
TAG="${3:?$USAGE}"
VERSION="${4:?$USAGE}"
ZIP="$DIR/${5:?$USAGE}"
INDEX="$DIR/index.json"
test -f "$ZIP" || { echo "ERROR: no $ZIP"; exit 1; }
test -f "$INDEX" || { echo "ERROR: no $INDEX"; exit 1; }
ZIP_ASSET="$ZIP#Blender Extension Zip"
LATEST_NOTES="Latest add-on distribution. Tracks the most recent addon-* dated release."
NOW="$(TZ='Asia/Tokyo' date '+%Y-%m-%d %H:%M %Z')"
case "$MODE" in
  check) echo "add-on $TAG ($VERSION): $ZIP and $INDEX are in hand."; exit 0 ;;
  publish) ;;
  *) echo "$USAGE" >&2; exit 2 ;;
esac

# Every gh command below acts on this repository.
export GH_REPO="$GITHUB_REPOSITORY"

if gh release view "$TAG" >/dev/null 2>&1; then
  echo "Release $TAG exists (a re-run); uploading its zip again."
  gh release upload "$TAG" --clobber "$ZIP_ASSET"
else
  bash "$(dirname "$0")/tag.sh" create "$TAG"
  gh release create "$TAG" \
    --verify-tag \
    --title "Blender Add-on $VERSION ($TAG)" \
    --notes "manifest version: $VERSION" \
    "$ZIP_ASSET"
  echo "Created dated release $TAG"
fi

if gh release view addon-latest >/dev/null 2>&1; then
  echo "addon-latest exists; replacing index.json asset in place."
  gh release upload addon-latest "$INDEX" --clobber
  gh release edit addon-latest \
    --notes "$LATEST_NOTES Updated $NOW."
else
  echo "addon-latest does not exist; creating."
  # Drop any dangling tag from a previously deleted release so the new
  # release attaches to the current commit, not whatever the tag was
  # pointing at before.
  gh api -X DELETE "repos/${GITHUB_REPOSITORY}/git/refs/tags/addon-latest" 2>/dev/null || true
  gh release create addon-latest \
    --target "$GITHUB_SHA" \
    --title "Blender Add-on" \
    --notes "$LATEST_NOTES Created $NOW." \
    "$INDEX#Blender Extensions index"
fi
echo "Stable repo URL: https://github.com/${GITHUB_REPOSITORY}/releases/download/addon-latest/index.json"
