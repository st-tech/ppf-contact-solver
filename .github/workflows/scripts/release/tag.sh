#!/bin/bash
# File: .github/workflows/scripts/release/tag.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The release's version tag, which must name this run's commit.
#
#   tag.sh create  <version>   create it at $GITHUB_SHA, or accept it if it
#                              already names $GITHUB_SHA (a re-run)
#   tag.sh confirm <version>   fail unless it exists and names $GITHUB_SHA
#
# Two commits cannot share one version, so a tag of that name at any other
# commit is an error either way. An annotated tag is followed to its commit.
# Needs GH_TOKEN, GITHUB_REPOSITORY and GITHUB_SHA (GITHUB_REF_NAME for the log).
# Used by release.yml and full-deploy.yml.

set -euo pipefail

USAGE="usage: tag.sh create|confirm <version>"
MODE="${1:?$USAGE}"
VERSION="${2:?$USAGE}"
case "$MODE" in create|confirm) ;; *) echo "$USAGE" >&2; exit 2 ;; esac

is_sha() { case "$1" in *[!0-9a-f]*|"") return 1 ;; esac; [ "${#1}" -eq 40 ]; }

# The commit the tag names, or nothing when there is no such tag.
tagged_commit() {
  local existing points_at
  existing=$(gh api "repos/${GITHUB_REPOSITORY}/git/ref/tags/$VERSION" \
      --jq '.object.sha' 2>/dev/null) || return 0
  is_sha "$existing" || { echo "ERROR: the ref lookup answered '$existing', not a sha" >&2; exit 1; }
  if points_at=$(gh api "repos/${GITHUB_REPOSITORY}/git/tags/$existing" \
      --jq '.object.sha' 2>/dev/null); then
    is_sha "$points_at" || { echo "ERROR: the tag object answered '$points_at', not a sha" >&2; exit 1; }
  else
    points_at="$existing"
  fi
  echo "$points_at"
}

POINTS_AT="$(tagged_commit)"
case "$MODE" in
  create)
    if [ -z "$POINTS_AT" ]; then
      HEAD_NOW="$(gh api "repos/$GITHUB_REPOSITORY/branches/${GITHUB_REF_NAME:-}" --jq .commit.sha 2>/dev/null || echo unknown)"
      echo "creating tag $VERSION at $GITHUB_SHA (${GITHUB_REF_NAME:-the branch} is at $HEAD_NOW)"
      gh api -X POST "repos/${GITHUB_REPOSITORY}/git/refs" \
        -f ref="refs/tags/$VERSION" -f sha="$GITHUB_SHA" --jq '.ref + " -> " + .object.sha'
    elif [ "$POINTS_AT" = "$GITHUB_SHA" ]; then
      echo "Tag $VERSION already exists at $GITHUB_SHA."
    else
      echo "ERROR: tag $VERSION already exists and names $POINTS_AT, not this run's $GITHUB_SHA."
      echo "       Two commits cannot share one version. Re-dispatch to stamp a new one."
      exit 1
    fi
    ;;
  confirm)
    [ -n "$POINTS_AT" ] \
      || { echo "ERROR: tag $VERSION does not exist; it is created at the run's start"; exit 1; }
    [ "$POINTS_AT" = "$GITHUB_SHA" ] \
      || { echo "ERROR: tag $VERSION names $POINTS_AT, not this run's $GITHUB_SHA"; exit 1; }
    echo "Tag $VERSION names $GITHUB_SHA."
    ;;
esac
