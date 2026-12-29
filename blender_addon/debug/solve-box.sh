#!/usr/bin/env bash
# File: debug/solve-box.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Run debug/solve.py on a CPU dev box, from the host that holds the tree, and
# bring the result back:
#
#   solve-box.sh <box> <out dir> (--example KEY | --blend FILE) [solve.py options]
#
# The tree is the one this script is in. <out dir> (new or empty) receives the
# finished .blend, its data/ caches, report.json and progress.json. While it
# runs, the steps are printed here and kept in progress.json on the box. The
# exit status is solve.py's. The tree needs blender_addon/wheels, which git
# does not carry: a fresh worktree has none.
set -euo pipefail
[ $# -ge 4 ] || { sed -n '7,17p' "$0" >&2; exit 2; }
BOX=$1; OUT=$2; shift 2
[[ $BOX == *-cpu-* ]] || { echo "refused: $BOX is not a CPU box" >&2; exit 2; }
W=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
compgen -G "$W/blender_addon/wheels/*.whl" >/dev/null \
  || { echo "refused: $W/blender_addon/wheels holds no wheels; copy them from the main checkout" >&2; exit 2; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then echo "refused: $OUT is not empty" >&2; exit 2; fi
mkdir -p "$OUT"

# A .blend is sent with its caches, and named to solve.py by its path there.
ARGS=() BLEND=""
while [ $# -gt 0 ]; do
  case $1 in
    --blend) BLEND=$(readlink -f "$2"); shift 2 ;;
    --out) echo "refused: the output directory is the second argument" >&2; exit 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

NAME=$(basename "$W")
D=/data/work/solve-box/$NAME
RUN=$D/runs/$(date +%Y%m%d-%H%M%S)-$$
PY=${PPF_BOX_PYTHON:-/data/work/rigvenv/bin/python}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"

(cd "$W" && env PATH="$HOME/.cargo/bin:$PATH" CARGO_TARGET_DIR=target/cpu \
  cargo build -q --release --features cpu) || { echo "refused: cargo build of $W failed" >&2; exit 3; }
$SSH "$BOX" "mkdir -p $D/target $D/blender-user/5.2/extensions/user_default $RUN/in"
rsync -rlpc --delete -e "$SSH" --exclude .git --exclude '__pycache__' --exclude '*.pyc' \
  --exclude '/target' --exclude '/blender-user' --exclude '/runs' "$W/" "$BOX:$D/"
rsync -rlpc --delete -e "$SSH" --exclude 'release/build' --exclude 'release/deps' \
  --exclude 'release/incremental' --exclude debug "$W/target/cpu/" "$BOX:$D/target/cpu/"
$SSH "$BOX" "ln -sfn $D/blender_addon $D/blender-user/5.2/extensions/user_default/ppf_contact_solver"
if [ -n "$BLEND" ]; then
  rsync -rlp -e "$SSH" "$BLEND" "$BOX:$RUN/in/"
  stem=$(basename "${BLEND%.blend}")
  data=$(dirname "$BLEND")/data/$stem
  if [ -d "$data" ]; then
    $SSH "$BOX" "mkdir -p $RUN/in/data"
    rsync -rlp -e "$SSH" "$data" "$BOX:$RUN/in/data/"
  fi
  ARGS+=(--blend "$RUN/in/$(basename "$BLEND")")
fi

QUOTED=$(printf '%q ' "${ARGS[@]}")
echo "progress: $BOX:$RUN/out/progress.json"
status=0
$SSH "$BOX" "cd $D && env BLENDER_USER_RESOURCES=$D/blender-user/5.2 $PY -u blender_addon/debug/solve.py --out $RUN/out $QUOTED" || status=$?
rsync -rlp -e "$SSH" --exclude '/blender/probe' "$BOX:$RUN/out/" "$OUT/" \
  || { echo "the result stayed on the box: $BOX:$RUN/out" >&2; exit 4; }
echo "result: $OUT"
exit $status
