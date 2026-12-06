#!/usr/bin/env bash
# File: .github/workflows/scripts/fetch-parallel.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Downloads one file from a CI instance in PARTS pieces at once, over one
# ec2-instance-connect tunnel per piece:
#
#     fetch-parallel.sh linux|windows USER INSTANCE_ID REMOTE_FILE LOCAL_FILE [PARTS]
#
# Needs AWS_REGION in the environment and the key at /tmp/ec2key (FETCH_KEY
# names another, for a test).
#
# WHY PIECES. A tunnel carries about 0.4 MB/s: a 620 MB Linux release archive
# took 26 minutes, a 387 MB Windows one 16 (run 46820455241), longer than the
# verification they overlap. Each `open-tunnel` is one Python process relaying
# one websocket, so several tunnels carry several times as much.
#
# THE RESULT IS CHECKED, NOT TRUSTED. The instance splits the file and reports
# its SHA-256; the pieces are joined here and the join must hash the same, or
# nothing is written to LOCAL_FILE. Any failure exits non-zero with LOCAL_FILE
# absent, and the caller then fetches the file whole the way it always has, so
# this can only make a download faster, never make one fail.
#
# AT MOST PARTS TUNNELS AT ONCE. An Instance Connect Endpoint takes 20
# connections, and in a Full Deploy every stage's instances share it, so the
# tunnel that asks for the split is closed before the pieces' open. The pieces
# are left on the instance: both callers terminate it next.

set -uo pipefail

OS="${1:?usage: fetch-parallel.sh linux|windows USER INSTANCE_ID REMOTE_FILE LOCAL_FILE [PARTS]}"
LOGIN="${2:?}"
IID="${3:?}"
SRC="${4:?}"
DST="${5:?}"
PARTS="${6:-3}"
: "${AWS_REGION:?}"

# Ports clear of the 2222 the other tunnel helpers bind.
BASE=2300
SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
    -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=6
    -i "${FETCH_KEY:-/tmp/ec2key}")
PIDS=()

say() { printf '[fetch] %s\n' "$*"; }

cleanup() {
    local pid
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    rm -f "$DST".part-* "$DST.joined"
}
trap cleanup EXIT

# open_on PORT: a tunnel bound on PORT, confirmed by the bind, as tunnel.sh does.
open_on() {
    local port="$1" attempt pid
    for attempt in 1 2 3 4 5 6; do
        aws ec2-instance-connect open-tunnel --instance-id "$IID" \
            --remote-port 22 --local-port "$port" --region "$AWS_REGION" >/dev/null 2>&1 &
        pid=$!
        sleep 5
        if nc -z localhost "$port" 2>/dev/null; then
            PIDS+=("$pid")
            return 0
        fi
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        sleep 3
    done
    say "no tunnel bound on port $port"
    return 1
}

# on PORT COMMAND: COMMAND on the instance through the tunnel on PORT.
on() {
    # shellcheck disable=SC2029 # built here, quoted for the remote shell
    ssh -p "$1" "${SSH_OPTS[@]}" "$LOGIN@localhost" "$2"
}

# The remote halves. Pieces are named FILE.part-00, -01, ... on both systems,
# and each command prints the whole file's SHA-256 last.
case "$OS" in
    linux)
        Q=$(printf '%q' "$SRC")
        SPLIT="rm -f $Q.part-* && split -n $PARTS -d -a 2 $Q $Q.part- && sha256sum $Q | cut -d' ' -f1"
        ;;
    windows)
        # Encoded, so no quoting of the path or the script reaches cmd.exe.
        ps() { printf '%s' "$1" | iconv -t UTF-16LE | base64 -w0; }
        P="${SRC//\'/\'\'}"
        SPLIT="powershell -NoProfile -EncodedCommand $(ps "
\$ErrorActionPreference = 'Stop'
\$f = '$P'; \$n = $PARTS
Remove-Item -Path (\$f + '.part-*') -ErrorAction SilentlyContinue
\$in = [IO.File]::OpenRead(\$f); \$len = \$in.Length
\$chunk = [math]::Ceiling(\$len / \$n); \$buf = New-Object byte[] (8MB)
for (\$i = 0; \$i -lt \$n; \$i++) {
    \$out = [IO.File]::Create(\$f + '.part-' + \$i.ToString('00'))
    \$left = [math]::Max(0, [math]::Min(\$chunk, \$len - \$i * \$chunk))
    while (\$left -gt 0) {
        \$r = \$in.Read(\$buf, 0, [int][math]::Min(\$buf.Length, \$left))
        if (\$r -le 0) { throw 'short read' }
        \$out.Write(\$buf, 0, \$r); \$left -= \$r
    }
    \$out.Close()
}
\$in.Close()
(Get-FileHash -LiteralPath \$f -Algorithm SHA256).Hash.ToLower()
")"
        ;;
    *)
        say "unknown system '$OS'"
        exit 2
        ;;
esac

started=$(date +%s)
open_on "$BASE" || exit 1
WANT=$(on "$BASE" "$SPLIT" | tr -d '\r' | tail -n 1)
if ! [[ "$WANT" =~ ^[0-9a-f]{64}$ ]]; then
    say "the instance did not split $SRC (answered '$WANT')"
    exit 1
fi
kill "${PIDS[0]}" 2>/dev/null || true
wait "${PIDS[0]}" 2>/dev/null || true
PIDS=()

# One tunnel and one scp per piece, all at once.
SCPS=()
for ((i = 0; i < PARTS; i++)); do
    port=$((BASE + 1 + i))
    open_on "$port" || exit 1
    part=$(printf '%s.part-%02d' "$SRC" "$i")
    scp -P "$port" "${SSH_OPTS[@]}" "$LOGIN@localhost:$part" "$(printf '%s.part-%02d' "$DST" "$i")" &
    SCPS+=($!)
done
rc=0
for pid in "${SCPS[@]}"; do
    wait "$pid" || rc=1
done
if [ "$rc" -ne 0 ]; then
    say "a piece did not arrive"
    exit 1
fi

: > "$DST.joined"
for ((i = 0; i < PARTS; i++)); do
    cat "$(printf '%s.part-%02d' "$DST" "$i")" >> "$DST.joined" || exit 1
done
GOT=$(sha256sum "$DST.joined" | cut -d' ' -f1)
if [ "$GOT" != "$WANT" ]; then
    say "the joined file hashes $GOT, the instance's $WANT"
    exit 1
fi
mv "$DST.joined" "$DST"
say "$(du -h "$DST" | cut -f1) in $PARTS pieces in $(( $(date +%s) - started )) s, SHA-256 matches"
