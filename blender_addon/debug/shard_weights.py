#!/usr/bin/env python3
# File: blender_addon/debug/shard_weights.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Write shard_weights.json, the durations `runtests --shard` balances on.

    python3 shard_weights.py linux   report.json [report.json ...]
    python3 shard_weights.py windows report.json [report.json ...]

Each report is a rig run's report.json (CI uploads one per shard). The
scenarios' `duration_s` replace that platform's table in shard_weights.json
beside this script; the other platform's table is kept. Only passing runs
make good weights: a scenario that failed or timed out ran for a time that
says nothing about how long it takes. Regenerate when the split drifts,
since a stale table costs balance, never coverage.
"""

import json
import os
import sys

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shard_weights.json")


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("linux", "windows"):
        print(__doc__, file=sys.stderr)
        return 2
    platform, reports = sys.argv[1], sys.argv[2:]
    durations: dict[str, float] = {}
    for path in reports:
        with open(path, encoding="utf-8") as f:
            for row in json.load(f)["results"]:
                if row.get("status") != "pass":
                    print(f"skipped {row['scenario']}: {row.get('status')}", file=sys.stderr)
                    continue
                # A scenario run more than once (--repeat) keeps its longest.
                name = row["scenario"]
                durations[name] = max(durations.get(name, 0.0), round(row["duration_s"], 1))
    if not durations:
        print("no passing scenario in the reports", file=sys.stderr)
        return 1
    table = {}
    if os.path.exists(PATH):
        with open(PATH, encoding="utf-8") as f:
            table = json.load(f)
    table[platform] = dict(sorted(durations.items()))
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1, sort_keys=True)
        f.write("\n")
    total = sum(durations.values()) / 60
    print(f"{platform}: {len(durations)} scenarios, {total:.1f} min, written to {PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
