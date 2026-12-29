# File: addon_host_tests/_slow_scenarios_wait_long_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Blender scenario waits for its result file for max(ctx.timeout, 90 s)
# unless it says otherwise. One whose own work takes a good part of that on an
# idle host runs past it on the gate's loaded boxes (sixteen Blenders at once,
# beside the other box steps): bl_mcp_examples_bounded builds every example
# at every corner of its box in one tick, 54 s alone, and timed out at
# 90.1 to 91.5 s in four gate runs, each passing alone. The scenario names its
# wait, a multiple of the duration the shard weights hold for it.
#
#   python -m pytest addon_host_tests/_slow_scenarios_wait_long_.py

from __future__ import annotations

import json
import re
from pathlib import Path

DEBUG = Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
DEFAULT_WAIT_S = 90.0
# A scenario that takes this long alone is a third of the default wait.
SLOW_S = 30.0
MARGIN = 3.0


def _weights() -> dict[str, float]:
    return json.loads((DEBUG / "shard_weights.json").read_text(encoding="utf-8"))["linux"]


def _wait(source: str) -> float | None:
    """The seconds the scenario's run() waits for the result: None when it
    takes the default."""
    if re.search(r"wait_blender_result\(ctx\)", source):
        return None
    literals = [float(x) for x in re.findall(r"wait_blender_result\(ctx, timeout=max\(ctx\.timeout, ([0-9.]+)\)", source)]
    named = re.search(r"^RESULT_TIMEOUT_S\s*=\s*([0-9.]+)", source, re.MULTILINE)
    if named and "RESULT_TIMEOUT_S" in source.split("def run", 1)[-1]:
        literals.append(float(named.group(1)))
    return max(literals) if literals else None


def test_a_slow_scenario_names_a_wait_with_margin():
    short = []
    for name, seconds in sorted(_weights().items()):
        path = DEBUG / "scenarios" / f"{name}.py"
        if seconds < SLOW_S or not path.exists():
            continue
        source = path.read_text(encoding="utf-8")
        if "wait_blender_result" not in source:
            continue
        wait = _wait(source)
        if wait is None:
            wait = DEFAULT_WAIT_S
        if wait < MARGIN * seconds:
            short.append((name, seconds, wait))
    assert not short, f"scenarios whose wait is under {MARGIN}x their duration: {short}"


def test_the_examples_scenario_is_weighed():
    # The scenario is registered as several shares, which together hold its cost.
    total = sum(seconds for name, seconds in _weights().items()
                if name == "bl_mcp_examples_bounded"
                or name.startswith("bl_mcp_examples_bounded_"))
    assert total >= SLOW_S
