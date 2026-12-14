# File: addon_host_tests/_sharded_scenarios_partition_the_sweep_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A rig scenario runs on GitHub Actions, so a long sweep is registered as
# several scenarios, each running its share of the cases
# (``_fuzz_lib.shard``). A set whose shares are not all there, or two shares at
# one position, would leave cases of the sweep that no scenario runs, with
# every check green. This pins the set: the base scenario holds position 0 of
# N, ``<base>_part2`` to ``_partN`` hold positions 1 to N-1, every one is
# registered and declares what the base declares, and the library deals the
# items so that the shares are disjoint and together are all of them.
#
#   python -m pytest addon_host_tests/_sharded_scenarios_partition_the_sweep_.py

from __future__ import annotations

import re
from pathlib import Path

SCENARIOS = (Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
             / "scenarios")
FLAGS = re.compile(r"^(NEEDS_BLENDER|NEEDS_EVENT_LOOP|PLATFORMS|BACKENDS|NOT_PARALLELIZABLE|ON_DEMAND) = .*$",
                   re.MULTILINE)
SHARD = re.compile(r"^SHARD = \((\d+), (\d+)\)$", re.MULTILINE)


# A split scenario is named <base>_<word><N>, N from 2.
SHARE_WORD = "part"


def _sets() -> dict[str, int]:
    out = {}
    for path in sorted(SCENARIOS.glob("bl_*.py")):
        tail = path.stem.rsplit("_", 1)[-1]
        if tail.startswith(SHARE_WORD) and tail[len(SHARE_WORD):].isdigit():
            continue
        found = SHARD.search(path.read_text(encoding="utf-8"))
        if found:
            assert found.group(1) == "0", f"{path.name}: the base holds position 0"
            out[path.stem] = int(found.group(2))
    return out


def test_there_are_sharded_scenarios():
    assert _sets()


def test_every_set_has_all_its_shares_once():
    registry = (SCENARIOS / "__init__.py").read_text(encoding="utf-8")
    for base, count in _sets().items():
        base_flags = FLAGS.findall((SCENARIOS / f"{base}.py").read_text(encoding="utf-8"))
        for position in range(1, count):
            name = f"{base}_{SHARE_WORD}{position + 1}"
            path = SCENARIOS / f"{name}.py"
            assert path.exists(), f"{name} is missing"
            text = path.read_text(encoding="utf-8")
            assert SHARD.search(text).groups() == (str(position), str(count)), name
            assert FLAGS.findall(text) == base_flags, f"{name} declares other flags than {base}"
            assert f'"{name}": {name},' in registry, f"{name} is not registered"
        assert not (SCENARIOS / f"{base}_{SHARE_WORD}{count + 1}.py").exists(), (
            f"{base} has more shares than its {count}")


def test_the_shares_are_disjoint_and_together_every_item():
    source = (SCENARIOS / "_fuzz_lib.py").read_text(encoding="utf-8")
    start = source.index("def shard(items):")
    end = source.index("def first_shard():")
    for count in (1, 2, 5, 12, 16, 36):
        shares = []
        for position in range(count):
            cfg = {"shard": (position, count)}
            namespace = {"CFG": cfg}
            exec(source[start:end], namespace)
            shares.append(namespace["shard"](list(range(100))))
        flat = [x for share in shares for x in share]
        assert sorted(flat) == list(range(100)), count
        assert all(shares), count


def test_there_is_one_example_share_per_example_script():
    # bl_blender_examples builds each script of examples/blender once, in the
    # share at the script's position of the sorted list.
    scripts = sorted((Path(__file__).resolve().parents[1] / "examples" / "blender").glob("*.py"))
    assert _sets()["bl_blender_examples"] == len(scripts)
