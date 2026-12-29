# File: addon_host_tests/_bounded_shares_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# ``bl_mcp_examples_bounded`` is dealt into shares by example name. Together the
# shares must still build every example once in B and in E, and each share must
# be registered.
#
#   python -m pytest addon_host_tests/_bounded_shares_.py

from __future__ import annotations

import sys
from pathlib import Path

DEBUG = Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
sys.path.insert(0, str(DEBUG))

from scenarios import REGISTRY  # noqa: E402
from scenarios import bl_mcp_examples_bounded as base  # noqa: E402


def test_each_share_is_registered_once():
    shares = [m for name, m in REGISTRY.items() if name.startswith("bl_mcp_examples_bounded")]
    assert sorted(m.SHARD for m in shares) == [(i, len(base.SHARDS)) for i in range(len(base.SHARDS))]


def test_every_example_is_dealt_to_one_share():
    for section, position in (("B", 1), ("E", 2)):
        entries = [e for e in base.SHARDS if section in e[0]]
        assert all(e[position] is not None for e in entries), section
        assert sum(e[position] == base.REST for e in entries) == 1, section
        named = [k for e in entries if e[position] != base.REST for k in e[position]]
        assert len(named) == len(set(named)), f"{section}: an example is built twice"


def test_each_share_makes_a_driver():
    for entry in base.SHARDS:
        compile(base._body(*entry).replace("<<", "").replace(">>", ""), "<driver>", "exec")
    for section in "ABCDE":
        assert any(section in e[0] for e in base.SHARDS), section
