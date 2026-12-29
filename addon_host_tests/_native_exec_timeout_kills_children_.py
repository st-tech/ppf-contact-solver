# File: _native_exec_timeout_kills_children_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A timed-out native command killed only its shell. The shell's children ran on
# holding the output pipes, so the call returned when they chose to.

import os
import sys
import time
import types

from conftest import load_addon_module

backends = load_addon_module("core.backends")


def test_a_timeout_ends_what_the_shell_started(tmp_path):
    script = tmp_path / "sleep.py"
    script.write_text("import time\ntime.sleep(30)\n")
    # The second statement keeps the shell from replacing itself with the
    # first, so the sleeper is its child.
    then = "&" if os.name == "nt" else ";"
    command = f'"{sys.executable}" "{script}" {then} echo done'
    backend = types.SimpleNamespace(_directory=str(tmp_path))
    began = time.monotonic()
    result = backends._native_exec_command(backend, command, shell=True, timeout=1)
    assert result["exit_code"] == 124
    assert time.monotonic() - began < 15
