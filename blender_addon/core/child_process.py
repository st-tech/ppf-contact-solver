# File: core/child_process.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What every child process the add-on starts is given on Windows.
#
# Blender on Windows is a GUI program with no console of its own, so a console
# program it starts (netstat, taskkill, a Python, git, the solver) is given a
# NEW console window, which flashes over Blender for as long as the child runs
# and takes the keyboard focus. CREATE_NO_WINDOW runs it with no window; its
# pipes and exit code are unchanged. Other systems have no such flag, and
# subprocess refuses any non-zero creationflags there, so it is 0.
#
# addon_host_tests/_children_have_no_window_.py checks that every subprocess
# call in the add-on passes creationflags.

import os
import subprocess

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
