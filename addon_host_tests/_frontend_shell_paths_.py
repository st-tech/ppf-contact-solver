# File: addon_host_tests/_frontend_shell_paths_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A full path on a cmd.exe command line has its %NAME% expanded even inside
# quotes, so the frontend gives a shell no path on Windows. The one shell left
# is bash running the launcher on Unix (the command of
# `solver_subprocess_command`, tested in ppf-cts-core).
#
#   python -m pytest addon_host_tests/_frontend_shell_paths_.py

from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def test_only_the_unix_launcher_goes_through_a_shell():
    found = [path.name for path in sorted(FRONTEND.glob("*.py"))
             for _ in range(path.read_text(encoding="utf-8").count("shell=True"))]
    assert found == ["_session_.py"]
    text = (FRONTEND / "_session_.py").read_text(encoding="utf-8")
    assert text.index("else:", text.index('platform.system() == "Windows":  # Windows')) < text.index("shell=True")
