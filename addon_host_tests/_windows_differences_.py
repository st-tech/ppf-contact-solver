# File: addon_host_tests/_windows_differences_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Places where the MCP server and what it reaches behave differently on
# Windows, checked on Linux by standing ``ntpath`` and a Windows ``netstat``
# transcript in for the real thing. Nothing here runs a socket or a process of
# Windows; a difference that needs one is listed in the pass report as not
# checkable from here.
#
#   A. a log path on a drive or share that does not exist ends the walk up to
#      its first existing folder (it looped forever on Windows, in the panel's
#      draw as well as in set_console_log_path);
#   B. delete_log_file compares paths as the system spells them;
#   C. the netstat reader finds a listener whose state column is translated;
#   D. the HTTP server sets no SO_REUSEADDR on Windows.

from __future__ import annotations

import ntpath
import subprocess
import sys
import threading
import types

from conftest import load_addon_module


def _within(seconds, fn):
    """The result of ``fn()``, or the string "hung" if it has not ended."""
    box = []
    worker = threading.Thread(target=lambda: box.append(fn()), daemon=True)
    worker.start()
    worker.join(seconds)
    return box[0] if box else "hung"


def _windows_os(existing=()):
    """A stand-in for ``os`` whose path module is ntpath and whose disk holds
    only *existing* (normalized by ntpath)."""
    present = {ntpath.normcase(ntpath.normpath(p)) for p in existing}

    def exists(path):
        return ntpath.normcase(ntpath.normpath(path)) in present

    path = types.SimpleNamespace(
        exists=exists,
        isdir=exists,
        dirname=ntpath.dirname,
        abspath=ntpath.abspath,
        isabs=ntpath.isabs,
    )
    # name stays "posix": on "nt" the writability of what is found is asked
    # of the real disk by making a file there (bl_mcp_user_paths_refused_
    # cleanly H covers that on Windows); these tests are about the walk.
    return types.SimpleNamespace(path=path, access=lambda *_a: True, W_OK=2, X_OK=1,
                                 name="posix")


def test_log_path_on_a_missing_drive_is_refused_not_looped(monkeypatch):
    console = load_addon_module("models.console")
    for text in ("Z:\\logs\\ppf.log", "\\\\nohost\\share\\logs\\ppf.log"):
        monkeypatch.setattr(console, "os", _windows_os())
        answer = _within(5, lambda: console.log_path_refusal(text))
        assert answer != "hung", text
        assert "cannot be written" in answer, (text, answer)


def test_log_path_under_an_existing_drive_is_accepted(monkeypatch):
    console = load_addon_module("models.console")
    monkeypatch.setattr(console, "os", _windows_os(existing=["C:\\", "C:\\Users"]))
    answer = _within(5, lambda: console.log_path_refusal("C:\\Users\\a\\b\\ppf.log"))
    assert answer == ""


def test_same_path_follows_the_system():
    helpers = load_addon_module("mcp.handlers._helpers")
    same = helpers.same_path
    assert same("C:/Logs/a.txt", "c:\\logs\\A.txt", ntpath)
    assert same("C:\\Logs\\\\a.txt", "C:\\Logs\\.\\a.txt", ntpath)
    assert not same("C:\\Logs\\a.txt", "C:\\Logs\\b.txt", ntpath)
    assert not same("C:\\Logs\\a.txt", "D:\\Logs\\a.txt", ntpath)
    # Where case counts, it still does.
    assert not same("/tmp/A.txt", "/tmp/a.txt")
    assert same("/tmp//a.txt", "/tmp/./a.txt")
    assert not same("/tmp/a.txt", "")


_NETSTAT = """
Active Connections

  Proto  Local Address          Foreign Address        State           PID
  TCP    0.0.0.0:8080           0.0.0.0:0              {listening}       4321
  TCP    0.0.0.0:80800          0.0.0.0:0              {listening}       9999
  TCP    127.0.0.1:8080         127.0.0.1:50000        {established}   4321
  TCP    [::]:8080              [::]:0                 {listening}       4322
  TCP    127.0.0.1:50000        127.0.0.1:8080         {established}   777
"""


def _listeners(monkeypatch, listening):
    kill = load_addon_module("core.server_kill")
    text = _NETSTAT.format(listening=listening, established="ESTABLISHED")
    monkeypatch.setattr(kill.os, "name", "nt")
    monkeypatch.setattr(
        kill.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=text, stderr=""),
    )
    return kill.find_local_listener_pids(8080)


def test_netstat_listener_is_found_in_english(monkeypatch):
    assert _listeners(monkeypatch, "LISTENING") == [4321, 4322]


def test_netstat_listener_is_found_when_the_state_is_translated(monkeypatch):
    assert _listeners(monkeypatch, "ABHOEREN") == [4321, 4322]


def test_http_server_reuses_an_address_only_off_windows():
    http = load_addon_module("mcp.http_handler")
    assert http.reuse_address_allowed("win32") is False
    assert http.reuse_address_allowed("linux") is True
    assert http.reuse_address_allowed("darwin") is True
    assert http.reuse_address_allowed(None) is (sys.platform != "win32")


def test_http_server_binds_with_the_platform_choice(monkeypatch):
    import socket

    http = load_addon_module("mcp.http_handler")
    seen = {}
    for allowed in (False, True):
        monkeypatch.setattr(http, "reuse_address_allowed", lambda *_: allowed)
        server = http.MCPHTTPServer(("127.0.0.1", 0), None)
        try:
            seen[allowed] = server.socket.getsockopt(
                socket.SOL_SOCKET, socket.SO_REUSEADDR
            )
        finally:
            server.server_close()
    assert seen[False] == 0
    assert seen[True] != 0


def test_trailing_separators_keep_a_root():
    connection = load_addon_module("core.connection")
    strip = connection.trim_root
    # E: is the working directory of drive E; E:\ is its root.
    assert strip("E:\\") == "E:\\"
    assert strip("E:/") == "E:/"
    assert strip("E:\\ppf\\") == "E:\\ppf"
    assert strip("E:\\ppf\\\\") == "E:\\ppf"
    assert strip("\\\\host\\share\\") == "\\\\host\\share"
    assert strip("\\\\host\\share\\ppf\\") == "\\\\host\\share\\ppf"
    assert strip("") == ""
    assert strip("/") == "/"
    assert strip("/opt/ppf/") == "/opt/ppf"


# What a localized Windows console tool writes into a pipe: bytes in the
# console's OEM code page, never UTF-8. The stand-in for ``subprocess.run``
# decodes them the way the real one does, with the encoding the call names;
# a call that names none (text=True) reads them as UTF-8, as Blender does.
_OEM = {"fr": "cp850", "de": "cp850", "ja": "cp932", "ja-chcp65001": "cp932"}
# What each console writes: its OEM code page, except one switched to UTF-8
# with chcp, whose bytes the OEM codec does not all hold.
_WRITTEN = {**_OEM, "ja-chcp65001": "utf-8"}

_TASKKILL_SAID = {
    "fr": "Opération réussie : le processus avec PID {pid} a été arrêté.",
    "de": "ERFOLGREICH: Der Prozess mit PID {pid} wurde beendet. Größe: ü",
    "ja": "成功: PID {pid} のプロセスは強制終了されました。",
}
_TASKKILL_SAID["ja-chcp65001"] = _TASKKILL_SAID["ja"]

_LISTENING_SAID = {"fr": "ÉCOUTE", "de": "ABHÖREN", "ja": "LISTENING",
                   "ja-chcp65001": "LISTENING"}
_ESTABLISHED_SAID = {"fr": "ÉTABLI", "de": "HERGESTELLT", "ja": "ESTABLISHED",
                     "ja-chcp65001": "ESTABLISHED"}


def _localized_console(monkeypatch, kill, language):
    """Make *kill* see a Windows whose console tools speak *language*.

    The first netstat shows the listeners on 8080, every later one none (the
    kill took them). Returns the list of commands run.
    """
    oem = _OEM[language]
    ran = []

    def run(args, **kwargs):
        ran.append(list(args))
        if args[0] == "netstat":
            first = sum(1 for cmd in ran if cmd[0] == "netstat") == 1
            text = _NETSTAT.format(
                listening=_LISTENING_SAID[language],
                established=_ESTABLISHED_SAID[language],
            ) if first else "\nActive Connections\n"
        else:
            text = _TASKKILL_SAID[language].format(pid=args[-1])
        raw = text.encode(_WRITTEN[language])
        encoding = kwargs.get("encoding")
        if encoding is None and not (kwargs.get("text") or kwargs.get("universal_newlines")):
            out = raw
        else:
            # "oem" is the Windows-only name of the console code page.
            out = raw.decode(oem if encoding == "oem" else (encoding or "utf-8"),
                             kwargs.get("errors") or "strict")
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    monkeypatch.setattr(kill.os, "name", "nt")
    monkeypatch.setattr(kill.subprocess, "run", run)
    return ran


def test_localized_netstat_and_taskkill_are_read(monkeypatch):
    kill = load_addon_module("core.server_kill")
    for language in ("fr", "de", "ja", "ja-chcp65001"):
        ran = _localized_console(monkeypatch, kill, language)
        report = kill.kill_local_server(8080)
        assert report.checked, (language, report)
        assert report.killed == (4321, 4322), (language, report)
        assert report.survivors == (), (language, report)
        assert report.error == "", (language, report)
        assert ["taskkill", "/F", "/T", "/PID", "4321"] in ran, language


def test_install_reads_a_python_child_that_prints_a_non_ascii_path(
    monkeypatch, tmp_path
):
    """A Python whose output is a pipe writes in the locale's encoding, which
    on Windows is an ANSI code page (cp932 in Japan), and ensurepip prints its
    temporary folder, under the user's own, on every run. The child here is
    given that encoding the way Windows gives it, through its environment."""
    import pytest

    if sys.platform == "win32":
        pytest.skip("the stand-in interpreter is a POSIX script")
    module = load_addon_module("core.module")
    child = tmp_path / "python"
    child.write_text(
        f"#!{sys.executable}\n"
        "print('Looking in links: C:\\\\Users\\\\安藤\\\\AppData\\\\Local\\\\Temp\\\\tmp1')\n",
        encoding="utf-8",
    )
    child.chmod(0o755)
    record = {
        "lock": threading.Lock(), "installing": False, "result": None, "error": "",
    }
    monkeypatch.setenv("PYTHONIOENCODING", "cp932")
    monkeypatch.setattr(module.sys, "executable", str(child))
    monkeypatch.setattr(module, "_install_state", lambda: record)
    monkeypatch.setattr(module, "get_install_target", lambda: str(tmp_path / "modules"))
    module.install_module(["nothing_to_install"])
    for _ in range(600):
        with record["lock"]:
            if not record["installing"]:
                break
        threading.Event().wait(0.05)
    assert record["result"] is True, record["error"]


def test_local_command_output_is_read_as_written(monkeypatch):
    """A command run through the Windows Native backend writes in the console's
    code page (cmd's own commands, most console tools) or in UTF-8 (the solver,
    Python, git); either reads back as the text it was."""
    import codecs

    backends = load_addon_module("core.backends")
    # "oem" exists only on Windows; Japanese Windows' OEM code page stands in.
    def search(name):
        return codecs.lookup("cp932") if name == "oem" else None

    codecs.register(search)
    monkeypatch.setattr(backends, "os", types.SimpleNamespace(name="nt"))
    volume = " ドライブ C のボリューム ラベルがありません。"
    backend = types.SimpleNamespace(_directory=None)
    try:
        for written in ("cp932", "utf-8"):
            script = (f"import sys; sys.stdout.buffer.write({volume!r}"
                      f".encode({written!r}))")
            answer = backends._native_exec_command(
                backend, [sys.executable, "-c", script], timeout=60)
            assert answer["exit_code"] == 0, answer
            assert answer["stdout"] == [volume], (written, answer)
    finally:
        codecs.unregister(search)


def test_notebook_project_name_splits_on_both_separators():
    # Export took "blender-export\tree.ipynb" typed on Windows: the project
    # name fell back to the whole text, and Delete named the notebook so too.
    jupyter = load_addon_module("core.notebook_path")
    name = jupyter.notebook_project_name
    assert name("blender-export/tree.ipynb") == "tree"
    assert name("blender-export\\tree.ipynb") == "tree"
    assert name("a\\b/c.ipynb") == "c"
    assert name("tree.ipynb") == "tree"
    # only the final suffix goes, and only exactly as ".ipynb"
    assert name("my.ipynb.notes.ipynb") == "my.ipynb.notes"
    assert name("x.ipynb.bak") == "x.ipynb.bak"
    assert name("Notes.Ipynb") == "Notes.Ipynb"
    assert name("tree") == "tree"
    assert name("") == ""
    assert name("dir\\") == "" and name("dir/") == ""


def test_capture_file_names_refuse_what_a_windows_name_cannot_hold():
    # A pin's capture file is named after its vertex group. ':' makes a hidden
    # NTFS stream of another file, '\' a folder, the rest are refused by the
    # file system; the Linux mapping is unchanged.
    names = load_addon_module("core.capture_names")
    for ok in ("hold", "left arm", "a/b", "a.b", "über", "a-b_c"):
        assert names.pin_anim_name_refusal(ok, "win32") == ""
    for bad in ("a:b", "a\\b", "a*", "a?", 'a"b', "a<b", "a>b", "a|b", "a\nb"):
        why = names.pin_anim_name_refusal(bad, "win32")
        assert why and f"'{bad}'" in why, bad
    for bad in ("a:b", "a\\b", "a*", "a|b"):
        assert names.pin_anim_name_refusal(bad, "linux") == ""
        assert names.pin_anim_name_refusal(bad, "darwin") == ""


def test_pins_whose_names_differ_only_in_case_share_a_capture_file_on_windows_and_macos():
    names = load_addon_module("core.capture_names")
    for platform in ("win32", "darwin"):
        assert names.same_capture_file("Edge", "edge", platform)
        assert names.same_capture_file("a b", "A_B", platform)
        assert not names.same_capture_file("Edge", "Edges", platform)
    assert not names.same_capture_file("Edge", "edge", "linux")
    # Each file system's own rule: NTFS upper-cases a unit at a time, APFS folds
    # in full and ignores the normal form.
    assert not names.same_capture_file("stra\u00dfe", "strasse", "win32")
    assert names.same_capture_file("stra\u00dfe", "strasse", "darwin")
    assert names.same_capture_file("caf\u00e9", "cafe\u0301", "darwin")
    assert not names.same_capture_file("caf\u00e9", "cafe\u0301", "win32")
    assert names.same_capture_file("\u00e9", "\u00c9", "win32")
    assert names.same_capture_file("a b", "a_b", "linux")
    # NTFS's table holds the basic plane only: Deseret "\U00010428" and
    # "\U00010400" are two files there, as they are on Linux.
    assert not names.same_capture_file("\U00010428", "\U00010400", "win32")
    assert names.same_capture_file("ǅ", "ǆ", "win32")
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "blender_addon"
    assert "same_capture_file(name, vg_name)" in (root / "core/pc2.py").read_text(encoding="utf-8")


def test_every_capture_entry_asks_the_name_rule():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "blender_addon"
    assert "pin_anim_name_refusal" in (root / "ui/dynamics/pin_capture_ops.py").read_text(encoding="utf-8")
    rename = (root / "core/pin_rename.py").read_text(encoding="utf-8")
    assert "rename_name_refusal(new_name, has_pin_anim_pc2(obj, vg_name))" in rename


def test_windows_write_probes_do_not_pile_up(monkeypatch, tmp_path):
    # Each path asked about kept its verdict for good; the verdict is read for
    # two seconds only, so a client naming a new path every call grew the table.
    import time as time_module

    console = load_addon_module("models.console")
    monkeypatch.setattr(console, "os", types.SimpleNamespace(
        name="nt", path=console.os.path, access=console.os.access,
        W_OK=2, X_OK=1))
    clock = [1000.0]
    monkeypatch.setattr(time_module, "monotonic", lambda: clock[0])
    console._windows_probes.clear()
    for n in range(40):
        console._write_failure(str(tmp_path / f"log{n}.txt"), False)
        clock[0] += 5.0
    assert len(console._windows_probes) <= 2, len(console._windows_probes)
    console._windows_probes.clear()


def test_rename_refuses_a_windows_name_only_for_a_pin_with_a_capture():
    names = load_addon_module("core.capture_names")
    # '::' is the pin identifier convention: a pin without a capture takes it.
    for name in ("x::y", "a:b", "a*", "a\\b"):
        assert names.rename_name_refusal(name, False, "win32") == ""
    why = names.rename_name_refusal("x::y", True, "win32")
    assert why and "'x::y'" in why
    assert names.rename_name_refusal("x::y", True, "linux") == ""
    assert names.rename_name_refusal("ok name", True, "win32") == ""
