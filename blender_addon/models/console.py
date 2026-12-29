# File: console.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Console message queue singleton.
# Extracted from ui/console.py to break core/ → ui/ dependency.

import os

from datetime import datetime
from threading import Lock

import bpy  # pyright: ignore
from ..i18n.text import english, iface_

from .groups import get_addon_data, has_addon_data


# (path, is a folder) -> (time.monotonic() of the probe, its failure or ""),
# Windows only. The panel
# asks log_path_refusal on every redraw of the Debug panel, and a probe there
# creates a file, which real-time antivirus scans; a verdict is reused for
# this long.
_WINDOWS_PROBE_SECONDS = 2.0
_windows_probes: dict[tuple[str, bool], tuple[float, str]] = {}


def _write_failure(path: str, folder: bool) -> str:
    """Why no line could be appended to the file *path*, or no file made in
    the existing *folder* path, or "" when it could.

    ``os.access`` answers from the permission bits on POSIX. On Windows it
    reads only the read-only attribute, which a folder never carries, so a
    folder the account may not write (C:\\Program Files, a share with a
    deny entry) and a file another process holds were reported writable:
    the path was accepted and every line failed. There the system is asked
    by doing it: the file is opened to append, writing nothing, or a file is
    made in the folder and removed, and its refusal is the answer.
    """
    if os.name != "nt":
        if os.access(path, os.W_OK | (os.X_OK if folder else 0)):
            return ""
        return iface_("permission denied")
    import time

    now = time.monotonic()
    held = _windows_probes.get((path, folder))
    if held is not None and now - held[0] < _WINDOWS_PROBE_SECONDS:
        return held[1]
    failure = ""
    try:
        if folder:
            import tempfile

            with tempfile.TemporaryFile(dir=path):
                pass
        else:
            with open(path, "a", encoding="utf-8"):
                pass
    except OSError as e:
        failure = e.strerror or str(e)
    # A verdict older than the window is never read again: drop them, or a
    # client that names a new path each call grows the table for good.
    for key in [k for k, (at, _) in _windows_probes.items()
                if now - at >= _WINDOWS_PROBE_SECONDS]:
        del _windows_probes[key]
    _windows_probes[(path, folder)] = (now, failure)
    return failure


def log_path_refusal(path: str) -> str:
    """Why no console line could be appended to *path*, or "" when one could.

    The Debug panel shows it under the Log Path field and
    set_console_log_path refuses with it, so both judge a destination alike.
    An empty path is file logging switched off.
    """
    if not path:
        return ""
    if path.startswith("//"):
        return iface_(
            "The log path does not expand Blender's \"//\" prefix; give an "
            "absolute path"
        )
    if not os.path.isabs(path):
        # The writer opens the path as it stands, so a relative one (and a
        # "~", which nothing expands) lands in whatever folder Blender was
        # started in: "~/x.log" made a folder named "~" there.
        return iface_(
            "The log path is not absolute, so it would be written in the "
            "folder Blender was started in; give an absolute path: {path}"
        ).format(path=path)
    if os.path.isdir(path):
        return iface_("The log path is a folder: {path}").format(path=path)
    if os.path.exists(path):
        failure = _write_failure(path, folder=False)
    else:
        parent = os.path.dirname(os.path.abspath(path))
        while not os.path.exists(parent):
            above = os.path.dirname(parent)
            if above == parent:
                # The top of the path is not there either: a drive letter or
                # a network share that does not exist. On Windows
                # dirname("Z:\\") is "Z:\\", so this walk never ended there.
                return iface_("The log path cannot be written: {path}").format(
                    path=path
                )
            parent = above
        if not os.path.isdir(parent):
            return iface_("The log path lies under a file: {path}").format(
                path=parent
            )
        failure = _write_failure(parent, folder=True)
    if failure:
        return iface_("The log path cannot be written: {path}").format(
            path=f"{path} ({failure})"
        )
    return ""


# The longest console line kept whole. Blender's Text.write is quadratic in the
# length of the line it writes into (a 400 000 character line takes a second, a
# 5 MB one four minutes of the main thread), and the console is read line by
# line, so one line from a remote command or an echoed value could freeze the
# interface. A longer line is cut and says how much was left out.
MAX_CONSOLE_LINE_CHARS = 4000


def limit_line(line: str) -> str:
    """*line* itself, or its first MAX_CONSOLE_LINE_CHARS characters followed
    by a note of how many were left out."""
    if len(line) <= MAX_CONSOLE_LINE_CHARS:
        return line
    left = len(line) - MAX_CONSOLE_LINE_CHARS
    return f"{line[:MAX_CONSOLE_LINE_CHARS]} ... [{left} more characters not shown]"


class Console:
    """Class to manage the console text editor."""

    def __init__(self):
        from ..core.utils import get_category_name

        self.console_name = get_category_name()
        self.messages = []
        self.lock = Lock()
        self._reported = set()
        # The log export failure last shown, so one cause is one line.
        self._log_failure = ""

    def get_or_create(self):
        """Get or create the console text object."""
        console_text = bpy.data.texts.get(self.console_name)
        if not console_text:
            console_text = bpy.data.texts.new(self.console_name)
        return console_text

    def show(self, last_lines=10):
        """Show the console in a new or existing window and scroll to the last `last_lines` lines."""
        console_text = self.get_or_create()

        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if (
                    area.type == "TEXT_EDITOR"
                    and area.spaces.active.text == console_text
                ):
                    area.spaces.active.top = max(
                        0, len(console_text.lines) - last_lines
                    )
                    return

        if bpy.app.background:
            raise RuntimeError(
                "The console window cannot be opened: Blender is running "
                "with --background, which has no window to show it in"
            )
        bpy.ops.wm.window_new()
        new_window = bpy.context.window_manager.windows[-1]
        for area in new_window.screen.areas:
            if area.type != "TEXT_EDITOR":
                area.type = "TEXT_EDITOR"
            area.spaces.active.show_line_numbers = True
            area.spaces.active.show_syntax_highlight = False
            area.spaces.active.text = console_text
            area.spaces.active.top = max(0, len(console_text.lines) - last_lines)

    def write(self, message, timestamp=True):
        """Add a message to the queue.

        The console is a log, read on the panel and by get_console_lines over
        MCP alike, and its lines are English: a message made for the panel
        (``i18n.text``) is written as its English.
        """
        message = english(message)
        with self.lock:
            if timestamp:
                timestamp_str = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
                for line in message.splitlines():
                    if line:
                        self.messages.append(f"{timestamp_str} {limit_line(line)}")
            else:
                self.messages.append(
                    "\n".join(limit_line(line) for line in message.split("\n"))
                )

    def write_once(self, message):
        """Add a message unless this exact message was already written.

        For a cause that a redraw or a poll meets on every call: it is
        reported when it first appears, not once per redraw.
        """
        message = english(message)
        with self.lock:
            if message in self._reported:
                return
            self._reported.add(message)
        self.write(message)

    def forget_reported(self):
        """Let :meth:`write_once` write the messages it already wrote."""
        with self.lock:
            self._reported.clear()

    def process_messages(self):
        """Write messages to the console text."""
        with self.lock:
            if self.messages:
                console_text = self.get_or_create()
                addon_data = get_addon_data(bpy.context.scene)
                state = getattr(addon_data, "state", None) if addon_data else None
                log_path = getattr(state, "log_file_path", "") if state else ""
                messages = self.messages
                self.messages = []
                for message in messages:
                    console_text.write(f"{message}\n")
                if log_path:
                    # One open for the whole batch: every close of a written
                    # file is a scan under real-time antivirus protection, so
                    # opening per message multiplies that cost by the batch.
                    try:
                        if log_path.startswith("//") or not os.path.isabs(log_path):
                            # Held to log_path_refusal's rule: a .blend saved
                            # with such a path must not write into the folder
                            # Blender happened to start in, nor "//x" at the
                            # root of the file system.
                            raise OSError(log_path_refusal(log_path))
                        log_dir = os.path.dirname(log_path)
                        if log_dir and not os.path.exists(log_dir):
                            os.makedirs(log_dir, exist_ok=True)

                        with open(log_path, "a", encoding="utf-8") as f:
                            for message in messages:
                                f.write(f"{message}\n")
                        self._log_failure = ""
                    except Exception as e:
                        # Shown in the console itself, which is where the
                        # lines that did not reach the file are read.
                        failure = iface_(
                            "Console log export failed: {error}"
                        ).format(error=e)
                        if failure != self._log_failure:
                            self._log_failure = failure
                            console_text.write(english(failure) + "\n")
                else:
                    self._log_failure = ""
            self._trim()

    def _trim(self):
        """Drop the oldest lines past Max Console Lines. Run on every flush,
        not only one that wrote: lowering the setting must bound the text at
        once, with no message to come."""
        console_text = bpy.data.texts.get(self.console_name)
        if console_text is None or not has_addon_data(bpy.context.scene):
            return
        max_lines = get_addon_data(bpy.context.scene).state.max_console_lines + 1
        if len(console_text.lines) > max_lines:
            new_content = "\n".join(
                line.body for line in console_text.lines[-max_lines:]
            )
            console_text.clear()
            console_text.from_string(new_content)


console = Console()
