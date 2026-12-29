# File: reload_server.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import contextlib
import importlib
import json
import socket
import sys
import threading
import traceback

from typing import Any, Optional

import bpy  # pyright: ignore

from ..models.defaults import DEFAULT_MCP_PORT, DEFAULT_RELOAD_PORT

_reload_server_instance: Optional["ReloadServer"] = None


def _cleanup_stale_servers(port: int) -> None:
    """Find and stop any orphaned ReloadServer instances holding the port."""
    import gc
    gc.collect()
    for obj in gc.get_objects():
        try:
            if (type(obj).__name__ == "ReloadServer"
                    and getattr(obj, "socket", None) is not None
                    and getattr(obj, "port", None) == port):
                obj.running = False
                with contextlib.suppress(OSError):
                    obj.socket.shutdown(socket.SHUT_RDWR)
                with contextlib.suppress(OSError):
                    obj.socket.close()
                obj.socket = None
                if getattr(obj, "thread", None):
                    obj.thread.join(timeout=1.0)
                    obj.thread = None
        except Exception:
            pass


def _resolve_addon_names() -> tuple[str, set[str], str, set[str]]:
    """Resolve the addon module names needed to reload it.

    Returns (short_addon_id, possible_addon_names, actual_addon_name,
    purge_prefixes). Works whether the addon is loaded legacy-style
    (``ppf_contact_solver.*``) or via the extension system
    (``bl_ext.<vendor>.ppf_contact_solver.*``). Depends only on ``__name__``
    (which resolves to this module inside reload_server.py), ``bpy.context``,
    and ``sys.modules``, so it stands alone as a free function and can be
    shared by perform_reload and _reload_phase1_disable."""
    current_module = __name__
    parts = current_module.split(".")

    # Derive the short addon id (leaf package name), independent of
    # whether the addon is loaded legacy-style (``ppf_contact_solver.*``)
    # or via the extension system (``bl_ext.<vendor>.ppf_contact_solver.*``).
    if parts[0] == "bl_ext" and len(parts) >= 3:
        short_addon_id = parts[2]
        bl_ext_prefix = ".".join(parts[:3])
    else:
        short_addon_id = parts[0]
        bl_ext_prefix = None

    # Collect every plausible addon-module name.
    possible_addon_names: set[str] = {short_addon_id}
    if bl_ext_prefix:
        possible_addon_names.add(bl_ext_prefix)

    # Also accept whatever Blender currently lists in preferences that
    # *ends* with the short addon id, so the extension alias is picked
    # up even when the reload server itself is imported via the legacy
    # path (or vice versa).
    enabled_modules = [a.module for a in bpy.context.preferences.addons]
    for mod in enabled_modules:
        if mod == short_addon_id or mod.endswith("." + short_addon_id):
            possible_addon_names.add(mod)

    # Pick the name that Blender actually has registered. Prefer the
    # longest (most specific) match.
    actual_addon_name = None
    for candidate in sorted(possible_addon_names, key=len, reverse=True):
        if candidate in enabled_modules:
            actual_addon_name = candidate
            break
    if not actual_addon_name:
        # Nothing in preferences matched. That is the normal state when
        # Blender was started with ``--addons <name>``: the extension is
        # enabled for the session but never listed in
        # ``preferences.addons``, which is the only place the loop above
        # can look. Fall back to the ``bl_ext`` prefix this very module is
        # loaded under, because that name is importable by construction:
        # the code deciding it is running from inside it. The bare short id
        # is a last resort and need not resolve to anything, so preferring
        # it here hands ``addon_enable`` a name that raises ModuleNotFound
        # and leaves the addon disabled.
        actual_addon_name = bl_ext_prefix or short_addon_id

    # Prefixes we must purge from sys.modules. Includes the resolved
    # addon name PLUS any alias seen in sys.modules so both legacy and
    # bl_ext namespaces are flushed together.
    purge_prefixes: set[str] = {actual_addon_name}
    for mod_name in list(sys.modules):
        mod_parts = mod_name.split(".")
        if mod_parts[0] == short_addon_id:
            purge_prefixes.add(short_addon_id)
        elif (
            mod_parts[0] == "bl_ext"
            and len(mod_parts) >= 3
            and mod_parts[2] == short_addon_id
        ):
            purge_prefixes.add(".".join(mod_parts[:3]))

    return short_addon_id, possible_addon_names, actual_addon_name, purge_prefixes


class ReloadServer:
    #: How long a reload waits for Blender's main thread, in seconds, and how
    #: long a full reload waits for each of its two halves.
    reload_wait_s = 30.0
    full_reload_wait_s = 60.0

    def __init__(self, port: int = DEFAULT_RELOAD_PORT):
        self.port = port
        self.socket = None
        self.running = False
        self.thread = None
        # Why the last start() could not listen, for the caller to report.
        self.start_error: Optional[str] = None
        # Track one-shot main-thread timers scheduled by _dispatch so
        # ``stop()`` can cancel any that haven't fired yet. If we don't,
        # a pending reload phase fires into a half-torn-down module.
        self._pending_timers: list = []

    def _schedule(self, fn, first_interval: float) -> None:
        """Schedule a main-thread timer and remember it for stop().

        ``fn`` is wrapped in a self-removing closure so the entry drops out
        of ``self._pending_timers`` once the one-shot timer fires; otherwise
        every reload/execute/start_mcp/trigger would leak a dead reference
        that only ``stop()`` ever clears. The same wrapper object is both
        registered and tracked, so ``stop()`` can still cancel an unfired
        one. Mirrors the effect_runner.py self-removal pattern."""
        def _wrapper():
            # Remove before calling fn so a raising fn still leaves the list
            # clean; guard in case stop() already cleared it.
            try:
                self._pending_timers.remove(_wrapper)
            except ValueError:
                pass
            return fn()
        # Persistent: a file loaded before it fires would drop a reload half
        # way, with the add-on left disabled.
        bpy.app.timers.register(
            _wrapper, first_interval=first_interval, persistent=True)
        self._pending_timers.append(_wrapper)

    def start(self):
        """Start TCP listener for reload packets and Python code execution"""
        global _reload_server_instance

        if self.running:
            return

        # Kill any stale instances left from a previous module reload
        _cleanup_stale_servers(self.port)

        if self.socket:
            with contextlib.suppress(OSError):
                self.socket.close()
            self.socket = None

        try:
            from .connection import _port_is_in_use

            # Windows lets the loopback bind below succeed beside another
            # program's listener on 0.0.0.0, so a taken port is asked of
            # both addresses first, as the MCP server's Start does.
            if _port_is_in_use(self.port):
                raise OSError(f"port {self.port} is held by another program")
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # POSIX only: on Windows SO_REUSEADDR means binding beside a
            # socket already bound, not passing TIME_WAIT (the split
            # socket.create_server makes).
            if sys.platform != "win32":
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind(("localhost", self.port))
            self.socket.listen(4)
            self.socket.settimeout(1.0)
            self.running = True

            self.thread = threading.Thread(target=self._listen, daemon=True)
            self.thread.start()

            _reload_server_instance = self
            print(f"Reload server listening on TCP port {self.port}")

        except Exception as e:
            print(f"Failed to start reload server: {e}")
            self.start_error = str(e)
            self.running = False
            if self.socket:
                with contextlib.suppress(OSError):
                    self.socket.close()
                self.socket = None

    def stop(self):
        """Stop the reload server"""
        global _reload_server_instance

        self.running = False
        # Cancel any unfired reload-phase timers so they can't call into
        # an unregistered/freed module state after stop() returns.
        for fn in self._pending_timers:
            if bpy.app.timers.is_registered(fn):
                try:
                    bpy.app.timers.unregister(fn)
                except ValueError:
                    pass
        self._pending_timers.clear()
        if self.socket:
            with contextlib.suppress(OSError):
                self.socket.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                self.socket.close()
            self.socket = None
        if self.thread:
            self.thread.join(timeout=2.0)
            self.thread = None

        _reload_server_instance = None
        print("Reload server stopped")

    def _listen(self):
        """Accept TCP connections"""
        while self.running:
            try:
                if self.socket is None:
                    break
                try:
                    conn, addr = self.socket.accept()
                except socket.timeout:
                    continue
                threading.Thread(
                    target=self._handle_connection,
                    args=(conn, addr),
                    daemon=True,
                ).start()
            except Exception as e:
                if self.running:
                    print(f"Reload server error: {e}")

    def _handle_connection(self, conn: socket.socket, addr):
        """Handle a single TCP connection: read request, dispatch, send reply."""
        try:
            conn.settimeout(10.0)
            chunks = []
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                # Try to parse — if valid JSON we have the full message
                try:
                    json.loads(b"".join(chunks))
                    break
                except json.JSONDecodeError:
                    continue

            raw = b"".join(chunks).decode("utf-8")
            if not raw:
                return

            try:
                packet = json.loads(raw)
            except json.JSONDecodeError:
                self._send(conn, {"error": f"Invalid JSON: {raw[:200]}"})
                return

            if not isinstance(packet, dict) or "command" not in packet:
                self._send(conn, {"error": "Missing 'command' key"})
                return

            print(f"Debug server: {packet.get('command')} from {addr}")
            self._dispatch(packet, conn)

        except Exception as e:
            if self.running:
                print(f"Connection handler error: {e}")
            self._send(conn, {"error": str(e)})
        finally:
            with contextlib.suppress(OSError):
                conn.close()

    def _send(self, conn: socket.socket, message: dict):
        """Send a JSON response over TCP."""
        try:
            data = json.dumps(message).encode("utf-8")
            conn.sendall(data)
        except Exception:
            pass

    def _on_main_thread(self, work, timeout: float) -> str:
        """Run *work* on Blender's main thread, waiting *timeout* seconds.

        "done" when it ran, "running" when it is still running, and
        "not run" when the main thread never took it up (an MCP call or an
        operator held it): it is then called off, so a client told it timed
        out can send it again without it running twice.
        """
        claim = threading.Lock()
        started = threading.Event()
        done = threading.Event()
        called_off = False

        def _run():
            with claim:
                if called_off:
                    return
                started.set()
            try:
                work()
            finally:
                done.set()

        self._schedule(_run, 0.1)
        if done.wait(timeout=timeout):
            return "done"
        with claim:
            if not started.is_set():
                called_off = True
                return "not run"
        return "done" if done.is_set() else "running"

    def _timeout_error(self, what: str, outcome: str, timeout: float) -> str:
        if outcome == "not run":
            return (f"{what} timed out ({timeout}s): Blender's main thread was "
                    "busy, so it was not run")
        return f"{what} timed out ({timeout}s) and is still running"

    def _dispatch(self, packet: dict[str, Any], conn: socket.socket):
        """Route command to handler."""
        command = packet.get("command")

        if command == "reload":
            # Run on main thread and wait so we can report real errors
            # rather than blindly returning "ok" before perform_reload runs.
            result_holder: dict[str, Any] = {}

            def _run_reload():
                try:
                    self.perform_reload()
                    result_holder["status"] = "ok"
                except Exception as exc:
                    result_holder["status"] = "error"
                    result_holder["error"] = str(exc)
                    traceback.print_exc()

            outcome = self._on_main_thread(_run_reload, self.reload_wait_s)
            if outcome == "done":
                self._send(conn, {**result_holder, "command": "reload"})
            else:
                self._send(conn, {
                    "status": "error",
                    "error": self._timeout_error(
                        "Reload", outcome, self.reload_wait_s),
                })

        elif command == "execute":
            python_code = packet.get("code", "")
            if not python_code:
                self._send(conn, {"error": "No code provided"})
                return
            exec_timeout = packet.get("timeout", 30.0)
            # Checked before the code is scheduled: a wait that raised after
            # it would answer an error for code that then ran.
            if (isinstance(exec_timeout, bool)
                    or not isinstance(exec_timeout, (int, float))
                    or not 0 <= exec_timeout <= threading.TIMEOUT_MAX):
                self._send(conn, {"error": "'timeout' must be a number of seconds"})
                return
            result_holder = {}

            def _run():
                result_holder.update(self._execute_python_code(python_code))

            outcome = self._on_main_thread(_run, exec_timeout)
            if outcome == "done":
                self._send(conn, result_holder)
            else:
                self._send(conn, {
                    "error": self._timeout_error("Execution", outcome, exec_timeout)
                })

        elif command == "start_mcp":
            port = packet.get("port", DEFAULT_MCP_PORT)
            result_holder = {}

            def _run():
                result_holder.update(self._start_mcp_server(port))

            outcome = self._on_main_thread(_run, 10.0)
            if outcome == "done":
                self._send(conn, result_holder)
            else:
                self._send(conn, {
                    "error": self._timeout_error("MCP start", outcome, 10.0)
                })

        elif command == "full_reload":
            # "Full reload" splits disable and enable across two event-loop
            # ticks so Blender fully drops RNA for classes with nested
            # CollectionProperty bindings before the new register() runs.
            # The regular `reload` path does both steps inline in the same
            # timer callback, which silently fails to refresh nested
            # PropertyGroup RNA in some cases (e.g. InvisibleColliderItem
            # with its keyframes CollectionProperty).
            result_holder: dict[str, Any] = {}
            done = threading.Event()

            def _on_success():
                result_holder["status"] = "ok"
                done.set()

            def _on_error(phase, exc):
                result_holder["status"] = "error"
                result_holder["error"] = f"{phase}: {exc}"
                done.set()

            def _begin():
                self.perform_full_reload(
                    on_success=_on_success, on_error=_on_error)

            outcome = self._on_main_thread(_begin, self.full_reload_wait_s)
            if outcome == "done" and done.wait(timeout=self.full_reload_wait_s):
                self._send(conn, {**result_holder, "command": "full_reload"})
            else:
                self._send(conn, {
                    "status": "error",
                    "error": self._timeout_error(
                        "Full reload",
                        "running" if outcome == "done" else outcome,
                        self.full_reload_wait_s),
                })

        elif command == "ping":
            self._send(conn, {"status": "ok", "command": "ping"})

        else:
            self._send(conn, {"error": f"Unknown command: {command}"})

    def perform_reload(self):
        """Perform add-on reload using license-safe custom approach.

        Correctly handles the case where the addon is loaded under BOTH the
        legacy top-level name (``ppf_contact_solver``) and the Blender 5.x
        extension alias (``bl_ext.<vendor>.ppf_contact_solver``). Every
        matching ``sys.modules`` entry is deleted and importer caches are
        invalidated before re-enable so fresh source is executed.
        """
        (
            short_addon_id,
            possible_addon_names,
            actual_addon_name,
            purge_prefixes,
        ) = _resolve_addon_names()

        try:
            ctx = self._reload_phase1_disable(
                short_addon_id=short_addon_id,
                possible_addon_names=possible_addon_names,
                actual_addon_name=actual_addon_name,
                purge_prefixes=purge_prefixes,
            )
            self._reload_phase2_enable(ctx)
        except Exception as e:
            # Re-raise after logging. The socket dispatcher wraps this call
            # precisely so it can answer "error" instead of "ok", and
            # swallowing here defeats that: the addon is left disabled while
            # the client is told the reload succeeded, and every later
            # command then fails for a reason that points nowhere near the
            # reload.
            print(f"Reload failed: {e}")
            traceback.print_exc()
            raise

    def perform_full_reload(self, on_success=None, on_error=None) -> None:
        """Run a full (two-phase) reload, splitting disable and enable across
        two event-loop ticks so Blender's event loop can run RNA cleanup
        between them (needed for classes with nested CollectionProperty
        bindings, e.g. InvisibleColliderItem with its keyframes collection).

        The handoff is scheduled, not synchronous: phase1 fires at 0.1s, then
        phase2 at 0.3s. ``on_success``/``on_error`` (default print+traceback)
        let callers thread the result back; ``on_error`` is invoked with a
        phase label (\"disable\"/\"enable\") and the exception. On a phase1
        failure phase2 is NOT scheduled."""
        def _report_error(phase: str, exc: Exception) -> None:
            if on_error is not None:
                on_error(phase, exc)
            else:
                print(f"Full reload {phase} failed: {exc}")
            traceback.print_exc()

        ctx_holder: list = [None]

        def _phase2():
            try:
                self._reload_phase2_enable(ctx_holder[0])
            except Exception as exc:
                _report_error("enable", exc)
                return None
            if on_success is not None:
                on_success()
            return None

        def _phase1():
            try:
                ctx_holder[0] = self._reload_phase1_disable()
            except Exception as exc:
                _report_error("disable", exc)
                return None
            # Yield back to Blender for one full event-loop iteration before
            # re-registering; that's where RNA cleanup happens.
            self._schedule(_phase2, 0.3)
            return None

        self._schedule(_phase1, 0.1)

    # -- full-reload phases ------------------------------------------------
    # The fast `perform_reload` runs both disable and enable in the same
    # timer tick. `perform_full_reload` splits them across two event-loop
    # ticks (phase1 then phase2) so Blender can run RNA cleanup between
    # disable and enable. The dispatcher's "full_reload" branch and the
    # module-level `trigger_full_reload_now` both delegate to it.

    def _reload_phase1_disable(
        self,
        short_addon_id: str | None = None,
        possible_addon_names: set | None = None,
        actual_addon_name: str | None = None,
        purge_prefixes: set | None = None,
    ) -> dict:
        """Unregister the addon and purge its modules. Returns a context
        dict consumed by _reload_phase2_enable."""
        # When called from the full-reload path (perform_full_reload via the
        # dispatcher or trigger_full_reload_now) with no args, derive the
        # names here so the method stands alone.
        if actual_addon_name is None:
            (
                short_addon_id,
                possible_addon_names,
                actual_addon_name,
                purge_prefixes,
            ) = _resolve_addon_names()

        # The runner is dropped with the modules below, and the next one
        # starts offline: its connection is closed now, while something can
        # still reach it. A failure stops the reload here, add-on enabled.
        from . import facade
        facade.runner.close_for_reload()

        # Save which servers are running so register() can restart them.
        # Saved only once the reload is under way: a record left by a reload
        # that stopped before the disable would restart, at the next enable,
        # a server the artist stopped since.
        _save_server_state_before_reload()

        print(f"Reloading add-on: {actual_addon_name}")
        try:
            disable_result = bpy.ops.preferences.addon_disable(
                module=actual_addon_name
            )
        except Exception:
            bpy.app.driver_namespace.pop(_RESTART_STATE_KEY, None)
            raise
        if "CANCELLED" in disable_result:
            print(
                f"addon_disable returned CANCELLED for "
                f"{actual_addon_name!r}; trying fallbacks"
            )
            for candidate in sorted(
                possible_addon_names, key=len, reverse=True
            ):
                if candidate == actual_addon_name:
                    continue
                try:
                    res = bpy.ops.preferences.addon_disable(module=candidate)
                except Exception:
                    continue
                if "CANCELLED" not in res:
                    actual_addon_name = candidate
                    purge_prefixes.add(candidate)
                    break

        # Snapshot the keys so we never mutate sys.modules while iterating.
        addon_module_names = [
            name
            for name in list(sys.modules)
            if any(
                name == p or name.startswith(p + ".") for p in purge_prefixes
            )
        ]
        # Delete deepest first so parents see all children already gone.
        addon_module_names.sort(key=lambda x: x.count("."), reverse=True)

        invalidated_modules = []
        for module_name in addon_module_names:
            if module_name in sys.modules:
                invalidated_modules.append(module_name)
                del sys.modules[module_name]

        # Drop finder caches so __pycache__ lookups re-stat source files.
        # Note: we deliberately do not delete .pyc files here — doing so
        # raced with Blender's OpenEXR thread pool and crashed the process.
        # If stale bytecode is suspected, delete __pycache__ manually and
        # restart Blender.
        importlib.invalidate_caches()

        print(
            f"Invalidated {len(invalidated_modules)} modules "
            f"(prefixes: {sorted(purge_prefixes)})"
        )
        return {"actual_addon_name": actual_addon_name}

    def _reload_phase2_enable(self, ctx: dict) -> None:
        """Re-enable the addon after phase1. `ctx` carries the resolved
        addon module name."""
        bpy.ops.preferences.addon_enable(module=ctx["actual_addon_name"])
        print(f"Successfully reloaded {ctx['actual_addon_name']}")

    def _execute_python_code(self, code: str) -> dict:
        """Execute arbitrary Python code in Blender context and return output."""
        import builtins
        import io

        output_buf = io.StringIO()

        def _capture_print(*args, **kwargs):
            builtins.print(*args, **kwargs)
            kwargs.pop("file", None)
            builtins.print(*args, file=output_buf, **kwargs)

        exec_globals = {
            "bpy": bpy,
            "__builtins__": builtins,
            "print": _capture_print,
        }
        try:
            exec(code, exec_globals)
            return {"status": "ok", "output": output_buf.getvalue()}
        except Exception as e:
            traceback.print_exc()
            return {"status": "error", "error": str(e), "output": output_buf.getvalue()}

    def _start_mcp_server(self, port: int = DEFAULT_MCP_PORT) -> dict:
        """Start the MCP server, return status dict."""
        try:
            from ..mcp.mcp_server import (
                get_mcp_server,
                is_mcp_running,
                start_mcp_server,
            )

            if is_mcp_running():
                return {
                    "status": "ok",
                    "message": f"MCP server already running on port {get_mcp_server().port}",
                    "port": get_mcp_server().port,
                    "listening": get_mcp_server().listening_on(),
                    "ipv6_note": get_mcp_server().ipv6_note,
                }

            start_mcp_server(port)

            if is_mcp_running():
                # The port asked for: a taken one raises instead.
                actual = get_mcp_server().port
                return {
                    "status": "ok",
                    "message": f"MCP server started on port {actual}",
                    "port": actual,
                    "listening": get_mcp_server().listening_on(),
                    "ipv6_note": get_mcp_server().ipv6_note,
                }
            else:
                return {"status": "error", "error": "MCP server failed to start"}

        except Exception as e:
            traceback.print_exc()
            return {"status": "error", "error": str(e)}


# Utility functions for UI integration
def get_reload_server_status() -> bool:
    """Check if reload server is running"""
    return _reload_server_instance is not None and _reload_server_instance.running


def start_reload_server(port: int = DEFAULT_RELOAD_PORT):
    """Start the reload server"""
    global _reload_server_instance
    if _reload_server_instance and _reload_server_instance.running:
        # Restarted only where the restart can listen: another port that
        # another program holds is refused with the server left as it was,
        # not stopped first and then refused.
        from .connection import _port_is_in_use
        if port != _reload_server_instance.port and _port_is_in_use(port):
            raise RuntimeError(
                f"could not listen on localhost:{port} (port {port} is held by "
                "another program); the server keeps listening on port "
                f"{_reload_server_instance.port}"
            )
        _reload_server_instance.stop()
    server = ReloadServer(port)
    server.start()
    # A port another process holds (on some hosts a local service sits on the
    # default one) leaves the server not listening. Raised, so the Start
    # button reports the cause instead of a success the panel then
    # contradicts by leaving Reload disabled.
    if not server.running:
        raise RuntimeError(
            f"could not listen on localhost:{port} ({server.start_error}); "
            "another program may hold the port, so set a different Port and "
            "press Start again"
        )


def stop_reload_server():
    """Stop the reload server"""
    if _reload_server_instance:
        _reload_server_instance.stop()


def trigger_reload_now():
    """Trigger an addon reload via the reload server instance.

    Schedules through bpy.app.timers so the calling operator's execute()
    unwinds before addon_disable tears down its class — running
    perform_reload inline from a UI button frees the operator while its
    Python frame is still on the stack, which crashes Blender."""
    if not (_reload_server_instance and _reload_server_instance.running):
        raise RuntimeError("Reload server is not running")

    server = _reload_server_instance

    def _run():
        try:
            server.perform_reload()
        except Exception as exc:
            print(f"Reload failed: {exc}")
            traceback.print_exc()
        return None

    server._schedule(_run, 0.1)


def trigger_full_reload_now():
    """Trigger a full (two-phase) addon reload. Splits disable/enable across
    two event-loop ticks so Blender rebuilds RNA for nested
    CollectionProperty schemas. Schedules via bpy.app.timers so the button
    click returns immediately."""
    if not (_reload_server_instance and _reload_server_instance.running):
        raise RuntimeError("Reload server is not running")

    _reload_server_instance.perform_full_reload()




_RESTART_STATE_KEY = "_ppf_restart_servers"


def _save_server_state_before_reload():
    """Save which servers are running so register() can restore them.
    Uses bpy.app.driver_namespace (a plain dict designed for cross-reload
    state) — Blender rejects arbitrary attribute writes on bpy.app itself."""
    state = {"debug": get_reload_server_status()}
    if state["debug"]:
        # Restarted where it listened, the panel's Port, not the default:
        # a client keeps talking to it there, and the default can be held
        # by another program, which is why the Port was changed.
        state["debug_port"] = _reload_server_instance.port
    try:
        from ..mcp.mcp_server import get_mcp_server, is_mcp_running
        state["mcp"] = is_mcp_running()
        if state["mcp"]:
            # The reloaded server listens where this one did, which is where
            # its clients are.
            state["mcp_port"] = get_mcp_server().port
    except Exception:
        state["mcp"] = False
    bpy.app.driver_namespace[_RESTART_STATE_KEY] = state


def restart_servers_after_reload(restart_state, current=None):
    """Start again the servers *restart_state* says were running, each on the
    port it listened on. Returns the debug server now in charge (*current*
    when none was started).

    A port another program holds is refused, never swapped for another: a
    client keeps talking to the port it knew. The refusal is printed and the
    server stays stopped, and the MCP restart does not wait on the debug
    server's.
    """
    server = current
    if restart_state.get("debug") and not get_reload_server_status():
        # A record saved by an earlier generation of this code names no
        # port: the server is left stopped and says so, rather than
        # guessing one or raising past the MCP restart below.
        if "debug_port" in restart_state:
            server = ReloadServer(restart_state["debug_port"])
            server.start()
        else:
            print("Reload server not restarted after reload: the saved "
                  "state names no port; press Start in its panel")
    if restart_state.get("mcp"):
        try:
            from ..mcp.mcp_server import start_mcp_server, is_mcp_running
            if not is_mcp_running():
                start_mcp_server(restart_state["mcp_port"])
        except Exception as e:
            print(f"MCP restart after reload failed: {e}")
    return server


def get_restart_server_state():
    """Pop saved server state (if any). Returns dict or None."""
    return bpy.app.driver_namespace.pop(_RESTART_STATE_KEY, None)
