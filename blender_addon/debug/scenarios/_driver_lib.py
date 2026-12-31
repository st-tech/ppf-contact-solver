# File: scenarios/_driver_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Source-string library for Blender-side scenario drivers.
#
# Drivers run as Python source ``exec()``'d inside Blender by the
# bootstrap (see ``debug/blender_harness.py``). They share a lot of
# pipeline boilerplate (connect, build, run, drain, fetch, snapshot
# PC2) that we don't want to copy-paste into every scenario.
#
# This module exposes :data:`DRIVER_LIB`, a Python source fragment
# that every driver template prepends with
# ``str.replace("<<DRIVER_LIB>>", DRIVER_LIB)``. The fragment
# defines a ``DriverHelpers`` class; scenarios instantiate it and
# call ``dh.connect(...)`` etc.
#
# :data:`BUILD_FAILURE_LIB` is the leading slice of that fragment and
# is also prependable on its own. It defines ``build_failure_message``
# as a plain function of ``(facade, com)``, so a driver that raises on
# solver=FAILED names the same cause whether or not it carries the rest
# of the library (``_pin_fidelity_common`` drives the pipeline directly
# and has no ``DriverHelpers`` instance to reach a method through).
#
# We deliberately do NOT bundle this as a real importable module
# inside Blender. Drivers run with ``exec_globals`` that already
# carry ``bpy``, ``pkg``, and ``result``; injecting helpers via
# source string keeps the import surface clean (no sys.path tricks)
# and keeps the helpers visible to syntax-aware tooling because they
# stay in real .py files on disk.
#
# Internal note: helper docstrings here use single-line ``#`` comments
# rather than triple-quoted docstrings because the whole library is
# embedded in a raw string -- triple-quotes inside ``r\"\"\"...\"\"\"``
# can't be escaped without changing semantics.

from __future__ import annotations


BUILD_FAILURE_LIB = r"""
import os


def clip_log_line(line, limit):
    # One log line, bounded, saying so when it is cut. A build worker can
    # emit a single enormous line (a repr of a whole scene, a traceback
    # whose newlines arrived as \r), and a message built from these lines
    # lands in result["errors"][0] of the scenario report, so the bound
    # belongs on every line rather than on the byte window alone.
    if len(line) <= limit:
        return line
    return line[:limit] + f" ...<{len(line) - limit} chars elided>"


def server_log_tail(*, lines=15, tail_bytes=65536, max_line_chars=300,
                    max_total_chars=4000):
    # Tail of the rig server's own log, as (lines, directory, saw_build).
    # Each worker owns <workspace>/{server,project,probe} and the
    # orchestrator runs ppf-cts-server with CWD=<workspace>/server,
    # capturing its log4rs console output as stdout.log there. That is
    # where a build worker's failure is legible: executor/build.rs
    # drains the worker's stderr into the server log tagged
    # [BUILD stderr], and its spawn line names the interpreter it ran,
    # which is the whole answer when a dependency is missing. Prefer
    # those lines, fall back to the raw tail when none are present, and
    # report which of the two through ``saw_build`` plus a per-file
    # heading, so no line of the report claims to be build worker output
    # when it is not.
    probe_dir = (os.environ.get("PPF_DEBUG_PROBE_DIR", "")
                 or globals().get("PROBE_DIR", ""))
    if not probe_dir:
        return [], "", False
    server_dir = os.path.join(os.path.dirname(probe_dir), "server")
    sections = []
    saw_build = False
    for name in ("stdout.log", "stderr.log"):
        path = os.path.join(server_dir, name)
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                if size > tail_bytes:
                    f.seek(size - tail_bytes)
                blob = f.read()
        except FileNotFoundError:
            continue
        except OSError as exc:
            # Say the log could not be read; do not let that stand in
            # for the build failure being reported.
            sections.append(
                (f"{name}: <unreadable: {clip_log_line(str(exc), 200)}>",
                 [], 0))
            continue
        text = blob.decode("utf-8", "replace")
        window = ""
        if size > tail_bytes:
            # The read window itself drops everything older, and the
            # heading says so: a count of elided lines can only speak for
            # lines this function has seen.
            window = f", last {tail_bytes}B of the file"
            # The seek lands mid-line, so the first line is a fragment.
            # Drop it only when something survives: a window holding one
            # long line plus the file's trailing newline partitions into
            # that line and "", and taking the remainder there would
            # report an empty tail for a log that is not empty.
            _, sep, rest = text.partition("\n")
            if sep and rest.strip():
                text = rest
        got = [clip_log_line(ln.rstrip(), max_line_chars)
               for ln in text.splitlines() if ln.strip()]
        build = [ln for ln in got if "[BUILD" in ln]
        # Each section carries the count it had BEFORE the ``lines``
        # slice, so the elision marker below can name every line the
        # report is missing rather than only the ones the char budget cut.
        if build:
            saw_build = True
            sections.append((f"{name} ([BUILD] lines{window}):",
                             build[-lines:], len(build)))
        elif got:
            sections.append((f"{name} (tail{window}, no [BUILD] lines):",
                             got[-lines:], len(got)))
    if not sections:
        return [], server_dir, False

    # Spend the total budget on the NEWEST lines of each section: they
    # sit nearest the failure. Every section keeps at least its last
    # line, so a budget smaller than one line still reports something.
    budget = max_total_chars // len(sections)
    out = []
    for heading, picked, available in sections:
        kept = []
        used = 0
        for line in reversed(picked):
            if kept and used + len(line) > budget:
                break
            kept.append(line)
            used += len(line)
        kept.reverse()
        if len(kept) < available:
            kept.insert(
                0, f"<{available - len(kept)} earlier line(s) elided>")
        out.append(heading)
        out.extend(kept)
    return out, server_dir, saw_build


def build_failure_message(facade, com, *, prefix="build failed",
                          max_cause_chars=600, max_extra_chars=300,
                          max_message_chars=8000):
    # A build failure must name a cause. The scenario name alone does not
    # tell a build worker whose Python lacks scipy / pyvista / tetgen
    # apart from a malformed scene, and both arrive here as solver=FAILED.
    #
    # Four places can hold that cause, and they are filled by four
    # different writers, so one of them being set says nothing about
    # whether the others are redundant:
    #
    #   - ``state.server_error`` is where ``ServerPolled``
    #     (core/transitions.py) files the server's own text, on every
    #     branch it takes.
    #   - ``state.error`` is client-side. The same transition's ordinary
    #     branch rebuilds the state with ``error=""``, so it is empty
    #     exactly when the server reported the failure; its build-desync
    #     branch sets it to a fixed addon sentence about the desync WHILE
    #     also filing the server's text, and ``ErrorOccurred`` /
    #     ``FetchFailed`` set it from a client-side transport failure that
    #     says nothing about the build. On none of those branches does it
    #     duplicate what the server reported.
    #   - the raw response is the fallback for a message the reducer
    #     dropped.
    #   - the rig server's log is where the build worker's OWN stderr
    #     arrives (tagged [BUILD stderr]); no addon field ever holds it,
    #     so it adds information whenever it has any.
    #
    # So the head names the first carrier holding text, every other
    # carrier holding DIFFERENT text follows it, and the log is attached
    # unconditionally. The head order puts the client-side field first to
    # match the addon's own top-of-panel ERROR label; nothing is lost by
    # that choice because the rest is reported directly below.
    s = facade.engine.state
    notes = []
    try:
        response = dict(com.info.response)
    except Exception as exc:
        # A broken response cache is reported beside the build
        # failure, never in place of it.
        response = {}
        notes.append("response unavailable ({}: {})".format(
            type(exc).__name__, clip_log_line(str(exc), 200)))
    carriers = [
        ("state.error", (s.error or "").strip()),
        ("state.server_error", (s.server_error or "").strip()),
        ("server response", str(response.get("error", "") or "").strip()),
    ]
    reported = [(label, text) for label, text in carriers if text]

    # Gather the detail before the context line below, which reports the
    # notes that gathering can add.
    detail = []
    if reported:
        head_label, head_text = reported[0]
        head = (f"{prefix}: {clip_log_line(head_text, max_cause_chars)} "
                f"[{head_label}]")
        # Two carriers holding the same string relay one fact, so the
        # copy is dropped; two holding different strings are two facts,
        # and which of them names the real cause is not decidable here.
        shown = {head_text}
        for label, text in reported[1:]:
            if text in shown:
                continue
            shown.add(text)
            detail.append(
                f"  also {label}: {clip_log_line(text, max_extra_chars)}")
    else:
        head = (f"{prefix}: no cause reported (state.error, "
                "state.server_error and the server's last response "
                "are all empty)")

    try:
        tail, server_dir, saw_build = server_log_tail()
    except Exception as exc:
        # Same rule as the response cache above: a failure while
        # gathering detail is reported beside the build failure.
        tail, server_dir, saw_build = [], "", False
        notes.append("server log unreadable ({}: {})".format(
            type(exc).__name__, clip_log_line(str(exc), 200)))
    if tail:
        detail.append(f"  server log in {clip_log_line(server_dir, 200)}:")
        detail.extend("    " + line for line in tail)
        if not saw_build:
            detail.append(
                "  (that log carries no [BUILD] line; the build "
                "worker's stderr reaches it tagged [BUILD stderr])")
    elif server_dir:
        detail.append(
            "  no build worker output under "
            f"{clip_log_line(server_dir, 200)}; the worker's stderr "
            "reaches the server log tagged [BUILD stderr]")
    else:
        detail.append(
            "  build worker output not reachable "
            "(PPF_DEBUG_PROBE_DIR unset, so the rig worker "
            "directory is unknown); the worker's stderr reaches "
            "the server log tagged [BUILD stderr]")

    context = [f"solver={s.solver.name}", f"activity={s.activity.name}"]
    if s.violations:
        context.append(f"violations={len(s.violations)}")
    message = "\n".join(
        [head, "  (" + ", ".join(context + notes) + ")"] + detail)
    # Backstop. Every part above carries its own bound: the cause and the
    # extra carriers by their clip limits, the log by ``max_total_chars``
    # over at most two sections of at most ``lines`` lines each. Feeding
    # megabyte-sized carriers and log lines swept across every length that
    # packs a section's budget tops out under 6000 characters, so a message
    # that reaches this cap means one of those bounds is wrong. Cut the
    # end, which holds the OLDEST log line, and keep the head, which names
    # the cause.
    if len(message) > max_message_chars:
        message = (message[:max_message_chars]
                   + f"\n<message capped, "
                     f"{len(message) - max_message_chars} chars elided>")
    return message


# THE NATIVE CONNECTION FOR THIS MACHINE, for a driver that has no
# DriverHelpers instance. `DriverHelpers.connect_native` is the same three
# answers with the wait loop around them; a handful of scenarios drive the
# pipeline directly and need only this part.
PLATFORM_NATIVES = {
    "win32": ("WIN_NATIVE", "win_native_path", "win_native"),
    "darwin": ("MAC_NATIVE", "mac_native_path", "mac_native"),
}
PLATFORM_NATIVE_DEFAULT = ("LINUX_NATIVE", "linux_native_path", "linux_native")


def platform_native():
    # (server_type, path property, backend type) for the machine this runs on.
    import sys as _sys
    return PLATFORM_NATIVES.get(_sys.platform, PLATFORM_NATIVE_DEFAULT)


def select_platform_native(pkg, ssh_state, path, port, device=None):
    # Point ssh_state at this platform's native connection and return
    # (backend type, device). The device is asked of the tree rather than
    # assumed: a native connect refuses a root holding only the other device's
    # build, by name, and which one a rig leg built varies (the macOS job
    # builds the Rust CPU backend, the CUDA legs build a GPU one).
    server_type, path_field, backend_type = platform_native()
    ssh_state.server_type = server_type
    setattr(ssh_state, path_field, path)
    ssh_state.docker_port = port
    if device is None:
        conn = __import__(pkg + ".core.connection",
                          fromlist=["native_resolvers"])
        resolver = conn.native_resolvers(backend_type)[0]
        device = "GPU" if resolver(path, "GPU") is not None else "CPU"
    ssh_state.native_device = device
    return backend_type, device


def connect_platform_native(com, pkg, ssh_state, path, port, device=None):
    # Ask the communicator for this platform's native connection.
    backend_type, device = select_platform_native(pkg, ssh_state, path, port, device)
    if backend_type == "win_native":
        com.connect_win_native(path, port, device)
    elif backend_type == "mac_native":
        com.connect_mac_native(path, port, device)
    else:
        com.connect_linux_native(path, port, device)
    return backend_type, device
"""


FLUID_BAKE_LIB = r"""
import bpy, os
import numpy as np
import sys

# The flags of a second Blender that takes simulated events. Without a GPU,
# Blender 5.3 on Linux starts with a "Failed to load using Vulkan" popup that
# swallows every event, so OpenGL is asked for outright.
EVENT_WINDOW = ["--enable-event-simulate"]
if sys.platform.startswith("linux"):
    EVENT_WINDOW += ["--gpu-backend", "opengl"]


def _baked_non_finite(dom):
    # The frames of a gas domain's OpenVDB cache whose grids hold a value that
    # is not finite, as {file name: count}. Blender's Mantaflow bake writes
    # such values now and then (measured: 52 non-finite velocities in frame 2
    # of a 16^3 gas bake, once in about thirty bakes, never reproduced by the
    # same bake alone), and the add-on then refuses the frame by name.
    import glob
    import openvdb

    ds = next(m for m in dom.modifiers if m.type == "FLUID").domain_settings
    root = bpy.path.abspath(ds.cache_directory, library=dom.library)
    bad = {}
    for path in sorted(glob.glob(os.path.join(root, "data", "*.vdb"))):
        for g in openvdb.readAll(path)[0]:
            if g.activeVoxelCount() == 0:
                continue
            lo, hi = g.evalActiveVoxelBoundingBox()
            shape = tuple(int(h - l + 1) for l, h in zip(lo, hi))
            vector = "Vec3" in type(g).__name__
            arr = np.zeros(shape + ((3,) if vector else ()), dtype=np.float32)
            g.copyToArray(arr, ijk=tuple(int(v) for v in lo))
            count = int((~np.isfinite(arr)).sum())
            if count:
                bad[os.path.basename(path)] = bad.get(os.path.basename(path), 0) + count
    return bad


def _unbaked_frames(dom):
    # The frames of a gas domain's cache range (Cache Frame Start .. End)
    # whose OpenVDB data file is missing. A non-finite scan passes a cache
    # with frames missing, and a bake_all that resumed after the files were
    # deleted, or into a new Cache Directory, leaves exactly that (measured:
    # one frame written, ten missing). A bake_all that resumed over intact
    # files leaves every file and is not seen here; _reset_bake prevents it.
    ds = next(m for m in dom.modifiers if m.type == "FLUID").domain_settings
    data = os.path.join(bpy.path.abspath(ds.cache_directory, library=dom.library), "data")
    have = set(os.listdir(data)) if os.path.isdir(data) else set()
    return [f for f in range(int(ds.cache_frame_start), int(ds.cache_frame_end) + 1)
            if "fluid_data_%04d.vdb" % f not in have]


def _reset_bake(dom):
    # Blender's own reset of a gas domain's bake, made by changing Cache
    # Type away and back: the change deletes every cache file and sets the
    # resume frame (cache_frame_pause_data) to 0 and has_cache_baked_data to
    # False, so the next bake_all simulates every frame again (measured: bit
    # for bit the first bake, Blender 5.1.2 on Windows, 5.2.0 on Linux and
    # 5.2.1 on macOS). Not bpy.ops.fluid.free_all(), because a bake that
    # follows it crashes Blender 5.1.2 on Windows; not a write of the resume
    # frame over the files, because the next bake reads them back (it
    # crashed on Windows 5.1.2 and Linux 5.2.0, and spread the bad frame's
    # values on macOS 5.2.1); and not deleting the files, which leaves the
    # resume frame where it was.
    ds = next(m for m in dom.modifiers if m.type == "FLUID").domain_settings
    kept = ds.cache_type
    ds.cache_type = "MODULAR" if kept == "ALL" else "ALL"
    ds.cache_type = kept
    if ds.cache_frame_pause_data != 0 or ds.has_cache_baked_data:
        raise RuntimeError(
            "changing Cache Type did not reset the bake of %s (resume frame %d, baked %s)"
            % (dom.name, ds.cache_frame_pause_data, ds.has_cache_baked_data))


def bake_fluid_domain(scene, dom, notes=None, after_bake=None):
    # Bake a gas domain (Cache Type All or Modular) over its whole cache
    # range, and check the bake: every frame of the range has its file, and
    # no grid holds a value that is not finite. A domain already baked is
    # reset first (_reset_bake): a bake_all over a bake resumes at its last
    # frame and writes that frame alone (measured). A bake that wrote a value
    # that is not finite (_baked_non_finite) is reset and baked once more,
    # and the retry is recorded in `notes` (a list) when given: the input is
    # Blender's, not the code under test. A second bad bake fails loudly,
    # naming the frames. `after_bake(dom, attempt)`, attempt 0 for the first
    # bake and 1 for the retry, runs after each bake and before its checks;
    # bl_fluid_bake_retry makes a bake bad through it.
    def run(op):
        with bpy.context.temp_override(scene=scene, object=dom, active_object=dom,
                                       selected_objects=[dom]):
            done = op()
        if done != {"FINISHED"}:
            raise RuntimeError("%s on %s returned %s" % (op, dom.name, done))

    ds = next(m for m in dom.modifiers if m.type == "FLUID").domain_settings
    for attempt in (0, 1):
        if attempt or ds.has_cache_baked_data:
            _reset_bake(dom)
        run(bpy.ops.fluid.bake_all)
        if after_bake is not None:
            after_bake(dom, attempt)
        if ds.cache_data_format != "OPENVDB":
            return
        missing = _unbaked_frames(dom)
        if missing:
            raise RuntimeError("Blender's bake of %s wrote no data file for frames %s"
                               % (dom.name, missing))
        bad = _baked_non_finite(dom)
        if not bad:
            return
        if attempt:
            raise RuntimeError("Blender's bake of %s wrote non-finite values twice: %s"
                               % (dom.name, bad))
        if notes is not None:
            notes.append("Blender's bake of %s wrote non-finite values %s; baked again"
                         % (dom.name, bad))
"""


DRIVER_LIB = BUILD_FAILURE_LIB + FLUID_BAKE_LIB + r"""
import bpy, os, struct, time
import numpy as np


class DriverHelpers:
    # Pipeline helpers reused across Blender-driven scenarios.

    def __init__(self, pkg, result):
        self.pkg = pkg
        self.result = result
        self.facade = __import__(pkg + ".core.facade",
                                 fromlist=["engine", "tick"])
        self.client = __import__(pkg + ".core.client",
                                 fromlist=["communicator", "apply_animation"])
        self.events = __import__(pkg + ".core.events",
                                 fromlist=["PollTick", "QueryRequested",
                                           "FetchRequested",
                                           "SaveAndQuitRequested",
                                           "ResumeRequested",
                                           "BuildPipelineRequested",
                                           "RunRequested",
                                           "AbortRequested"])
        self.encoder_mesh = __import__(pkg + ".core.encoder.mesh",
                                       fromlist=["encode_obj"])
        self.encoder_param = __import__(pkg + ".core.encoder.params",
                                        fromlist=["encode_param"])
        self.api = __import__(pkg + ".ops.api", fromlist=["solver"])
        self.groups = __import__(pkg + ".models.groups",
                                 fromlist=["get_addon_data"])
        self.com = self.client.communicator

    # -- logging --

    def log(self, msg):
        self.result.setdefault("phases", []).append(
            (round(time.time(), 3), msg)
        )

    def record(self, name, ok, details):
        self.result.setdefault("checks", {})[name] = {
            "ok": bool(ok), "details": details,
        }

    # -- the event trail of a wait --
    #
    # A WAIT REPORTS THE EVENTS THAT ARE NOT ITS OWN POLL TICKS. The engine
    # keeps a bounded ring of recent events, and a wait that dispatches a
    # tick every pass fills it: the last entries are ticks whatever
    # happened, and over a long wait the ring holds nothing else. So a wait
    # collects the other events as it goes: `trail_start` before its
    # dispatch, `trail_collect` every pass, `trail_text` in its report.

    def trail_start(self):
        self._trail = []
        self._trail_keys = set()
        self._trail_from = time.monotonic()

    def trail_collect(self):
        for at, name, text in self.facade.engine.recent_events:
            if name == "PollTick" or at < self._trail_from:
                continue
            key = (at, name)
            if key not in self._trail_keys:
                self._trail_keys.add(key)
                self._trail.append((at, name, text))

    def trail_text(self, limit=60):
        self.trail_collect()
        events = sorted(self._trail)[-limit:]
        if not events:
            return "  (no event but poll ticks since the dispatch)"
        return "\n".join(
            f"  +{at - self._trail_from:8.3f}s {name} {text}"
            for at, name, text in events)

    def record_subtest(self, name, ok, details):
        self.result.setdefault("subtests", {})[name] = {
            "ok": bool(ok), "details": details,
        }

    # -- scene factory --

    def reset_scene_to_pinned_plane(self, *, name="Mesh", pin_group="AllPin"):
        # Wipe the scene and create a unit plane with every vertex in a
        # single pin vertex group. Saves the .blend so subsequent ID
        # writes that require a saved file (encoder, fcurve sync) work.
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0))
        plane = bpy.context.active_object
        plane.name = name
        n = len(plane.data.vertices)
        vg = plane.vertex_groups.new(name=pin_group)
        vg.add(list(range(n)), 1.0, "REPLACE")
        return plane

    def save_blend(self, probe_dir, basename):
        path = os.path.join(os.path.dirname(probe_dir), basename)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        return path

    def configure_state(self, *, project_name, frame_count, frame_rate=100,
                        step_size=0.01, gravity=(0.0, 0.0, 0.0)):
        # Apply the standard test-rig state defaults so runs
        # are short, deterministic, and free of contact / wind / gravity
        # side effects unless the caller asks for them.
        root = self.groups.get_addon_data(bpy.context.scene)
        s = root.state
        s.project_name = project_name
        s.frame_count = frame_count
        s.frame_rate = frame_rate
        s.step_size = step_size
        s.disable_contact = True
        s.gravity_3d = gravity
        s.air_density = 0.0
        s.wind_strength = 0.0
        return root

    # -- connection / pipeline --

    # THE NATIVE CONNECTION FOR EACH PLATFORM, and the property names it uses.
    # The rig connects the way an artist does, which after the Local connection
    # was retired means the native type for the machine the rig is running on.
    NATIVE_BY_PLATFORM = {
        "win32": ("WIN_NATIVE", "win_native_path", "win_native"),
        "darwin": ("MAC_NATIVE", "mac_native_path", "mac_native"),
    }
    NATIVE_DEFAULT = ("LINUX_NATIVE", "linux_native_path", "linux_native")

    def platform_native(self):
        # (server_type, path property, backend type) for this machine.
        import sys as _sys
        return self.NATIVE_BY_PLATFORM.get(_sys.platform, self.NATIVE_DEFAULT)

    def resolve_native_device(self, backend_type, root):
        # WHICH DEVICE THIS TREE ACTUALLY HOLDS A BUILD FOR, asked of the tree.
        #
        # The property defaults to GPU, and a native connect REFUSES a root
        # that holds only the other device's build, by name. That is right for
        # an artist and wrong to hard-code in a rig that runs on every leg:
        # the macOS job builds the Rust CPU backend, so a rig pinned to GPU
        # would refuse every connection on it, and a rig pinned to CPU would
        # refuse every connection on the CUDA legs. Asking the resolver is the
        # same question the panel's own device row asks, so the rig also
        # exercises it rather than working around it.
        conn = __import__(self.pkg + ".core.connection",
                          fromlist=["native_resolvers"])
        resolver = conn.native_resolvers(backend_type)[0]
        return "GPU" if resolver(root, "GPU") is not None else "CPU"

    def connect_native(self, *, local_path, server_port, project_name,
                       timeout=30.0, device=None, server_type=None):
        # Connect through this platform's native backend, attaching to the
        # server the rig orchestrator already started on server_port.
        #
        # THE RIG OWNS THE SERVER, which is what PPF_<PLATFORM>_NATIVE_NO_SPAWN
        # says in the worker environment (`debug/blender_harness.py`), so the
        # add-on attaches to the port instead of spawning a second one against
        # a port the first still holds.
        #
        # *server_type* overrides the platform's own, for the scenarios that
        # exist to exercise ONE platform's native connection wherever they run.
        selected, path_field, backend_type = self.platform_native()
        if server_type is not None:
            selected = server_type
            path_field, backend_type = {
                "WIN_NATIVE": ("win_native_path", "win_native"),
                "MAC_NATIVE": ("mac_native_path", "mac_native"),
                "LINUX_NATIVE": ("linux_native_path", "linux_native"),
            }[server_type]
        if device is None:
            device = self.resolve_native_device(backend_type, local_path)

        root = self.groups.get_addon_data(bpy.context.scene)
        root.ssh_state.server_type = selected
        setattr(root.ssh_state, path_field, local_path)
        root.ssh_state.docker_port = server_port
        root.ssh_state.native_device = device
        self.com.set_project_name(project_name)
        if backend_type == "win_native":
            self.com.connect_win_native(local_path, server_port, device)
        elif backend_type == "mac_native":
            self.com.connect_mac_native(local_path, server_port, device)
        else:
            self.com.connect_linux_native(local_path, server_port, device)

        deadline = time.time() + timeout
        while time.time() < deadline:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            s = self.facade.engine.state
            if s.phase.name == "ONLINE" and s.server.name == "RUNNING":
                return
            time.sleep(0.2)
        raise RuntimeError(
            f"{backend_type} server never reached RUNNING within {timeout}s "
            f"(phase={self.facade.engine.state.phase.name}, "
            f"server={self.facade.engine.state.server.name})"
        )

    def connect_win_native(self, *, local_path, server_port, project_name,
                           timeout=30.0, device=None):
        # The Windows native connection, named for the scenarios that exercise
        # it specifically. win_native_path points at the repo root;
        # resolve_win_native_root walks up to it if a subdirectory is given.
        return self.connect_native(
            local_path=local_path, server_port=server_port,
            project_name=project_name, timeout=timeout, device=device,
            server_type="WIN_NATIVE")

    def connect_mac_native(self, *, local_path, server_port, project_name,
                           timeout=30.0, device=None):
        # The macOS native connection, named for the scenarios that exercise it
        # specifically.
        return self.connect_native(
            local_path=local_path, server_port=server_port,
            project_name=project_name, timeout=timeout, device=device,
            server_type="MAC_NATIVE")

    def connect_linux_native(self, *, local_path, server_port, project_name,
                             timeout=30.0, device=None):
        # The Linux native connection, named for the scenarios that exercise it
        # specifically.
        return self.connect_native(
            local_path=local_path, server_port=server_port,
            project_name=project_name, timeout=timeout, device=device,
            server_type="LINUX_NATIVE")

    def connect(self, *, local_path, server_port, project_name, timeout=30.0):
        # Platform-appropriate connect: the native type for the machine this is
        # running on. Every leg attaches to the rig-owned server on
        # server_port, so one cross-platform scenario runs on all of them
        # without branching in the scenario body.
        return self.connect_native(
            local_path=local_path, server_port=server_port,
            project_name=project_name, timeout=timeout)

    def connect_ssh(self, *, host, port, username, key_path, remote_path,
                    server_port, project_name, timeout=60.0):
        # Connect to a REMOTE ppf-cts-server over SSH (server_type
        # CUSTOM). Unlike the natives this does not attach to the
        # rig-owned local server; it drives the addon's paramiko backend
        # to a server on another machine (a GPU box). The remote server
        # is expected to be already listening on server_port at the
        # remote loopback -- pre-start it so this call reaches
        # phase=ONLINE, server=RUNNING without the start_server dance.
        # ``remote_path`` is the remote repo root holding
        # target/release/ppf-cts-server. paramiko must be importable in
        # Blender's Python.
        root = self.groups.get_addon_data(bpy.context.scene)
        root.ssh_state.server_type = "CUSTOM"
        root.ssh_state.host = host
        root.ssh_state.port = port
        root.ssh_state.username = username
        root.ssh_state.key_path = key_path
        root.ssh_state.ssh_remote_path = remote_path
        # docker_port is the shared "server port on the remote loopback"
        # field for every backend (see models/defaults).
        root.ssh_state.docker_port = server_port
        self.com.set_project_name(project_name)
        self.com.connect_ssh(host=host, port=port, username=username,
                             key_path=key_path, path=remote_path,
                             container=None, server_port=server_port)

        deadline = time.time() + timeout
        while time.time() < deadline:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            s = self.facade.engine.state
            if s.phase.name == "ONLINE" and s.server.name == "RUNNING":
                return
            time.sleep(0.1)  # each tick queries the server; 0.3 s idled up to 0.3 s a wait
        s = self.facade.engine.state
        raise RuntimeError(
            f"ssh server never reached ONLINE/RUNNING within {timeout}s "
            f"(phase={s.phase.name}, server={s.server.name}, "
            f"error={getattr(s, 'error', None)!r})"
        )

    def encode_payload(self):
        return (self.encoder_mesh.encode_obj(bpy.context),
                self.encoder_param.encode_param(bpy.context))

    @staticmethod
    def decode_addon_blob(blob):
        # Decode the bytes returned by ``encode_obj`` / ``encode_param``.
        # The producers flipped from pickle to a CBOR envelope
        # ({version, kind, payload}) during the Rust migration; old
        # on-disk saves are still pickle. Pickle frames always start
        # with 0x80 (PROTO opcode), so the first byte is enough to
        # dispatch. (Comment-style on purpose: this method lives
        # inside the raw-string DRIVER_LIB, so triple-quotes here
        # would close the outer literal.)
        import pickle as _pickle
        if blob and blob[0] == 0x80:
            return _pickle.loads(blob)
        import cbor2  # type: ignore
        env = cbor2.loads(blob)
        if isinstance(env, dict) and "payload" in env:
            return env["payload"]
        return env

    def record_transfer(self):
        # What the Transfer button records once its upload lands, for a scene
        # a driver sends by hand: the ``on_landed`` of ``com.build_pipeline``.
        # Without it the add-on reads the server's upload as another file's,
        # and Run asks for a Transfer.
        state = self.groups.get_addon_data(bpy.context.scene).state
        stamp = state.pending_transfer_stamp()
        return lambda: state.commit_transfer(stamp)

    def build_and_wait(self, data_bytes, param_bytes, message,
                       *, timeout=90.0, data_hash=""):
        # Distinct from naive solver-state polling: a previous run can
        # leave solver=READY before the new build's transitions even
        # fire, so we require activity to return to IDLE first.
        self.trail_start()
        self.com.build_pipeline(data=data_bytes, param=param_bytes,
                                data_hash=data_hash, message=message,
                                on_landed=self.record_transfer())
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            self.trail_collect()
            s = self.facade.engine.state
            if (s.activity.name == "IDLE"
                    and s.solver.name in ("READY", "RESUMABLE", "FAILED")):
                break
            time.sleep(0.1)  # each tick queries the server; 0.3 s idled up to 0.3 s a wait
        s = self.facade.engine.state
        if s.solver.name == "FAILED":
            raise RuntimeError(build_failure_message(self.facade, self.com))
        if not (s.activity.name == "IDLE"
                and s.solver.name in ("READY", "RESUMABLE")):
            # THE BUILD NEVER REACHED A TERMINAL STATE INSIDE THE BUDGET, AND
            # THAT IS REPORTED HERE, NOT LEFT FOR THE SCENARIO TO FIND. A
            # silent return at this point costs the scenario its whole run
            # and fetch budget too (measured on the Windows leg of run
            # 35159051178: 19 scenarios at 92 to 393 s each, about 95 of the
            # rig's 100 minutes) and records no cause, so two CI runs ended
            # with "no PC2 produced" and nothing to act on. What the evidence
            # showed there was the server landing the upload and never
            # receiving a build request, with the client idle on
            # solver=NO_BUILD; only the client's own state, error and event
            # trail can say why, and they are all here.
            trail = self.trail_text()
            raise RuntimeError(
                f"build gate: the build did not complete within {timeout}s: "
                f"solver={s.solver.name} activity={s.activity.name} "
                f"pending_build={getattr(s, 'pending_build', '?')} "
                f"server={s.server.name} error={s.error!r}\n"
                + build_failure_message(self.facade, self.com,
                                        prefix="build did not complete")
                + f"\nevents since the dispatch, poll ticks left out:\n{trail}")

    def build_verdict(self, message, *, timeout=120.0):
        # Encode the scene, dispatch ONE build, and return (solver, error)
        # once that verdict is THIS build's. For a scenario that builds more
        # than once, where `build_and_wait`'s "idle and terminal" is also
        # true of the previous build for a moment after the dispatch.
        #
        # THE WITNESS IS THE SERVER'S UPLOAD ID. The server mints one per
        # upload, and in the same transition it drops the build the previous
        # payload had and that build's error
        # (`ppf-cts-core/src/transitions/mod.rs`, `UploadLanded`). Every
        # status response carries the id beside the status, and the engine
        # takes both from one response, so a terminal state seen under an id
        # that differs from the one held at dispatch can only be the new
        # build's. That holds whatever the two builds' verdicts are and
        # whether or not their payloads differ, and it is persistent state:
        # nothing here depends on catching a phase between two polls.
        #
        # A build dispatched while the project's folder is unknown (just
        # after a project switch, before the server answers for the new
        # name) is dropped, and the answer then restores the previous
        # build's id and verdict, which would read as this build's. So the
        # folder is waited for first.
        deadline = time.time() + timeout
        while not self.facade.engine.state.remote_root:
            if time.time() > deadline:
                raise RuntimeError(
                    f"build {message!r}: the server never answered for the "
                    f"project, so no build could be dispatched")
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            time.sleep(0.05)
        data_hash = self.encoder_mesh.compute_data_hash(bpy.context)
        param_hash = self.encoder_param.compute_param_hash(bpy.context)
        data_bytes, param_bytes = self.encode_payload()
        before = self.facade.engine.state.server_upload_id
        self.trail_start()
        self.com.build_pipeline(
            data=data_bytes, param=param_bytes,
            data_hash=data_hash, param_hash=param_hash, message=message,
            on_landed=self.record_transfer(),
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            self.trail_collect()
            s = self.facade.engine.state
            if (s.activity.name == "IDLE"
                    and s.solver.name in ("READY", "RESUMABLE", "FAILED")
                    and s.server_upload_id != before):
                return s.solver.name, (s.server_error or "")
            time.sleep(0.05)
        s = self.facade.engine.state
        trail = self.trail_text()
        raise RuntimeError(
            f"build {message!r} did not produce its own verdict within "
            f"{timeout}s: solver={s.solver.name} activity={s.activity.name} "
            f"upload id {s.server_upload_id!r} (was {before!r}) "
            f"server={s.server.name} error={s.error!r} "
            f"server_error={(s.server_error or '')[:200]!r}\n"
            f"events since the dispatch, poll ticks left out:\n{trail}")

    def taken_up(self, accepted, what):
        # run() and resume() answer False for a request the add-on refuses
        # (one is in flight, say) and write nothing else: a scenario that
        # ignored the answer then waited out its whole bound for a run that
        # had never been asked for. Name the refusal at once.
        if not accepted:
            s = self.facade.engine.state
            raise RuntimeError(
                f"{what} was refused: solver={s.solver.name} "
                f"activity={s.activity.name} server={s.server.name} "
                f"error={s.error!r} start_refusal={s.start_refusal!r}")

    def run_and_wait(self, *, timeout=90.0):
        self.taken_up(self.com.run(), "Run")
        return self._await_running_then_ready(timeout=timeout)

    def resume_and_wait(self, *, timeout=90.0):
        self.taken_up(self.com.resume(), "Resume")
        return self._await_running_then_ready(timeout=timeout)

    def _await_running_then_ready(self, *, timeout):
        # 0.05s poll cadence, because a single solver step's RUNNING phase
        # can be shorter than a coarse poll interval and be missed
        # entirely. We treat
        # ``frame growth since entry`` as conclusive evidence the solver
        # did transition through RUNNING, even if the poll cadence
        # skipped the phase label. ``> start_frame`` (not ``> 0``) so
        # a stale tail from a prior run cannot trigger saw_running
        # before the new run has actually advanced.
        start_frame = self.facade.engine.state.frame
        saw_running = False
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            s = self.facade.engine.state
            if s.solver.name == "RUNNING" or s.frame > start_frame:
                saw_running = True
            if saw_running and s.solver.name in ("READY", "RESUMABLE"):
                return saw_running
            if s.solver.name == "FAILED":
                return saw_running
            time.sleep(0.05)
        # A run still at work is not a run that was waited for: returned as
        # one, what came next met a running solver (a Fetch All refused, say).
        s = self.facade.engine.state
        if s.solver.name in ("STARTING", "RUNNING", "SAVING"):
            raise RuntimeError(
                f"the run is not over after {timeout:.0f} s: "
                f"solver={s.solver.name} frame={s.frame}")
        return saw_running

    def force_frame_query(self, *, expected_frames, timeout=30.0):
        # PollTick stops emitting DoQuery once solver leaves the
        # sim-running set, so state.frame can lag behind the actual
        # final count after a run completes. QueryRequested has only
        # the ``not state.busy`` guard, so we drive it until state.frame
        # catches up.
        #
        # Or until it cannot. A run of N frames ends on frame N - 1, so a
        # caller asking for N (several do) used to hold this loop for its
        # whole timeout, a minute apiece in CI, and then return anyway. Once
        # the solver has stopped, the frame a finished query reports is the
        # server's final one: when FINAL_AGREE answered queries in a row
        # report the same frame, no later query can report more, and the
        # loop returns with what the timeout would have left it.
        FINAL_AGREE = 3
        deadline = time.time() + timeout
        in_flight = False
        agreeing, last_frame = 0, None
        while time.time() < deadline:
            s = self.facade.engine.state
            if not s.busy:
                if in_flight:
                    # The query dispatched earlier has been answered.
                    stopped = s.solver.name not in ("STARTING", "RUNNING", "SAVING")
                    agreeing = agreeing + 1 if (stopped and s.frame == last_frame) else 1
                    last_frame = s.frame
                    if stopped and agreeing >= FINAL_AGREE:
                        self.log(f"force_frame_query: frame {s.frame} is final "
                                 f"(asked for {expected_frames})")
                        return
                self.facade.engine.dispatch(
                    self.events.QueryRequested(request={}, message=""))
                in_flight = True
            self.facade.tick()
            if self.facade.engine.state.frame >= expected_frames:
                # The query dispatched just above may still be in flight,
                # which holds the engine at EXECUTING. Returning now hands
                # the caller a busy engine, and the next request it makes
                # (a fetch, say) has a ``not state.busy`` guard and is
                # dropped without a word.
                self.wait_not_busy(timeout=max(0.0, deadline - time.time()))
                return
            time.sleep(0.2)

    def wait_not_busy(self, *, timeout=15.0):
        # Tick until the engine's activity is IDLE, so the request the
        # caller dispatches next is accepted. True once it is.
        deadline = time.time() + timeout
        while True:
            self.facade.tick()
            if not self.facade.engine.state.busy:
                return True
            if time.time() >= deadline:
                return False
            time.sleep(0.05)

    def wait_run_admitted(self, *, timeout=30.0):
        # Poll until the solver is in a state a Run is taken up from (the
        # reducer's Run guard: READY, RESUMABLE or FAILED, and idle). Raises
        # with the state it ended in when that never comes.
        deadline = time.time() + timeout
        while True:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            state = self.facade.engine.state
            if not state.busy and state.solver.name in ("READY", "RESUMABLE", "FAILED"):
                return
            if time.time() >= deadline:
                raise RuntimeError(
                    f"no Run is taken up after {timeout:.0f} s: solver={state.solver.name} "
                    f"activity={state.activity.name} server={state.server.name} "
                    f"error={state.error!r}")
            time.sleep(0.1)

    def settle_idle(self, *, timeout=15.0, stable_for=0.3):
        # Wait for activity=IDLE for ``stable_for`` consecutive seconds.
        # Drains in-flight live-fetch / query side effects so the next
        # dispatch starts from a known clean state.
        #
        # 0.3 s, three ticks at the 0.1 s poll below. With the solver stopped
        # a PollTick starts nothing (transitions.py, `case PollTick()`), so
        # the engine leaves IDLE only for work already in flight, which the
        # next tick shows; the 1 s this used to hold was a floor paid by all
        # 81 call sites, every one of them, on the passing path.
        deadline = time.time() + timeout
        stable_since = None
        while time.time() < deadline:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            if self.facade.engine.state.activity.name == "IDLE":
                if stable_since is None:
                    stable_since = time.time()
                elif time.time() - stable_since >= stable_for:
                    return True
            else:
                stable_since = None
            time.sleep(0.1)
        return False

    def fetch_and_drain(self, *, fetch_timeout=60.0, drain_timeout=30.0):
        # Reset _fetched (forces re-download of all frames so the
        # live-fetch race we documented in memory can't drop any),
        # dispatch FetchRequested, drain the modal in-driver via
        # direct apply_animation calls (the modal can't fire while we
        # hold the main thread).
        # It returns only with every frame applied, and raises otherwise: a
        # refused or unfinished fetch leaves the PC2 caches with whatever the
        # live fetch delivered, which holds the start pose in between and
        # still has the full sample count.
        self.wait_not_busy(timeout=fetch_timeout)
        self.facade.runner.clear_fetched_frames()
        fetch_id = self.com.fetch()
        self.taken_up(fetch_id, "Fetch All")
        deadline = time.time() + fetch_timeout
        while time.time() < deadline:
            self.facade.engine.dispatch(self.events.PollTick())
            self.facade.tick()
            s = self.facade.engine.state
            # IDLE after an accepted fetch is a fetch that has ended, whatever
            # the solver: a FAILED one never turns READY.
            if s.activity.name in ("APPLYING", "IDLE"):
                break
            time.sleep(0.2)

        runner = self.facade.runner
        # ``drain_timeout`` bounds a stall, not the whole drain: on a loaded
        # host one frame can take over half a second to apply.
        deadline = time.time() + drain_timeout
        applied = total = most = 0
        while time.time() < deadline:
            self.facade.tick()
            self.client.apply_animation()
            with runner._anim_lock:
                queued = len(runner._anim_frames)
                applied = runner._anim_applied
                total = runner._anim_total
            if applied > most:
                most = applied
                deadline = time.time() + drain_timeout
            # The engine leaves APPLYING on a later pump when the last frame
            # went in before it had left FETCHING.
            if (queued == 0 and total > 0 and applied >= total
                    and self.facade.engine.state.activity.name == "IDLE"):
                break
            # Ended with nothing left to apply: no frames, or it failed.
            if queued == 0 and self.facade.engine.state.activity.name == "IDLE":
                break
            time.sleep(0.1)
        s = self.facade.engine.state
        # ``total`` is what was asked of the server, and ``s.frame`` the last
        # frame it reports: a run's frames are 1 to that one.
        if s.solver.name == "FAILED" and not s.frame:
            raise RuntimeError(
                f"the solver failed before its first frame: {s.error}")
        if (s.completed_fetch != fetch_id or queued or applied < total
                or total < s.frame):
            raise RuntimeError(
                f"Fetch All did not bring every frame: applied={applied} "
                f"total={total} queued={queued} server frame={s.frame} "
                f"solver={s.solver.name} activity={s.activity.name} "
                f"error={s.error!r}")
        return applied, total

    # -- artifact lookup --

    def find_pc2_for(self, obj):
        for mod in obj.modifiers:
            if mod.type == "MESH_CACHE" and mod.cache_format == "PC2":
                return bpy.path.abspath(mod.filepath) if mod.filepath else None
        return None

    def has_mesh_cache(self, obj):
        return any(m.type == "MESH_CACHE" for m in obj.modifiers)

    def read_pc2(self, path):
        with open(path, "rb") as f:
            f.read(12)
            version, n_verts = struct.unpack("<II", f.read(8))
            f.read(8)
            (n_samples,) = struct.unpack("<I", f.read(4))
            body = f.read(n_samples * n_verts * 3 * 4)
        return np.frombuffer(body, dtype="<f4").reshape(n_samples, n_verts, 3)

    # -- staged-modal operator probe --

    def staged_stub(self, op_cls):
        # Fresh StagedStub bound to ``op_cls`` (SOLVER_OT_Run /
        # SOLVER_OT_Transfer) and the addon's AsyncOperator machinery.
        async_op = __import__(self.pkg + ".core.async_op",
                              fromlist=["AsyncOperator", "StageAbort"])
        return StagedStub(async_op, op_cls)


class StagedStub:
    # Stand-in operator ``self`` for the staged-modal action operators
    # (Transfer / Run). Their execute() defers the real work -- scene
    # encode, click-time drift checks, the engine dispatch -- to
    # AsyncOperator.start_stages, which runs one (label, fn) stage per
    # modal TIMER tick. The rig driver holds the main thread so no TIMER
    # fires, so this stub borrows the real stage machinery and exposes
    # drain_stages() to pump every stage synchronously, reproducing what
    # the modal does across ticks. report() is captured for assertions
    # and setup_modal() is faked so no real window-manager timer /
    # modal_handler is registered.
    #
    # execute() builds its stage list from ``self._stage_*`` bound methods
    # that live on the real operator class, so __getattr__ delegates any
    # attribute this stub does not define to ``op_cls``, bound to ``self``
    # -- the operator's own execute()/_stage_*()/is_complete() then run
    # with self=stub while resolving their module globals normally.
    auto_redraw = False
    at_once = False
    _stages = None
    _stage_index = 0
    _timer = None

    def __init__(self, async_op_mod, op_cls):
        self._aop = async_op_mod
        self._op_cls = op_cls
        self.captured = []
        self.modal_set_up = False
        self._mode = None
        self._start_time = 0.0

    def __getattr__(self, name):
        # Only reached for attributes not found on the instance/StagedStub.
        # Never delegate the dunders we set in __init__ (guards recursion).
        if name in ("_aop", "_op_cls"):
            raise AttributeError(name)
        attr = getattr(self._op_cls, name)
        if callable(attr):
            return attr.__get__(self, type(self))
        return attr

    def report(self, kind, msg):
        self.captured.append((tuple(kind), msg))

    def setup_modal(self, context):
        self.modal_set_up = True

    def error(self, needle=""):
        # First captured ERROR message containing ``needle`` (any if empty).
        for kind, msg in self.captured:
            if "ERROR" in kind and (not needle or needle in msg):
                return msg
        return ""

    # start_stages / _run_stage_tick / _end_stages / cleanup_modal are
    # called as ``self.<name>(...)`` from the operator's execute() and from
    # drain_stages; delegate each to the real unbound AsyncOperator method.
    def start_stages(self, context, stages, at_once=False):
        return self._aop.AsyncOperator.start_stages(
            self, context, stages, at_once=at_once)

    _stage_owner = None

    def _end_stages(self, failure=""):
        return self._aop.AsyncOperator._end_stages(self, failure)

    def cleanup_modal(self, context):
        return self._aop.AsyncOperator.cleanup_modal(self, context)

    def drain_stages(self, context):
        # Pump every staged (label, fn) the way AsyncOperator.modal would,
        # one per tick. Returns {"CANCELLED"} if a stage raised StageAbort
        # (the message is in ``captured``), or None when all stages ran
        # (the real modal would then fall through to the is_complete wait).
        tick = self._aop.AsyncOperator._run_stage_tick
        while self._stages is not None:
            res = tick(self, context)
            if res is None:
                return None
            if res == {"CANCELLED"}:
                return res
            # {"PASS_THROUGH"}: more stages remain; keep pumping.
        return None
"""
