# File: scenarios/bl_mac_native_probe_not_counted.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A QUESTION PUT TO THE SOLVER BINARY IS NOT "ANOTHER SOLVER RUNNING".
#
# Transfer's build asks the solver ``--probe`` before it exports the scene. On
# macOS the first launch of a new binary is held for seconds while the system
# checks it (measured: 4.5 s, then instant), and the panel polls many times a
# second. A poll that landed in that window counted the probe as a solver left
# behind and drew "Other solvers running on the server: 1" with Stop Other
# Solvers, on a machine where nothing ran, the first time only.
#
# The server counts processes named like the solver whose command line does
# not name this project's output. A process that only asks (``--probe``,
# ``--backend``, ``--version``) runs no scene and is left out; a real run on
# another project's output is still counted.
#
# Stand-ins are a tiny compiled program (``cc``, from the Xcode tools every
# Mac dev box has) named ``ppf-contact-solver`` that sleeps, started with the
# arguments the real launches carry. A shell script would not do: the process
# table lists it under ``bash``, so the scan never sees it. The server is the
# rig's own, built from this tree.
#
#   A. a_probe_is_not_counted -- with a stand-in started as ``--probe`` alive,
#      the status says 0 other solvers and no Stop Other Solvers button.
#   B. a_run_elsewhere_is_counted -- with a stand-in started on another
#      project's ``--output`` alive too, the count is 1 and the button is
#      offered: the scan still sees solvers, so A is not an empty scan.
#   C. the_count_follows_the_run_only -- with the run stand-in ended and the
#      probe one still alive, the count returns to 0.
#   D. backend_and_version_are_not_counted -- stand-ins started as
#      ``--backend`` and as ``--version`` are not counted either.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
PLATFORMS = ("darwin",)
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import subprocess
import tempfile
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

procs = []
try:
    dh = DriverHelpers(pkg, result)
    engine = dh.facade.engine

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2.0)
    sheet = bpy.context.object
    sheet.name = "ProbeSheet"
    dh.save_blend(PROBE_DIR, "mac_native_probe_not_counted.blend")
    root = dh.configure_state(
        project_name="probe_not_counted", frame_count=8, gravity=(0.0, 0.0, -9.8),
    )
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(sheet.name)
    dh.encode_payload()
    dh.connect_mac_native(
        local_path=LOCAL_PATH, server_port=SERVER_PORT,
        project_name=root.state.project_name,
    )

    def pump(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not dh.com.busy():
                dh.com.query(message="rig: status")
            engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate(engine.state):
                return True
            time.sleep(0.1)
        return False

    def settled_count(want, timeout=20.0):
        # The server keeps one scan for a second of polls, so ask until the
        # answer holds for a while instead of reading the first one.
        pump(lambda s: s.other_solvers == want, timeout)
        pump(lambda s: False, 2.5)
        return engine.state.other_solvers

    tmp = tempfile.mkdtemp(prefix="ppf-probe-standin-")
    standin = os.path.join(tmp, "ppf-contact-solver")
    source = os.path.join(tmp, "standin.c")
    with open(source, "w") as f:
        f.write("#include <unistd.h>\nint main(void) { sleep(120); return 0; }\n")
    subprocess.run(["cc", "-o", standin, source], check=True)

    def start(*args):
        p = subprocess.Popen([standin, *args], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        return p

    other_out = os.path.join(tmp, "elsewhere", "session", "output")
    os.makedirs(other_out)

    # The panel's own rule for offering the button.
    def offered():
        return engine.state.other_solvers > 0

    probe = start("--probe")
    time.sleep(0.5)
    a = settled_count(0)
    dh.record("A_a_probe_is_not_counted", a == 0 and not offered(),
              {"count": a, "probe_alive": probe.poll() is None})

    run = start("--output", other_out)
    time.sleep(0.5)
    b = settled_count(1)
    dh.record("B_a_run_elsewhere_is_counted", b == 1 and offered(),
              {"count": b, "projects": list(engine.state.other_solver_projects)})

    run.terminate()
    run.wait(timeout=10)
    c = settled_count(0)
    dh.record("C_the_count_follows_the_run_only",
              c == 0 and not offered() and probe.poll() is None,
              {"count": c, "probe_alive": probe.poll() is None})

    extra = [start("--backend"), start("--version")]
    time.sleep(0.5)
    d = settled_count(0)
    dh.record("D_backend_and_version_are_not_counted",
              d == 0 and all(p.poll() is None for p in extra), {"count": d})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
finally:
    for p in procs:
        if p.poll() is None:
            p.terminate()
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
