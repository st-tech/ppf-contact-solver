# File: scenarios/bl_artist_session_buttons.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A whole session the way an artist works it, with real physics.
#
# Every step is a button's own operator, pressed only once its poll() enables
# it, and Blender's own event loop does the rest (DEFERRED in
# blender_harness): the driver never ticks the add-on, dispatches an event or
# calls the communicator to move the session on. It waits on what the
# operators leave behind and reads the result off the timeline. The add-on
# starts its own server, on its own port and data root.
#
# What stands in for the artist's hands: a panel field is set as a property,
# a vertex selection is made on the edit mesh, and the pin's name is passed to
# Create in place of the dialog that asks for it. No mouse or keyboard event
# is synthesized.
#
# The scene is a cloth pinned along one edge and a soft cube falling clear of
# it, so the answer is known without a reference run.
#
# Checks:
#   A. every_button_was_enabled_when_its_turn_came
#         Connect, Start Server, Transfer, Run, Fetch All Animation, Stop
#         Server and Disconnect, in that order, each enabled by the one before.
#   B. cube_falls_as_gravity_says
#         The solid's centroid drops g T (T + h) / 2, the backward Euler fall
#         over the run, and it keeps its shape.
#   C. cloth_hangs_from_its_pinned_edge
#         The pinned vertices stay put while the far edge drops, by no more
#         than a free fall would, and no edge stretches much.
#   D. server_stops_with_the_session
#         The server the add-on started is gone after Stop Server.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)

# Everything here is Blender's event loop at work.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import os
import socket
import sys
import time
import traceback

import bmesh

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
REPO = "<<REPO>>"
BUILD_PYTHON = "<<BUILD_PYTHON>>"
# 0.2 s of motion: small on purpose, this runs in CI.
FRAME_COUNT = 7
FRAME_RATE = 30
STEP_SIZE = 0.01
CLOTH_CUTS = 4

SERVER_TYPE, PATH_FIELD, BACKEND_TYPE, NO_SPAWN = {
    "win32": ("WIN_NATIVE", "win_native_path", "win_native",
              "PPF_WIN_NATIVE_NO_SPAWN"),
    "darwin": ("MAC_NATIVE", "mac_native_path", "mac_native",
               "PPF_MAC_NATIVE_NO_SPAWN"),
}.get(sys.platform, ("LINUX_NATIVE", "linux_native_path", "linux_native",
                     "PPF_LINUX_NATIVE_NO_SPAWN"))


def free_port():
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def in_viewport():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    return bpy.context.temp_override(window=window, area=area, region=region)


def press(name, **props):
    # A button press: refused here if the panel would draw it greyed out.
    category, op = name.split(".")
    button = getattr(getattr(bpy.ops, category), op)
    with in_viewport():
        if not button.poll():
            raise RuntimeError(f"{name} is greyed out")
        verdict = button("INVOKE_DEFAULT", **props)
    if "CANCELLED" in verdict:
        raise RuntimeError(f"{name} was cancelled")
    dh.log(f"pressed {name}: {sorted(verdict)}")


def enabled(name):
    category, op = name.split(".")
    with in_viewport():
        return getattr(getattr(bpy.ops, category), op).poll()


def until(what, done, timeout):
    # Hand the main thread back until `done()` holds.
    deadline = time.monotonic() + timeout
    while not done():
        state = dh.facade.engine.state
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"waited {timeout}s for {what}: phase={state.phase.name} "
                f"server={state.server.name} solver={state.solver.name} "
                f"status={dh.com.info.status.value!r} error={state.error!r}")
        yield 0.1


def world_points(obj):
    # What the viewport shows at the current frame: modifiers applied.
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [evaluated.matrix_world @ v.co for v in evaluated.data.vertices]


def edge_stretch(obj, start, now):
    worst = 0.0
    for edge in obj.data.edges:
        a, b = edge.vertices
        rest = (start[a] - start[b]).length
        worst = max(worst, abs((now[a] - now[b]).length - rest) / rest)
    return worst


def build_scene():
    # The Add menu, the group panel's buttons and its Type dropdown.
    with in_viewport():
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=CLOTH_CUTS, y_subdivisions=CLOTH_CUTS, size=0.5,
            location=(0.0, 0.0, 1.0))
        cloth = bpy.context.active_object
        cloth.name = "Cloth"
        bpy.ops.mesh.primitive_cube_add(size=0.2, location=(1.0, 0.0, 1.0))
        cube = bpy.context.active_object
        cube.name = "Cube"
    dh.save_blend(PROBE_DIR, "artist_session.blend")

    for index, (obj, kind) in enumerate(((cloth, "SHELL"), (cube, "SOLID"))):
        press("object.create_group")
        group = getattr(addon, f"object_group_{index}")
        group.object_type = kind
        with in_viewport():
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
        press("object.add_objects_to_group", group_index=index)
        assert len(group.assigned_objects) == 1, f"{obj.name} was not added"

    # Edit mode, select the edge at smallest x, Create under Pins.
    with in_viewport():
        bpy.ops.object.select_all(action="DESELECT")
        cloth.select_set(True)
        bpy.context.view_layer.objects.active = cloth
        bpy.ops.object.mode_set(mode="EDIT")
    mesh = bmesh.from_edit_mesh(cloth.data)
    low = min(v.co.x for v in mesh.verts)
    for item in list(mesh.faces) + list(mesh.edges) + list(mesh.verts):
        item.select = False
    pinned = []
    for v in mesh.verts:
        if v.co.x < low + 1e-6:
            v.select = True
            pinned.append(v.index)
    bmesh.update_edit_mesh(cloth.data)
    with in_viewport():
        if not bpy.ops.object.create_pin_vertex_group.poll():
            raise RuntimeError("object.create_pin_vertex_group is greyed out")
        bpy.ops.object.create_pin_vertex_group(group_index=0, vg_name="Hem")
        bpy.ops.object.mode_set(mode="OBJECT")
    return cloth, cube, pinned


def session():
    cloth, cube, pinned = build_scene()
    start = {obj.name: [obj.matrix_world @ v.co for v in obj.data.vertices]
             for obj in (cloth, cube)}

    press("ssh.run_command")  # Connect
    yield from until("Start Server to be enabled",
                     lambda: enabled("ssh.start_server"), 60.0)
    press("ssh.start_server")
    yield from until("Transfer to be enabled",
                     lambda: enabled("solver.transfer"), 90.0)
    server = getattr(dh.facade.runner.backend, "_process", None)
    assert server is not None, "the add-on attached to a server it did not start"
    spawned.append(server)

    press("solver.transfer")
    yield from until("the build to end and Run to be enabled",
                     lambda: enabled("solver.run"), 120.0)
    # Run is also enabled after a build that failed, so ask which it was.
    status = dh.com.info.status.name
    assert status == "READY", f"the build did not succeed: status {status}"

    press("solver.run")
    yield from until(
        "the run to end",
        lambda: dh.facade.engine.state.frame >= FRAME_COUNT - 1
        and enabled("solver.fetch_remote_data"), 180.0)

    press("solver.fetch_remote_data")
    yield from until(
        "every frame to be on the mesh",
        lambda: len(addon.state.fetched_frame) >= FRAME_COUNT - 1
        and not dh.com.busy() and enabled("ssh.stop_server"), 60.0)
    # Fetch starts playback when it finishes; stop it before reading.
    yield 1.0
    with in_viewport():
        if bpy.context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)

    scene = bpy.context.scene
    with in_viewport():
        scene.frame_set(FRAME_COUNT)
    end = {obj.name: world_points(obj) for obj in (cloth, cube)}

    gravity = -addon.state.gravity_3d[2]
    seconds = (FRAME_COUNT - 1) / FRAME_RATE
    fall = gravity * seconds * (seconds + STEP_SIZE) / 2.0

    n = len(end["Cube"])
    moved = [sum(b[k] - a[k] for a, b in zip(start["Cube"], end["Cube"])) / n
             for k in range(3)]
    cube_stretch = edge_stretch(cube, start["Cube"], end["Cube"])
    dh.record(
        "B_cube_falls_as_gravity_says",
        abs(-moved[2] - fall) <= 0.03 * fall
        and max(abs(moved[0]), abs(moved[1])) <= 0.005
        and cube_stretch <= 0.01,
        {"drop_m": -moved[2], "expected_m": fall, "sideways_m": moved[:2],
         "edge_stretch": cube_stretch})

    drops = [a.z - b.z for a, b in zip(start["Cloth"], end["Cloth"])]
    held = max((end["Cloth"][i] - start["Cloth"][i]).length for i in pinned)
    far_x = max(p.x for p in start["Cloth"])
    far = [d for d, p in zip(drops, start["Cloth"]) if p.x > far_x - 1e-6]
    cloth_stretch = edge_stretch(cloth, start["Cloth"], end["Cloth"])
    dh.record(
        "C_cloth_hangs_from_its_pinned_edge",
        len(pinned) > 1 and held <= 0.002
        and min(far) >= 0.25 * fall and max(drops) <= 1.1 * fall
        and cloth_stretch <= 0.1,
        {"pinned": len(pinned), "pinned_moved_m": held,
         "far_edge_drop_m": [min(far), max(far)], "free_fall_m": fall,
         "edge_stretch": cloth_stretch})

    press("ssh.stop_server")
    yield from until("the server to exit",
                     lambda: server.poll() is not None
                     and enabled("ssh.disconnect"), 60.0)
    dh.record("D_server_stops_with_the_session", server.poll() is not None,
              {"exit": server.poll()})
    press("ssh.disconnect")
    yield from until("the add-on to be offline",
                     lambda: dh.facade.engine.state.phase.name == "OFFLINE", 30.0)
    dh.record("A_every_button_was_enabled_when_its_turn_came", True,
              {"offline": True})


def restore():
    for proc in spawned:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def failed(exc):
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())


saved_env = {key: os.environ.get(key)
             for key in (NO_SPAWN, "PPF_CTS_DATA_ROOT", "PPF_CTS_BUILD_PYTHON")}
spawned = []
try:
    dh = DriverHelpers(pkg, result)
    # The add-on starts the server, as it does for an artist.
    os.environ.pop(NO_SPAWN, None)
    os.environ["PPF_CTS_DATA_ROOT"] = os.path.join(PROBE_DIR, "artist_data")
    # That server's build needs a Python with the frontend's packages. The
    # add-on names one only on a host with its own venv, so name the rig's,
    # as the rig does for the servers it starts. One already set wins.
    os.environ.setdefault("PPF_CTS_BUILD_PYTHON", BUILD_PYTHON)

    addon = dh.groups.get_addon_data(bpy.context.scene)
    # The panel's fields.
    addon.state.project_name = "artist_session"
    addon.state.frame_count = FRAME_COUNT
    addon.state.frame_rate = FRAME_RATE
    addon.state.step_size = STEP_SIZE
    bpy.context.scene.render.fps = FRAME_RATE
    addon.ssh_state.server_type = SERVER_TYPE
    setattr(addon.ssh_state, PATH_FIELD, REPO)
    addon.ssh_state.docker_port = free_port()
    addon.ssh_state.native_device = dh.resolve_native_device(BACKEND_TYPE, REPO)

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        restore()
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
    restore()
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    # Imported here: the orchestrator imports this package at load.
    import orchestrator

    body = _DRIVER_BODY.replace("<<REPO>>", REPO_ROOT_POSIX)
    return dl.DRIVER_LIB + body.replace(
        "<<BUILD_PYTHON>>", orchestrator.DEFAULT_PYTHON.replace("\\", "/"))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_every_button_was_enabled_when_its_turn_came",
                 "B_cube_falls_as_gravity_says",
                 "C_cloth_hangs_from_its_pinned_edge",
                 "D_server_stops_with_the_session"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    # The measurements are the point, so they are reported on a pass too.
    for name, info in sorted(checks.items()):
        verdict.setdefault("notes", []).append(f"  {name}: {info.get('details')}")
    return verdict
