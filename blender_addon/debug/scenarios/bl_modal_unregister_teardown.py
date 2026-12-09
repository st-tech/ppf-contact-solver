# File: scenarios/bl_modal_unregister_teardown.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Disabling or reloading the add-on while one of its modal operators runs
# tears that operator down as its own cancel() would: no event timer is
# left behind and the job it was running is ended.
#
# Background: Blender does not call cancel() on an operator whose class is
# unregistered; it frees the operator and its handler and leaves the
# cleanup to whoever unregisters. A Connect caught mid-handshake then left
# its 0.25 s event timer sending TIMER events into the window for the rest
# of the session, and a Capture Deformation left its 0.01 s timer, its job
# marked as running (every Capture button stayed disabled) and the scene
# on the frame it was sampling. Resolve All Intersections also left its
# background run going and the panel marked busy, with both its buttons
# disabled.
#
# A modal probe with no timer of its own counts the TIMER events the window
# receives, with tooltips off so that no tooltip timer is among them. The
# connection is stubbed into a handshake that never ends, and the
# intersection run into one that never finishes.
#
#   A. modals_running: Connect, Capture Deformation and Resolve All
#      Intersections are attached
#      and the probe receives timer events (the control).
#   B. modals_gone_after_unregister: unregistering the modules that own
#      them detaches all three.
#   C. no_timer_left_after_unregister: after the unregister, the probe
#      receives no TIMER event for one and a half seconds, counted once no
#      TIMER has arrived for half a second and ten event loop passes (at
#      most five seconds after the unregister), so a queued event delivered
#      late, or the last tick of the frame pump finishing by itself, is not
#      counted and a timer left ticking is.
#   D. capture_job_ended: the capture job is no longer marked running and
#      the scene is back on the frame it was on before the capture.
#   E. resolve_run_ended: the intersection run was stopped and the panel is
#      no longer marked busy.
#
# Pure UI scenario: no server, no solver, no transfer. Needs the event loop,
# so it does not run headless.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): it drives a modal operator, which needs an event loop.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, tempfile, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


class PPF_RIG_OT_timer_probe(bpy.types.Operator):
    bl_idname = "ppf_rig.timer_probe"
    bl_label = "Rig timer probe"
    bl_options = {"INTERNAL"}
    timer_events = 0

    def invoke(self, context, event):
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "TIMER":
            type(self).timer_events += 1
        return {"PASS_THROUGH"}


SETTLE_TICK = 0.05
QUIET_SECONDS = 0.5
QUIET_TICKS = 10
SETTLE_BOUND = 5.0


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


main_panel = __import__(pkg + ".ui.main_panel", fromlist=["register"])
co = __import__(pkg + ".ui.connection_ops", fromlist=["com"])
sd = __import__(pkg + ".ui.dynamics.static_deform_ops",
                fromlist=["is_capture_running"])
groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
sio = __import__(pkg + ".mesh_ops.shell_intersection_ops", fromlist=["Run"])
saved_run = sio.Run


class EndlessRun:
    # Stands in for the background untangle: it never finishes, so the
    # operator stays modal until something ends it.
    killed = False
    stage, iteration, pairs, status = "", 0, 0, {}
    finished = canceled = False

    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def cancel(self):
        self.canceled = True

    def kill(self):
        type(self).killed = True

solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
com = co.com
stubbed = ("is_connecting", "is_connected", "connect_linux_native")
saved = {name: getattr(com, name) for name in stubbed}
handshaking = {"on": False}
window = bpy.context.window_manager.windows[0]
st = {"phase": "start"}


def attached():
    return sorted(op.bl_idname for op in window.modal_operators
                  if op is not None and op.bl_idname in (
                      "SSH_OT_run_command",
                      "OBJECT_OT_capture_static_deformation",
                      "OBJECT_OT_resolve_all_intersections"))


def deforming_static():
    ng = bpy.data.node_groups.new("_rig_sp", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT",
                            socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT",
                            socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    sp = ng.nodes.new("GeometryNodeSetPosition")
    sp.inputs["Offset"].default_value = (0.0, 0.0, 0.3)
    ng.links.new(gin.outputs[0], sp.inputs["Geometry"])
    ng.links.new(sp.outputs["Geometry"], gout.inputs[0])
    mesh = bpy.data.meshes.new("RigStatic")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                     [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("RigStatic", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.modifiers.new("Deform", "NODES").node_group = ng
    bpy.context.view_layer.update()
    solver_api.create_group("RigStaticG", "STATIC").add(obj.name)
    data = groups.get_addon_data(bpy.context.scene)
    for index in range(groups.N_MAX_GROUPS):
        group = getattr(data, f"object_group_{index}", None)
        if group is not None and group.active and group.object_type == "STATIC":
            group.assigned_objects_index = 0
            return index
    return -1


def tick():
    phase = st["phase"]
    if phase == "start":
        # Blender's tooltip timer is a TIMER event too: a mouse move it
        # synthesizes after a redraw (the pointer never moves here) starts
        # it, and on a loaded host it lands in the count. Tooltips off
        # leaves the add-on's own timers as the only ones in the window.
        st["show_tooltips"] = bpy.context.preferences.view.show_tooltips
        bpy.context.preferences.view.show_tooltips = False
        bpy.utils.register_class(PPF_RIG_OT_timer_probe)
        root = groups.get_addon_data(bpy.context.scene)
        root.ssh_state.server_type = "LINUX_NATIVE"
        root.ssh_state.linux_native_path = tempfile.mkdtemp()
        if not root.state.project_name:
            root.state.project_name = "rig"
        # A capture long enough to still be running at the unregister.
        root.state.frame_count = 1000000
        group_index = deforming_static()
        bpy.context.scene.frame_set(7)
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(3.0, 0.0, 0.0))
        solver_api.create_group("RigShellG", "SHELL").add(
            bpy.context.active_object.name)
        sio.Run = EndlessRun
        com.is_connecting = lambda: handshaking["on"]
        com.is_connected = lambda: False
        com.connect_linux_native = (
            lambda *a, **k: handshaking.__setitem__("on", True))
        with bpy.context.temp_override(window=window):
            st["connect"] = sorted(bpy.ops.ssh.run_command())
            st["resolve"] = sorted(bpy.ops.object.resolve_all_intersections(
                "INVOKE_DEFAULT"))
            # A capture is refused while Resolve All runs, and the other way
            # round (bl_mesh_edits_wait_for_scene_jobs); this scenario is about
            # the teardown of every modal at once, so the refusal is lifted for
            # the one start.
            refusal = sd._resolve_refusal
            sd._resolve_refusal = lambda: ""
            try:
                st["capture"] = sorted(bpy.ops.object.capture_static_deformation(
                    group_index=group_index))
            finally:
                sd._resolve_refusal = refusal
            bpy.ops.ppf_rig.timer_probe("INVOKE_DEFAULT")
        PPF_RIG_OT_timer_probe.timer_events = 0
        st["phase"] = "running"
        return 0.5
    if phase == "running":
        running = attached()
        events = PPF_RIG_OT_timer_probe.timer_events
        capturing = sd.is_capture_running()
        record("A_modals_running",
               len(running) == 3 and capturing and events >= 2,
               {"connect": st["connect"], "capture": st["capture"],
                "resolve": st["resolve"],
                "attached": running, "capture_running": capturing,
                "timer_events": events})
        sd.unregister()
        main_panel.unregister()
        sio.unregister()
        left = attached()
        record("B_modals_gone_after_unregister", not left, {"attached": left})
        handshaking["on"] = False
        st["phase"] = "settle"
        st["settle_began"] = time.monotonic()
        st["quiet_since"] = time.monotonic()
        st["quiet_ticks"] = 0
        st["seen"] = PPF_RIG_OT_timer_probe.timer_events
        return SETTLE_TICK
    if phase == "settle":
        # A TIMER event already queued when a timer went can still be
        # delivered, late on a loaded host, and the frame pump, which stops
        # by itself once idle, can tick once more. So the count starts only
        # once no TIMER has arrived for a quiet window of wall time and of
        # event loop passes. A timer left ticking never lets the window
        # close; past the bound the count starts anyway and sees its ticks.
        now = time.monotonic()
        seen = PPF_RIG_OT_timer_probe.timer_events
        if seen != st["seen"]:
            st["seen"] = seen
            st["quiet_since"] = now
            st["quiet_ticks"] = 0
        else:
            st["quiet_ticks"] += 1
        quiet = (now - st["quiet_since"] >= QUIET_SECONDS
                 and st["quiet_ticks"] >= QUIET_TICKS)
        if not quiet and now - st["settle_began"] < SETTLE_BOUND:
            return SETTLE_TICK
        st["settled_quiet"] = quiet
        st["settle_seconds"] = round(now - st["settle_began"], 3)
        PPF_RIG_OT_timer_probe.timer_events = 0
        st["phase"] = "after"
        return 1.5
    events = PPF_RIG_OT_timer_probe.timer_events
    record("C_no_timer_left_after_unregister", events == 0,
           {"timer_events": events, "settled_quiet": st["settled_quiet"],
            "settle_seconds": st["settle_seconds"]})
    capturing = sd.is_capture_running()
    frame = bpy.context.scene.frame_current
    record("D_capture_job_ended", not capturing and frame == 7,
           {"capture_running": capturing, "frame": frame, "expected_frame": 7})
    busy = sio.get_busy()
    record("E_resolve_run_ended", EndlessRun.killed and busy is None,
           {"run_killed": EndlessRun.killed, "busy": busy})
    sio.Run = saved_run
    bpy.context.preferences.view.show_tooltips = st["show_tooltips"]
    for name, value in saved.items():
        setattr(com, name, value)
    sio.register()
    main_panel.register()
    sd.register()
    return None


try:
    if bpy.app.background:
        result["errors"].append("needs the event loop; cannot run headless")
    else:
        DEFERRED = tick
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
