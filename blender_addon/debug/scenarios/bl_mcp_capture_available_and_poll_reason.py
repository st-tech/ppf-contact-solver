# File: scenarios/bl_mcp_capture_available_and_poll_reason.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two things the panel shows that a tool left out, each read back from
# Blender through the code the panel itself asks.
#
#   A. ``capture_available_is_the_buttons_enable`` -- the Capture Deformation
#      button of a pin is enabled for a Hair Curves object that anything
#      moves (here its parent) and for a mesh with a deforming modifier, not
#      for a plain mesh and not on a PDRD group. get_pin_deformation_status
#      carries that answer as ``capture_available``, equal to
#      pin_object_supports_capture of the object, while its ``is_deforming``
#      keeps naming the modifier stack alone.
#   B. ``greyed_operator_gives_the_tooltip_reason`` -- get_ui_element_status
#      lists, for an operator that is not clickable, the reason its poll
#      gives the panel as the greyed button's tooltip (``unavailable_reason``)
#      and none for a clickable one.
#
#   C. ``an_operator_description_is_its_whole_first_paragraph`` -- the
#      description get_ui_element_status gives an operator is its docstring's
#      first paragraph on one line; the first line alone stopped mid-sentence
#      for every operator whose summary wraps.
#
# Assertion-only: no server / build / run.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    for existing in list(bpy.data.objects):
        bpy.data.objects.remove(existing, do_unlink=True)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    rid = [0]

    def call(name, arguments=None):
        rid[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {}, request_id=rid[0])
        return payload

    def must(name, arguments=None):
        payload = call(name, arguments)
        if payload.get("status") != "success":
            raise RuntimeError("%s(%r): %r" % (name, arguments, payload))
        return payload

    capture_ops = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                             fromlist=["pin_object_supports_capture"])
    scene = bpy.context.scene

    # A hair strand set moved only by its parent.
    curves = bpy.data.hair_curves.new("Hair")
    curves.add_curves([5, 5, 5])
    curves.attributes["position"].data.foreach_set(
        "vector",
        np.array([(0.05 * i, 0.0, 0.1 * c) for c in range(3) for i in range(5)],
                 dtype=np.float32).ravel(),
    )
    hair = bpy.data.objects.new("Hair", curves)
    bpy.context.collection.objects.link(hair)
    mover = bpy.data.objects.new("Mover", None)
    bpy.context.collection.objects.link(mover)
    hair.parent = mover
    for frame, x in ((1, 0.0), (10, 3.0)):
        mover.location.x = x
        mover.keyframe_insert("location", frame=frame)

    def mesh(name, x):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x, 5.0, 0.0))
        ob = bpy.context.object
        ob.name = name
        return ob

    deform = mesh("Deform", 0.0)
    deform.modifiers.new("Push", "DISPLACE")
    plain = mesh("Plain", 3.0)
    rigid = mesh("Rigid", 6.0)

    rod = must("create_group", {"name": "Hair", "type": "ROD"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": rod, "object_names": ["Hair"]})
    cloth = must("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    must("add_objects_to_group",
         {"group_uuid": cloth, "object_names": ["Deform", "Plain"]})
    pdrd = must("create_group", {"name": "Rigid", "type": "PDRD"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": pdrd, "object_names": ["Rigid"]})
    for name in ("Deform", "Plain", "Rigid"):
        must("create_vertex_group", {"object_name": name, "name": "Hold",
                                     "indices": [0]})

    def pin(group_uuid, identifier):
        args = {"group_uuid": group_uuid, "vertex_group_identifier": identifier}
        must("add_pin_vertex_group", args)
        return must("get_pin_deformation_status", args)

    hair_pin = pin(rod, "Hair::Roots")
    deform_pin = pin(cloth, "Deform::Hold")
    plain_pin = pin(cloth, "Plain::Hold")
    rigid_pin = pin(pdrd, "Rigid::Hold")

    truth = {
        "hair": bool(capture_ops.pin_object_supports_capture(hair)),
        "deform": bool(capture_ops.pin_object_supports_capture(deform)),
        "plain": bool(capture_ops.pin_object_supports_capture(plain)),
    }
    mcp_check(
        result, "A_capture_available_is_the_buttons_enable",
        truth == {"hair": True, "deform": True, "plain": False}
        and hair_pin["capture_available"] is True
        and hair_pin["is_deforming"] is False
        and deform_pin["capture_available"] is True
        and deform_pin["is_deforming"] is True
        and plain_pin["capture_available"] is False
        and rigid_pin["capture_available"] is False,
        {"truth": truth, "hair": hair_pin, "deform": deform_pin,
         "plain": plain_pin, "rigid": rigid_pin},
    )

    # ----- B --------------------------------------------------------
    listed = must("get_ui_element_status", {"element_type": "operator"})
    operators = listed["elements"]["operators"]
    grey = [o for o in operators if not o["clickable"]]
    with_reason = [o for o in grey if o.get("unavailable_reason")]
    clickable_with_reason = [o for o in operators
                             if o["clickable"] and "unavailable_reason" in o]
    # An operator whose poll names a reason: Render Animation running greys
    # the remove-from-group button with it.
    debug_ops = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
    real = debug_ops.is_render_anim_running
    debug_ops.is_render_anim_running = lambda: True
    try:
        busy = must("get_ui_element_status", {"element_type": "operator"})
    finally:
        debug_ops.is_render_anim_running = real
    named = {o["bl_idname"]: o.get("unavailable_reason")
             for o in busy["elements"]["operators"] if not o["clickable"]}
    reason = named.get("object.remove_object_from_group")
    mcp_check(
        result, "B_greyed_operator_gives_the_tooltip_reason",
        reason == "Render Animation is in progress; wait for it to finish"
        and not clickable_with_reason,
        {"reason": reason, "grey": len(grey), "with_reason": len(with_reason),
         "clickable_with_reason": clickable_with_reason[:3]},
    )

    # ----- C --------------------------------------------------------
    # The first paragraph of an operator's docstring, whole: Transfer's reads
    # "... overwriting data.pickle and param.pickle without touching ..." and
    # the listing stopped at "overwriting data.pickle and".
    def paragraph(doc):
        return " ".join((doc or "").strip().split("\n\n", 1)[0].split())

    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])
    expected = paragraph(solver_ui.SOLVER_OT_Transfer.__doc__)
    transfer = [o for o in operators if o["name"] == "SOLVER_OT_Transfer"]
    wrapped = "\n" in solver_ui.SOLVER_OT_Transfer.__doc__.strip().split("\n\n", 1)[0]
    mcp_check(
        result, "C_an_operator_description_is_its_whole_first_paragraph",
        wrapped and transfer and transfer[0]["description"] == expected
        and "param.pickle" in expected,
        {"wrapped": wrapped, "expected": expected,
         "transfer": transfer and transfer[0]["description"]},
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
