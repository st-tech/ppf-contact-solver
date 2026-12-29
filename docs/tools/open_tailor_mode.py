"""Frame two bodice pieces and start Tailor Mode for a viewport screenshot.

``PPF_CAPTURE_TAILOR`` is ``preview`` (both runs picked), ``suggest`` (the
ghost seams of Find Seams, one hovered) or ``sewn`` (the seam made, folded
90 degrees and still selected).
"""

import os
import runpy

import bpy

from bl_ext.user_default.ppf_contact_solver.ui.dynamics import tailor_mode

state = os.environ["PPF_CAPTURE_TAILOR"]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "action_frame.py"))
window = bpy.context.window_manager.windows[0]
area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
region = next(r for r in area.regions if r.type == "WINDOW")
tailor_mode._live["coach_seen"] = True
with bpy.context.temp_override(window=window, area=area, region=region):
    bpy.ops.object.tailor_mode("INVOKE_DEFAULT")
session = tailor_mode._live["session"]


def hit(name, side):
    """The edge of *name* that faces the other piece, as a click names it."""
    obj = bpy.data.objects[name]
    edge = max if side > 0 else min
    face = edge((f for f in obj.data.polygons if abs(f.center.y) < 0.08),
                key=lambda f: f.center.x)
    wanted = set(sorted(face.vertices,
                        key=lambda v: -side * obj.data.vertices[v].co.x)[:2])
    edges = session.refresh_piece(name).edges
    return name, next(i for i, pair in enumerate(edges) if set(map(int, pair)) == wanted)


if state == "suggest":
    session.find_suggestions()
    session.hover_suggestion = 1  # the ghost between the two pieces
else:
    session.click_run(hit("Front", 1))
    session.click_run(hit("Back", -1))
    if state == "sewn":
        session.sew()  # The new seam stays selected, with its tools.
        session.set_fold(session.committed.index(session.selected()), 90.0)
area.tag_redraw()
