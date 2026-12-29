# File: scenarios/bl_tailor_open_seam.py
# License: Apache v2.0

# The widest open seam: two panels sewn edge to edge over a wide gap.
#
#   A. closed_says_nothing: free to move they meet, and neither the panel nor
#      get_remote_status speaks of a seam.
#   B. open_is_named: with the far edges held and cloth that hardly stretches the
#      seam stays open; the panel and get_remote_status name the piece and how
#      far, as the fetched frame has it.
#   C. still_closing_says_nothing: a solve that sews through all its frames says
#      nothing of a seam as open; Sew First set after a solve changes nothing.
#   D. scaled_scene: ten times as large under a World Scaling of 0.1, it is open by
#      the same millimeters.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_closed_says_nothing",
    "B_open_is_named",
    "C_still_closing_says_nothing",
    "D_scaled_scene",
)

_DRIVER_BODY = r"""
import numpy as np

W, H, NX, NZ, GAP = 0.10, 0.12, 8, 9, 0.06
SEW, FRAMES = 6, 16
# The vertices of the edges at the gap, and of the far ones.
INNER = {"Left": [i * (NX + 1) + NX for i in range(NZ + 1)], "Right": [i * (NX + 1) for i in range(NZ + 1)]}
OUTER = {"Left": INNER["Right"], "Right": INNER["Left"]}


class Layout:
    # What the panel writes, and whether it is red.
    def __init__(self, said):
        self.said, self.alert = said, False

    def row(self, **_):
        return Layout(self.said)

    def label(self, text="", **_):
        self.said.append((text, self.alert))


def panels(size):
    for name, x in (("Left", -GAP / 2 - W), ("Right", GAP / 2)):
        verts = [(size * (x + W * k / NX), 0.0, size * (1.0 - H * i / NZ)) for i in range(NZ + 1) for k in range(NX + 1)]
        at = lambda i, k: i * (NX + 1) + k
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for i in range(NZ) for k in range(NX)])
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.vertex_groups.new(name="Far").add(OUTER[name], 1.0, "REPLACE")


def gap_mm(size):
    ends = []
    for name in ("Left", "Right"):
        obj = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
        ends.append(np.array([obj.matrix_world @ obj.data.vertices[i].co for i in INNER[name]]))
    return round(1000.0 * float(np.linalg.norm(ends[0] - ends[1], axis=1).max()) / size, 1)


def solved(size, held, sew=SEW):
    # It puts the scene's settings back too.
    solver.clear()
    dh.configure_state(project_name="openseam", frame_count=FRAMES, frame_rate=24, step_size=0.002)
    state.disable_contact = False
    solver.param.gravity = (0, 0, 0)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    panels(size)
    cloth = solver.create_group("Cloth", "SHELL").add("Left", "Right")
    cloth.param.use_group_bounding_box_diagonal = False
    cloth.param.contact_gap = 0.001 * size
    cloth.param.enable_strain_limit = True
    cloth.param.strain_limit_percent = 5.0
    if held:
        for name in ("Left", "Right"):
            cloth.create_pin(name, "Far")
    bpy.context.view_layer.update()
    solver.sew_seam("Left", INNER["Left"], "Right", INNER["Right"])
    state.world_scaling = 1.0 / size
    state.sew_first_frames = sew
    dh.build_and_wait(*dh.encode_payload(), message="openseam:build", timeout=120.0)
    dh.run_and_wait(timeout=600.0)
    dh.force_frame_query(expected_frames=FRAMES - 1, timeout=30.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    scene.frame_set(FRAMES)
    out = {**told(), "fetched": gap_mm(size)}
    state.sew_first_frames = FRAMES
    out["set after the solve"] = told()
    scene.frame_set(1)
    bpy.ops.solver.clear_animation("EXEC_DEFAULT")
    dh.settle_idle(timeout=15.0)
    return out


def told():
    said = []
    tailor_panel._draw_open_seam(Layout(said), state)
    return {"panel": said, "mcp": must("get_remote_status")["open_seam"]}


try:
    dh = DriverHelpers(pkg, result)
    solver, scene = dh.api.solver, bpy.context.scene
    tailor_panel = mod("ui.dynamics.tailor_panel")
    dh.save_blend(PROBE_DIR, "openseam.blend")
    dh.configure_state(project_name="openseam", frame_count=FRAMES, frame_rate=24, step_size=0.002)
    state = scene.zozo_contact_solver.state
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="openseam")

    nothing = {"panel": [], "mcp": None}
    free = solved(1.0, False)
    record("A_closed_says_nothing", {k: free[k] for k in nothing} == nothing and free["fetched"] < 5.0, free)

    held = solved(1.0, True)
    named = held["mcp"] or {}
    mm = named.get("mm", 0.0)
    record("B_open_is_named", named.get("object") == "Left" and mm > 30.0 and abs(mm - held["fetched"]) < 3.0
           and held["panel"] == [("Open %d mm at Left" % round(mm), True)], held)
    drawing = solved(1.0, True, sew=FRAMES)
    record("C_still_closing_says_nothing", {k: drawing[k] for k in nothing} == nothing and drawing["fetched"] > 30.0
           and held["set after the solve"] == {k: held[k] for k in nothing}, [drawing, held["set after the solve"]])

    large = solved(10.0, True)
    record("D_scaled_scene", large["mcp"] is not None and abs(large["mcp"]["mm"] - mm) < 2.0, large)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=900.0)
