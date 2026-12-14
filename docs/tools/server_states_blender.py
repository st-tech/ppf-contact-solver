# File: docs/tools/server_states_blender.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""The half of capture_server_states.py that runs inside Blender."""

import bpy

from bl_ext.user_default.ppf_contact_solver.core.client import communicator
from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data
from bl_ext.user_default.ppf_contact_solver.ui import capture as cap


def save(path):
    bpy.ops.wm.save_as_mainfile(filepath=path)


def connect(path, port):
    state = get_addon_data(bpy.context.scene).ssh_state
    state.server_type = "LINUX_NATIVE"
    state.linux_native_path = path
    state.docker_port = port
    state.native_device = "CPU"
    bpy.ops.ssh.run_command()


def connected():
    return communicator.is_connected()


def start_server():
    if bpy.ops.ssh.start_server.poll():
        bpy.ops.ssh.start_server()


def fetched():
    return not communicator.busy() and not communicator.frames_arriving()


def _view3d(kind):
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    return window, area, next(r for r in area.regions if r.type == kind)


def _show_only(panel):
    """Re-register the add-on's panels so only *panel* draws, and open it."""
    category = bpy.types.MAIN_PT_RemotePanel.bl_category
    classes = [c for c in (getattr(bpy.types, n) for n in dir(bpy.types))
               if getattr(c, "bl_category", "") == category and hasattr(c, "bl_idname")]
    wanted = bpy.app.driver_namespace
    if "panel_classes" not in wanted:
        wanted["panel_classes"] = sorted(classes, key=lambda c: getattr(c, "bl_order", 0))
        wanted["panel_polls"] = {c.bl_idname: c.__dict__.get("poll")
                                 for c in wanted["panel_classes"]}

    def filtered(original):
        def poll(cls, context):
            if cls.bl_idname != wanted["shown_panel"]:
                return False
            return original.__func__(cls, context) if original else True
        return classmethod(poll)

    wanted["shown_panel"] = panel
    for cls in wanted["panel_classes"]:
        options = set(getattr(cls, "bl_options", set()))
        bpy.utils.unregister_class(cls)
        cls.poll = filtered(wanted["panel_polls"][cls.bl_idname])
        if cls.bl_idname == panel:
            cls.bl_options = options - {"DEFAULT_CLOSED"}
        bpy.utils.register_class(cls)
    _view3d("UI")[2].active_panel_category = category


def _open_copy(panel):
    """Register a copy of a collapsed *panel* that starts open; return its id.

    The sidebar remembers that the panel was built closed, so registering the
    same id again would leave it closed."""
    original = getattr(bpy.types, panel)
    name = panel + "_open"
    body = {key: original.__dict__[key] for key in (
        "bl_label", "bl_space_type", "bl_region_type", "bl_category", "bl_order", "draw")}
    body["bl_idname"] = name
    copy = type(name, (bpy.types.Panel,), body)
    bpy.utils.register_class(copy)
    wanted = bpy.app.driver_namespace
    wanted["panel_classes"].append(copy)
    wanted["panel_polls"][name] = original.__dict__.get("poll")
    return name


def shoot(panel, path):
    """Screenshot the window to *path*; return the panel's box in it."""
    if "DEFAULT_CLOSED" in getattr(getattr(bpy.types, panel), "bl_options", ()):
        panel = _open_copy(panel)
    # The panel is drawn as a user sees it, without the MCP server that is
    # driving this capture.
    from bl_ext.user_default.ppf_contact_solver.mcp import mcp_server

    mcp_server.is_mcp_running = lambda: False
    _show_only(panel)
    area = _view3d("UI")[1]
    area.spaces.active.overlay.show_overlays = False
    area.spaces.active.show_gizmo = False
    cap.force_redraw(iterations=5)
    cap.screenshot(path)
    with cap.stub_panel_draw(panel, cap.stub_noop()):
        cap.screenshot(path + ".empty.png")
    ui = _view3d("UI")[2]
    height = cap._png_size(path)[1]
    box = cap.diff_bbox(path, path + ".empty.png", threshold=5,
                        roi=(ui.x, 0, ui.x + ui.width, height))
    if box is None:
        raise RuntimeError(f"{panel} draws nothing")
    header = int(cap.row_height_px() * 1.5)
    cap.force_redraw(iterations=3)
    cap.screenshot(path)
    return [box.left, max(box.top - header, 0), box.right, box.bottom]


def shoot_modifier(path):
    """Screenshot the Modifier tab of the fetched cloth; return its box."""
    cloth = bpy.data.objects["Cloth"]
    bpy.context.view_layer.objects.active = cloth
    window, view, _ = _view3d("WINDOW")
    # A split copies the view, and its floating regions would stay drawn over
    # the editor the new half turns into.
    space = view.spaces.active
    space.show_region_toolbar = space.show_region_header = False
    space.show_region_ui = space.show_gizmo = False
    cap.force_redraw(iterations=3)
    # The stock Properties editor is too narrow for the modifier's name, so
    # half of the 3D View becomes a wider one.
    before = set(a.as_pointer() for a in window.screen.areas)
    with bpy.context.temp_override(window=window, area=view):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=0.5)
    area = next(a for a in window.screen.areas if a.as_pointer() not in before)
    area.type = "PROPERTIES"
    cap.force_redraw(iterations=3)
    area.spaces.active.context = "MODIFIER"
    cap.force_redraw(iterations=5)
    cap.screenshot(path)
    height = cap._png_size(path)[1]
    top = height - area.y - area.height
    return [area.x, top, area.x + area.width, top + min(area.height, 360)]


def set_wind():
    """Step 5 of the pin tutorial."""
    state = get_addon_data(bpy.context.scene).state
    state.air_density = 0.01
    state.wind_direction = (0.0, 1.0, 0.0)
    state.wind_strength = 20.0


def hide_sidebar():
    _view3d("WINDOW")[1].spaces.active.show_region_ui = False
    cap.force_redraw(iterations=5)


def frame_view(script):
    """Run the framing script of the other viewport shots on the 3D View."""
    window, area, region = _view3d("WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        with open(script) as f:
            exec(compile(f.read(), script, "exec"), {"bpy": bpy, "__name__": "__main__"})


def shoot_viewport(path, frame=None):
    """Screenshot the viewport on *frame*, or the last one; return its box."""
    scene = bpy.context.scene
    scene.frame_set(scene.frame_end if frame is None else frame)
    area = _view3d("WINDOW")[1]
    cap.force_redraw(iterations=5)
    cap.screenshot(path)
    height = cap._png_size(path)[1]
    top = height - area.y - area.height
    return [area.x, top, area.x + area.width, top + area.height]


def stop_playback():
    """A fetch leaves the timeline playing; shots are of a still frame."""
    window = bpy.context.window_manager.windows[0]
    if window.screen.is_animation_playing:
        with bpy.context.temp_override(window=window):
            bpy.ops.screen.animation_cancel(restore_frame=False)
