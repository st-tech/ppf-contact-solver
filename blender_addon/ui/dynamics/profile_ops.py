# File: profile_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Profile operators for scene and material parameter profiles.

import bpy  # pyright: ignore
from ...i18n.text import iface_
from bpy.props import BoolProperty, IntProperty, PointerProperty, StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ...models.intersection_allowances import unoffered_switch_refuses_value
from ...models.material_locks import locked_props
from ...core.param_introspect import (
    MATERIAL_CLIPBOARD_EXCLUDE,
    PIN_OP_CLIPBOARD_EXCLUDE,
    copy_scalar_props,
    list_copyable_params,
    material_param_applies,
)
from ...core.utils import redraw_all_areas
from ...models.groups import get_addon_data, invalidate_overlays
from .utils import get_group_from_index, dialog_target_changed
from ..profile_selection import PPF_OT_ReportRefusal, bind_saved, choose, reload_selected
from ...core.availability import refuse_when_unavailable


# Absolute profile path -> (file identity, sorted profile names). The profile
# dropdowns ask for their items on every redraw of the panel that shows them,
# and reading the names opens and parses the file, which on a machine with
# real-time antivirus is a scan per open. The names are re-read whenever the
# file's modification time, change time, size or inode differs from the read
# they came from.
#
# A write stamps the file with its own time, rounded down to the file
# system's timestamp granularity, so a write that lands in the same tick as an
# earlier one can leave the modification time unchanged. Names read from a
# file modified less than `_PROFILE_SETTLE_NS` before the read are therefore
# not kept: any write after such a read is at least that much later than the
# kept time, so it moves the time past every granularity in use (FAT's two
# seconds being the coarsest). The later of the modification and change times
# is the one compared: a copy that preserves timestamps can set the
# modification time back, but not the change time where the platform has one.
_PROFILE_SETTLE_NS = 3_000_000_000
_profile_names_memo: dict[str, tuple[tuple[int, int, int, int], list[str]]] = {}


def _profile_names(abs_path: str) -> list[str]:
    """``core.profile.get_profile_names(abs_path)``, read again only when the
    file changes."""
    import os
    import time

    from ...core.profile import get_profile_names

    now = time.time_ns()
    try:
        st = os.stat(os.path.expanduser(abs_path))
    except (OSError, ValueError):
        return get_profile_names(abs_path)
    stamp = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
    memo = _profile_names_memo.get(abs_path)
    if memo is not None and memo[0] == stamp:
        return memo[1]
    names = get_profile_names(abs_path)
    if now - max(st.st_mtime_ns, st.st_ctime_ns) > _PROFILE_SETTLE_NS:
        _profile_names_memo[abs_path] = (stamp, names)
    else:
        _profile_names_memo.pop(abs_path, None)
    return names


def read_profile_names(op, path: str):
    """The entry names of the profile file at *path* (a '//' path resolved
    here), or None after *op* has reported why the file cannot be read.

    Open binds the file only after this answered, so a file that cannot be
    read (not TOML, a folder, refused by the system) leaves the row bound to
    what it was, instead of bound to a file whose dropdown can offer nothing.
    """
    from ...core.profile import ProfileFileError, get_profile_names

    try:
        return get_profile_names(bpy.path.abspath(path))
    except ProfileFileError as e:
        op.report({"ERROR"}, str(e))
        return None


def _slot_group_uuid(context, group_index: int) -> str:
    """The UUID of the active group in slot *group_index*, or ""."""
    group = getattr(get_addon_data(context.scene), f"object_group_{group_index}", None)
    return group.uuid if group and group.active else ""


def _dialog_group_gone(op, context) -> bool:
    """Whether the group *op*'s file dialog was opened for has left its slot,
    reporting it. A call that opened no dialog names no group and passes."""
    if not op.group_uuid or _slot_group_uuid(context, op.group_index) == op.group_uuid:
        return False
    # [feature] msg:_dialog_group_gone.the_group_this_file_dialog_was
    op.report({"ERROR"}, iface_(
        "The group this file dialog was opened for was deleted or replaced, "
        "so nothing was read or written."
    ))
    return True


def write_profile_entry(op, path: str, entry_name: str, data: dict) -> bool:
    """Save *data* as *entry_name* in the profile file at *path* (a '//' path
    resolved here), or report why not through *op* and answer False.

    The write replaces the file only once whole, so a refused or failed save
    leaves the file as it was; the caller binds nothing after a False.
    """
    from ...core.profile import ProfileFileError, save_profile_entry

    try:
        save_profile_entry(bpy.path.abspath(path), entry_name, data)
    except (ProfileFileError, OSError) as e:
        # [feature] msg:write_profile_entry.nothing_was_saved
        op.report({"ERROR"}, iface_("Nothing was saved: {error}").format(error=e))
        return False
    return True


def profile_enum_items(path: str, tip_template: str) -> list:
    """Items for a profile dropdown over the TOML file at *path*: one entry per
    profile, its tooltip *tip_template* formatted with the profile's name, or a
    single NONE entry when no file is set or it names no profile."""
    if not path:
        return [("NONE", iface_("(No Profile)"), "")]
    from ...core.profile import ProfileFileError

    try:
        names = _profile_names(bpy.path.abspath(path))
    except ProfileFileError as e:
        return [("NONE", iface_("(Unreadable profile file)"), str(e))]
    if not names:
        return [("NONE", iface_("(No Profile)"), "")]
    return [(n, n, tip_template.format(name=n)) for n in names]


# [node] action.load_profile
# [feature] op:scene.open_scene_profile
class SCENE_OT_OpenSceneProfile(Operator):
    """Open a TOML scene parameter profile file."""

    bl_idname = "scene.open_scene_profile"
    bl_label = "Open Scene Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SCENE_OT_OpenSceneProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH")  # pyright: ignore
    # [feature] prop:SCENE_OT_OpenSceneProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "scene_profile.toml"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        names = read_profile_names(self, self.filepath)
        if names is None:
            return {"CANCELLED"}
        state.scene_profile_path = self.filepath
        if names:
            choose(self, state, "scene_profile_selection", names[0])
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.clear_profile_path
# [feature] op:scene.clear_scene_profile
class SCENE_OT_ClearSceneProfile(Operator):
    """Clear the loaded scene parameter profile."""

    bl_idname = "scene.clear_scene_profile"
    bl_label = "Clear Scene Profile"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        get_addon_data(context.scene).state.scene_profile_path = ""
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.load_profile
# [feature] op:object.open_material_profile
class OBJECT_OT_OpenMaterialProfile(Operator):
    """Open a TOML material parameter profile file."""

    bl_idname = "object.open_material_profile"
    bl_label = "Open Material Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_OpenMaterialProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH")  # pyright: ignore
    # [feature] prop:OBJECT_OT_OpenMaterialProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_OpenMaterialProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_OpenMaterialProfile.group_uuid
    group_uuid: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "material_profile.toml"
        self.group_uuid = _slot_group_uuid(context, self.group_index)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if _dialog_group_gone(self, context):
            return {"CANCELLED"}
        addon_data = get_addon_data(context.scene)
        group = getattr(addon_data, f"object_group_{self.group_index}", None)
        if group is None:
            return {"CANCELLED"}
        names = read_profile_names(self, self.filepath)
        if names is None:
            return {"CANCELLED"}
        group.material_profile_path = self.filepath
        if names:
            choose(self, group, "material_profile_selection", names[0])
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.clear_profile_path
# [feature] op:object.clear_material_profile
class OBJECT_OT_ClearMaterialProfile(Operator):
    """Clear the loaded material parameter profile."""

    bl_idname = "object.clear_material_profile"
    bl_label = "Clear Material Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_ClearMaterialProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        addon_data = get_addon_data(context.scene)
        group = getattr(addon_data, f"object_group_{self.group_index}", None)
        if group is None:
            return {"CANCELLED"}
        group.material_profile_path = ""
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.load_profile
# [feature] op:scene.reload_scene_profile
class SCENE_OT_ReloadSceneProfile(Operator):
    """Re-apply the currently selected scene profile."""

    bl_idname = "scene.reload_scene_profile"
    bl_label = "Reload Scene Profile"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        return reload_selected(self, context, state, "scene_profile_selection")


# [node] action.save_profile
# [feature] op:scene.save_scene_profile
class SCENE_OT_SaveSceneProfile(Operator):
    """Save current scene parameters to a profile."""

    bl_idname = "scene.save_scene_profile"
    bl_label = "Save Scene Profile"

    # [feature] prop:SCENE_OT_SaveSceneProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:SCENE_OT_SaveSceneProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:SCENE_OT_SaveSceneProfile.entry_name
    entry_name: StringProperty(name="Entry Name", default="Default")  # pyright: ignore

    def invoke(self, context, event):
        state = get_addon_data(context.scene).state
        if state.scene_profile_path and state.scene_profile_selection != "NONE":
            return self.execute(context)
        if not self.filepath:
            self.filepath = "scene_profile.toml"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from ...core.profile import profile_entry_refusal, read_scene_profile

        state = get_addon_data(context.scene).state
        data = read_scene_profile(state)
        # A file named by the caller, or picked in the dialog, is written
        # even when the row has been bound meanwhile.
        if not self.filepath and state.scene_profile_path and state.scene_profile_selection != "NONE":
            abs_path = bpy.path.abspath(state.scene_profile_path)
            if not write_profile_entry(self, abs_path, state.scene_profile_selection, data):
                return {"CANCELLED"}
            self.report({"INFO"}, iface_("Saved to '{name}'").format(name=state.scene_profile_selection))
        else:
            entry = self.entry_name.strip()
            refusal = profile_entry_refusal(entry)
            if refusal:
                self.report({"ERROR"}, refusal)
                return {"CANCELLED"}
            if not write_profile_entry(self, self.filepath, entry, data):
                return {"CANCELLED"}
            bind_saved(state, "scene_profile_selection", self.filepath, entry)
            self.report({"INFO"}, iface_("Saved to '{name}'").format(name=entry))
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.load_profile
# [feature] op:object.reload_material_profile
class OBJECT_OT_ReloadMaterialProfile(Operator):
    """Re-apply the currently selected material profile."""

    bl_idname = "object.reload_material_profile"
    bl_label = "Reload Material Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_ReloadMaterialProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        return reload_selected(self, context, group, "material_profile_selection")


# [node] action.save_profile
# [feature] op:object.save_material_profile
class OBJECT_OT_SaveMaterialProfile(Operator):
    """Save current material parameters to a profile."""

    bl_idname = "object.save_material_profile"
    bl_label = "Save Material Profile"

    # [feature] prop:OBJECT_OT_SaveMaterialProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_SaveMaterialProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_SaveMaterialProfile.entry_name
    entry_name: StringProperty(name="Entry Name", default="Default")  # pyright: ignore
    # [feature] prop:OBJECT_OT_SaveMaterialProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_SaveMaterialProfile.group_uuid
    group_uuid: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def invoke(self, context, event):
        addon_data = get_addon_data(context.scene)
        group = getattr(addon_data, f"object_group_{self.group_index}", None)
        if group and group.material_profile_path and group.material_profile_selection != "NONE":
            return self.execute(context)
        if not self.filepath:
            self.filepath = "material_profile.toml"
        self.group_uuid = _slot_group_uuid(context, self.group_index)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if _dialog_group_gone(self, context):
            return {"CANCELLED"}
        from ...core.profile import profile_entry_refusal, read_material_profile

        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        data = read_material_profile(group)
        # A file named by the caller, or picked in the dialog, is written
        # even when the row has been bound meanwhile.
        if not self.filepath and group.material_profile_path and group.material_profile_selection != "NONE":
            abs_path = bpy.path.abspath(group.material_profile_path)
            if not write_profile_entry(self, abs_path, group.material_profile_selection, data):
                return {"CANCELLED"}
            self.report({"INFO"}, iface_("Saved to '{name}'").format(name=group.material_profile_selection))
        else:
            entry = self.entry_name.strip()
            refusal = profile_entry_refusal(entry)
            if refusal:
                self.report({"ERROR"}, refusal)
                return {"CANCELLED"}
            if not write_profile_entry(self, self.filepath, entry, data):
                return {"CANCELLED"}
            bind_saved(group, "material_profile_selection", self.filepath, entry)
            self.report({"INFO"}, iface_("Saved to '{name}'").format(name=entry))
        redraw_all_areas(context)
        return {"FINISHED"}


def material_clipboard_names(clipboard, source_type: str) -> list[str]:
    """The clipboard parameters a paste from a group of `source_type` writes,
    before locks.

    A model specific parameter only applies to the type that reads it, so a
    SHELL to SOLID paste carries the shared parameters and leaves the target's
    own shell fields alone.
    """
    return [
        name
        for name in list_copyable_params(
            clipboard, exclude=MATERIAL_CLIPBOARD_EXCLUDE
        )
        if material_param_applies(name, source_type)
    ]


# [node] action.copy_material_parameters
# [feature] op:object.copy_material_params
class OBJECT_OT_CopyMaterialParams(Operator):
    """Copy material parameters to clipboard."""

    bl_idname = "object.copy_material_params"
    bl_label = "Copy Material Params"

    # [feature] prop:OBJECT_OT_CopyMaterialParams.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        wm = context.window_manager
        copy_scalar_props(group, wm.material_clipboard, exclude=MATERIAL_CLIPBOARD_EXCLUDE)
        wm.material_clipboard_src_type = group.object_type
        wm.material_clipboard_valid = True
        # [feature] msg:OBJECT_OT_CopyMaterialParams.material_params_copied
        self.report({"INFO"}, iface_("Material params copied"))
        return {"FINISHED"}


# [node] action.paste_material_parameters
# [feature] op:object.paste_material_params
@refuse_when_unavailable
class OBJECT_OT_PasteMaterialParams(Operator):
    """Paste material parameters from clipboard."""

    bl_idname = "object.paste_material_params"
    bl_label = "Paste Material Params"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_PasteMaterialParams.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return getattr(context.window_manager, "material_clipboard_valid", False)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        wm = context.window_manager
        # Filter model-specific params by the source's object_type so
        # cross-type pastes don't overwrite the target's unused
        # shell_*/solid_*/rod_* fields with the source's defaults.
        src_type = wm.material_clipboard_src_type or group.object_type
        # A locked parameter is skipped, which is what the padlock beside it
        # promises: the lock guards the value from the tools that overwrite a
        # whole group at once, exactly as Transform > Location's lock guards
        # against transform tools. It does not mute an F-curve.
        locked = locked_props(group)
        copy_scalar_props(
            wm.material_clipboard,
            group,
            exclude=MATERIAL_CLIPBOARD_EXCLUDE,
            filter_fn=lambda n: material_param_applies(n, src_type)
            and n not in locked
            and not unoffered_switch_refuses_value(
                group, n, getattr(wm.material_clipboard, n, None)
            ),
        )
        redraw_all_areas(context)
        # Count only the locks the paste would have written past, as MCP
        # paste_material_parameters does: a lock on a parameter the source's
        # Type does not carry kept nothing from the clipboard.
        kept = [
            name
            for name in material_clipboard_names(wm.material_clipboard, src_type)
            if name in locked
        ]
        if kept:
            # Say what was NOT pasted. A silent skip looks identical to a
            # paste that did nothing, and the artist cannot see which values
            # the clipboard held.
            # [feature] msg:OBJECT_OT_PasteMaterialParams.material_params_pasted_locked_value_s
            self.report(
                {"INFO"},
                iface_("Material params pasted; %d locked value(s) kept")
                % len(kept),
            )
        else:
            # [feature] msg:OBJECT_OT_PasteMaterialParams.material_params_pasted
            self.report({"INFO"}, iface_("Material params pasted"))
        return {"FINISHED"}


def _get_selected_pin(context, group_index):
    """Get the selected pin vertex group item for a given object group."""
    group = get_group_from_index(context.scene, group_index)
    if group is None or group.pin_vertex_groups_index < 0:
        return None, None
    idx = group.pin_vertex_groups_index
    if idx >= len(group.pin_vertex_groups):
        return None, None
    return group, group.pin_vertex_groups[idx]


def _picked_pin_name(context, group_index: int) -> str:
    """The identifier of the pin the group in slot *group_index* has picked,
    or ""."""
    _, pin_item = _get_selected_pin(context, group_index)
    return pin_item.name if pin_item is not None else ""


# [node] action.load_profile
# [feature] op:object.open_pin_profile
class OBJECT_OT_OpenPinProfile(Operator):
    """Open a TOML pin operations profile file."""

    bl_idname = "object.open_pin_profile"
    bl_label = "Open Pin Operations Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_OpenPinProfile.opened_for
    opened_for: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_OpenPinProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH")  # pyright: ignore
    # [feature] prop:OBJECT_OT_OpenPinProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_OpenPinProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_OpenPinProfile.group_uuid
    group_uuid: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "pin_profile.toml"
        self.group_uuid = _slot_group_uuid(context, self.group_index)
        self.opened_for = _picked_pin_name(context, self.group_index)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if _dialog_group_gone(self, context):
            return {"CANCELLED"}
        if dialog_target_changed(self, _picked_pin_name(context, self.group_index)):
            return {"CANCELLED"}
        addon_data = get_addon_data(context.scene)
        group = getattr(addon_data, f"object_group_{self.group_index}", None)
        if group is None:
            return {"CANCELLED"}
        names = read_profile_names(self, self.filepath)
        if names is None:
            return {"CANCELLED"}
        group.pin_profile_path = self.filepath
        if names:
            choose(self, group, "pin_profile_selection", names[0])
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.clear_profile_path
# [feature] op:object.clear_pin_profile
class OBJECT_OT_ClearPinProfile(Operator):
    """Clear the loaded pin operations profile."""

    bl_idname = "object.clear_pin_profile"
    bl_label = "Clear Pin Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_ClearPinProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        addon_data = get_addon_data(context.scene)
        group = getattr(addon_data, f"object_group_{self.group_index}", None)
        if group is None:
            return {"CANCELLED"}
        group.pin_profile_path = ""
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.load_profile
# [feature] op:object.reload_pin_profile
class OBJECT_OT_ReloadPinProfile(Operator):
    """Re-apply the currently selected pin operations profile."""

    bl_idname = "object.reload_pin_profile"
    bl_label = "Reload Pin Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_ReloadPinProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        group, pin_item = _get_selected_pin(context, self.group_index)
        if pin_item is None:
            return {"CANCELLED"}
        return reload_selected(self, context, group, "pin_profile_selection")


# [node] action.save_profile
# [feature] op:object.save_pin_profile
class OBJECT_OT_SavePinProfile(Operator):
    """Save current pin operations to a profile."""

    bl_idname = "object.save_pin_profile"
    bl_label = "Save Pin Operations Profile"

    # [feature] prop:OBJECT_OT_SavePinProfile.opened_for
    opened_for: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_SavePinProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_SavePinProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_SavePinProfile.entry_name
    entry_name: StringProperty(name="Entry Name", default="Default")  # pyright: ignore
    # [feature] prop:OBJECT_OT_SavePinProfile.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_SavePinProfile.group_uuid
    group_uuid: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def invoke(self, context, event):
        addon_data = get_addon_data(context.scene)
        group = getattr(addon_data, f"object_group_{self.group_index}", None)
        if group and group.pin_profile_path and group.pin_profile_selection != "NONE":
            return self.execute(context)
        if not self.filepath:
            self.filepath = "pin_profile.toml"
        self.group_uuid = _slot_group_uuid(context, self.group_index)
        self.opened_for = _picked_pin_name(context, self.group_index)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if _dialog_group_gone(self, context):
            return {"CANCELLED"}
        if dialog_target_changed(self, _picked_pin_name(context, self.group_index)):
            return {"CANCELLED"}
        from ...core.profile import profile_entry_refusal, read_pin_operations

        group, pin_item = _get_selected_pin(context, self.group_index)
        if pin_item is None:
            # [feature] msg:OBJECT_OT_SavePinProfile.no_pin_vertex_group_selected
            self.report({"WARNING"}, iface_("No pin vertex group selected"))
            return {"CANCELLED"}
        # As MCP save_profile refuses it: the panel draws no pin profile row
        # for these groups.
        from ...models.groups import rigid_pin_refusal, static_pin_refusal

        refusal = static_pin_refusal(group) or rigid_pin_refusal(group, iface_("operation profile"))
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        data = read_pin_operations(pin_item)
        # A file named by the caller, or picked in the dialog, is written
        # even when the row has been bound meanwhile.
        if not self.filepath and group.pin_profile_path and group.pin_profile_selection != "NONE":
            abs_path = bpy.path.abspath(group.pin_profile_path)
            if not write_profile_entry(self, abs_path, group.pin_profile_selection, data):
                return {"CANCELLED"}
            # [feature] msg:OBJECT_OT_SavePinProfile.saved_operations_to
            self.report({"INFO"}, iface_("Saved operations to '{name}'").format(name=group.pin_profile_selection))
        else:
            entry = self.entry_name.strip()
            refusal = profile_entry_refusal(entry)
            if refusal:
                self.report({"ERROR"}, refusal)
                return {"CANCELLED"}
            if not write_profile_entry(self, self.filepath, entry, data):
                return {"CANCELLED"}
            bind_saved(group, "pin_profile_selection", self.filepath, entry)
            self.report({"INFO"}, iface_("Saved operations to '{name}'").format(name=entry))
        redraw_all_areas(context)
        return {"FINISHED"}


def _rigid_pin_ops_refusal(group):
    """Why the operation clipboard cannot reach a pin of *group*, or None.

    A STATIC group has no pin row and a rigid (PDRD) group's Pins & Motion
    section draws no Copy or Paste; MCP copy_pin_operations and
    paste_pin_operations refuse both, and a script running the operators
    is refused the same."""
    from ...models.groups import rigid_pin_refusal, static_pin_refusal

    return static_pin_refusal(group) or rigid_pin_refusal(group, iface_("operation clipboard"))


def _copy_operations_collection(src_ops, dst_ops):
    """Replace *dst_ops* with a deep copy of *src_ops*. Field set is
    discovered from ``PinOperation.bl_rna.properties`` — new fields
    added to PinOperation flow through automatically.
    """
    dst_ops.clear()
    for src_op in src_ops:
        new_op = dst_ops.add()
        copy_scalar_props(src_op, new_op, exclude=PIN_OP_CLIPBOARD_EXCLUDE)


# [node] action.copy_pin_operations
# [feature] op:object.copy_pin_ops
class OBJECT_OT_CopyPinOps(Operator):
    """Copy pin operations to clipboard."""

    bl_idname = "object.copy_pin_ops"
    bl_label = "Copy Pin Operations"

    # [feature] prop:OBJECT_OT_CopyPinOps.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        group, pin_item = _get_selected_pin(context, self.group_index)
        if pin_item is None:
            # [feature] msg:OBJECT_OT_CopyPinOps.no_pin_vertex_group_selected
            self.report({"WARNING"}, iface_("No pin vertex group selected"))
            return {"CANCELLED"}
        refusal = _rigid_pin_ops_refusal(group)
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        wm = context.window_manager
        _copy_operations_collection(pin_item.operations, wm.pin_ops_clipboard.operations)
        wm.pin_ops_clipboard_valid = True
        self.report({"INFO"}, iface_("Copied {count} operations").format(count=len(pin_item.operations)))
        return {"FINISHED"}


# [node] action.paste_pin_operations
# [feature] op:object.paste_pin_ops
@refuse_when_unavailable
class OBJECT_OT_PastePinOps(Operator):
    """Paste pin operations from clipboard."""

    bl_idname = "object.paste_pin_ops"
    bl_label = "Paste Pin Operations"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_PastePinOps.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return getattr(context.window_manager, "pin_ops_clipboard_valid", False)

    def execute(self, context):
        group, pin_item = _get_selected_pin(context, self.group_index)
        if pin_item is None:
            # [feature] msg:OBJECT_OT_PastePinOps.no_pin_vertex_group_selected
            self.report({"WARNING"}, iface_("No pin vertex group selected"))
            return {"CANCELLED"}
        refusal = _rigid_pin_ops_refusal(group)
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        wm = context.window_manager
        from ...core.profile import pin_motion_refusal

        refusal = pin_motion_refusal(
            pin_item, [op.op_type for op in wm.pin_ops_clipboard.operations]
        )
        if refusal is not None:
            self.report({"ERROR"}, iface_(refusal))
            return {"CANCELLED"}
        _copy_operations_collection(wm.pin_ops_clipboard.operations, pin_item.operations)
        invalidate_overlays()
        redraw_all_areas(context)
        # [feature] msg:OBJECT_OT_PastePinOps.pin_operations_pasted
        self.report({"INFO"}, iface_("Pin operations pasted"))
        return {"FINISHED"}


classes = [
    SCENE_OT_OpenSceneProfile,
    SCENE_OT_ClearSceneProfile,
    SCENE_OT_ReloadSceneProfile,
    SCENE_OT_SaveSceneProfile,
    OBJECT_OT_OpenMaterialProfile,
    OBJECT_OT_ClearMaterialProfile,
    OBJECT_OT_ReloadMaterialProfile,
    OBJECT_OT_SaveMaterialProfile,
    OBJECT_OT_CopyMaterialParams,
    OBJECT_OT_PasteMaterialParams,
    OBJECT_OT_OpenPinProfile,
    OBJECT_OT_ClearPinProfile,
    OBJECT_OT_ReloadPinProfile,
    OBJECT_OT_SavePinProfile,
    OBJECT_OT_CopyPinOps,
    OBJECT_OT_PastePinOps,
    PPF_OT_ReportRefusal,
]


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    # Clipboard storage: PointerProperty to the same PropertyGroup
    # classes the source uses. Field-by-field copy is driven by
    # bl_rna introspection at copy/paste time, so the clipboard
    # schema auto-tracks any new ObjectGroup / PinOperation params.
    # WindowManager scope = session-only (not saved to .blend),
    # which matches clipboard semantics.
    from ..state_types import PinVertexGroupItem
    from ..object_group import ObjectGroup
    bpy.types.WindowManager.material_clipboard = PointerProperty(type=ObjectGroup)
    bpy.types.WindowManager.material_clipboard_valid = BoolProperty(default=False)
    bpy.types.WindowManager.material_clipboard_src_type = StringProperty(default="")
    bpy.types.WindowManager.pin_ops_clipboard = PointerProperty(type=PinVertexGroupItem)
    bpy.types.WindowManager.pin_ops_clipboard_valid = BoolProperty(default=False)


def unregister():
    for attr in (
        "material_clipboard",
        "material_clipboard_valid",
        "material_clipboard_src_type",
        "pin_ops_clipboard",
        "pin_ops_clipboard_valid",
    ):
        if hasattr(bpy.types.WindowManager, attr):
            delattr(bpy.types.WindowManager, attr)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
