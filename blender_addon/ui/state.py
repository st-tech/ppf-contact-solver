# File: state.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import json
import math
import os
import sys

import bpy  # pyright: ignore

from bpy.props import (  # pyright: ignore
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    IntVectorProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup  # pyright: ignore
from ..i18n.text import iface_, tip_

from ..models.defaults import (
    DEFAULT_IDLE_STOP_S,
    DEFAULT_MCP_PORT,
    DEFAULT_PING_INTERVAL_S,
    DEFAULT_RELOAD_PORT,
    DEFAULT_SERVER_PORT,
)
from ..models.enum_props import EnumProperty, dynamic_enum_items, kept_by_name
from . import profile_selection
from .profile_selection import gate as profile_gate
# `decode_vertex_group_identifier`, `assign_display_indices`,
# `find_available_group_slot` are imported here because ui.dynamics
# submodules import them via ``from ..state import ...``.
from ..models.groups import (  # noqa: F401
    N_MAX_GROUPS,
    assign_display_indices,
    decode_vertex_group_identifier,
    find_available_group_slot,
    iterate_active_object_groups,
    get_addon_data,
    has_addon_data,
)

# Re-exports for backward compatibility
from .state_types import (
    NOT_ANIMATABLE,
    CheckpointFrameItem,
    SaveCheckpointFrameItem,
    FetchedFrameItem,
    MergePairItem,
    TackItem,
    DynParamKeyframe,
    DynParamItem,
    InvisibleColliderKeyframe,
    InvisibleColliderItem,
    AssignedObject,
    IntersectionAllowanceObject,
    ForceFieldGroupRef,
    ForceFieldTarget,
    FluidEmitterItem,
    FluidSimItem,
    MaterialMapItem,
    MaterialMapSample,
    PinOperation,
    PinVertexGroupItem,
    StaticOpItem,
    VelocityKeyframe,
    CollisionWindowEntry,
)
from .object_group import ObjectGroup
from ..core.gpu_devices import MAX_DEVICE_INDEX
from ..core.limits import MAX_INTERSECTION_CLEARANCE, MAX_STEP_SIZE, MAX_TIMELINE_FRAME
from ..core.utils import stored_json_record


def _sync_scene_timeline_to_sim(self, context):
    from ..core.animation import sync_scene_timeline_to_sim

    # The scene that owns this state: a script setting the frame count of
    # another scene moved the active scene's timeline from that state.
    scene = self.id_data
    sync_scene_timeline_to_sim(scene, self)


def switch_scene_project(state, name: str) -> str:
    """``communicator.switch_project(name)`` for the scene whose addon state is
    *state*, returning its answer.

    When the connection does move to another project, the scene's record of
    fetched frames is cleared with it: the record lists the frames applied
    from the project they were fetched from, and Fetch All skips every frame
    it lists, so frames the new project shares by number would never be
    fetched. A refused switch, or one that changes nothing (no connection
    yet, or the name it already has), leaves the record as it is.
    """
    from ..core.client import communicator as com

    before = com.project_name
    refusal = com.switch_project(name)
    if not refusal and before and before != name:
        state.clear_fetched_frames()
        # The statistics of the frames the record held are the old project's
        # too; the statistics tools read them until a fetch replaces them.
        # So is their air.
        from ..core.fluid_cache import clear_fluid_cache
        from ..core.statistics_cache import clear_statistics_cache

        clear_statistics_cache()
        clear_fluid_cache()
        # So is the ending of the last Fetch All, which the status tools
        # report as the new project's until another fetch starts.
        from .dynamics.job_outcomes import FETCH, clear_outcome

        clear_outcome(FETCH)
    return refusal


def _on_project_name_changed(self, _context):
    """Make an open connection follow a renamed project.

    The server keys every request by project name, so a rename needs no
    reconnect: the connection switches to the new name and asks for its
    status. While the old project has work in flight the switch waits, and
    the panel says so; the next Transfer, Run or Resume switches once it can.
    While a connection is still being made it takes the name directly, so it
    comes up on the project the panel names. An empty or invalid name is left
    for those actions to refuse by name.
    """
    from ..core.client import communicator as com
    from ..core.utils import find_invalid_name_char

    name = (self.project_name or "").strip()
    if not name or find_invalid_name_char(name) is not None:
        return
    if self.id_data is not bpy.context.scene:
        # Another scene's name changed (a script, a tool): the connection
        # follows the scene shown, and takes the other's name when that one
        # is shown (the project-name check at the next action).
        return
    if com.is_connected():
        switch_scene_project(self, name)
    elif com.is_connecting():
        com.set_project_name(name)


@dynamic_enum_items
def _get_profile_items(self, context):
    """Dynamic callback for profile_selection EnumProperty."""
    from .dynamics.profile_ops import profile_enum_items

    return profile_enum_items(self.profile_path, tip_("Profile: {name}"))


@dynamic_enum_items
def _get_solver_gpu_items(self, context):
    """Dynamic callback for the ``solver_gpu`` dropdown.

    Each item's numeric ID is its CUDA index plus one, with 0 reserved for
    Automatic, so the number an item carries is fixed by the device it names
    rather than by where it sits in the list. A selection the solver host
    cannot satisfy gets its own entry so it stays visible and named instead of
    resolving to a different GPU.

    The devices offered are those of the machine that will run the server,
    which is not always the one Blender runs on.
    """
    from ..core.gpu_devices import (
        AUTOMATIC,
        STALE_SELECTION_ID,
        cached_gpu_devices,
    )

    items = [(
        "AUTO",
        iface_("Automatic"),
        tip_("Set no CUDA_VISIBLE_DEVICES, so the solver host's own choice stands"),
        "NONE",
        0,
    )]
    present = set()
    present_uuids = set()
    for device in cached_gpu_devices():
        present.add(device.index)
        present_uuids.add(device.uuid)
        items.append((
            str(device.index),
            f"{device.index}: {device.name}",
            tip_("Run the solver on GPU {index} ({name})").format(
                index=device.index, name=device.name
            ),
            "NONE",
            device.index + 1,
        ))
    stored = self.solver_gpu_index
    stored_uuid = self.solver_gpu_uuid
    missing = (
        (stored != AUTOMATIC or bool(stored_uuid))
        and (
            (bool(stored_uuid) and stored_uuid not in present_uuids)
            or (not stored_uuid and stored not in present)
        )
    )
    if missing:
        missing_name = stored_uuid or str(stored)
        items.append((
            "MISSING",
            iface_("{index}: not detected").format(index=missing_name),
            tip_("The solver host reports no GPU {index}").format(
                index=missing_name
            ),
            "ERROR",
            STALE_SELECTION_ID,
        ))
    return items


def _get_solver_gpu(self):
    """Map the saved GPU identity onto the dropdown's numeric ID."""
    from ..core.gpu_devices import (
        AUTOMATIC,
        STALE_SELECTION_ID,
        find_device,
        find_device_by_uuid,
        has_probed,
    )

    device = find_device_by_uuid(self.solver_gpu_uuid)
    if self.solver_gpu_uuid and device is None:
        return STALE_SELECTION_ID
    index = device.index if device is not None else self.solver_gpu_index
    if index == AUTOMATIC:
        return 0
    if not self.solver_gpu_uuid and has_probed() and find_device(index) is None:
        return STALE_SELECTION_ID
    return index + 1


def _set_solver_gpu(self, value):
    """Store the picked device's display index and stable UUID."""
    from ..core.gpu_devices import AUTOMATIC, STALE_SELECTION_ID, find_device

    if value == STALE_SELECTION_ID:
        return
    index = AUTOMATIC if value == 0 else value - 1
    device = find_device(index)
    self.solver_gpu_index = index
    self.solver_gpu_uuid = "" if device is None else device.uuid


def _on_profile_selected(self, context):
    """Update callback when user picks a profile from the dropdown: apply the
    entry the dropdown's gate accepted (ui/profile_selection.py)."""
    from ..core.profile import apply_profile
    from ..core.utils import redraw_all_areas
    from .profile_selection import take_accepted

    profile = take_accepted(self, "profile_selection")
    if profile is not None:
        apply_profile(profile, self)
    redraw_all_areas(context)


def _on_ping_interval(self, _context):
    """Hand a new Ping Interval to the add-on's ping thread at once."""
    from ..core.facade import runner

    runner.ping_interval_s = float(self.ping_interval)


# The connection a new scene starts on: the native type of the platform Blender
# is running on, the one native type that can work here.
_THIS_PLATFORM_NATIVE = {
    "win32": "WIN_NATIVE",
    "darwin": "MAC_NATIVE",
}.get(sys.platform, "LINUX_NATIVE")


def _on_server_type(self, _context):
    """Drop the error left by a connection of the Type set before."""
    from ..core.client import communicator as com

    com.connection_type_changed()


class SSHState(PropertyGroup):
    # [node] action.load_profile
    # [feature] prop:SSHState.profile_path
    profile_path: StringProperty(
        name="Profile",
        subtype="FILE_PATH",
        default="",
        description="Path to a TOML connection profile file",
    )  # pyright: ignore
    # [node] action.load_profile
    # [feature] prop:SSHState.profile_selection
    profile_selection: EnumProperty(
        name="Profile",
        **kept_by_name("profile_selection", _get_profile_items,
                       gate=profile_gate("profile_selection")),
        update=_on_profile_selected,
        description="Select a connection profile",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] connection.host
    # [feature] prop:SSHState.host
    host: StringProperty(name="Host", default="")  # pyright: ignore
    # [node] connection.port
    # [feature] prop:SSHState.port
    port: IntProperty(  # pyright: ignore
        name="Port", default=22, min=1, max=65535, options=NOT_ANIMATABLE,
        description="SSH port of the host. The solver server's port is Docker Port",
    )
    # [node] connection.username
    # [feature] prop:SSHState.username
    username: StringProperty(name="User", default="")  # pyright: ignore
    default_key_path = os.path.expanduser("~/.ssh/id_ed25519")
    if not os.path.exists(default_key_path):
        default_key_path = os.path.expanduser("~/.ssh/id_rsa")
    # [node] connection.key_path
    # [feature] prop:SSHState.key_path
    key_path: StringProperty(
        name="SSH Key",
        subtype="FILE_PATH",
        default=default_key_path,
    )  # pyright: ignore
    # [node] connection.server_idle_timeout
    # [feature] prop:SSHState.server_idle_timeout
    server_idle_timeout: IntProperty(
        name="Stop Idle Server After (s)",
        default=DEFAULT_IDLE_STOP_S,
        min=0,
        soft_max=86400,
        description=(
            "Seconds after which the server stops itself when no Blender is "
            "connected to it and no simulation or build is running. 0 keeps "
            "it running until Stop Server. Applied at Start Server"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] connection.ping_interval
    # [feature] prop:SSHState.ping_interval
    ping_interval: IntProperty(
        name="Ping Interval (s)",
        default=DEFAULT_PING_INTERVAL_S,
        min=1,
        max=3600,
        update=_on_ping_interval,
        description=(
            "Seconds between the pings Blender sends a server it is "
            "connected to, which keep that server from stopping itself while "
            "Blender is idle. Must be shorter than Stop Idle Server After"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] connection.proxy_jump
    # [feature] prop:SSHState.proxy_jump
    proxy_jump: StringProperty(
        name="Proxy Jump",
        default="",
        description=(
            "Jump host to tunnel the connection through, written as ssh -J "
            "takes it: [user@]host[:port], comma separated for a chain. "
            "Leave empty to use the ProxyJump entry ~/.ssh/config gives for "
            "the host, if it has one"
        ),
    )  # pyright: ignore
    # The published image builds the solver at /root/ppf-contact-solver
    # (Dockerfile: PROJ_NAME=ppf-contact-solver, WORKDIR /root/${PROJ_NAME}),
    # so the field is already right for a reader who followed the public
    # docker run. It carries a default rather than a blank because the path
    # exists only inside the container: no public instruction prints it, and
    # from outside it can be read only by entering the running container.
    # [node] connection.docker_path
    # [feature] prop:SSHState.docker_path
    docker_path: StringProperty(
        name="Container Path",
        # Credit: tosroka proposed working Docker defaults (GitHub issue
        # #106).
        default="/root/ppf-contact-solver",
        description=(
            "Directory INSIDE the container that holds the solver, i.e. the "
            "one with target/release/ppf-cts-server under it. For the "
            "published image this is /root/ppf-contact-solver, which is the "
            "default. Not a path on the machine Blender runs on"
        ),
    )  # pyright: ignore
    # WHERE THE SOLVER RUNS. Three of these reach a server on THIS machine and
    # start it themselves, one per platform; the rest reach one somewhere else.
    #
    # EXPLICIT NUMERIC IDs, as every saved enum in this file must have. Blender
    # stores the NUMBER in the `.blend`, so 3-tuples auto-numbered by list order
    # mean deleting or reordering an item silently repoints every saved file.
    # The numbers here are the ones the 3-tuple list had, so every `.blend`
    # written before they were spelled out keeps the connection it was saved
    # with.
    #
    # SLOT 0 IS RETIRED AND STAYS RETIRED. It was `LOCAL`, a connection to a
    # server the artist had started by hand on this machine, and the three
    # native types replaced it: they reach the same server and also know how to
    # start it, which build directory it came out of, and which device it runs
    # on. Nothing may take the number back, because a `.blend` saved with Local
    # still carries it; `core.compat.scene_renames.migrate_retired_connection`
    # moves such a file onto this platform's native type and carries its path
    # across, which is why no item is offered for it here.
    #
    # THE DEFAULT IS THIS PLATFORM'S NATIVE TYPE (`_THIS_PLATFORM_NATIVE`),
    # chosen when the add-on loads.
    # [node] connection.server_type
    # [feature] prop:SSHState.server_type
    server_type: EnumProperty(  # pyright: ignore
        name="Type",
        items=[
            ("CUSTOM", "SSH", "Use a custom ssh config", "NONE", 1),
            ("COMMAND", "SSH Command", "Use ssh command", "NONE", 2),
            ("DOCKER", "Docker", "Use docker", "NONE", 3),
            ("DOCKER_SSH", "Docker over SSH", "Use docker over ssh", "NONE", 4),
            (
                "DOCKER_SSH_COMMAND",
                "Docker over SSH Command",
                "Use docker over ssh command",
                "NONE",
                5,
            ),
            (
                "WIN_NATIVE",
                "Windows Native",
                "Use a Windows build on this machine, and start its server",
                "NONE",
                6,
            ),
            (
                "MAC_NATIVE",
                "macOS Native",
                "Use a macOS build on this machine, and start its server",
                "NONE",
                7,
            ),
            (
                "LINUX_NATIVE",
                "Linux Native",
                "Use a Linux build on this machine, and start its server",
                "NONE",
                8,
            ),
        ],
        default=_THIS_PLATFORM_NATIVE,
        update=_on_server_type,
        options=NOT_ANIMATABLE,
    )
    # [node] connection.command
    # [feature] prop:SSHState.command
    command: StringProperty(name="SSH Command", default="ssh -p xxx root@zzz")  # pyright: ignore
    # The default names the container the project's own public instructions
    # create (README's `docker run --name ppf-contact-solver`), so the field is
    # already right for a reader who followed them. The previous default,
    # `ppf-dev`, is the name of this project's internal development container
    # and appears in no public instruction, so it matched nothing a community
    # user had and every first connection failed on it.
    # [node] connection.container
    # [feature] prop:SSHState.container
    container: StringProperty(
        name="Container",
        default="ppf-contact-solver",
        description=(
            "Name of the Docker container running the solver, as 'docker ps' "
            "lists it. The container must already exist; the add-on starts a "
            "stopped one but does not create one"
        ),
    )  # pyright: ignore
    # [node] connection.ssh_remote_path
    # [feature] prop:SSHState.ssh_remote_path
    ssh_remote_path: StringProperty(
        name="Remote Path", default=""
    )  # pyright: ignore
    # [node] connection.win_native_path
    # [feature] prop:SSHState.win_native_path
    win_native_path: StringProperty(
        name="Solver Path",
        subtype="DIR_PATH",
        default="",
        description="Root directory where ppf-cts-server.exe is located",
    )  # pyright: ignore
    # [node] connection.mac_native_path
    # [feature] prop:SSHState.mac_native_path
    mac_native_path: StringProperty(
        name="Solver Path",
        subtype="DIR_PATH",
        default="",
        description="Root directory where ppf-cts-server is located",
    )  # pyright: ignore
    # [node] connection.linux_native_path
    # [feature] prop:SSHState.linux_native_path
    linux_native_path: StringProperty(
        name="Solver Path",
        subtype="DIR_PATH",
        default="",
        description="Root directory where ppf-cts-server is located",
    )  # pyright: ignore
    # WHICH COMPUTE DEVICE THE SERVER RUNS ON.
    #
    # ONE PROPERTY FOR EVERY CONNECTION, not one each. The three natives differ
    # in which accelerator the host has, CUDA or ROCm against Metal, and the
    # remote connections differ in which machine is asked; none of them differs
    # in the QUESTION, so a second property would be two names for one choice
    # and would let a `.blend` carry answers that disagree.
    #
    # EXPLICIT NUMERIC IDs, as every saved enum in this file must have. Blender
    # stores the NUMBER in the `.blend`, so 3-tuples auto-numbered by list order
    # mean deleting or reordering an item silently repoints every saved file.
    # Retire a value by keeping its slot, never by removing it.
    #
    # GPU IS SLOT 0 AND THE DEFAULT, so every `.blend` saved before this
    # property existed reads as GPU, which is what those files were built
    # against.
    # [node] connection.native_device
    # [feature] prop:SSHState.native_device
    native_device: EnumProperty(
        name="Compute Device",
        description=(
            "Which build of the solver to run. GPU uses the solver host's "
            "accelerator (CUDA or ROCm on Windows and Linux, Metal on macOS); "
            "CPU runs the portable backend, which needs no GPU and is "
            "substantially slower"
        ),
        items=[
            (
                "GPU",
                "GPU",
                "Run the accelerated build (CUDA or ROCm on Windows and Linux, "
                "Metal on macOS)",
                "NONE",
                0,
            ),
            (
                "CPU",
                "CPU",
                "Run the portable CPU build. No GPU required, and "
                "substantially slower than the accelerated one",
                "NONE",
                1,
            ),
        ],
        default="GPU",
        # READ ONCE, WHEN THE SERVER IS SPAWNED. Blender makes every property
        # keyframable unless told otherwise, and `options` REPLACES that default
        # rather than adding to it, so leaving this off would put a working
        # keyframe button next to a value nothing samples per frame.
        options=set(),
    )  # pyright: ignore
    # WHICH ACCELERATOR, once Compute Device says GPU and the solver host holds
    # more than one GPU build. A Windows x64 distribution carries CUDA and ROCm
    # together, a Linux x86_64 one carries both as well, and a machine can have
    # an NVIDIA and an AMD card at once, so the artist needs a way to say which
    # one runs; a notebook says the same thing with ``App.set_backend``
    # (``frontend/_backends_.py``).
    #
    # AUTOMATIC IS SLOT 0 AND THE DEFAULT, so a `.blend` saved before this
    # property existed, and every artist who does not care, gets the rule rather
    # than a name: the one GPU build present, or where several are, the first
    # whose solver reports a usable device, CUDA before ROCm.
    #
    # EXPLICIT NUMERIC IDs, as every saved enum in this file must have, and a
    # retired value keeps its slot.
    # [node] connection.native_gpu_backend
    # [feature] prop:SSHState.native_gpu_backend
    native_gpu_backend: EnumProperty(
        name="GPU Backend",
        description=(
            "Which accelerator to run on when Compute Device is GPU and the "
            "solver host holds more than one GPU build"
        ),
        items=[
            (
                "AUTO",
                "Automatic",
                "Use the only GPU build present, or where there are several, "
                "the first whose solver reports a usable device (CUDA, then "
                "ROCm)",
                "NONE",
                0,
            ),
            (
                "CUDA",
                "CUDA",
                "Run the CUDA build, on an NVIDIA GPU. Refused by name when "
                "this folder has no CUDA build",
                "NONE",
                1,
            ),
            (
                "ROCM",
                "ROCm",
                "Run the ROCm build, on an AMD GPU. Refused by name when this "
                "folder has no ROCm build",
                "NONE",
                2,
            ),
        ],
        default="AUTO",
        # Read when the server is spawned, like Compute Device above, so it
        # carries no keyframe button.
        options=set(),
    )  # pyright: ignore
    # The index is retained for display and backward compatibility. UUID is
    # the stable saved identity used for launch; ``solver_gpu`` is only the
    # dropdown view and carries no saved value of its own.
    # [node] action.set_solver_gpu
    # [feature] prop:SSHState.solver_gpu_index
    solver_gpu_index: IntProperty(
        name="GPU Index",
        default=-1,
        min=-1,
        max=MAX_DEVICE_INDEX,
        description="CUDA device index for the solver server, or -1 to set no CUDA_VISIBLE_DEVICES",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.set_solver_gpu
    # [feature] prop:SSHState.solver_gpu_uuid
    solver_gpu_uuid: StringProperty(
        name="GPU UUID",
        default="",
        description="Stable UUID of the selected solver GPU",
    )  # pyright: ignore
    # [node] action.set_solver_gpu
    # [feature] prop:SSHState.solver_gpu
    solver_gpu: EnumProperty(
        name="GPU",
        items=_get_solver_gpu_items,
        get=_get_solver_gpu,
        set=_set_solver_gpu,
        description="Which CUDA device on the solver host the server runs the solver on",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] connection.docker_port
    # [feature] prop:SSHState.docker_port
    docker_port: IntProperty(
        name="Docker Port",
        default=DEFAULT_SERVER_PORT,
        min=1024,
        max=65535,
        description="Port of the solver server, for every connection type. A Docker container must expose it",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


# The last listing ``get_snap_objects`` built and what it was built from.
_snap_items_cache: dict = {}


@dynamic_enum_items
def get_snap_objects(self=None, context=None):
    """Get all objects supported by the snap tool.

    EnumProperty items are (identifier, display_name, tooltip).
    The *identifier* is the object's UUID so the selection survives
    renames within the session.  The display name is the human-visible
    object name.

    A panel redraw reads the two dropdowns and the Snap button's poll about
    ten times, and each read listed every object of the file with its
    tooltip (4 ms for 600 objects). The listing is kept with the key it was
    built from, and an unchanged key hands it back: the scene, each object's
    name, UUID, type and whether it is only drawn, the UUIDs of the rod groups' objects, and the
    templates as translated (the only way a language or English mode changes
    the text).
    """
    from ..core.utils import drawn_only_refusal
    from ..core.uuid_registry import get_object_uuid, index_memo

    scene = context.scene if context is not None else None
    # Each template is translated once per read: formatted per object as
    # messages, each tooltip cost two translations (11 ms for 1500 objects).
    none_label = str(iface_("None"))
    none_tip = str(tip_("No object selected"))
    mesh_tip = str(tip_("Mesh object: {name}"))
    curve_tip = str(tip_("Curve object: {name}"))

    def build_objects_key():
        rod_curve_uuids = set()
        if scene is not None:
            for group in iterate_active_object_groups(scene):
                if group.object_type != "ROD":
                    continue
                for assigned in group.assigned_objects:
                    if assigned.uuid:
                        rod_curve_uuids.add(assigned.uuid)
        return (
            frozenset(rod_curve_uuids),
            tuple((obj.name, get_object_uuid(obj), obj.type, bool(drawn_only_refusal(obj)))
                  for obj in bpy.data.objects),
        )

    # The object part of the key is the walk of every object (0.7 ms for 600,
    # 3 ms for 2400), and a panel draw or an MCP read asks the listing a dozen
    # times. Inside an ``object_index`` block no object is added, renamed or
    # re-identified, so the walk is made once per block.
    rod_uuids, objects_key = index_memo(
        ("snap_items_key", scene.as_pointer() if scene is not None else None),
        build_objects_key,
    )
    key = (
        scene.as_pointer() if scene is not None else None,
        none_label,
        none_tip,
        mesh_tip,
        curve_tip,
        rod_uuids,
        objects_key,
    )
    if _snap_items_cache.get("key") == key:
        return _snap_items_cache["items"]

    items = [("NONE", none_label, none_tip)]
    for obj in bpy.data.objects:
        uid = get_object_uuid(obj)
        if not uid or drawn_only_refusal(obj):
            continue
        if obj.type == "MESH":
            items.append((uid, obj.name, mesh_tip.format(name=obj.name)))
        elif obj.type == "CURVE" and uid in rod_uuids:
            items.append((uid, obj.name, curve_tip.format(name=obj.name)))
    _snap_items_cache["key"] = key
    _snap_items_cache["items"] = items
    return items


@dynamic_enum_items
def _get_scene_profile_items(self, context):
    """Dynamic callback for scene_profile_selection EnumProperty."""
    from .dynamics.profile_ops import profile_enum_items

    return profile_enum_items(self.scene_profile_path, tip_("Scene profile: {name}"))


def _on_scene_profile_selected(self, context):
    """Update callback when user picks a scene param profile: apply the entry
    the dropdown's gate accepted (ui/profile_selection.py)."""
    from ..core.profile import apply_scene_profile
    from ..core.utils import redraw_all_areas
    from ..models.groups import invalidate_overlays
    from .profile_selection import take_accepted

    profile = take_accepted(self, "scene_profile_selection")
    if profile is None:
        redraw_all_areas(context)
        return
    apply_scene_profile(profile, self)
    invalidate_overlays()
    redraw_all_areas(context)


def _on_direction_preview_changed(self, context):
    from ..models.groups import invalidate_overlays

    invalidate_overlays()


def _on_flow_view_changed(self, context):
    # The Flow View compares its settings itself, so the other overlays need
    # not be built again.
    from ..core.utils import redraw_all_windows

    redraw_all_windows("VIEW_3D")


def _on_hide_overlay_colors_changed(self, context):
    from .dynamics.overlay import apply_object_overlays

    apply_object_overlays()


def _scene_gravity(self):
    """Blender's Scene > Gravity vector, or zero while its checkbox is off.

    The getter of ``State.scene_gravity_display``. The state lives on the
    scene (``scene.zozo_contact_solver.state``), so ``id_data`` is that scene.
    """
    scene = self.id_data
    if not scene.use_gravity:
        return (0.0, 0.0, 0.0)
    return tuple(scene.gravity)


# The `State` fields the Backend Communicator, MCP and JupyterLab panels own:
# which project the connection works on, how the add-on talks to its servers,
# and which of those panels' boxes are open. They are not simulation
# parameters, so `solver.clear()` leaves them as they are, and a scene the
# add-on makes takes them from the scene it was made from
# (`carry_backend_settings`).
BACKEND_STATE_PROPS = frozenset({
    "project_name",
    "debug_mode",
    "server_script",
    "shell_command",
    "use_shell",
    "data_size",
    "max_console_lines",
    "log_file_path",
    "mcp_port",
    "reload_port",
    "jupyter_port",
    "jupyter_last_export",
    "jupyter_last_export_server",
    "show_connection",
    "show_connection_advanced",
    "show_hardware",
    "show_statistics",
    "show_scene_info",
    "show_mcp",
    "show_jupyter",
    "show_passes",
})


# What the scene records ABOUT the backend: the session its results came from
# and what the last upload sent (and one still in flight). They change when
# the backend's state does, at a transfer or a new session, never because the
# scene was emptied: `solver.clear()` clears neither the server's build nor
# the session, so it keeps the records that describe them. Dropping them
# would silence the changed-since-transfer warning and lose the matrices a
# fetch places its result with.
BACKEND_RECORD_PROPS = frozenset({
    "last_session_id",
    "mesh_hash_json",
    "sent_upload_json",
    "pending_mesh_hash_json",
    "transfer_world_json",
    "pending_transfer_world_json",
    "transfer_edits_json",
    "pending_transfer_edits_json",
    "start_not_sent",
})


def carry_backend_settings(src_scene, dst_scene) -> None:
    """Give *dst_scene* the backend settings *src_scene* has.

    The connection is one per Blender, but its settings are stored per scene,
    so a new scene would show the Backend Communicator panel at its defaults
    while the connection still runs on the previous scene's. This copies the
    connection settings and the `BACKEND_STATE_PROPS` fields across, so the
    panel reads the same in both and the connection is not asked to change.
    """
    from ..core.param_introspect import copy_scalar_props
    from ..models.groups import get_addon_data

    if src_scene is None or src_scene == dst_scene:
        return
    from ..core.selected_row import name_key

    src, dst = get_addon_data(src_scene), get_addon_data(dst_scene)
    # The profile row is carried as it reads, without applying its entry: the
    # fields copied next are the source's own values, edits made after the
    # profile included, and applying the entry is refused while a
    # connection is up, which is when a new scene is usually made.
    profile = frozenset({"profile_path", "profile_selection"})
    dst.ssh_state.profile_path = src.ssh_state.profile_path
    chosen = src.ssh_state.get(name_key("profile_selection"))
    if chosen is None:
        dst.ssh_state.pop(name_key("profile_selection"), None)
    else:
        dst.ssh_state[name_key("profile_selection")] = chosen
    copy_scalar_props(src.ssh_state, dst.ssh_state, exclude=profile)
    copy_scalar_props(src.state, dst.state, filter_fn=lambda n: n in BACKEND_STATE_PROPS)
    # The session is the .blend's, mirrored on every scene. The transfer
    # records are not carried: the new scene has sent nothing.
    dst.state.last_session_id = src.state.last_session_id


# A checkpoint is the solver's saved state of its frame ``n``, counted from 0
# at the starting frame, so it is Blender frame ``n + start``. Every surface
# that lists or takes a checkpoint (Save Checkpoints, the Resume dialog, MCP
# and the scripting API) speaks the Blender frame and converts at the wire
# through this pair, so a checkpoint asked for at frame F is listed as F and
# resumed by F; the panel's "Last Saved" adds the starting frame the same way.
def checkpoint_to_blender_frame(n: int, start: int) -> int:
    """Blender frame of the solver's saved state *n* under starting frame *start*."""
    return int(n) + int(start)


def blender_frame_to_checkpoint(frame: int, start: int) -> int:
    """Solver frame index of Blender *frame* under starting frame *start*."""
    return int(frame) - int(start)


class State(PropertyGroup):
    # [node] none: a record of a migration
    # [feature] prop:State.uuid_migration_result
    uuid_migration_result: StringProperty(
        name="UUID Migration Result",
        default="",
    )  # pyright: ignore
    # [node] action.load_profile
    # [feature] prop:State.scene_profile_path
    scene_profile_path: StringProperty(
        name="Scene Profile",
        subtype="FILE_PATH",
        default="",
        description="Path to a TOML scene parameter profile file",
    )  # pyright: ignore
    # [node] action.load_profile
    # [feature] prop:State.scene_profile_selection
    scene_profile_selection: EnumProperty(
        name="Scene Profile",
        **kept_by_name("scene_profile_selection", _get_scene_profile_items,
                       gate=profile_gate("scene_profile_selection")),
        update=_on_scene_profile_selected,
        description="Select a scene parameter profile",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.step_size
    # [feature] prop:State.step_size
    step_size: FloatProperty(
        name="Step Size",
        default=0.01,
        min=0.001,
        # The solver's limit (`core/limits.py`), so the field cannot be set past
        # what the solver accepts.
        max=MAX_STEP_SIZE,
        precision=3,
        unit="TIME",
        soft_min=0.001,
        soft_max=MAX_STEP_SIZE,
        description="Simulation step size",
    )  # pyright: ignore
    # [node] scene_settings.min_newton_steps
    # [feature] prop:State.min_newton_steps
    min_newton_steps: IntProperty(
        name="Min Newton Steps",
        default=1,
        min=1,
        max=64,
        description="Minimum number of Newton steps. A step whose pose has settled may end sooner",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.air_density
    # [feature] prop:State.air_density
    air_density: FloatProperty(
        # The name in scripts and files says density; the value is the drag
        # for each m/s of speed, whatever the density of the air.
        name="Air Drag",
        default=0.001,
        min=0.0,
        max=0.01,
        precision=3,
        soft_min=0.001,
        soft_max=0.01,
        description=(
            "Drag of the air. A surface facing the flow feels 100 x this "
            "value, in newtons per square meter for each m/s of relative speed, "
            "at any step size. About 0.007 is like real air for cloth that moves "
            "at 1 m/s"
        ),
    )  # pyright: ignore
    # [node] scene_settings.real_air
    # [feature] prop:State.real_air
    real_air: BoolProperty(  # pyright: ignore
        name="Real Air",
        default=False,
        description=(
            "Let the air brake the cloth as real air does: with the square of "
            "the speed, so that a light cloth floats and a heavy one falls. Air "
            "Drag, Air Friction and their keyframes are kept for when this is "
            "turned off"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.real_air_density
    # [feature] prop:State.real_air_density
    real_air_density: FloatProperty(  # pyright: ignore
        name="Air Density (kg/m\u00b3)",
        default=1.2,
        min=0.01,
        max=100.0,
        soft_max=2.0,
        precision=2,
        description="How heavy the air is. 1.2 is the air of a room",
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.real_air_drag
    # [feature] prop:State.real_air_drag
    real_air_drag: FloatProperty(  # pyright: ignore
        name="Drag Coefficient",
        default=1.2,
        min=0.1,
        max=3.0,
        precision=2,
        description=(
            "How much of the air a surface facing the flow takes along: it feels "
            "1/2 x density x this value x speed squared, in newtons per square "
            "meter. 1.1 to 1.3 is a flat sheet"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.real_air_low_speed
    # [feature] prop:State.real_air_low_speed
    real_air_low_speed: FloatProperty(  # pyright: ignore
        name="Low Speed Drag",
        default=0.65,
        min=0.0,
        max=10.0,
        soft_max=2.0,
        precision=2,
        description=(
            "More drag for slow cloth, so that a hem comes to rest and does not "
            "tremble. A surface facing the flow feels this value for each m/s, in "
            "newtons per square meter"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.real_air_friction
    # [feature] prop:State.real_air_friction
    real_air_friction: FloatProperty(  # pyright: ignore
        name="Air Friction",
        default=0.03,
        min=0.0,
        max=1.0,
        precision=2,
        description=(
            "Drag along the surface, as a share of the drag of a surface facing "
            "the flow. Cloth has about 0.02 to 0.05, from experience"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] none: which box is folded open
    # [feature] prop:State.show_real_air
    show_real_air: BoolProperty(  # pyright: ignore
        name="Show Values",
        default=False,
        description="Show the values of Real Air",
        options=set(),
    )
    # [node] scene_settings.gravity
    # [feature] prop:State.gravity_3d
    gravity_3d: FloatVectorProperty(
        name="Gravity (m/s\u00b2)",
        subtype="XYZ",
        size=3,
        default=(0.0, 0.0, -9.8),
        precision=2,
        description="Gravity acceleration vector (m/s\u00b2)",
        update=_on_direction_preview_changed,
    )  # pyright: ignore
    # [node] scene_settings.use_scene_gravity
    # [feature] prop:State.use_scene_gravity
    use_scene_gravity: BoolProperty(  # pyright: ignore
        name="Take Gravity from Scene",
        default=False,
        description=(
            "Use Blender's Scene > Gravity for the simulation: its X, Y and Z, "
            "and none while its checkbox is off. The Gravity field keeps its "
            "value for when this is turned off"
        ),
        options=NOT_ANIMATABLE,
    )
    # READ-ONLY: what Take Gravity from Scene uses, shown in place of the field
    # and read by the encoder (`encoder.resolve_gravity_3d`), so the panel and
    # the solve cannot disagree.
    # [node] none: shows Blender's own gravity
    # [feature] prop:State.scene_gravity_display
    scene_gravity_display: FloatVectorProperty(  # pyright: ignore
        name="Gravity (m/s\u00b2)",
        subtype="XYZ",
        size=3,
        precision=2,
        get=_scene_gravity,
        description=(
            "Blender's Scene > Gravity, zero while its checkbox is off"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] visualization.preview_gravity_direction
    # [feature] prop:State.preview_gravity_direction
    preview_gravity_direction: BoolProperty(
        name="Preview Direction",
        default=False,
        description="Show gravity direction preview in viewport",
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_wind
    show_wind: BoolProperty(
        name="Wind",
        default=False,
        description="Toggle visibility of wind parameters",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.wind_direction
    # [feature] prop:State.wind_direction
    wind_direction: FloatVectorProperty(
        name="Direction",
        default=(0.0, 0.0, 0.0),
        subtype="XYZ",
        description="Wind direction vector (XYZ)",
        update=_on_direction_preview_changed,
    )  # pyright: ignore
    # [node] scene_settings.wind_strength
    # [feature] prop:State.wind_strength
    wind_strength: FloatProperty(
        name="Strength (m/s)",
        default=0.0,
        min=0.0,
        max=1000.0,
        precision=2,
        description="Wind strength (m/s)",
        update=_on_direction_preview_changed,
    )  # pyright: ignore
    # [node] visualization.preview_wind_direction
    # [feature] prop:State.preview_wind_direction
    preview_wind_direction: BoolProperty(
        name="Preview Direction",
        default=False,
        description="Show wind direction preview in viewport",
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # --- Force fields (issues #151 and #114) ---
    #
    # Every one of these is read ONCE per Transfer and so NOT_ANIMATABLE: a
    # keyframe on one would be ignored by the solve. The fields themselves
    # animate through their own objects.
    # [node] none: which box is open
    # [feature] prop:State.show_force_field
    show_force_field: BoolProperty(
        name="Force Fields",
        default=False,
        description="Toggle visibility of the force field settings",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field.collection
    # [feature] prop:State.force_field_collection
    force_field_collection: PointerProperty(
        name="Collection",
        type=bpy.types.Collection,
        description=(
            "Take force fields only from this collection. Empty takes every "
            "force field in the scene"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field.script_text
    # [feature] prop:State.force_field_script
    force_field_script: PointerProperty(
        name="Script",
        type=bpy.types.Text,
        description=(
            "A text holding def eval(x, y, z, t) returning (ax, ay, az) in m/s^2, "
            "in Blender's axes and scene units, t in seconds. Evaluated exactly "
            "at every vertex on the solver, in addition to the force field objects"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field_target
    # [feature] prop:State.force_field_targets
    force_field_targets: CollectionProperty(
        type=ForceFieldTarget, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field_target.groups
    # [feature] prop:State.force_field_script_all
    force_field_script_all: BoolProperty(
        name="Apply to All Groups",
        default=True,
        description="The script pushes every simulated group; turn off to choose the groups",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field_target.groups
    # [feature] prop:State.force_field_script_groups
    force_field_script_groups: CollectionProperty(
        type=ForceFieldGroupRef, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.force_field_script_groups_index
    force_field_script_groups_index: IntProperty(
        name="Selected Group",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field.visualize
    # [feature] prop:State.force_field_visualize
    force_field_visualize: BoolProperty(
        name="Visualize",
        default=False,
        description="Draw the force field as arrows in the viewport",
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field.preview_resolution
    # [feature] prop:State.force_field_preview_resolution
    force_field_preview_resolution: IntVectorProperty(
        name="Preview Resolution",
        size=3,
        default=(8, 8, 8),
        min=2,
        max=48,
        description=(
            "Arrows drawn along X, Y and Z, at the timeline's current frame. "
            "Only for drawing; the solver evaluates each field exactly at every vertex"
        ),
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # --- Fluid simulators ---
    # [node] fluid_sim
    # [feature] prop:State.fluid_sims
    fluid_sims: CollectionProperty(type=FluidSimItem, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.fluid_sims_index
    fluid_sims_index: IntProperty(
        name="Selected Air Simulation",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.air_friction
    # [feature] prop:State.air_friction
    air_friction: FloatProperty(
        name="Air Friction",
        default=0.2,
        min=0.0,
        max=1.0,
        precision=2,
        description="Ratio of tangential friction to normal friction for air drag/lift",
    )  # pyright: ignore
    # [node] scene_settings.world_scaling
    # [feature] prop:State.world_scaling
    world_scaling: FloatProperty(
        name="World Scaling",
        default=1.0,
        min=0.001,
        max=1000.0,
        soft_min=0.01,
        soft_max=100.0,
        precision=4,
        description=(
            "Uniform scale applied to the scene before simulating; results are "
            "scaled back so the scene stays at its authored size (e.g. 0.1 "
            "simulates a 15 m mesh at 1.5 m, under the same gravity). Positions, "
            "contact gaps, velocities and the constraint gap scale with it; "
            "gravity, wind, material parameters and torques do not. Ignored "
            "while Take Unit Scale from Scene is on"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.use_scene_unit_scale
    # [feature] prop:State.use_scene_unit_scale
    use_scene_unit_scale: BoolProperty(  # pyright: ignore
        name="Take Unit Scale from Scene",
        default=False,
        description=(
            "Use the Blender scene's Unit Scale (Scene > Units) as World "
            "Scaling instead of the World Scaling field: one scene unit is "
            "simulated as that many meters"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.friction_mode
    # [feature] prop:State.friction_mode
    friction_mode: EnumProperty(
        name="Friction Mode",
        items=[
            ("MIN", "Minimum", "Use min(friction_A, friction_B); the more slippery side wins"),
            ("MAX", "Maximum", "Use max(friction_A, friction_B); the grippier side wins"),
            ("MEAN", "Mean", "Use 0.5 * (friction_A + friction_B)"),
        ],
        default="MIN",
        description="How to combine friction coefficients of two contacting elements",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.precond
    # [feature] prop:State.precond
    precond: EnumProperty(
        name="Preconditioner",
        # Explicit numeric IDs (4th=icon, 5th=number) freeze each identifier to
        # its slot so reordering or removing an item later cannot silently
        # corrupt the choice stored in pre-existing .blend files.
        items=[
            ("BLOCK_JACOBI", "Block Jacobi",
             "3x3 per-vertex diagonal preconditioner (default): fast with the "
             "device-resident PCG loop and does not run out of memory on "
             "heavy-contact scenes", "NONE", 0),
            ("SCHWARZ", "Schwarz",
             "Single-level additive aggregate-Schwarz; fewer iterations on "
             "systems mixing stiff and soft elements, but heavier per iteration "
             "and can OOM on large contact counts", "NONE", 1),
            ("MULTIGRID", "Multigrid",
             "Geometric multigrid over grids laid on each connected piece of "
             "mesh; far fewer iterations, faster on large cloth and soft "
             "bodies, slower than Block Jacobi on small scenes and on stacked "
             "solids, and not available with PDRD groups", "NONE", 2),
        ],
        default="BLOCK_JACOBI",
        description="Preconditioner for the PCG linear solver",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.schwarz_levels
    # [feature] prop:State.schwarz_levels
    schwarz_levels: EnumProperty(
        name="Schwarz Levels",
        # Explicit numeric IDs freeze each identifier to its slot so reordering
        # or removing an item later cannot silently corrupt the choice stored
        # in pre-existing .blend files.
        items=[
            ("LEVEL_1", "Level 1",
             "Single-level additive aggregate-Schwarz smoother", "NONE", 0),
            ("LEVEL_2", "Level 2",
             "Two-level additive Schwarz with a coarse correction over the "
             "connectivity partition; reduces the worst-case PCG iteration "
             "count on stiff multibody contact", "NONE", 1),
        ],
        default="LEVEL_2",
        description=(
            "Number of additive levels for the Schwarz preconditioner "
            "(only used when the preconditioner is Schwarz)"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.inactive_momentum_frames
    # [feature] prop:State.inactive_momentum_frames
    inactive_momentum_frames: IntProperty(
        name="Inactive Momentum Frames",
        default=0,
        min=0,
        max=600,
        description="Number of frames with inactive momentum (0 to disable)",
        # A count of frames from the start of the solve has no per-frame value
        # (see NOT_ANIMATABLE in state_types.py).
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.sew_first_frames
    # [feature] prop:State.sew_first_frames
    sew_first_frames: IntProperty(
        name="Sew First",
        default=0,
        min=0,
        max=600,
        description=(
            "Frames in which the seams draw together while the cloth keeps still. Gravity, wind and force "
            "fields wait until then, and their keyframes stay as they are (0 to disable). Parts joined "
            "into one mesh are sewn from the start"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.save_state_on_finish
    # [feature] prop:State.save_state_on_finish
    save_state_on_finish: BoolProperty(
        name="Save State on Finish",
        default=False,
        description=(
            "Save the simulation state on the final frame before the solver "
            "exits, so the result stays resumable even when auto-save is off"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # "Save and Checkpoints" UI box: a collapsible group above Wind that
    # collects Save State on Finish, the Auto Save sub-box, and the
    # per-frame Save Checkpoints list.
    # [node] none: which box is open
    # [feature] prop:State.show_save_and_checkpoints
    show_save_and_checkpoints: BoolProperty(
        name="Save and Checkpoints",
        default=False,
        description="Toggle visibility of the save and checkpoint settings",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_auto_save
    show_auto_save: BoolProperty(
        name="Auto Save",
        default=False,
        description="Toggle visibility of the auto-save interval settings",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_checkpoints
    show_checkpoints: BoolProperty(
        name="Save Checkpoints",
        default=False,
        description="Toggle visibility of the per-frame save checkpoints list",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Per-frame save checkpoints (input side). Each item is a Blender
    # 1-based frame at which the solver writes a resumable state. The
    # encoder converts these to solver 0-based indices. Distinct from
    # ``checkpoint_frames`` below, which lists states the solver has
    # already saved (the Resume-From dialog reads that one).
    # [node] checkpoints.frames
    # [feature] prop:State.save_checkpoint_frames
    save_checkpoint_frames: CollectionProperty(type=SaveCheckpointFrameItem)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.save_checkpoint_frames_index
    save_checkpoint_frames_index: IntProperty(
        name="Selected Checkpoint Frame",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore

    def convert_save_checkpoint_frames_to_remote(self) -> list[int]:
        """Sorted, de-duplicated solver 0-based frames for the encoder.

        The UIList stores Blender frames; the solver counts frames from 0 at
        the resolved starting frame (Blender N -> solver N - start). Solver
        frame 0 is the rest pose written before the step loop and is never a
        checkpoint, so a checkpoint at or before the starting frame would save
        nothing, and is refused by frame rather than dropped.
        """
        # Local import: ``core.encoder`` pulls in the encoders, which read
        # this module's PropertyGroups.
        from ..core.encoder import resolve_start_frame
        start = resolve_start_frame(self)
        early = sorted(
            int(item.frame) for item in self.save_checkpoint_frames
            if int(item.frame) <= start
        )
        if early:
            raise ValueError(
                f"Checkpoint frame {early[0]} is at or before the starting "
                f"frame {start}, where nothing has been simulated yet, so it "
                f"would save nothing. Move it after frame {start}, or remove it."
            )
        return sorted({
            blender_frame_to_checkpoint(item.frame, start)
            for item in self.save_checkpoint_frames
        })
    # [node] scene_settings.frame_start
    # [feature] prop:State.frame_start
    frame_start: IntProperty(
        name="Starting Frame",
        default=1,
        min=0,
        # The last frame a Blender timeline holds (Scene.frame_end's own
        # hard max): output frames land on Blender frames.
        max=MAX_TIMELINE_FRAME,
        update=_sync_scene_timeline_to_sim,
        description=(
            "Blender frame the simulation's first output frame lands on, so a "
            "solve can be placed after a hand-animated lead-in. Simulated time "
            "zero is this frame. Ignored while Take Starting Frame from Scene "
            "is on"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.use_scene_frame_start
    # [feature] prop:State.use_scene_frame_start
    use_scene_frame_start: BoolProperty(  # pyright: ignore
        name="Take Starting Frame from Scene",
        default=False,
        update=_sync_scene_timeline_to_sim,
        description=(
            "Start the simulation at the Blender scene's start frame instead of "
            "the Starting Frame field, so the solve tracks the scene timeline"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.frame_count
    # [feature] prop:State.frame_count
    frame_count: IntProperty(
        name="Frame Count",
        default=180,
        min=10,
        # A frame past the timeline's last cannot be played or fetched, and
        # Transfer samples every keyframed setting at every frame, so an
        # unbounded count made it build a list of billions of frames.
        max=MAX_TIMELINE_FRAME,
        update=_sync_scene_timeline_to_sim,
        description="Number of frames for simulation",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.frame_rate
    # [feature] prop:State.frame_rate
    frame_rate: IntProperty(
        name="FPS",
        default=60,
        # Low rates (1, 2, 6, ...) are legitimate: each frame simply covers
        # more simulated time, and the solver already runs fractional rates
        # below 24 under Time Scale (substep dt is clamped to a frame
        # fraction solver-side, so a long frame just takes more substeps).
        min=1,
        soft_max=240,
        description=(
            "Frame rate the simulation runs at: how much simulated time one "
            "frame covers. Ignored while Take FPS from Scene is on"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.use_scene_fps
    # [feature] prop:State.use_scene_fps
    use_scene_fps: BoolProperty(  # pyright: ignore
        name="Take FPS from Scene",
        default=False,
        description=(
            "Solve at the Blender scene's frame rate instead of FPS, so that the "
            "cloth moves at its real speed when the scene plays"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] action.run_simulation
    # [feature] prop:State.run_passes
    run_passes: IntProperty(
        name="Passes",
        default=1,
        min=1,
        max=10,
        description=(
            "How many times to simulate. Before each new pass, the cloth gets "
            "more triangles where the last one showed it needs them"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.refine_objects_index
    refine_objects_index: IntProperty(
        name="Selected Object",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.run_simulation
    # [feature] prop:State.run_max_increase
    run_max_increase: FloatProperty(
        name="Max Increase",
        default=3.0,
        min=1.0,
        max=1000.0,
        soft_max=10.0,
        precision=1,
        step=50,
        description="How many times the original triangles the cloth may have in the last pass. 2 is twice",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.time_scale
    # [feature] prop:State.time_scale
    time_scale: FloatProperty(  # pyright: ignore
        name="Time Scale",
        default=1.0,
        min=0.01,
        max=10.0,
        soft_min=0.1,
        soft_max=1.0,
        description=(
            "Playback speed of the Blender animation in simulated time. "
            "1.0 runs the animation in real time; 0.5 re-interprets it at "
            "half speed, so fast keyframed motion (a combat move driving a "
            "collider) covers the same path over twice the simulated time "
            "and the cloth has time to respond. Gravity and materials stay "
            "physical, so cloth settles more per frame at lower values. "
            "Solve cost grows as 1 / Time Scale"
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] none: which box is open
    # [feature] prop:State.show_advanced_parameters
    show_advanced_parameters: BoolProperty(
        name="Advanced Params",
        default=False,
        description="Toggle visibility of advanced parameters",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.line_search_max_t
    # [feature] prop:State.line_search_max_t
    line_search_max_t: FloatProperty(
        name="Line Search Max T",
        default=1.25,
        min=0.1,
        max=10.0,
        precision=2,
        description="Factor to extend TOI for CCD to avoid possible solver divergence",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.constraint_ghat
    # [feature] prop:State.constraint_ghat
    constraint_ghat: FloatProperty(
        name="Constraint Gap",
        default=0.001,
        min=0.0001,
        max=0.1,
        precision=4,
        description="Gap distance to activate boundary condition barriers",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.cg_max_iter
    # [feature] prop:State.cg_max_iter
    cg_max_iter: IntProperty(
        name="PCG Max Iterations",
        default=10000,
        min=100,
        max=100000,
        description="Maximum number of PCG iterations before divergence",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.cg_tol
    # [feature] prop:State.cg_tol
    cg_tol: FloatProperty(
        name="PCG Tolerance",
        default=0.001,
        min=0.00001,
        max=0.1,
        precision=5,
        description="Relative tolerance for PCG solver termination",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.include_face_mass
    # [feature] prop:State.include_face_mass
    include_face_mass: BoolProperty(
        name="Include Face Mass",
        default=False,
        description="Include shell mass for surface elements of volume solids",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.repeatable
    # [feature] prop:State.repeatable
    repeatable: BoolProperty(
        name="Repeatable Runs",
        default=False,
        description=(
            "Give exactly the same result on every run of the same scene on the same machine. Slower on a "
            "CUDA GPU, and the CPU always does. The Metal and ROCm solvers refuse it"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.disable_contact
    # [feature] prop:State.disable_contact
    disable_contact: BoolProperty(
        name="Disable Contact",
        default=False,
        description="Disable all contact detection in the simulation",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.auto_save
    # [feature] prop:State.auto_save
    auto_save: BoolProperty(  # pyright: ignore
        name="Auto Save",
        default=False,
        description="Enable auto-saving of the simulation state",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.auto_save_interval
    # [feature] prop:State.auto_save_interval
    auto_save_interval: IntProperty(  # pyright: ignore
        name="Auto Save Interval",
        default=10,
        min=1,
        description="Interval for auto-saving the simulation state",
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.keep_states
    # [feature] prop:State.keep_states
    keep_states: IntProperty(  # pyright: ignore
        name="Keep Saved States",
        default=0,
        min=0,
        description=(
            "Number of auto-saved checkpoints to retain. 0 keeps all "
            "(required for resuming from older frames)."
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] scene_settings.vertex_air_damp
    # [feature] prop:State.vertex_air_damp
    vertex_air_damp: FloatProperty(  # pyright: ignore
        name="Vertex Air Damping",
        default=0.0,
        min=0.0,
        max=1.0,
        precision=6,
        step=1,
        description=(
            "Damping force of the air on every vertex: 100 x this value, in "
            "newtons for each m/s of speed, at any step size"
        ),
    )
    # [node] scene_settings.fix_xz
    # [feature] prop:State.fix_xz
    fix_xz: FloatProperty(  # pyright: ignore
        name="Fix XZ Above Height",
        default=0.0,
        min=0.0,
        precision=3,
        description=(
            "Height threshold (m) above which lateral (XY in Blender, "
            "XZ in solver Y-up) motion is constrained. 0 disables. "
            "Useful for hanging cloth/rods from above without an explicit pin."
        ),
        options=NOT_ANIMATABLE,
    )
    # [node] none: which box is open
    # [feature] prop:State.show_statistics
    show_statistics: BoolProperty(
        name="Statistics",
        default=True,
        description="Toggle visibility of simulation statistics",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_scene_info
    show_scene_info: BoolProperty(
        name="Scene Info",
        default=True,
        description="Toggle visibility of scene information",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_hardware
    show_hardware: BoolProperty(
        name="Remote Hardware",
        default=False,
        description="Toggle visibility of remote hardware info",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: shows the Debug panel
    # [feature] prop:State.debug_mode
    debug_mode: BoolProperty(
        name="Debug Options",
        default=False,
        description="Enable or disable debug mode",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.execute_server_command
    # [feature] prop:State.server_script
    server_script: StringProperty(
        name="Args",
        default="",
        description="Arguments to the ppf-cts-server binary",
    )  # pyright: ignore
    # [node] action.execute_shell_command
    # [feature] prop:State.shell_command
    shell_command: StringProperty(
        name="Command",
        default="",
        description="Shell command to execute",
    )  # pyright: ignore
    # [node] none: the MCP server's own setting
    # [feature] prop:State.mcp_port
    mcp_port: IntProperty(
        name="MCP Port",
        default=DEFAULT_MCP_PORT,
        min=1024,
        max=65535,
        description="Port number for MCP server communication",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: developer reload tooling
    # [feature] prop:State.reload_port
    reload_port: IntProperty(
        name="Reload Port",
        default=DEFAULT_RELOAD_PORT,
        min=1024,
        max=65535,
        description="TCP port for addon reload server",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] scene_settings.jupyter_port
    # [feature] prop:State.jupyter_port
    jupyter_port: IntProperty(
        name="JupyterLab Port",
        default=8080,
        min=1024,
        max=65535,
        description="Port number for JupyterLab server",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_connection
    show_connection: BoolProperty(
        name="Connection",
        default=True,
        description="Toggle visibility of connection settings",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_connection_advanced
    show_connection_advanced: BoolProperty(
        name="Advanced",
        default=False,
        description="Toggle visibility of advanced connection settings",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_mcp
    show_mcp: BoolProperty(
        name="MCP Settings",
        default=False,
        description="Toggle visibility of MCP settings panel",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is folded open
    # [feature] prop:State.show_passes
    show_passes: BoolProperty(
        name="Multi-Pass Cloth",
        default=False,
        description="Show the settings that simulate cloth more than once, with more triangles each time",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_jupyter
    show_jupyter: BoolProperty(
        name="JupyterLab",
        default=False,
        description="Toggle visibility of JupyterLab export panel",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: a record of the last export
    # [feature] prop:State.jupyter_last_export
    jupyter_last_export: StringProperty(
        name="Last Export Path",
        default="",
        description="Path of the last exported JupyterLab notebook",
    )  # pyright: ignore
    # [node] none: a record of the last export
    # [feature] prop:State.jupyter_last_export_server
    jupyter_last_export_server: StringProperty(
        name="Last Export Server",
        default="",
        description="The server the last exported JupyterLab notebook was written through",
    )  # pyright: ignore
    # [node] action.set_console_max_lines
    # [feature] prop:State.max_console_lines
    max_console_lines: IntProperty(
        name="Max Console Lines",
        default=60,
        min=8,
        max=10000,
        description="Maximum number of lines to keep in the console",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.execute_shell_command
    # [feature] prop:State.use_shell
    use_shell: BoolProperty(
        name="Run as Shell",
        default=True,
        description="Execute commands using a shell",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.debug_data_send
    # [feature] prop:State.data_size
    data_size: IntProperty(
        name="Data Size (MB)",
        default=1,
        min=1,
        max=256,
        description="Size of data to transfer in MB",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.set_console_log_path
    # [feature] prop:State.log_file_path
    log_file_path: StringProperty(
        name="Log Path",
        default="",
        description=(
            "Path to export console log to. Leave empty to disable file "
            "logging; pick a destination via the file-browser button to "
            "enable it."
        ),
    )  # pyright: ignore
    # [node] scene_settings.project_name
    # [feature] prop:State.project_name
    project_name: StringProperty(
        name="Project Name",
        default="unnamed",
        description=(
            "Name of the current project. Renaming it while connected "
            "switches the connection to that project on the same server"
        ),
        update=_on_project_name_changed,
    )  # pyright: ignore
    # [node] none: a record of what was fetched
    # [feature] prop:State.fetched_frame
    fetched_frame: CollectionProperty(
        type=FetchedFrameItem,
        name="Fetched Frame",
        description="A list of fetched frames",
    )  # pyright: ignore
    # The record of fetched frames belongs to the project its frames came
    # from. Fetch All skips every frame the record lists, so a record read
    # against another project would skip frames that project never sent; it
    # reads as empty instead, on every path that reaches another project (a
    # switch while connected, a rename made offline and then connected, a
    # connection to another name), not only the ones that clear it.

    def _fetched_record_is_current(self) -> bool:
        """Whether the record belongs to the project the connection names.

        With no connection there is no other project to read it against, and
        a record saved before entries named their project names none.
        """
        from ..core.client import communicator as com

        project = com.project_name
        if not project or not self.fetched_frame:
            return True
        return self.fetched_frame[0].project in ("", project)

    # The objects whose fetched animation was deleted while the record stood
    # (a bake, a removal from its group, a mesh cleanup), as UUIDs. Their
    # frames are no longer on disk, so once one of them is assigned again the
    # record no longer describes the scene.
    # [feature] prop:State.dropped_caches
    dropped_caches: StringProperty(default="", options={"HIDDEN"})  # pyright: ignore

    def note_dropped_cache(self, uuid: str) -> None:
        """The fetched animation of the object *uuid* has been deleted."""
        dropped = self.dropped_caches.split()
        if uuid and self.fetched_frame and uuid not in dropped:
            self.dropped_caches = " ".join([*dropped, uuid])

    def _assigned_object_lost_its_cache(self) -> bool:
        dropped = set(self.dropped_caches.split())
        return bool(dropped) and any(
            assigned.uuid in dropped
            for group in iterate_active_object_groups(self.id_data)
            for assigned in group.assigned_objects
        )

    def convert_fetched_frames_to_list(self) -> list[int]:
        """The fetched frames, as a list of integers."""
        if not self._fetched_record_is_current() or self._assigned_object_lost_its_cache():
            return []
        return [item.value for item in self.fetched_frame]

    def has_fetched_frame(self, frame: int) -> bool:
        """Check if a frame has been fetched."""
        return frame in self.convert_fetched_frames_to_list()

    def clear_fetched_frames(self):
        """Clear the list of fetched frames."""
        self.fetched_frame.clear()
        self.dropped_caches = ""

    def add_fetched_frame(self, frame: int):
        """Record *frame* as fetched from the project the connection names.

        A record of another project's frames is dropped first, so the record
        always names one project.
        """
        from ..core.client import communicator as com

        project = com.project_name or ""
        record = self.fetched_frame
        if self._assigned_object_lost_its_cache():
            self.clear_fetched_frames()
        if project and record and record[0].project != project:
            if record[0].project:
                record.clear()
            else:
                for item in record:
                    item.project = project
        if not self.has_fetched_frame(frame):
            item = record.add()
            item.value = frame
            item.project = project or (record[0].project if len(record) > 1 else "")

    # Saved-checkpoint frames offered in the Resume-From dialog, as Blender
    # frames. Populated on the operator's invoke from
    # ``com.saved_state_frames()`` and drawn through
    # ``SOLVER_UL_CheckpointFrames``.
    # [node] action.list_checkpoint_frames
    # [feature] prop:State.checkpoint_frames
    checkpoint_frames: CollectionProperty(type=CheckpointFrameItem)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.checkpoint_frames_index
    checkpoint_frames_index: IntProperty(
        name="Selected Checkpoint",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore

    def convert_checkpoint_frames_to_list(self) -> list[int]:
        """Convert the checkpoint frames collection to a list of integers."""
        return [item.frame for item in self.checkpoint_frames]

    # Group management
    # [node] none: which group the panel shows
    # [feature] prop:State.current_group_uuid
    current_group_uuid: StringProperty(
        name="Current Group UUID",
        default="",
        description="UUID of the currently selected group",
    )  # pyright: ignore
    # Snap to vertices properties
    # [node] merge.a
    # [feature] prop:State.snap_object_a
    snap_object_a: EnumProperty(
        name="Object A",
        **kept_by_name("snap_object_a", get_snap_objects),
        description="Object to move (will snap to Object B)",
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    # [node] merge.b
    # [feature] prop:State.snap_object_b
    snap_object_b: EnumProperty(
        name="Object B",
        **kept_by_name("snap_object_b", get_snap_objects),
        description="Target object (stays in place)",
        options={"SKIP_SAVE"},
    )  # pyright: ignore

    # Merge pairs (auto-populated by Snap A to B)
    # [node] merge
    # [feature] prop:State.merge_pairs
    merge_pairs: CollectionProperty(type=MergePairItem)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.merge_pairs_index
    merge_pairs_index: IntProperty(
        name="Selected Stitch Pair",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # What is picked in the running Tailor Mode (TailorSession.picks), kept in
    # the scene so that undo and redo step through the picks too.
    # [node] none: the picks of an interactive mode
    # [feature] prop:State.tailor_picks
    tailor_picks: StringProperty(default="", options={"HIDDEN"})  # pyright: ignore

    # [feature] prop:State.tacks
    tacks: CollectionProperty(type=TackItem)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.tacks_index
    tacks_index: IntProperty(
        name="Selected Tack",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # Global (not per-pair) toggle: when on, fetched frames show the
    # stitches closed (client._apply_post_snap_closure) so seams read as
    # joined; when off, the raw simulated soft-stitch gap is shown.
    # [node] scene_settings.post_snap_exactly
    # [feature] prop:State.post_snap_exactly
    post_snap_exactly: BoolProperty(
        name="Post Snap Exactly",
        default=True,
        description=(
            "On fetch, show stitched parts joined. In a snapped pair, every "
            "stitched vertex moves exactly onto its target. In a sewn seam, "
            "both edges meet halfway; a seam still open, or a piece sewn onto "
            "the middle of another, stays as simulated. Turn off to keep the "
            "raw simulated gap"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] fold_lines.angle
    # [feature] prop:State.fold_line_angle
    fold_line_angle: FloatProperty(
        name="Angle",
        subtype="ANGLE",
        default=math.radians(170.0),
        min=-math.pi,
        max=math.pi,
        step=500,
        precision=1,
        description=(
            "The angle the selected edges will rest at. 0 is no fold, 180 lays "
            "the cloth on itself. Positive folds toward the front, where the "
            "face normals point"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # The look the next finished view starts with, when there is none (mesh_ops/finished_ops.py).
    # [node] finished_view.smoothness
    # [feature] prop:State.finished_smoothness
    finished_smoothness: IntProperty(
        name="Smoothness",
        default=1,
        min=0,
        max=3,
        description=(
            "How often the finished view divides each face to smooth the cloth. "
            "The render divides once more. 0 shows the simulated faces"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] finished_view.thickness
    # [feature] prop:State.finished_thickness
    finished_thickness: FloatProperty(
        name="Thickness",
        default=0.002,
        min=0.0,
        soft_max=0.01,
        max=1000.0,
        step=0.01,
        precision=4,
        subtype="DISTANCE",
        description=(
            "How thick the finished view shows the cloth. It does not change "
            "the simulation. 0 shows a single surface"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] finished_view.seam_lines
    # [feature] prop:State.finished_seam_lines
    finished_seam_lines: BoolProperty(
        name="Seam Lines",
        default=False,
        description="Press the closed seams of the finished view into a shallow groove, as where two rolled edges meet",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] finished_view.handmade
    # [feature] prop:State.finished_handmade
    finished_handmade: FloatProperty(
        name="Handmade",
        default=0.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description=(
            "How much the stitches and round buttons look sewn by hand: uneven stitches, "
            "a row that wanders, buttons a little turned. 0 shows a machine's work"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] finished_view.stitch_dents
    # [feature] prop:State.finished_stitch_dents
    finished_stitch_dents: FloatProperty(
        name="Stitch Dents",
        default=1.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description=(
            "How deep rows of stitches draw the cloth in. "
            "It shows on materials with the node group Stitch Dents before their Normal"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] finished_view.wear
    # [feature] prop:State.finished_wear
    finished_wear: FloatProperty(
        name="Wear",
        default=0.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description=(
            "How worn the cloth looks. Ridges of creases, seams and edges pale, and valleys stay dark. "
            "It is measured on the fetched frames. Materials read it from the attribute ppf_wear"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] finished_view.fuzz
    # [feature] prop:State.finished_fuzz
    finished_fuzz: FloatProperty(
        name="Fuzz",
        default=0.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description="How much loose fiber stands off the cloth, as real curves. It shows in the render only",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] finished_view.lining
    # [feature] prop:State.finished_lining
    finished_lining: PointerProperty(
        name="Lining",
        type=bpy.types.Material,
        description="Material of the inside of the finished view. Empty shows the same cloth on both sides",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] finished_view.facing
    # [feature] prop:State.finished_facing
    finished_facing: StringProperty(
        name="Facing",
        default="",
        description="Vertex group of the pieces where the inside shows the outer cloth, as along a front edge, a vent or a hem",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] finished_view.edge
    # [feature] prop:State.finished_edge
    finished_edge: PointerProperty(
        name="Edge",
        type=bpy.types.Material,
        description="Material of the cut edges of the finished view, as painted leather has. Turned edges keep the cloth. Empty shows the cloth",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # Dynamic scene parameters
    # [node] dynamic_parameter
    # [feature] prop:State.dyn_params
    dyn_params: CollectionProperty(type=DynParamItem)  # pyright: ignore
    # [feature] prop:State.dyn_params_index
    dyn_params_index: IntProperty(default=-1, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_dyn_params
    show_dyn_params: BoolProperty(
        name="Dynamic Parameters",
        default=False,
        description="Toggle visibility of dynamic parameters",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # Invisible colliders
    # [node] wall, sphere
    # [feature] prop:State.invisible_colliders
    invisible_colliders: CollectionProperty(type=InvisibleColliderItem)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:State.invisible_colliders_index
    invisible_colliders_index: IntProperty(
        name="Selected Collider",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_invisible_colliders
    show_invisible_colliders: BoolProperty(
        name="Invisible Colliders",
        default=False,
        description="Toggle visibility of invisible colliders section",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] none: which box is open
    # [feature] prop:State.show_linear_system_solver
    show_linear_system_solver: BoolProperty(
        name="Linear System Solver",
        default=False,
        description="Toggle visibility of linear system solver settings",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # Mesh Repair > Intersection Correction. Settings of a tool, read when
    # its button is pressed; nothing here reaches the encoder.
    # [node] action.resolve_intersections
    # [feature] prop:State.intersection_fix_iterations
    intersection_fix_iterations: IntProperty(
        name="Max Iterations",
        default=50,
        min=1,
        soft_max=200,
        max=1000,
        description=(
            "How many passes to spend. Each pass finds the overlaps that are "
            "left and moves the objects once"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.resolve_intersections
    # [feature] prop:State.intersection_fix_clearance
    intersection_fix_clearance: FloatProperty(
        name="Clearance",
        default=1.0,
        min=0.1,
        max=MAX_INTERSECTION_CLEARANCE,
        description=(
            "How far apart to leave surfaces that overlap, beyond their "
            "contact offsets, in multiples of each object's contact gap. "
            "Surfaces closer than half of this count as overlapping. At most "
            "10"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.resolve_intersections
    # [feature] prop:State.intersection_fix_selected_only
    intersection_fix_selected_only: BoolProperty(
        name="Selected Only",
        default=False,
        description=(
            "Move only the selected objects. The others stay where they are "
            "and the selected ones move around them"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # Visualization master toggles
    # [node] visualization.hide_pins
    # [feature] prop:State.hide_pins
    hide_pins: BoolProperty(
        name="Hide all pins",
        default=False,
        description="Hide pin vertex overlays across all groups",
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] visualization.hide_arrows
    # [feature] prop:State.hide_arrows
    hide_arrows: BoolProperty(
        name="Hide all directional arrows",
        default=False,
        description="Hide gravity, wind, and per-object velocity direction arrows",
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] visualization.hide_overlay_colors
    # [feature] prop:State.hide_overlay_colors
    hide_overlay_colors: BoolProperty(
        name="Hide all overlaid colors",
        default=False,
        description="Suppress per-group object color tinting in the viewport",
        update=_on_hide_overlay_colors_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] visualization.hide_snaps
    # [feature] prop:State.hide_snaps
    hide_snaps: BoolProperty(
        name="Hide all snaps",
        default=False,
        description="Hide snap correspondence lines and merge-pair markers",
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] visualization.hide_pin_operations
    # [feature] prop:State.hide_pin_operations
    hide_pin_operations: BoolProperty(
        name="Hide all pin operations",
        default=False,
        description="Hide pin operation overlays (spin circles, move/scale trajectories, torque arcs)",
        update=_on_direction_preview_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] flow_view.show_grid
    # [feature] prop:State.fluid_grid_show
    fluid_grid_show: BoolProperty(
        name="Show Grid",
        default=False,
        description=(
            "Draw the cells the picked simulator would start with, for the objects where they are "
            "now. Needs no simulation. Slice Across and Slice Position move the cut"
        ),
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_fluid_grid_expert
    show_fluid_grid_expert: BoolProperty(
        name="Advanced",
        default=False,
        description="Show how the grid of the Fluid Simulator refines",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_fluid_pressure
    show_fluid_pressure: BoolProperty(
        name="Pressure Solver",
        default=False,
        description="Show how exactly the Fluid Simulator solves for the pressure of the air",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:State.show_fluid_work
    show_fluid_work: BoolProperty(
        name="Last Run",
        default=False,
        description="Show what the fetched frames of the Fluid Simulator took: iterations, residuals, cells, memory and time",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # Flow View: how the fetched frames of the Fluid Simulator are drawn.
    # None of it reaches the solver.
    # [node] flow_view.show
    # [feature] prop:State.flow_view_show
    flow_view_show: BoolProperty(
        name="Show Flow",
        default=True,
        description="Draw the moving air of the fetched frames in the viewport",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.kind
    # [feature] prop:State.flow_view_kind
    flow_view_kind: EnumProperty(
        name="Draw",
        items=[
            ("STREAMLINES", "Streamlines", "Lines the air follows, fading in from behind and colored by speed", "NONE", 1),
            ("ARROWS", "Arrows", "The air's direction and speed on a flat slice", "NONE", 2),
            ("SLICE", "Colors", "One quantity as colors on a flat slice", "NONE", 3),
            ("CELLS", "Cells", "The simulator's cells cut by a flat slice, colored by size", "NONE", 4),
            ("TRACERS", "Tracers", "Points that go with the air, with the way each came as a line, colored by speed", "NONE", 5),
        ],
        default="STREAMLINES",
        description="How the flow is drawn",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.quantity
    # [feature] prop:State.flow_view_quantity
    flow_view_quantity: EnumProperty(
        name="Color By",
        items=[
            ("SPEED", "Speed", "How fast the air moves", "NONE", 1),
            # 2 and 3 were smoke and heat (core.compat.scene_renames).
            ("PRESSURE", "Pressure", "Pressure above or below that of the air around", "NONE", 4),
            ("VORTICITY", "Vorticity", "How fast the air spins", "NONE", 5),
        ],
        default="SPEED",
        description="What the colors on the slice show",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.axis
    # [feature] prop:State.flow_view_axis
    flow_view_axis: EnumProperty(
        name="Slice Across",
        items=[
            ("X", "X", "The slice faces along X", "NONE", 1),
            ("Y", "Y", "The slice faces along Y", "NONE", 2),
            ("Z", "Z", "The slice faces along Z", "NONE", 3),
        ],
        default="Y",
        description="The axis the slice faces along",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.position
    # [feature] prop:State.flow_view_position
    flow_view_position: FloatProperty(
        name="Slice Position",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Where the slice cuts the simulated air, from one side (0) to the other (1)",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.density
    # [feature] prop:State.flow_view_density
    flow_view_density: FloatProperty(
        name="Density",
        default=1.0,
        min=0.1,
        max=5.0,
        description="How many lines or arrows are drawn. 2 draws about twice as many",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.opacity
    # [feature] prop:State.flow_view_opacity
    flow_view_opacity: FloatProperty(
        name="Opacity",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="How solid the colors on the slice are. Lower it to see the scene behind them",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.auto_range
    # [feature] prop:State.flow_view_auto_range
    flow_view_auto_range: BoolProperty(
        name="Automatic Range",
        default=True,
        description=(
            "Let the last color stand for the largest value of the fetched frames"
        ),
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.largest_value
    # [feature] prop:State.flow_view_top
    flow_view_top: FloatProperty(
        name="Largest Value",
        default=1.0,
        min=1e-6,
        soft_max=100.0,
        description=(
            "What the last color stands for: m/s for speed, Pa for pressure, 1/s for vorticity"
        ),
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.tracer_release
    # [feature] prop:State.flow_tracer_release
    flow_tracer_release: EnumProperty(
        name="Release From",
        items=[
            ("OBJECTS", "Around Objects", "All around the objects that move in the air, up to four cells from them", "NONE", 1),
            ("SLICE", "Slice", "The part of a flat slice around the objects", "NONE", 2),
            ("BOX", "Object's Box", "The box around an object, such as an empty or a flat plane", "NONE", 3),
        ],
        default="OBJECTS",
        description="Where the tracers start",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.tracer_object
    # [feature] prop:State.flow_tracer_object
    flow_tracer_object: StringProperty(
        name="Box Of",
        default="",
        description="The object whose box the tracers start in. It must stay where it is",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.tracer_steady
    # [feature] prop:State.flow_tracer_steady
    flow_tracer_steady: BoolProperty(
        name="Release Steadily",
        default=True,
        description="Release new tracers as others end. Off releases all of them at one frame",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.tracer_frame
    # [feature] prop:State.flow_tracer_frame
    flow_tracer_frame: IntProperty(
        name="Release Frame",
        default=1,
        description="The frame at which all tracers are released",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.tracer_count
    # [feature] prop:State.flow_tracer_count
    flow_tracer_count: IntProperty(
        name="Count",
        default=1000,
        min=1,
        max=5000,
        description="How many tracers each simulator has at a time. More take longer to follow",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.tracer_life
    # [feature] prop:State.flow_tracer_life
    flow_tracer_life: IntProperty(
        name="Life",
        default=60,
        min=1,
        soft_max=500,
        description="How many frames a tracer lives. It ends sooner where it leaves the simulated air",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] flow_view.tracer_trail
    # [feature] prop:State.flow_tracer_trail
    flow_tracer_trail: IntProperty(
        name="Trail",
        default=12,
        min=0,
        max=120,
        description="How many frames of its way each tracer leaves behind it as a line",
        update=_on_flow_view_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.get_object_statistics
    # [feature] prop:State.statistics_object_uuid
    statistics_object_uuid: StringProperty(
        name="Statistics Object",
        default="",
        description="UUID of the object selected in the Statistics panel",
        options={"HIDDEN"},
    )  # pyright: ignore
    # [feature] prop:State.overlay_version
    overlay_version: IntProperty(default=0, options={"HIDDEN"})  # pyright: ignore

    # Last session id used by this .blend.  Written by the facade whenever
    # the engine's session_id changes; compared on reconnect to decide
    # whether a running remote sim belongs to this project or should be
    # flagged as orphan / adoptable.
    # [node] none: a record of the last transfer
    # [feature] prop:State.last_session_id
    last_session_id: StringProperty(
        name="Last Session",
        default="",
        description="Session id stamped on artifacts produced by this project",
        options={"HIDDEN"},
    )  # pyright: ignore

    # Stored topology summary for validation across transfer/run/fetch.
    # [node] none: a record of the last transfer
    # [feature] prop:State.mesh_hash_json
    mesh_hash_json: StringProperty(
        name="Mesh Hash JSON",
        default="{}",
        description="JSON string storing mesh topology hash for validation",
    )  # pyright: ignore
    # Held from the geometry encode until the upload is accepted, so a
    # Transfer refused after that encode does not record its topology as
    # transferred and silence the stale-topology warning.
    # [node] none: a record of a transfer under way
    # [feature] prop:State.pending_mesh_hash_json
    pending_mesh_hash_json: StringProperty(
        name="Pending Mesh Hash JSON",
        default="",
        options={"HIDDEN"},
    )  # pyright: ignore
    # Each simulated object's world matrix (solver space, at the starting
    # frame) as the last accepted upload sent it, keyed by object UUID. The
    # solver returns world positions placed by THESE matrices, so a fetch
    # carries them along by however far each object has moved since: moving a
    # parent after a run then moves the fetched result with it (issue #167).
    # [node] none: a record of the last transfer
    # [feature] prop:State.transfer_world_json
    transfer_world_json: StringProperty(
        name="Transfer World Matrices JSON",
        default="{}",
        options={"HIDDEN"},
    )  # pyright: ignore
    # [node] none: a record of a transfer under way
    # [feature] prop:State.pending_transfer_world_json
    pending_transfer_world_json: StringProperty(
        name="Pending Transfer World Matrices JSON",
        default="",
        options={"HIDDEN"},
    )  # pyright: ignore

    # A short digest of what the artist can edit on each simulated object, as
    # the last accepted upload sent it (`core.edit_record`): the Run button
    # shows a sign once the scene differs.
    # [node] none: a record of the last transfer
    # [feature] prop:State.transfer_edits_json
    transfer_edits_json: StringProperty(
        name="Transfer Edits JSON",
        default="{}",
        options={"HIDDEN"},
    )  # pyright: ignore
    # [node] none: a record of a transfer under way
    # [feature] prop:State.pending_transfer_edits_json
    pending_transfer_edits_json: StringProperty(
        name="Pending Transfer Edits JSON",
        default="",
        options={"HIDDEN"},
    )  # pyright: ignore

    # Start From This Frame or Back to the First Start moved cloth that the
    # solver has at its old start. The topology is the same, so the summary
    # above does not tell. The next accepted upload clears it.
    # [node] none: a record of what the solver has not got yet
    # [feature] prop:State.start_not_sent
    start_not_sent: BoolProperty(
        name="Start Not Sent",
        default=False,
        options={"HIDDEN"},
    )  # pyright: ignore

    # The project and the hashes of the upload this file last sent, or last
    # found to be what it encodes. A server keeps one upload per project name,
    # so this tells a copy of the file's run from this file's.
    # [node] none: a record of what the solver was sent
    # [feature] prop:State.sent_upload_json
    sent_upload_json: StringProperty(
        name="Sent Upload JSON",
        default="",
        options={"HIDDEN"},
    )  # pyright: ignore

    def sent_upload(self) -> dict:
        """The record ``record_sent_upload`` keeps, or {}."""
        return stored_json_record(self.sent_upload_json, "sent_upload_json")

    def record_sent_upload(self, project: str, data: str, param: str):
        """Record that the server's upload of *project* is of this file.

        An empty hash stands for a payload the upload left as it was: the
        record keeps its own, and with no record of the project there is none
        to complete."""
        record = self.sent_upload()
        if record.get("project") != project:
            record = {}
        data = data or record.get("data", "")
        param = param or record.get("param", "")
        if not data or not param:
            return
        encoded = json.dumps({"project": project, "data": data, "param": param})
        if encoded != self.sent_upload_json:
            self.sent_upload_json = encoded

    def set_mesh_hash(self, hash_data: dict):
        """Store mesh hash data as JSON string."""
        self.mesh_hash_json = json.dumps(hash_data)

    def set_pending_mesh_hash(self, hash_data: dict):
        """Hold a topology summary until the upload it describes is accepted.

        The encoder computes it, but a Transfer can still be refused after the
        geometry encode: a parameter refusal, a failed connection. Recording it
        as transferred at compute time would suppress the stale-topology
        warning for a scene that never reached the wire.
        """
        self.pending_mesh_hash_json = json.dumps(hash_data)

    def set_pending_transfer_world(self, matrices: dict):
        """Hold each object's transferred world matrix until the upload lands.

        Held and promoted with the topology summary, for the same reason: a
        Transfer refused after the geometry encode never reached the solver.
        """
        self.pending_transfer_world_json = json.dumps(matrices)

    def set_pending_transfer_edits(self, digests: dict):
        """Hold the objects' edit digests until the upload lands, as above."""
        self.pending_transfer_edits_json = json.dumps(digests)

    def pending_transfer_stamp(self) -> tuple:
        """What the geometry encode holds for the upload being sent: the
        topology summary, the world matrices and the edit digests, as they are now. An upload
        keeps its own, so a later encode, made before the report of the
        upload arrives, cannot stamp the scene with its matrices."""
        return (self.pending_mesh_hash_json, self.pending_transfer_world_json,
                self.pending_transfer_edits_json)

    def commit_transfer(self, stamp: tuple):
        """Record the scene as transferred with *stamp* (``pending_transfer_stamp``):
        the topology summary, and the world matrices and edit digests the
        objects were sent with. A pending value a later encode replaced stays pending."""
        mesh_hash, world, edits = stamp
        if mesh_hash:
            self.mesh_hash_json = mesh_hash
            self.start_not_sent = False
            if self.pending_mesh_hash_json == mesh_hash:
                self.pending_mesh_hash_json = ""
        if world:
            self.transfer_world_json = world
            if self.pending_transfer_world_json == world:
                self.pending_transfer_world_json = ""
        if edits:
            self.transfer_edits_json = edits
            if self.pending_transfer_edits_json == edits:
                self.pending_transfer_edits_json = ""

    def get_transfer_edits(self) -> dict:
        """``{object uuid: [name, digest]}`` as the last accepted upload has
        them (``core.edit_record``). Empty for a scene transferred before this
        was recorded; a record that is not JSON raises ``ValueError``."""
        return stored_json_record(self.transfer_edits_json, "transfer_edits_json")

    def get_transfer_world(self) -> dict:
        """``{object uuid: 16 floats}``, each object's solver-space world
        matrix at the starting frame as the last accepted upload carried it.
        Empty for a scene transferred before this was recorded; a record that
        is present but is not JSON raises ``ValueError``."""
        return stored_json_record(self.transfer_world_json, "transfer_world_json")

    def get_mesh_hash(self) -> dict:
        """Retrieve mesh hash data from JSON string; a record that is present
        but is not JSON raises ``ValueError``."""
        return stored_json_record(self.mesh_hash_json, "mesh_hash_json")

    def validate_mesh_hash(self, context) -> str:
        """:meth:`validate_mesh_hash_steps` run to its end."""
        from ..core.encoder.steps import drain
        from ..core.utils import vertex_group_reads

        with vertex_group_reads():
            return drain(self.validate_mesh_hash_steps(context))

    def validate_mesh_hash_steps(self, context):
        """Compare the stored hash from the last transfer against a fresh
        snapshot of the current scene. Returns a user-facing warning
        message if the topology has diverged (vertex count / triangle
        count / pin membership changed) since transfer, or an empty
        string if the hash was never stored or matches."""
        if self.start_not_sent:
            return iface_("The cloth has a new start since the last Transfer. Transfer again")
        stored = self.get_mesh_hash()
        if not stored:
            return ""
        from ..core.encoder.mesh import mesh_hash_steps
        current = yield from mesh_hash_steps(context)
        if current == stored:
            return ""
        diverged = []
        for key in set(current) | set(stored):
            if current.get(key) != stored.get(key):
                diverged.append(key)
        return iface_(
            "Mesh topology changed since last transfer "
            "(groups differing: {groups}). Re-transfer to sync."
        ).format(groups=", ".join(diverged))


class SceneRoot(PropertyGroup):
    # [feature] prop:SceneRoot.state
    state: bpy.props.PointerProperty(type=State)  # pyright: ignore
    # [feature] prop:SceneRoot.ssh_state
    ssh_state: bpy.props.PointerProperty(type=SSHState)  # pyright: ignore


for _i in range(N_MAX_GROUPS):
    # [node] group
    # [feature] prop:SceneRoot.object_group_*
    SceneRoot.__annotations__[f"object_group_{_i}"] = bpy.props.PointerProperty(type=ObjectGroup)


classes = [
    FetchedFrameItem,
    CheckpointFrameItem,
    SaveCheckpointFrameItem,
    VelocityKeyframe,
    CollisionWindowEntry,
    StaticOpItem,
    AssignedObject,
    IntersectionAllowanceObject,
    ForceFieldGroupRef,
    ForceFieldTarget,
    FluidEmitterItem,
    FluidSimItem,
    PinOperation,
    PinVertexGroupItem,
    MaterialMapSample,
    MaterialMapItem,
    ObjectGroup,
    MergePairItem,
    TackItem,
    DynParamKeyframe,
    DynParamItem,
    InvisibleColliderKeyframe,
    InvisibleColliderItem,
    State,
    SSHState,
    SceneRoot,
]


# ── Records that undo must not rewind ───────────────────────────────
#
# These scene properties describe things outside the .blend: the animation
# caches on disk, and what the server holds. Undo and redo bring back neither,
# so a rewound record would claim frames the caches no longer hold (Fetch All
# skips them, Bake accepts them) or an upload the server never got last. Each
# is carried across the step unchanged.
_OUTSIDE_RECORDS = (
    "dropped_caches", "mesh_hash_json", "transfer_world_json", "transfer_edits_json",
    "sent_upload_json",
    "last_session_id",
)
_carried: dict[int, tuple] = {}


@bpy.app.handlers.persistent
def _carry_records(*_args):
    # What is in the middle of writing the data the step replaces ends first.
    # The records are carried whatever an interrupt raises: left empty, every
    # scene read as one the step brought back and lost its fetched frames.
    try:
        from .dynamics.bake_ops import interrupt_bake_for_undo
        interrupt_bake_for_undo()
        from .dynamics.pin_capture_ops import interrupt_pin_capture_for_undo
        from .dynamics.static_deform_ops import interrupt_capture_for_undo
        interrupt_capture_for_undo()
        interrupt_pin_capture_for_undo()
        # A Resolve run moves what the step replaces, and holds the scene's
        # other jobs off until it ends.
        from ..mesh_ops.intersection_ops import get_busy, request_abort
        if get_busy() is not None:
            request_abort()
    finally:
        _carry_scene_records()


def _carry_scene_records():
    _carried.clear()
    for scene in bpy.data.scenes:
        if has_addon_data(scene):
            state = get_addon_data(scene).state
            _carried[scene.session_uid] = (
                [(i.value, i.project, i.run, i.upload)
                 for i in state.fetched_frame],
                [getattr(state, name) for name in _OUTSIDE_RECORDS],
            )


@bpy.app.handlers.persistent
def _restore_records(*_args):
    for scene in bpy.data.scenes:
        if not has_addon_data(scene):
            continue
        state = get_addon_data(scene).state
        kept = _carried.get(scene.session_uid)
        if kept is None:
            # A scene the step brought back: nothing says its caches are
            # still there, so it records no fetched frame.
            state.clear_fetched_frames()
            continue
        frames, values = kept
        state.fetched_frame.clear()
        for value, project, run, upload in frames:
            item = state.fetched_frame.add()
            item.value, item.project, item.run = value, project, run
            item.upload = upload
        for name, value in zip(_OUTSIDE_RECORDS, values):
            setattr(state, name, value)
    _carried.clear()


def _undo_handlers():
    handlers = bpy.app.handlers
    return (
        (handlers.undo_pre, _carry_records), (handlers.redo_pre, _carry_records),
        (handlers.undo_post, _restore_records), (handlers.redo_post, _restore_records),
        (handlers.load_post, profile_selection.forget_selection_records),
        (handlers.undo_post, profile_selection.forget_selection_records),
        (handlers.redo_post, profile_selection.forget_selection_records),
    )


def register():
    from ..models.groups import _ADDON_NAMESPACE

    for cls in classes:
        bpy.utils.register_class(cls)
    setattr(bpy.types.Scene, _ADDON_NAMESPACE, bpy.props.PointerProperty(type=SceneRoot))
    for handlers, handler in _undo_handlers():
        # A reload leaves the previous module's copy behind.
        for old in [h for h in handlers if getattr(h, "__name__", "") == handler.__name__]:
            handlers.remove(old)
        handlers.append(handler)


def unregister():
    from ..models.groups import _ADDON_NAMESPACE

    for handlers, handler in _undo_handlers():
        if handler in handlers:
            handlers.remove(handler)
    delattr(bpy.types.Scene, _ADDON_NAMESPACE)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
