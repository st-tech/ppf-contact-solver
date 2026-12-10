# File: pc2.py
# License: GPL-3.0-or-later
#
# PC2 (PointCache2) file writer and Blender MESH_CACHE modifier management.
# Used to store per-frame vertex positions for simulation animation.

import contextlib
import os
import struct
import tempfile

import numpy

from . import cache_files

try:
    import bpy  # pyright: ignore
    from bpy.app.translations import pgettext_iface as iface_
except ImportError:
    bpy = None

PC2_HEADER = b"POINTCACHE2\0"
PC2_VERSION = 1
PC2_HEADER_SIZE = 32
FRAME_VERTEX_SIZE = 12  # 3 * sizeof(float32)
# Byte offsets into the PC2 header (see write_pc2): 12-byte magic +
# version(i) + n_verts(i) + start(f) + sampling(f) + n_frames(i).
PC2_NVERTS_OFFSET = 16
PC2_FRAMECOUNT_OFFSET = 28
MODIFIER_NAME = "ContactSolverCache"
# The geometry-nodes modifier Convert To Particle Mesh gives a SAND body.
PARTICLE_MESH_MODIFIER_NAME = "Particle Mesh"


def display_only_modifier_names(obj, object_type) -> set:
    """Names of the modifiers on *obj* that exist only to DRAW it.

    Every read of the pose a simulated object starts from hides these: the
    encoder's starting-frame evaluation and Capture Deformation both, so the
    two agree by construction. The ContactSolverCache replays a previous solve,
    a ROD's Wireframe turns an edge-only mesh into zero vertices (and a faced
    one into different vertices), and a SAND body's Particle Mesh turns it into
    a point cloud with no mesh vertices at all.
    """
    names = {MODIFIER_NAME}
    if object_type == "ROD":
        names.update(m.name for m in obj.modifiers if m.type == "WIREFRAME")
    elif object_type == "SAND":
        names.add(PARTICLE_MESH_MODIFIER_NAME)
    return names
# Cache namespace suffixes embedded in PC2 keys / on-disk filenames.
STATIC_DEFORM_SUFFIX = "_staticdeform"
PIN_DEFORM_SUFFIX = "__pindeform"

# Gap tracking: {obj_uuid: set of real (non-gap-filled) frame indices}
_real_frames: dict[str, set[int]] = {}


# ---------------------------------------------------------------------------
# PC2 file I/O
# ---------------------------------------------------------------------------


def write_pc2(filepath, frames, start=0.0, sampling=1.0):
    """Write a complete PC2 file from a list of per-frame vertex positions.

    Args:
        filepath: Output .pc2 file path.
        frames: List of numpy arrays, each shape (n_verts, 3).
        start: Start frame (float).
        sampling: Frame sampling rate (float).
    """
    n_frames = len(frames)
    n_verts = frames[0].shape[0]
    cache_files.release(filepath)
    with open(filepath, "wb") as f:
        _write_pc2_header(f, n_verts, start, sampling, n_frames)
        for positions in frames:
            f.write(numpy.asarray(positions, dtype="<f").tobytes())


def create_pc2_file(filepath, n_verts, start=0.0, sampling=1.0):
    """Create an empty PC2 file with header only (0 frames)."""
    cache_files.release(filepath)
    with open(filepath, "wb") as f:
        _write_pc2_header(f, n_verts, start, sampling, 0)


def _write_pc2_header(f, n_verts, start, sampling, n_frames):
    f.write(PC2_HEADER)
    f.write(struct.pack("<i", PC2_VERSION))
    f.write(struct.pack("<i", n_verts))
    f.write(struct.pack("<f", start))
    f.write(struct.pack("<f", sampling))
    f.write(struct.pack("<i", n_frames))


def append_pc2_frame(filepath, positions, n_verts):
    """Append a single frame to an existing PC2 file and update the header.

    Ordering is important: the frame data is written at EOF and handed to
    the operating system before the header's frame count is bumped. A
    reader on this machine (MESH_CACHE) then sees either the old count
    with the old data or the new count with the new data, never "new
    count, data missing": a flushed write is visible to every reader at
    once.

    The file stays open between frames (``cache_files``), and nothing here
    asks the disk to commit (no fsync). Neither changes what a reader
    sees. A sync only decides what survives the machine losing power, and
    a cache cut short that way is rebuilt by fetching again; it cost 6 ms
    per file on an artist's Windows machine, twice per object per frame.
    """
    f = cache_files.writer(filepath)
    f.seek(PC2_FRAMECOUNT_OFFSET)
    frame_tot = struct.unpack("<i", f.read(4))[0]
    # Data first: append to EOF and hand it to the operating system.
    f.seek(0, 2)
    f.write(numpy.asarray(positions, dtype="<f").tobytes())
    f.flush()
    # Header update publishes the new frame to readers.
    f.seek(PC2_FRAMECOUNT_OFFSET)
    f.write(struct.pack("<i", frame_tot + 1))
    f.flush()
    cache_files.wrote(filepath)


@contextlib.contextmanager
def _reading(filepath):
    """The file at ``filepath`` for reading: the handle a run holds open on
    it when there is one (``cache_files.held_on_main``), else a fresh one
    closed on exit."""
    f = cache_files.held_on_main(filepath)
    if f is not None:
        yield f
        return
    with open(filepath, "rb") as f:
        yield f


def _read_header_int(filepath, offset):
    with _reading(filepath) as f:
        f.seek(offset)
        return struct.unpack("<i", f.read(4))[0]


def read_pc2_frame_count(filepath):
    """Read the frame_tot from a PC2 file header."""
    return _read_header_int(filepath, PC2_FRAMECOUNT_OFFSET)


def read_pc2_n_verts(filepath):
    """Read the vertex count from a PC2 file header."""
    return _read_header_int(filepath, PC2_NVERTS_OFFSET)


def read_pc2_frame(filepath, frame_idx, n_verts):
    """Read a specific frame from a PC2 file."""
    if frame_idx < 0:
        raise ValueError(
            f"read_pc2_frame: negative frame index {frame_idx} for {filepath}"
        )
    offset = PC2_HEADER_SIZE + frame_idx * n_verts * FRAME_VERTEX_SIZE
    with _reading(filepath) as f:
        f.seek(offset)
        data = f.read(n_verts * FRAME_VERTEX_SIZE)
    return numpy.frombuffer(data, dtype="<f").reshape(n_verts, 3).copy()


def overwrite_pc2_frame(filepath, frame_idx, positions, n_verts):
    """Overwrite a specific frame in an existing PC2 file."""
    offset = PC2_HEADER_SIZE + frame_idx * n_verts * FRAME_VERTEX_SIZE
    f = cache_files.writer(filepath)
    f.seek(offset)
    f.write(numpy.asarray(positions, dtype="<f").tobytes())
    f.flush()
    cache_files.wrote(filepath)


def _load_pc2_array(filepath):
    """Read a whole PC2 file into an ``(n_frames, n_verts, 3)`` array.

    Returns ``None`` (and leaves no side effect) when the file is
    missing or carries an empty (0-frame / 0-vert) header. Reads the
    header and the float body from a single handle so the bulk payload
    streams without reopening the file. A Curve's file is loaded again
    after every frame a run writes to it, so the handle is the one the run
    holds open when there is one.
    """
    if not os.path.exists(filepath):
        return None
    with _reading(filepath) as f:
        f.seek(PC2_NVERTS_OFFSET)
        n_verts = struct.unpack("<i", f.read(4))[0]
        f.seek(PC2_FRAMECOUNT_OFFSET)
        n_frames = struct.unpack("<i", f.read(4))[0]
        if n_frames < 1 or n_verts < 1:
            return None
        data = numpy.frombuffer(f.read(), dtype="<f")
    return data.reshape(n_frames, n_verts, 3).copy()


def fill_gap_frames(filepath, from_frame_idx, to_frame_idx, n_verts, obj_key=None):
    """Fill gap frames by duplicating the nearest real frame across (from, to).

    If ``obj_key`` (a UUID string) is supplied and the object has any real
    frames tracked in ``_real_frames``, the largest real frame <=
    ``from_frame_idx`` is used as the source. This avoids cascading a
    previously-gap-filled pose into new gaps. When no real frame is available
    yet, the function falls back to reading ``from_frame_idx`` (old behavior)
    so the first-ever gap-fill still produces a plausible pose.

    Raises ``ValueError`` when ``from_frame_idx < 0``: there is no source
    frame to duplicate (a 0-frame header has no frame 0 either), so the
    caller must instead seed the leading gap from a known pose (rest /
    captured-deformation), as the file-create path does.
    """
    if from_frame_idx < 0:
        raise ValueError(
            f"fill_gap_frames: no source frame for from_frame_idx="
            f"{from_frame_idx} ({filepath})"
        )
    src_idx = from_frame_idx
    if obj_key is not None:
        reals = _real_frames.get(obj_key, set())
        candidates = [i for i in reals if i <= from_frame_idx]
        if candidates:
            src_idx = max(candidates)
    src_data = read_pc2_frame(filepath, src_idx, n_verts)
    src_bytes = numpy.asarray(src_data, dtype="<f").tobytes()
    f = cache_files.writer(filepath)
    # Append gap frames at end of file
    f.seek(0, 2)
    for _ in range(from_frame_idx + 1, to_frame_idx):
        f.write(src_bytes)
    f.flush()
    # Update frame_tot
    f.seek(PC2_FRAMECOUNT_OFFSET)
    old_tot = struct.unpack("<i", f.read(4))[0]
    new_tot = max(old_tot, to_frame_idx)
    f.seek(PC2_FRAMECOUNT_OFFSET)
    f.write(struct.pack("<i", new_tot))
    f.flush()
    cache_files.wrote(filepath)


# ---------------------------------------------------------------------------
# Gap tracking
# ---------------------------------------------------------------------------


def mark_real_frame(obj_key, frame_idx):
    """Record that a frame contains real (non-gap-filled) data."""
    _real_frames.setdefault(obj_key, set()).add(frame_idx)


def clear_gap_tracking(obj_key=None):
    """Clear gap tracking for one or all objects."""
    if obj_key is None:
        _real_frames.clear()
    else:
        _real_frames.pop(obj_key, None)


# ---------------------------------------------------------------------------
# File path helpers
# ---------------------------------------------------------------------------


def get_pc2_dir():
    """Get directory for PC2 cache files.

    When the .blend is saved, files are stored under a per-blend subfolder so
    multiple .blend files sharing the same directory don't collide:
        <blend_dir>/data/<blend_basename_noext>/<name>.pc2
    Before first save, a flat temp dir is used; migrate_pc2_on_save moves
    those files into the per-blend layout on save_post.
    """
    return pc2_dir_for(bpy.data.filepath if bpy else "")


def pc2_dir_for(blend_path: str) -> str:
    """The cache directory of the .blend at *blend_path* ("" for unsaved)."""
    if blend_path:
        basename = os.path.splitext(os.path.basename(blend_path))[0]
        return os.path.join(os.path.dirname(blend_path), "data", basename)
    return os.path.join(tempfile.gettempdir(), "data")


def get_pc2_path(key):
    """Get the PC2 file path for a given stable key string.

    The key is normally an object UUID (see ``object_pc2_key``). For
    legacy data that was written under the object's Blender name, the
    same sanitisation still produces the old filename so
    ``object_pc2_key`` can detect and migrate it.
    """
    safe = key.replace(" ", "_").replace("/", "_")
    return os.path.join(get_pc2_dir(), f"{safe}.pc2")


def object_pc2_key(obj) -> str:
    """Return the UUID-backed PC2 key for ``obj``.

    Ensures the object carries a UUID, and migrates a legacy
    ``<name>.pc2`` file in place so the UUID-keyed path is the only
    one on disk afterwards. Return value is safe to pass to
    ``get_pc2_path`` and to use as a ``_real_frames`` / ``_curve_cache``
    dict key.
    """
    from .uuid_registry import get_or_create_object_uuid
    uid = get_or_create_object_uuid(obj)
    if not uid:
        return ""  # a linked object or override: it owns no cache
    target = get_pc2_path(uid)
    if not os.path.exists(target):
        legacy = get_pc2_path(obj.name)
        if legacy != target and os.path.exists(legacy):
            try:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                cache_files.release(legacy)
                os.rename(legacy, target)
            except OSError:
                pass
    return uid


def object_pc2_key_readonly(obj) -> str:
    """Return the existing PC2 key for ``obj`` with no side effects.

    Unlike :func:`object_pc2_key`, this never assigns a UUID, never
    reassigns another object's UUID on duplicate detection, and never
    migrates a legacy ``<name>.pc2`` file. It returns the empty string
    when ``obj`` has no UUID yet. Use it from read-only contexts (draw,
    operator poll, frame_change handlers): any object that actually owns
    a cache was assigned a UUID by the write-context capture path or by
    load_post migration, so an empty key here is behaviorally "no cache".
    """
    from .uuid_registry import get_object_uuid
    return get_object_uuid(obj)


# ---------------------------------------------------------------------------
# MESH_CACHE modifier management
# ---------------------------------------------------------------------------


# Modifier types that change vertex count or topology. MESH_CACHE
# must come BEFORE any of these in the stack so its per-frame data
# matches the vertex count baked into the PC2 file. Deform-only
# modifiers (Armature, Lattice, Hook, Shape Keys, ...) preserve
# vertex count and can sit above MESH_CACHE; their output is then
# overridden by the PC2 data on display. Geometry Nodes can do
# anything topology-wise, so we treat them as generative.
_GENERATIVE_MODIFIER_TYPES = frozenset({
    "ARRAY", "BEVEL", "BOOLEAN", "BUILD", "DECIMATE", "EDGE_SPLIT",
    "MASK", "MIRROR", "MULTIRES", "REMESH", "SCREW", "SKIN",
    "SOLIDIFY", "SUBSURF", "TRIANGULATE", "WELD", "WIREFRAME",
    "VOLUME_TO_MESH", "MESH_TO_VOLUME",
    "EXPLODE", "PARTICLE_INSTANCE",
    "NODES",
})


def _stack_preserves_vertex_count(obj) -> bool:
    """True if *obj*'s evaluated mesh keeps the base vertex count.

    Used to disambiguate a Geometry Nodes modifier, which lives in both
    the deforming and the generative type sets. When the whole stack
    preserves the vertex count, no modifier changes topology, so any GN
    present only displaces existing vertices (deform-only) and the
    cache must sit AFTER it. When the count differs, something is
    generative and we keep the conservative before-the-boundary
    placement. Returns False if evaluation isn't available, which keeps
    the safe (treat GN as generative) behavior.
    """
    try:
        import bpy
        base = len(obj.data.vertices)
        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(deps)
        mesh = eval_obj.to_mesh()
        try:
            return len(mesh.vertices) == base
        finally:
            eval_obj.to_mesh_clear()
    except Exception:
        return False


def _cache_insertion_index(obj) -> int:
    """Index where ContactSolverCache should sit so it lands AFTER every
    position-preserving deformer and BEFORE the first topology-changing
    modifier. Computed over the stack with the cache excluded, so the
    returned value is the cache's desired final index and can be passed
    straight to ``obj.modifiers.move(current_idx, here)``.

    A NODES (Geometry Nodes) modifier is treated as a topology boundary
    only when it actually changes the vertex count; a deform-only GN
    (e.g. a Set Position wave) is treated as a deformer so PC2 wins on
    display instead of the GN re-deforming the cache output on top of
    itself.

    That vertex-count question costs a depsgraph ``to_mesh()``, so it is
    asked only once a NODES modifier is actually reached.
    :func:`cache_placement_is_stale` calls this on every frame-pump tick,
    and a stack carrying no Geometry Nodes has no use for the answer.
    """
    if obj.type == "CURVES":
        # Every modifier on a Hair Curves object is a Geometry Nodes group,
        # so the boundary is measured per modifier instead of read off types.
        from .hair_curves import cache_insertion_index
        return cache_insertion_index(obj)
    nodes_are_deformers = None
    pos = 0
    for m in obj.modifiers:
        if m.name == MODIFIER_NAME:
            continue
        is_boundary = m.type in _GENERATIVE_MODIFIER_TYPES
        if is_boundary and m.type == "NODES":
            if nodes_are_deformers is None:
                nodes_are_deformers = _stack_preserves_vertex_count(obj)
            is_boundary = not nodes_are_deformers
        if is_boundary:
            return pos
        pos += 1
    return pos


def modifiers_after_cache_boundary(obj) -> list:
    """The modifiers ContactSolverCache sits in front of when it is placed
    after the deformers: the first topology-changing modifier and every one
    after it, as :func:`_cache_insertion_index` finds them. The cache itself
    is not listed.

    On display these run on top of the solver output, while the cache
    replaces everything in front of it. So the pose the solver starts from is
    the stack evaluated WITHOUT them, which is how
    ``utils.eval_deform_local_positions`` reads a stack that changes the
    vertex count.
    """
    boundary = _cache_insertion_index(obj)
    after = []
    pos = 0
    for m in obj.modifiers:
        if m.name == MODIFIER_NAME:
            continue
        if pos >= boundary:
            after.append(m)
        pos += 1
    return after


def cache_placement_is_stale(obj, place_after_deformers) -> bool:
    """True when *obj* carries a ContactSolverCache sitting at an index
    other than the one *place_after_deformers* asks for.

    Placement is decided when the cache is BOUND, and a bind happens only
    on the first frame written to a PC2 that is not already on disk. A
    stack that gains a deformer after that (an Armature added, or an
    existing one un-muted, once a solve has run) keeps its cache above the
    deformer, and re-running does not correct it: the PC2 file is still
    there, so the frame write takes the append path and never rebinds.
    MESH_CACHE replays in OVERWRITE mode, so the deformer then re-applies
    its deformation on top of the solver output that already carries it,
    and every driven vertex moves twice. ``heal_mesh_caches_if_stale``
    tests this so the next frame-pump tick re-places the modifier.

    The verdict must match what :func:`setup_mesh_cache_modifier` would do
    with the same flag, across BOTH of its branches: index 0 when the
    caller wants the cache first, ``_cache_insertion_index`` otherwise.
    """
    if obj is None or getattr(obj, "type", None) != "MESH":
        return False
    mods = getattr(obj, "modifiers", None)
    if mods is None or len(mods) < 2:
        # A stack holding nothing but the cache has one arrangement, and
        # it is the one both branches ask for.
        return False
    idx = mods.find(MODIFIER_NAME)
    if idx < 0:
        return False
    target = _cache_insertion_index(obj) if place_after_deformers else 0
    return idx != target


def _cache_visibility_paths():
    """RNA data paths (object-relative) for the cache modifier's two
    visibility toggles. Both are keyed together so a render cannot disagree
    with the viewport about whether the solve has started."""
    return (
        f'modifiers["{MODIFIER_NAME}"].show_viewport',
        f'modifiers["{MODIFIER_NAME}"].show_render',
    )


def _iter_cache_visibility_fcurves(action):
    """Yield ``(container, fcurve)`` for every cache-visibility fcurve in
    *action*, across ALL slots of a Blender 5.x layered action (and the legacy
    flat layout).

    ``container`` is the ``fcurves`` collection the curve lives in, so a caller
    can remove it. The all-slots walk is load-bearing: when the object already
    owns an action (an armature-driven cloth, a shape-key-animated mesh), a
    fresh ``keyframe_insert`` on the modifier lands in the object's OWN slot,
    which is often not the first channelbag. ``utils._get_fcurves`` returns only
    the first non-empty channelbag, so reading through it silently misses these
    keys, and the reader concludes they are absent even though Blender is
    evaluating them. That false "missing" is what drove the heal pass to rewrite
    the keys on every tick.
    """
    paths = set(_cache_visibility_paths())
    if action is None:
        return
    if hasattr(action, "layers") and len(action.layers) > 0:
        for layer in action.layers:
            for strip in layer.strips:
                for slot in action.slots:
                    cb = strip.channelbag(slot)
                    if cb is None:
                        continue
                    for fc in list(cb.fcurves):
                        if fc.data_path in paths:
                            yield cb.fcurves, fc
    elif hasattr(action, "fcurves"):
        for fc in list(action.fcurves):
            if fc.data_path in paths:
                yield action.fcurves, fc


def remove_cache_visibility_keys(obj) -> int:
    """Drop the modifier-visibility fcurves this module writes. Returns the
    number removed."""
    ad = getattr(obj, "animation_data", None)
    action = getattr(ad, "action", None) if ad else None
    if action is None:
        return 0
    removed = 0
    for container, fc in _iter_cache_visibility_fcurves(action):
        try:
            container.remove(fc)
            removed += 1
        except Exception:
            pass
    return removed


def needs_cache_visibility_keys(obj, frame_start) -> bool:
    """True when *obj* is missing the visibility keys its Starting Frame needs.

    Lets the heal pass adopt a cache that was bound before this keying existed,
    without waiting for a re-fetch. Callers must gate on ``frame_start > 1``:
    at frame 1 there are no keys to look for, and this walks fcurves, which the
    heal timer cannot afford to do per object per tick on a large scene.
    """
    if frame_start <= 1:
        return False
    ad = getattr(obj, "animation_data", None)
    action = getattr(ad, "action", None) if ad else None
    if action is None:
        return True
    paths = set(_cache_visibility_paths())
    found = {fc.data_path for _, fc in _iter_cache_visibility_fcurves(action)}
    return found != paths


def sync_cache_visibility_keys(obj, frame_start) -> None:
    """Keep the cache modifier switched off until the solve's first frame.

    MESH_CACHE clamps a cache index below zero to row 0 and its OVERWRITE
    deform mode then stamps that row onto the mesh, so a modifier left enabled
    through the lead-in replaces whatever the artist animated there with the
    simulation's starting pose. That is not a cosmetic problem: the lead-in is
    the entire reason a solve would start late.

    Two CONSTANT keys (off at ``frame_start - 1``, on at ``frame_start``) hand
    the mesh back to its own deformers before the solve and to the cache from
    the solve onward. CONSTANT because this is a switch, not a blend: a default
    BEZIER handle would put fractional visibility on the frames in between.

    A solve that starts at frame 1 has no lead-in to protect, so the keys are
    removed and the modifier goes back to plain always-on. That also restores a
    scene whose Starting Frame was moved back to 1.
    """
    removed = remove_cache_visibility_keys(obj)
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is None:
        return
    if frame_start <= 1:
        # No lead-in. Leave the modifier visible; the removal above already
        # cleared any keys a higher Starting Frame had written.
        if removed:
            mod.show_viewport = True
            mod.show_render = True
        return

    for path, value_off, value_on in (
        (_cache_visibility_paths()[0], False, True),
        (_cache_visibility_paths()[1], False, True),
    ):
        attr = path.rsplit(".", 1)[1]
        setattr(mod, attr, value_off)
        obj.keyframe_insert(data_path=path, frame=frame_start - 1)
        setattr(mod, attr, value_on)
        obj.keyframe_insert(data_path=path, frame=frame_start)

    # Walk every slot, not just the first channelbag: when the object already
    # owns an action the freshly inserted keys land in its own slot, which
    # utils._get_fcurves would skip, leaving them BEZIER.
    action = obj.animation_data.action if obj.animation_data else None
    for _, fc in _iter_cache_visibility_fcurves(action):
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


# Credit: EntityinArray reported an Armature applied on top of the simulation
# result (GitHub issue #140).
def setup_mesh_cache_modifier(obj, pc2_path, frame_start=0.0,
                              place_after_deformers=False):
    """Add or update a MESH_CACHE modifier on *obj* pointing to *pc2_path*.

    Also stamps the current session id on the object as ``_solver_session``
    so reconcile-on-reconnect can tell whether the modifier's cached data
    was produced by the currently-connected run.

    ``place_after_deformers``: when True, position the new modifier so it
    sits AFTER all position-preserving deformers (Armature, Lattice,
    Hook, Shape Keys, ...) and BEFORE the first topology-changing
    modifier (Subsurf, Mirror, Solidify, ...). Used for STATIC colliders
    whose captured-deformation cache feeds into the simulator: the
    simulator-projected positions in PC2 must win over the deformers
    that produced the input, while the user's downstream visual
    decorators (Subsurf, etc.) keep applying on top. The default
    (False) puts the modifier first, which is the right semantics for
    dynamic objects (sim output is the base; decorators run after).
    """
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is None:
        mod = obj.modifiers.new(name=MODIFIER_NAME, type="MESH_CACHE")
    # Enforce placement for both freshly-created AND already-present
    # caches: a stale order saved by an older session (or a file made
    # before a deformer was added) is corrected on the next setup,
    # rather than leaving the cache wherever it happened to land.
    idx = obj.modifiers.find(MODIFIER_NAME)
    if place_after_deformers:
        target = _cache_insertion_index(obj)
        if target != idx:
            obj.modifiers.move(idx, target)
    else:
        if idx > 0:
            obj.modifiers.move(idx, 0)
    mod.cache_format = "PC2"
    mod.filepath = bpy.path.relpath(pc2_path) if bpy.data.filepath else pc2_path
    mod.interpolation = "LINEAR"
    mod.deform_mode = "OVERWRITE"
    mod.play_mode = "SCENE"
    mod.time_mode = "FRAME"
    mod.frame_start = frame_start
    mod.frame_scale = 1.0
    # Must follow the frame_start write: the keys are derived from it, and a
    # rebind after the Starting Frame moved has to re-place them.
    sync_cache_visibility_keys(obj, int(frame_start))
    mod.factor = 1.0
    mod.forward_axis = "POS_Y"
    mod.up_axis = "POS_Z"
    # Session stamp: record which connected run bound this cache so
    # a later reopen can detect stale bindings.
    try:
        from .facade import communicator as _com
        sid = _com.session_id or ""
        if sid:
            obj["_solver_session"] = sid
    except Exception:
        pass
    return mod


def remove_mesh_cache_modifier(obj):
    """Remove the MESH_CACHE modifier from *obj* if present."""
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is not None:
        obj.modifiers.remove(mod)


# Set on an object while its solver cache is hidden from a cache that was
# shown. It is saved in the same copy of the file as the hidden flag (an undo
# step), so one brought back later says the cache is to be shown again.
HIDDEN_CACHE_MARK = "_solver_cache_hidden_by_capture"


def suspend_mesh_cache_display(obj):
    """Disable the ContactSolverCache modifier's viewport evaluation and
    return its prior ``show_viewport`` flag (``None`` if absent).

    Capture Deformation records the pure deformer (Armature, Lattice,
    Mesh Deform, shape-key, ...) output by sampling
    ``obj.evaluated_get(depsgraph).to_mesh()``. The ContactSolverCache
    MESH_CACHE modifier runs with ``deform_mode='OVERWRITE'``, so while it
    is enabled the evaluated mesh is the solver's *previous* output, not
    the deformer result. Re-capturing after a run would then record stale
    (often gap-filled) solver positions and feed them back as the next
    input. Capture operators suspend it for the duration of the job and
    restore it via :func:`resume_mesh_cache_display`. The flag is the only
    state touched, and the modifier is addon-owned, so this stays within
    the addon's own state.
    """
    if obj is None:
        return None
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is None:
        return None
    prior = bool(mod.show_viewport)
    try:
        mod.show_viewport = False
        if prior:
            obj[HIDDEN_CACHE_MARK] = True
    except (AttributeError, RuntimeError):
        # Restricted context (e.g. a UI draw() handler): Blender forbids
        # writing to ID data. Callers that might run there gate the heavy
        # path off separately; returning None here means "nothing to
        # restore" so a stray call can't crash.
        return None
    return prior


def resume_mesh_cache_display(obj, prior):
    """Restore the ContactSolverCache ``show_viewport`` flag saved by
    :func:`suspend_mesh_cache_display`. No-op when *prior* is ``None``
    (modifier was absent) or the modifier has since been removed."""
    if prior is None or obj is None:
        return
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is not None:
        mod.show_viewport = bool(prior)
    # A cache that was already hidden stays so, and leaves the mark of
    # whoever hid it.
    if prior and HIDDEN_CACHE_MARK in obj:
        del obj[HIDDEN_CACHE_MARK]


def modifiers_above_cache(obj) -> list:
    """Names of modifiers sitting above ContactSolverCache in *obj*'s
    stack. This is exactly the set :func:`strip_modifiers_above_cache`
    would remove on bake finalize; the bake-confirm dialog renders
    this list so the user can see what they'd lose before clicking
    OK. Empty when the cache modifier is at index 0, absent, or
    *obj* is not a MESH (curves and other types are never struck).
    """
    if obj is None or getattr(obj, "type", None) != "MESH":
        return []
    names: list[str] = []
    for m in obj.modifiers:
        if m.name == MODIFIER_NAME:
            return names
        names.append(m.name)
    return []


def strip_modifiers_above_cache(obj):
    """Remove every modifier that sits above ContactSolverCache in the
    stack. Used by Bake operators on STATIC objects whose Case-3
    deformation feeders (Armature, Lattice, MeshDeform, Shape Keys
    via a Shape Keys modifier, ...) would otherwise re-deform the
    baked shape-key data once ContactSolverCache itself is removed.

    No-op when the cache modifier is absent (e.g. already removed)
    or sits at index 0 with nothing above it (dynamics, Case 1, and
    Case 2 stacks all land here, so the helper is safe to call
    unconditionally for any baked MESH).
    """
    for name in modifiers_above_cache(obj):
        mod = obj.modifiers.get(name)
        if mod is not None:
            obj.modifiers.remove(mod)


def has_mesh_cache(obj):
    """Check if *obj* has simulation animation (modifier, curve cache, or PC2 file).

    Reached from read-only contexts (panel draw, operator poll), so it
    uses the side-effect-free :func:`object_pc2_key_readonly`. An object
    that owns a cache always carries a UUID (assigned by the capture path
    or load_post migration), so an empty key means no cache.
    """
    if obj.modifiers.get(MODIFIER_NAME) is not None:
        return True
    key = object_pc2_key_readonly(obj)
    if not key:
        return False
    if obj.type in _HANDLER_PLAYED_TYPES and key in _curve_cache:
        return True
    # Also check for PC2 file on disk (survives addon reload)
    if os.path.exists(get_pc2_path(key)):
        return True
    return False


def assigned_uuids_in_active_groups(scene) -> "set[str]":
    """UUIDs of every object assigned to an ACTIVE object group.

    This is exactly the set ``core.animation.clear_animation_data`` walks,
    including entries whose ``included`` flag is off, which that function
    clears as well. Reads the stored UUID strings directly instead of
    resolving each entry to its object: ``resolve_assigned`` reconciles
    display names on a rename, which writes RNA, and the callers here run
    from ``poll()`` and panel draw where writes are not permitted.
    """
    from ..models.groups import iterate_active_object_groups

    return _assigned_uuids(scene, iterate_active_object_groups)


def assigned_uuids_in_any_group() -> "set[str]":
    """UUIDs assigned to ANY object group of ANY scene, active or not.

    The complement of this set is what :func:`find_orphan_solver_caches`
    calls an orphan. Deactivating a group must not turn its objects into
    orphans: the user is holding a second setup aside, not abandoning it. A
    setup held by another scene of the file is the same case.
    """
    from ..models.groups import iterate_object_groups

    uids: set[str] = set()
    for scene in bpy.data.scenes:
        uids |= _assigned_uuids(scene, iterate_object_groups)
    return uids


def _assigned_uuids(scene, iterate_groups) -> "set[str]":
    uids: set[str] = set()
    if scene is None:
        return uids
    for group in iterate_groups(scene):
        for assigned in group.assigned_objects:
            uid = getattr(assigned, "uuid", "")
            if uid:
                uids.add(str(uid))
    return uids


def find_orphan_solver_caches() -> list:
    """Objects carrying a ``ContactSolverCache`` that no group of any scene
    claims.

    Duplicating a simulated object copies the modifier, and the depsgraph
    handler strips the copy's inherited UUID, so the copy ends up owning a
    cache while belonging to no group at all. Every gate in the addon
    ignores it, by design (see :func:`scene_has_solver_cache`): it must
    never disable Run, and Clear Local Animation must not reach across
    into it. But ignoring it silently leaves an addon-created modifier in
    the user's scene, usually with a filepath that resolves to nothing,
    which Blender itself reports as a modifier error. The panel names what
    this finds and offers to remove it, so the state is visible and
    fixable rather than invisible and permanent.

    Membership is tested against EVERY group of every scene, not the active
    ones, so neither a deactivated setup's caches nor another scene's are
    ever called orphans. An object with no
    UUID at all cannot be assigned to anything, so it is an orphan as soon
    as it carries the modifier.

    Read-only, and called from panel draw: no UUID is stamped, no file is
    touched, and the group set is built only once a modifier is found.
    """
    uids = None
    orphans = []
    for obj in bpy.data.objects:
        if obj.modifiers.get(MODIFIER_NAME) is None:
            continue
        if uids is None:
            uids = assigned_uuids_in_any_group()
        if object_pc2_key_readonly(obj) not in uids:
            orphans.append(obj)
    return orphans


def remove_orphan_solver_cache(obj) -> bool:
    """Strip an orphaned ``ContactSolverCache`` from *obj*, keeping its PC2.

    Returns True when a modifier was actually removed. The visibility
    keyframes go first, as in :func:`cleanup_mesh_cache`, since they name
    the modifier by data path and would linger as broken channels.

    **No PC2 file is deleted, and that is the difference from
    ``cleanup_mesh_cache``.** An orphan is normally a copy of a simulated
    object, so its modifier points at the ORIGINAL's cache: deleting that
    file would take the original's animation with it. An orphan that
    happens to own an unreferenced PC2 leaves it behind on disk instead,
    which costs a file and destroys nothing.
    """
    if obj is None or obj.modifiers.get(MODIFIER_NAME) is None:
        return False
    remove_cache_visibility_keys(obj)
    if obj.type == "CURVES":
        # The copy inherited the playback attribute along with the modifier.
        from .hair_curves import clear_playback
        clear_playback(obj)
        return True
    remove_mesh_cache_modifier(obj)
    return True


# Credit: kivig2 reported a leftover cache modifier silently disabling Run
# (GitHub issue #143).
def scene_has_solver_cache(scene=None) -> bool:
    """Stateless: True when a solver-managed object carries animation.

    Solver-managed means the set Clear Local Animation actually clears:
    objects assigned to an ACTIVE object group. The scope is the whole
    point. A ``ContactSolverCache`` MESH_CACHE modifier can outlive its
    group membership, because duplicating a simulated object copies the
    modifier onto a copy whose inherited UUID the depsgraph handler then
    strips, leaving the copy in no group at all. Counting that copy would
    report animation that Clear Local Animation cannot reach, and since
    ``SOLVER_OT_Run.poll`` is disabled while this returns True, Run would
    stay greyed out with nothing the user can press to re-enable it.
    Objects in inactive groups are skipped for the same reason: a parallel
    setup the user is not simulating right now must not block this one.

    Curves keep their cache in the in-memory ``_curve_cache`` instead of a
    modifier, keyed by the same UUID, so both paths take the same scope.

    Panel ``poll()`` methods call this on every UI redraw, so the modifier
    scan stays a C-level collection lookup per object and the assigned-UUID
    set is built lazily, only once a candidate modifier is actually found.
    It recomputes every call, so it never goes stale the way a memoized
    result can.
    """
    if scene is None:
        scene = bpy.context.scene
    uids = None
    for obj in bpy.data.objects:
        if obj.modifiers.get(MODIFIER_NAME) is None:
            continue
        if uids is None:
            uids = assigned_uuids_in_active_groups(scene)
            if not uids:
                return False
        if object_pc2_key_readonly(obj) in uids:
            return True
    if not _curve_cache:
        return False
    if uids is None:
        uids = assigned_uuids_in_active_groups(scene)
    return any(key in uids for key in _curve_cache)


def scene_has_static_deform_cache() -> bool:
    """Fast, stateless: True when any STATIC-deform cache exists (captured in
    memory, or a PC2 on disk after a fresh reload).

    Used by the "Clear All Deformations" poll on every redraw. The in-memory
    dict is an O(1) check; the on-disk fallback is a single directory scan for
    ``*_staticdeform.pc2`` -- both avoid the per-object UUID resolve + per-
    object ``os.path.exists`` that made the old scan ~10ms on large scenes.
    """
    if _static_deform_cache:
        return True
    suffix = STATIC_DEFORM_SUFFIX + ".pc2"
    try:
        with os.scandir(get_pc2_dir()) as it:
            for entry in it:
                if entry.name.endswith(suffix):
                    return True
    except FileNotFoundError:
        # No pc2 dir yet (nothing ever written) -> no cache.
        pass
    except OSError as exc:
        # A poll cannot raise: the cause goes to the console, once.
        from ..models.console import console
        console.write_once(f"cannot list the deformation cache directory: {exc}")
    return False


def remove_pc2_file(key):
    """Delete the PC2 file for the given UUID key if it exists."""
    path = get_pc2_path(key)
    if os.path.exists(path):
        cache_files.release(path)
        os.remove(path)
    clear_gap_tracking(key)


def cleanup_mesh_cache(obj, *, keep_baked_pose: bool = False,
                       strip_above: bool = False):
    """Remove modifier/cache and delete PC2 file for *obj*.

    The file is deleted first: that is the step the file system can refuse
    (a read-only folder, a file another program holds), and the ``OSError``
    then leaves *obj* as it was, still playing its solve. ``strip_above``
    also removes the modifiers above the cache, as a bake of a mesh does.

    For curves, restores rest-pose CVs (frame 0 from PC2) before deleting,
    since the handler modifies curve data directly. Pass
    ``keep_baked_pose=True`` when the caller has already written baked
    fcurves/positions and wants neither the rest-pose restore nor the
    bezier handle_type restore (AUTO handles would silently overwrite
    the baked handle positions).
    """
    key = object_pc2_key(obj)
    had_cache = os.path.exists(get_pc2_path(key))
    remove_pc2_file(key)
    if had_cache:
        _note_dropped_cache(key)
    if strip_above:
        strip_modifiers_above_cache(obj)
    # Before the modifier goes: these keys name it by data path, so they would
    # otherwise linger as broken channels on the object.
    remove_cache_visibility_keys(obj)
    remove_mesh_cache_modifier(obj)
    if CACHE_FOLDER_KEY in obj:
        del obj[CACHE_FOLDER_KEY]
    if obj.type == "CURVE":
        if not keep_baked_pose:
            cache = _curve_cache.get(key)
            if cache is not None and len(cache) > 0:
                _apply_curve_cvs(obj, 0)
            snapshot = _saved_handle_types.pop(key, None)
            _handles_freed.discard(key)
            if snapshot is not None:
                for spline, per_spline in zip(obj.data.splines, snapshot):
                    if spline.type != "BEZIER":
                        continue
                    for bp, (left, right) in zip(spline.bezier_points, per_spline):
                        bp.handle_left_type = left
                        bp.handle_right_type = right
        else:
            _saved_handle_types.pop(key, None)
            _handles_freed.discard(key)
        unload_curve_cache(key)
    elif obj.type == "CURVES":
        # The groom lives in ``position`` and a solve never wrote it, so
        # taking the playback away is all it takes to show the groom again.
        from .hair_curves import clear_playback
        clear_playback(obj)
        unload_curve_cache(key)


def _note_dropped_cache(uuid: str) -> None:
    """Tell every scene's record of fetched frames that *uuid*'s are gone."""
    from ..models.groups import get_addon_data, has_addon_data
    for scene in bpy.data.scenes:
        if has_addon_data(scene):
            get_addon_data(scene).state.note_dropped_cache(uuid)


# ---------------------------------------------------------------------------
# Curve CV and Hair Curves point playback via persistent handlers
# ---------------------------------------------------------------------------

# Object types Blender refuses a Mesh Cache modifier on. Their PC2 is loaded
# into ``_curve_cache`` and written to the object by the frame-change handler:
# a legacy Curve's control points directly, a Hair Curves object's playback
# attribute (``hair_curves.apply_frame``).
_HANDLER_PLAYED_TYPES = ("CURVE", "CURVES")

# In-memory cache keyed by object UUID: {uuid: numpy array shape (n_frames, n_cvs, 3)}
_curve_cache: dict[str, numpy.ndarray] = {}


def load_curve_cache(key):
    """Load a curve's PC2 file into the in-memory cache (keyed by UUID)."""
    global _curve_last_frame
    arr = _load_pc2_array(get_pc2_path(key))
    if arr is not None:
        _curve_cache[key] = arr
        # Invalidate the frame-dedup guard. A live append grows this
        # cache mid-tick; if an earlier per-frame scene.frame_set this
        # tick (STATIC per-frame matrices, client.apply_animation) already
        # ran the playback handler against the shorter cache, it stamped
        # _curve_last_frame and clamped the rod a frame back. Clearing the
        # guard lets the tick's final frame_set re-apply with the just-
        # loaded frame so rods stay in lockstep with the meshes' MESH_CACHE.
        _curve_last_frame = -1


class _Pc2Frames:
    """A PC2 file read one frame at a time, indexed like the array
    :func:`_load_pc2_array` returns.

    A Hair Curves solve is held this way. A groom of many strands times the
    frames of a shot is larger than is reasonable to keep in memory, and
    playback only ever needs the frame the timeline is on. The file is opened
    for each read and closed again, so nothing holds it while a fetch appends
    to it or a clear deletes it.
    """

    def __init__(self, filepath, n_frames, n_verts):
        self._filepath = filepath
        self.shape = (n_frames, n_verts, 3)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, frame_idx):
        return read_pc2_frame(self._filepath, int(frame_idx), self.shape[1])


def load_hair_cache(key):
    """Register a Hair Curves object's PC2 file for playback (keyed by UUID).

    Only the header is read; see :class:`_Pc2Frames`. Called again after
    every appended frame so the frame count stays current.
    """
    global _curve_last_frame
    path = get_pc2_path(key)
    if not os.path.exists(path):
        return
    n_frames = read_pc2_frame_count(path)
    n_verts = read_pc2_n_verts(path)
    if n_frames < 1 or n_verts < 1:
        return
    _curve_cache[key] = _Pc2Frames(path, n_frames, n_verts)
    # Same reason as in load_curve_cache: a frame applied earlier this tick
    # against the shorter file must not suppress the corrected re-apply.
    _curve_last_frame = -1


def unload_curve_cache(key=None):
    """Remove one or all curves from the in-memory cache."""
    global _curve_last_frame
    if key is None:
        _curve_cache.clear()
        _handles_freed.clear()
        # Reset the log-once dedup so "log once per message" resets
        # between playback sessions rather than per process.
        _curve_handler_error_reported.clear()
    else:
        _curve_cache.pop(key, None)
        _handles_freed.discard(key)
    _curve_last_frame = -1


def has_curve_cache(key):
    """Check if a curve UUID has cached animation data."""
    return key in _curve_cache


# Tracks objects whose handle types have been set to FREE and remembers
# the original (left_type, right_type) per spline→point so
# ``cleanup_mesh_cache`` can restore the user's intent when playback
# ends. Keyed by object UUID.
_handles_freed: set[str] = set()
_saved_handle_types: dict[str, list] = {}


def _apply_curve_cvs(obj, frame_idx, key=None):
    """Set curve CVs from cached data for the given frame index.

    When ``key`` is given (the playback handler already resolved it via
    the read-only accessor), reuse it. When ``None`` (the
    ``cleanup_mesh_cache`` operator path), fall back to the side-effecting
    :func:`object_pc2_key` so the legacy ``<name>.pc2`` migration still
    runs in that write-permitted context.

    A frame recorded with another point count is not written, by playback or
    by the rest-pose restore of a clear: the curve was edited since the solve,
    and the points it names are no longer these.
    """
    if key is None:
        key = object_pc2_key(obj)
    cache = _curve_cache.get(key)
    if cache is None:
        return
    n_frames = cache.shape[0]
    idx = max(0, min(frame_idx, n_frames - 1))
    cv_data = cache[idx]
    from .curve_rod import get_curve_cv_count
    count = get_curve_cv_count(obj)
    if len(cv_data) != count:
        _log_curve_handler_error(
            f"'{obj.name}' has {count} points but its solve was recorded "
            f"with {len(cv_data)}; clear the animation and run again"
        )
        return
    # Set handle types to FREE once (writing properties triggers updates)
    if key not in _handles_freed:
        snapshot = []
        for spline in obj.data.splines:
            per_spline = []
            if spline.type == "BEZIER":
                for bp in spline.bezier_points:
                    per_spline.append((bp.handle_left_type, bp.handle_right_type))
                    bp.handle_left_type = "FREE"
                    bp.handle_right_type = "FREE"
            snapshot.append(per_spline)
        _saved_handle_types[key] = snapshot
        _handles_freed.add(key)
    cv_i = 0
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            for bp in spline.bezier_points:
                bp.handle_left = cv_data[cv_i]
                cv_i += 1
                bp.co = cv_data[cv_i]
                cv_i += 1
                bp.handle_right = cv_data[cv_i]
                cv_i += 1
        else:
            for pt in spline.points:
                c = cv_data[cv_i]
                pt.co[0] = c[0]
                pt.co[1] = c[1]
                pt.co[2] = c[2]
                cv_i += 1


def _apply_hair_points(obj, frame_idx, key):
    """Play the cached frame *frame_idx* on a Hair Curves object.

    A frame recorded with another point count is not written: the groom was
    edited since the solve, and the points it names are no longer these.
    """
    cache = _curve_cache.get(key)
    if cache is None:
        return
    from .hair_curves import apply_frame
    idx = max(0, min(frame_idx, cache.shape[0] - 1))
    if not apply_frame(obj, cache[idx]):
        _log_curve_handler_error(
            f"'{obj.name}' has {len(obj.data.points)} points but its solve "
            f"was recorded with {cache.shape[1]}; clear the animation and "
            "run again"
        )


_curve_last_frame: int = -1


def _ensure_curve_caches():
    """Lazy-load curve caches from PC2 files on disk.

    Handles file reopen / addon reload: the PC2 files persist but the
    in-memory cache is lost.  Scans curve objects and loads any PC2
    files that aren't already cached.
    """
    # Read-only key: this runs from frame_change_post (through
    # ``_apply_curves_at_current_frame``), where stamping a UUID on a curve,
    # or migrating its file, wrote to the scene during playback. A curve
    # with no UUID owns no cache.
    for obj in bpy.data.objects:
        if obj.type not in _HANDLER_PLAYED_TYPES:
            continue
        key = object_pc2_key_readonly(obj)
        if not key or key in _curve_cache:
            continue
        if os.path.exists(get_pc2_path(key)):
            if obj.type == "CURVES":
                load_hair_cache(key)
            else:
                load_curve_cache(key)


def _apply_curves_at_current_frame():
    """Apply cached curve CVs for the current scene frame.

    Lazy-loads caches from PC2 files if needed (file reopen / addon reload).
    Tracks last-applied frame to avoid redundant work.
    """
    global _curve_last_frame
    try:
        if not _curve_cache:
            _ensure_curve_caches()
        if not _curve_cache:
            return
        current = bpy.context.scene.frame_current
        if current == _curve_last_frame:
            return
        _curve_last_frame = current
        # Rods play back through this handler rather than MESH_CACHE, so the
        # starting-frame offset the modifier applies for meshes has to be
        # subtracted by hand here. This is a frame_change_post handler, so it
        # can fire before the state is registered; the default keeps the
        # historical frame-1 mapping in that window.
        from .encoder import resolve_start_frame_or_default
        frame_idx = current - resolve_start_frame_or_default(bpy.context.scene)
        for obj in bpy.data.objects:
            if obj.type not in _HANDLER_PLAYED_TYPES:
                continue
            # Read-only key: this runs from frame_change_post, so it must
            # not stamp a UUID on an uncached curve or migrate any file.
            key = object_pc2_key_readonly(obj)
            if key and key in _curve_cache:
                if obj.type == "CURVES":
                    _apply_hair_points(obj, frame_idx, key)
                else:
                    _apply_curve_cvs(obj, frame_idx, key=key)
    except Exception as e:
        # frame_change handlers run VERY frequently — log once per
        # message rather than every tick, but don't silence entirely.
        _log_curve_handler_error(str(e))


_curve_handler_error_reported: set[str] = set()


def _log_curve_handler_error(msg: str) -> None:
    if msg in _curve_handler_error_reported:
        return
    _curve_handler_error_reported.add(msg)
    try:
        from ..models.console import console
        console.write(f"[curve playback] {msg}")
    except Exception:
        pass


def refresh_curves_at_current_frame():
    """Force curve CV playback to the current frame, bypassing the
    per-frame dedup guard.

    Called at the end of an apply tick (``client.apply_animation``): the
    frame_change handler may have already run earlier in the tick (e.g. a
    per-frame ``scene.frame_set`` for STATIC matrices) against a curve
    cache that was still a frame short, and its ``_curve_last_frame``
    guard would otherwise suppress the corrected re-apply when the tick's
    final ``frame_set`` lands on the same frame. This guarantees rods sit
    on the same frame as the meshes' MESH_CACHE.
    """
    global _curve_last_frame
    _curve_last_frame = -1
    _apply_curves_at_current_frame()


@bpy.app.handlers.persistent
def curve_frame_change_handler(*_args):
    """``frame_change_post`` handler for curve CV playback."""
    _apply_curves_at_current_frame()


@bpy.app.handlers.persistent
def curve_cache_load_handler(*_args):
    """``load_post`` handler: let go of the curve caches of the file that was
    open, and of the handle types saved for its curves.

    The caches are keyed by object UUID, and the playback handler loads them
    from disk only while it holds none (:func:`_ensure_curve_caches`). Caches
    left over from the previous file therefore kept every Curve and Hair
    Curves object of the file opened next from loading its own solve: they
    stayed at rest through playback. Dropped here, a file opened later in a
    session plays back as it does when it is the first one opened.
    """
    unload_curve_cache()
    _saved_handle_types.clear()


@bpy.app.handlers.persistent
def capture_cache_load_handler(*_args):
    """``load_pre`` handler: let go of the captured-deformation caches and
    the real-frame marks of the file that was open.

    All three are keyed by object UUID, and a copy of a .blend (Save As, a
    duplicated file) keeps the UUIDs while its caches live in its own
    directory. Kept across the load, they handed the file opened next the
    previous file's captures, through ``has_static_deform_animation``,
    ``has_pin_anim_pc2`` and the lazy getters, which reach the disk only on a
    miss; and its next fetch gap-filled from a frame the previous file's run
    had marked. Load_pre rather than load_post, so every load_post handler
    already sees the opened file's caches alone.
    """
    unload_static_deform_cache()
    unload_pin_anim_cache()
    clear_gap_tracking()


def _ensure_named_handler(handlers, fn):
    """Append *fn* to *handlers* unless a function of its name is there.

    By __name__ rather than identity, so a reloaded module generation is
    not added next to the old function object from the previous one.
    """
    if not any(getattr(h, "__name__", "") == fn.__name__ for h in handlers):
        handlers.append(fn)


def _remove_named_handler(handlers, name):
    for h in list(handlers):
        if getattr(h, "__name__", "") == name:
            handlers.remove(h)


def ensure_curve_handler():
    """Register the frame_change_post handler for curve CV playback, the
    load_post handler that drops the curve caches of the file that was
    open, and the load_pre handler that drops its captured-deformation
    caches and real-frame marks."""
    _ensure_named_handler(
        bpy.app.handlers.frame_change_post, curve_frame_change_handler)
    _ensure_named_handler(
        bpy.app.handlers.load_post, curve_cache_load_handler)
    _ensure_named_handler(
        bpy.app.handlers.load_pre, capture_cache_load_handler)


def remove_curve_handler():
    """Unregister every handler named ``curve_frame_change_handler`` from
    ``frame_change_post``, every one named ``curve_cache_load_handler`` from
    ``load_post`` and every one named ``capture_cache_load_handler`` from
    ``load_pre``, regardless of module generation."""
    _remove_named_handler(
        bpy.app.handlers.frame_change_post, "curve_frame_change_handler")
    _remove_named_handler(
        bpy.app.handlers.load_post, "curve_cache_load_handler")
    _remove_named_handler(
        bpy.app.handlers.load_pre, "capture_cache_load_handler")
    # Runs on addon reload (see __init__.py), giving a clean per-reload
    # reset of the curve-handler log-once dedup.
    _curve_handler_error_reported.clear()



# ---------------------------------------------------------------------------
# Static-deform mesh cache (deforming STATIC collider input)
#
# A STATIC mesh whose modifier stack deforms vertices (Armature,
# MeshDeform, Lattice, shape keys, ...) carries a per-frame absolute
# vertex buffer captured from Blender's depsgraph. Cache layout matches
# the pin-input PC2 (PointCache2 binary, dict[key]->ndarray), but the
# data is solver-input only: the depsgraph already paints the deformed
# mesh in the viewport, so this namespace registers NO frame_change
# handler. Suffix ``_staticdeform`` keeps these keys isolated from
# pin-input PC2 (``_pininput``) so an object moving between groups
# can't inherit a stale animation from the wrong subsystem.
# ---------------------------------------------------------------------------

_static_deform_cache: dict[str, numpy.ndarray] = {}


def static_deform_pc2_key(obj) -> str:
    """Return the UUID-backed key for an object's static-deform PC2 file."""
    from .uuid_registry import get_or_create_object_uuid
    return get_or_create_object_uuid(obj) + STATIC_DEFORM_SUFFIX


def write_static_deform_pc2(obj, frames):
    """Write an object's static-deform cache to PC2 and stash it in memory.

    Args:
        obj: The mesh object.
        frames: ndarray ``(n_frames, n_verts, 3)`` of solver-world-space
            positions; index 0 maps to ``scene.frame_start``.
    """
    arr = numpy.ascontiguousarray(frames, dtype="<f")
    key = static_deform_pc2_key(obj)
    path = get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_pc2(path, [arr[i] for i in range(arr.shape[0])])
    _static_deform_cache[key] = arr.copy()


def load_static_deform_cache(key):
    """Load a static-deform PC2 file into the in-memory cache."""
    arr = _load_pc2_array(get_pc2_path(key))
    if arr is not None:
        _static_deform_cache[key] = arr


def unload_static_deform_cache(key=None):
    """Remove one or all objects from the static-deform cache."""
    if key is None:
        _static_deform_cache.clear()
    else:
        _static_deform_cache.pop(key, None)


def has_static_deform_animation(obj):
    """True if *obj* has a static-deform PC2 (in memory or on disk)."""
    if obj is None or getattr(obj, "type", None) != "MESH":
        return False
    key = static_deform_pc2_key(obj)
    if key in _static_deform_cache:
        return True
    return os.path.exists(get_pc2_path(key))


def get_static_deform_cache(obj):
    """Return the cached ``(n_frames, n_verts, 3)`` array for *obj*.

    Lazy-loads from the PC2 file on disk (file reopen / addon reload).
    Returns ``None`` when the object has no static-deform cache.
    """
    key = static_deform_pc2_key(obj)
    if key not in _static_deform_cache:
        load_static_deform_cache(key)
    return _static_deform_cache.get(key)


def _discard_file(path):
    """Delete the cache file at *path* if it exists, letting go of it first;
    a file that cannot be deleted is left."""
    if os.path.exists(path):
        try:
            cache_files.release(path)
            os.remove(path)
        except OSError:
            pass


def remove_static_deform_pc2(obj):
    """Delete an object's static-deform PC2 file and drop the cache entry."""
    key = static_deform_pc2_key(obj)
    _discard_file(get_pc2_path(key))
    unload_static_deform_cache(key)


def _clear_all_by_suffix(file_suffix):
    """Delete every PC2 file in ``get_pc2_dir`` whose name ends with
    *file_suffix*. Walks the directory rather than live objects so caches
    whose owning object was already removed from the scene are still
    deleted (no orphan files left behind)."""
    pc2_dir = get_pc2_dir()
    if not os.path.isdir(pc2_dir):
        return
    for fname in os.listdir(pc2_dir):
        if fname.endswith(file_suffix):
            try:
                cache_files.release(os.path.join(pc2_dir, fname))
                os.remove(os.path.join(pc2_dir, fname))
            except OSError:
                pass


def clear_all_static_deform_animation():
    """Delete every static-deform PC2 file and clear the in-memory cache."""
    _clear_all_by_suffix(STATIC_DEFORM_SUFFIX + ".pc2")
    unload_static_deform_cache()


def count_deform_cache_files() -> int:
    """Number of captured-deformation PC2 files in the cache directory.

    Counts both suffixes, which is exactly the population
    ``scene_has_static_deform_cache`` gates the Clear All button on. Used to
    report what an orphan sweep actually removed.
    """
    pc2_dir = get_pc2_dir()
    if not os.path.isdir(pc2_dir):
        return 0
    suffixes = (STATIC_DEFORM_SUFFIX + ".pc2", PIN_DEFORM_SUFFIX + ".pc2")
    return sum(1 for f in os.listdir(pc2_dir) if f.endswith(suffixes))


def clear_orphan_deform_caches() -> int:
    """Delete captured-deformation caches left behind in the cache directory.

    A cache file outlives the object that owned it: delete the collider, or
    take it out of its group, and the PC2 stays on disk. Nothing can reach it
    again, but ``scene_has_static_deform_cache`` (which the Clear All button
    polls on) scans the DIRECTORY, so those files kept the button enabled
    while the operator, which walks the active groups, cleared nothing and
    reported "nothing". Sweeping them is what makes the button's enabled state
    and its effect agree.

    Returns the number of files removed.
    """
    n = count_deform_cache_files()
    if n:
        clear_all_static_deform_animation()
        clear_all_pin_anim_animation()
    return n


# ---------------------------------------------------------------------------
# Pin-deform animation cache (Capture Deformation on SHELL/SOLID/ROD pins)
#
# A pin whose vertices move because of a deformer on the cloth mesh
# (Armature, Lattice, MeshDeform, Hook, shape keys, drivers, ...)
# carries a per-frame absolute vertex buffer captured from the
# depsgraph. The encoder reads this in preference to the manual
# vertex-co fcurves the Make Keyframe button writes (implicit
# PC2-wins). Suffix ``_pindeform`` keeps these keys isolated from
# the STATIC ``_staticdeform`` namespace.
#
# Keyed per (object, vertex-group) so two pins on the same mesh
# capture independently. The cache stores ONLY the pin's vertices,
# in the same order as ``_get_pin_indices`` returns at capture
# time, in solver world space (z2y @ matrix_world @ co_local). The
# decoder consumes consecutive frames as MoveBy deltas; absolute
# space cancels out, but world space matches what the cloth mesh's
# initial-upload coords use, so frame-0 alignment is exact.
# ---------------------------------------------------------------------------

_pin_anim_cache: dict[str, numpy.ndarray] = {}


def _safe_vg_for_key(vg_name: str) -> str:
    """Make a vertex-group name filesystem-safe for use in a PC2 key.

    Mirrors the substitution ``get_pc2_path`` applies to keys before
    they hit disk. Applied here so the lookup key in
    ``_pin_anim_cache`` matches the eventual filename one-to-one,
    which makes the load_post reconciler's "is this cache present?"
    check identical to ``os.path.exists`` on the same key.
    """
    return vg_name.replace(" ", "_").replace("/", "_")


def pin_anim_pc2_key(obj, vg_name: str) -> str:
    """Return the UUID-backed key for a pin's depsgraph-captured cache."""
    from .uuid_registry import get_or_create_object_uuid
    return (f"{get_or_create_object_uuid(obj)}__"
            f"{_safe_vg_for_key(vg_name)}{PIN_DEFORM_SUFFIX}")


def pin_anim_key_clash(obj, vg_name: str, renaming: str = "") -> str:
    """Name of another pin on *obj* whose capture would share *vg_name*'s file,
    or "". *renaming* is the pin that is about to take the name."""
    from ..models.groups import (
        decode_vertex_group_identifier,
        iterate_active_object_groups,
    )
    from .uuid_registry import get_or_create_object_uuid
    uid = get_or_create_object_uuid(obj)
    wanted = _safe_vg_for_key(vg_name)
    for scene in bpy.data.scenes:
        for group in iterate_active_object_groups(scene):
            for pin_item in group.pin_vertex_groups:
                if pin_item.object_uuid != uid:
                    continue
                _, name = decode_vertex_group_identifier(pin_item.name)
                if (name and name not in (vg_name, renaming)
                        and _safe_vg_for_key(name) == wanted):
                    return name
    return ""


def move_pin_anim_pc2(obj, old_vg: str, new_vg: str):
    """Carry a pin's captured cache to the name its vertex group now has.

    The file is keyed by the vertex-group name, so a rename that left it
    behind would encode the pin without its motion. A pin with nothing under
    the old name (never captured, or already moved by another group's entry
    of the same pin) is left alone.
    """
    old_key = pin_anim_pc2_key(obj, old_vg)
    new_key = pin_anim_pc2_key(obj, new_vg)
    old_path = get_pc2_path(old_key)
    if old_key == new_key or not os.path.exists(old_path):
        return
    new_path = get_pc2_path(new_key)
    cache_files.release(old_path)
    cache_files.release(new_path)
    os.replace(old_path, new_path)
    unload_pin_anim_cache(old_key)
    unload_pin_anim_cache(new_key)


def write_pin_anim_pc2(obj, vg_name: str, frames):
    """Write a pin's captured per-frame positions to PC2 and the in-memory cache.

    Args:
        obj: The mesh object the pin belongs to.
        vg_name: The vertex group name identifying the pin.
        frames: ndarray ``(n_frames, n_pin_verts, 3)`` of solver-world-space
            positions; index 0 maps to ``scene.frame_start``. Vertex
            order matches ``_get_pin_indices(obj, vg_name)`` at capture
            time.
    """
    arr = numpy.ascontiguousarray(frames, dtype="<f")
    key = pin_anim_pc2_key(obj, vg_name)
    path = get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_pc2(path, [arr[i] for i in range(arr.shape[0])])
    _pin_anim_cache[key] = arr.copy()


def load_pin_anim_cache(key):
    """Load a pin-deform PC2 file into the in-memory cache (no-op if missing)."""
    arr = _load_pc2_array(get_pc2_path(key))
    if arr is not None:
        _pin_anim_cache[key] = arr


def unload_pin_anim_cache(key=None):
    """Drop one or all pin-deform entries from the in-memory cache."""
    if key is None:
        _pin_anim_cache.clear()
    else:
        _pin_anim_cache.pop(key, None)


def has_pin_anim_pc2(obj, vg_name: str) -> bool:
    """True if a pin-deform PC2 exists (in memory or on disk)."""
    if obj is None or getattr(obj, "type", None) not in ("MESH", "CURVES"):
        return False
    key = pin_anim_pc2_key(obj, vg_name)
    if key in _pin_anim_cache:
        return True
    return os.path.exists(get_pc2_path(key))


def get_pin_anim_cache(obj, vg_name: str):
    """Return ``(n_frames, n_pin_verts, 3)`` for a pin, lazy-loading from disk."""
    key = pin_anim_pc2_key(obj, vg_name)
    if key not in _pin_anim_cache:
        load_pin_anim_cache(key)
    return _pin_anim_cache.get(key)


def remove_pin_anim_pc2(obj, vg_name: str):
    """Delete a pin's PC2 file and drop its in-memory cache entry."""
    key = pin_anim_pc2_key(obj, vg_name)
    _discard_file(get_pc2_path(key))
    unload_pin_anim_cache(key)


def clear_all_pin_anim_animation():
    """Delete every pin-deform PC2 file and clear the in-memory cache.

    Pin caches use a per-pin filename suffix, not a per-object key, so
    matching by suffix on disk catches every cache regardless of which
    pin authored it.
    """
    _clear_all_by_suffix(PIN_DEFORM_SUFFIX + ".pc2")
    unload_pin_anim_cache()


# ---------------------------------------------------------------------------
# Save-post migration (temp → data/)
# ---------------------------------------------------------------------------


@bpy.app.handlers.persistent
def migrate_pc2_on_save(*_args):
    """Move PC2 files from temp dir to 'data/' next to .blend after first save.

    Called from a ``bpy.app.handlers.save_post`` handler.
    """
    import shutil
    from .statistics_cache import migrate_statistics_on_save

    from .uuid_registry import get_object_uuid

    blend_path = bpy.data.filepath
    if not blend_path:
        return
    # The files are about to move.
    cache_files.release_all()
    migrate_statistics_on_save()
    target_dir = get_pc2_dir()
    tmp_dir = os.path.realpath(os.path.join(tempfile.gettempdir(), "data"))
    def migrate_pin_deform(obj):
        # Pin-deform PC2: per-pin caches share the object's UUID prefix and
        # end with ``__pindeform.pc2``. Migrate every match for this object.
        uid = get_object_uuid(obj)
        if not uid or not os.path.isdir(tmp_dir):
            return
        prefix = f"{uid}__"
        for fname in os.listdir(tmp_dir):
            if (not fname.startswith(prefix)
                    or not fname.endswith(PIN_DEFORM_SUFFIX + ".pc2")):
                continue
            pd_old = os.path.realpath(os.path.join(tmp_dir, fname))
            if not os.path.exists(pd_old):
                continue
            os.makedirs(target_dir, exist_ok=True)
            pd_new = os.path.join(target_dir, fname)
            if os.path.realpath(pd_new) != pd_old:
                shutil.move(pd_old, pd_new)
                load_pin_anim_cache(fname[:-len(".pc2")])

    for obj in bpy.data.objects:
        if obj.type == "CURVES":
            # A Hair Curves pin can carry a captured deformation, as a mesh
            # pin can. Its solve cache is handled with the curves below.
            migrate_pin_deform(obj)
        if obj.type == "MESH":
            # Static-deform PC2: temp -> data/ migration on first save.
            # Derive the on-disk filename through get_pc2_path so it can
            # never diverge from the name every reader/existence check uses.
            sd_key = static_deform_pc2_key(obj)
            sd_name = os.path.basename(get_pc2_path(sd_key))
            sd_old = os.path.realpath(os.path.join(tmp_dir, sd_name))
            if os.path.exists(sd_old):
                os.makedirs(target_dir, exist_ok=True)
                sd_new = os.path.join(target_dir, sd_name)
                if os.path.realpath(sd_new) != sd_old:
                    shutil.move(sd_old, sd_new)
                    load_static_deform_cache(sd_key)
            migrate_pin_deform(obj)
            mod = obj.modifiers.get(MODIFIER_NAME)
            if mod is None:
                continue
            abs_path = os.path.realpath(bpy.path.abspath(mod.filepath))
            if not abs_path.startswith(tmp_dir + os.sep) and abs_path != tmp_dir:
                continue
            if not os.path.exists(abs_path):
                continue
            os.makedirs(target_dir, exist_ok=True)
            filename = os.path.basename(abs_path)
            new_path = os.path.join(target_dir, filename)
            shutil.move(abs_path, new_path)
            mod.filepath = bpy.path.relpath(new_path)
        elif obj.type in _HANDLER_PLAYED_TYPES:
            key = object_pc2_key(obj)
            if key not in _curve_cache:
                continue
            # Derive the filename through get_pc2_path so the migrate
            # name can never diverge from what every reader computes.
            curve_name = os.path.basename(get_pc2_path(key))
            old_path = os.path.realpath(
                os.path.join(tmp_dir, curve_name)
            )
            if not os.path.exists(old_path):
                continue
            os.makedirs(target_dir, exist_ok=True)
            new_path = os.path.join(target_dir, curve_name)
            shutil.move(old_path, new_path)
            # Reload cache from new location
            if obj.type == "CURVES":
                load_hair_cache(key)
            else:
                load_curve_cache(key)


# ---------------------------------------------------------------------------
# Captured deformations follow the file (Save As, Save Copy)
#
# A capture is the artist's input to the next solve, read from the open file's
# own data folder, so a .blend written under another path takes its captures
# along. Solve output is not carried: the Solver panel offers to migrate it.
# ---------------------------------------------------------------------------

# Left in a data folder the captures were carried into. It says that folder's
# captures are the file's own, so Migrate PC2 Cache brings none from the old
# one (which would bring back a capture cleared since the Save As).
CAPTURES_CARRIED_FILENAME = "captures.carried"

# (blend path before the save, blend path being written), set by save_pre.
_capture_carry: list = []


def is_capture_cache_name(name: str) -> bool:
    """True for the file name of a captured deformation."""
    return name.endswith(
        (STATIC_DEFORM_SUFFIX + ".pc2", PIN_DEFORM_SUFFIX + ".pc2"))


def _same_path(a: str, b: str) -> bool:
    return (os.path.normcase(os.path.realpath(a))
            == os.path.normcase(os.path.realpath(b)))


@bpy.app.handlers.persistent
def note_save_target(filepath="", *_args):
    """``save_pre`` handler: remember where the file is and where it goes,
    and record on each curve the data folder its solve cache is in."""
    _capture_carry[:] = [(bpy.data.filepath, filepath)] if filepath else []
    if bpy.data.filepath:
        _record_cache_folders()


# A mesh names its cache file in its modifier, so a renamed .blend can say
# where the frames were left. A Curve has no modifier and a Hair Curves
# modifier holds no path; this property on the object is their record.
CACHE_FOLDER_KEY = "_solver_cache_folder"


def _record_cache_folders() -> None:
    from .uuid_registry import get_object_uuid

    folder = os.path.basename(get_pc2_dir())
    for obj in bpy.data.objects:
        if obj.type not in _HANDLER_PLAYED_TYPES or obj.library is not None:
            continue
        uid = get_object_uuid(obj)
        if uid and os.path.isfile(get_pc2_path(uid)):
            obj[CACHE_FOLDER_KEY] = folder


@bpy.app.handlers.persistent
def forget_save_target(*_args):
    """``save_post_fail`` handler."""
    _capture_carry.clear()


@bpy.app.handlers.persistent
def carry_captures_on_save(*_args):
    """``save_post`` handler: copy the captures to the written file's folder.

    A copy that fails raises, and the written file reports its captures
    missing at Transfer.
    """
    if not _capture_carry:
        return
    source_blend, target_blend = _capture_carry.pop()
    is_copy = (not bpy.data.filepath
               or not _same_path(bpy.data.filepath, target_blend))
    if not source_blend and not is_copy:
        return  # the first save: migrate_pc2_on_save moves the temp files
    source_dir = pc2_dir_for(source_blend)
    target_dir = pc2_dir_for(target_blend)
    if _same_path(source_dir, target_dir) or not os.path.isdir(source_dir):
        return
    _copy_captures(source_dir, target_dir, shared_source=not source_blend)


def _copy_captures(source_dir: str, target_dir: str, *, shared_source: bool):
    """Make *target_dir* hold this file's captures as *source_dir* does.

    A capture is named after its object's UUID. One in the target belonging to
    an object of this file that the source has none of is removed: it is what
    an earlier file of that name recorded, and this file would ship it.
    *shared_source* is the unsaved file's temp folder, which other sessions
    write to as well, so only this file's own objects are taken from it.
    """
    import shutil

    from .uuid_registry import get_object_uuid

    owners = {get_object_uuid(obj) for obj in bpy.data.objects} - {""}
    names = {
        name for name in os.listdir(source_dir)
        if is_capture_cache_name(name)
        and (not shared_source or name.split("_", 1)[0] in owners)
    }
    stale = [
        name for name in (
            os.listdir(target_dir) if os.path.isdir(target_dir) else ()
        )
        if is_capture_cache_name(name) and name not in names
        and name.split("_", 1)[0] in owners
    ]
    if not names and not stale:
        return  # no captures: nothing is made beside the written file
    os.makedirs(target_dir, exist_ok=True)
    for name in stale:
        path = os.path.join(target_dir, name)
        cache_files.release(path)
        os.remove(path)
    for name in names:
        path = os.path.join(target_dir, name)
        partial = path + ".part"
        try:
            shutil.copyfile(os.path.join(source_dir, name), partial)
            cache_files.release(path)
            os.replace(partial, path)
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    with open(os.path.join(target_dir, CAPTURES_CARRIED_FILENAME), "wb"):
        pass


# ---------------------------------------------------------------------------
# Render-animation warning (gentle, non-blocking)
#
# Blender doesn't pass an ``is_animation`` flag to render handlers, and
# ``wm.operators`` doesn't record RENDER_OT_render, so we detect
# animation renders by counting ``render_pre`` calls: a single-image
# render reaches frame 1 only; an animation reaches frame 2+.
# ---------------------------------------------------------------------------


_render_job: dict[str, object] = {"frame_count": 0, "warned": False}


@bpy.app.handlers.persistent
def reset_render_counter(_scene, *_args):
    """``render_init`` handler: reset per-job state."""
    _render_job["frame_count"] = 0
    _render_job["warned"] = False


@bpy.app.handlers.persistent
def warn_missing_frames_on_render(scene, *_args):
    """``render_pre`` handler: on the 2nd frame of a render job we know
    it's an animation. If remote frames are still unfetched, show a
    one-shot non-blocking popup."""
    try:
        _render_job["frame_count"] = int(_render_job["frame_count"]) + 1
        if _render_job["frame_count"] < 2 or _render_job["warned"]:
            return

        from .facade import communicator as com
        from .derived import is_server_busy_from_response as is_running
        from ..models.groups import get_addon_data

        response = com.info.response
        remote_frames = int(response.get("frame", 0)) if response else 0
        if remote_frames <= 0 or is_running(response):
            _render_job["warned"] = True
            return
        fetched = get_addon_data(scene).state.convert_fetched_frames_to_list()
        n_missing = remote_frames - len(fetched)
        _render_job["warned"] = True
        if n_missing <= 0:
            return

        msg = iface_(
            "{count} frames unfetched — rendered animation may be "
            "incomplete. Press \"Fetch All Animation\" first."
        ).format(count=n_missing)

        def _popup():
            def _draw(self, _ctx):
                self.layout.label(text=msg, icon="ERROR")
            bpy.context.window_manager.popup_menu(
                _draw, title="Unfetched Frames", icon="ERROR")
            return None
        bpy.app.timers.register(_popup, first_interval=0.0)
    except Exception:
        pass
