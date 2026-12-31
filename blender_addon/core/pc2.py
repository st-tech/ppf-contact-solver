# File: pc2.py
# License: GPL-3.0-or-later
#
# PC2 (PointCache2) file writer and Blender MESH_CACHE modifier management.
# Used to store per-frame vertex positions for simulation animation.

import contextlib
import functools
import os
import struct
import time
from typing import NamedTuple

import numpy

from . import cache_files
from .deferred import once
from .file_identity import is_within, same_file
from .replace_file import rename_without_replacing
from .unsaved_dir import unsaved_dir

try:
    import bpy  # pyright: ignore
    from ..i18n.text import iface_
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

# A captured deformation (a STATIC collider's or a pin's) is played by row:
# the encoder ships row k as the pose k frames after the solve's starting
# frame. So a capture is only right for the starting frame, the frame range
# and the object transform it was recorded against, and it says which, in a
# record written after its last frame. A PC2 reader takes the frames the
# header counts and never reaches the record. The header's own ``start``
# field carries the starting frame too, but cannot tell a capture from frame
# 0 from one an earlier version wrote, which put 0 there for every capture.
CAPTURE_RECORD_MAGIC = b"PPFCAPTURE\x00\x01"
_CAPTURE_RECORD = struct.Struct("<12sii16d")
# How a capture got its rows, which decides what it must still agree with.
CAPTURE_SAMPLED = 1   # Capture Deformation walked the timeline
CAPTURE_WRITTEN = 2   # rows given by a caller (set_pin_animation)


class CaptureRecord(NamedTuple):
    """What a captured deformation was recorded against.

    ``start``: the solve's starting frame, the Blender frame of row 0.
    ``kind``: ``CAPTURE_SAMPLED`` or ``CAPTURE_WRITTEN``.
    ``matrix``: the object's ``matrix_world`` (16 floats, row-major) the
    rows were placed with, at the starting frame for a sampled capture.
    """

    start: int
    kind: int
    matrix: tuple

    def pack(self) -> bytes:
        return _CAPTURE_RECORD.pack(
            CAPTURE_RECORD_MAGIC, int(self.start), int(self.kind),
            *(float(v) for v in self.matrix),
        )


def capture_record_for(obj_matrix_world, start: int, kind: int) -> CaptureRecord:
    """The record of a capture placed with *obj_matrix_world* from *start*."""
    flat = tuple(float(obj_matrix_world[r][c]) for r in range(4) for c in range(4))
    return CaptureRecord(int(start), int(kind), flat)


def written_capture_record(obj) -> CaptureRecord:
    """The record of rows a caller writes for *obj* now (``CAPTURE_WRITTEN``):
    row 0 is the pose at the starting frame in force, and the rows are placed
    with the transform *obj* has now."""
    from .encoder import resolve_start_frame
    from ..models.groups import get_addon_data

    start = resolve_start_frame(get_addon_data(bpy.context.scene).state)
    return capture_record_for(obj.matrix_world, start, CAPTURE_WRITTEN)


def read_capture_record(filepath):
    """The :class:`CaptureRecord` written after the frames of *filepath*.

    ``None`` for a file with nothing after its frames, which is a capture an
    earlier version wrote. Anything else after the frames raises
    ``ValueError``: it is not a record this version can read.
    """
    with _reading(filepath) as f:
        f.seek(PC2_NVERTS_OFFSET)
        n_verts = struct.unpack("<i", f.read(4))[0]
        f.seek(PC2_FRAMECOUNT_OFFSET)
        n_frames = struct.unpack("<i", f.read(4))[0]
        f.seek(PC2_HEADER_SIZE + n_frames * n_verts * FRAME_VERTEX_SIZE)
        tail = f.read()
    if not tail:
        return None
    if len(tail) != _CAPTURE_RECORD.size or not tail.startswith(CAPTURE_RECORD_MAGIC):
        raise ValueError(
            f"{filepath} holds {len(tail)} byte(s) after its frames that are "
            "not a capture record"
        )
    fields = _CAPTURE_RECORD.unpack(tail)
    return CaptureRecord(fields[1], fields[2], tuple(fields[3:]))


# The record of each loaded capture, by cache key: a CaptureRecord, None for
# a capture with no record, or the reason the record cannot be read. Filled
# with the in-memory frames and dropped with them.
_capture_records: dict = {}

# Gap tracking: {obj_uuid: set of real (non-gap-filled) frame indices}
_real_frames: dict[str, set[int]] = {}


# ---------------------------------------------------------------------------
# PC2 file I/O
# ---------------------------------------------------------------------------


def write_pc2(filepath, frames, start=0.0, sampling=1.0, record=None):
    """Write a complete PC2 file from a list of per-frame vertex positions.

    Args:
        filepath: Output .pc2 file path.
        frames: List of numpy arrays, each shape (n_verts, 3).
        start: Start frame (float).
        sampling: Frame sampling rate (float).
        record: A :class:`CaptureRecord` written after the frames, for a
            captured deformation.
    """
    n_frames = len(frames)
    n_verts = frames[0].shape[0]
    cache_files.release(filepath)
    # A file already there is written over in place: emptied first, ext4 puts
    # the whole new one on the disk before the close returns (0.9 s for a
    # capture of 240 MB, 0.05 s for the first one). It counts no frame until
    # every one is in, so a write that stops half way leaves no mixture.
    if not os.path.exists(filepath):
        create_pc2_file(filepath, n_verts, start, sampling)
    with open(filepath, "r+b") as f:
        _write_pc2_header(f, n_verts, start, sampling, 0)
        for positions in frames:
            f.write(numpy.ascontiguousarray(positions, dtype="<f").data)
        if record is not None:
            f.write(record.pack())
        f.truncate()
        f.seek(PC2_FRAMECOUNT_OFFSET)
        f.write(struct.pack("<i", n_frames))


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
    # Data first, handed to the operating system. It goes where the count says
    # the next frame is, not to the end of the file: a write that was cut
    # short (disk full, an exception between the data and the count) leaves
    # bytes past the last counted frame, and a retry of the same frame
    # appended after them, shifting every later frame.
    f.seek(PC2_HEADER_SIZE + frame_tot * n_verts * 12)
    f.write(numpy.asarray(positions, dtype="<f").tobytes())
    # Cut off what a cut-short write left past this frame. Only then:
    # truncating a file to the length it already has costs about a
    # millisecond per object per frame on ext4 and XFS.
    end = f.tell()
    if f.seek(0, os.SEEK_END) > end:
        f.truncate(end)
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


def _read_floats(f, shape):
    """The next ``prod(shape)`` little-endian floats of *f* as a writable array.

    Read straight into the array: ``frombuffer(f.read(n)).copy()`` held the
    bytes and the copy at once, twice the data at the peak (a whole captured
    animation of 500,000 vertices x 20 frames: 240 MB for 120 MB).
    """
    array = numpy.empty(shape, dtype="<f")
    wanted = array.nbytes
    if f.readinto(memoryview(array).cast("B")) != wanted:
        raise ValueError(f"cannot reshape a short read into {shape}")
    return array


def read_pc2_frame(filepath, frame_idx, n_verts):
    """Read a specific frame from a PC2 file."""
    if frame_idx < 0:
        raise ValueError(
            f"read_pc2_frame: negative frame index {frame_idx} for {filepath}"
        )
    offset = PC2_HEADER_SIZE + frame_idx * n_verts * FRAME_VERTEX_SIZE
    with _reading(filepath) as f:
        f.seek(offset)
        return _read_floats(f, (n_verts, 3))


def read_pc2_frame_if(filepath, frame_idx, n_verts):
    """Frame *frame_idx* of the PC2 file, or None when the file holds no such
    frame or another vertex count. Read through one handle: a drawn frame asks
    this of every object, and opening the files is what that costs."""
    with _reading(filepath) as f:
        f.seek(PC2_NVERTS_OFFSET)
        held = struct.unpack("<i", f.read(4))[0]
        f.seek(PC2_FRAMECOUNT_OFFSET)
        n_frames = struct.unpack("<i", f.read(4))[0]
        if held != n_verts or not 0 <= frame_idx < n_frames:
            return None
        f.seek(PC2_HEADER_SIZE + frame_idx * n_verts * FRAME_VERTEX_SIZE)
        return _read_floats(f, (n_verts, 3))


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
        # Exactly the frames the header counts: a captured deformation
        # carries its record after them (``read_capture_record``).
        return _read_floats(f, (n_frames, n_verts, 3))


def _load_capture_record(key, path) -> None:
    """Hold the record of the capture at *path* under *key*."""
    try:
        _capture_records[key] = read_capture_record(path)
    except (OSError, ValueError, struct.error) as exc:
        _capture_records[key] = str(exc)


def capture_record(key):
    """The record of the loaded capture under *key* (see ``_capture_records``)."""
    return _capture_records.get(key)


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
    f.seek(PC2_FRAMECOUNT_OFFSET)
    old_tot = struct.unpack("<i", f.read(4))[0]
    # Append the gap frames after the last counted frame, not after whatever
    # a cut-short write left at the end of the file.
    f.seek(PC2_HEADER_SIZE + old_tot * n_verts * 12)
    for _ in range(from_frame_idx + 1, to_frame_idx):
        f.write(src_bytes)
    if old_tot <= to_frame_idx:
        f.truncate()
    f.flush()
    # Update frame_tot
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
    Before first save, this process's temp folder is used (see unsaved_dir);
    migrate_pc2_on_save moves those files into the per-blend layout.
    """
    return pc2_dir_for(bpy.data.filepath if bpy else "")


def pc2_dir_for(blend_path: str) -> str:
    """The cache directory of the .blend at *blend_path* ("" for unsaved)."""
    if blend_path:
        basename = os.path.splitext(os.path.basename(blend_path))[0]
        return os.path.join(os.path.dirname(blend_path), "data", basename)
    return unsaved_dir()


def get_pc2_path(key):
    """Get the PC2 file path for a given stable key string.

    The key is normally an object UUID (see ``object_pc2_key``). For
    legacy data that was written under the object's Blender name, the
    same sanitisation still produces the old filename so
    ``object_pc2_key`` can detect and migrate it.
    """
    return os.path.join(get_pc2_dir(), cache_file_name(key))


def cache_file_name(key: str) -> str:
    """The name of the cache file of *key* in the cache folder."""
    safe = key.replace(" ", "_").replace("/", "_")
    return f"{safe}.pc2"


def cache_file_names() -> "set[str]":
    """The names of the files in the cache folder: whether each of many
    objects has one, from one look at the folder."""
    try:
        return set(os.listdir(get_pc2_dir()))
    except FileNotFoundError:
        return set()  # nothing has been cached yet


def object_pc2_key(obj) -> str:
    """Return the UUID-backed PC2 key for ``obj``.

    Ensures the object carries a UUID, and migrates a legacy
    ``<name>.pc2`` file in place so the UUID-keyed path is the only
    one on disk afterwards. Return value is safe to pass to
    ``get_pc2_path`` and to use as a ``_real_frames`` / ``_curve_cache``
    dict key.

    A legacy file that cannot be renamed raises ``OSError`` naming both
    paths, with the file left where it was. Going on with the UUID key would
    read no cache at all, and the next frame written would start an empty
    one beside the solve the legacy file holds.
    """
    from .compat.caches import carry_name_keyed_cache
    from .uuid_registry import get_or_create_object_uuid
    uid = get_or_create_object_uuid(obj)
    if not uid:
        return ""  # a linked object or override: it owns no cache
    carry_name_keyed_cache(obj, get_pc2_path(obj.name), get_pc2_path(uid))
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


def _iter_cache_visibility_fcurves(obj):
    """Yield ``(container, fcurve)`` for every cache-visibility fcurve that
    animates *obj*, from the slot of its action it is assigned.

    ``container`` is the ``fcurves`` collection the curve lives in, so a caller
    can remove it. The object's own slot is load-bearing both ways. When the
    object already owns an action (an armature-driven cloth, a
    shape-key-animated mesh), a fresh ``keyframe_insert`` on the modifier
    lands in that slot, which is often not the first channelbag, so reading
    only the first one misses these keys and the heal pass rewrote them on
    every tick. And an action shared with another object holds that object's
    keys of the same data paths under its own slot: those are its switch, not
    this object's, and are neither read nor removed here.
    """
    from .utils import id_fcurve_bags

    paths = set(_cache_visibility_paths())
    for curves in id_fcurve_bags(obj):
        for fc in list(curves):
            if fc.data_path in paths:
                yield curves, fc


def remove_cache_visibility_keys(obj) -> int:
    """Drop the modifier-visibility fcurves this module writes. Returns the
    number removed."""
    removed = 0
    for container, fc in _iter_cache_visibility_fcurves(obj):
        container.remove(fc)
        removed += 1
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
    paths = set(_cache_visibility_paths())
    found = {fc.data_path for _, fc in _iter_cache_visibility_fcurves(obj)}
    return found != paths


def cache_keys_would_be_skipped(obj, frame_start) -> bool:
    """True when binding *obj*'s cache at *frame_start* would leave it without
    the keys that hold it off before that frame: the object's action belongs to
    another .blend, where Blender inserts none, and the cache is not already
    bound and keyed for this frame."""
    if obj.type != "MESH" or frame_start <= 1:
        return False
    animation = obj.animation_data
    action = None if animation is None else animation.action
    if action is None or action.is_editable:
        return False
    mod = obj.modifiers.get(MODIFIER_NAME)
    return (mod is None or mod.frame_start != frame_start
            or needs_cache_visibility_keys(obj, frame_start))


def lead_in_keys_refusal(scene, frame_start, uuids=None) -> str:
    """Why frames cannot be fetched onto *scene*'s objects, or "": an object
    they would go to cannot take its cache's visibility keys.

    *uuids* are the objects the frames are for. None, before the frames are
    here, asks about every mesh a solve moves: the members of a dynamic group,
    and a collider moved by its ops or a captured deformation.
    """
    # With no lead-in no key is needed, so no group is read.
    if frame_start <= 1:
        return ""
    from ..models.groups import iterate_active_object_groups
    from .linked_data import linked_object_action_refusal
    from .uuid_registry import object_index, resolve_assigned

    skipped = []
    with object_index():
        for group in iterate_active_object_groups(scene):
            for assigned in group.assigned_objects:
                if uuids is None:
                    if not assigned.included:
                        continue
                elif assigned.uuid not in uuids:
                    continue
                obj = resolve_assigned(assigned)
                if obj is None or obj.type != "MESH":
                    continue
                if (uuids is None and group.object_type == "STATIC"
                        and not len(assigned.static_ops)
                        and not has_static_deform_animation(obj)):
                    continue
                if cache_keys_would_be_skipped(obj, frame_start):
                    skipped.append(obj)
    return linked_object_action_refusal(skipped)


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

    # Walk the object's own slot, not the first channelbag: when the object
    # already owns an action the freshly inserted keys land in its own slot,
    # which a first-channelbag read would skip, leaving them BEZIER.
    for _, fc in _iter_cache_visibility_fcurves(obj):
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


# Credit: EntityinArray reported an Armature applied on top of the simulation
# result (GitHub issue #140).
def setup_mesh_cache_modifier(obj, pc2_path, frame_start=0.0,
                              place_after_deformers=False):
    """Add or update a MESH_CACHE modifier on *obj* pointing to *pc2_path*.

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
    # A write Blender refuses raises: a capture that went on with the cache
    # still showing would record the solver's last output as the deformer's.
    mod.show_viewport = False
    if prior:
        obj[HIDDEN_CACHE_MARK] = True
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


def has_mesh_cache(obj, files=None):
    """Check if *obj* has simulation animation (modifier, curve cache, or PC2 file).

    *files*, for a loop over many objects, is :func:`cache_file_names`.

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
    if files is not None:
        return cache_file_name(key) in files
    return os.path.exists(get_pc2_path(key))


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


def group_pointers(groups) -> "set[int]":
    """The identity of each of *groups*, to pass as ``held_outside(ignore=)``."""
    return {g.as_pointer() for g in groups}


def uuids_held_outside(ignore: "set[int]") -> "set[str]":
    """The UUIDs of every object a group of ANY scene, active or not, outside
    *ignore* holds: ``held_outside`` for all of them from one walk.

    A loop over many objects asks it once and passes the answer as
    ``held_outside(..., held=)``: asked per object, each call walks the
    members of every other group, so taking a 1500-object group out of a
    scene holding another one spent 1.1 s there.
    """
    from ..models.groups import iterate_object_groups

    held: set = set()
    for scene in bpy.data.scenes:
        for group in iterate_object_groups(scene):
            if group.as_pointer() in ignore:
                continue
            for assigned in group.assigned_objects:
                uid = getattr(assigned, "uuid", "")
                if uid:
                    held.add(uid)
    return held


def held_outside(obj_uuid: str, ignore: "set[int]", held: "set[str] | None" = None) -> bool:
    """True when a group of ANY scene, active or not, outside *ignore* holds
    the object with this UUID. *held*, when given, is
    ``uuids_held_outside(ignore)`` read earlier, for a loop over many objects.

    An object's solver cache (modifier, PC2 file) and its tint belong to the
    object, not to a group: a Linked Copy of a scene shares its objects, so
    the same cache is played by the groups of both scenes. Whoever disowns
    the object from one group must leave the cache and tint to the other
    group that still holds it. Reads stored UUIDs only, so it is safe from
    poll and draw.
    """
    from ..models.groups import iterate_object_groups

    if not obj_uuid:
        return False
    if held is not None:
        return obj_uuid in held
    for scene in bpy.data.scenes:
        for group in iterate_object_groups(scene):
            if group.as_pointer() in ignore:
                continue
            for assigned in group.assigned_objects:
                if getattr(assigned, "uuid", "") == obj_uuid:
                    return True
    return False


def _plays_without_modifier(obj, key) -> bool:
    """True when a Curve plays a solve of its own key with no modifier to
    show for it: its points are written from the in-memory cache or from the
    file that key names, which a save and reopen brings back. A Hair Curves
    object always plays through its modifier."""
    return (obj.type == "CURVE" and bool(key)
            and (key in _curve_cache or os.path.exists(get_pc2_path(key))))


def find_orphan_solver_caches() -> list:
    """Objects playing a solve that no group of any scene claims: a
    ``ContactSolverCache`` modifier, or a legacy Curve that plays a cache of
    its own key.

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

    A Curve has no modifier: Delete Group leaves it playing its solve, and
    after a save and reopen it plays again from its file. It is listed as
    well, so Remove Stale Cache can take that playback away.

    Membership is tested against EVERY group of every scene, not the active
    ones, so neither a deactivated setup's caches nor another scene's are
    ever called orphans. An object with no
    UUID at all cannot be assigned to anything, so it is an orphan as soon
    as it carries the modifier.

    Read-only, and called from panel draw: no UUID is stamped, no file is
    touched, and the group set is built only once a candidate is found.
    """
    uids = None
    orphans = []
    for obj in bpy.data.objects:
        if obj.modifiers.get(MODIFIER_NAME) is None:
            if obj.type != "CURVE" or obj.library is not None:
                continue
            key = object_pc2_key_readonly(obj)
            if not _plays_without_modifier(obj, key):
                continue
        if uids is None:
            uids = assigned_uuids_in_any_group()
        if object_pc2_key_readonly(obj) not in uids:
            orphans.append(obj)
    return orphans


def remove_orphan_solver_cache(obj) -> bool:
    """Strip an orphaned ``ContactSolverCache`` from *obj*, keeping its PC2.

    Returns True when a modifier was removed. The visibility keyframes go
    first, as in :func:`cleanup_mesh_cache`, since they name the modifier by
    data path and would linger as broken channels. A legacy Curve with no
    modifier is :func:`remove_orphan_curve_playback`'s.

    **No PC2 file is deleted, and that is the difference from
    ``cleanup_mesh_cache``.** An orphan is normally a copy of a simulated
    object, so its modifier points at the ORIGINAL's cache: deleting that
    file would take the original's animation with it. An orphan that
    happens to own an unreferenced PC2 leaves it behind on disk instead,
    which costs a file and destroys nothing.
    """
    if obj is None:
        return False
    if obj.modifiers.get(MODIFIER_NAME) is None:
        return False
    remove_cache_visibility_keys(obj)
    if obj.type == "CURVES":
        # The copy inherited the playback attribute along with the modifier.
        from .hair_curves import clear_playback
        clear_playback(obj)
        return True
    remove_mesh_cache_modifier(obj)
    return True


def remove_orphan_curve_playback(obj) -> bool:
    """Take the playback of a legacy Curve left in no group, and its file.

    The curve plays its own PC2 file with no modifier, so the file goes with
    the playback, or the next open plays it again, and the points return to
    their rest shape. A copy's inherited key was stripped, so a copy is not
    taken. Returns True when a playback was removed.

    Only the Remove Stale Cache button and tool call this, both refused
    while a job reads the caches. It deletes a cache file.
    """
    if obj is None or obj.modifiers.get(MODIFIER_NAME) is not None:
        return False
    if not _plays_without_modifier(obj, object_pc2_key_readonly(obj)):
        return False
    cleanup_mesh_cache(obj)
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


def holds_ungrouped_solver_cache(scene, names) -> bool:
    """True when an object of *names* carries a solved animation while no
    active group of *scene* holds it, as one does after its group was deleted.
    Grouping it again makes it block Run."""
    uids = assigned_uuids_in_active_groups(scene)
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        key = object_pc2_key_readonly(obj)
        if key not in uids and (obj.modifiers.get(MODIFIER_NAME) is not None or key in _curve_cache):
            return True
    return False


def deform_files_of_other_groups(scene) -> "set[str]":
    """File names of the captured-deformation caches that groups outside
    *scene*'s active ones still claim.

    A capture belongs to its object (and pin), and a Linked Copy of a scene
    shares the object, so another scene's group plays the same file. A
    held-aside (inactive) group's captures are claimed too, as its solver
    caches are (see :func:`assigned_uuids_in_any_group`). A static collider's
    file is claimed by the uuid of any member; a pin's by a pin that carries
    the captured flag. Whatever no group claims is an orphan.
    """
    from ..models.groups import (
        decode_vertex_group_identifier,
        iterate_object_groups,
    )

    names: set[str] = set()
    here = scene.as_pointer() if scene is not None else 0
    for other in bpy.data.scenes:
        for group in iterate_object_groups(other):
            if other.as_pointer() == here and group.active:
                continue
            for assigned in group.assigned_objects:
                if assigned.uuid:
                    names.add(os.path.basename(get_pc2_path(
                        assigned.uuid + STATIC_DEFORM_SUFFIX)))
            for pin_item in group.pin_vertex_groups:
                if pin_item.has_captured_anim and pin_item.object_uuid:
                    _, vg = decode_vertex_group_identifier(pin_item.name)
                    names.add(os.path.basename(get_pc2_path(
                        f"{pin_item.object_uuid}__{_safe_vg_for_key(vg)}"
                        f"{PIN_DEFORM_SUFFIX}")))
    return names


def pin_capture_held_elsewhere(pin_item) -> bool:
    """True when a pin other than *pin_item*, in any group of any scene, holds
    a capture under the same file (same object, same vertex group)."""
    from ..models.groups import (
        decode_vertex_group_identifier,
        iterate_object_groups,
    )

    _, vg = decode_vertex_group_identifier(pin_item.name)
    wanted = _safe_vg_for_key(vg)
    for scene in bpy.data.scenes:
        for group in iterate_object_groups(scene):
            for other in group.pin_vertex_groups:
                if (other.as_pointer() != pin_item.as_pointer()
                        and other.has_captured_anim
                        and other.object_uuid == pin_item.object_uuid
                        and _safe_vg_for_key(
                            decode_vertex_group_identifier(other.name)[1]) == wanted):
                    return True
    return False


def scene_has_static_deform_cache(scene=None) -> bool:
    """Fast, stateless: True when a STATIC-deform cache exists that Clear All
    Deformations can reach: captured in memory, or a PC2 on disk after a fresh
    reload, and not claimed by a group of another scene (or a held-aside one).

    Used by the "Clear All Deformations" poll on every redraw. The in-memory
    dict is an O(1) check; the on-disk fallback is a single directory scan for
    ``*_staticdeform.pc2`` -- both avoid the per-object UUID resolve + per-
    object ``os.path.exists`` that made the old scan ~10ms on large scenes.
    The claims are read only once a candidate is found.
    """
    claimed = None

    def reachable(name: str) -> bool:
        # With no scene given nothing is claimed: every file counts.
        nonlocal claimed
        if scene is None:
            return True
        if claimed is None:
            claimed = deform_files_of_other_groups(scene)
        return name not in claimed

    for key in _static_deform_cache:
        if reachable(os.path.basename(get_pc2_path(key))):
            return True
    suffix = STATIC_DEFORM_SUFFIX + ".pc2"
    try:
        with os.scandir(get_pc2_dir()) as it:
            for entry in it:
                if entry.name.endswith(suffix) and reachable(entry.name):
                    return True
    except FileNotFoundError:
        # No pc2 dir yet (nothing ever written) -> no cache.
        pass
    except OSError as exc:
        # A poll cannot raise: the cause goes to the console, once.
        from ..models.console import console
        console.write_once(f"cannot list the deformation cache directory: {exc}")
    return False



# A cache file is outside the .blend, so an undo brings back the modifier or
# the pin flag that named a file a removal took, and the file stays gone. What
# the add-on deleted or moved is kept here so the step that follows an undo
# or a redo can make the restored record say what is on disk. Only a file
# named here is acted on: a file that is missing for another reason (a .blend
# copied outside Blender, offered to Migrate PC2 Cache) is left to its notice.
_dropped_files: set = set()
_moved_files: dict = {}   # file key -> every path the file has had

# A Curve plays its solve by writing its own points, so an undo step pushed
# during playback holds a solved frame as the Curve's shape. Once the cache is
# gone nothing else knows the rest pose, so every drop of a Curve's cache keeps
# its frames here: key -> [(drop stamp, frames, handle types before playback)].
# The object is stamped with the drop, so a step that holds a lower stamp (or
# none) is one from before it.
_dropped_curve_poses: dict = {}
# Drops kept per Curve: each holds every frame of its solve in memory.
_DROPS_KEPT = 4
_DROP_STAMP_KEY = "_ppf_dropped_cache"


def _file_key(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def delete_cache_file(path: str) -> None:
    """Delete a cache file, letting go of it first, and remember that the
    add-on took it. An ``OSError`` leaves the file and the note unmade."""
    cache_files.release(path)
    os.remove(path)
    _dropped_files.add(_file_key(path))


def note_moved_cache_file(old_path: str, new_path: str) -> None:
    """Remember that the file at *old_path* is now at *new_path*, so the step
    after an undo or a redo can follow it. Every name the file has had is kept
    for each of them: a second move leaves the first one's undo looking for a
    name that is neither the file's present one nor its last previous one."""
    names = {old_path, new_path}
    for path in (old_path, new_path):
        names |= _moved_files.get(_file_key(path), set())
    for path in names:
        _moved_files[_file_key(path)] = names


def current_cache_path(path: str) -> str:
    """The name the cache file called *path* has now.

    *path* while a file is there. Otherwise the name a move the add-on made
    gave it (the first save of a file moves its caches out of the temporary
    folder): a job that queued the path before the move reads the file where
    it went. A file gone with no move noted keeps *path*, so the read that
    follows fails naming it.
    """
    if os.path.exists(path):
        return path
    return next(
        (p for p in _moved_files.get(_file_key(path), ())
         if _file_key(p) != _file_key(path) and os.path.exists(p)),
        path,
    )


def move_cache_file(source: str, target: str) -> None:
    """Rename a cache file (never over an existing one, on every system),
    letting go of it first, and remember the move. A rename that changes only
    the case of the name is carried out on a case-insensitive file system. An
    ``OSError`` leaves the note unmade."""
    cache_files.release(source)
    cache_files.release(target)
    rename_without_replacing(source, target)
    note_moved_cache_file(source, target)


def move_cache_folder(source_dir: str, target_dir: str) -> None:
    """Rename a cache folder with every file in it, and remember each file's
    move. An ``OSError`` leaves the folder and the notes as they were."""
    names = os.listdir(source_dir)
    cache_files.release_all()
    rename_without_replacing(source_dir, target_dir)
    for name in names:
        note_moved_cache_file(
            os.path.join(source_dir, name), os.path.join(target_dir, name))


def remove_pc2_file(key):
    """Delete the PC2 file for the given UUID key if it exists."""
    path = get_pc2_path(key)
    if os.path.exists(path):
        delete_cache_file(path)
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
    frames = None
    if had_cache and obj.type == "CURVE":
        # Also for a Curve whose cache playback has not read yet (a file just
        # opened): the rest pose is restored from it below.
        if key not in _curve_cache:
            load_curve_cache(key)
        frames = _curve_cache.get(key)
    remove_pc2_file(key)
    if had_cache:
        _note_dropped_cache(key)
    if frames is not None:
        stamp = time.time_ns()
        obj[_DROP_STAMP_KEY] = str(stamp)
        _dropped_curve_poses.setdefault(key, []).append(
            (stamp, numpy.array(frames), _saved_handle_types.get(key)))
        del _dropped_curve_poses[key][:-_DROPS_KEPT]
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
                from .curve_rod import set_handle_types
                for spline, per_spline in zip(obj.data.splines, snapshot):
                    if spline.type == "BEZIER":
                        set_handle_types(spline, per_spline)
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

# The object types whose ContactSolverCache is a Mesh Cache modifier naming a file.
_FILE_BOUND_TYPES = ("MESH",)

# In-memory cache keyed by object UUID: {uuid: numpy array shape (n_frames, n_cvs, 3)}
_curve_cache: dict[str, numpy.ndarray] = {}


# What the file looked like (modification time, size) when the cache under
# each key last matched it: a write by anything but this add-on's own appends
# shows as a difference, and the cache is then read whole again.
_curve_cache_stat: dict[str, tuple] = {}  # key -> (stat, the array it matched)

# Frames of spare room kept past the frames a Curve's array holds, as a
# fraction of them, so a frame appended to the file is copied in once instead
# of the whole array being copied (and the whole file read) every frame.
_CURVE_CACHE_SPARE = 0.25


def _file_stat(path):
    info = os.stat(path)
    return (info.st_mtime_ns, info.st_size)


def curve_cache_untouched(key):
    """True when the file under *key* is what the loaded cache last read.

    Asked before this add-on writes a frame, so that the write is the only
    difference between the file and the cache (see ``load_curve_cache``).
    """
    cache = _curve_cache.get(key)
    held = _curve_cache_stat.get(key)
    if not isinstance(cache, numpy.ndarray) or held is None or held[1] is not cache:
        return False
    path = get_pc2_path(key)
    if not os.path.exists(path):
        return False
    return held[0] == _file_stat(path)


def _extend_curve_cache(key, path, written):
    """The cache of *key* brought up to the file by reading only the frames
    the file gained and the ones named in *written* (a ``(first, stop)``
    range this add-on overwrote), or ``None`` when the file no longer
    extends it (another vertex count, fewer frames)."""
    cache = _curve_cache[key]
    n_old = cache.shape[0]
    with _reading(path) as f:
        f.seek(PC2_NVERTS_OFFSET)
        n_verts = struct.unpack("<i", f.read(4))[0]
        f.seek(PC2_FRAMECOUNT_OFFSET)
        n_frames = struct.unpack("<i", f.read(4))[0]
        if n_verts != cache.shape[1] or n_frames < n_old:
            return None
        stride = n_verts * FRAME_VERTEX_SIZE
        base = cache.base if (
            isinstance(cache.base, numpy.ndarray)
            and cache.base.shape[0] >= n_frames
            and cache.base.shape[1:] == cache.shape[1:]
            and numpy.shares_memory(cache.base, cache)
        ) else None
        if base is None:
            base = numpy.empty(
                (max(n_frames, int(n_frames * (1 + _CURVE_CACHE_SPARE))),
                 n_verts, 3), dtype="<f")
            base[:n_old] = cache
        first, stop = written
        spans = []
        if first < stop:
            spans.append((first, min(stop, n_old)))
        if n_frames > n_old:
            spans.append((n_old, n_frames))
        for lo, hi in spans:
            if lo >= hi:
                continue
            f.seek(PC2_HEADER_SIZE + lo * stride)
            base[lo:hi] = numpy.frombuffer(
                f.read((hi - lo) * stride), dtype="<f").reshape(hi - lo, n_verts, 3)
    return base[:n_frames]


def load_curve_cache(key, written=None):
    """Load a curve's PC2 file into the in-memory cache (keyed by UUID).

    *written* is ``(first, stop)``, the frames this add-on has just put in
    the file (an appended range or an overwritten frame), asked only when
    ``curve_cache_untouched`` held before the write: the cache then reads
    those frames and the ones the file gained, not the whole file again
    (a rod's file is loaded after every frame a run appends, so the whole
    read was quadratic in the frames).
    """
    global _curve_last_frame
    path = get_pc2_path(key)
    arr = None
    if written is not None and isinstance(_curve_cache.get(key), numpy.ndarray):
        arr = _extend_curve_cache(key, path, written)
    if arr is None:
        arr = _load_pc2_array(path)
    if arr is not None:
        _curve_cache[key] = arr
        _curve_cache_stat[key] = (_file_stat(path), arr)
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
        _curve_cache_stat.clear()
        _handles_freed.clear()
        # Reset the log-once dedup so "log once per message" resets
        # between playback sessions rather than per process.
        _curve_handler_error_reported.clear()
    else:
        _curve_cache.pop(key, None)
        _curve_cache_stat.pop(key, None)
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
    from .curve_rod import free_handles, get_curve_cv_count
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
                free_handles(spline)
            snapshot.append(per_spline)
        _saved_handle_types[key] = snapshot
        _handles_freed.add(key)
    _write_curve_cvs(obj, cv_data)


def _write_curve_cvs(obj, cv_data):
    """Write *cv_data*, laid out as a cache frame, onto the points of *obj*."""
    # Each spline's points are written in one block: a property write per
    # point cost about 6 us, over 100 ms per frame change for 20,000 points.
    cv_i = 0
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            points = spline.bezier_points
            count = len(points)
            block = numpy.ascontiguousarray(
                cv_data[cv_i:cv_i + 3 * count], dtype=numpy.float32,
            ).reshape(count, 3, 3)
            for column, prop in enumerate(("handle_left", "co", "handle_right")):
                points.foreach_set(prop, block[:, column].ravel())
            cv_i += 3 * count
        else:
            # A poly or NURBS point is (x, y, z, weight); the weight stays.
            points = spline.points
            count = len(points)
            co = numpy.empty(count * 4, dtype=numpy.float32)
            points.foreach_get("co", co)
            co.reshape(count, 4)[:, :3] = cv_data[cv_i:cv_i + count]
            points.foreach_set("co", co)
            cv_i += count
    # A bulk write sends no update of its own.
    obj.data.update_tag()


def _read_curve_cvs(obj):
    """The points of *obj* laid out as a cache frame."""
    blocks = [numpy.empty((0, 3), dtype=numpy.float32)]
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            points = spline.bezier_points
            block = numpy.empty((len(points), 3, 3), dtype=numpy.float32)
            for column, prop in enumerate(("handle_left", "co", "handle_right")):
                flat = numpy.empty(len(points) * 3, dtype=numpy.float32)
                points.foreach_get(prop, flat)
                block[:, column] = flat.reshape(len(points), 3)
            blocks.append(block.reshape(-1, 3))
        else:
            points = spline.points
            co = numpy.empty(len(points) * 4, dtype=numpy.float32)
            points.foreach_get("co", co)
            blocks.append(co.reshape(len(points), 4)[:, :3])
    return numpy.concatenate(blocks)


def _unkeyed_cvs(obj):
    """Mask over a cache frame of the rows no animation curve of *obj* drives:
    a keyed point shows its own animation, not the solve."""
    from .utils import get_id_fcurves

    keyed = {fc.data_path for fc in get_id_fcurves(obj.data)}
    mask = []
    for si, spline in enumerate(obj.data.splines):
        if spline.type == "BEZIER":
            mask.extend(
                f"splines[{si}].bezier_points[{j}].{prop}" not in keyed
                for j in range(len(spline.bezier_points))
                for prop in ("handle_left", "co", "handle_right"))
        else:
            mask.extend(
                f"splines[{si}].points[{j}].co" not in keyed
                for j in range(len(spline.points)))
    return numpy.array(mask, dtype=bool)


def _restore_dropped_curve_rest(obj):
    """Put the rest pose back on a Curve that an undo or a redo left showing a
    frame of a solve whose cache has since been dropped.

    Only a state from before the drop is touched (see ``_dropped_curve_poses``)
    and only when its unkeyed points are exactly one of that solve's frames, so
    a shape the user gave the curve is left as it is.
    """
    key = object_pc2_key_readonly(obj)
    records = _dropped_curve_poses.get(key)
    if not records or os.path.exists(get_pc2_path(key)):
        return
    stamp = int(obj.get(_DROP_STAMP_KEY, "0"))
    later = next((r for r in records if r[0] > stamp), None)
    if later is None:
        return
    _, frames, handles = later
    shown = _read_curve_cvs(obj)
    if frames.shape[1] != len(shown):
        return
    mask = _unkeyed_cvs(obj)
    if not mask.any() or not (frames[:, mask] == shown[mask]).all(axis=(1, 2)).any():
        return
    shown[mask] = frames[0, mask]
    _write_curve_cvs(obj, shown)
    if handles is not None:
        from .curve_rod import set_handle_types
        for spline, per_spline in zip(obj.data.splines, handles):
            if spline.type == "BEZIER":
                set_handle_types(spline, per_spline)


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
    # Keyed by object address, which the load frees and hands out again.
    from .hair_curves import forget_cache_boundary
    forget_cache_boundary()
    _dropped_files.clear()
    _moved_files.clear()
    _dropped_curve_poses.clear()


def _pin_capture_path(pin_item) -> str:
    """Where the capture of *pin_item* lives, or "" for a pin that names no
    object or vertex group."""
    from ..models.groups import decode_vertex_group_identifier

    if not pin_item.object_uuid:
        return ""
    _, vg = decode_vertex_group_identifier(pin_item.name)
    if not vg:
        return ""
    return get_pc2_path(
        f"{pin_item.object_uuid}__{_safe_vg_for_key(vg)}{PIN_DEFORM_SUFFIX}")


def _flagged_pins():
    """``(pin item, its capture path)`` for every pin of every scene's groups
    that carries the captured flag."""
    from ..models.groups import has_addon_data, iterate_object_groups

    for scene in bpy.data.scenes:
        if scene.library is not None or not has_addon_data(scene):
            continue
        for group in iterate_object_groups(scene):
            for pin_item in group.pin_vertex_groups:
                if pin_item.has_captured_anim:
                    path = _pin_capture_path(pin_item)
                    if path:
                        yield pin_item, path


@bpy.app.handlers.persistent
def reconcile_caches_after_step(*_args):
    """``undo_post`` / ``redo_post`` handler: what a step brought back names
    only files that exist.

    An undo restores the Mesh Cache modifier and the pin flags a removal took
    away, and the cache files it deleted stay deleted; an undo of a pin
    rename brings back the old name while the file carries the new one.
    Left alone, the modifier played a file that is not there and the pin
    encoded as captured with no capture. So a restored modifier or flag whose
    file the add-on deleted is taken away as the removal did, and a pin
    capture the add-on renamed is renamed back (and again on a redo). A file
    that is missing and was not the add-on's doing is left as it was.
    """
    for obj in bpy.data.objects:
        if obj.library is not None:
            continue
        mod = obj.modifiers.get(MODIFIER_NAME)
        if obj.type == "CURVE":
            _restore_dropped_curve_rest(obj)
        if obj.type == "CURVE" and CACHE_FOLDER_KEY in obj:
            # A Curve has no modifier: the folder record on it is the whole
            # of what an undo of a removal brings back.
            key_path = get_pc2_path(object_pc2_key_readonly(obj))
            if (not os.path.exists(key_path)
                    and _file_key(key_path) in _dropped_files):
                del obj[CACHE_FOLDER_KEY]
            continue
        if mod is None:
            continue
        if obj.type == "CURVES":
            # A Hair Curves object plays through a node group, which names no
            # file: its cache is the file its key names.
            key_path = get_pc2_path(object_pc2_key_readonly(obj))
            if (not os.path.exists(key_path)
                    and _file_key(key_path) in _dropped_files):
                remove_orphan_solver_cache(obj)
                if CACHE_FOLDER_KEY in obj:
                    del obj[CACHE_FOLDER_KEY]
            continue
        if obj.type not in _FILE_BOUND_TYPES:
            continue
        path = bpy.path.abspath(mod.filepath)
        if os.path.exists(path):
            continue
        moved_to = next(
            (p for p in _moved_files.get(_file_key(path), ())
             if _file_key(p) != _file_key(path) and os.path.exists(p)),
            None,
        )
        if moved_to:
            # Migrate PC2 Cache or the first Save moved the file and an undo
            # (or a redo) brought back the path it had: follow the file.
            mod.filepath = bpy.path.relpath(moved_to)
            continue
        if _file_key(path) not in _dropped_files:
            continue
        remove_orphan_solver_cache(obj)
        if CACHE_FOLDER_KEY in obj:
            del obj[CACHE_FOLDER_KEY]
    failed = []
    flagged = list(_flagged_pins())
    expected = {_file_key(path) for _, path in flagged}
    for pin_item, path in flagged:
        if os.path.exists(path):
            continue
        other = next(
            (p for p in _moved_files.get(_file_key(path), ())
             if _file_key(p) != _file_key(path) and os.path.exists(p)
             and _file_key(p) not in expected),
            None,
        )
        if other:
            cache_files.release(other)
            try:
                os.replace(other, path)
            except OSError as exc:
                # Every other pin is reconciled first, then this is raised.
                failed.append(f"{other} back to {path}: {exc}")
                continue
            unload_pin_anim_cache()
            continue
        if _file_key(path) in _dropped_files:
            from ..ui.dynamics.pin_capture_ops import drop_captured_flag
            drop_captured_flag(pin_item)
    if failed:
        raise OSError("cannot rename a pin capture " + "; ".join(failed))


@bpy.app.handlers.persistent
def release_hair_playback_before_step(*_args):
    """``undo_pre`` / ``redo_pre`` handler: no Hair Curves object goes into an
    undo or redo holding the playback node group.

    A fetch binds a Hair Curves object's cache from a timer, where Blender
    pushes no undo step, so the ContactSolverCache modifier and the node
    group it runs are in no step. An undo then loads a step that does not
    hold the node group and frees it, while it keeps the object, which it
    takes for unchanged since that step, with the modifier still naming the
    freed group: the next read of the modifier crashed Blender. A mesh's cache
    modifier names its file by path, not by an ID, so only hair is affected.

    The modifier and the group are derived from the cache file on disk, so
    they are taken off here and bound again by the heal after the step
    (:func:`request_heal_after_step`). The playback attribute stays: it is
    plain point data that names no ID, and keeps the frame on show.
    """
    from .hair_curves import forget_cache_boundary, release_cache_node_group
    forget_cache_boundary()
    for obj in bpy.data.objects:
        if obj.type != "CURVES" or obj.library is not None:
            continue
        modifier = obj.modifiers.get(MODIFIER_NAME)
        if modifier is not None:
            from .client import note_released_hair
            note_released_hair()
            remove_cache_visibility_keys(obj)
            obj.modifiers.remove(modifier)
    release_cache_node_group()


@bpy.app.handlers.persistent
def request_heal_after_step(*_args):
    """``undo_post`` / ``redo_post`` handler: bind again the caches
    :func:`release_hair_playback_before_step` took off, and show the current
    frame on every curve and hair object again.

    The heal is only requested here: the persistent tick starts the frame pump
    for it. Starting the pump is an operator call, and one made from a step
    handler makes Blender finish the button under the mouse while that button
    still points at data the step freed, which crashed Blender on undoing a
    node's value with the mouse over its field."""
    # Credit: MaxsonRichards reported the crash and traced it to the undo
    # handlers (GitHub issue #182).
    from .frame_pump import request_heal
    request_heal()
    # A step that brought back curve or hair data rewound its points to the
    # step's pose, and the frame-change dedup would keep it there until the
    # frame moves.
    refresh_curves_at_current_frame()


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
    _ensure_named_handler(
        bpy.app.handlers.undo_post, reconcile_caches_after_step)
    _ensure_named_handler(
        bpy.app.handlers.redo_post, reconcile_caches_after_step)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        _ensure_named_handler(handlers, release_hair_playback_before_step)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        _ensure_named_handler(handlers, request_heal_after_step)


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
    _remove_named_handler(
        bpy.app.handlers.undo_post, "reconcile_caches_after_step")
    _remove_named_handler(
        bpy.app.handlers.redo_post, "reconcile_caches_after_step")
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        _remove_named_handler(handlers, "release_hair_playback_before_step")
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        _remove_named_handler(handlers, "request_heal_after_step")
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


class StagedCapture:
    """A captured deformation written beside its cache file in steps, which it
    replaces at :meth:`commit` and not before.

    Until then the capture there is whole, on the disk and in memory, and
    :meth:`discard` leaves nothing of the new one. *cache* is the in-memory
    cache of its kind, which holds *frames* itself afterwards, so the caller
    writes to it no more.
    """


    def __init__(self, cache: dict, key: str, frames, record: CaptureRecord):
        self._cache = cache
        self._key = key
        self._frames = numpy.ascontiguousarray(frames, dtype="<f")
        self._record = record
        self._file = None
        self._target = ""   # the cache file the staged one was made beside
        self._whole = False
        self._committed = False

    def _staged(self) -> str:
        return self._target + ".part"

    def steps(self):
        """Write the staged file, yielding after each frame; nothing when it is
        there already. A file saved meanwhile under another name has another
        cache folder, and the staged file is then made there."""
        while not self._committed:
            target = get_pc2_path(self._key)
            if self._whole and target == self._target:
                return
            self.discard()
            self._target = target
            os.makedirs(os.path.dirname(target), exist_ok=True)
            # Held open until it is whole: Windows scans a written file at
            # every close.
            self._file = open(self._staged(), "wb")
            _write_pc2_header(self._file, self._frames.shape[1],
                              float(self._record.start), 1.0, len(self._frames))
            for row in range(len(self._frames)):
                self._file.write(self._frames[row].data)
                yield
                if get_pc2_path(self._key) != target:
                    break
            else:
                self._file.write(self._record.pack())
                self._file.close()
                self._file = None
                self._whole = True

    def commit(self) -> None:
        """Make the staged file the cache. One that cannot be put there raises
        ``OSError`` with the earlier capture in its place."""
        if self._committed:
            return
        for _ in self.steps():
            pass
        cache_files.release(self._target)
        aside = self._target + ".old"
        replaced = os.path.exists(self._target)
        # The earlier file is moved aside, not renamed over: ext4 then writes
        # the whole new one to the disk before the rename returns (3.4 s for a
        # capture of 460 MB).
        if replaced:
            os.replace(self._target, aside)
        try:
            rename_without_replacing(self._staged(), self._target)
        except BaseException:
            if replaced:
                os.replace(aside, self._target)
            raise
        self._committed = True
        self._cache[self._key] = self._frames
        _capture_records[self._key] = self._record
        _stale_static.discard(self._key)
        cache_files.wrote(self._target)
        if replaced:
            # Nothing reads this name, and the next capture replaces it.
            with contextlib.suppress(OSError):
                os.remove(aside)

    def discard(self) -> None:
        """Delete the staged file."""
        if self._file is not None:
            self._file.close()
            self._file = None
        self._whole = False
        if not self._committed and self._target and os.path.exists(self._staged()):
            os.remove(self._staged())


def stage_static_deform(obj, frames, record) -> StagedCapture:
    """:func:`write_static_deform_pc2` as a :class:`StagedCapture`."""
    return StagedCapture(_static_deform_cache, static_deform_pc2_key(obj), frames, record)


def stage_pin_anim(obj, vg_name: str, frames, record) -> StagedCapture:
    """:func:`write_pin_anim_pc2` as a :class:`StagedCapture`."""
    return StagedCapture(_pin_anim_cache, pin_anim_pc2_key(obj, vg_name), frames, record)


def static_deform_pc2_key(obj) -> str:
    """Return the UUID-backed key for an object's static-deform PC2 file."""
    from .uuid_registry import get_or_create_object_uuid
    return get_or_create_object_uuid(obj) + STATIC_DEFORM_SUFFIX


def write_static_deform_pc2(obj, frames, record):
    """Write an object's static-deform cache to PC2 and stash it in memory.

    Args:
        obj: The mesh object.
        frames: ndarray ``(n_frames, n_verts, 3)`` of solver-world-space
            positions; index 0 is the pose at ``record.start``. The cache
            holds this array itself (a copy held a capture of 500,000
            vertices twice), so the caller writes to it no more.
        record: The :class:`CaptureRecord` the frames were captured against.
    """
    arr = numpy.ascontiguousarray(frames, dtype="<f")
    key = static_deform_pc2_key(obj)
    path = get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_pc2(path, [arr[i] for i in range(arr.shape[0])],
              start=float(record.start), record=record)
    _static_deform_cache[key] = arr
    _capture_records[key] = record
    _stale_static.discard(key)


def load_static_deform_cache(key):
    """Load a static-deform PC2 file into the in-memory cache."""
    path = get_pc2_path(key)
    arr = _load_pc2_array(path)
    if arr is not None:
        _static_deform_cache[key] = arr
        _load_capture_record(key, path)


def unload_static_deform_cache(key=None):
    """Remove one or all objects from the static-deform cache."""
    keys = list(_static_deform_cache) if key is None else [key]
    for k in keys:
        _static_deform_cache.pop(k, None)
        _capture_records.pop(k, None)
        _stale_static.discard(k)


def has_static_deform_animation(obj):
    """True if *obj* has a static-deform PC2 (in memory or on disk)."""
    if obj is None or getattr(obj, "type", None) != "MESH":
        return False
    key = _static_deform_key_readonly(obj)
    if not key:
        return False
    if key in _static_deform_cache:
        return True
    return os.path.exists(get_pc2_path(key))


def _static_deform_key_readonly(obj) -> str:
    """The static-deform key of *obj*, or "" for an object with no UUID.

    A read must not stamp a UUID: only the capture path writes a cache, and it
    assigns one first, so an object without one has no capture.
    """
    uid = object_pc2_key_readonly(obj)
    return uid + STATIC_DEFORM_SUFFIX if uid else ""


def get_static_deform_cache(obj):
    """Return the cached ``(n_frames, n_verts, 3)`` array for *obj*.

    Lazy-loads from the PC2 file on disk (file reopen / addon reload).
    Returns ``None`` when the object has no static-deform cache. A read: it
    assigns no UUID to an object that has none (scan_meshes calls it).
    """
    key = _static_deform_key_readonly(obj)
    if not key:
        return None
    if key not in _static_deform_cache:
        load_static_deform_cache(key)
    return _static_deform_cache.get(key)


# The captures an encode found older than the shape of their body.
_stale_static: set = set()


def mark_static_capture(obj, stale: bool) -> None:
    """Remember whether the capture of *obj* is older than its shape."""
    (_stale_static.add if stale else _stale_static.discard)(_static_deform_key_readonly(obj))


def static_capture_is_stale(obj) -> bool:
    """Whether the last encode refused the capture of *obj* as older than its
    shape. Cheap: a draw may ask."""
    return bool(_stale_static) and _static_deform_key_readonly(obj) in _stale_static


def get_static_deform_record(obj):
    """The record of *obj*'s static-deform capture (see ``_capture_records``),
    loading the capture first; ``None`` also when there is no capture."""
    get_static_deform_cache(obj)
    key = _static_deform_key_readonly(obj)
    return capture_record(key) if key else None


def _discard_file(path):
    """Delete the cache file at *path* if it exists, letting go of it first.

    A file that cannot be deleted raises ``OSError``: it is still there, and
    still read as the capture, so a clear that went on would report a cache
    gone that the next Transfer ships."""
    if os.path.exists(path):
        delete_cache_file(path)


def remove_static_deform_pc2(obj):
    """Delete an object's static-deform PC2 file and drop the cache entry."""
    key = static_deform_pc2_key(obj)
    _discard_file(get_pc2_path(key))
    unload_static_deform_cache(key)


def _owned_here(names) -> "list[str]":
    """The file names of *names* this session may delete.

    A saved .blend has a folder of its own, so every file there is its own.
    Every unsaved .blend of every Blender session shares one temp folder, so
    a file there is this file's only when an object of this file carries its
    UUID, or this session wrote or loaded the capture. The rest are another
    session's captures and stay.
    """
    if bpy.data.filepath:
        return list(names)
    from .uuid_registry import get_object_uuid

    mine = {os.path.basename(get_pc2_path(key)) for key in
            (*_static_deform_cache, *_pin_anim_cache, *_capture_records)}
    uids = {get_object_uuid(obj) for obj in bpy.data.objects}
    uids.discard("")
    own_static = {uid + STATIC_DEFORM_SUFFIX + ".pc2" for uid in uids}
    own_prefixes = tuple(uid + "__" for uid in uids)
    return [n for n in names
            if n in mine or n in own_static or n.startswith(own_prefixes)]


def _clear_all_by_suffix(file_suffix, keep=frozenset()):
    """Delete every PC2 file in ``get_pc2_dir`` whose name ends with
    *file_suffix*, except the names in *keep* and, in the temp folder every
    unsaved .blend shares, the files of another session (:func:`_owned_here`).
    Walks the directory rather than live objects so caches whose owning object
    was already removed from the scene are still deleted (no orphan files
    left behind).

    Returns ``(deleted, failed)``: the names deleted, and ``(name, error)``
    for each file the system refused to delete, which is still there."""
    pc2_dir = get_pc2_dir()
    gone, failed = [], []
    if not os.path.isdir(pc2_dir):
        return gone, failed
    names = [f for f in os.listdir(pc2_dir)
             if f.endswith(file_suffix) and f not in keep]
    for fname in _owned_here(names):
        try:
            delete_cache_file(os.path.join(pc2_dir, fname))
        except OSError as exc:
            failed.append((fname, exc))
            continue
        gone.append(fname)
    return gone, failed


def clear_all_static_deform_animation(keep=frozenset()):
    """Delete every static-deform PC2 file (but those named in *keep*) and
    drop their in-memory caches. Returns :func:`_clear_all_by_suffix`'s
    ``(deleted, failed)``; a file that stays keeps its in-memory cache."""
    gone, failed = _clear_all_by_suffix(STATIC_DEFORM_SUFFIX + ".pc2", keep)
    stays = set(keep) | {name for name, _ in failed}
    for key in list(_static_deform_cache):
        if os.path.basename(get_pc2_path(key)) not in stays:
            unload_static_deform_cache(key)
    return gone, failed


def _deform_cache_names(keep=frozenset()) -> "list[str]":
    pc2_dir = get_pc2_dir()
    if not os.path.isdir(pc2_dir):
        return []
    suffixes = (STATIC_DEFORM_SUFFIX + ".pc2", PIN_DEFORM_SUFFIX + ".pc2")
    return _owned_here([f for f in os.listdir(pc2_dir)
                        if f.endswith(suffixes) and f not in keep])


def count_deform_cache_files(scene=None) -> int:
    """Number of captured-deformation PC2 files Clear All Deformations can
    reach: both suffixes, minus those another scene's group claims (see
    :func:`deform_files_of_other_groups`). With no scene, every file.
    """
    keep = deform_files_of_other_groups(scene) if scene is not None else frozenset()
    return len(_deform_cache_names(keep))


def clear_orphan_deform_caches(scene=None) -> int:
    """Delete captured-deformation caches that no group claims.

    A cache file outlives the object that owned it: delete the collider, or
    take it out of its group, and the PC2 stays on disk. Nothing can reach it
    again, but a poll that scans the DIRECTORY kept the Clear All button
    enabled while the operator, which walks the active groups, cleared nothing
    and reported "nothing". Sweeping them is what makes the button's enabled
    state and its effect agree.

    A file a group of another scene, or a held-aside group, still claims is
    that group's (a Linked Copy shares its objects), so it stays.

    Returns ``(removed, failed)``: the number of files removed, and
    ``(name, error)`` for each file the system refused to delete.
    """
    keep = deform_files_of_other_groups(scene) if scene is not None else frozenset()
    if not _deform_cache_names(keep):
        return 0, []
    gone_s, failed_s = clear_all_static_deform_animation(keep)
    gone_p, failed_p = clear_all_pin_anim_animation(keep)
    return len(gone_s) + len(gone_p), failed_s + failed_p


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


from .capture_names import pin_anim_name_refusal, same_capture_file  # noqa: E402,F401


def pin_anim_key_clash(obj, vg_name: str, renaming: str = "") -> str:
    """Name of another pin on *obj* whose capture would share *vg_name*'s file,
    or "". *renaming* is the pin that is about to take the name."""
    from ..models.groups import (
        decode_vertex_group_identifier,
        iterate_active_object_groups,
    )
    from .uuid_registry import get_or_create_object_uuid
    uid = get_or_create_object_uuid(obj)
    for scene in bpy.data.scenes:
        for group in iterate_active_object_groups(scene):
            for pin_item in group.pin_vertex_groups:
                if pin_item.object_uuid != uid:
                    continue
                _, name = decode_vertex_group_identifier(pin_item.name)
                if (name and name not in (vg_name, renaming)
                        and same_capture_file(name, vg_name)):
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
    # An undo of the rename names the old file again, and a redo the new one.
    # Every name the file has had, for each of them: a second rename leaves
    # the first one's undo (and a redo of it) looking for a name that is
    # neither the file's present one nor its last previous one.
    note_moved_cache_file(old_path, new_path)
    unload_pin_anim_cache(old_key)
    unload_pin_anim_cache(new_key)


def write_pin_anim_pc2(obj, vg_name: str, frames, record):
    """Write a pin's captured per-frame positions to PC2 and the in-memory cache.

    Args:
        obj: The mesh object the pin belongs to.
        vg_name: The vertex group name identifying the pin.
        frames: ndarray ``(n_frames, n_pin_verts, 3)`` of solver-world-space
            positions; index 0 is the pose at ``record.start``. Vertex
            order matches ``_get_pin_indices(obj, vg_name)`` at capture
            time. The cache holds this array itself, so the caller writes
            to it no more.
        record: The :class:`CaptureRecord` the frames were made against.
    """
    arr = numpy.ascontiguousarray(frames, dtype="<f")
    key = pin_anim_pc2_key(obj, vg_name)
    path = get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_pc2(path, [arr[i] for i in range(arr.shape[0])],
              start=float(record.start), record=record)
    _pin_anim_cache[key] = arr
    _capture_records[key] = record


def load_pin_anim_cache(key):
    """Load a pin-deform PC2 file into the in-memory cache (no-op if missing)."""
    path = get_pc2_path(key)
    arr = _load_pc2_array(path)
    if arr is not None:
        _pin_anim_cache[key] = arr
        _load_capture_record(key, path)


def unload_pin_anim_cache(key=None):
    """Drop one or all pin-deform entries from the in-memory cache."""
    keys = list(_pin_anim_cache) if key is None else [key]
    for k in keys:
        _pin_anim_cache.pop(k, None)
        _capture_records.pop(k, None)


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


def get_pin_anim_record(obj, vg_name: str):
    """The record of a pin's capture (see ``_capture_records``), loading the
    capture first; ``None`` also when there is no capture."""
    get_pin_anim_cache(obj, vg_name)
    return capture_record(pin_anim_pc2_key(obj, vg_name))


def remove_pin_anim_pc2(obj, vg_name: str):
    """Delete a pin's PC2 file and drop its in-memory cache entry."""
    key = pin_anim_pc2_key(obj, vg_name)
    _discard_file(get_pc2_path(key))
    unload_pin_anim_cache(key)


def clear_all_pin_anim_animation(keep=frozenset()):
    """Delete every pin-deform PC2 file (but those named in *keep*) and clear
    their in-memory cache.

    Pin caches use a per-pin filename suffix, not a per-object key, so
    matching by suffix on disk catches every cache regardless of which
    pin authored it. Returns :func:`_clear_all_by_suffix`'s
    ``(deleted, failed)``; a file that stays keeps its in-memory cache.
    """
    gone, failed = _clear_all_by_suffix(PIN_DEFORM_SUFFIX + ".pc2", keep)
    stays = set(keep) | {name for name, _ in failed}
    for key in list(_pin_anim_cache):
        if os.path.basename(get_pc2_path(key)) not in stays:
            unload_pin_anim_cache(key)
    return gone, failed


# ---------------------------------------------------------------------------
# Save-post migration (temp → data/)
# ---------------------------------------------------------------------------


@bpy.app.handlers.persistent
def migrate_pc2_on_save(*_args):
    """Move PC2 files from temp dir to 'data/' next to .blend after first save.

    Called from a ``bpy.app.handlers.save_post`` handler.
    """
    import shutil
    from .fluid_cache import migrate_fluid_on_save
    from .statistics_cache import migrate_statistics_on_save

    from .uuid_registry import get_object_uuid

    blend_path = bpy.data.filepath
    if not blend_path:
        return
    # The files are about to move.
    cache_files.release_all()
    migrate_statistics_on_save()
    migrate_fluid_on_save()
    target_dir = get_pc2_dir()
    tmp_dir = os.path.realpath(unsaved_dir())
    # The pin-deform files of the temp folder, keyed by every "<uuid>__" they
    # can start with, sorted out on the first object that asks. The folder is
    # listed once: a listing per object made a save grow with objects times
    # files.
    pin_files = None
    tmp_files = os.listdir(tmp_dir) if os.path.isdir(tmp_dir) else []
    tmp_names = {name.lower() for name in tmp_files}

    def list_pin_files() -> dict:
        found: dict = {}
        for fname in tmp_files:
            if not fname.endswith(PIN_DEFORM_SUFFIX + ".pc2"):
                continue
            cut = fname.find("__")
            while cut >= 0:
                found.setdefault(fname[:cut], []).append(fname)
                cut = fname.find("__", cut + 1)
        return found

    def migrate_pin_deform(obj):
        # Pin-deform PC2: per-pin caches share the object's UUID prefix and
        # end with ``__pindeform.pc2``. Migrate every match for this object.
        nonlocal pin_files
        uid = get_object_uuid(obj)
        if not uid:
            return
        if pin_files is None:
            pin_files = list_pin_files()
        for fname in pin_files.get(uid, ()):
            pd_old = os.path.realpath(os.path.join(tmp_dir, fname))
            if not os.path.exists(pd_old):
                continue
            os.makedirs(target_dir, exist_ok=True)
            pd_new = os.path.join(target_dir, fname)
            if not same_file(pd_new, pd_old):
                shutil.move(pd_old, pd_new)
                load_pin_anim_cache(fname[:-len(".pc2")])

    # The caches share a folder, and asking for each of them held every save
    # for 0.1 s with 400 objects.
    in_tmp = functools.lru_cache(maxsize=None)(
        lambda folder: is_within(folder, tmp_dir))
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
            sd_old = os.path.join(tmp_dir, sd_name)
            if sd_name.lower() in tmp_names and os.path.exists(sd_old):
                sd_old = os.path.realpath(sd_old)
                os.makedirs(target_dir, exist_ok=True)
                sd_new = os.path.join(target_dir, sd_name)
                if not same_file(sd_new, sd_old):
                    shutil.move(sd_old, sd_new)
                    load_static_deform_cache(sd_key)
            migrate_pin_deform(obj)
            mod = obj.modifiers.get(MODIFIER_NAME)
            if mod is None:
                continue
            abs_path = os.path.realpath(bpy.path.abspath(mod.filepath))
            # Asked first: is_within looks at every folder above the file, for
            # every object at every save, and after the first save the temp
            # folder holds no cache of this file any more.
            if os.path.basename(abs_path).lower() not in tmp_names:
                continue
            if not in_tmp(os.path.dirname(abs_path)):
                continue
            if not os.path.exists(abs_path):
                continue
            os.makedirs(target_dir, exist_ok=True)
            filename = os.path.basename(abs_path)
            new_path = os.path.join(target_dir, filename)
            shutil.move(abs_path, new_path)
            note_moved_cache_file(abs_path, new_path)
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
            # A queued job's path follows the file, as the mesh caches' does.
            note_moved_cache_file(old_path, new_path)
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




@bpy.app.handlers.persistent
def note_save_target(filepath="", *_args):
    """``save_pre`` handler: remember where the file is and where it goes,
    and record on each curve the data folder its solve cache is in."""
    _capture_carry[:] = [(bpy.data.filepath, filepath)] if filepath else []
    if bpy.data.filepath:
        _record_cache_folders()


def solve_kept_elsewhere(obj) -> str:
    """Where *obj*'s solve cache is when it is not where it is read now, or "".

    A .blend renamed or copied leaves its caches in ``data/<old name>/`` until
    Migrate PC2 Cache moves them. A mesh's ContactSolverCache modifier still
    names the file there and plays it, and a curve records the folder
    (``CACHE_FOLDER_KEY``), while everything that reads a cache by its key
    (a bake, the curve player) looks in the current folder and finds
    nothing. Read-only: no UUID assigned, nothing renamed.
    """
    uid = object_pc2_key_readonly(obj)
    if not uid:
        return ""
    here = get_pc2_path(uid)
    if obj.type == "MESH":
        mod = obj.modifiers.get(MODIFIER_NAME)
        if mod is None or not mod.filepath:
            return ""
        # The path as the modifier writes it, asked of the file system: on
        # a volume that folds case, a folder renamed only in case is still
        # the one the bake reads, on Windows and macOS alike.
        played = os.path.normpath(bpy.path.abspath(mod.filepath))
        if same_file(played, here):
            return ""
        return played if os.path.isfile(played) else ""
    if obj.type in _HANDLER_PLAYED_TYPES:
        folder = obj.get(CACHE_FOLDER_KEY)
        if not folder or os.path.isfile(here):
            return ""
        there = os.path.join(
            os.path.dirname(get_pc2_dir()), folder, os.path.basename(here))
        return there if os.path.isfile(there) else ""
    return ""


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
               or not same_file(bpy.data.filepath, target_blend))
    if not source_blend and not is_copy:
        return  # the first save: migrate_pc2_on_save moves the temp files
    source_dir = pc2_dir_for(source_blend)
    target_dir = pc2_dir_for(target_blend)
    if same_file(source_dir, target_dir) or not os.path.isdir(source_dir):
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
        delete_cache_file(os.path.join(target_dir, name))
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


def answer_counts_for_record(state) -> bool:
    """Whether the connection's frame count is one to compare with the fetched
    frames of the scene whose addon state is *state*.

    The server's answer is of the connection's project. It is that scene's
    when the scene names that project, or holds frames fetched from it (its
    name field empty or refused since). Any other scene's project has its own
    frames, and comparing them reported frames as missing that are not, which
    blocked its bake and export with a Fetch All greyed there.
    """
    from .facade import communicator as com

    project = (com.project_name or "").strip()
    if (state.project_name or "").strip() == project:
        return True
    return bool(
        project
        and state.fetched_frame
        and state.fetched_frame[0].project == project
    )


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

        # The answer is of the connection's project; the record counted
        # against it is of the scene being rendered.
        state = get_addon_data(scene).state
        from . import solved_frames
        from .client import upload_mismatch

        if not answer_counts_for_record(state) or upload_mismatch(state):
            _render_job["warned"] = True
            return
        response = com.info.response
        remote_frames = int(response.get("frame", 0)) if response else 0
        record = state.sent_upload()
        if record and not (com.is_connected() and com.is_server_running()):
            # No server answers: what the last one said of this upload.
            remote_frames = solved_frames.last(
                record["project"], record["data"], record["param"])
        if remote_frames <= 0 or is_running(response):
            _render_job["warned"] = True
            return
        fetched = state.convert_fetched_frames_to_list()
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
        once(_popup)
    except Exception:
        pass
