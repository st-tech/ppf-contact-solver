# File: fluid_cache.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The fetched frames of the Fluid Simulator, kept beside the PC2 caches.

``<cache folder>/fluid_sim/`` holds

- ``fluid_sim.toml``: the simulators of the run the frames are of,
- ``fluid_<n>.bin``: solver frame ``n`` as the solver wrote it, for the Flow
  View (``fluid_frame``),
- ``surfaces.npz`` and ``surface_<n>.bin``: the triangles that block the air
  and where they are in solver frame ``n`` (``fluid_surface``).

A frame is received and checked on the fetch worker (:func:`stage`),
into files of the same folder that nothing reads yet. The main thread then only
renames them into place (:func:`commit`), at the moment the frame's vertices
are applied, so a frame whose fetch was dropped never shows. They are cleared,
cut at a resume and moved at a first save with the statistics.

FRAMES A LIVE FETCH SKIPPED. A run's live fetch takes the newest frame, so the
folder can miss some. The Flow View shows the nearest earlier frame and says
so (:func:`shown_frame`).
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import tomllib
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field

import bpy  # pyright: ignore
import numpy as np

from . import fluid_frame, fluid_surface
from .file_identity import same_file
from .pc2 import get_pc2_dir
from .unsaved_dir import unsaved_dir

FOLDER = "fluid_sim"
SCENE_FILENAME = "fluid_sim.toml"
SCENE_VERSION = 2
SURFACES_FILENAME = "surfaces.npz"

_FRAME_NAME = re.compile(r"fluid_(\d+)\.bin")
_SURFACE_NAME = re.compile(r"surface_(\d+)\.bin")
_STAGED = ".staged-"

# Held by another thread while it reads the files, and here while they are
# replaced or removed: Windows refuses that for a file that is open.
files_in_use = threading.Lock()

# Bumped whenever the files change. What was read from them is keyed on it.
_generation = 0
# Frames read for the overlay, newest last, by (folder, generation, frame).
_read: OrderedDict = OrderedDict()
_KEEP_READ = 3
# The generation that last put each frame in place.
_placed: dict = {}
# (folder, generation) and what it lists.
_listing: list = [None, None]
# (folder, generation) and what `signatures` answers.
_signatures: list = [None, []]


class FluidCacheError(RuntimeError):
    pass


@dataclass
class Sims:
    """The simulators of a run, by the index a frame names them with."""

    names: list
    cell_size: list
    air_density: list


@dataclass
class Staged:
    """One received frame, checked and waiting to be applied."""

    frame: int
    epoch: int
    scene: bytes
    path: str
    # The run's surfaces.npz, and the file with their place in this frame.
    surfaces: bytes = b""
    surface_path: str = ""


@dataclass
class Listing:
    """What the folder holds."""

    frames: list            # solver frames with a frame file, in order


def generation() -> int:
    """Changes whenever the fetched frames change."""
    return _generation


def _bump() -> None:
    global _generation
    _generation += 1
    _read.clear()


def directory() -> str:
    """The folder of the open file's fluid frames."""
    return os.path.join(get_pc2_dir(), FOLDER)


# ---------------------------------------------------------------------------
# The run's simulators
# ---------------------------------------------------------------------------


def decode_scene(blob: bytes) -> Sims:
    """The simulators a session's ``fluid_sim.toml`` lists."""
    try:
        data = tomllib.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise FluidCacheError(f"{SCENE_FILENAME} cannot be read: {e}") from e
    if data.get("version") != SCENE_VERSION:
        raise FluidCacheError(
            f"{SCENE_FILENAME} has version {data.get('version')!r}, "
            f"and this add-on reads {SCENE_VERSION}. Run the simulation again")
    sims = data.get("sim")
    if not isinstance(sims, list) or not sims:
        raise FluidCacheError(f"{SCENE_FILENAME} lists no simulator")
    try:
        return Sims(names=[str(s["name"]) for s in sims],
                    cell_size=[float(s["cell_size"]) for s in sims],
                    air_density=[float(s["air_density"]) for s in sims])
    except (KeyError, TypeError, ValueError) as e:
        raise FluidCacheError(f"{SCENE_FILENAME} is incomplete: {e!r}") from e


def load_scene() -> Sims | None:
    """The simulators of the fetched frames, or None when there are none."""
    key = ("scene", directory(), _generation)
    if key not in _read:
        path = os.path.join(directory(), SCENE_FILENAME)
        sims = None
        if os.path.exists(path):
            with open(path, "rb") as file:
                sims = decode_scene(file.read())
        _keep(key, sims)
    return _read[key]


def _keep(key, value):
    _read[key] = value
    _read.move_to_end(key)
    while len(_read) > _KEEP_READ:
        _read.popitem(last=False)


# ---------------------------------------------------------------------------
# On the fetch worker
# ---------------------------------------------------------------------------


def stage(folder: str, frame: int, epoch: int, scene: bytes, blob: bytes,
          surfaces=None, vert=None) -> Staged:
    """Check a received frame file and write it into *folder* under a name
    nothing reads yet. *surfaces* are the
    run's ``fluid_surface.Surfaces`` and *vert* all solver vertices in this
    frame. No Blender data is touched, so this runs on the fetch worker."""
    sims = decode_scene(scene)
    frames = fluid_frame.decode(blob, f"fluid_{frame}.bin")
    if sorted(f.sim_index for f in frames) != list(range(len(sims.names))):
        raise FluidCacheError(
            f"fluid_{frame}.bin holds simulators "
            f"{sorted(f.sim_index for f in frames)}, and the scene has {len(sims.names)}")
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, f"{_STAGED}{epoch}-{frame}")
    staged = Staged(frame=frame, epoch=epoch, scene=scene, path=base + ".bin")
    try:
        with open(staged.path, "wb") as file:
            file.write(blob)
        if surfaces is not None:
            points = surfaces.frame_bytes(vert, f"vert_{frame}.bin")
            staged.surfaces, staged.surface_path = surfaces.encoded, base + ".surface"
            with open(staged.surface_path, "wb") as file:
                file.write(points)
    except BaseException:
        discard(staged)
        raise
    return staged


def discard(staged: Staged) -> None:
    """Remove the files of a frame that will not be applied."""
    for path in (staged.path, staged.surface_path):
        if path:
            _remove(path)


def _remove(path: str) -> None:
    if os.path.lexists(path):
        os.remove(path)


def _names(folder: str) -> list:
    """The file names in *folder*, none before the first frame makes it."""
    return os.listdir(folder) if os.path.isdir(folder) else []


# ---------------------------------------------------------------------------
# On the main thread
# ---------------------------------------------------------------------------


def listing() -> Listing:
    """What the folder holds, read once per change of it."""
    key = (directory(), _generation)
    if _listing[0] != key:
        found = (_FRAME_NAME.fullmatch(name) for name in _names(key[0]))
        _listing[:] = [key, Listing(sorted(int(m[1]) for m in found if m))]
    return _listing[1]


def commit(staged: Staged) -> None:
    """Put a staged frame in place."""
    folder = directory()
    install_scene(staged.scene, staged.surfaces)
    os.makedirs(folder, exist_ok=True)
    n = staged.frame
    with files_in_use:
        _place(staged.path, os.path.join(folder, f"fluid_{n}.bin"))
        if staged.surface_path:
            _place(staged.surface_path, os.path.join(folder, f"surface_{n}.bin"))
    _bump()
    _placed[n] = _generation


def _place(source: str, target: str) -> None:
    """Move a staged file into place. The file may have been saved under
    another folder since the frame was staged."""
    if os.path.dirname(source) == os.path.dirname(target):
        os.replace(source, target)
    else:
        shutil.move(source, target)


def _held(name: str) -> bytes:
    """What the folder's file *name* holds, b"" where there is none."""
    path = os.path.join(directory(), name)
    if not os.path.exists(path):
        return b""
    with open(path, "rb") as file:
        return file.read()


def install_scene(blob: bytes, surfaces: bytes = b"") -> None:
    """Take *blob* as the simulators of the frames to come, and *surfaces* as
    what blocks their air. Frames of a run with others are dropped, as the
    statistics' are; those fetched before the surfaces were kept stay."""
    held = _held(SURFACES_FILENAME)
    same = _held(SCENE_FILENAME) == blob
    if same and held == surfaces:
        return
    if not same or held:
        clear_fluid_cache(keep_staged=True)
    os.makedirs(directory(), exist_ok=True)
    for name, data in ((SCENE_FILENAME, blob), (SURFACES_FILENAME, surfaces)):
        if data:
            path = os.path.join(directory(), name)
            with open(path + ".tmp", "wb") as file:
                file.write(data)
            os.replace(path + ".tmp", path)
    _bump()


def load_surfaces(folder: str) -> fluid_surface.Surfaces | None:
    """The blocking triangles of the frames in *folder*, or None for frames
    fetched before they were kept. Callable from any thread."""
    path = os.path.join(folder, SURFACES_FILENAME)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as file:
        return fluid_surface.decode(file.read(), SURFACES_FILENAME)


def signatures() -> list:
    """``(solver frame, mark)`` of each fetched frame in order. The mark is
    another when its files are, and None without the place of the surfaces."""
    folder = directory()
    key = (folder, _generation)
    if _signatures[0] != key:
        rows = []
        for n in listing().frames:
            air = os.stat(os.path.join(folder, f"fluid_{n}.bin"))
            place = surface_file(folder, n)
            mark = None
            if os.path.exists(place):
                its = os.stat(place)
                mark = air.st_mtime_ns, air.st_size, its.st_mtime_ns, its.st_size
            rows.append((n, mark))
        _signatures[:] = [key, rows]
    return _signatures[1]


def surface_file(folder: str, frame: int) -> str:
    return os.path.join(folder, f"surface_{frame}.bin")


def shown_frame(solver_frame: int) -> int | None:
    """The fetched frame to show at *solver_frame*: it, or the nearest earlier
    one, or None before the first."""
    frames = listing().frames
    at = bisect_right(frames, solver_frame)
    return frames[at - 1] if at else None


def load_frame(frame: int) -> list:
    """The simulators' air in the fetched solver *frame*."""
    key = (directory(), _generation, frame)
    if key not in _read:
        _keep(key, fluid_frame.read(os.path.join(directory(), f"fluid_{frame}.bin")))
    else:
        _read.move_to_end(key)
    # Only the frame asked for keeps its coarse copy: playing would hold one of
    # each frame kept.
    for other, frames in _read.items():
        if other != key and isinstance(frames, list):
            for f in frames:
                f._coarse = None
    return _read[key]


@dataclass
class Extent:
    """What all fetched frames of one simulator span together."""

    lower: object = None
    upper: object = None
    tops: dict = field(default_factory=dict)
    # The last frame's, with the largest values and the sums of all of them.
    work: fluid_frame.Work = fluid_frame.Work()
    # Of its shown blocks, by level.
    cell: float = 0.0
    by_level: object = None
    _last: int = -1


_extents: list = [None, {}, set()]


def extents() -> dict:
    """:class:`Extent` of every simulator over all fetched frames, by index.
    Only the headers are read, each once."""
    folder = directory()
    held = listing().frames
    key = (folder, _cleared)
    if _extents[0] != key or not _extents[2] <= set(held):
        _extents[:] = [key, {}, set()]
    _, found, done = _extents
    for frame in held:
        if frame in done:
            continue
        heads = fluid_frame.read_heads(os.path.join(folder, f"fluid_{frame}.bin"))
        # Only what was read is done: a file that cannot be is asked again.
        done.add(frame)
        for head in heads:
            e = found.setdefault(head.sim_index, Extent())
            for name, value in (("speed", head.max_speed), ("pressure", head.max_abs_pressure)):
                e.tops[name] = max(e.tops.get(name, 0.0), value)
            old, new = e.work, head.work
            late = new if frame > e._last else old
            e.work = late._replace(
                most_iterations=max(old.most_iterations, new.most_iterations),
                most_residual=max(old.most_residual, new.most_residual),
                cut_short=old.cut_short + new.cut_short)
            if frame > e._last:
                e._last, e.cell = frame, head.cell
                e.by_level = np.bincount(head.blocks[:, 3])
            box = head.bounds()
            if box is not None:
                e.lower = box[0] if e.lower is None else np.minimum(e.lower, box[0])
                e.upper = box[1] if e.upper is None else np.maximum(e.upper, box[1])
    return found


# Bumped when frames are removed or replaced by another run's.
_cleared = 0


def frame_version(frame: int) -> tuple:
    """Changes when *frame*'s own file may hold other air. Frames fetched
    beside it change ``generation`` and leave this."""
    return _cleared, _placed.get(frame, 0)


def drop_frames_after(solver_frame: int) -> None:
    """Remove every frame after *solver_frame*: a resumed run writes them
    anew."""
    global _cleared
    held = listing()
    gone = [f for f in held.frames if f > solver_frame]
    if not gone:
        return
    with files_in_use:
        for f in gone:
            _remove(os.path.join(directory(), f"fluid_{f}.bin"))
            _remove(surface_file(directory(), f))
    _cleared += 1
    _bump()


def clear_fluid_cache(*, keep_staged: bool = False) -> None:
    """Remove every fetched frame of the open file."""
    global _cleared
    with files_in_use:
        for name in _names(directory()):
            path = os.path.join(directory(), name)
            if (name in (SCENE_FILENAME, SURFACES_FILENAME) or _FRAME_NAME.fullmatch(name)
                    or _SURFACE_NAME.fullmatch(name)
                    or (name.startswith(_STAGED) and not keep_staged)):
                _remove(path)
    _cleared += 1
    _bump()


@bpy.app.handlers.persistent
def forget_on_load(*_args):
    """``load_post`` handler: another file's frames."""
    follow_moved_folder()


def _handlers():
    return ((bpy.app.handlers.load_post, forget_on_load),)


def register_handlers() -> None:
    unregister_handlers()
    for rows, handler in _handlers():
        rows.append(handler)


def unregister_handlers() -> None:
    # By name: a reload leaves the handlers of the module it replaced.
    for rows, handler in _handlers():
        for old in [h for h in rows if getattr(h, "__name__", "") == handler.__name__
                    and getattr(h, "__module__", "") == handler.__module__]:
            rows.remove(old)


def migrate_fluid_on_save() -> None:
    """Move an unsaved session's frames beside the file it was saved to, by
    the rules of ``migrate_statistics_on_save``."""
    global _cleared
    target = directory()
    source = os.path.join(unsaved_dir(), FOLDER)
    if same_file(os.path.dirname(target), os.path.dirname(source)) or not os.path.isdir(source):
        return
    # A file that already keeps frames of its own is not the one the unsaved
    # session's belong to.
    if os.path.exists(os.path.join(target, SCENE_FILENAME)):
        return
    os.makedirs(target, exist_ok=True)
    with files_in_use:
        for name in os.listdir(source):
            # A frame still being fetched is moved as it is applied (`_place`).
            if not name.startswith(_STAGED):
                shutil.move(os.path.join(source, name), os.path.join(target, name))
    _cleared += 1
    _bump()


def follow_moved_folder() -> None:
    """The cache folder was renamed or copied to the open file's: read the
    frames there."""
    global _cleared
    _cleared += 1
    _bump()
