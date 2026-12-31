# File: manifest.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Project manifest: a single JSON document at the project root that
# describes what the addon knows about this project — addon version,
# profile schema version, last session id, and an inventory of PC2
# cache files with their sha256 and frame count.
#
# Purpose:
#   * Detect orphaned PC2 files (on disk but not referenced by any
#     active object UUID) so they can be cleaned up or flagged.
#   * Detect schema-version mismatches after an addon upgrade and
#     route through a migration function.
#   * Reconcile on reconnect: compare ``last_session_id`` with what
#     the remote still has running.
#
# A missing manifest is the modelled "none" (lazily created on first
# save).  One that exists and cannot be read, parsed or written, or a
# cache file whose header cannot be read, is a ManifestError naming the
# file and the cause.

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import asdict, dataclass, field
from typing import Optional

MANIFEST_FILENAME = ".manifest.json"
MANIFEST_SCHEMA_VERSION = 1


class ManifestError(RuntimeError):
    """A manifest, or a file it inventories, that cannot be read or written."""


@dataclass
class PC2Entry:
    """One row per cached PC2 file."""
    object_uuid: str = ""
    filename: str = ""           # basename only
    sha256: str = ""
    frame_count: int = 0
    size_bytes: int = 0


@dataclass
class ProjectManifest:
    """The complete manifest document.

    Versions: ``schema_version`` tracks the shape of this document;
    ``addon_version`` records the addon release that last wrote it.
    """

    schema_version: int = MANIFEST_SCHEMA_VERSION
    addon_version: str = ""
    last_session_id: str = ""
    last_write_utc: float = 0.0
    pc2_entries: list[PC2Entry] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ProjectManifest":
        """Every field is required: a record that lacks one or holds the
        wrong type raises ManifestError."""
        if not isinstance(data, dict):
            raise ManifestError(
                f"a manifest is a JSON object, not {type(data).__name__}"
            )
        try:
            entries = [PC2Entry(**e) for e in data["pc2_entries"]]
            return cls(
                schema_version=int(data["schema_version"]),
                addon_version=str(data["addon_version"]),
                last_session_id=str(data["last_session_id"]),
                last_write_utc=float(data["last_write_utc"]),
                pc2_entries=entries,
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ManifestError(
                f"a manifest field is missing or malformed: {e!r}"
            ) from e


def manifest_path_for(blend_path: str) -> Optional[str]:
    """Resolve the manifest path next to a .blend file.

    Returns ``None`` when ``blend_path`` is empty (unsaved scene).
    """
    if not blend_path:
        return None
    return os.path.join(os.path.dirname(blend_path), MANIFEST_FILENAME)


def load_manifest(blend_path: str) -> Optional[ProjectManifest]:
    """Read the manifest next to *blend_path*.  Returns None when there is
    none (an unsaved scene, or no manifest written yet); a manifest that
    exists and cannot be read or parsed raises ManifestError."""
    path = manifest_path_for(blend_path)
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise ManifestError(f"cannot read the manifest {path}: {e}") from e
    try:
        return ProjectManifest.from_dict(data)
    except ManifestError as e:
        raise ManifestError(f"the manifest {path}: {e}") from e


def save_manifest(blend_path: str, manifest: ProjectManifest) -> None:
    """Atomically write the manifest next to *blend_path*.  No-op when the
    scene isn't saved yet; a failed write raises ManifestError."""
    import tempfile
    import time

    path = manifest_path_for(blend_path)
    if not path:
        return
    manifest.last_write_utc = time.time()
    payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True)
    # Temp-file + rename for atomicity — a partial write leaves the old
    # manifest intact.
    dir_ = os.path.dirname(path) or "."
    try:
        fd, tmp = tempfile.mkstemp(dir=dir_, prefix=".manifest.", suffix=".tmp")
    except OSError as e:
        raise ManifestError(f"cannot write the manifest {path}: {e}") from e
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, path)
    except OSError as e:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise ManifestError(f"cannot write the manifest {path}: {e}") from e


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """Compute the sha256 of a file.  A file that cannot be read raises
    ManifestError."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                buf = f.read(chunk_size)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    except OSError as e:
        raise ManifestError(f"cannot read {path}: {e}") from e


# A file this small takes less time to read than to hand to another thread and
# back: a thousand of them were slower side by side than one after another.
_READ_IN_PLACE_BYTES = 128 << 10


def _read_pc2_file(path: str) -> tuple[int, int, str]:
    """``(frame count, size, sha256)`` of the PC2 file at *path*."""
    from .pc2 import read_pc2_frame_count

    try:
        frame_count = int(read_pc2_frame_count(path))
        size_bytes = os.path.getsize(path)
    except (OSError, ValueError, TypeError, struct.error) as e:
        raise ManifestError(f"cannot read the PC2 header of {path}: {e}") from e
    return frame_count, size_bytes, sha256_file(path)


def build_pc2_inventory(pc2_dir: str, active_uuids: set[str]) -> list[PC2Entry]:
    """Scan *pc2_dir* and return one PC2Entry per UUID-named .pc2 file.

    ``active_uuids`` is used only to set ``PC2Entry.object_uuid`` when
    the filename matches; files present on disk but not in the set
    are still included so the caller can decide to prune or adopt.
    """
    if not pc2_dir or not os.path.isdir(pc2_dir):
        return []
    with os.scandir(pc2_dir) as found:
        names = sorted(
            (item.name, item.stat().st_size) for item in found
            if item.name.endswith(".pc2") and item.is_file())
    # The save waits for this and the files are gigabytes of fetched frames,
    # so the large ones are read side by side (hashing releases the GIL), and
    # the small ones after them.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        large = {
            name: pool.submit(_read_pc2_file, os.path.join(pc2_dir, name))
            for name, size in names if size >= _READ_IN_PLACE_BYTES}
    # In the order of the names, so the first file that fails is the one named.
    read = [
        large[name].result() if name in large
        else _read_pc2_file(os.path.join(pc2_dir, name))
        for name, _ in names]
    entries: list[PC2Entry] = []
    for (name, _), (frame_count, size_bytes, sha256) in zip(names, read):
        # Recover the owning UUID for all three namespaces: plain
        # ``<uuid>``, static-deform ``<uuid>_staticdeform``, and
        # pin-deform ``<uuid>__<vg>__pindeform``.  A uuid4 string has no
        # underscores, so the first underscore always immediately follows
        # the 36-char UUID; splitting on it yields the owner in every case
        # (and stays correct even when a sanitized vertex-group name
        # contains underscores).
        owner = name[:-4].split("_", 1)[0]
        entries.append(PC2Entry(
            object_uuid=owner if owner in active_uuids else "",
            filename=name,
            sha256=sha256,
            frame_count=frame_count,
            size_bytes=size_bytes,
        ))
    return entries


def find_orphan_pc2(manifest: Optional[ProjectManifest], active_uuids: set[str]) -> list[str]:
    """Return filenames listed in the manifest whose object_uuid is
    no longer in the active set."""
    if manifest is None:
        return []
    return [
        e.filename for e in manifest.pc2_entries
        if e.object_uuid and e.object_uuid not in active_uuids
    ]


def _collect_active_uuids() -> set[str]:
    """Union of every UUID referenced by an active group's assigned_objects."""
    import bpy  # pyright: ignore
    from ..models.groups import (
        has_addon_data,
        iterate_active_object_groups,
    )
    uuids: set[str] = set()
    for scene in bpy.data.scenes:
        if not has_addon_data(scene):
            continue
        for group in iterate_active_object_groups(scene):
            for obj_ref in group.assigned_objects:
                if obj_ref.uuid:
                    uuids.add(obj_ref.uuid)
    return uuids


def _current_addon_version() -> str:
    """Addon version as a dotted string (e.g. '1.0.0').

    Reads the manifest TOML at the addon root, which is the source of
    truth for the addon version under Blender 5+.  A file that cannot be
    read, or that holds no version, raises ManifestError.
    """
    import tomllib  # Python 3.11+, ships with Blender 5
    from pathlib import Path
    manifest_path = Path(__file__).resolve().parent.parent / "blender_manifest.toml"
    try:
        with manifest_path.open("rb") as f:
            return str(tomllib.load(f)["version"])
    except (OSError, tomllib.TOMLDecodeError, KeyError) as e:
        raise ManifestError(
            f"cannot read the addon version from {manifest_path}: {e!r}"
        ) from e


def write_manifest_now() -> Optional[ProjectManifest]:
    """Build and save a manifest for the currently-open .blend.

    Returns the manifest that was written, or None when the scene
    isn't saved yet (no anchor path).
    """
    import bpy  # pyright: ignore

    blend_path = bpy.data.filepath
    if not blend_path:
        return None

    from .pc2 import get_pc2_dir
    pc2_dir = get_pc2_dir()
    active_uuids = _collect_active_uuids()
    entries = build_pc2_inventory(pc2_dir, active_uuids)

    from .facade import communicator
    sid = communicator.session_id or communicator.last_saved_session_id() or ""

    manifest = ProjectManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        addon_version=_current_addon_version(),
        last_session_id=sid,
        pc2_entries=entries,
    )
    save_manifest(blend_path, manifest)
    return manifest


def reconcile_on_load() -> None:
    """Called from load_post.  Logs orphan-PC2 and version drift info.

    A manifest that cannot be read raises ManifestError.
    """
    import bpy  # pyright: ignore
    from ..models.console import console

    blend_path = bpy.data.filepath
    if not blend_path:
        return

    manifest = load_manifest(blend_path)
    if manifest is None:
        return

    addon_version = _current_addon_version()
    if manifest.addon_version and manifest.addon_version != addon_version:
        console.write(
            f"[manifest] opened with addon {addon_version}, was last "
            f"written by {manifest.addon_version}"
        )

    active = _collect_active_uuids()
    orphans = find_orphan_pc2(manifest, active)
    if orphans:
        console.write(
            f"[manifest] {len(orphans)} orphan PC2 file(s) on disk: "
            f"{', '.join(orphans[:5])}"
            + ("..." if len(orphans) > 5 else "")
        )
