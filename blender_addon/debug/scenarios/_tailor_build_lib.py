# File: scenarios/_tailor_build_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Building a tailor example and reading back what it is made of, for the
# scenarios that build one twice and ask for the same scene. ``BUILDING`` is
# driver source: it needs ``bpy`` and nothing else of the rig.

from __future__ import annotations

import importlib
import os

from . import REPO_ROOT_POSIX
from .bl_blender_examples import _DRIVER_BODY as _EXAMPLES_BODY

# The small sizes the solving sweep uses, read from it so the two never drift apart.
_ARGS = _EXAMPLES_BODY[_EXAMPLES_BODY.index("ARGS = {"):]
_ARGS = _ARGS[:_ARGS.index("\n}\n") + 3]

# Seconds of one build on a 32-vCPU CPU box. A script that is not listed counts
# as DEFAULT_COST.
_COST = {
    "tailor-overalls": 36, "tailor-jeans": 26, "tailor-apron": 25, "tailor-shirt": 23, "tailor-pleated-skirt": 23,
    "tailor-pencil-skirt": 22, "tailor-jacket": 21, "tailor-circle-skirt": 18, "tailor-dress": 18,
    "tailor-umbrella": 2, "tailor-vest": 18, "tailor-skirt": 18, "tailor-trousers": 15,
    "tailor-closed-tube": 1, "tailor-side-seam": 1, "tailor-sleeve-cap": 1,
}
DEFAULT_COST = 12


def stems(posed_only: bool) -> list[str]:
    """Every tailor example, or only those that read a pose: they dress a figure, or
    have their pieces arranged round something."""
    folder = os.path.join(REPO_ROOT_POSIX, "examples", "blender")
    names = sorted(f[:-3] for f in os.listdir(folder) if f.startswith("tailor-") and f.endswith(".py"))
    if not posed_only:
        return names
    return [n for n in names if any(word in open(os.path.join(folder, n + ".py"), encoding="utf-8").read()
                                    for word in ("def build_body(", ".arrange_on("))]


def share(names: list[str], shard: tuple[int, int]) -> list[str]:
    """What share ``i`` of ``n`` builds: the dearest first, each to the share that holds least so far."""
    index, count = shard
    bins, load = [[] for _ in range(count)], [0] * count
    for name in sorted(names, key=lambda s: (-_COST.get(s, DEFAULT_COST), s)):
        lightest = load.index(min(load))
        bins[lightest].append(name)
        load[lightest] += _COST.get(name, DEFAULT_COST)
    return sorted(bins[index])


def in_no_part(base: str, names: list[str]) -> list[str]:
    """The examples that none of the registered parts of scenario *base* builds."""
    from . import REGISTRY
    parts = [k for k in REGISTRY if k.startswith(base)]
    built = [n for k in parts for n in share(names, importlib.import_module(f".{k}", __package__).SHARD)]
    return sorted(set(names) - set(built))


BUILDING = r"""
import glob
import hashlib
import importlib.util
import os

import bpy
import numpy as np

FRAMES = 10
RUMBA = ""
""" + _ARGS + r"""
# These two search the figure for every point of every seam, which is most of their
# time: half the size takes half as long, and they cut from the same figure and tee.
ARGS["tailor-overalls"] = {"n": 16}
ARGS["tailor-jeans"] = {"n": 14}

def scripts(root):
    return sorted(glob.glob(os.path.join(root, "examples", "blender", "tailor-*.py")))


def empty():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def build(path, frame=1):
    bpy.context.scene.frame_set(frame)
    stem = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location("rig_build_" + stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build(**ARGS.get(stem, {}))


def digest(items, attribute, width, kind=np.float32):
    out = np.empty(width * len(items), dtype=kind)
    items.foreach_get(attribute, out)
    return hashlib.sha256(out.tobytes()).hexdigest()[:16]


def scene():
    # name -> what the object is made of, each part as a digest, bit for bit
    out = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            out[obj.name] = {"type": obj.type}
            continue
        mesh = obj.data
        parts = {"vertices": len(mesh.vertices), "co": digest(mesh.vertices, "co", 3),
                 "corners": digest(mesh.loops, "vertex_index", 1, np.int32),
                 "faces": digest(mesh.polygons, "loop_start", 1, np.int32)}
        for layer in mesh.uv_layers:
            parts["uv " + layer.name] = digest(layer.uv, "vector", 2)
        if mesh.shape_keys:
            for block in mesh.shape_keys.key_blocks:
                parts["key " + block.name] = digest(block.data, "co", 3)
        out[obj.name] = parts
    return out


def compare(one, two, first="the first", second="the second"):
    bad = {}
    for name in sorted(set(one) | set(two)):
        a, b = one.get(name), two.get(name)
        if a is None or b is None:
            bad[name] = "only in " + (first if b is None else second)
        elif a != b:
            bad[name] = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    return bad
"""
