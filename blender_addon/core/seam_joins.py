# File: seam_joins.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

# Seams that are sewn first and become one cloth once they have closed. The
# solver looks at them from the end of Sew First on, joins each stitch when its
# two ends have met, and reports those that have not, by seam.

import json
from functools import lru_cache

from . import sew_first

# Why a stitch has not become shared vertices, as the solver names it.
CAUSES = ("open", "unsound", "blocked")


@lru_cache(maxsize=8)
def _joined_rows(stitch: str) -> list:
    """``[[seam, rows], ...]`` of a pair's stitch. The panel asks at every redraw."""
    return json.loads(stitch).get("joined_rows", [])


def entries(scene) -> list:
    """``{"pair", "index", "seam", "rows"}`` of every seam that welds once
    closed, in the order in which their stitches are sent, before all others:
    the solver names a seam by its place there. *rows* are the seam's rows of
    the pair's stitch."""
    from ..mesh_ops.seam_ops import read_seams
    from ..models.groups import get_addon_data

    out = []
    for pair in get_addon_data(scene).state.merge_pairs:
        seams = read_seams(pair)
        if not pair.cross_stitch_json or not any(seam.get("joins") for seam in seams):
            continue
        for index, rows in _joined_rows(pair.cross_stitch_json):
            out.append({"pair": pair, "index": index, "seam": seams[index], "rows": rows})
    return out


def waits(scene, seam) -> bool:
    """Whether *seam* is to weld once closed while nothing says when that is:
    the seams close over the frames of Sew First, which is off."""
    return bool(seam.get("joins")) and not sew_first.frames(scene)


def report(scene, response) -> dict | None:
    """What the solver says of the seams that weld once closed: ``stitches``
    and ``joined``, how many there are and how many have become one, and
    ``seams``, one row for each seam with some left, ``{"objects", "name",
    "pair", "index", "stitches", "left"}``. *left* counts them by cause
    (``CAUSES``). A seam that was changed since the solver got it has None for
    *name*, *pair*, *index* and *stitches*. None before the solver has looked."""
    found = response.get("stitch_join")
    if found is None:
        return None
    sent, rows = entries(scene), []
    for left in found["left"]:
        place, counts = left["cross_stitch"], {cause: len(left[cause]) for cause in CAUSES}
        entry = sent[place] if place is not None and place < len(sent) else None
        if entry is not None and (
                sorted(left["objects"]) != sorted((entry["pair"].object_a, entry["pair"].object_b))
                or max(max(left[cause], default=-1) for cause in CAUSES) >= len(entry["rows"])):
            entry = None
        rows.append({
            "objects": list(left["objects"]),
            "name": entry["seam"]["name"] if entry else None,
            "pair": entry["pair"] if entry else None,
            "index": entry["index"] if entry else None,
            "stitches": len(entry["rows"]) if entry else None,
            "left": counts,
        })
    return {"stitches": found["stitches"], "joined": found["joined"], "seams": rows}
