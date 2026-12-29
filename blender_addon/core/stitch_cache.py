# File: stitch_cache.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a merge pair's stored stitch (``cross_stitch_json``) says, parsed once
# per stored string.
#
# A stitch over a large seam or two layered garments holds hundreds of
# thousands of rows. The panel's reason line, the viewport overlay and the
# post-snap join each need them, on every redraw, every object move and every
# fetched frame, and parsing the string takes on the order of a microsecond a
# byte. The string is the only input of everything kept here, so an entry
# holds it and answers only for the same string: a re-snap, an undo, a redo, a
# file load and an edit by a script are all a different string or the same one
# meaning the same thing.

import json

import numpy as np

from .stepped import drain

# Rows converted between two yields.
_CHUNK = 2000


class Stitch:
    """The parsed form of one stored stitch.

    ``error``: the parser's message when the string is not JSON, else None.
    ``is_object``, ``is_empty``: whether it parsed to a JSON object, and to an
    empty one. ``source_uuid``, ``target_uuid``, ``a_vert_count``,
    ``b_vert_count``: as stored. ``legacy_names``: whether it still names its
    objects, which the migration rewrites. ``source_points``, ``target_points``: how
    many points the SOLID placement recorded. ``has_ind``, ``has_w``: whether
    the two row lists are there at all. ``row_count``: how many index rows.
    ``shape``: ``"empty"``, ``"unequal"``, ``"malformed"`` or the row width.
    """

    def __init__(self):
        self.error = None
        self.is_object = False
        self.is_empty = True
        self.source_uuid = None
        self.target_uuid = None
        self.a_vert_count = None
        self.legacy_names = False
        self.b_vert_count = None
        self.source_points = 0
        self.target_points = 0
        self.has_ind = False
        self.has_w = False
        self.drawable = False
        self.row_count = 0
        # The layers of cloth over each row of a pleated seam, else None.
        self.layers = None
        self.shape = "empty"
        self._rows = None
        self._rows_error = None

    def rows(self):
        """``(sources, corners, weights)``: for every row that names a source
        vertex and a target triangle, the vertex, the three corners and their
        weights, as ``(N,)``, ``(N, 3)`` and ``(N, 3)`` arrays. Both layouts
        are read: the 6-wide one, whose target half is slots 3 to 5, and the
        4-wide one, slots 1 to 3."""
        if self._rows_error is not None:
            raise self._rows_error
        return self._rows


def _length(value) -> int:
    """``len`` of a parsed JSON value, 0 for one that has none."""
    return len(value) if isinstance(value, (list, dict, str)) else 0


def _shape(ind, w):
    """``Stitch.shape`` of two non-empty stored row values."""
    if not isinstance(ind, list) or not isinstance(w, list):
        return "malformed"
    if len(ind) != len(w):
        return "unequal"
    width = _length(ind[0])
    if width not in (4, 6) or any(
        _length(r) != width for r in ind
    ) or any(_length(r) != width for r in w):
        return "malformed"
    return width


def _row_steps(ind, w):
    """``Stitch.rows`` of the row lists, as steps."""
    sources: list = []
    corners: list = []
    weights: list = []
    count = min(len(ind), len(w))
    for start in range(0, count, _CHUNK):
        yield
        for row, weight in zip(ind[start:start + _CHUNK], w[start:start + _CHUNK]):
            if len(row) >= 6 and len(weight) >= 6:
                first = 3
            elif len(row) >= 4 and len(weight) >= 4:
                first = 1
            else:
                continue
            sources.append(int(row[0]))
            corners.append((int(row[first]), int(row[first + 1]),
                            int(row[first + 2])))
            weights.append((float(weight[first]), float(weight[first + 1]),
                            float(weight[first + 2])))
    arrays = []
    for values, shape, dtype in (
        (sources, (-1,), np.int64),
        (corners, (-1, 3), np.int64),
        (weights, (-1, 3), np.float64),
    ):
        yield
        arrays.append(np.array(values, dtype=dtype).reshape(shape))
    return tuple(arrays)


def facts_steps(data):
    """The :class:`Stitch` of the parsed JSON value *data*, as steps."""
    facts = Stitch()
    if not isinstance(data, dict):
        return facts
    facts.is_object = True
    facts.is_empty = not data
    facts.source_uuid = data.get("source_uuid")
    facts.target_uuid = data.get("target_uuid")
    facts.legacy_names = "source_name" in data or "target_name" in data
    facts.a_vert_count = data.get("a_vert_count")
    facts.b_vert_count = data.get("b_vert_count")
    facts.source_points = _length(data.get("source_points"))
    facts.target_points = _length(data.get("target_points"))
    ind, w = data.get("ind") or [], data.get("w") or []
    facts.has_ind = "ind" in data
    facts.has_w = "w" in data
    facts.drawable = bool(ind) and bool(w)
    facts.row_count = _length(ind)
    if isinstance(data.get("layers"), list):
        facts.layers = np.array(data["layers"], dtype=np.int64)
    if ind and w:
        facts.shape = _shape(ind, w)
        yield
        try:
            facts._rows = yield from _row_steps(ind, w)
        except (TypeError, ValueError, KeyError, IndexError, OverflowError) as e:
            facts._rows_error = e
    else:
        facts._rows = (np.empty(0, np.int64), np.empty((0, 3), np.int64),
                       np.empty((0, 3), np.float64))
    return facts


# slot -> (stored string, Stitch). A slot names one merge pair of one scene,
# so a re-snap replaces its entry rather than adding one.
_entries: dict = {}


def slot_of(scene, pair) -> tuple:
    return (scene.session_uid, pair.object_a_uuid, pair.object_b_uuid)


def stitch_of(slot, text: str) -> Stitch:
    """The :class:`Stitch` of the stored string *text* of the pair *slot*."""
    held = _entries.get(slot)
    if held is not None and held[0] == text:
        return held[1]
    try:
        data = json.loads(text)
    except ValueError as e:
        facts = Stitch()
        facts.error = str(e)
        facts._rows_error = e
    else:
        facts = drain(facts_steps(data))
    _entries[slot] = (text, facts)
    return facts


def keep(slot, text: str, facts: Stitch) -> None:
    """Take *facts* as the parsed form of *text*, for a writer that built
    both from the same value (:func:`facts_steps`)."""
    _entries[slot] = (text, facts)


def retain(slots) -> None:
    """Drop the entries of every pair not in *slots*."""
    for slot in [s for s in _entries if s not in slots]:
        del _entries[slot]


def clear() -> None:
    _entries.clear()
