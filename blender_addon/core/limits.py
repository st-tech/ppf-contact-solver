# File: limits.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Limits the solver enforces, mirrored where the add-on needs them before a
connection exists.

The add-on never imports the frontend, so it cannot read these off the solver's
own registry when it registers its properties. Each value here is a COPY of one
defined in ``crates/ppf-cts-core/src/datamodel/params.rs``, and
``addon_host_tests`` hold the two equal, so the copy cannot drift.
"""

from ..i18n.text import iface_

# The largest step size (seconds) the solver accepts, `MAX_STEP_SIZE` in the
# core's parameter registry, which says why the limit exists.
MAX_STEP_SIZE = 0.02


def step_size_refusal(dt, where=None):
    """The sentence a refused step size is reported with, or None when it is
    within the limit. A NaN is refused as well."""
    if dt > 0.0 and dt <= MAX_STEP_SIZE:
        return None
    if where is None:
        where = iface_("The Step Size")
    return (
        iface_(
            "{where} is {value:g} s; the solver accepts at most {limit:g} s and "
            "refuses a larger step rather than taking it"
        ).format(where=where, value=dt, limit=MAX_STEP_SIZE)
    )


# The last frame a Blender timeline can hold: ``Scene.frame_end``'s hard max
# (Blender's MAXFRAME). The Frame Count and Starting Frame fields stop here,
# since every output frame lands on a Blender frame; bl_mcp_unbounded_sizes
# holds the copy to Blender's own value.
MAX_TIMELINE_FRAME = 1_048_574


# The most rows one get_object_vertices call lists. A row is about 95 bytes of
# JSON, so a page is about 1 MB; a larger set is read page by page with offset,
# and count and centroid cover every matching vertex on any page. Unbounded, one
# call on a million-vertex mesh built a 187 MB reply on Blender's main thread.
MAX_VERTEX_ROWS = 10_000

# The most samples one get_object_statistics_series call lists. A sample is
# about 70 bytes of JSON, sent twice in a reply, so a page is about 1.4 MB. A
# run's cache holds a sample per solver frame; a 300 000 frame cache answered
# with a 41 MB reply built in one go on Blender's main thread. A longer series
# is read page by page with offset, and matching_count covers every sample.
MAX_SAMPLE_ROWS = 10_000


def frame_past_timeline_refusal(name: str, frame: int):
    """The sentence a frame past the timeline's last is refused with, or None.

    Every Blender frame a tool takes (a key, a window end, a checkpoint, a
    statistics frame) stops here, as the property it lands on does: no solve
    reaches a later frame, and the panel, keying or adding at the current
    frame, cannot produce one.
    """
    if int(frame) <= MAX_TIMELINE_FRAME:
        return None
    # MCP's own refusal, in English as every tool reply is.
    return (
        f"{name} {frame} is past frame {MAX_TIMELINE_FRAME}, the last frame "
        f"Blender's timeline holds; give a frame up to {MAX_TIMELINE_FRAME}"
    )


def frame_range_refusal(start: int, count: int):
    """The sentence a solve whose last frame lies past the timeline's last is
    refused with, or None.

    Frame Count and Starting Frame each stop at MAX_TIMELINE_FRAME, but their
    sum can pass it, and the timeline, which follows the solve by setting its
    end frame, stores the nearest frame it has for one past its last: the
    solve would run on frames the timeline does not show. Transfer refuses
    such a range (panel and MCP alike) and set_scene_parameters refuses
    leaving one.
    """
    last = int(start) + int(count) - 1
    if last <= MAX_TIMELINE_FRAME:
        return None
    return (
        iface_(
            "The simulation would end on frame {last}, past the last frame "
            "Blender's timeline holds ({last_frame}); start at frame {start} with "
            "at most {most} frames, or start earlier"
        ).format(
            last=last,
            last_frame=MAX_TIMELINE_FRAME,
            start=start,
            most=MAX_TIMELINE_FRAME - int(start) + 1,
        )
    )

# The largest Clearance of Resolve Intersections and Resolve All
# Intersections, in multiples of an object's contact gap: the slider's own
# range. The setting is a contact-scale margin (the solver's barrier engages
# at the contact gap), and its size drives the work twice. The rigid pass,
# when a pair is left, repeats the whole run at half the clearance down to
# what single precision resolves, so each doubling adds a run: 2**63 blocked
# an MCP call for 51 s, and on two cubes its margin overflowed and the run
# reported no overlap at all. The shell pass swells every surface by half the
# clearance and works through every triangle pair inside that margin, so its
# cost grows with the margin against the triangle size. Measured on two
# overlapping cubes under a 10 x 10 sheet: 1 to 7 s at 10, 10 to 23 s at 100,
# 248 s at 1000.
MAX_INTERSECTION_CLEARANCE = 10.0

# The most interior points TetGen may add to one SOLID mesh,
# ``MAX_TETGEN_STEINER_POINTS`` in ``frontend/_mesh_.py``, which says why the
# bound exists. A build that needs more is refused there; the add-on only
# states it, in the Min Radius-Edge Ratio and Max Tet Volume descriptions and
# set_object_tet_settings.
MAX_TETGEN_STEINER_POINTS = 100_000

# The most values get_node_maps returns per object and map.
MAX_MAP_VALUES = 10000
