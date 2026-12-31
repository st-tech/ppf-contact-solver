# File: _delete_refused_and_fetch_refused_leave_nothing_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two operators acted on a request before knowing it was taken up:
#  * Delete Remote Data waited only for the answer that says the data is
#    gone, so a refused delete ran its modal to the timeout and reported
#    "Operation timed out" instead of the refusal;
#  * Fetch All keyed every object's shape as frame 1 before asking, so a
#    fetch the reducer refused left those keys behind.
# The operators need Blender's UI classes, so these read the source.

from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "solver.py").read_text(encoding="utf-8")


def _body(name):
    start = SRC.index(f"class {name}(")
    nxt = SRC.find("\nclass ", start + 1)
    return SRC[start:nxt if nxt > 0 else len(SRC)]


def test_a_refused_delete_ends_its_modal_and_reports_the_refusal():
    body = _body("SOLVER_OT_DeleteRemoteData")
    assert "return not com.busy()" in body and "com.server_error" in body
    assert "_seen_busy" not in body
    assert "def on_complete" in body and "!= \"NO_DATA\"" in body


def test_fetch_all_keys_the_shapes_only_after_the_fetch_is_taken_up():
    ex = SRC[SRC.index("def _request_fetch("):SRC.index("class SOLVER_OT_FetchData(")]
    # A mesh's shape is not copied for a Fetch All (a curve's is restored in
    # place), so the one call that keys stands after the request is taken up.
    assert ex.index("com.fetch(") < ex.index("return False") < ex.index("prepare_animation_targets(")
    body = _body("SOLVER_OT_FetchData")
    assert "com.fetch(" not in body and "prepare_animation_targets(" not in body
    assert "apply_animation_targets(" not in ex + body
