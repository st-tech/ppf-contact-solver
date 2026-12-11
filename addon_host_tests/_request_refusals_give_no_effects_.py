"""A request the reducer refuses gives no effects.

The facade reads a request as accepted when its event's transition gives any
effect (``Engine.tick``), so an arm that refuses a request with only a log
line reads as accepted: an empty-payload Transfer was reported sent and its
landing hook waited for an upload that never left. This walks every match arm
of ``transition`` on a ``*Requested`` event and fails on a return of the
unchanged state with nothing but ``DoLog`` effects. A Connect refusal is the
one exception: no caller reads a Connect's answer, and its log is how the
ignored click is reported.
"""
import ast
import pathlib

TRANSITIONS = pathlib.Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "transitions.py"
ALLOWED = {"ConnectRequested"}


def _offenders():
    src = TRANSITIONS.read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = []
    for case in (n for n in ast.walk(tree) if isinstance(n, ast.match_case)):
        pat = case.pattern
        while isinstance(pat, ast.MatchAs) and pat.pattern is not None:
            pat = pat.pattern
        pats = pat.patterns if isinstance(pat, ast.MatchOr) else [pat]
        names = {p.cls.id for p in pats if isinstance(p, ast.MatchClass) and isinstance(p.cls, ast.Name)}
        names = {n for n in names if n.endswith("Requested")} - ALLOWED
        if not names:
            continue
        for node in (n for s in case.body for n in ast.walk(s)):
            if not (isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple)
                    and len(node.value.elts) == 2):
                continue
            first, effects = node.value.elts
            if (isinstance(first, ast.Name) and first.id == "state"
                    and isinstance(effects, ast.List) and effects.elts
                    and all(isinstance(e, ast.Call) and getattr(e.func, "id", "") == "DoLog"
                            for e in effects.elts)):
                found.append((sorted(names), node.lineno))
    return found


def test_no_request_is_refused_with_only_a_log():
    assert _offenders() == [], _offenders()


def test_the_check_sees_a_log_only_refusal(tmp_path, monkeypatch):
    global TRANSITIONS
    fake = tmp_path / "transitions.py"
    fake.write_text(
        "def transition(state, event):\n"
        "    match event:\n"
        "        case BuildPipelineRequested(data=d):\n"
        "            if not d:\n"
        "                return state, [DoLog('no payload')]\n"
        "            return state, []\n", encoding="utf-8")
    saved = TRANSITIONS
    TRANSITIONS = fake
    try:
        assert _offenders() == [(["BuildPipelineRequested"], 5)]
    finally:
        TRANSITIONS = saved
