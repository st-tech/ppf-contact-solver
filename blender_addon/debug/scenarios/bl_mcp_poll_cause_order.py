# File: scenarios/bl_mcp_poll_cause_order.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The cause a refused solver tool names (``poll_cause``), branch by branch and
# in the order the panel's polls test them.
#
# A stand-in operator class and a stand-in connection state (the communicator's
# own readers, patched for the scenario) drive each branch, so nothing is
# connected, built or solved.
#
#   A. the operator's own reason (poll_message_set) comes first, whatever
#      else is wrong, and the last one it set is the one told; the hook it
#      lent is taken back, and an operator that has a hook of its own is
#      asked as it is.
#   B. no connection, then no server (only for a button that looks at it),
#      then a request in flight, then a staged encode, then another project's
#      run, then a busy status (unless the action needs a run), then a status
#      the action does not accept, then the operator's own needs, in order.
#   C. each cause is only told while it holds: with every condition clear the
#      cause is the empty text, and a need that is true names nothing.
#   D. connected=False asks only the operator's own message and needs.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: reads and patches the communicator's readers; no window or GL.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback
import types

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

cls = None
saved = {}
try:
    dh = DriverHelpers(pkg, result)
    sim = __import__(pkg + ".mcp.handlers.simulation", fromlist=["x"])
    client = __import__(pkg + ".core.client", fromlist=["x"])
    protocol = __import__(pkg + ".core.protocol", fromlist=["x"])
    enc = __import__(pkg + ".core.encode_progress", fromlist=["x"])
    com, RS = client.communicator, client.RemoteStatus
    cls = type(com)

    def patch(name, value):
        if name not in saved:
            saved[name] = cls.__dict__[name]
        setattr(cls, name, value)

    def state(connected=True, running=True, busy=False, project="",
              status=RS.READY, response=None):
        patch("is_connected", lambda self: connected)
        patch("is_server_running", lambda self: running)
        patch("busy", lambda self: busy)
        patch("busy_project", property(lambda self: project))
        info = types.SimpleNamespace(
            status=status, response=response or {}, error="", server_error="")
        patch("info", property(lambda self: info))

    def op(*messages, own_hook=False):
        class Op:
            asked = []

            @classmethod
            def poll(cls_, context):
                Op.asked.append(1)
                for message in messages:
                    cls_.poll_message_set(message)
                return False
        if own_hook:
            Op.poll_message_set = staticmethod(lambda *a: None)
        return Op

    def cause(*messages, **kw):
        needs = kw.pop("needs", ())
        statuses = kw.pop("statuses", ())
        return sim.poll_cause(op(*messages), statuses=statuses, needs=needs, **kw)

    def has(text, *parts):
        return all(p in text for p in parts)

    busy_response = {"status": sorted(protocol.SERVER_BUSY_STATUSES)[0]}

    # A: the operator's own reason first, the last one set.
    state(connected=False, running=False, busy=True, project="Other",
          status=RS.BUILDING)
    enc.begin(1, "probe")
    try:
        own = cause("Nothing selected", "Select a group first")
        quiet = cause()
    finally:
        enc.end()
    Hooked = op("never heard", own_hook=True)
    after = sim.poll_cause(Hooked)
    plain = op("kept")
    sim.poll_cause(plain)
    dh.record("A_the_operators_own_reason_comes_first",
              own == "Select a group first"
              and has(quiet, "not connected")
              and "poll_message_set" not in plain.__dict__
              and has(after, "not connected")
              and "poll_message_set" in Hooked.__dict__,
              {"own": own, "quiet": quiet, "after": after})

    # B: the order of the causes, each one with the later ones also holding.
    steps = []
    state(connected=False, running=False, busy=True, project="Other",
          status=RS.BUILDING)
    enc.begin(1, "probe")
    try:
        steps.append(("no connection", cause(), "not connected to a solver server"))
        state(connected=True, running=False, busy=True, project="Other",
              status=RS.BUILDING)
        steps.append(("no server", cause(), "the server is not running"))
        steps.append(("no server needed", cause(needs_server=False),
                      "request to the server is still in flight"))
        state(connected=True, running=True, busy=True, project="Other",
              status=RS.BUILDING)
        steps.append(("in flight", cause(), "request to the server is still in flight"))
        state(connected=True, running=True, busy=False, project="Other",
              status=RS.BUILDING)
        steps.append(("encode", cause(), "being encoded by a Transfer"))
    finally:
        enc.end()
    steps.append(("another project", cause(), "busy with another project ('Other')"))
    state(project="", status=RS.SERVER_BUSY_ELSEWHERE)
    steps.append(("busy elsewhere status", cause(), "busy with another project ('')"))
    state(project="", status=RS.BUILDING)
    steps.append(("busy status", cause(), "the server is busy (Building Scene...)"))
    steps.append(("busy status, a run needed", cause(run_ok=True), ""))
    state(status=RS.SIMULATION_IN_PROGRESS)
    steps.append(("running status", cause(),
                  "the server is busy (Simulation Running...); poll get_remote_status "
                  "until it ends; save_and_quit_simulation ends a run"))
    state(status=RS.READY, response=busy_response)
    steps.append(("busy response", cause(), "save_and_quit_simulation ends a run"))
    steps.append(("busy response, a run needed", cause(run_ok=True), ""))
    state(status=RS.WAITING_FOR_DATA)
    steps.append(("status not accepted", cause(statuses=(RS.READY,)),
                  "the status is 'Waiting for Data'"))
    steps.append(("status not accepted hint", cause(statuses=(RS.READY,)),
                  "transfer_data uploads the scene"))
    state(status=RS.WAITING_FOR_BUILD)
    steps.append(("build hint", cause(statuses=(RS.READY,)),
                  "build_remote_scene builds what the server holds"))
    state(status=RS.ERROR)
    steps.append(("other status hint", cause(statuses=(RS.READY,)),
                  "get_remote_status shows what it is waiting for"))
    state(status=RS.READY)
    steps.append(("named statuses", cause(statuses=("READY", "RESUMABLE")), ""))
    state(status=RS.WAITING_FOR_DATA)
    steps.append(("named statuses refused", cause(statuses=("READY", "RESUMABLE")),
                  "the status is 'Waiting for Data'"))
    state(status=RS.READY)
    steps.append(("first need false", cause(needs=[
        (lambda: True, "first"), (lambda: False, "second"), (lambda: False, "third")]),
        "second"))
    steps.append(("every need true", cause(needs=[(lambda: True, "x")]), ""))
    steps.append(("status before needs", cause(
        statuses=(RS.RESUMABLE,), needs=[(lambda: False, "need")]),
        "the status is 'Ready to Run'"))
    bad = [(label, got, want) for label, got, want in steps if want not in got]
    exact = [(label, got) for label, got, want in steps if want == "" and got != ""]
    dh.record("B_the_causes_are_told_in_the_polls_order", not bad and not exact,
              {"mismatches": bad, "not_empty": exact})

    # C: with every condition clear nothing is named, and no state is changed.
    state()
    clear = cause()
    state()
    needs_true = cause(needs=[(lambda: True, "a"), (lambda: True, "b")])
    dh.record("C_a_clear_state_names_nothing", clear == "" and needs_true == "",
              {"clear": clear, "needs": needs_true})

    # D: a button that never looks at the server.
    state(connected=False, running=False, busy=True, project="Other",
          status=RS.BUILDING)
    off_needs = cause(connected=False, needs=[(lambda: False, "no animation")])
    off_clear = cause(connected=False, needs=[(lambda: True, "no animation")])
    off_empty = cause(connected=False)
    off_own = cause("operator says", connected=False,
                    needs=[(lambda: False, "no animation")])
    dh.record("D_a_button_that_ignores_the_server_names_its_own_causes",
              off_needs == "no animation" and off_clear == "" and off_empty == ""
              and off_own == "operator says",
              {"needs": off_needs, "clear": off_clear, "empty": off_empty,
               "own": off_own})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    for name, value in saved.items():
        setattr(cls, name, value)
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
