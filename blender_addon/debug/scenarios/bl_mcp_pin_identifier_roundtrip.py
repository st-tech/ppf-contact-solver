# File: scenarios/bl_mcp_pin_identifier_roundtrip.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin identifier a reply reports is one the tools take for THAT pin.
#
# A pin is addressed as ``object::vertex_group``, split at the first ``::``.
# list_pins, rename_pin_vertex_group and get_viewport_previews built that text
# from the two names without asking whether it reads back as the same pair, so
# an object named ``Cl::oth`` with a vertex group ``oth::pin`` was reported as
# ``Cl::oth::oth::pin``, which the tools read as object ``Cl`` and vertex group
# ``oth::oth::pin``: another pin of another object, or none. Such a pin could
# not be addressed by anything a client had been told. The reply now carries
# the bracket form ``[object][vertex_group]`` (read first by every tool, and
# keeping ``::`` in a name) exactly where the plain form would read back as a
# different pair, and the plain form everywhere else.
#
#   A. plain_names_keep_the_plain_form -- an ordinary pin is still
#      ``Cloth::pinA``.
#   B. reported_identifier_addresses_its_own_pin -- two pins whose plain forms
#      are identical (``Cl::oth`` + ``oth::pin`` and ``Cl`` + ``oth::pin``... see
#      the driver) are reported under different identifiers, and a write
#      through each identifier lands on its own pin.
#   C. rename_and_previews_report_addressable_identifiers -- the identifier
#      rename_pin_vertex_group answers with, and the one get_viewport_previews
#      lists, address the same pin.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    G = __import__(pkg + ".mcp.handlers.group", fromlist=["create_group"])
    O = __import__(pkg + ".mcp.handlers.object_ops", fromlist=["set_pin_settings"])
    P = __import__(pkg + ".mcp.handlers.previews", fromlist=["get_viewport_previews"])

    def mesh(name):
        me = bpy.data.meshes.new(name)
        me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    uuid = G.create_group({"name": "Cloth", "type": "SHELL"})["group_uuid"]
    for name in ("Plain", "Cl::oth", "Cl"):
        mesh(name)
    G.add_objects_to_group({"group_uuid": uuid, "object_names": ["Plain", "Cl::oth", "Cl"]})
    # Two pins whose "object::vertex_group" texts are the same string.
    G.create_vertex_group({"object_name": "Plain", "name": "pinA", "indices": [0, 1]})
    G.create_vertex_group({"object_name": "Cl::oth", "name": "oth::pin", "indices": [0, 1]})
    G.create_vertex_group({"object_name": "Cl", "name": "oth::oth::pin", "indices": [2, 3]})
    added_idents = []
    for ident in ("Plain::pinA", "[Cl::oth][oth::pin]", "[Cl][oth::oth::pin]"):
        added = G.add_pin_vertex_group({"group_uuid": uuid, "vertex_group_identifier": ident})
        assert added["status"] == "success", added
        added_idents.append((ident, added.get("vertex_group_identifier"), added["message"]))
    # D: the reply to the add names the pin by an identifier the tools take,
    # in the message too, and a plain-form read of a '::' name says what to use.
    expected = ["Plain::pinA", "[Cl::oth][oth::pin]", "Cl::oth::oth::pin"]
    malformed = G.add_pin_vertex_group({"group_uuid": uuid, "vertex_group_identifier": "nocolons"})
    result["checks"]["D_add_replies_with_the_identifier_to_pass_back"] = {
        "ok": all(want == got and "'%s'" % want in msg
                  for want, (_sent, got, msg) in zip(expected, added_idents))
        and malformed["status"] == "error"
        and "[object_name][vertex_group_name]" in malformed["message"],
        "details": {"added": added_idents, "malformed": malformed},
    }

    pins = G.list_pins({"group_uuid": uuid})["pins"]
    ident = {(p["object_name"], p["vertex_group_name"]): p["vertex_group_identifier"] for p in pins}
    result["checks"]["A_plain_names_keep_the_plain_form"] = {
        "ok": ident.get(("Plain", "pinA")) == "Plain::pinA",
        "details": {"%s|%s" % k: v for k, v in ident.items()},
    }

    # B: a write through each reported identifier lands on its own pin.
    wrote = {}
    for n, key in enumerate((("Cl::oth", "oth::pin"), ("Cl", "oth::oth::pin")), start=1):
        reply = O.set_pin_settings({
            "group_uuid": uuid, "vertex_group_identifier": ident[key],
            "use_pin_duration": True, "pin_duration": 10 * n + 1})
        wrote[key] = reply.get("status")
    after = {(p["object_name"], p["vertex_group_name"]): (p["use_pin_duration"], p["pin_duration"])
             for p in G.list_pins({"group_uuid": uuid})["pins"]}
    result["checks"]["B_reported_identifier_addresses_its_own_pin"] = {
        "ok": len(set(ident.values())) == len(ident)
        and all(s == "success" for s in wrote.values())
        and after[("Cl::oth", "oth::pin")] == (True, 11)
        and after[("Cl", "oth::oth::pin")] == (True, 21)
        and after[("Plain", "pinA")][0] is False,
        "details": {"identifiers": {"%s|%s" % k: v for k, v in ident.items()}, "wrote": {"%s|%s" % k: v for k, v in wrote.items()}, "after": {str(k): v for k, v in after.items()}},
    }

    # C: rename and the previews report identifiers that address the pin.
    renamed = G.rename_pin_vertex_group({
        "group_uuid": uuid, "vertex_group_identifier": ident[("Cl::oth", "oth::pin")],
        "new_name": "x::y"})
    new_ident = renamed.get("vertex_group_identifier")
    again = O.set_pin_settings({
        "group_uuid": uuid, "vertex_group_identifier": new_ident, "use_pin_duration": True,
        "pin_duration": 12})
    previews = P.get_viewport_previews({})
    listed = [p["vertex_group_identifier"]
              for g in previews.get("groups", []) for p in g.get("pins", [])]
    # Each listed identifier names a pin of its own: writing through it lands
    # on the pin whose object and vertex group the list row holds.
    landed = []
    for i, want in zip(listed, G.list_pins({"group_uuid": uuid})["pins"]):
        reply = O.set_pin_settings({
            "group_uuid": uuid, "vertex_group_identifier": i,
            "use_pin_duration": True, "pin_duration": 31})
        pin = next(p for p in G.list_pins({"group_uuid": uuid})["pins"]
                   if p["object_name"] == want["object_name"]
                   and p["vertex_group_name"] == want["vertex_group_name"])
        landed.append((i, reply.get("status"), pin["pin_duration"]))
    result["checks"]["C_rename_and_previews_report_addressable_identifiers"] = {
        "ok": renamed.get("status") == "success" and again.get("status") == "success"
        and len(listed) == 3 and all(s == "success" and d == 31 for _i, s, d in landed),
        "details": {"renamed": renamed, "again": again, "listed": listed, "landed": landed},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
