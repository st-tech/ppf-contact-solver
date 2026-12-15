# File: addon_host_tests/_no_fallback_files_c_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A read that fails is an error, not a default (owner rule 2026-12-05):
#   * a statistics record that lacks a field is refused, not read as zero;
#   * an unreadable cache directory is not "no files": the count raises and
#     the poll names the cause once;
#   * a material preset value the group refuses raises, naming the field;
#   * an answer that names an unreadable scene description shows the cause
#     as the error, over the status it carries;
#   * a notebook channel that will not close fails the request.

from __future__ import annotations

import ast
import json
import os
import sys
import types

import pytest

from conftest import ADDON_ROOT, load_addon_module


def _record():
    zero3 = [0.0, 0.0, 0.0]
    return {
        "location": zero3, "velocity": zero3, "acceleration": zero3,
        "angular_velocity": zero3, "angular_axis": zero3,
        "volume": 0.0, "surface_area": 0.0, "area_stretch": 0.0,
        "rod_length": 0.0, "length_stretch": 0.0, "speed": 0.0,
        "acceleration_magnitude": 0.0, "angular_speed": 0.0,
        "volume_stretch": 0.0, "contact_count": 0,
    }


def test_statistics_record_missing_a_field_is_refused():
    sc = load_addon_module("core.statistics_cache")
    values, contacts = sc._flatten_record(_record())
    assert contacts == 0 and values
    for field in _record():
        short = {k: v for k, v in _record().items() if k != field}
        with pytest.raises(sc.StatisticsCacheError, match=field):
            sc._flatten_record(short)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_unreadable_cache_directory_is_not_no_files(tmp_path, monkeypatch):
    pc2 = load_addon_module("core.pc2")
    directory = tmp_path / "cache"
    directory.mkdir()
    (directory / ("a" + pc2.STATIC_DEFORM_SUFFIX + ".pc2")).write_bytes(b"")
    monkeypatch.setattr(pc2, "get_pc2_dir", lambda: str(directory))
    pc2._static_deform_cache.clear()
    # A saved file's folder is its own: every capture in it is swept.
    monkeypatch.setattr(pc2.bpy.data, "filepath", "/x/y.blend", raising=False)
    assert pc2.count_deform_cache_files() == 1
    assert pc2.scene_has_static_deform_cache() is True

    written = []
    console_mod = types.ModuleType("blender_addon.models.console")
    console_mod.console = types.SimpleNamespace(
        write_once=lambda m: written.append(m))
    monkeypatch.setitem(sys.modules, "blender_addon.models.console", console_mod)
    directory.chmod(0)
    try:
        with pytest.raises(OSError):
            pc2.count_deform_cache_files()
        assert pc2.scene_has_static_deform_cache() is False
        assert len(written) == 1 and "cache" in written[0]
    finally:
        directory.chmod(0o755)
    # A directory that is not there is the modelled "none".
    monkeypatch.setattr(pc2, "get_pc2_dir", lambda: str(tmp_path / "absent"))
    assert pc2.count_deform_cache_files() == 0
    assert pc2.scene_has_static_deform_cache() is False
    assert len(written) == 1


def test_material_preset_value_the_group_refuses_raises(monkeypatch):
    mp = load_addon_module("core.material_presets")
    monkeypatch.setattr(mp, "load_material_presets",
                        lambda: {"p": {"density": 5.0, "young_modulus": -1.0}})
    monkeypatch.setattr(mp, "locked_props", lambda g: set())

    class Group:
        bl_rna = types.SimpleNamespace(properties={"density": 1, "young_modulus": 1})

        def __setattr__(self, key, value):
            if value < 0:
                raise ValueError("out of range")
            object.__setattr__(self, key, value)

    with pytest.raises(RuntimeError, match=r"'p'.*young_modulus"):
        mp.apply_material_preset("p", Group())


def test_answer_naming_an_unreadable_scene_description_is_an_error():
    m_state = load_addon_module("core.state")
    tr = load_addon_module("core.transitions")
    ev = load_addon_module("core.events")
    proto = load_addon_module("core.protocol")
    state = m_state.AppState(
        phase=m_state.Phase.ONLINE, server=m_state.Server.RUNNING, remote_root="/r")
    answer = {
        "protocol_version": proto.PROTOCOL_VERSION, "upload_id": "", "status": "READY",
        "error": "", "root": "/r", "other_solvers": 0, "frame": 0,
    }
    ok, _ = tr.transition(state, ev.ServerPolled(response=dict(answer)))
    assert not ok.error
    bad = dict(answer, scene_info_error="scene_info.json is malformed")
    after, _ = tr.transition(state, ev.ServerPolled(response=bad))
    assert after.error and "scene_info.json is malformed" in after.error
    assert after.activity == m_state.Activity.IDLE
    # The first answer after a project switch carries it too: the server is
    # still seen running, so the Transfer that rewrites the file is offered.
    unheard = m_state.AppState(phase=m_state.Phase.ONLINE, server=m_state.Server.UNKNOWN)
    first, _ = tr.transition(unheard, ev.ServerPolled(response=bad))
    assert first.server == m_state.Server.RUNNING and first.remote_root == "/r"
    assert first.error and first.can_operate


def test_notebook_channel_that_will_not_close_fails_the_request():
    # ui.jupyter_ops needs a real bpy.types; the two functions need only json
    # and the protocol's reply reader.
    source = (ADDON_ROOT / "ui" / "jupyter_ops.py").read_text()
    tree = ast.parse(source)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name in ("_notebook_request", "_closed")]
    assert len(wanted) == 2
    jo = types.SimpleNamespace()
    proto = load_addon_module("core.protocol")
    scope = {"json": json, "HEADER_JSON_DATA": b"H",
             "is_ok_reply": proto.is_ok_reply,
             "read_reply_line": proto.read_reply_line,
             "backends": types.SimpleNamespace(_TRANSFER_CHANNEL_TIMEOUT_S=1.0)}
    exec(compile(ast.Module(wanted, []), "jupyter_ops", "exec"), scope)
    jo._notebook_request = scope["_notebook_request"]

    class Channel:
        def __init__(self, reply):
            self.reply = reply

        def settimeout(self, seconds):
            pass

        def sendall(self, data):
            pass

        def recv(self, n):
            reply, self.reply = self.reply, b""
            return reply

        def close(self):
            raise OSError("broken pipe")

    def connection(reply):
        instance = types.SimpleNamespace(open_channel=lambda: Channel(reply))
        return types.SimpleNamespace(instance=instance)

    ok, rejected, err = jo._notebook_request(connection(b"OK\n"), {"request": "x"})
    assert (ok, rejected) == (False, False) and "broken pipe" in err
    ok, rejected, err = jo._notebook_request(connection(b'{"error": "no"}\n'), {})
    assert (ok, rejected) == (False, True) and "no" in err and "broken pipe" in err
    # A refusal quoting a path that holds the letters of the success line.
    ok, rejected, err = jo._notebook_request(
        connection(b'{"error": "Path escapes sandbox: ../TOKYO.ipynb"}\n'), {})
    assert (ok, rejected) == (False, True) and "TOKYO" in err
