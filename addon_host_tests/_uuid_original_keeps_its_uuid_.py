# File: addon_host_tests/_uuid_original_keeps_its_uuid_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The rules that decide which of the objects sharing a UUID is the original,
# and the settle pass's bookkeeping across file loads and add-on reloads:
#
#   * of objects made since the file was read, the one made first wins,
#     whatever the names and whatever name was last seen;
#   * an object the file was read with beats one made since;
#   * only among objects the file was read with do names decide: the name
#     last seen, then the name the records keep, then the shortest;
#   * the names last seen, the name cache and the settle key are forgotten
#     when a file is opened, and the settle tick runs the pass once after it
#     even when the file shows the count, scenes and path it last saw, and
#     never while nothing changed;
#   * register twice leaves one of each handler and the timer, unregister
#     none.
#
# The rig's bl_uuid_original_keeps_its_uuid holds the same in Blender.

from __future__ import annotations

import types

import pytest

from conftest import load_addon_module


class _Obj:
    def __init__(self, name, session_uid, uid="X", library=None):
        self.name = name
        self.session_uid = session_uid
        self.library = library
        self.override_library = None
        self._props = {"_solver_uuid": uid}

    def get(self, key, default=None):
        return self._props.get(key, default)


@pytest.fixture()
def registry(monkeypatch):
    reg = load_addon_module("core.uuid_registry")
    monkeypatch.setattr(reg, "_names_records_hold", lambda uids: {u: set() for u in uids})
    reg._prev_names.clear()
    reg._cache.clear()
    yield reg
    reg._prev_names.clear()
    reg._cache.clear()
    reg._read_watermark[0] = None
    reg._settled_key[0] = None


def test_of_two_made_since_the_read_the_first_made_wins(registry):
    registry._read_watermark[0] = 10
    original = _Obj("Ref.002", 20)
    copy = _Obj("Ref.001", 21)  # Blender's lowest free number
    for order in ([original, copy], [copy, original]):
        assert registry.resolve_uuid_owner(order, None) is original
        # A name last seen that the copy now carries decides nothing.
        assert registry.resolve_uuid_owner(order, "Ref.001") is original
    longer = _Obj("A much longer original name", 30)
    short = _Obj("A", 31)
    assert registry.resolve_uuid_owner([short, longer], None) is longer


def test_one_read_with_the_file_beats_any_made_since(registry):
    registry._read_watermark[0] = 10
    read = _Obj("Cloth.005", 5)
    appended = _Obj("Cloth", 11)
    assert registry.resolve_uuid_owner([appended, read], "Cloth") is read


def test_among_objects_read_with_the_file_names_decide(registry, monkeypatch):
    registry._read_watermark[0] = 10
    a, b = _Obj("Cloth", 3), _Obj("Cloth.001", 2)
    assert registry.resolve_uuid_owner([b, a], None) is a  # shortest
    assert registry.resolve_uuid_owner([a, b], "Cloth.001") is b  # last seen
    monkeypatch.setattr(registry, "_names_records_hold", lambda uids: {u: {"Cloth.001"} for u in uids})
    assert registry.resolve_uuid_owner([a, b], None) is b  # a record's name
    assert registry.resolve_uuid_owner([a, b], None, lambda uid: {"Cloth"}) is a
    # While a file is being read (no mark) every object counts as read.
    registry._read_watermark[0] = None
    assert registry.resolve_uuid_owner([a, b], None) is b


def test_a_writable_object_beats_a_linked_one(registry):
    registry._read_watermark[0] = 10
    linked = _Obj("Cloth", 1, library=object())
    local = _Obj("Cloth.001", 50)
    assert registry.resolve_uuid_owner([linked, local], None) is local


def test_opening_a_file_forgets_the_last(registry, monkeypatch):
    fake_data = types.SimpleNamespace(objects=[_Obj("A", 7), _Obj("B", 9)],
                                      scenes=[], filepath="/f.blend")
    fake_bpy = types.SimpleNamespace(data=fake_data,
                                     types=types.SimpleNamespace(BlendData=types.SimpleNamespace))
    monkeypatch.setattr(registry, "bpy", fake_bpy)
    registry._prev_names["X"] = "Ref.001"
    registry._cache["X"] = "Ref.001"
    registry._settled_key[0] = registry._data_key()
    registry._forget_file_on_load()
    assert registry._prev_names == {} and registry._cache == {}
    assert registry._read_watermark[0] is None and registry._settled_key[0] is None
    registry._note_file_loaded()
    assert registry._read_watermark[0] == 9


def test_every_module_level_record_is_forgotten_on_load(registry):
    # A dict, list or set this module keeps at module level describes the
    # open file; one added later and left out of _forget_file_on_load would
    # carry one file's objects into the next.
    registry._forget_file_on_load()
    state = {name: value for name, value in vars(registry).items()
             if isinstance(value, (dict, list, set)) and not name.startswith("__")}
    fresh = {name: type(value)(value) for name, value in state.items()}
    for value in state.values():
        if isinstance(value, dict):
            value["stale"] = "Ref.001"
        elif isinstance(value, set):
            value.add("stale")
        else:
            value[:] = ["stale"] * max(len(value), 1)
    registry._forget_file_on_load()
    assert {name: value for name, value in state.items()} == fresh


def test_the_tick_settles_once_after_a_load_and_never_while_unchanged(registry, monkeypatch):
    fake_data = types.SimpleNamespace(objects=[_Obj("A", 1)], scenes=[], filepath="/f.blend")
    fake_bpy = types.SimpleNamespace(data=fake_data,
                                     types=types.SimpleNamespace(BlendData=types.SimpleNamespace))
    monkeypatch.setattr(registry, "bpy", fake_bpy)
    runs = []
    monkeypatch.setattr(registry, "_split_shared_uuids", lambda: runs.append(1) or {})
    registry._settled_key[0] = None
    registry._settle_tick()
    assert len(runs) == 1
    for _ in range(5):
        registry._settle_tick()
    assert len(runs) == 1
    # The same file opened again: count, scenes and path as they were.
    registry._forget_file_on_load()
    registry._note_file_loaded()
    registry._settle_tick()
    registry._settle_tick()
    assert len(runs) == 2


class _Timers:
    def __init__(self):
        self.live = []

    def is_registered(self, fn):
        return fn in self.live

    def register(self, fn, **_):
        self.live.append(fn)

    def unregister(self, fn):
        self.live.remove(fn)


def test_register_twice_leaves_one_of_each_and_unregister_none(registry, monkeypatch):
    lists = {name: [] for name in ("depsgraph_update_post", "load_pre", "load_post")}
    timers = _Timers()
    fake_bpy = types.SimpleNamespace(
        app=types.SimpleNamespace(handlers=types.SimpleNamespace(**lists), timers=timers),
        data=types.SimpleNamespace(objects=[], scenes=[], filepath=""),
        types=types.SimpleNamespace(BlendData=types.SimpleNamespace),
    )
    monkeypatch.setattr(registry, "bpy", fake_bpy)
    registry.register()
    registry.register()
    assert {k: [h.__name__ for h in v] for k, v in lists.items()} == {
        "depsgraph_update_post": ["_on_depsgraph_update"],
        "load_pre": ["_forget_file_on_load"],
        "load_post": ["_note_file_loaded"],
    }
    assert timers.live == [registry._settle_tick]
    registry.unregister()
    assert all(v == [] for v in lists.values()) and timers.live == []
