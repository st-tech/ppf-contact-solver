# File: _render_warning_counts_its_own_project_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The unfetched-frames warning of a render compared the connection's frame
# count with the record of the scene being rendered. A scene of another
# project has its own frames: the warning counted frames that are not
# missing, or hid ones that are.

from types import SimpleNamespace

from conftest import load_addon_module

pc2 = load_addon_module("core.pc2")
facade = load_addon_module("core.facade")
groups = load_addon_module("models.groups")


def _scene(project, fetched):
    state = SimpleNamespace(project_name=project, fetched_frame=[],
                            sent_upload=lambda: {},
                            convert_fetched_frames_to_list=lambda: list(fetched))
    return SimpleNamespace(state=state)


def _run(monkeypatch, scene_project, connection_project):
    popups = []
    monkeypatch.setattr(pc2.bpy.app, "timers",
                        SimpleNamespace(register=lambda fn, **k: popups.append(fn)),
                        raising=False)
    monkeypatch.setattr(groups, "get_addon_data", lambda scene: scene)
    com = facade.communicator
    monkeypatch.setattr(type(com), "project_name",
                        property(lambda self: connection_project))
    monkeypatch.setattr(
        type(com), "info",
        property(lambda self: SimpleNamespace(
            response={"frame": 10, "status": "READY"})))
    pc2.reset_render_counter(None)
    scene = _scene(scene_project, [1, 2])
    pc2.warn_missing_frames_on_render(scene)
    pc2.warn_missing_frames_on_render(scene)
    return popups


def test_a_render_of_the_connections_project_still_warns(monkeypatch):
    assert len(_run(monkeypatch, "p", "p")) == 1


def test_a_scene_holding_the_projects_frames_counts_under_another_name(monkeypatch):
    state = SimpleNamespace(project_name="",
                            fetched_frame=[SimpleNamespace(project="p")])
    com = facade.communicator
    monkeypatch.setattr(type(com), "project_name", property(lambda self: "p"))
    assert pc2.answer_counts_for_record(state)


def test_a_render_of_another_project_does_not_count_the_connections_frames(monkeypatch):
    assert _run(monkeypatch, "other", "p") == []
