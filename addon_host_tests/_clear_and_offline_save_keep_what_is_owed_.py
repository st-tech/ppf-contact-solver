# File: _clear_and_offline_save_keep_what_is_owed_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two losses by a reset that took more than it owned:
#  * clearing the animation before the first live frame was applied dropped
#    the statistics' rest values it carried, and left the generation that
#    says they were sent, so no later fetch sent them again;
#  * a save made while offline wrote "" over the session id the file had been
#    saved under, which the next connection compares the cached frames with.

from conftest import load_addon_module

RM = load_addon_module("core.effect_runner")
EV = load_addon_module("core.events")
EF = load_addon_module("core.effects")


class Engine:
    def dispatch(self, e):
        pass


def _runner():
    r = RM.EffectRunner(Engine())
    r.stop()
    return r


def test_clearing_the_animation_forgets_that_the_rest_values_were_sent():
    r = _runner()
    r._anim_statistics_zero_generation = 3
    r.execute(EF.DoClearAnimation())
    assert r._anim_statistics_zero_generation is None


def test_dropping_the_pending_frames_forgets_that_the_rest_values_were_sent():
    r = _runner()
    r._anim_statistics_zero_generation = 3
    r.drop_pending_animation()
    assert r._anim_statistics_zero_generation is None


def test_an_offline_save_does_not_write_an_empty_session_id():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "blender_addon" / "__init__.py").read_text(encoding="utf-8")
    src = text[text.index("def _persist_session_id"):text.index("def _show_capture_caches_pre_save")]
    assert "if not sid:" in src and src.index("if not sid:") < src.index("for scene")


def test_a_save_stamps_the_session_id_only_into_the_scenes_of_its_project():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "blender_addon" / "__init__.py").read_text(encoding="utf-8")
    src = text[text.index("def _persist_session_id"):text.index("def _show_capture_caches_pre_save")]
    assert "communicator.project_name" in src
    assert src.index("project_name") < src.index("last_session_id = sid")


def test_set_group_type_does_not_reassign_the_type_it_already_has():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "blender_addon" / "mcp" / "handlers" / "group.py").read_text(encoding="utf-8")
    body = text[text.index("def set_group_type"):text.index("# Blender vertex groups")]
    assert "if group.object_type == type:" in body
    assert body.index("if group.object_type == type:") < body.index("group.object_type = type")
