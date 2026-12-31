# File: scenarios/bl_nodes_i18n.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The words of the node editor are translated.
#
# A node's title, its inputs, its choices and its tooltips are built from the
# catalog of node types at run time, so no reading of the source finds them
# all. This reads them in a live Blender, for every node type and every choice
# that changes its sockets, and for every tool the Add menu offers.
#
#   A. every_word_is_a_catalog_key: each is a key of i18n/en.json.
#   B. every_locale_translates_it: each locale answers it in its own
#      language, names of products and file formats aside.
#   C. a_node_reads_translated: nodes made with the interface in Japanese
#      show translated titles, inputs and choices, and hold English data.
#   D. every_socket_tooltip_reads_translated: a socket's description, which
#      Blender shows as it is stored, of every node type and action, with the
#      interface in Japanese; one a tool made follows its call, and a change
#      of language writes them again. Blender keeps 63 bytes of a description.
#   E. a_saved_file_holds_english_tooltips: the file a save writes holds the
#      English descriptions, and opening it translates them.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_every_word_is_a_catalog_key",
    "B_every_locale_translates_it",
    "C_a_node_reads_translated",
    "D_every_socket_tooltip_reads_translated",
    "E_a_saved_file_holds_english_tooltips",
)

_DRIVER_BODY = r"""
import itertools
import os

# Names that read the same in every language: products, file formats, axes,
# symbols and the letters an input is named by.
SAME = {
    "A", "B", "U", "V", "X", "Y", "Z", "UV", "FPS", "ARAP", "GPU", "CPU", "CUDA", "ROCm", "SSH",
    "3D", "2D", "PC1", "PC2", "PC3", "Uuid", "Docker", "fTetWild", "TetGen", "PDRD", "Baraff-Witkin", "Stable NeoHookean", "USD", "Alembic", "Schwarz",
}
# Words Blender's own catalog answers in English, and its catalog wins over an
# add-on's.
BLENDERS = {
    "ja_JP": {"And", "Or", "Float", "Int", "Log", "Block Jacobi"},
    "ko_KR": {"Any", "Gap", "Not"},
    "zh_HANS": {"Alpha"},
}


def every_socket(tree):
    '''A node of every type, action and choice of '''
    catalog_mod, facts = mod("nodes.catalog"), mod("nodes.facts")
    catalog = facts.catalog()
    for type_id, node_type in catalog.types.items():
        if type_id == "action":
            rows = [{"tool": t} for _, tools in catalog_mod.ACTION_MENU for t in tools]
        else:
            keys = [p.name for p in node_type.props if p.choices]
            rows = [dict(zip(keys, v)) for v in
                    itertools.product(*(p.choices for p in node_type.props if p.choices))]
        for props in rows:
            made = tree.nodes.new("PPFSolverNode_" + type_id)
            for name, value in props.items():
                setattr(made, "p_" + name, value)
            made.rebuild(tuple(catalog.inputs(type_id, made.props())))
            yield made


def tooltips(made):
    '''``(where, stored, English)`` of every socket of the node with a tooltip.'''
    catalog = mod("nodes.facts").catalog()
    for live, rows_of in ((made.inputs, catalog.inputs), (made.outputs, catalog.outputs)):
        rows = rows_of(made.type_id, made.props())
        for socket in live:
            english = rows[socket.identifier].description
            if english:
                yield made.type_id + "." + socket.identifier, socket.description, english


def as_held(made, text):
    '''*text* as a socket of *made* holds it: Blender keeps 63 bytes.'''
    socket = [*made.inputs, *made.outputs][0]
    before = socket.description
    socket.description = text
    cut, socket.description = socket.description, before
    return cut


def read_wrong(made):
    '''The tooltips of *made* that are not the translation of their English.'''
    translated = bpy.app.translations.pgettext_tip
    return [row for row in tooltips(made) if row[1] != as_held(made, translated(row[2]))]


def run_deferred():
    for callback in list(mod("core.deferred")._pending):
        bpy.app.timers.unregister(callback)
        callback()


def vocabulary():
    '''``{text: where}`` of everything the node editor shows of its own.'''
    tree_mod, facts, editor = mod("nodes.tree"), mod("nodes.facts"), mod("nodes.editor")
    catalog_mod, recipes, actions = mod("nodes.catalog"), mod("nodes.recipes"), mod("nodes.actions")
    catalog = facts.catalog()
    words = {}

    def add(text, where):
        if text and any(c.isalpha() for c in text):
            words.setdefault(str(text), where)

    for category in editor._CATEGORY_ORDER:
        add(category, "category")
    for category, tools in catalog_mod.ACTION_MENU:
        add(category, "action menu")
        for tool_name in tools:
            add(actions.title(tool_name), "action " + tool_name)
    for name in ("apply_action", "wait_action"):
        add(catalog.get(name).label, "action " + name)
    for recipe in recipes.ALL_RECIPES:
        add(recipe.label, "recipe " + recipe.id)
        add(recipe.description, "recipe " + recipe.id)
    for reason in editor._REASONS.values():
        add(reason, "confirmation")

    def sockets(type_id, props, where):
        for side in (catalog.inputs, catalog.outputs):
            for spec in side(type_id, props).values():
                at = where + "." + spec.name
                add(spec.title, at)
                add(spec.section, at)
                add(spec.description, at + " description")
                for label in spec.labels:
                    add(label, at)
                named = dict(spec.choice_names)
                for choice in spec.choices:
                    add(named.get(choice) or tree_mod._choice_label(choice), at + " = " + choice)

    for type_id, node_type in catalog.types.items():
        add(node_type.label, type_id)
        add(node_type.category, type_id)
        add(node_type.description, type_id + " description")
        for prop in node_type.props:
            add(tree_mod._prop_label(prop.name), type_id + "." + prop.name)
            add(prop.description, type_id + "." + prop.name + " description")
            for choice in prop.choices:
                add(tree_mod._prop_label(choice), type_id + "." + prop.name + " = " + choice)
        if type_id == "action":
            for tool_name in [t for _, tools in catalog_mod.ACTION_MENU for t in tools]:
                sockets(type_id, {"tool": tool_name}, "action " + tool_name)
        elif type_id in ("subgraph", "expression"):
            sockets(type_id, {}, type_id)  # Its other inputs are named by the user.
        else:
            keys = [p.name for p in node_type.props if p.choices]
            for values in itertools.product(*(p.choices for p in node_type.props if p.choices)):
                sockets(type_id, dict(zip(keys, values)), type_id)
    for title in ("Young's Modulus", "Young's Modulus (Pa)", "Not Set", "Not one of the choices", "A JSON value"):
        add(title, "socket")
    return words


try:
    root = os.path.dirname(sys.modules[pkg].__file__)
    catalogs = {}
    for name in ("en", "ja_JP", "ko_KR", "zh_HANS"):
        with open(os.path.join(root, "i18n", name + ".json"), encoding="utf-8") as f:
            catalogs[name] = json.load(f)
    words = vocabulary()
    missing = sorted((where, text) for text, where in words.items() if text not in catalogs["en"])
    record("A_every_word_is_a_catalog_key", len(words) > 500 and not missing,
           {"words": len(words), "missing": len(missing), "first": missing[:20]})

    view = bpy.context.preferences.view
    saved = (view.language, view.use_translate_interface, view.use_translate_new_dataname)
    view.use_translate_interface = True
    view.use_translate_new_dataname = False
    try:
        untranslated = {}
        for locale in ("ja_JP", "ko_KR", "zh_HANS"):
            view.language = locale
            left = sorted(text for text in words
                          if text not in SAME | BLENDERS[locale] and bpy.app.translations.pgettext_iface(text) == text)
            if left:
                untranslated[locale] = [len(left), left[:20]]
        record("B_every_locale_translates_it", not untranslated, untranslated)

        view.language = "ja_JP"
        ja = catalogs["ja_JP"]
        graph("Read", [node("Group", "group"), node("Look", "object_property"),
                       node("Step", "action", {"tool": "transfer_data"})], [])
        tree = bpy.data.node_groups["Read"]
        group, step = tree.nodes["Group"], tree.nodes["Step"]
        shown = bpy.app.translations.pgettext_iface
        read = {
            "title": shown(group.bl_label), "header": shown(group.bl_label, "NodeTree"),
            "input": shown(group.inputs["objects"].name), "action": step.draw_label(),
            "choice": shown(mod("nodes.tree")._prop_label("Object Settings")),
            "menu": shown("Object Settings"),
        }
        want = {
            "title": ja["Dynamics Group"], "header": ja["Dynamics Group"], "input": ja["Objects"],
            "action": ja["Transfer Data"], "choice": ja["Object Settings"], "menu": ja["Object Settings"],
        }
        held = [group.name, group.inputs["objects"].identifier, group.p_object_type, step.p_tool]
        record("C_a_node_reads_translated",
               read == want and all(read[k] != k for k in read)
               and held == ["Group", "objects", "SHELL", "transfer_data"],
               {"read": read, "want": want, "held": held})

        # The graph above was made by a tool, which runs with translation off.
        run_deferred()
        of_a_tool = [row for made in tree.nodes for row in read_wrong(made)]
        all_types = bpy.data.node_groups.new("Every", "PPFSolverNodeTree")
        count, wrong = 0, []
        for made in every_socket(all_types):
            for where, stored, english in tooltips(made):
                count += 1
                if stored != as_held(made, bpy.app.translations.pgettext_tip(english)) or stored == as_held(made, english):
                    wrong.append((where, stored))
        states = dict(mod("nodes.tree").states)
        view.language = "ko_KR"
        # A change in the preferences publishes this; a script's write does not.
        mod("nodes.tooltips").translate()
        korean = [row for made in all_types.nodes for row in read_wrong(made)]
        unchanged = dict(mod("nodes.tree").states) == states
        record("D_every_socket_tooltip_reads_translated",
               count > 500 and not wrong and not of_a_tool and not korean and unchanged,
               {"tooltips": count, "wrong": len(wrong), "first": wrong[:10], "of_a_tool": of_a_tool[:5],
                "korean": korean[:5], "graph_state_unchanged": unchanged})

        view.language = "ja_JP"
        mod("nodes.tooltips").translate()
        all_types.use_fake_user = True
        path = os.path.join(os.path.dirname(bpy.app.tempdir.rstrip(os.sep)), "nodes_i18n_tooltips.blend")
        samples = [english for made in all_types.nodes for _, _, english in tooltips(made)]
        sample = ja["Object name."]
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=False)
        with open(path, "rb") as f:
            held_bytes = f.read()
        after_save = [r for made in all_types.nodes for r in read_wrong(made)]
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        view = bpy.context.preferences.view
        opened = [r for made in bpy.data.node_groups["Every"].nodes for r in read_wrong(made)]
        record("E_a_saved_file_holds_english_tooltips",
               bool(samples) and b"Object name." in held_bytes and sample.encode() not in held_bytes
               and not after_save and not opened,
               {"english_in_file": b"Object name." in held_bytes,
                "japanese_in_file": sample.encode() in held_bytes,
                "after_save": after_save[:5], "after_open": opened[:5]})
    finally:
        view.language, view.use_translate_interface, view.use_translate_new_dataname = saved
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
