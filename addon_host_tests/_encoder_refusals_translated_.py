# File: addon_host_tests/_encoder_refusals_translated_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every refusal the scene encode writes is a catalog template.
#
# Transfer, Run, Resume and Update Params encode the scene, and a scene that
# cannot be encoded is refused with the encoder's sentence: the panel shows
# it (the status line, the error box, an operator report) and an MCP tool
# returns it. The panel is translated and an MCP reply is English: a sentence
# written as ``iface_("... {name} ...").format(name=...)`` is both, because a
# tool runs with translation off (``mcp.decorators.english_text``). A
# sentence spelled as an f-string or a bare literal is English in every
# language, which is how the encoder's refusals reached a Japanese panel.
#
# ``_i18n_catalog_coverage_`` holds every ``iface_`` literal to the catalogs;
# this test holds the encoder to writing its sentences through ``iface_`` in
# the first place. It reads the encoder package and the helpers whose
# sentences the encoder raises (listed below by function), and refuses any
# string literal or f-string with two or more words in it that is not the
# template of an ``iface_`` call, a docstring or an ``assert`` message.

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_ROOT = REPO_ROOT / "blender_addon"

# The modules read whole, and the functions read in modules that also hold
# text which is not an encode refusal. A helper the encoder starts raising
# the sentence of goes here.
_WHOLE = sorted((ADDON_ROOT / "core" / "encoder").glob("*.py"))
_FUNCTIONS = {
    ADDON_ROOT / "core" / "transform.py": {"_normalize_and_scale"},
    ADDON_ROOT / "core" / "limits.py": {"step_size_refusal", "frame_range_refusal"},
    ADDON_ROOT / "core" / "utils.py": {
        "validate_bend_reference", "validate_bend_shape_key_mix",
        "shape_key_mix_local_positions", "eval_reference_local_positions",
    },
    ADDON_ROOT / "models" / "groups.py": {
        "withdrawn_shell_model_refusal", "multigrid_refusal",
        "unstitchable_pair_refusal",
    },
    ADDON_ROOT / "models" / "material_maps.py": {"gate_reason"},
    ADDON_ROOT / "mesh_ops" / "merge_ops.py": {"merge_pair_problem"},
}

# Text that is not an artist's refusal: a programming error inside the
# encoder, which no scene can cause and no artist can act on.
_NOT_A_REFUSAL = (
    "CBOR encoder cannot serialize",
)

_TRANSLATORS = {"iface_", "tip_", "pgettext_iface", "pgettext_tip", "rpt_"}


def _call_name(node):
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _words(node) -> int:
    """How many words the literal part of a string node spells."""
    if isinstance(node, ast.Constant):
        text = node.value
    else:
        text = "".join(
            v.value if isinstance(v, ast.Constant) else "X" for v in node.values
        )
    return sum(
        1 for token in text.split()
        if token != "X" and re.search(r"[A-Za-z]{2,}", token)
    )


def _docstrings(tree):
    found = set()
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef))
                and node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)):
            found.add(id(node.body[0].value))
    return found


def untranslated_sentences(source: str, functions=None) -> list[tuple[int, str]]:
    """``(line, text)`` of every sentence *source* writes outside ``iface_``,
    in *functions* only when given."""
    tree = ast.parse(source)
    docs = _docstrings(tree)
    found = []

    def visit(node, inside, skip):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inside = inside | {node.name}
        if isinstance(node, ast.Assert):
            skip = True
        if isinstance(node, ast.Call) and _call_name(node) in _TRANSLATORS:
            skip = True
        if (not skip and id(node) not in docs
                and (functions is None or inside & functions)
                and (isinstance(node, ast.JoinedStr)
                     or (isinstance(node, ast.Constant) and isinstance(node.value, str)))):
            text = ast.unparse(node)
            if _words(node) >= 2 and not any(t in text for t in _NOT_A_REFUSAL):
                found.append((node.lineno, text))
            return
        for child in ast.iter_child_nodes(node):
            visit(child, inside, skip)

    visit(tree, frozenset(), False)
    return found


def test_every_encode_refusal_is_a_catalog_template():
    bad = []
    targets = [(path, None) for path in _WHOLE] + list(_FUNCTIONS.items())
    for path, functions in targets:
        for line, text in untranslated_sentences(
                path.read_text(encoding="utf-8"), functions):
            bad.append(f"{path.relative_to(ADDON_ROOT)}:{line}: {text[:90]}")
    assert not bad, (
        "These encode refusals are written outside a catalog, so the panel "
        "shows them in English under every language. Write each as "
        'iface_("... {name} ...").format(name=...) and add the template to '
        "every catalog in blender_addon/i18n:\n" + "\n".join("  " + b for b in bad)
    )


def test_the_listed_helpers_exist():
    """A renamed helper would leave its sentences unread."""
    for path, functions in _FUNCTIONS.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        defined = {n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        assert functions <= defined, f"{path.name} lacks {sorted(functions - defined)}"


def test_the_check_catches_an_untranslated_refusal():
    """The shapes a refusal is written in, caught and passed."""
    caught = untranslated_sentences(
        "def f(obj, n):\n"
        "    if n:\n"
        "        raise ValueError(f\"Object '{obj}' has {n} bad faces\")\n"
        "    label = f\"Pin '{obj}' on 'x': its {n} operation\"\n"
        "    held = 'control points'\n"
        "    return label, held\n"
    )
    assert [line for line, _ in caught] == [3, 4, 5]
    passed = untranslated_sentences(
        "def f(obj, n):\n"
        "    '''A docstring is not shown.'''\n"
        "    assert n, f'the encoder holds {n} rows here'\n"
        "    key = f'contact_{n}_rat'\n"
        "    raise ValueError(iface_(\"Object '{obj}' has {n} bad faces\")"
        ".format(obj=obj, n=n))\n"
    )
    assert passed == []
