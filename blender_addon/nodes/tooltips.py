# File: nodes/tooltips.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tooltips of the sockets, in the interface language.
#
# Blender translates a node's and a property's tooltip from the catalogs when
# it draws one, but shows a socket's description as it is stored. So a socket
# holds it translated while it is on screen, and English in a saved file. It is
# written again when a file is read and when the language changes. Blender
# keeps the first 63 bytes of a description, in every language.

from __future__ import annotations

import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore

from ..core.deferred import is_pending, once
from ..i18n.text import reads_english, tip_

# The preferences that change what a tooltip reads.
_SWITCHES = ("language", "use_translate_tooltips")
_OWNER = object()
_queued = None  # the translation put off to the next tick


def shown(spec) -> str:
    """The description of *spec*'s socket as it is to read now. A tool call
    runs with translation off, so what it makes is translated after it."""
    if not spec.description:
        return ""
    # One of them translates every socket, so a tool that makes thousands puts
    # off one.
    global _queued
    if reads_english() and not (_queued and is_pending(_queued)):
        _queued = once(translate)
    return str(tip_(spec.description))


def held(text: str) -> str:
    """*text* as a socket holds it: the characters that end within its first 63
    bytes. A description is compared in this form, as one written again tells
    Blender of an edit, and it walks the tree for each."""
    return text.encode()[:63].decode(errors="ignore")


def _write(text_of) -> None:
    """Give every socket of every graph the description *text_of* answers."""
    from .tree import TREE_ID, declared, writing

    with writing():
        for tree in bpy.data.node_groups:
            if tree.bl_idname != TREE_ID:
                continue
            for node in tree.nodes:
                for socket in (*node.inputs, *node.outputs):
                    spec = declared(socket)  # None for a reroute and a socket the catalog has not.
                    if spec is not None:
                        text = held(text_of(spec))
                        if socket.description != text:
                            socket.description = text


def translate() -> None:
    _write(shown)


def _subscribe() -> None:
    bpy.msgbus.clear_by_owner(_OWNER)
    for name in _SWITCHES:
        bpy.msgbus.subscribe_rna(key=(bpy.types.PreferencesView, name), owner=_OWNER, args=(), notify=translate)


@persistent
def _on_load(_scene=None, _depsgraph=None):
    _subscribe()  # A load drops every subscription.
    translate()


@persistent
def _on_change(*_args):
    """An append or an undo brings sockets as another moment wrote them."""
    translate()


@persistent
def _before_save(*_args):
    _write(lambda spec: spec.description)


def _hooks():
    handlers = bpy.app.handlers
    return ((handlers.load_post, _on_load), (handlers.blend_import_post, _on_change),
            (handlers.undo_post, _on_change), (handlers.redo_post, _on_change),
            (handlers.save_pre, _before_save), (handlers.save_post, _on_change),
            (handlers.save_post_fail, _on_change))


def register() -> None:
    for rows, hook in _hooks():
        rows.append(hook)
    _subscribe()
    once(translate)  # The add-on may be turned on with a graph already open.


def unregister() -> None:
    bpy.msgbus.clear_by_owner(_OWNER)
    for rows, hook in _hooks():
        for handler in [h for h in rows if (h.__module__, h.__name__) == (hook.__module__, hook.__name__)]:
            rows.remove(handler)
    _write(lambda spec: spec.description)
