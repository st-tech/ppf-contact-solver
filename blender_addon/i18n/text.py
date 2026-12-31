# File: i18n/text.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Text that is translated for the artist and English for an MCP client.
#
# A message the add-on writes is read by two audiences: the artist, on the
# panel, in the interface language, and an MCP client, which matches it
# against the tools' English descriptions. A sentence built for the panel and
# kept (the connection's error line, a probe's failure, a console line) is
# read later by either, so the text alone is not enough: it keeps the catalog
# template and the values it was filled with, and each audience renders it.
#
# ``iface_`` and ``tip_`` here are the add-on's only translators. Each answers
# a ``Message``: a ``str`` whose characters are exactly what Blender's
# ``pgettext_iface`` / ``pgettext_tip`` would have answered (so the panel,
# reports and comparisons see what they always saw), and which also knows its
# English. ``english()`` gives that English for a message, a value holding
# messages, or an exception raised with one; the MCP tool wrapper puts every
# reply through it. While a tool call runs (``english_text``), a message
# formatted into another string (an f-string, ``str.format``) is formatted as
# its English too, so a tool composing a reply from kept messages answers in
# English without knowing which of its values are messages.
#
# What loses the template: ``+``, ``"".join``, slicing, ``.strip()`` and the
# like answer a plain ``str`` of the characters. Kept text must stay a
# message: compose it with ``join`` here or ``iface_("{a} {b}").format``.

from __future__ import annotations

import threading
from collections.abc import Mapping

_local = threading.local()


def _english_now() -> bool:
    """Whether this thread is inside a tool call, which reads English."""
    return getattr(_local, "depth", 0) > 0


def reads_english() -> bool:
    """Whether what this thread writes now is for a tool call, which reads
    English."""
    return _english_now()


class english_mode:
    """While entered, messages formatted on this thread format as English.

    ``mcp.decorators.english_text`` enters it for a tool call. Thread-local:
    a solver thread writing a panel message meanwhile is not affected.
    """

    def __enter__(self):
        _local.depth = getattr(_local, "depth", 0) + 1
        return self

    def __exit__(self, *exc):
        _local.depth -= 1
        return False


def _translate(kind: str, msgid: str) -> str:
    from bpy.app import translations  # pyright: ignore

    if kind == "tip":
        return translations.pgettext_tip(msgid)
    return translations.pgettext_iface(msgid)


def _message(value):
    """*value* as a message of this module, or None when it is none.

    An add-on reload replaces this module, and a message kept across it
    (a job's outcome carried in ``bpy.app.driver_namespace``) is an instance
    of the earlier generation's class, which ``isinstance`` does not know: it
    is rebuilt here from what it holds, so it keeps its English.
    """
    if isinstance(value, Message):
        return value
    kind = type(value)
    if (
        isinstance(value, str)
        and kind.__name__ == "Message"
        and kind.__module__.endswith("i18n.text")
        and hasattr(value, "_template")
    ):
        return _rebuild(value._template, value._args, value._kwargs,
                        value._kind, value._literal, value._percent,
                        str.__str__(value))
    return None


def _english_value(value):
    """*value* as the English of a template field.

    A message gives its English, and so does an exception raised with one
    (``iface_("... {error}").format(error=exc)``). Anything else is kept as
    it is, so a field's format spec (``{count:.3f}``) still applies to it.
    """
    message = _message(value)
    if message is not None:
        return message.english
    if isinstance(value, BaseException) and any(
        _message(arg) is not None for arg in value.args
    ):
        if len(value.args) == 1:
            return _message(value.args[0]).english
        return str(tuple(english(arg) for arg in value.args))
    return value


class Message(str):
    """A catalog template, the values it was filled with, and its text.

    The ``str`` value is the text as translated when the message was made.
    ``english`` renders the template untranslated with the fields' English.
    A literal message (``literal=True``) has a template that is not a
    catalog key, as a join's ``{0}{1}``.
    """

    __slots__ = ("_template", "_args", "_kwargs", "_kind", "_literal",
                 "_percent", "_english")

    def __new__(cls, template, args=(), kwargs=None, *, kind="iface",
                literal=False, percent=False):
        kwargs = dict(kwargs or {})
        if _english_now():
            # Made inside a tool call (translation is off then anyway): the
            # characters are the English.
            text = template
        elif literal:
            text = template
        else:
            text = _translate(kind, template)
        if percent:
            text = text % (kwargs if kwargs else args)
        elif args or kwargs:
            text = text.format(*args, **kwargs)
        self = super().__new__(cls, text)
        self._template = str.__str__(template)
        self._args = tuple(args)
        self._kwargs = kwargs
        self._kind = kind
        self._literal = literal
        self._percent = percent
        self._english = None
        return self

    # str(message) and str(exc) of an exception raised with one keep it.
    def __str__(self):
        return self

    def __format__(self, spec):
        text = self.english if _english_now() else str.__str__(self)
        return format(text, spec)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    @property
    def template(self) -> str:
        return self._template

    @property
    def english(self) -> str:
        if self._english is None:
            text = self._template
            if self._percent and self._kwargs:
                text = text % {k: _english_value(v)
                               for k, v in self._kwargs.items()}
            elif self._percent:
                text = text % tuple(_english_value(a) for a in self._args)
            elif self._args or self._kwargs:
                text = text.format(
                    *(_english_value(a) for a in self._args),
                    **{k: _english_value(v) for k, v in self._kwargs.items()},
                )
            self._english = str.__str__(text)
        return self._english

    def format(self, *args, **kwargs):
        if self._args or self._kwargs or self._literal or self._percent:
            raise TypeError("a filled message cannot be formatted again")
        return Message(self._template, args, kwargs, kind=self._kind)

    def __mod__(self, values):
        if self._args or self._kwargs or self._literal or self._percent:
            raise TypeError("a filled message cannot be formatted again")
        if isinstance(values, Mapping) and not isinstance(values, str):
            # ``"%(name)s" % {"name": ...}``: the fields are named.
            return Message(self._template, (), values, kind=self._kind,
                           percent=True)
        values = values if isinstance(values, tuple) else (values,)
        return Message(self._template, values, kind=self._kind, percent=True)


def _rebuild(template, args, kwargs, kind, literal, percent, text):
    self = str.__new__(Message, text)
    self._template = template
    self._args = args
    self._kwargs = kwargs
    self._kind = kind
    self._literal = literal
    self._percent = percent
    self._english = None
    return self


def iface_(msgid):
    """The add-on's ``pgettext_iface``: *msgid* translated, as a message."""
    message = _message(msgid)
    if message is not None:
        return message
    return Message(msgid)


def tip_(msgid):
    """The add-on's ``pgettext_tip``: *msgid* translated, as a message."""
    message = _message(msgid)
    if message is not None:
        return message
    return Message(msgid, kind="tip")


def join(separator, parts):
    """``separator.join(parts)`` that keeps the messages among *parts*.

    ``str.join`` answers plain text in the language the parts were made in;
    this answers a message whose English joins the parts' English.
    """
    parts = list(parts)
    if all(_message(p) is None for p in parts) and _message(separator) is None:
        return separator.join(parts)
    template = "{0}".join("{%d}" % (i + 1) for i in range(len(parts)))
    return Message(template, (separator, *parts), literal=True)


def _shown_value(value):
    if _message(value) is not None:
        return shown(value)
    if isinstance(value, BaseException) and len(value.args) == 1 and (
        _message(value.args[0]) is not None
    ):
        return shown(value.args[0])
    return value


def shown(text):
    """*text* for the panel: a message rendered in the interface language now.

    A message kept from a tool call was made in English; one kept from the
    panel was made in the language of that moment. The panel draws what it
    keeps through this, so either reads in the artist's language as it is
    set when drawn. Plain text is returned as it is.
    """
    message = _message(text)
    if message is None or _english_now():
        return text
    text = message
    template = text._template
    if not text._literal:
        template = _translate(text._kind, template)
    if text._percent and text._kwargs:
        return template % {k: _shown_value(v) for k, v in text._kwargs.items()}
    if text._percent:
        return template % tuple(_shown_value(a) for a in text._args)
    if text._args or text._kwargs:
        return template.format(
            *(_shown_value(a) for a in text._args),
            **{k: _shown_value(v) for k, v in text._kwargs.items()},
        )
    return template


def english(value):
    """*value* with every message in it replaced by its English.

    Walks dicts (keys and values), lists and tuples; an exception raised
    with a message gives that message's English. Plain text is returned as
    it is: text that lost its template is not recovered here.
    """
    kind = type(value)
    if kind is float or kind is int or kind is bool or kind is str or value is None:
        # The bulk of a large reply (coordinates, counts, names).
        return value
    message = _message(value)
    if message is not None:
        return message.english
    if isinstance(value, dict):
        return {english(k): english(v) for k, v in value.items()}
    if isinstance(value, list):
        return [english(v) for v in value]
    if isinstance(value, tuple):
        return tuple(english(v) for v in value)
    if isinstance(value, BaseException):
        out = _english_value(value)
        return out if isinstance(out, str) else value
    return value
