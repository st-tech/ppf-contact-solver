# File: blender_addon/core/encoder/cbor_encode.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""CBOR upload encoder.

Used by ``encode_obj`` (mesh.py) and ``encode_param`` (params.py).
Output wraps the producer dict in the schema-version envelope
``{version, kind, payload}`` defined by
``crates/ppf-cts-formats/src/envelope.rs`` and consumed by the Rust
server.

cbor2 is imported lazily so addon load doesn't fail on installs where
the wheel hasn't been pulled in yet (e.g. the test rig, which sideloads
the addon and bypasses the manifest's wheels list). Production users
get cbor2 via ``blender_manifest.toml``; the rig prepares it through
``debug/orchestrator.py``'s ``warmup_addon_install``.

cbor2 writes the structure of a payload, a bounded part of it per step
(``_layout_steps``). The numpy arrays in it (vertex,
face, edge, UV and transform buffers, which are almost all of it) are
written here, as the bytes cbor2 writes for their ``tolist()``, without
making a Python object per element: for half a million vertices that is
tens of milliseconds instead of a second.
"""

from __future__ import annotations

import io

import numpy as np

from .steps import drain

SCHEMA_VERSION = 2

# Array elements written per step of ``dumps_envelope_steps``, and bytes
# digested per step of ``payload_digest_steps``.
ELEMENTS_PER_STEP = 1 << 17
DIGEST_BYTES_PER_STEP = 1 << 23

# A row of more elements than this is written as an array of its own.
_ROW_ELEMENTS = 64

# Arrays of at most this many elements are written many at a time.
_SMALL_ELEMENTS = 1024

# The weight of a payload's part is about the items cbor2 writes for it, an
# array counting one more per this many elements (its bytes are only copied).
_ELEMENTS_PER_WEIGHT = 128

# The weight laid out per step of ``dumps_envelope_steps`` (a few ms). Anything
# heavier is laid out in parts: a pin's configuration per vertex, the entry of
# a group of a thousand objects.
_WEIGHT_PER_STEP = 1 << 13

# A part lighter than this counts as this much, so its weight is not kept.
_LEAST_WEIGHT = 32

# Items looked at per step while the payload is weighed.
_ITEMS_PER_STEP = 1 << 14


def _head(major: int, value: int) -> bytes:
    """The CBOR head of *major* type holding *value*, in its shortest form."""
    top = major << 5
    if value < 24:
        return bytes((top | value,))
    for extra, width in ((24, 1), (25, 2), (26, 4)):
        if value < 1 << (8 * width):
            return bytes((top | extra,)) + value.to_bytes(width, "big")
    return bytes((top | 27,)) + value.to_bytes(8, "big")


def _row_layout(shape):
    """``(before, after)`` of one row of *shape*: the array heads written
    before each of its elements, and those after the last one (empty
    sub-arrays). A shape of ``()`` is one element."""
    if not shape:
        return [b""], b""
    pending = _head(4, shape[0])
    sub_before, sub_after = _row_layout(shape[1:])
    before: list[bytes] = []
    for _ in range(shape[0]):
        if sub_before:
            before.append(pending + sub_before[0])
            before.extend(sub_before[1:])
            pending = sub_after
        else:
            pending += sub_after
    return before, pending


def _element_heads(values: np.ndarray):
    """``(first, argument, width)`` of each element of the flat *values*: its
    first byte, the number that follows it big-endian, and how many bytes of
    it follow. What cbor2 writes for the Python number the element is."""
    kind = values.dtype.kind
    n = len(values)
    if kind == "f":
        number = values.astype(np.float64)
        first = np.full(n, 0xFB, dtype=np.uint8)
        width = np.full(n, 8, dtype=np.int64)
        argument = number.view(np.uint64).copy()
        # NaN and the infinities are written as half floats.
        special = ~np.isfinite(number)
        if special.any():
            first[special] = 0xF9
            width[special] = 2
            argument[special] = np.where(
                np.isnan(number[special]), 0x7E00,
                np.where(number[special] > 0, 0x7C00, 0xFC00))
        return first, argument, width
    if kind == "b":
        first = np.where(values, 0xF5, 0xF4).astype(np.uint8)
        return first, np.zeros(n, dtype=np.uint64), np.zeros(n, dtype=np.int64)
    if kind == "u":
        argument = values.astype(np.uint64)
        first = np.zeros(n, dtype=np.uint8)
    else:
        number = values.astype(np.int64)
        negative = number < 0
        argument = np.where(negative, ~number, number).astype(np.uint64)
        first = np.where(negative, 0x20, 0).astype(np.uint8)
    width = np.zeros(n, dtype=np.int64)
    extra = np.zeros(n, dtype=np.uint8)
    for limit, size, code in ((24, 1, 24), (1 << 8, 2, 25),
                              (1 << 16, 4, 26), (1 << 32, 8, 27)):
        wide = argument >= limit
        width[wide] = size
        extra[wide] = code
    small = width == 0
    first |= np.where(small, argument, extra).astype(np.uint8)
    return first, argument, width


def _encode_rows(rows: np.ndarray, before: "list[bytes]", after: bytes):
    """``(data, ends)``: the bytes of *rows* (one row per first index), laid
    out as ``_row_layout`` says, and where each row ends in them."""
    count = len(rows)
    per_row = len(before)
    if not count or not per_row:
        return after * count, np.arange(1, count + 1) * len(after)
    first, argument, width = _element_heads(rows.reshape(-1))
    lead = np.tile(
        np.array([len(b) for b in before], dtype=np.int64), count)
    lead[per_row::per_row] += len(after)
    # Where each element's first byte goes.
    start = np.cumsum(lead + 1 + width) - 1 - width
    out = np.empty(int(start[-1] + 1 + width[-1]) + len(after), dtype=np.uint8)
    out[start] = first
    for size in (1, 2, 4, 8):
        chosen = np.flatnonzero(width == size)
        if not len(chosen):
            continue
        big = argument[chosen].astype(f">u{size}").view(np.uint8).reshape(-1, size)
        at = start[chosen] + 1
        for byte in range(size):
            out[at + byte] = big[:, byte]
    for column, head in enumerate(before):
        if head:
            at = start[column::per_row] - len(head)
            for offset, byte in enumerate(head):
                out[at + offset] = byte
    at = start[per_row - 1::per_row] + 1 + width[per_row - 1::per_row]
    for offset, byte in enumerate(after):
        out[at + offset] = byte
    return out.tobytes(), at + len(after)


def _same_shape_bytes(arrays) -> "list[bytes]":
    """The bytes of each of *arrays*, all of one shape and number type."""
    before, after = _row_layout(arrays[0].shape)
    data, ends = _encode_rows(np.stack(arrays), before, after)
    ends = ends.tolist()
    return [data[a:b] for a, b in zip([0] + ends[:-1], ends)]


def _array_chunks(array: np.ndarray):
    """Yield the bytes of *array*, which are cbor2's for ``array.tolist()``."""
    if array.dtype.kind not in "fiub" or not array.ndim:
        from ..module import get_cbor2

        buffer = io.BytesIO()
        get_cbor2().dump(array.tolist(), buffer, default=_numpy_default)
        yield buffer.getvalue()
        return
    yield _head(4, len(array))
    shape = array.shape[1:]
    if int(np.prod(shape)) > _ROW_ELEMENTS:
        for sub in array:
            yield from _array_chunks(sub)
        return
    before, after = _row_layout(shape)
    step = max(1, ELEMENTS_PER_STEP // max(1, len(before)))
    for i in range(0, len(array), step):
        yield _encode_rows(array[i:i + step], before, after)[0]


def array_bytes(array: np.ndarray) -> bytes:
    return b"".join(_array_chunks(array))


def _numpy_default(encoder, value):
    """cbor2 fallback for non-natively-encodable types.

    The producer dicts contain numpy arrays (vert / face / edge /
    transform) and numpy scalars (np.float32(...) for sim params).
    cbor2 doesn't know either: an array is written as cbor2 writes its
    ``.tolist()`` and a scalar as its ``.item()``, the plain types the
    Rust serde schema decodes into (Vec<[f32; N]>, primitives).

    Tuples are already CBOR-encodable as arrays without help, so we
    don't override them here.
    """
    if isinstance(value, np.ndarray):
        encoder.write(array_bytes(value))
        return
    if isinstance(value, np.generic):
        encoder.encode(value.item())
        return
    raise TypeError(
        f"CBOR encoder cannot serialize {type(value).__name__} "
        f"(value: {value!r})"
    )


def _weigh_steps(payload, arrays: list, weights: dict):
    """Append every numpy array inside the dicts, lists and tuples of *payload*
    to *arrays*, and keep in *weights*, by ``id``, the weight of each part
    above ``_LEAST_WEIGHT``.

    An item met again right after itself (the one configuration every vertex of
    a pin shares) is looked into once.
    """
    looked = 0
    # [part, its items to come, its weight so far, the last item, its weight]
    open_parts: list = [[None, iter((payload,)), 0, None, 0]]
    while open_parts:
        part = open_parts[-1]
        for item in part[1]:
            looked += 1
            if item is part[3]:
                part[2] += part[4]
            else:
                part[3], part[4] = item, 1
                if isinstance(item, np.ndarray):
                    arrays.append(item)
                    part[4] += item.size // _ELEMENTS_PER_WEIGHT
                elif isinstance(item, dict):
                    open_parts.append([item, iter(item.values()), 1, None, 0])
                    break
                elif isinstance(item, (list, tuple)) and item:
                    # A list of plain numbers (pin indices) holds no array.
                    if not isinstance(item[0], (int, float, str)):
                        open_parts.append([item, iter(item), 1, None, 0])
                        break
                    part[4] += len(item)
                part[2] += part[4]
                if part[4] > _LEAST_WEIGHT:
                    weights[id(item)] = part[4]
            if looked >= _ITEMS_PER_STEP:
                looked = 0
                yield
        else:
            open_parts.pop()
            if open_parts:
                outer = open_parts[-1]
                outer[2] += part[2]
                outer[4] = part[2]
                if part[2] > _LEAST_WEIGHT:
                    weights[id(part[0])] = part[2]


def _written_steps(arrays):
    """``{id: bytes}`` of each of *arrays*, a list of its parts for one that
    was written in several."""
    written: dict = {}
    small: dict = {}
    pending = 0

    def write_small():
        for alike in small.values():
            for array, data in zip(alike, _same_shape_bytes(alike)):
                written[id(array)] = data
        small.clear()

    for array in arrays:
        if id(array) in written:
            continue
        if array.ndim and array.size <= _SMALL_ELEMENTS and array.dtype.kind in "fiub":
            written[id(array)] = b""  # its place, so that it is taken up once
            small.setdefault((array.dtype.str, array.shape), []).append(array)
            # An array of its own costs about this many elements.
            pending += array.size + 16
        else:
            chunks = written[id(array)] = []
            for chunk in _array_chunks(array):
                chunks.append(chunk)
                pending += len(chunk) // 8
                if pending >= ELEMENTS_PER_STEP:
                    write_small()
                    pending = 0
                    yield
        if pending >= ELEMENTS_PER_STEP:
            write_small()
            pending = 0
            yield
    write_small()
    return written


def _layout_steps(value, weights: dict, written: dict, dumps, out):
    """Write ``dumps(value)`` to the stream *out*, about ``_WEIGHT_PER_STEP``
    of it per step: a map is its head and then each key and value, a list its
    head and then each item."""
    if weights.get(id(value), 0) <= _WEIGHT_PER_STEP:
        out.write(dumps(value))
        return
    if isinstance(value, np.ndarray):
        size = 0
        for chunk in written[id(value)]:  # heavy, so in parts
            out.write(chunk)
            size += len(chunk)
            if size >= DIGEST_BYTES_PER_STEP:
                size = 0
                yield
        yield
        return
    keyed = isinstance(value, dict)
    major = 5 if keyed else 4
    out.write(_head(major, len(value)))
    light = {} if keyed else []
    weight = 0

    def write_light():
        # A map or a list of its own, without its head.
        if light:
            out.write(memoryview(dumps(light))[len(_head(major, len(light))):])
            light.clear()

    for entry in (value.items() if keyed else value):
        item = entry[1] if keyed else entry
        heavy = weights.get(id(item), _LEAST_WEIGHT)
        if heavy > _WEIGHT_PER_STEP:
            write_light()
            if keyed:
                out.write(dumps(entry[0]))
            yield from _layout_steps(item, weights, written, dumps, out)
            continue
        if keyed:
            light[entry[0]] = item
        else:
            light.append(item)
        weight += heavy
        if weight >= _WEIGHT_PER_STEP:
            weight = 0
            write_light()
            yield
    write_light()


def dumps_envelope_steps(kind: str, payload):
    """:func:`dumps_envelope` in steps (``steps.drain``): the payload is
    weighed, its arrays are written, and cbor2 lays the structure around them,
    a part of each per step."""
    from ..module import get_cbor2

    cbor2 = get_cbor2()
    envelope = {"version": SCHEMA_VERSION, "kind": kind, "payload": payload}
    arrays: list = []
    weights: dict[int, int] = {}
    yield from _weigh_steps(envelope, arrays, weights)
    written = yield from _written_steps(arrays)

    def default(encoder, value):
        data = written.get(id(value))
        if data is None:
            _numpy_default(encoder, value)
        elif isinstance(data, bytes):
            encoder.write(data)
        else:
            for chunk in data:
                encoder.write(chunk)

    # The stream hands its buffer over: the parts are copied once, a step at a
    # time, where a join copied all of them in one.
    out = io.BytesIO()
    yield from _layout_steps(
        envelope, weights, written,
        lambda item: cbor2.dumps(item, default=default), out)
    yield
    return out.getvalue()


def dumps_envelope(kind: str, payload) -> bytes:
    """Wrap ``payload`` in the schema-version envelope and emit CBOR bytes.

    Args:
        kind: payload type tag, e.g. ``"Scene"`` or ``"Param"``. Must
            match the consumer's expected kind or it'll be rejected.
        payload: producer dict (data tree from ``_build_obj_data`` or
            ``_build_param_dict``). Numpy arrays and scalars inside
            are converted via ``_numpy_default``.

    Returns:
        CBOR-encoded bytes ready for ``upload_atomic``.
    """
    return drain(dumps_envelope_steps(kind, payload))


def payload_digest_steps(encoded: bytes):
    """:func:`payload_digest` in steps (``steps.drain``)."""
    import hashlib

    digest = hashlib.blake2b(digest_size=32)
    view = memoryview(encoded)
    for i in range(0, len(view), DIGEST_BYTES_PER_STEP):
        digest.update(view[i:i + DIGEST_BYTES_PER_STEP])
        yield
    return digest.hexdigest()


def payload_digest(encoded: bytes) -> str:
    """The fingerprint of an encoded payload: its BLAKE2b digest (32 bytes),
    in hex.

    The upload and every drift check (Run, Resume, MCP) hash the whole
    payload, which a Fluid Flow's volume can make hundreds of megabytes.
    BLAKE2b runs at about 0.8 GB/s in every build of Blender measured
    (2026-10-06), while SHA-256 there depends on the CPU's SHA instructions
    reaching Blender's bundled Python: 2.2 GB/s on dev-head's x86 and 0.08
    GB/s in Blender 5.2 on an Apple M2, where 365 MB took 4.8 s per check.
    The server stores the digest as an opaque string, so only this function
    has to agree with itself.
    """
    return drain(payload_digest_steps(encoded))
