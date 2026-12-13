# File: scenarios/bl_cbor_arrays.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The upload encoder writes numpy arrays itself, byte for byte as cbor2
# writes their ``tolist()``, and in steps.
#
# Handing cbor2 the lists made a Python number per element, which on a half
# million vertices was a second of every Transfer and drift check. The arrays
# are now written from their buffers; the upload's fingerprint must not move.
#
# Subtests:
#   A. bytes_match_cbor2: every element kind, shape and special value encodes
#      to cbor2's bytes, inside an envelope too.
#   B. no_element_objects: an envelope of arrays hands cbor2 no list of
#      elements.
#   C. steps_grow_with_the_payload: a payload four times as long takes about
#      four times as many steps, so no step holds the whole array.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Encodes only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import numpy as np

    dh = DriverHelpers(pkg, result)
    ce = __import__(pkg + ".core.encoder.cbor_encode",
                    fromlist=["dumps_envelope"])
    cbor2 = __import__(pkg + ".core.module", fromlist=["get_cbor2"]).get_cbor2()

    def plain(encoder, value):
        encoder.encode(value.tolist() if isinstance(value, np.ndarray)
                       else value.item())

    def reference(payload):
        return cbor2.dumps({"version": ce.SCHEMA_VERSION, "kind": "Scene",
                            "payload": payload}, default=plain)

    rng = np.random.default_rng(3)
    ints = [0, 1, 23, 24, 255, 256, 65535, 65536, 2**32 - 1, 2**32, -1, -24,
            -25, -256, -257, -65537]
    floats = [0.0, -0.0, 1.5, 1e-45, 1e38, np.nan, np.inf, -np.inf]
    arrays = []
    for shape in ((0,), (1,), (30,), (0, 3), (3, 0), (7, 3), (40, 3, 2),
                  (4, 4), (2, 30, 3), (2, 100), (2, 0, 3)):
        n = int(np.prod(shape))
        for dtype in (np.float32, np.float64):
            values = rng.standard_normal(n)
            if n:
                values[rng.integers(0, n, min(n, 6))] = rng.choice(floats, min(n, 6))
            arrays.append(values.astype(dtype).reshape(shape))
        for dtype in (np.int8, np.int32, np.int64, np.uint8, np.uint32,
                      np.uint64):
            info = np.iinfo(dtype)
            fit = [v for v in ints if info.min <= v <= info.max]
            arrays.append(np.array(
                [fit[i] for i in rng.integers(0, len(fit), n)] ,
                dtype=dtype).reshape(shape))
        arrays.append((rng.random(n) < 0.5).reshape(shape))
    differs = [f"{a.dtype}{a.shape}" for a in arrays
               if ce.dumps_envelope("Scene", [a]) != reference([a])]
    tree = [{"object": [{"vert": a, "pin": [1, 2, 3], "t": (1, 2.5, "s"),
                         "z": np.float32(np.nan), "n": None, "b": True}
                        for a in arrays[::7]], "type": "SHELL"}]
    if ce.dumps_envelope("Scene", tree) != reference(tree):
        differs.append("envelope")
    dh.record("A_bytes_match_cbor2", not differs, {"differs": differs[:20]})

    big = [rng.standard_normal((60000, 3)).astype(np.float32),
           np.arange(180000, dtype=np.uint32).reshape(-1, 3)]
    listed = []
    real_dumps = cbor2.dumps

    class Watch:
        def dumps(self, obj, default=None):
            def watched(encoder, value):
                before = encoder.encode

                class Proxy:
                    def encode(self, item):
                        if isinstance(item, list):
                            listed.append(len(item))
                        before(item)

                    write = staticmethod(encoder.write)

                default(Proxy(), value)

            return real_dumps(obj, default=watched)

        def __getattr__(self, name):
            return getattr(cbor2, name)

    module = __import__(pkg + ".core.module", fromlist=["get_cbor2"])
    real_get = module.get_cbor2
    module.get_cbor2 = lambda: Watch()
    try:
        ce.dumps_envelope("Scene", [{"vert": big[0], "face": big[1]}])
    finally:
        module.get_cbor2 = real_get
    dh.record("B_no_element_objects", not listed, {"lists": listed[:5]})

    def count_steps(rows):
        steps = ce.dumps_envelope_steps(
            "Scene", [{"vert": np.zeros((rows, 3), dtype=np.float32)}])
        return sum(1 for _ in steps)

    counts = [count_steps(100000), count_steps(400000)]
    dh.record("C_steps_grow_with_the_payload",
              counts[0] >= 2 and counts[1] >= 2.5 * counts[0],
              {"steps": counts})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
