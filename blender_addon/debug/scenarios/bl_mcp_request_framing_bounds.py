# File: scenarios/bl_mcp_request_framing_bounds.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the bytes around a request body may take. The body is bounded by
# _MAX_POST_BYTES; the framing was not, so a slow client could keep a request
# thread reading framing for the whole read deadline, at any length.
#
#   A. a_long_trailer_is_refused: a chunked body whose trailer section holds
#      many lines, and one holding a single long line, are answered 431 and
#      run nothing; a short trailer is still read.
#   B. a_long_chunk_line_is_refused: a chunk-size line with an extension of
#      thousands of bytes is answered 400, and one with a short extension is
#      read; chunk framing past its total (many extended chunks) is refused.
#   C. a_long_header_section_is_refused: ninety header fields of a
#      kilobyte each are answered 431 and run nothing.
#   E. a_huge_content_length_is_refused_as_too_large: a Content-Length of
#      thousands of digits is answered 400 "too large", with and without
#      Expect: 100-continue (it was a 500 internal error, and with Expect a
#      dropped connection); leading zeros are still the number they spell.
#   D. refusals_free_their_resources: after all of the above no request
#      thread, event stream or session entry is left behind.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def module(name):
    return __import__(pkg + "." + name, fromlist=["_"])


try:
    subs = module("mcp.subscriptions")
    port, _ = mcp_start_server(pkg, mcp_alloc_free_port())

    def raw(text, seconds=8.0):
        client = socket.create_connection(("127.0.0.1", port), timeout=seconds)
        client.sendall(text if isinstance(text, bytes) else text.encode())
        data = b""
        try:
            while True:
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
        except OSError as exc:
            data += ("<%s>" % type(exc).__name__).encode()
        client.close()
        return data.decode("utf-8", "replace")

    def status(text):
        try:
            return int(text.split(" ", 2)[1])
        except Exception:
            return 0

    head = ("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: application/json\r\n"
            "Content-Type: application/json\r\n")
    discover = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "server/discover"})
    size = "%x" % len(discover)
    chunked = head + "Transfer-Encoding: chunked\r\n\r\n"

    def settled():
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if threading.active_count() <= baseline + 1:
                break
            time.sleep(0.1)
        return threading.active_count()

    time.sleep(0.5)
    baseline = threading.active_count()

    # ----- A ---------------------------------------------------------
    short = raw(chunked + "%s\r\n%s\r\n0\r\nX-T: 1\r\n\r\n" % (size, discover))
    many = raw(chunked + "%s\r\n%s\r\n0\r\n%s\r\n" % (
        size, discover, "".join("X-T%d: %s\r\n" % (i, "v" * 60) for i in range(300))))
    one = raw(chunked + "%s\r\n%s\r\n0\r\nX-T: %s\r\n\r\n" % (
        size, discover, "v" * 30000))
    mcp_check(result, "A_a_long_trailer_is_refused",
              status(short) == 200 and '"resultType"' in short
              and status(many) == 431 and status(one) == 431
              and '"resultType"' not in many + one,
              {"short": short[:60], "many": many[:60], "one": one[:60]})

    # ----- B ---------------------------------------------------------
    long_extension = raw(chunked + "%s;%s\r\n%s\r\n0\r\n\r\n" % (
        size, "e" * 5000, discover))
    short_extension = raw(chunked + "%s;%s\r\n%s\r\n0\r\n\r\n" % (
        size, "e" * 100, discover))
    # Valid JSON, split in many chunks each with a long extension: the framing
    # alone passes the total without the body passing its own.
    padded = '{"jsonrpc":"2.0","id":9,"method":"server/discover"}' + " " * 400
    pieces = "".join("1;%s\r\n%s\r\n" % ("e" * 4000, ch) for ch in padded)
    total_framing = raw(chunked + pieces + "0\r\n\r\n")
    mcp_check(result, "B_a_long_chunk_line_is_refused",
              status(long_extension) == 400 and "over" in long_extension
              and status(short_extension) == 200
              and '"resultType"' in short_extension
              and "framing" in total_framing
              and '"resultType"' not in total_framing,
              {"long": long_extension[-120:], "short": short_extension[:60],
               "total": total_framing[-160:]})

    # ----- C ---------------------------------------------------------
    fields = "".join("X-F%d: %s\r\n" % (i, "h" * 1000) for i in range(90))
    wide = raw(head + "Content-Length: %d\r\n%s\r\n%s" % (len(discover), fields, discover))
    narrow = raw(head + "Content-Length: %d\r\n\r\n%s" % (len(discover), discover))
    mcp_check(result, "C_a_long_header_section_is_refused",
              status(wide) == 431 and '"resultType"' not in wide
              and status(narrow) == 200 and '"resultType"' in narrow,
              {"wide": wide[:80], "narrow": narrow[:60]})

    # ----- E ---------------------------------------------------------
    digits = "9" * 5000
    huge = raw(head + "Content-Length: %s\r\n\r\n" % digits)
    huge_expect = raw(head + "Expect: 100-continue\r\nContent-Length: %s\r\n\r\n" % digits)
    zeros = raw(head + "Content-Length: %s%d\r\n\r\n%s" % (
        "0" * 5000, len(discover), discover))
    mcp_check(result, "E_a_huge_content_length_is_refused_as_too_large",
              status(huge) == 400 and "too large" in huge
              and status(huge_expect) == 400 and "too large" in huge_expect
              and "100 Continue" not in huge_expect
              and status(zeros) == 200 and '"resultType"' in zeros,
              {"huge": huge[:200], "expect": huge_expect[:200], "zeros": zeros[:60]})

    # ----- D ---------------------------------------------------------
    threads = settled()
    mcp_check(result, "D_refusals_free_their_resources",
              threads <= baseline + 1 and getattr(subs, "_open_streams", 0) == 0,
              {"threads": threads, "baseline": baseline,
               "streams": getattr(subs, "_open_streams", None)})
except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
