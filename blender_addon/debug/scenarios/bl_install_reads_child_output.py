# File: scenarios/bl_install_reads_child_output.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An install reads what its Python child writes, whatever the system's code
# page and whatever the user's folder is called.
#
# A Python whose output is a pipe writes in the locale's encoding, which on
# Windows is an ANSI code page (cp932 in Japan), and ensurepip prints the
# temporary folder it unpacks into, under the user's own folder, on every run.
# The add-on read that output as UTF-8, so with a user folder named in
# Japanese the first line failed to decode and the install was reported as
# "'utf-8' codec can't decode", whatever pip had done.
#
# The driver gives the child what such a Windows gives it: its temporary
# folder is named in Japanese, and its output encoding is cp932. pip is held
# to no index, so nothing is fetched or written: the install fails for a
# reason pip states, and that reason is what must reach get_install_status.
#
#   A. install_reports_pip_not_a_decode: install_docker over the tool (with
#      the library reported missing, so the button's tool runs) ends with
#      last_result false and pip's own words, not a decode error.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

# headless-ok: the install runs on its own thread and is polled.

_DRIVER_BODY = r"""
import os
import tempfile
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    mod = lambda name: __import__(pkg + "." + name, fromlist=["x"])
    registry = mod("mcp.decorators").get_handler_registry()
    module = mod("core.module")

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    folder = tempfile.mkdtemp(prefix="ppf_install_")
    japanese = os.path.join(folder, "安藤")
    os.makedirs(japanese)
    names = ("TMPDIR", "TEMP", "TMP", "PYTHONIOENCODING", "PIP_NO_INDEX",
             "PIP_FIND_LINKS", "PIP_DISABLE_PIP_VERSION_CHECK")
    saved = {name: os.environ.get(name) for name in names}
    real_exists = module.module_exists
    started = finished = None
    try:
        for name in ("TMPDIR", "TEMP", "TMP"):
            os.environ[name] = japanese
        os.environ["PYTHONIOENCODING"] = "cp932"
        os.environ["PIP_NO_INDEX"] = "1"
        os.environ["PIP_FIND_LINKS"] = japanese
        os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        module.clear_install_status()
        module.module_exists = lambda packages: False
        started = tool("install_docker")
        module.module_exists = real_exists
        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline:
            finished = tool("get_install_status")
            if not finished.get("installing"):
                break
            time.sleep(0.5)
    finally:
        module.module_exists = real_exists
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    error = (finished or {}).get("last_error") or ""
    dh.record(
        "A_install_reports_pip_not_a_decode",
        (started or {}).get("status") == "success"
        and finished is not None and not finished.get("installing")
        and finished.get("last_result") is False
        and "codec" not in error and "docker" in error,
        {"started": started, "finished": finished},
    )
    module.clear_install_status()

    saved_env = {name: os.environ.get(name) for name in
                 ("PIP_INDEX_URL", "PIP_RETRIES", "PIP_NO_INDEX")}
    try:
        # A port nothing listens on: pip is refused, as with no network.
        os.environ["PIP_INDEX_URL"] = "http://127.0.0.1:9/simple"
        os.environ["PIP_RETRIES"] = "1"
        os.environ.pop("PIP_NO_INDEX", None)
        module.module_exists = lambda packages: False
        started = tool("install_docker")
        module.module_exists = real_exists
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            finished = tool("get_install_status")
            if not finished.get("installing"):
                break
            time.sleep(0.5)
    finally:
        module.module_exists = real_exists
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    error = (finished or {}).get("last_error") or ""
    dh.record(
        "B_unreachable_index_is_said",
        finished is not None and finished.get("last_result") is False
        and "could not be reached" in error
        and "No matching distribution" in error
        and "0x" not in error and "Retrying" not in error,
        {"finished": finished},
    )
    module.clear_install_status()

    install_ui = mod("ui.install_ops")
    clocks = {name: getattr(install_ui, name).timeout for name in (
        "REMOTE_OT_InstallCbor2", "REMOTE_OT_InstallParamiko",
        "REMOTE_OT_InstallDocker")}
    dh.record("C_install_has_no_clock_of_its_own",
              all(value == float("inf") for value in clocks.values()),
              {name: str(value) for name, value in clocks.items()})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
