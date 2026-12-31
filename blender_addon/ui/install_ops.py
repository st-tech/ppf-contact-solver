# File: install_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# cbor2, Paramiko, and Docker installation operators.

from ..core.async_op import AsyncOperator
from ..core.utils import redraw_all_areas
from ..core.module import (
    clear_install_status,
    get_install_error_message,
    get_install_result,
    get_installing_status,
    install_module,
)
from ..i18n.text import iface_
from ..core.availability import refuse_when_unavailable


# Credit: paulthien97-ai reported the missing-module traceback on Transfer
# (GitHub issue #66).


# The install operators wait for their install to end, however long it takes:
# the thread cannot be stopped and pip gives up by itself. A clock of the
# operator's own reported "Operation timed out" while pip went on, and then
# nothing redrew the panel or reported how the install ended.
_UNTIL_IT_ENDS = float("inf")


def _report_install_failure(op) -> None:
    """Say so when the install that just ended failed: the buttons come back
    as they were, so a failed install otherwise looks like nothing happened."""
    if get_install_result() is False:
        op.report({"ERROR"}, iface_("Installation failed: {error}").format(
            error=get_install_error_message()))


# [node] action.install_cbor2
# [feature] op:ssh.install_cbor2
@refuse_when_unavailable
# Recovery path for installs where the manifest's bundled cbor2 wheel was never
# installed (the addon was copied in manually, or a 5.0->5.1 settings migration
# carried it over without reinstalling its wheels). The normal path is the wheel
# in blender_manifest.toml; this button pip-installs the matching wheel for the
# running interpreter into addons/modules, which is on sys.path. Pinned to
# 6.0.1 to match the bundled wheel set.
class REMOTE_OT_InstallCbor2(AsyncOperator):
    """Install the cbor2 library that Transfer and Run need, for an add-on that came without it"""

    bl_idname = "ssh.install_cbor2"
    bl_label = "Install cbor2 to Add-on Directory"

    timeout: float = _UNTIL_IT_ENDS
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return get_installing_status() is False

    def execute(self, context):
        clear_install_status()
        install_module(["cbor2==6.0.1"])
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        return not get_installing_status()

    def on_complete(self, context):
        _report_install_failure(self)
        redraw_all_areas(context)


# [node] action.install_paramiko
# [feature] op:ssh.install_paramiko
@refuse_when_unavailable
class REMOTE_OT_InstallParamiko(AsyncOperator):
    """Install the Paramiko library."""

    bl_idname = "ssh.install_paramiko"
    bl_label = "Install Paramiko to Add-on Directory"

    timeout: float = _UNTIL_IT_ENDS
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return get_installing_status() is False

    def execute(self, context):
        clear_install_status()
        install_module(["paramiko"])
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        return not get_installing_status()

    def on_complete(self, context):
        _report_install_failure(self)
        redraw_all_areas(context)


# [node] action.install_docker
# [feature] op:ssh.install_docker
@refuse_when_unavailable
class REMOTE_OT_InstallDocker(AsyncOperator):
    """Install the Docker library."""

    bl_idname = "ssh.install_docker"
    bl_label = "Install Docker-Py to Add-on Directory"

    timeout: float = _UNTIL_IT_ENDS
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return get_installing_status() is False

    def execute(self, context):
        clear_install_status()
        install_module(["docker"])
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        return not get_installing_status()

    def on_complete(self, context):
        _report_install_failure(self)
        redraw_all_areas(context)


classes = [
    REMOTE_OT_InstallCbor2,
    REMOTE_OT_InstallParamiko,
    REMOTE_OT_InstallDocker,
]
