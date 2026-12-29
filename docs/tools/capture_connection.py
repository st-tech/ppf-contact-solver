"""Fill the Backend Communicator with a representative connection.

Passed to ``blender_addon/capture.sh --pre-python`` and steered by
``PPF_CAPTURE_CONNECTION`` (one of the ``server_type`` enum values in
``blender_addon/ui/state.py``, default ``CUSTOM`` = plain SSH).

Why fill anything at all: the connection pages show which fields a given
transport asks for, and an all-empty panel makes the rows hard to tell
apart at documentation width. The values below are deliberately generic
placeholders: a reader should see the SHAPE of the form, not a working
host, and not whoever regenerated the screenshot last.

Optional switches, each ``1`` to turn it on:

``PPF_CAPTURE_MISSING``
    Leave the module install banner as a fresh Blender shows it. Without
    it the panel is drawn as on a Blender that has paramiko and docker-py.

``PPF_CAPTURE_COLLAPSED``
    Close the Connection box, to show the profile row alone.

``PPF_CAPTURE_PROFILE``
    Load a two-entry connection profile, so the profile row shows its
    dropdown and icon buttons.

``PPF_CAPTURE_DEBUG``
    Tick Debug Options.

A Windows Native capture gets a stand-in folder literally named ``C:\\ppf``
under ``/tmp``, so the Linux capture reads the path a Windows user sees.

A Linux Native or macOS Native capture gets a stand-in solver folder under
``/tmp`` holding empty server files, which is all the panel looks at before
Connect.
"""

import os
import sys

import bpy

from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data

# Only the fields the panel draws for the chosen type need to be set;
# the rest stay at their defaults and are not drawn.
PLACEHOLDERS = {
    "host": "gpu-host.example.com",
    "username": "alice",
    "key_path": "/home/alice/.ssh/id_ed25519",
    "ssh_remote_path": "/home/alice/ppf-contact-solver",
    "command": "ssh -p 2222 -i ~/.ssh/gpu_key alice@gpu-host.example.com",
    "docker_path": "/root/ppf-contact-solver",
}

ROOT = "/tmp/ppf-contact-solver"
PROFILE = "/tmp/ppf-docs-profile/connection_profile.toml"
PROFILE_TEXT = """\
["Lab GPU"]
type = "SSH"
host = "gpu-host.example.com"
username = "alice"
remote_path = "/home/alice/ppf-contact-solver"

["Local Docker"]
type = "Docker"
container = "ppf-contact-solver"
docker_path = "/root/ppf-contact-solver"
"""


def _flag(name: str) -> bool:
    return os.environ.get(name, "") == "1"


def _stand_in_solver(backends) -> None:
    for backend in backends:
        folder = os.path.join(ROOT, "target", backend, "release")
        os.makedirs(folder, exist_ok=True)
        server = os.path.join(folder, "ppf-cts-server")
        with open(server, "wb"):
            pass
        os.chmod(server, 0o755)


def _stand_in_windows_solver() -> str:
    os.makedirs("/tmp/ppf-docs-win", exist_ok=True)
    os.chdir("/tmp/ppf-docs-win")
    root = "C:\\ppf"
    for backend in ("cuda", "rocm", "cpu"):
        folder = os.path.join(root, "target", backend, "release")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "ppf-cts-server.exe"), "wb"):
            pass
    return root


def main() -> None:
    server_type = os.environ.get("PPF_CAPTURE_CONNECTION", "CUSTOM")
    root = get_addon_data(bpy.context.scene)
    state = root.ssh_state

    if _flag("PPF_CAPTURE_PROFILE"):
        os.makedirs(os.path.dirname(PROFILE), exist_ok=True)
        with open(PROFILE, "w", encoding="utf-8") as f:
            f.write(PROFILE_TEXT)
        bpy.ops.ssh.open_profile(filepath=PROFILE)

    state.server_type = server_type
    for field, value in PLACEHOLDERS.items():
        setattr(state, field, value)

    if server_type == "WIN_NATIVE":
        state.win_native_path = _stand_in_windows_solver()
    elif server_type == "LINUX_NATIVE":
        _stand_in_solver(("cuda", "rocm", "cpu"))
        state.linux_native_path = ROOT
    elif server_type == "MAC_NATIVE":
        _stand_in_solver(("metal", "cpu"))
        state.mac_native_path = ROOT

    if not _flag("PPF_CAPTURE_MISSING"):
        for name in ("ui.main_panel", "ui.connection_ops"):
            module = sys.modules[f"bl_ext.user_default.ppf_contact_solver.{name}"]
            module.module_exists = lambda _names: True

    if _flag("PPF_CAPTURE_COLLAPSED"):
        root.state.show_connection = False
    if _flag("PPF_CAPTURE_DEBUG"):
        root.state.debug_mode = True
        root.state.reload_port = 8765

    print(f"capture_connection: server_type={server_type}")


main()
