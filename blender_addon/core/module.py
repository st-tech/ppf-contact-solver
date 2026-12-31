# File: module.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import importlib
import importlib.util
import os
import subprocess
import sys
import threading

from ..models.console import console
from .child_process import NO_WINDOW
from ..i18n.text import iface_


def get_install_target():
    """Return the directory where ``install_module`` drops new packages.

    Uses Blender's user ``scripts/addons/modules`` dir: it is already
    on ``sys.path``, and being outside any extension directory it
    doesn't trigger Blender 5's "Policy violation with top level
    module" warning that fires for every module loaded from inside an
    extension's tree.
    """
    import bpy  # pyright: ignore
    path = bpy.utils.user_resource("SCRIPTS", path="addons/modules", create=True)
    return os.path.normpath(path)


def import_module(name):
    """Import a module by dotted name from Blender's ``sys.path``.

    The install target (``scripts/addons/modules``) is already on
    Blender's ``sys.path``, so a plain ``importlib.import_module`` is
    all the resolution needed.
    """
    return importlib.import_module(name)


# cbor2 is the CBOR encoder used by every Transfer. It ships as a
# per-ABI wheel in blender_manifest.toml and is installed into Blender's
# extension site-packages when the packaged extension is installed
# through Blender's installer. It is NOT dropped into the
# addons/modules install target that ``module_exists`` checks, so its
# availability must be probed by import spec rather than by that path.
CBOR2_MISSING_MESSAGE = (
    "The cbor2 module is required to encode the scene but is not "
    "installed. Reinstall the extension through Blender (Get Extensions "
    "or Install from Disk) so its bundled wheel is installed, or click "
    '"Install cbor2 to Add-on Directory" in the Backend Communicator '
    "panel."
)


class Cbor2NotInstalledError(ModuleNotFoundError):
    """Raised by ``get_cbor2`` when the cbor2 wheel is not installed.

    Subclasses ``ModuleNotFoundError`` so an uncaught raise still reads
    as a missing-module error, but the dedicated type lets upload
    operators catch exactly this case and report it cleanly instead of
    surfacing a raw traceback to the user.
    """


def cbor2_available() -> bool:
    """Return whether ``import cbor2`` would succeed.

    Uses ``find_spec`` rather than ``module_exists`` because the bundled
    cbor2 wheel installs into Blender's extension site-packages, not the
    addons/modules directory that ``module_exists`` inspects. The
    recovery ``install_module(["cbor2"])`` path does land in
    addons/modules, and that is on ``sys.path`` too, so ``find_spec``
    sees cbor2 from either location.
    """
    try:
        return importlib.util.find_spec("cbor2") is not None
    except (ImportError, ValueError):
        return False


def get_cbor2():
    """Return the cbor2 module bundled via ``blender_manifest.toml``.

    Raises ``Cbor2NotInstalledError`` with an actionable message when
    the wheel is absent (e.g. the addon was copied in manually or
    carried over by a 5.0->5.1 settings migration without reinstalling
    its wheels), so the failure is recoverable instead of a raw
    ModuleNotFoundError traceback.
    """
    try:
        import cbor2
    except ModuleNotFoundError as e:
        raise Cbor2NotInstalledError(CBOR2_MISSING_MESSAGE) from e
    return cbor2


def module_exists(packages):
    """
    Check whether each package is installed at the install target.

    Args:
        packages (list): List of package names to check.

    Returns:
        bool: True if all packages exist, False otherwise.
    """
    target = get_install_target()
    return all(
        os.path.exists(os.path.join(target, package, "__init__.py"))
        for package in packages
    )


def _run_python(args: list) -> subprocess.CompletedProcess:
    """Run Blender's Python with *args*, both pipes drained and read as text.

    The child is told to write UTF-8, and its output is read as UTF-8. Left
    to itself, a Python whose output is a pipe writes in the system's locale
    encoding (an ANSI code page such as cp932 on Windows), while Blender reads
    text as UTF-8: the first line naming a path under a user folder with a
    non-ASCII name (ensurepip prints its temporary directory every time) then
    fails to decode, and an install that worked is reported as failed.

    capture_output drains both pipes via communicate(), so the child cannot
    deadlock filling an undrained OS pipe buffer.
    """
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        encoding="utf-8",
        env=env,
        creationflags=NO_WINDOW,
    )


def _failure_detail(stderr: str) -> str:
    """What a failed pip run says went wrong, short enough to report.

    stderr opens with a warning per retry, each naming a Python object by its
    address, and the panel and the report cut the middle out of a long line,
    which left only that. pip's own ``ERROR:`` lines carry the reason, and a
    retry warning is what says the package index could not be reached. The
    whole text goes to the console.
    """
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    errors = [line[len("ERROR:"):].strip() for line in lines if line.startswith("ERROR:")]
    detail = " ".join(errors) if errors else (lines[-1] if lines else "")
    if any("NewConnectionError" in line or "ConnectTimeoutError" in line for line in lines):
        detail = iface_("The package index could not be reached; check the network. {detail}").format(
            detail=detail)
    return detail


_INSTALL_KEY = "_ppf_install"


def _install_state() -> dict:
    """The install's state, kept in ``bpy.app.driver_namespace`` so it is one
    record across an add-on reload. An install thread outlives the module
    that started it: a record in module globals would leave the reloaded
    module reading "not installing, never run" while the old thread still
    runs, and accept a second install beside it. ``result`` is None when not
    run, True on success, False on failure."""
    import bpy  # pyright: ignore

    return bpy.app.driver_namespace.setdefault(
        _INSTALL_KEY,
        {"lock": threading.Lock(), "installing": False, "result": None, "error": ""},
    )


def install_module(packages):
    """
    Install a list of Python packages.

    Args:
        packages (list): List of package names to install.
    """

    rec = _install_state()
    install_mutex = rec["lock"]

    # Raised before the thread starts: until it ran, a poll read the install
    # as already over and a second one was accepted beside it.
    with install_mutex:
        rec["installing"] = True
        rec["result"] = None
        rec["error"] = ""

    def install_task():
        try:
            target_path = get_install_target()
            console.write(f"Installing packages to {target_path}: {', '.join(packages)}")

            # The return code is checked by hand rather than with
            # ``check=True``: CalledProcessError stringifies as
            # "Command '[...]' returned non-zero exit status 1." and carries
            # none of the child's stderr, and stderr is where every failure
            # worth naming lives (a read-only Python install, a stripped
            # ensurepip, a proxy). This is the message the recovery button
            # shows, so it has to carry that text.
            ensurepip_result = _run_python(["-m", "ensurepip", "--upgrade"])
            if ensurepip_result.stdout:
                console.write(ensurepip_result.stdout.strip())
            if ensurepip_result.stderr:
                console.write(ensurepip_result.stderr.strip())
            if ensurepip_result.returncode != 0:
                detail = (ensurepip_result.stderr or ensurepip_result.stdout or "").strip()
                raise RuntimeError(
                    "Could not bootstrap pip (ensurepip exited "
                    f"{ensurepip_result.returncode})"
                    + (f": {detail}" if detail else "")
                )

            process = _run_python(
                ["-m", "pip", "install", "--target", target_path] + packages
            )
            stdout, stderr = process.stdout, process.stderr

            if stdout:
                console.write(stdout.strip())
            if stderr:
                console.write(stderr.strip())

            if process.returncode != 0:
                error_msg = (
                    iface_("Failed to install {packages}: {detail}").format(
                        packages=", ".join(packages), detail=_failure_detail(stderr))
                    if stderr else
                    iface_("Failed to install {packages}").format(packages=", ".join(packages)))
                console.write(error_msg, timestamp=True)

                with install_mutex:
                    rec["result"] = False
                    rec["error"] = error_msg
            else:
                # Python's PathFinder caches a "no such package" answer
                # the first time a name is looked up under each
                # sys.path entry. Blender starts the addon with
                # scripts/addons/modules empty (or missing the names
                # we're about to install), so without invalidating
                # those caches a subsequent import_module(name) keeps
                # returning ModuleNotFoundError until the user
                # restarts Blender. Drop any partial or negatively-
                # cached sys.modules entries for the just-installed
                # names too, so a prior failed `import paramiko`
                # doesn't shadow the fresh install.
                importlib.invalidate_caches()
                for pkg in packages:
                    sys.modules.pop(pkg, None)
                success_msg = f"Successfully installed {', '.join(packages)}"
                console.write(success_msg, timestamp=True)

                with install_mutex:
                    rec["result"] = True
                    rec["error"] = ""

        except Exception as e:
            error_msg = iface_("Error during installation: {error}").format(error=e)
            console.write(error_msg, timestamp=True)

            with install_mutex:
                rec["result"] = False
                rec["error"] = error_msg
        finally:
            with install_mutex:
                rec["installing"] = False

    threading.Thread(target=install_task, daemon=True).start()


def get_installing_status():
    """Safely get the current installation status."""
    rec = _install_state()
    with rec["lock"]:
        return rec["installing"]


def get_install_result():
    """Safely get the last installation result.

    Returns:
        None: Installation never run or currently in progress
        True: Last installation succeeded
        False: Last installation failed
    """
    rec = _install_state()
    with rec["lock"]:
        return rec["result"]


def get_install_error_message():
    """Safely get the last installation error message."""
    rec = _install_state()
    with rec["lock"]:
        return rec["error"]


def clear_install_status():
    """Clear the installation status and error message."""
    rec = _install_state()
    with rec["lock"]:
        rec["result"] = None
        rec["error"] = ""
