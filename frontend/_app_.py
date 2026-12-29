# File: _app_.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

from . import _disk_
import os
import pickle

from typing import Optional

from ._asset_ import AssetManager
from ._extra_ import Extra
from ._mesh_ import MeshManager
from ._plot_ import PlotManager
from ._scene_ import SceneManager
from ._session_ import FixedSession, ParamManager, SessionManager
from ._utils_ import Utils, confine

from . import _rust  # type: ignore[attr-defined]


def _suppress_stale_widget_errors():
    """Suppress TraitErrors caused by stale widget state in saved notebooks.

    When a notebook with saved widget state is loaded, IPY_MODEL_* references
    may point to non-existent widget models, causing TraitErrors. This function
    patches ipywidgets to silently ignore these specific errors.
    """
    try:
        import ipywidgets.widgets.widget as widget_module

        from traitlets import TraitError

        original_set_state = widget_module.Widget.set_state

        def patched_set_state(self, sync_data):
            try:
                original_set_state(self, sync_data)
            except TraitError as e:
                # Suppress errors about stale IPY_MODEL references
                if "IPY_MODEL_" in str(e):
                    pass  # Silently ignore stale widget state errors
                else:
                    raise

        widget_module.Widget.set_state = patched_set_state
    except ImportError:
        pass  # ipywidgets not available


# Apply the patch when this module is imported
_suppress_stale_widget_errors()


# [feature] frontend:App
class App:
    """High-level entry point for the simulation frontend.

    An ``App`` bundles together the mesh, asset, scene, and session managers
    used to build and run a simulation. It is the canonical starting point
    for notebooks and scripts, typically constructed via :meth:`App.create`
    (new) or :meth:`App.load` (resume).

    Example:
        Build a trivial scene and run it to completion::

            from frontend import App

            app = App.create("intro")

            V, F = app.mesh.square(res=32)
            app.asset.add.tri("sheet", V, F)

            scene = app.scene.create().add("sheet").build()
            session = app.session.create(scene).build()
            session.start(blocking=True)
    """

    # [feature] frontend:App.create
    @staticmethod
    def create(name: str, cache_dir: str = "") -> "App":
        """Start a new application.

        Args:
            name (str): The name of the application.
            cache_dir (str): The directory used to store cached files. If empty, defaults to ``<tree root>/cache/ppf-cts`` for a tree that keeps its own state (Windows, and any packaged distribution), and to ``~/.cache/ppf-cts`` for a developer checkout elsewhere.

        Returns:
            App: A new instance of the App class.

        Example:
            Register a mesh as an asset, drop it into a scene, and run a
            short simulation::

                from frontend import App

                app = App.create("hello")

                V, F = app.mesh.square(res=64, ex=[1, 0, 0], ey=[0, 0, 1])
                app.asset.add.tri("sheet", V, F)

                scene = app.scene.create()
                scene.add("sheet").at(0, 0.6, 0)
                scene = scene.build()

                session = app.session.create(scene)
                session.param.set("frames", 60).set("dt", 0.01)
                session = session.build()
                session.start(blocking=True)
                session.export.animation().zip()
        """
        cache_dir = _disk_.output(cache_dir)
        return App(name, True, cache_dir)

    # [feature] frontend:App.load
    @staticmethod
    def load(name: str, cache_dir: str = "") -> "App":
        """Load the saved state of the application if it exists.

        If no saved state is found on disk, a fresh App is initialized instead.

        Args:
            name (str): The name of the application.
            cache_dir (str): The directory used to store cached files. If empty, defaults to ``<tree root>/cache/ppf-cts`` for a tree that keeps its own state (Windows, and any packaged distribution), and to ``~/.cache/ppf-cts`` for a developer checkout elsewhere.

        Returns:
            App: A new instance of the App class.

        Example:
            Resume a named app, reusing the previously saved assets and
            scene when available::

                from frontend import App

                app = App.load("drape")
                print(app.asset.list())
        """
        cache_dir = _disk_.output(cache_dir)
        return App(name, False, cache_dir)

    # [feature] frontend:App.get_proj_root
    @staticmethod
    def get_proj_root() -> str:
        """Find the root directory of the project.

        Returns:
            str: Path to the root directory of the project (parent of frontend).

        Example:
            Resolve paths relative to the project root (for example, the
            bundled ``src`` directory)::

                import os
                from frontend import App

                src_dir = os.path.join(App.get_proj_root(), "src")
                print(os.path.isdir(src_dir))
        """
        return _rust.scene_project_root_from_frontend_file(os.path.abspath(__file__))

    # [feature] frontend:App.get_default_param
    @staticmethod
    def get_default_param() -> ParamManager:
        """Get default parameters for the application.

        Returns:
            ParamManager: The default parameters.

        Example:
            Inspect the default value of a solver parameter before
            building a session::

                from frontend import App

                param = App.get_default_param()
                print(param.get("gravity"))
        """
        return ParamManager()

    # [feature] frontend:App.busy
    @staticmethod
    def busy() -> bool:
        """Return whether a simulation is currently running.

        Returns:
            bool: True if a simulation is running, False otherwise.

        Example:
            Guard against starting a second simulation while one is
            still in progress::

                from frontend import App

                if App.busy():
                    print("solver is still running; skipping")
                else:
                    print("ready to start a new session")
        """
        return Utils.busy()

    # [feature] frontend:App.is_fast_check
    @staticmethod
    def is_fast_check() -> bool:
        """Check if fast check mode is enabled.

        Fast check mode forces simulations to run for only 1 frame,
        enabling quick validation of all examples.

        Returns:
            bool: True if fast check mode is enabled.

        Example:
            Branch on fast-check mode to shorten a CI run::

                from frontend import App

                frames = 1 if App.is_fast_check() else 200
                print("frames:", frames)
        """
        return Utils.is_fast_check()

    # [feature] frontend:App.set_fast_check
    @staticmethod
    def set_fast_check(enabled: bool = True):
        """Set fast check mode.

        When enabled, simulations are forced to run for only 1 frame,
        enabling quick validation of examples.

        Args:
            enabled: Whether to enable fast check mode. Defaults to True.

        Example:
            Enable fast-check mode before building a session to run a
            single-frame smoke test::

                from frontend import App

                App.set_fast_check(True)
                assert App.is_fast_check()
        """
        Utils.set_fast_check(enabled)

    # [feature] frontend:App.terminate
    @staticmethod
    def terminate():
        """Terminate every solver running on this machine.

        That includes runs of other notebooks, sessions and Blender projects.
        To end only one session's run, use the session's own controls.

        Example:
            Stop a stuck solver process before starting a new run::

                from frontend import App

                if App.busy():
                    App.terminate()
        """
        Utils.terminate()

    # [feature] frontend:App.list_backends
    @staticmethod
    def list_backends() -> dict[str, str]:
        """List the solver backends built into this tree or distribution.

        A fact about the disk, not about the machine: whether a backend has
        a usable device here is :meth:`probe_backend`'s question, and which
        one a run uses is :meth:`get_backend`'s.

        Returns:
            dict[str, str]: The backend name (``"cuda"``, ``"rocm"``,
            ``"metal"`` or ``"cpu"``) mapped to the directory holding its
            build.

        Example:
            See which builds a distribution carries::

                from frontend import App

                print(App.list_backends())
                # {'cuda': '.../target/cuda/release', 'cpu': '.../target/cpu/release'}
        """
        from . import list_backends

        return list_backends()

    # [feature] frontend:App.probe_backend
    @staticmethod
    def probe_backend(name: str):
        """Ask backend ``name``'s own solver whether it can run on this machine.

        An unusable answer is not an error: it is what the automatic choice
        behind :meth:`get_backend` reads. The answer is remembered for the
        solver binary that gave it, so asking twice runs the solver once and a
        rebuilt solver is asked again.

        Args:
            name (str): A backend :meth:`list_backends` reports.

        Returns:
            A named tuple ``(backend, usable, detail, stamp)``. ``detail`` is
            the device's name when ``usable`` is true and the backend's own
            reason when it is not.

        Raises:
            RuntimeError: If there is no ``name`` build here.

        Example:
            Check whether the ROCm build finds a GPU before choosing it::

                from frontend import App

                answer = App.probe_backend("rocm")
                print(answer.usable, answer.detail)
        """
        from . import probe_backend

        return probe_backend(name)

    # [feature] frontend:App.get_backend
    @staticmethod
    def get_backend() -> str:
        """Return the backend the next run in this process uses.

        An explicit choice comes first and never falls back:
        :meth:`set_backend`'s, else the build ``CARGO_TARGET_DIR`` names.
        Otherwise the choice is automatic: the first of CUDA, ROCm and Metal
        whose own solver reports a usable device, and failing that the CPU
        backend, which prints one line naming what each GPU backend reported.

        Returns:
            str: The backend name.

        Raises:
            RuntimeError: If nothing can be chosen, naming why.

        Example:
            Print which backend a notebook will run on::

                from frontend import App

                print(App.get_backend())
        """
        from . import get_backend

        return get_backend()

    # [feature] frontend:App.set_backend
    @staticmethod
    def set_backend(name: Optional[str]):
        """Choose the backend this process's runs use.

        A backend with no build here is refused at once rather than at the
        next run, and an explicit choice never falls back to another backend:
        naming a GPU backend on a machine that cannot run it is an error where
        the automatic choice would have selected the CPU backend and said so.

        ``None`` returns to the automatic choice, except where
        ``CARGO_TARGET_DIR`` is set: the build that variable names is itself
        an explicit choice, and unsetting it is what returns the process to
        the automatic rule there.

        Args:
            name (Optional[str]): ``"cuda"``, ``"rocm"``, ``"metal"`` or
                ``"cpu"``, or ``None`` for the automatic choice.

        Raises:
            ValueError: If ``name`` is not one of those backends.
            RuntimeError: If there is no ``name`` build here. The previous
                choice stays in effect.

        Example:
            Run on the CPU build on a machine that also has a GPU build::

                from frontend import App

                App.set_backend("cpu")
                app = App.create("drape")
        """
        from . import set_backend

        set_backend(name)

    # [feature] frontend:App.recover
    @staticmethod
    def recover(name: str) -> FixedSession:
        """Recover the fixed session previously saved under ``name``.

        The session is located via a symlink in the data directory (or, on
        Windows, a ``.txt`` fallback file holding the target path), and
        otherwise via a fallback ``{data_dir}/{name}/session`` directory.

        Args:
            name (str): The name used to identify the session.

        Returns:
            FixedSession: The recovered fixed session.

        Raises:
            Exception: If no recoverable session can be found for ``name``.

        Example:
            Resume a long-running session after restarting the kernel
            and inspect its current status::

                from frontend import App

                session = App.recover("drape")
                print(session.finished())
        """
        from . import _cbor_bridge_ as _cbor

        data_dir = App.get_data_dirpath()
        pickle_path = _rust.recover_session_path(name, data_dir)
        return _cbor.load_pickle_payload(pickle_path, _cbor.KIND_FIXED_SESSION)

    # [feature] frontend:App.get_data_dirpath
    @staticmethod
    def get_data_dirpath():
        """The folder this source tree keeps its sessions in, named for its git branch.

        The name is ``unknown`` when no branch is found.
        """
        return _rust.get_data_dirpath(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )

    def __init__(self, name: str, renew: bool, cache_dir: str = ""):
        """Initialize the App.

        Creates an App instance with the given name. When ``renew`` is
        False, the constructor attempts to load a previously saved app
        pickle from disk; if none exists, it initializes a fresh state.

        Args:
            name (str): The name of the application.
            renew (bool): If True, discard any saved state and start fresh. If False, load saved state when available.
            cache_dir (str): The directory used to store cached files. If empty, defaults to ``<tree root>/cache/ppf-cts`` for a tree that keeps its own state (Windows, and any packaged distribution), and to ``~/.cache/ppf-cts`` for a developer checkout elsewhere.
        """
        cache_dir = _disk_.output(cache_dir)
        self._extra = Extra()
        self._name = name
        # Keep `App.get_data_dirpath` patchable from tests (the CBOR
        # roundtrip suite monkeypatches it onto a tmp path), so resolve
        # the data dir through the bound method first and feed the
        # result into the bundled Rust path resolver only for the
        # non-data-dir fields.
        data_dirpath = self.get_data_dirpath()
        ci_dir = Utils.get_ci_dir() if self.ci else None
        self._root = ci_dir if ci_dir else os.path.join(data_dirpath, name)
        proj_root = App.get_proj_root()
        self._path = _rust.app_pickle_path(name, data_dirpath, ci_dir)
        if cache_dir:
            self._cache_dir = cache_dir
        else:
            self._cache_dir = _rust.default_cache_dir(
                os.path.dirname(os.path.dirname(_disk_.realpath(__file__)))
            )
        # A packaged distribution keeps both inside itself, whatever was passed.
        confine(self._root, "the app folder")
        confine(self._cache_dir, "the cache directory")
        # Several sessions may start at once against a fresh cache.
        _disk_.makedirs(self._cache_dir, exist_ok=True)

        if _disk_.exists(self._path) and not renew:
            from . import _cbor_bridge_ as _cbor

            (self._asset, self._scene, self._mesh, self._session, self._plot) = (
                _cbor.load_pickle_payload(self._path, _cbor.KIND_APP_STATE)
            )
        else:
            _disk_.makedirs(self._root, exist_ok=True)
            self._plot = PlotManager()
            self._session = SessionManager(
                self._name, self._root, proj_root, data_dirpath
            )
            self._asset = AssetManager()
            self._scene = SceneManager(self._plot, self.asset)
            self._mesh = MeshManager(self._cache_dir)

    # [feature] frontend:App.name
    @property
    def name(self) -> str:
        """Get the name of the application.

        Returns:
            str: The name of the application.

        Example:
            Read back the name assigned at construction time::

                app = App.create("hello")
                assert app.name == "hello"
        """
        return self._name

    # [feature] frontend:App.mesh
    @property
    def mesh(self) -> MeshManager:
        """Get the mesh manager.

        Returns:
            MeshManager: The mesh manager.

        Example:
            Use ``app.mesh`` to build primitives or load presets::

                app = App.create("demo")
                V, F = app.mesh.square(res=64)
                V2, F2, T = app.mesh.preset("armadillo").tetrahedralize()
        """
        return self._mesh

    # [feature] frontend:App.plot
    @property
    def plot(self) -> PlotManager:
        """Get the plot manager.

        Returns:
            PlotManager: The plot manager.

        Example:
            Use ``app.plot`` to create interactive viewers from mesh data::

                app = App.create("demo")
                V, F = app.mesh.square(res=32)
                plot = app.plot.create().tri(V, F).build()
        """
        return self._plot

    # [feature] frontend:App.scene
    @property
    def scene(self) -> SceneManager:
        """Get the scene manager.

        Returns:
            SceneManager: The scene manager.

        Example:
            Use ``app.scene`` to assemble a scene from registered assets::

                app = App.create("demo")
                scene = app.scene.create().add("sheet").at(0, 0.5, 0).build()
        """
        return self._scene

    # [feature] frontend:App.asset
    @property
    def asset(self) -> AssetManager:
        """Get the asset manager.

        Returns:
            AssetManager: The asset manager.

        Example:
            Use ``app.asset`` to register mesh data and list what exists::

                app = App.create("demo")
                V, F = app.mesh.square(res=32)
                app.asset.add.tri("sheet", V, F)
                print(app.asset.list())
        """
        return self._asset

    # [feature] frontend:App.extra
    @property
    def extra(self) -> Extra:
        """Get the extra manager.

        Returns:
            Extra: The extra manager.

        Example:
            Use ``app.extra`` for auxiliary helpers that do not belong to
            the core asset/scene/session flow::

                app = App.create("demo")
                helpers = app.extra
        """
        return self._extra

    # [feature] frontend:App.session
    @property
    def session(self) -> SessionManager:
        """Get the session manager.

        Returns:
            SessionManager: The session manager.

        Example:
            Use ``app.session`` to build and start a solver run from a
            finalized scene::

                app = App.create("demo")
                scene = app.scene.create().add("sheet").build()
                session = app.session.create(scene).build()
                session.start(blocking=True)
        """
        return self._session

    # [feature] frontend:App.ci
    @property
    def ci(self) -> bool:
        """Check if the code is running in a CI environment.

        Returns:
            bool: True if the code is running in a CI environment, False otherwise.

        Example:
            Skip long-running steps when executing in CI::

                app = App.create("demo")
                if not app.ci:
                    session.start(blocking=True)
        """
        ci_name = Utils.ci_name()
        return ci_name is not None

    # [feature] frontend:App.cache_dir
    @property
    def cache_dir(self) -> str:
        """Get the path to the cache directory.

        Returns:
            str: The path to the cache directory.

        Example:
            Inspect where downloaded preset meshes and other cached files
            are stored on disk::

                app = App.create("demo")
                print(app.cache_dir)
        """
        return self._cache_dir

    # [feature] frontend:App.ci_dir
    @property
    def ci_dir(self) -> Optional[str]:
        """Get the path to the CI directory, if running under CI.

        Returns:
            Optional[str]: The CI directory path, or None when not running in CI.

        Example:
            Resolve a path under the CI workspace only when the app is
            running inside CI::

                app = App.create("demo")
                if app.ci_dir is not None:
                    print("CI workspace:", app.ci_dir)
        """
        if self.ci:
            return Utils.get_ci_dir()
        else:
            return None

    # [feature] frontend:App.clear
    def clear(self) -> "App":
        """Clear the application state and return a fresh App instance.

        Example:
            Discard existing assets, scenes, and sessions before
            rebuilding a workflow from scratch::

                from frontend import App

                app = App.create("drape")
                app = app.clear()
                print(app.asset.list())
        """
        self._session.clear()
        return App(self._name, True, self._cache_dir)

    # [feature] frontend:App.save
    def save(self) -> "App":
        """Save the application state to disk and return self.

        Example:
            Persist the current assets and scene so a later call to
            :meth:`App.load` can resume them::

                from frontend import App

                app = App.create("drape")
                V, F = app.mesh.square(res=64)
                app.asset.add.tri("sheet", V, F)
                app.save()
        """
        from . import _cbor_bridge_ as _cbor

        # Native CBOR envelope: structured fields the user can inspect
        # with any CBOR reader, plus a ``pickle_blob`` carrying the
        # deep manager graph (no schema-level CBOR shape today).
        pickled = pickle.dumps(
            (self.asset, self._scene, self._mesh, self._session, self._plot),
        )
        payload = self._to_cbor_dict(pickled)
        with _disk_.open(self._path, "wb") as f:
            f.write(_cbor.dumps_envelope(_cbor.KIND_APP_STATE, payload))
        return self

    def _to_cbor_dict(self, pickle_blob: bytes) -> dict:
        """Build the native CBOR map payload written by :meth:`save`.

        Inspectable metadata (project name, on-disk root) lives at the
        top of the map; ``pickle_blob`` carries the manager graph for
        rehydration in :meth:`__init__`, chunked so that reading a large
        app state back does not run into the quadratic decode described
        at ``_cbor_bridge_.PICKLE_CHUNK_BYTES``.
        """
        from . import _cbor_bridge_ as _cbor

        return _rust.app_to_cbor_dict(
            self._name,
            self._root,
            list(self._asset.list()),
            _cbor.chunk_pickle_blob(pickle_blob),
        )

    # [feature] frontend:App.clear_cache
    def clear_cache(self) -> "App":
        """Remove all files and subdirectories under the cache directory.

        Example:
            Force downloaded meshes and other cached artifacts to be
            regenerated on the next run::

                from frontend import App

                app = App.create("drape")
                app.clear_cache()
        """
        _rust.clear_cache_dir(self._cache_dir)
        return self

    # [feature] frontend:App.run_tests
    @staticmethod
    def run_tests() -> bool:
        """Run all frontend tests.

        Returns:
            bool: True if all tests pass, False otherwise.

        Example:
            Run the bundled frontend self-tests and exit non-zero on
            failure::

                import sys
                from frontend import App

                if not App.run_tests():
                    sys.exit(1)
        """
        from .tests._runner_ import run_all_tests

        return run_all_tests()
