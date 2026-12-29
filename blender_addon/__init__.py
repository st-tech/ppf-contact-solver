# File: __init__.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
from bpy.app.handlers import persistent  # pyright: ignore

from .ui import main_panel, console, solver, state, examples
from .ui import dynamics  # Import the dynamics package
from . import mesh_ops
from . import nodes
from . import i18n  # Import the localization package (bpy.app.translations catalogs)
from .ops import zozo_contact_solver

reload_server = None

# One-shot timers scheduled during register() that we must be able to
# deregister on unregister() so they can't fire into a torn-down
# module namespace after a reload that happens inside their delay.
_deferred_timers: list = []


@persistent
def _persist_session_id(*_args):
    """save_pre hook: mirror engine.state.session_id into the scene
    PropertyGroup so the id persists across Blender close/reopen.

    The engine keeps the canonical value; the PropertyGroup exists only
    so the saved .blend remembers which session produced its PC2 files,
    MESH_CACHE binds, and remote directory.
    """
    import bpy  # pyright: ignore
    try:
        from .core import facade
        from .models.groups import get_addon_data, has_addon_data
        sid = facade.engine.state.session_id or ""
        # Offline there is no session: writing "" erased the id the file was
        # saved under, and the next connection then skipped the check that
        # the cached frames are of the session it finds.
        if not sid:
            return
        # Only the scenes of the project the session is of: another scene of
        # the file keeps the id of its own earlier session.
        project = facade.communicator.project_name or ""
        for scene in bpy.data.scenes:
            if not has_addon_data(scene):
                continue
            root = get_addon_data(scene)
            if (hasattr(root, "state")
                    and (root.state.project_name or "").strip() == project
                    and root.state.last_session_id != sid):
                root.state.last_session_id = sid
    except Exception:
        pass


@persistent
def _show_capture_caches_pre_save(*_args):
    """save_pre hook: write the solver caches a running capture has hidden
    as they were before it (hidden again by the save_post twin)."""
    from .ui.dynamics.static_deform_ops import show_suspended_caches_for_save
    show_suspended_caches_for_save(True)


@persistent
def _hide_capture_caches_post_save(*_args):
    """save_post / save_post_fail hook: hide the solver caches again for
    the rest of the running capture."""
    from .ui.dynamics.static_deform_ops import show_suspended_caches_for_save
    show_suspended_caches_for_save(False)


@persistent
def _show_capture_caches_post_step(*_args):
    """undo_post / redo_post / load_post hook: a copy of the file taken
    while a capture ran has the captured objects' solver caches hidden."""
    from .ui.dynamics.static_deform_ops import show_caches_left_hidden
    show_caches_left_hidden()


@persistent
def _save_manifest_post(*_args):
    """save_post hook: write the project manifest next to the .blend.

    Runs AFTER migrate_pc2_on_save so the PC2 inventory reflects the
    final on-disk file set.  A failed write raises ManifestError.
    """
    from .core.manifest import write_manifest_now
    write_manifest_now()


def _safe_disconnect():
    """Drop any active server connection, swallowing all errors.

    Shared body for the load_pre handler and the atexit hook so the
    disconnect sequence stays in one place if it ever gains steps.
    """
    try:
        from .core.facade import communicator
        communicator.disconnect()
    except Exception:
        pass


@persistent
def _disconnect_on_load(*_args):
    """load_pre hook: drop any active server connection before the new
    .blend takes over.

    The communicator and engine are module-level singletons that
    survive ``wm.read_homefile`` / ``wm.open_mainfile``; without this
    hook the new scene inherits the previous project's live socket and
    ONLINE phase, even though its own scene-level state defaults to
    OFFLINE. The result is an inconsistency where the UI thinks it's
    still connected to a server bound to a different project.
    Dispatching DisconnectRequested here clears engine.state and tears
    down ``runner._backend`` so the new scene starts with a clean
    slate.

    Marked ``@persistent`` so the handler survives file loads: Blender
    wipes non-persistent handlers each time a new file is opened, which
    would silently disable this disconnect on every load after the
    first one.
    """
    _safe_disconnect()


def _disconnect_at_exit():
    """atexit hook: clear addon-side connection state on Blender
    shutdown.

    Where the server is started externally (a rig orchestrator or a dev
    shell) it survives the addon on its own. Where the addon spawned it
    (``WinNativeBackend``, ``MacNativeBackend`` and ``LinuxNativeBackend``)
    disconnect is a no-op, so the server also stays up and a new Blender
    attaches to it rather than colliding with the port it still holds.
    Users who want the server gone on exit click Stop first.
    """
    _safe_disconnect()


def _migrate_scene_on_load(scene, console) -> list:
    """Carry one scene's older saved state forward.

    Returns what failed, one sentence each, after telling the console.
    """
    label = f"[auto-migrate] scene '{scene.name}'"
    failures = []

    def attempt(what, step):
        try:
            return step()
        except Exception as exc:  # noqa: BLE001 - collected and raised by the caller
            text = f"{label}: {what} failed: {type(exc).__name__}: {exc}"
            console.write(text)
            failures.append(text)
            return None

    # Renamed properties first: a stranded legacy key (e.g. the pre-rename fps
    # flag) otherwise leaves the scene reading a default that silently changes
    # its simulation time base. The retired Local connection is the same kind of
    # stranding through an enum item number rather than a key.
    def renames():
        from .core.migrate_renames import (
            migrate_bend_rest_reference,
            migrate_renamed_state_props,
            migrate_retired_connection,
            migrate_retired_quantity,
        )
        return "; ".join(
            part
            for part in (
                migrate_renamed_state_props(scene),
                migrate_retired_connection(scene),
                migrate_retired_quantity(scene),
                migrate_bend_rest_reference(scene),
            )
            if part
        )

    def identifiers():
        from .core.migrate import migrate_scene_identifiers, needs_migration
        if needs_migration(scene):
            return migrate_scene_identifiers(scene)
        return ""

    def parameter_list():
        # The addon's own scene-parameter keyframe list is superseded by real
        # F-curves on the sliders. Convert on load so a saved scene keeps
        # working and the artist sees the curves on the timeline where every
        # other keyframe lives.
        from .core.migrate_dyn_params import (
            convert_legacy_dyn_params,
            count_legacy_dyn_params,
        )
        if count_legacy_dyn_params(scene):
            return convert_legacy_dyn_params(scene)
        return ""

    def looks():
        # The scene held one look for its one finished view; each view has its own now.
        from .mesh_ops.finished_ops import take_scene_look
        moved = take_scene_look(scene)
        return f"the look of {moved} finished view(s)" if moved else ""

    for what, step in (("renamed settings", renames),
                       ("identifiers", identifiers),
                       ("scene-parameter list", parameter_list),
                       ("finished views", looks)):
        moved = attempt(what, step)
        if moved:
            console.write(f"{label}: {moved}")
    return failures


# The scenes this session has carried forward (``Scene.session_uid``): a scene
# appended or linked from an older file arrives with its legacy keys and fires
# no load_post, so a timer migrates every scene it has not seen.
_migrated_scene_uids: set = set()


def _migrate_new_scenes(console) -> list:
    """Migrate each scene not migrated yet; returns what failed."""
    import bpy  # pyright: ignore

    failures = []
    for scene in list(bpy.data.scenes):
        if scene.session_uid in _migrated_scene_uids:
            continue
        _migrated_scene_uids.add(scene.session_uid)
        failures += _migrate_scene_on_load(scene, console)
    return failures


@persistent
def _forget_migrated_scenes_post_step(*_args):
    """undo_post / redo_post hook: a step restores a scene as an earlier step
    held it, legacy keys included, under the session_uid it had, so the next
    tick looks at every scene again. A scene already carried forward has
    nothing left to migrate."""
    _migrated_scene_uids.clear()


def _migrate_appended_scenes_tick():
    """Timer: migrate a scene appended or linked since the last tick. The
    failures are on the console already; a timer that raises is removed."""
    from .models.console import console

    _migrate_new_scenes(console)
    return 1.0


@persistent
def _reconcile_manifest_on_load(*_args):
    """load_post hook: auto-migrate legacy data, then reconcile manifest.

    Auto-migration runs BEFORE the first depsgraph update so code paths
    that now require UUIDs (merge_ops cleanup, encoder, overlay) don't
    silently drop un-migrated data.
    """
    import bpy  # pyright: ignore

    from .models.console import console

    # Every scene of the file: a file keeps one add-on state per scene, and a
    # scene other than the one shown on opening is read by the panel, MCP and
    # Transfer the moment it is switched to, with whatever it still stored.
    # A migration that fails leaves its scene as the file held it, so the next
    # open tries again; the others still run, and the failures are raised at
    # the end, naming each scene and step.
    _migrated_scene_uids.clear()
    failures = _migrate_new_scenes(console)
    from .core.manifest import reconcile_on_load
    try:
        reconcile_on_load()
    except Exception as exc:
        # An unreadable manifest must not hide the scenes that failed to
        # migrate: both are reported.
        if failures:
            raise RuntimeError("; ".join(failures) + f"; manifest: {exc}") from exc
        raise
    if failures:
        raise RuntimeError("; ".join(failures))


@persistent
def _request_cache_heal_on_load(*_args):
    """load_post hook: owe the frame pump one MESH_CACHE heal pass.

    Blender cancels every modal operator when a file is loaded, and the
    pump is not resident, so nothing would otherwise notice that the
    freshly opened scene may carry a ContactSolverCache to rebind. The
    request only sets a flag; the pump starts on the next persistent
    tick and does the work in the modal-operator context those ID writes
    require.
    """
    try:
        from .core.frame_pump import request_heal
        request_heal()
    except Exception:
        pass


@persistent
def _release_force_field_cache_on_load(*_args):
    """load_post hook: drop the force field's remembered volumes, drawn
    records and size report.

    ``core.force_field`` keeps each Fluid Flow's last encoded volume and each
    field's Visualize record, which hold as much memory as the payload, so
    that a drift check on an unchanged fluid does not read it again, and the
    size of what the last encode sent, which the panel, MCP and the Python
    API list. All of them describe the file that was open; the new file
    reads and reports its own sources.
    """
    from .core.force_field import release_encode_cache

    release_encode_cache()


@persistent
def _forget_reported_causes_on_load(*_args):
    """load_pre hook: let the console report again the causes it reported once.

    ``Console.write_once`` keeps each message it wrote so a redraw that meets
    the same cause is not a line per redraw. The console text it wrote to is
    the file's, so a file opened next (or the same one reverted) showed none of
    them, and a cause still there stayed unsaid for the rest of the session.
    The cache heal's once-per-file-and-error notes are kept the same way.
    """
    from .core import client, encode_progress
    from .models.console import console

    console.forget_reported()
    client._heal_logged.clear()
    # Why a Transfer or Run of the file left sent nothing is not this one's.
    encode_progress.forget_refusal()


def _register_deferred_timer(fn, first_interval: float) -> None:
    import bpy  # pyright: ignore
    # Persistent: a file loaded before it fires must not drop it.
    bpy.app.timers.register(fn, first_interval=first_interval, persistent=True)
    _deferred_timers.append(fn)


def _clear_deferred_timers() -> None:
    import bpy  # pyright: ignore
    for fn in _deferred_timers:
        if bpy.app.timers.is_registered(fn):
            try:
                bpy.app.timers.unregister(fn)
            except ValueError:
                pass
    _deferred_timers.clear()


def register():
    global reload_server
    try:
        _register_body()
    except Exception:
        # Partial registration would leave Blender with half-set-up
        # classes and scheduled timers that Blender's addon framework
        # won't tear down. Clean up on our own before re-raising so
        # the user gets a working "disabled" state.
        try:
            unregister()
        except Exception as e:
            print(f"Rollback unregister failed: {e}")
        raise


def _warn_if_cbor2_missing() -> None:
    """Print a console warning when the bundled cbor2 wheel is not installed.

    Blender installs the wheels named in ``blender_manifest.toml`` when it
    installs the extension, and it does NOT refuse to enable one whose wheel
    files are absent: an add-on directory placed under
    ``extensions/user_default`` by hand, or copied from a checkout whose
    gitignored ``wheels/*.whl`` were never fetched, enables normally and
    registers every operator. The first sign of trouble then arrives much
    later, from a Transfer that cannot encode, with nothing connecting it to
    the install. Saying it here puts the diagnosis at the moment the
    condition is created.

    This warns rather than raising. Raising would leave the add-on disabled,
    and the recovery the user needs, the "Install cbor2 to Add-on Directory"
    button, lives in the add-on's own panel.
    """
    from .core.module import CBOR2_MISSING_MESSAGE, cbor2_available
    if cbor2_available():
        return
    print(f"ZOZO's Contact Solver: {CBOR2_MISSING_MESSAGE}")


def _register_body():
    global reload_server
    # Register translation catalogs first so the very first UI draw is
    # already localized when the user has interface translation enabled.
    i18n.register()
    i18n.join_operator_descriptions(__package__)
    # Before any class is registered: Blender takes the poll it finds then.
    from .core.availability import guard_scene_writes
    from .nodes import editor as _node_editor  # noqa: F401  (guarded too)
    from .nodes import widgets as _node_widgets  # noqa: F401  (guarded too)
    from .ops import state_ops  # noqa: F401  (imported so it is guarded)
    guard_scene_writes(__package__)
    state.register()
    main_panel.register()
    solver.register()
    dynamics.register()
    examples.register()
    mesh_ops.register()
    console.register()
    zozo_contact_solver.register()
    nodes.register()

    _warn_if_cbor2_missing()

    # Start the persistent engine timer
    from .core.facade import ensure_engine_timer
    ensure_engine_timer()

    # Migrate existing groups to UUID system
    import bpy  # pyright: ignore

    # Clean up any existing groups with messy names on startup
    def cleanup_group_names():
        mutated = False
        try:
            if hasattr(bpy.context, "scene") and bpy.context.scene:
                from .models.groups import iterate_active_object_groups

                scene = bpy.context.scene

                # Clean up active groups using display indices (1, 2, 3, 4, 5)
                for display_index, group in enumerate(
                    iterate_active_object_groups(scene)
                ):
                    # Ensure UUID exists
                    if not group.uuid:
                        group.ensure_uuid()
                    # Clean up messy names using display index
                    if not group.name or "Group Group" in group.name:
                        group.name = f"Group {display_index + 1}"
                        mutated = True
                        from .models.console import console
                        console.write(
                            f"Cleaned up group name to: {group.name}"
                        )
        except Exception as e:
            print(f"Group cleanup failed: {e}")
        if mutated:
            try:
                from .core.utils import redraw_all_areas
                redraw_all_areas(bpy.context)
            except Exception:
                pass
        return None  # Remove timer

    _register_deferred_timer(cleanup_group_names, 1.0)
    _register_deferred_timer(_migrate_appended_scenes_tick, 1.0)

    # Register UUID rename detection handler
    from .core.uuid_registry import register as uuid_register
    uuid_register()

    # Register save_post handler for PC2 temp→data migration. Compare
    # existing handlers by __name__ rather than identity so any stale
    # handler from an earlier module generation (pre-reload) gets
    # detected and isn't double-added.
    from .core.pc2 import (
        carry_captures_on_save,
        ensure_curve_handler,
        forget_save_target,
        migrate_pc2_on_save,
        note_save_target,
        reset_render_counter,
        warn_missing_frames_on_render,
    )

    if not any(
        getattr(h, "__name__", "") == "migrate_pc2_on_save"
        for h in bpy.app.handlers.save_post
    ):
        bpy.app.handlers.save_post.append(migrate_pc2_on_save)

    # A file written under another path (Save As, Save Copy) takes its
    # captured deformations along.
    for handler_list, handler in (
        (bpy.app.handlers.save_pre, note_save_target),
        (bpy.app.handlers.save_post, carry_captures_on_save),
        (bpy.app.handlers.save_post_fail, forget_save_target),
    ):
        if not any(
            getattr(h, "__name__", "") == handler.__name__ for h in handler_list
        ):
            handler_list.append(handler)

    if not any(
        getattr(h, "__name__", "") == "reset_render_counter"
        for h in bpy.app.handlers.render_init
    ):
        bpy.app.handlers.render_init.append(reset_render_counter)
    if not any(
        getattr(h, "__name__", "") == "warn_missing_frames_on_render"
        for h in bpy.app.handlers.render_pre
    ):
        bpy.app.handlers.render_pre.append(warn_missing_frames_on_render)

    # Session-id persistence: write the live engine's session id into the
    # scene PropertyGroup just before the user saves, so the id survives
    # close/reopen and can be compared against the remote server to
    # detect orphaned sims on reconnect.
    if not any(
        getattr(h, "__name__", "") == "_persist_session_id"
        for h in bpy.app.handlers.save_pre
    ):
        bpy.app.handlers.save_pre.append(_persist_session_id)

    # A save while a capture runs writes the solver caches the capture has
    # hidden as they were before it, then hides them again.
    for handler_list, handler in (
        (bpy.app.handlers.save_pre, _show_capture_caches_pre_save),
        (bpy.app.handlers.save_post, _hide_capture_caches_post_save),
        (bpy.app.handlers.save_post_fail, _hide_capture_caches_post_save),
        (bpy.app.handlers.undo_post, _show_capture_caches_post_step),
        (bpy.app.handlers.redo_post, _show_capture_caches_post_step),
        (bpy.app.handlers.load_post, _show_capture_caches_post_step),
        (bpy.app.handlers.undo_post, _forget_migrated_scenes_post_step),
        (bpy.app.handlers.redo_post, _forget_migrated_scenes_post_step),
    ):
        if not any(
            getattr(h, "__name__", "") == handler.__name__ for h in handler_list
        ):
            handler_list.append(handler)

    # Manifest lifecycle: save_post writes (after pc2 migration has
    # moved temp files into place), load_post reconciles against the
    # current addon version and logs orphans.
    if not any(
        getattr(h, "__name__", "") == "_save_manifest_post"
        for h in bpy.app.handlers.save_post
    ):
        bpy.app.handlers.save_post.append(_save_manifest_post)
    if not any(
        getattr(h, "__name__", "") == "_reconcile_manifest_on_load"
        for h in bpy.app.handlers.load_post
    ):
        bpy.app.handlers.load_post.append(_reconcile_manifest_on_load)
    if not any(
        getattr(h, "__name__", "") == "_request_cache_heal_on_load"
        for h in bpy.app.handlers.load_post
    ):
        bpy.app.handlers.load_post.append(_request_cache_heal_on_load)
    if not any(
        getattr(h, "__name__", "") == "_release_force_field_cache_on_load"
        for h in bpy.app.handlers.load_post
    ):
        bpy.app.handlers.load_post.append(_release_force_field_cache_on_load)
    from .ui.debug_ops import (
        end_render_anim_on_load,
        forget_render_run_on_load,
        restore_render_run_after_reload,
    )
    restore_render_run_after_reload()
    if not any(
        getattr(h, "__name__", "") == "forget_render_run_on_load"
        for h in bpy.app.handlers.load_pre
    ):
        bpy.app.handlers.load_pre.append(forget_render_run_on_load)
    if not any(
        getattr(h, "__name__", "") == "end_render_anim_on_load"
        for h in bpy.app.handlers.load_post
    ):
        bpy.app.handlers.load_post.append(end_render_anim_on_load)
    if not any(
        getattr(h, "__name__", "") == "_disconnect_on_load"
        for h in bpy.app.handlers.load_pre
    ):
        bpy.app.handlers.load_pre.append(_disconnect_on_load)
    if not any(
        getattr(h, "__name__", "") == "_forget_reported_causes_on_load"
        for h in bpy.app.handlers.load_pre
    ):
        bpy.app.handlers.load_pre.append(_forget_reported_causes_on_load)

    # atexit: cover Blender shutdown (no quit_pre handler exists). Idempotent
    # under register/unregister churn — atexit dedupes on the function object.
    import atexit as _atexit
    _atexit.unregister(_disconnect_at_exit)
    _atexit.register(_disconnect_at_exit)

    # Register curve playback handler (persistent — survives file loads).
    # No pin handler: pin animation is driven by native vertex-co
    # fcurves through Blender's own animation system; an extra
    # frame_change_post handler that touches obj.data.vertices during
    # playback corrupts the heap in Blender 5.x.
    ensure_curve_handler()

    # A pending MCP curve builder does not survive a file load or an undo.
    from .mcp import blender_handlers as mcp_blender_handlers
    mcp_blender_handlers.register_handlers()

    # Note: MESH_CACHE self-heal is driven by the PPF_OT_FramePump modal
    # (registered further down), not from here — ID writes from addon
    # register context are unreliable on Blender 5.x when the reload
    # originates from the debug-server TCP handler.

    # Restart servers that were running before a manual reload. Read now: a
    # file load empties the namespace the state is kept in.
    from .core.reload_server import get_restart_server_state
    restart_state = get_restart_server_state()

    def _restart_servers_after_reload():
        from .core.reload_server import restart_servers_after_reload
        if restart_state is None:
            return None  # fresh launch, not a reload
        global reload_server
        reload_server = restart_servers_after_reload(restart_state, reload_server)
        # Kick the 3D-view panels to redraw so the Start/Stop button
        # reflects the just-restarted server without a manual hover.
        try:
            from .core.utils import redraw_all_windows
            redraw_all_windows("VIEW_3D")
        except Exception:
            pass
        return None

    _register_deferred_timer(_restart_servers_after_reload, 1.0)

    # Frame-pump modal: drives apply_animation + MESH_CACHE self-heal
    # from a modal-operator timer context (the only context where
    # Blender 5.x permits the ID writes those involve).
    from .core import frame_pump
    frame_pump.register()

    # Everything above succeeded — tell the persistent tick it's safe to
    # read/modify PropertyGroup state. Must be the final line of register().
    try:
        from .core.facade import mark_addon_ready
        mark_addon_ready(True)
    except Exception as e:
        print(f"mark_addon_ready failed: {e}")


def unregister():
    global reload_server

    # Mark the addon unsafe for any in-flight timer tick before anything
    # else. This must happen first so the tick gate flips immediately,
    # preventing a mid-unregister tick from touching partially-freed
    # PropertyGroup state (has triggered Blender segfaults on reload).
    try:
        from .core.facade import mark_addon_ready
        mark_addon_ready(False)
    except Exception as e:
        print(f"mark_addon_ready(False) failed: {e}")

    # A Debug Render's frame timer outlives the add-on's classes.
    from .ui.debug_ops import end_render_anim_on_unregister
    end_render_anim_on_unregister()
    # A bake past its keyframes finishes rather than being cut short between
    # two objects.
    try:
        from .ui.dynamics.bake_ops import finish_bake_finalize
        finish_bake_finalize()
    except Exception as e:
        from .core.timer_failures import report_timer_failure
        report_timer_failure("finishing the bake", e, repeating=False)
    # The jobs it cuts short, recorded before any is taken down: the resolve
    # run's state goes with mesh_ops.
    from .ui.dynamics.job_outcomes import record_cut_short_by_reload
    record_cut_short_by_reload()

    # A frame apply left between two ticks is closed now, while the scene it
    # moved is at hand.
    try:
        from .core.client import abandon_apply
        abandon_apply()
    except Exception as e:
        from .core.timer_failures import report_timer_failure
        report_timer_failure("closing the frame apply", e, repeating=False)

    # Let go of the cache files a run kept open for writing.
    try:
        from .core import cache_files
        cache_files.release_all()
    except Exception as e:
        print(f"cache_files.release_all() failed: {e}")

    # Deregister any one-shot timers scheduled at register-time that
    # haven't fired yet. After reload they would call into a freed
    # module's globals.
    try:
        _clear_deferred_timers()
    except Exception as e:
        print(f"_clear_deferred_timers failed: {e}")
    # And the one-tick dialogs, reports and cleanups of the interface.
    from .core.deferred import cancel_all as cancel_deferred
    cancel_deferred()

    # Tell the frame-pump modal to exit on its next TIMER tick. Must
    # happen before unregister_class() so the modal instance detaches
    # cleanly (Blender will otherwise crash if we unregister a class
    # whose modal is still alive).
    try:
        from .core import frame_pump
        frame_pump.unregister()
    except Exception as e:
        print(f"frame_pump.unregister failed: {e}")

    # Stop engine worker thread and timer
    try:
        from .core.facade import cleanup
        cleanup()
    except Exception as e:
        print(f"Error during engine cleanup: {e}")

    # Stop reload server. Do NOT clear the restart-state sentinel in
    # driver_namespace here: _reload_phase1_disable writes it just
    # before calling addon_disable (which runs this function), so
    # popping here would drop the handoff the next register() needs to
    # rebuild the servers.
    # The one the panel's Start made as much as the one restarted after a
    # reload: left listening, it runs the Python a client sends it with the
    # add-on disabled.
    from .core.reload_server import stop_reload_server
    stop_reload_server()
    reload_server = None

    # Remove handlers. Match by __name__ rather than object identity so
    # stale handlers from a previous module generation (before reload)
    # get removed even though the function object they point at no
    # longer equals the one we just imported.
    try:
        import bpy  # pyright: ignore
        from .core.pc2 import remove_curve_handler
        remove_curve_handler()
        for handler_list in (bpy.app.handlers.frame_change_pre,
                             bpy.app.handlers.frame_change_post,
                             bpy.app.handlers.depsgraph_update_post):
            for h in list(handler_list):
                if getattr(h, "__name__", "") in (
                    # Dead handlers whose names stay in the cleanup list so any
                    # leftover instance from an older addon generation is swept
                    # on this reload. ``pin_frame_change_handler`` is the retired
                    # _pininput.pc2 playback handler; ``invalidate_full_pin_cache``
                    # was a short-lived full-pin cache invalidator (a
                    # depsgraph_update_post callback, removed as discouraged).
                    "curve_frame_change_handler", "pin_frame_change_handler",
                    "invalidate_full_pin_cache",
                ):
                    handler_list.remove(h)
        for h in list(bpy.app.handlers.save_post):
            if getattr(h, "__name__", "") == "migrate_pc2_on_save":
                bpy.app.handlers.save_post.remove(h)
        for handler_list, name in (
            (bpy.app.handlers.save_pre, "note_save_target"),
            (bpy.app.handlers.save_post, "carry_captures_on_save"),
            (bpy.app.handlers.save_post_fail, "forget_save_target"),
        ):
            for h in list(handler_list):
                if getattr(h, "__name__", "") == name:
                    handler_list.remove(h)
        for h in list(bpy.app.handlers.save_pre):
            if getattr(h, "__name__", "") == "_persist_session_id":
                bpy.app.handlers.save_pre.remove(h)
        for h in list(bpy.app.handlers.save_post):
            if getattr(h, "__name__", "") == "_save_manifest_post":
                bpy.app.handlers.save_post.remove(h)
        for handler_list in (bpy.app.handlers.save_pre,
                             bpy.app.handlers.save_post,
                             bpy.app.handlers.save_post_fail):
            for h in list(handler_list):
                if getattr(h, "__name__", "") in (
                    "_show_capture_caches_pre_save",
                    "_hide_capture_caches_post_save",
                ):
                    handler_list.remove(h)
        for handler_list in (bpy.app.handlers.undo_post,
                             bpy.app.handlers.redo_post,
                             bpy.app.handlers.load_post):
            for h in list(handler_list):
                if getattr(h, "__name__", "") in (
                    "_show_capture_caches_post_step",
                    "_forget_migrated_scenes_post_step",
                ):
                    handler_list.remove(h)
        for h in list(bpy.app.handlers.load_post):
            if getattr(h, "__name__", "") in (
                "_reconcile_manifest_on_load",
                "_request_cache_heal_on_load",
                "_release_force_field_cache_on_load",
                "end_render_anim_on_load",
            ):
                bpy.app.handlers.load_post.remove(h)
        for h in list(bpy.app.handlers.load_pre):
            if getattr(h, "__name__", "") in (
                "_disconnect_on_load",
                "_forget_reported_causes_on_load",
                "forget_render_run_on_load",
            ):
                bpy.app.handlers.load_pre.remove(h)
        import atexit as _atexit
        _atexit.unregister(_disconnect_at_exit)
        for h in list(bpy.app.handlers.render_init):
            if getattr(h, "__name__", "") == "reset_render_counter":
                bpy.app.handlers.render_init.remove(h)
        for h in list(bpy.app.handlers.render_pre):
            if getattr(h, "__name__", "") == "warn_missing_frames_on_render":
                bpy.app.handlers.render_pre.remove(h)
    except Exception:
        pass

    # Unregister UUID handlers
    try:
        from .core.uuid_registry import unregister as uuid_unregister
        uuid_unregister()
    except Exception:
        pass

    # Reset heal-log dedup set so a broken PC2 from the prior session
    # doesn't silently suppress logging after re-enable.
    try:
        from .core import client as _client_mod
        _client_mod._heal_logged.clear()
    except Exception:
        pass

    from .mcp import blender_handlers as mcp_blender_handlers
    mcp_blender_handlers.unregister_handlers()

    # Cleanup MCP server before unregistering other components
    try:
        from .mcp.mcp_server import cleanup_mcp_server

        cleanup_mcp_server()
    except ImportError:
        pass  # MCP module not available
    except Exception as e:
        print(f"Error during MCP cleanup: {e}")

    # Each module is taken down even when an earlier one raises: a register()
    # that failed part way rolls back through here, with classes that were
    # never registered, and the first raise left the rest (the panels, the
    # property group, the catalogs) registered, so the next enable failed with
    # "already registered". The first error is raised once all have run.
    first_error = None
    for module in (nodes, zozo_contact_solver, console, mesh_ops, examples,
                   dynamics, solver, main_panel, state, i18n):
        try:
            module.unregister()
        except Exception as e:  # noqa: BLE001 - re-raised below
            if first_error is None:
                first_error = e
    if first_error is not None:
        raise first_error
