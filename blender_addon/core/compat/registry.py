# File: core/compat/registry.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The compatibility tracker: one entry per change an older file, profile or
script can notice.

``covers`` names what of the released surface (``released_surface.json``) an
entry answers for, so ``bl_compat_surface`` fails when a property, enum value,
default, operator, tool or argument of a release is gone or changed and no
entry says so:

    prop:Type.name            default:Type.name        enum:Type.name=ITEM
    op:category.name          oparg:category.name.arg  tool:name
    arg:tool.name

An entry is added with the change, never later. One that carries nothing says
why in ``carried``.
"""

from dataclasses import dataclass, field
from importlib import import_module

# The groups a scene's steps run in; a failure ends its group and is named by it.
STAGES = ("renamed settings", "identifiers", "scene-parameter list", "finished views",
          "node graph record")


@dataclass(frozen=True)
class Entry:
    key: str
    since: str          # when the change was made
    change: str         # what changed
    old_data: str       # what an older file, profile or script holds
    carried: str        # how it is carried forward, or why it is not
    test: str           # the rig scenario or host test that covers it
    covers: tuple = field(default=())
    stage: str = ""     # the STAGES group of a per-scene step
    step: str = ""      # "module:function" of this package, run on a scene
    before: int = 0     # run only on a scene stamped below this; 0: always

    def run(self, scene) -> str:
        module, name = self.step.split(":")
        # Looked up at call time, so a test can stand in for a step.
        return getattr(import_module("." + module, __package__), name)(scene)


def _ftetwild_covers() -> tuple:
    names = ("edge_length_fac", "epsilon", "stop_energy", "num_opt_iter",
             "optimize", "simplify", "coarsen")
    return tuple(f"prop:ObjectGroup.ftetwild_{n}" for n in names) + tuple(
        f"prop:ObjectGroup.ftetwild_override_{n}" for n in names)


# Scene steps run in this order within their stage.
ENTRIES = (
    Entry(
        "release-strain-limit", "2026-06-11",
        "Strain Limit is stored as a percentage under a new name",
        "ObjectGroup strain_limit, a fraction",
        "the old value is told in the console; today's value stays", "bl_compat_releases",
        covers=("prop:ObjectGroup.strain_limit",),
        stage="renamed settings", step="scene_releases:note_dropped_strain_limit", before=1,
    ),
    Entry(
        "release-group-ftetwild", "2026-06-05",
        "the fTetWild settings moved from the group to each object",
        "ObjectGroup ftetwild_* and ftetwild_override_*",
        "the old values are told in the console; today's stay", "bl_compat_releases",
        covers=_ftetwild_covers(),
        stage="renamed settings", step="scene_releases:note_dropped_group_ftetwild", before=1,
    ),
    Entry(
        "release-saved-pin-keys", "2026-05-24",
        "pin motion is read from the mesh's F-curves, not the add-on's copy",
        "State saved_pin_keyframes",
        "keys the mesh lost are inserted again", "bl_compat_releases",
        covers=("prop:State.saved_pin_keyframes",) + tuple(
            f"prop:{n}" for n in (
                "SavedPinFCurve.array_index", "SavedPinFCurve.data_path",
                "SavedPinFCurve.name", "SavedPinFCurve.points",
                "SavedPinGroup.fcurves", "SavedPinGroup.name",
                "SavedPinGroup.object_name", "SavedPinGroup.object_uuid",
                "SavedPinGroup.vertex_group", "SavedPinGroup.vg_hash",
                "SavedPinKeyframePoint.frame", "SavedPinKeyframePoint.name",
                "SavedPinKeyframePoint.value")),
        stage="renamed settings", step="scene_releases:carry_saved_pin_keyframes", before=1,
    ),
    Entry(
        "release-default-ssh", "2026-11-18",
        "a new scene's connection Type is the platform's native, not SSH",
        "SSH fields stored and no server_type",
        "server_type set to CUSTOM (SSH)", "bl_compat_releases",
        covers=("default:SSHState.server_type",),
        stage="renamed settings", step="scene_releases:carry_default_ssh_type",
        before=1,
    ),
    Entry(
        "release-default-container", "2026-09-06",
        "the default container name is ppf-contact-solver, not ppf-dev",
        "a Docker connection with no container stored",
        "not changed: the old name matched no published container; the console "
        "says so", "bl_compat_releases",
        covers=("default:SSHState.container",),
        stage="renamed settings", step="scene_releases:note_default_container",
        before=1,
    ),
    Entry(
        "rename-scene-fps", "2026-07-15",
        "use_frame_rate_in_output is named use_scene_fps",
        "State use_frame_rate_in_output", "moved to use_scene_fps",
        "bl_fps_source",
        covers=("prop:State.use_frame_rate_in_output",
                "arg:set_scene_parameters.use_frame_rate_in_output",
                "oparg:zozo_contact_solver.set_scene_parameters.use_frame_rate_in_output"),
        stage="renamed settings", step="scene_renames:migrate_renamed_state_props",
    ),
    Entry(
        "retired-local-connection", "2026-09-19",
        "the Local connection type became the platform's native ones",
        "server_type 0 and local_path",
        "this platform's native type and path", "bl_retired_connection_migration",
        covers=("enum:SSHState.server_type=LOCAL", "prop:SSHState.local_path"),
        stage="renamed settings", step="scene_renames:migrate_retired_connection",
    ),
    Entry(
        "retired-flow-quantity", "2026-12-29",
        "Flow View has no Smoke or Heat slice",
        "flow_view_quantity 2 or 3", "shown as Speed", "bl_flow_view",
        stage="renamed settings", step="scene_renames:migrate_retired_quantity",
    ),
    Entry(
        "bend-reference-option", "2026-10-29",
        "From Reference Geometry is an item of the Rest Angle menu",
        "bend_rest_from_reference and bend_ref_enable",
        "the group's Rest Angle set to From Reference Geometry",
        "bl_bend_reference_shape_key",
        covers=("prop:ObjectGroup.bend_rest_from_reference",
                "prop:AssignedObject.bend_ref_enable"),
        stage="renamed settings", step="scene_renames:migrate_bend_rest_reference",
    ),
    Entry(
        "uuid-identity", "2026-04-23",
        "groups, pins and merge pairs name objects by UUID",
        "names only", "UUIDs assigned from the names", "bl_migrate_every_scene",
        stage="identifiers", step="scene_identifiers:migrate_scene_identifiers_if_needed",
    ),
    Entry(
        "scene-parameter-list", "2026-12-18",
        "scene settings are keyframed on their sliders",
        "State dyn_params", "converted to F-curves",
        "bl_legacy_dyn_params_on_open",
        stage="scene-parameter list", step="scene_dyn_params:convert_waiting_dyn_params",
    ),
    Entry(
        "finished-view-look", "2026-12-28",
        "each finished view has its own look",
        "one look on the scene", "copied to each view", "bl_tailor_two_garments",
        stage="finished views", step="scene_looks:note_scene_look",
    ),
    Entry(
        "mirrored-shell-winding", "2026-12-31",
        "a mirrored (negative scale) shell is sent with its winding flipped, so "
        "pressure and fold lines act on the side Blender shows",
        "a Shell group holding a mirrored object, simulated inside out before",
        "not changed: the console names the objects whose next run can differ",
        "bl_compat_mirrored_shell",
        stage="finished views", step="scene_releases:note_mirrored_shells",
        before=2,
    ),
    Entry(
        "open-inflation-pressure", "2026-12-31",
        "inflation pressure is p A n / 3 per vertex, the same wherever the "
        "scene stands; on an open edge it was not",
        "an inflated Shell group holding a mesh with an open or sewn edge",
        "not changed: the console names the objects whose next run can differ",
        "bl_compat_open_inflation",
        stage="finished views", step="scene_releases:note_open_inflation",
        before=3,
    ),
    # -- carried outside a file's load -------------------------------------
    Entry(
        "profile-retired-names", "2026-09-19",
        "profiles written for Local, local_path or use_frame_rate_in_output",
        "the retired TOML type and keys", "read as their current names",
        "bl_compat_scripts",
    ),
    Entry(
        "profile-pin-without-uuid", "2026-04-23",
        "a pin profile finds its pin by UUID",
        "a pin entry with no object_uuid", "matched by the pin's display name",
        "bl_compat_scripts",
    ),
    Entry(
        "cache-named-by-object", "2026-04-23",
        "a solve cache is named by the object's UUID",
        "<object name>.pc2", "renamed on first use", "bl_compat_releases",
    ),
    Entry(
        "node-names-as-text", "2026-12-19",
        "an Objects node holds a row per name",
        "the names as one text on the socket", "read into rows and pointers",
        "bl_nodes_names",
    ),
    Entry(
        "retired-tools", "2026-09-19",
        "connect_local and get_groups are gone from the tool list",
        "a script or client calling them",
        "run as this platform's native connect, and as get_active_groups",
        "bl_compat_scripts",
        covers=("tool:connect_local", "tool:get_groups",
                "op:zozo_contact_solver.connect_local",
                "op:zozo_contact_solver.get_groups"),
    ),
    Entry(
        "refused-meaningless-values", "2026-12-30",
        "a value with no meaning is refused: air density, friction and drag "
        "below 0, a contact offset, stitch stiffness or sand friction below 0, "
        "a sand particle mass, constraint gap, tolerance or epsilon of 0 or "
        "below, and 'shrink' other than 1 on a shell",
        "a script or saved session holding one",
        "not carried: refused by the owner's decision of 2026-12-30, with a "
        "message naming the value (frontend._compat_.NOW_REFUSED lists them). "
        "An add-on file cannot hold one, and a SOLID's shrink left on a SHELL "
        "group is not sent, so it opens and runs",
        "bl_compat_refused_values",
    ),
    Entry(
        "refused-unjoined-seam-runs", "2026-12-30",
        "a seam run that steps between vertices no edge joins, such as 0, 2, 4, "
        "is refused by sew_seam, the facade and a Sew Seam node",
        "a stored seam, or a script or node graph that sews such a run",
        "stored seams keep their stitch, rebuild, and sew again on their own "
        "pair (core/compat/seam_runs.py); a new one is refused by the owner's "
        "decision of 2026-12-30, naming the vertices",
        "bl_compat_refused_values",
    ),
    Entry(
        "retired-arguments", "2026-12-12",
        "pin Include, pin stiffness, Max Contact and the per-object bend "
        "reference switch are gone",
        "set_pin_settings, set_scene_parameters or set_bend_reference with them",
        "accepted, left out and said on the console: none has a setting to go "
        "to (Include never changed a solve; held pins are exact; contacts are "
        "sized by the solver)",
        "bl_compat_scripts",
        covers=("arg:set_pin_settings.included",
                "oparg:zozo_contact_solver.set_pin_settings.included",
                "prop:PinVertexGroupItem.included",
                "arg:set_pin_settings.pin_stiffness",
                "oparg:zozo_contact_solver.set_pin_settings.pin_stiffness",
                "prop:PinVertexGroupItem.pin_stiffness",
                "arg:set_scene_parameters.contact_nnz",
                "oparg:zozo_contact_solver.set_scene_parameters.contact_nnz",
                "prop:State.contact_nnz",
                "arg:set_bend_reference.enable",
                "oparg:zozo_contact_solver.set_bend_reference.enable"),
    ),
    Entry(
        "renamed-repair-operators", "2026-09-19",
        "the Mesh Repair operators lost their ppf_ prefix",
        "a script calling bpy.ops.object.ppf_*", "forwarded to the new name",
        "bl_compat_scripts",
        covers=tuple(f"op:object.ppf_{n}" for n in (
            "delete_duplicate_faces", "dissolve_degenerate", "merge_by_distance",
            "recalc_normals_outside", "remove_loose_vertices", "scan_mesh_defects",
            "symmetric_triangulate", "triangulate_for_solver")),
    ),
    Entry(
        "frame-one-anchor-keys", "2026-05-20",
        "the frame-1 shape is marked on the mesh, not keyed on its vertices",
        "frame-1 keys on the pinned vertices' co, and no marker",
        "the keys are still read as the anchor", "bl_compat_releases",
    ),
    Entry(
        "retired-force-field-keys", "2026-12-20",
        "solver.param force-field sampling keys are not settings",
        "a script setting force_field_padding, spacing, time_samples or max_mb "
        "(development releases only)",
        "refused with the reason and what to do", "bl_compat_scripts",
    ),
    Entry(
        "frontend-material-number-forms", "2026-12-30",
        "a material value of the wrong kind is refused when set",
        "a frontend script giving a number as True, False or text",
        "converted by frontend/_compat_.py with a FutureWarning",
        "rig_compat_frontend",
    ),
    Entry(
        "run-without-transfer-record", "2026-12-30",
        "a file holding no record of its Transfer no longer shows another "
        "file's run",
        "a file saved before its Transfer, or a script that sends by hand",
        "Run stays available; the drift check compares its payload with the "
        "server's", "bl_new_file_shows_no_old_run",
    ),
    Entry(
        "narrow-collider-clearance", "2026-12-30",
        "a start touching a static wall or sphere is refused when the scene is "
        "built",
        "a scene starting a hair clear of one",
        "only a gap that is zero to the solver is refused",
        "rig_compat_frontend",
    ),
    Entry(
        "resume-at-last-frame", "2026-12-30",
        "a resume with no frame left says so",
        "a script or node graph that resumes a finished run",
        "it runs as before, after a warning", "bl_resume_dialog_rechecks_drift",
    ),
    Entry(
        "node-graph-scene-revert", "2026-12-30",
        "a scene setting a node graph leaves out goes back to what it was",
        "a graph applied before the record kept what Apply replaced",
        "nothing is given back for it, and a switch stays where giving it back "
        "would refuse the graph", "bl_compat_node_graph",
    ),
    Entry(
        "isolated-vertex-at-build", "2026-12-30",
        "a vertex on no face, edge or tetrahedron is refused when the scene is "
        "built",
        "a scene with a loose vertex in a simulated mesh or a static collider",
        "one a stitch refers to, or of a PDRD body, ran and is let through with "
        "a warning; the others stopped at Run and stay refused",
        "rig_compat_frontend",
    ),
    Entry(
        "session-values-no-run-starts-with", "2026-12-30",
        "a session value no run can start with is refused by name",
        "a script or session with fps 0 or below, a negative step count, "
        "cg-max-iter 0 or below, cg-tol 0 or below, or gravity not finite",
        "cg-max-iter 0, cg-tol 0 or below and a gravity that is infinite or "
        "scheduled NaN ran on a scene with nothing to solve for, so they warn; "
        "the rest always failed and stay refused",
        "rig_compat_frontend",
    ),
    Entry(
        "negative-element-index", "2026-12-30",
        "a negative element index is refused instead of wrapping around",
        "a script whose element array holds a negative index",
        "an asset no scene used, and a static object's tetrahedra, ran and "
        "warn; a used face, edge or simulated tetrahedron always failed and "
        "stays refused",
        "rig_compat_frontend",
    ),
    Entry(
        "blocking-start-that-did-not-start", "2026-12-30",
        "a blocking start that starts nothing raises",
        "a script calling start() while a solver is running",
        "not carried: it returned at once without running anything, and the "
        "script read that as its run being done",
        "rig_compat_frontend",
    ),
    Entry(
        "run-after-refused-build", "2026-12-30",
        "Run is not offered after a refused build",
        "a script that calls the Run operator after a build was refused",
        "not carried: the server had nothing built and refused the start",
        "bl_solid_zero_volume_reject",
    ),
    Entry(
        "fetch-with-no-target", "2026-12-30",
        "Fetch All on a scene with none of the simulated objects is refused",
        "a scene whose groups no longer hold what was simulated, or another "
        "file connected to the same project",
        "not carried: it wrote no object, yet cut the timeline and recorded "
        "every frame as fetched",
        "bl_fetch_needs_a_target",
    ),
    Entry(
        "node-graph-entry-marks", "2026-12-31",
        "Apply keeps keyframes, operations and windows added by hand",
        "a graph applied before its entries were marked",
        "the entries its record gives the digest of are marked as the graph's; "
        "one edited since stays beside what Apply writes",
        "bl_compat_node_graph",
        stage="node graph record", step="nodes:mark_graph_entries",
    ),
    # -- noticed and deliberately not carried ------------------------------
    Entry(
        "accepted-derived-and-view", "2026-09-19",
        "values the add-on computed, and view toggles, are no longer stored",
        "computed_contact_gap/offset, show_usage, show_ftetwild, "
        "show_pin_overlay",
        "nothing to carry: none is read by a solve", "bl_compat_surface",
        covers=("prop:ObjectGroup.computed_contact_gap",
                "prop:ObjectGroup.computed_contact_offset",
                "prop:State.show_usage", "prop:ObjectGroup.show_ftetwild",
                "prop:ObjectGroup.show_pin_overlay"),
    ),
    Entry(
        "accepted-defaults", "2026-06-15",
        "defaults of solid density (1000 to 100), preconditioner and Docker "
        "path changed",
        "a file that never set them",
        "not carried: a release of that time stored nothing that dates the file",
        "bl_compat_surface",
        covers=("default:ObjectGroup.solid_density", "default:State.precond",
                "default:SSHState.docker_path"),
    ),
)
