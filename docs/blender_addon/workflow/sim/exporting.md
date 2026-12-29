# 📤 Exporting USD and Alembic Caches

**Export USD** and **Export Alembic (ABC)** write the simulated deformation to a
point cache that Blender and other applications can read. The `.blend` is left
as it is, so you can export again whenever the result changes.

## Where It Lives

Both buttons are in the **Export** box of the **Solver** panel, between
**Deformations** and **JupyterLab**.

```{figure} ../../images/workflow/export_usd.png
:alt: Solver panel with fetched animation in the scene, with Export USD highlighted beside Export Alembic (ABC) in the Export box
:width: 500px

The **Export** box with fetched animation. The red box marks **Export USD**.
```

They are grayed out until the view layer holds a mesh with a
`ContactSolverCache` modifier. They also gray out during a bake, solve, server
build, or **Capture Deformation**.

Each opens Blender's file browser, after checking the preconditions below.

## Exporting or Baking

|                          | **Export USD / Alembic** | **[Bake Animation](baking.md)** |
| ------------------------ | ------------------------ | ------------------------------- |
| **What you get**         | One point-cache file, readable by other applications. | Shape keys (meshes) or control-point keyframes (curves). |
| **The scene after**      | Untouched. | Removes the modifier, cache file, group membership and pins, plus deforming modifiers above the cache. Vertex groups stay. |
| **Repeatable**           | Yes, after each **Fetch All Animation**. | No. The UI cannot undo it. |
| **Rods (curves)**        | Not carried (see [What gets exported](#what-gets-exported)). | Baked to keyframes. |
| **Hair Curves**          | Not carried. | Not baked; they stay on the solver cache. |
| **What it adds to the `.blend`** | Nothing. | One shape key per frame per mesh, keyed on **Value**. |

Bake for a self-contained `.blend` (no add-on or cache files needed, as on a
farm). Export for another application, or to keep iterating.

## Fetch Every Frame First

:::{important}
The export reads the viewport's cache, so run **Fetch All Animation** to
completion first (see [Running the Simulation](simulating.md)).
:::

A refused export reports in the status bar. The first five messages are checked
before the file browser opens. *Another solver activity is in progress* appears
only from [Python or MCP](#python--mcp-api), since the buttons gray out instead.

| Message | What it means, and what to do |
| ------- | ----------------------------- |
| *Unfetched animation frames exist. Fetch all animation frames first.* | Frames remain on the server. Press **Fetch All Animation** and wait. |
| *Another solver activity is in progress* | A bake, capture, solve or server build is running. Wait, **Abort** a bake or capture, or stop the solve with **Terminate** or **Save and Quit**. |
| *Exit Edit/Sculpt mode before exporting* | Return to Object Mode. |
| *Cannot export 'Cloth' (cache file ...): ...* | The cache does not fit its mesh (vertices changed) or is damaged. Restore the object or fetch again. |
| *No simulated mesh sequence to export* | No view-layer mesh has a modifier with a cache file holding a frame. Run **Transfer → Run → Fetch All Animation**. |
| *Export failed: ...* | Blender's exporter reported this error. The scene is restored. |
| *Export wrote nothing* | Blender's exporter ended without finishing. | <!-- [feature] msg:_ExportSimCacheBase.export_wrote_nothing -->

## What Gets Exported

Every view-layer **mesh** with a live `ContactSolverCache` modifier and a cache
file with a frame. Your selection does not matter and is restored afterward.
Other viewport-visible modifiers affect the output; turn off their viewport
display to exclude them.

<!-- [feature] msg:_ExportSimCacheBase.rod_curve_object_s_not_exported -->
:::{warning}
**Rod curves are not carried.** The add-on animates **Rod** curves without a modifier,
which Blender's exporters do not reliably pick up. A warning names them: *"N
rod/curve object(s) not exported (unsupported by this cache export): names"*.
Use [**Bake Animation**](baking.md) to keep their motion.

Hair Curves in a **Rod** group are skipped and named too. They cannot be baked
either (see [Hair Curves](../scene/hair_curves.md#what-hair-does-not-do)).
:::

Also left out:

- **Meshes with a missing or empty cache file.** A warning reads: *"N mesh(es)
  with a solver cache modifier were not exported, since the cache file is missing
  or holds no frame: names"*. <!-- [feature] msg:_ExportSimCacheBase.mesh_es_with_a_solver_cache -->
- **Hidden objects.** Hiding on the object (eye icon or **Disable in Viewports**)
  is overridden and then restored. Collection hiding cannot be overridden:
  *"N object(s) hidden in the viewport were not exported: names"*. Collections
  excluded from the view layer are omitted without warning, so check the success
  line's mesh count. <!-- [feature] msg:_ExportSimCacheBase.object_s_hidden_in_the_viewport -->
- **Selection locks.** An object's **Disable Selection** is lifted and
  restored. A collection's cannot be: the export fails with *Selection is
  disabled by a collection for: names*. Allow selecting them, then export again.
- **Materials.** Only deforming geometry is written; USD material export is off.

## The Frame Range

One range: from **Starting Frame** (**Scene Configuration**, or the scene's start
with **Take Starting Frame from Scene**), for the longest cache's length. The
success line reads, for example, *"Exported 3 mesh(es), frames 1-180 to
/path/to/sim.usdc"*.

Shorter caches hold their final pose, noted as *(shorter caches hold their final
pose past their length)*. For equal lengths, **Run** and **Fetch All Animation**
again.

## File Types

| Button | Suffix | What is written |
| ------ | ------ | --------------- |
| **Export USD** | `.usdc` (default), `.usda`, `.usd`, `.usdz` | `.usdc` binary crate, `.usda` ASCII, `.usdz` zipped package, `.usd` generic. The file browser turns no suffix or another suffix into `.usdc`. Script paths are used as given, so use one of these. |
| **Export Alembic (ABC)** | `.abc` | An Alembic cache. |

## What the Export Touches in Your Scene

The export temporarily changes selection, active object, meshes' visibility and
cache-modifier toggles, frame range, step and current frame. All are restored,
even on failure.

## Python / MCP API

The `solver` API (see [Blender Python API](../../integrations/python_api.md) and
the
[Blender Python API Reference](../../integrations/python_api_reference.rst)):

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

missing = solver.get_unexportable_curves()   # names of the rods the export skips
solver.export_usd("/path/to/sim.usdc")
solver.export_alembic("/path/to/sim.abc")
```
<!-- [feature] api:_Solver.get_unexportable_curves --> <!-- [feature] api:_Solver.export_usd --> <!-- [feature] api:_Solver.export_alembic -->

That import is for the **User Default** repository (**Install from Disk** or the
install script). For a remote repository, see
[Import](../../integrations/python_api.md#import).

`export_usd` and `export_alembic` skip the file browser, resolve a leading `//`
against the `.blend`, and return `solver` for chaining. They raise `ValueError`
for a failed precondition above or a missing destination folder.

The MCP handlers are `export_usd` and `export_alembic` (see
[MCP Server](../../integrations/mcp.md)). They return precondition messages as
errors and require an existing folder. They report omissions as
`excluded_curves`, `hidden_not_exported` and `no_cache_not_exported`.
`get_fetch_status` reports `export_ready` and `export_blocked_reason`.

:::{admonition} Under the hood
:class: toggle

**Operator names**

| Button                                  | `bl_idname`             |
| --------------------------------------- | ----------------------- |
| Export box → **Export USD**             | `solver.export_usd`     |
| Export box → **Export Alembic (ABC)**   | `solver.export_alembic` |

Both operators also run directly from a script:

```python
import bpy

bpy.ops.solver.export_usd(filepath="/path/to/sim.usdc")
bpy.ops.solver.export_alembic(filepath="/path/to/sim.abc")
```

This skips the file browser. Failed preconditions raise `RuntimeError` with the
table's message. During solver activity, or with no cache modifier, poll fails
first with only an incorrect-context error. Use `try` / `except`.

**How the frames are sampled**

- Blender's `wm.usd_export` and `wm.alembic_export` run with
  `evaluation_mode='VIEWPORT'`, selected objects only.
- The cache modifier's viewport toggle is forced on; otherwise the undeformed
  mesh is sampled.
- Cache files are the `.pc2` files from **Fetch All Animation**. Rod curves use a
  frame-change handler, hence are skipped.
- Alembic export runs in the foreground, so state is restored after the file is
  complete.
- USD stores sparse samples: identical poses are stored once, covering up to the
  stage's end time code.
:::
