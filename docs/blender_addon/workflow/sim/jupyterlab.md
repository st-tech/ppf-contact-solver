# 📓 JupyterLab

After a **Transfer**, a notebook on the solver host can run, preview and inspect
the simulation. Blender can be closed; fetch the animation later.

## When to Reach for JupyterLab

- **Simulate with Blender closed**, after exporting the notebook.
- **Leave a long run unattended.** Start `app.session.run()` and close the tab.
  Later, in the same kernel, `app.session.stream()` shows the output tail. The
  kernel holds `app`; **Kernel → Restart Kernel** discards it.
- **Inspect a project** through `app.scene` and `app.session`; see
  [Inspecting a Project from a Notebook](#inspecting-a-project-from-a-notebook).
- **Set a parameter from Python.** Override it and rebuild; see *Overriding a
  Session Parameter* in the
  [JupyterLab Python API](../../../jupyterlab_api/index.rst). Rebuilding clears
  the session folder (see the warning under
  [The Generated Notebook](#the-generated-notebook)).

## The End-to-End Loop

```{figure} ../../images/jupyterlab/end_to_end_loop.svg
:alt: Sequence diagram with three lanes. Blender (1) on the left transferring the scene and exporting the notebook to JupyterLab, then quitting; JupyterLab in the middle running app.session.run / preview / stream while frames land on disk; Blender (2) on the right launching later and pulling the animation back via Connect and Fetch
:width: 760px

One Blender session transfers the scene, exports the notebook and quits.
JupyterLab starts the solver and writes frames. A later session fetches them.
```

The solver host keeps the transferred scene and written frames, whoever is
attached.

:::{note}
A run started with **Run** also survives **Disconnect** and quitting Blender; see
[Disconnecting while a simulation runs](simulating.md#disconnecting-while-a-simulation-runs).
Use JupyterLab to drive, preview or inspect the run from Python.
:::

## Prerequisites

Four things must be in place.

<!-- [feature] op:solver.jupyter_delete -->
### JupyterLab on the Solver Host

The solver's launcher or install script starts it and prints its URL; see the
[solver README](https://github.com/st-tech/ppf-contact-solver).

### Port Forwarding for a Remote Host

**Open URL** opens `http://localhost:<Port>/lab/tree/<path>`, and the add-on
forwards nothing. Run for example `ssh -L 8080:localhost:8080 your-host`, and
set **Port** to the local port.

### A Connection and a Running Server

Press **Connect**, then **Start Server on Remote** (see
[Connections](../../connections/index.md)). The notebook starts the solver
itself.

| Button | Needs |
| ------ | ----- |
| **Transfer** | The server. |
| **Export** | A connection (it enables once connected) and the server. |
| **Delete** | A connection, an earlier export, and the server. |

<!-- [feature] hint:SOLVER_PT_SolverPanel.connect_to_server_to_export_delete --> <!-- [feature] msg:JUPYTER_OT_Export.exported_via_solver_server -->

### A Transfer of This Project

It can come from this or an earlier connection. Without it,
`BlenderApp.open(...)` raises `FileNotFoundError`.

## The JupyterLab Box

The **JupyterLab** box is below **Export** in the **Solver** panel, collapsed by
default. It holds notebook buttons, build buttons and **Port**, which **Open
URL** uses (default `8080`, range 1024 to 65535).

| Notebook button | What it does |
| --------------- | ------------ |
| **Export**      | Writes the template notebook to the solver host. A dialog asks for the path. |
| **Open URL**    | Opens `http://localhost:<Port>/lab/tree/<path>` in your default browser. |
| **Delete**      | Removes the last exported notebook from the solver host. |

| Build button               | What it does | Enabled when |
| -------------------------- | ------------ | ------------ |
| **Transfer without Build** | Uploads scene and parameters only, then reads *Waiting for Build*. From *Ready to Run* or *Resumable*, it first deletes the project's data, including cached results and frames (*Remote data already exists. Deleting first.*). Otherwise it uploads over. A scene **Transfer** would refuse is refused before deleting. | The server is running, an active dynamic group holds an object, and nothing is in progress. | <!-- [feature] msg:DEBUG_OT_TransferWithoutBuild.remote_data_already_exists_deleting_first -->
| **Build**                  | Builds the uploaded scene without uploading again. | The server is running, the status is *Waiting for Build*, *Ready to Run* or *Resumable*, and nothing is in progress. |

Together they do what **Transfer** does. **Transfer** keeps applicable cached
results. Host frames and saved states are removed when **Transfer without Build**
deletes data, else when **Build** runs. Fetch any you want first.

```{figure} ../../images/jupyterlab/jupyterlab_row.png
:alt: JupyterLab box in the Solver panel showing the notice Connect to server to export/delete, the Export, Open URL and Delete buttons, the Transfer without Build and Build buttons, and the Port field set to 8080, with every button grayed out
:width: 500px

Before a connection: buttons are grayed out, with *Connect to server to
export/delete*.
```

**Export**'s path is relative to JupyterLab's root (the solver's `examples`
folder). It defaults to the last path, or `blender-export/<Project Name>.ipynb`.

- It must end with `.ipynb` and have a name before it; missing subfolders are created.
- An absolute path is refused. So is a `..` path leaving the root: *Server rejected notebook: ...*.
- An existing file is overwritten.

The notebook embeds the **Project Name**, so renaming the file is harmless.
Export again if the **Project Name** changes.

**Open URL** is enabled once a last-export path exists (saved in the `.blend`),
without checking the file. **Delete** removes that notebook and record, graying
out both until the next **Export**.

Each button reports its result:

| Button | Result | Report |
| ------ | ------ | ------ |
| **Export** | Success | *Exported blender-export/shirt.ipynb via solver server* |
| **Export** | Path error | *Filepath is empty*, *Filename must end with .ipynb*, *The notebook path must be relative to the JupyterLab root*, *The notebook has no file name before .ipynb* |
| **Export** | Server error | *Not connected to solver server. Connect first.*, *Server rejected notebook:* with the server's reason, and *Export failed:* with the reason the request did not complete |
| **Open URL** | Success | *Opened* followed by the URL, for example `http://localhost:8080/lab/tree/blender-export/shirt.ipynb` |
| **Delete** | Success | *Deleted blender-export/shirt.ipynb* |
| **Delete** | Error | *Not connected to solver server. Connect first.*, *Server rejected delete:* with the server's reason, and *Delete failed:* with the reason |

## Python / MCP

Each tool needs what its button needs.

| Button | MCP tool |
| ------ | -------- |
| **Export** | `export_jupyter_notebook(filepath)`. `filepath` is as in the dialog; omit it for the default. The reply has `filepath` and the `url` **Open URL** opens. |
| **Delete** | `delete_jupyter_notebook()`. Refused if this scene exported none, or you are connected to another server than the writer. |
| **Transfer without Build** | `debug_transfer_without_build()`, then poll `get_remote_status`. |
| **Build** | `build_remote_scene()`, then poll `get_remote_status` and read `error` and `violations` for a refusal. |

**Open URL** has no tool. Scripts call them as `solver` methods, for example
`solver.export_jupyter_notebook(filepath="blender-export/shirt.ipynb")` (see
[Blender Python API](../../integrations/python_api.md)).

## The Generated Notebook

Three code cells:

1. **Banner.** A comment naming the project.

2. **Attach.**

   ```python
   from frontend import BlenderApp

   app = BlenderApp.open("<project>")
   app.scene.report()
   app.scene.preview()
   ```

   `BlenderApp.open(...)` clears the project's session folder, then builds from
   the **Transfer** files. `report()` prints element counts; `preview()` shows
   the scene in 3D.

3. **Run.**

   ```python
   app.session.run()
   app.session.preview()
   app.session.stream()
   ```

   - `run()` starts from frame 0, or leaves a running solver alone.
   - `preview()` shows a live frame player.
   - `stream()` shows the output tail with **Stop Live Stream**, **Terminate
     Solver**, and **Save and Quit** buttons.
   - To continue from a saved state, call `app.session.resume()`.

:::{warning}
**Run the attach cell once per kernel, before the Run cell.** It clears the
session folder, discarding earlier frames and saved states, so
`app.session.resume()` then finds nothing. Before re-running it (for example
after a kernel restart), **Fetch All Animation** in Blender. Otherwise reuse
`app` in the same kernel.

**Do not attach a notebook to a solve that Blender started with Run.** It removes
the folder the solver is writing to. Wait for the solve to end, then **Fetch All
Animation**.
:::

:::{note}
`BlenderApp` comes from the solver's `frontend` package, not the add-on.
:::

## Simulating Entirely from JupyterLab

1. In Blender, set up the scene, press **Transfer**, then **Export** in
   **JupyterLab** (server running; see [Prerequisites](#prerequisites)).
2. Press **Open URL**. Run the attach cell once and check the scene.
3. Quit Blender. The host keeps the scene and any running solver.
4. Run the Run cell. After a run that saved a state and stopped, call
   `app.session.resume()` instead of `run()`.
5. To rerun from frame 0, call `app.session.run()` once the solver stops.

To change the scene or parameters:

1. Fetch any frames you want first. **Transfer** removes host frames and states;
   after **Update Params on Remote**, the attach cell does.
2. In Blender, edit, then press **Transfer** or **Update Params on Remote** (see
   [Update Params vs Transfer](simulating.md#update-params-vs-transfer)).
3. Re-run the attach cell.

## Returning to Blender and Fetching

1. Open the `.blend` you transferred from.
2. Press **Connect** with the same solver host and **Project Name**, then **Start
   Server on Remote** if needed. A `Reconcile: previous session ... differs` line
   is harmless (see [Sessions and Recovery](simulating.md#sessions-and-recovery)).
3. Press **Fetch All Animation**, grayed out while the solver runs.
4. Scrub to check. Optionally **Bake Animation**
   ([Baking Animation](baking.md)) or
   [export a cache](exporting.md).

## Inspecting a Project from a Notebook

```python
app.scene.report()                       # element counts: vertices, rods, triangles, tets, pins, stitches
app.scene.preview()                      # 3D preview of the scene
app.session.session.param.get("gravity") # read one parameter
help(app.session)                        # the FixedSession API
```

`inspect.getsource(...)`, `??` and `dir()` work on `frontend`. The
[JupyterLab Python API](../../../jupyterlab_api/index.rst) lists its classes,
including `FixedScene` and `FixedSession` (`app.scene`, `app.session`). For a run
held at a frame, `app.session.update_params()` re-exports `dyn()` schedules (see
stepping a run frame by frame there).

## Tips

- **Transfer again after scene changes**, or **Update Params on Remote** for
  parameters only. Re-export only for a new **Project Name**.
- **Delete to tidy up** `blender-export/`.
- **If Open URL goes to the wrong port**, change **Port**.

## See Also

- [Connections](../../connections/index.md)
- [Running the Simulation](simulating.md)
- [Baking Animation](baking.md)
- [Exporting USD and Alembic Caches](exporting.md)
- [JupyterLab Python API](../../../jupyterlab_api/index.rst)

:::{admonition} Under the hood
:class: toggle

**How it fits together**

```{figure} ../../images/jupyterlab/how_it_fits.svg
:alt: Sequence diagram with three lanes. Blender plus add-on on the left, solver host in the middle, browser on the right. The add-on transfers mesh and parameters and exports the notebook to the solver host, opens the JupyterLab URL in the browser, and the browser attaches back to the solver host via BlenderApp.open
:width: 760px

The add-on sends scene, parameters and notebook over the solver connection. The
browser opens the URL on Blender's machine (default port shown). A remote host
needs the port forward under Prerequisites.
```

The add-on never calls JupyterLab's REST API.

**What the notebook reads**

`BlenderApp.open(...)` reads `data.pickle`, `param.pickle` and `upload_id.txt`
under the project root, raising `FileNotFoundError` if any is missing. Building
clears `session`, including its `output` frames and saved states.

**Transport**

The add-on writes and deletes the notebook with JSON requests on the control
channel. The server resolves paths under `examples`, creates subfolders, and
refuses escapes.
:::
