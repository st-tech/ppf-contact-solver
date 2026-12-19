# 🎬 Your First Simulation

Drape a cloth over a sphere, from an empty file to playback.

The defaults simulate 180 frames at 60 FPS (3 seconds). See
[Scene Parameters](../workflow/params/scene.md).

## Before You Start

- [Install](install.md) the add-on and have a solver Blender can reach
  ([Connections](../connections/index.md)).
- Optional: save the `.blend` (**File > Save**) before step 5, so the copy icon can fill in
  **Project Name**.
- Unsaved, fetched animation goes to a temporary folder. It moves to `data`
  beside the `.blend` on first save.

## Build the Scene

1. **Delete the default cube.** Select it and press <kbd>X</kbd> (or **Object >
   Delete**).

2. **Add the static sphere.** Choose **Add > Mesh > Ico Sphere**. In **Adjust
   Last Operation**, set **Subdivisions** to **4** (1,280 triangles) and keep
   **Radius** 1 m. Optionally use **Object > Shade Smooth** (display only). <!-- [feature] prop:InvisibleColliderKeyframe.radius --> <!-- [feature] prop:InvisibleColliderItem.radius -->

   ```{figure} ../images/getting_started/step2_sphere.png
   :alt: Ico sphere at the origin, drawn with its wireframe
   :width: 280px

   After step 2: the ico sphere, with wireframe.
   ```

3. **Add the cloth plane, clear of the sphere.** Choose **Add > Mesh > Plane**,
   with **Size** **2.4 m** and **Location Z** **1.05 m**. That leaves 5 cm above
   the sphere (3D cursor at origin). By default the solver rejects overlapping
   objects at frame 1.

   ```{figure} ../images/getting_started/step3_plane.png
   :alt: Square plane above the ico sphere
   :width: 380px

   After step 3: a single-quad plane above the sphere.
   ```

4. **Subdivide the plane so it can drape.** Choose **Add Modifier > Generate >
   Subdivision Surface**:

   - **Type**: **Simple** (keeps the outline square)
   - **Levels Viewport** and **Render**: **5**
   - Click **Apply**, so the solver receives the mesh.

   The result is 32 × 32 quads (33 × 33 vertices).

   ```{figure} ../images/getting_started/step4_subdiv.png
   :alt: Plane subdivided into a 32 by 32 grid of quads above the ico sphere
   :width: 380px

   After step 4: the 32 × 32 grid the solver receives.
   ```

   :::{tip}
   Aim for an **average edge length of 1–3 % of the cloth's bounding-box
   diagonal** (here 2.2 %). Finer costs more; coarser gives blocky wrinkles. See
   [Scene Setup via MCP](../integrations/mcp_scene_setup.md).
   :::

## Connect to the Solver

5. **Pick a connection type.** In **Backend Communicator**, set **Type** to your
   platform's native type: **Windows Native**, **macOS Native**, or **Linux
   Native**. Then fill in:

   - **Solver Path**: the unzipped distribution or your checkout. A
     subfolder resolves upward. Look for *Solver path valid*. See [Windows](../connections/windows.md),
     [macOS](../connections/macos.md), or [Linux](../connections/linux.md).
   - **GPU** / **CPU** toggle (**Compute Device**): keep **GPU** if you have
     one.
   - **Project Name**: letters, digits, `.`, `-`, and `_`. When it reads
     `unnamed` and the file is saved, the copy icon fills it in.

   For other types, see [SSH](../connections/ssh.md) and
   [Docker](../connections/docker.md).

6. **Connect, then start the server.** Click **Connect**. Native types check the
   build for your device, and the status reads `Status: Waiting for Server
   Start...`. Click **Start Server on Remote** (also for native types). The
   button reads **Server Starting...**, then the status reads `Status: Waiting
   for Data`.

   For a port error and its **Force Terminate Process** button, see
   [Port N is in use](../troubleshooting.md#port-n-is-in-use).

## Register the Objects with the Add-on

7. **Create the Cloth group (Shell).** In **Dynamics Groups**, click **Create
   Group**, set the type dropdown beside **Name** to **Shell**, and rename it
   *Cloth*. Select the plane, then click **Add Selected Objects**. It turns
   green. <!-- [feature] panel:DYNAMICS_PT_Groups --> <!-- [feature] op:object.add_objects_to_group --> <!-- [feature] op:object.add_intersection_allowance_objects --> <!-- [feature] prop:InvisibleColliderItem.name --> <!-- [feature] prop:MaterialMapSample.source_name --> <!-- [feature] prop:MaterialMapItem.source_name -->

   ```{figure} ../images/getting_started/step3_group_created.png
   :alt: Dynamics Groups panel after Create Group, Add Selected Objects highlighted
   :width: 500px

   After **Create Group**. Press **Add Selected Objects** (red outline) next.
   ```
<!-- [feature] op:object.create_group -->

8. **Create the Sphere group (Static).** Click **Create Group**, set the type to
   **Static**, and rename it *Sphere*. Select the sphere, then click **Add
   Selected Objects**. It turns blue.

   ```{figure} ../images/getting_started/first_sim_start.png
   :alt: 3D viewport showing a green subdivided plane above a blue ico sphere
   :width: 640px

   The starting scene. Green is Shell (cloth), blue is Static (sphere).
   ```

   The default material (Baraff-Witkin cloth) is fine.

## Transfer, Run, and Play Back

9. **Transfer.** In the **Solver** panel, click **Transfer**. A progress bar <!-- [feature] panel:SSH_PT_SolverPanel -->
   shows *Encoding scene geometry...*, *Encoding parameters...*, *Uploading
   scene...*, and *Building Scene...*. The status ends at `Status: Ready to
   Run`.

<!-- [feature] op:solver.save_quit -->
10. **Run.** Click **Run**. The status goes *Loading Solver...*,
    *Initializing...*, then *Simulation Running...*. **Realtime Statistics** appear. **Save and Quit** and
    **Terminate** end the run early. The newest frame shows in the viewport;
    the rest wait for step 11. See
    [Running the Simulation](../workflow/sim/simulating.md). <!-- [feature] prop:State.show_statistics --> <!-- [feature] msg:SOLVER_OT_SaveAndQuit.no_simulation_is_running_to_save -->

<!-- [feature] hint:SOLVER_PT_SolverPanel.clear_local_animation_before_running -->
<!-- [feature] op:solver.clear_animation -->
    :::{note}
    If **Run** is grayed out with *Clear local animation before running*, click
    **Clear Local Animation** first.
    :::

11. **Fetch and play back.** After the run, click **Fetch All Animation**. The
    **Solver** panel says how many frames are unfetched. Fetching sets the frame
    range and starts playback. The animation is stored in `data/<blend name>/`
    next to the `.blend` and plays through a **Mesh Cache** modifier,
    `ContactSolverCache`.

    ```{figure} ../images/getting_started/first_sim_end.png
    :alt: 3D viewport showing green cloth draped over the blue sphere
    :width: 640px

    The draped result.
    ```

    ```{figure} ../images/simulating/pc2_modifier.png
    :alt: Blender Properties editor on the Modifier tab showing the ContactSolverCache Mesh Cache modifier with Format PC2 and a File Path inside the data folder
    :width: 500px

    The modifier in **Properties > Modifier Properties**. Its **File Path**
    points into `data/<blend name>/`.
    ```

:::{admonition} Under the hood
:class: toggle

Each simulated mesh gets one PC2 point-cache file. See
[How Animation Plays Back](../workflow/sim/simulating.md#how-animation-plays-back).
:::

:::{tip}
Keep `data/<blend name>/` beside the `.blend` when moving or sharing it. The
modifier uses a relative path.
:::

:::{tip}
To share without the add-on, [bake](../workflow/sim/baking.md) the animation to
keyframes.
:::

## Where to Go Next

- **Change how the fabric behaves.**
  [Material Parameters](../workflow/params/material.md) and
  [Fabric Presets](../workflow/params/fabric_presets.md).
- **Hold or move parts of an object.**
  [Pins and Operations](../workflow/constraints/pins.md) and
  [Invisible Colliders](../workflow/constraints/colliders.md).
- **Set the scene.** [Scene Parameters](../workflow/params/scene.md): gravity,
  wind, time step, frame count.
- **Organize groups.** [Object Groups](../workflow/scene/object_groups.md).
- **Keep the result.** [Baking](../workflow/sim/baking.md) and
  [Exporting](../workflow/sim/exporting.md).
- **Fix a problem.** [Troubleshooting](../troubleshooting.md).
