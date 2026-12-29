# Run in Passes

Where a cloth will fold is known only after it has been simulated.
With **Passes** above 1, **Run** simulates more than once.
Before each new pass, the cloth gets more triangles where the last one showed it needs them.

```{figure} ../../images/refine/run_passes.png
:alt: The Multi-Pass Cloth box open, with Passes set to 3
:width: 500px

The **Multi-Pass Cloth** box, above the **Run** button of the **Solver** panel.
```

1. Set the scene up with a cloth mesh fine enough to form the folds you want, and connect to the solver.
2. In the **Solver** panel, open the **Multi-Pass Cloth** box <!-- [feature] prop:State.show_passes --> and set **Passes**. <!-- [feature] prop:State.run_passes -->
3. Press **Run Passes**, which names the number, as in *Run 3 Passes*. <!-- [feature] op:object.run_shell_passes --> It transfers, runs and fetches by itself.
4. Play the animation of the last pass.
5. Bake to keep it, or press **Restore Original Mesh**.

| Setting | Meaning |
| ------- | ------- |
| **Passes** | How many times to simulate. 1 is a plain run, and the default. |
| **Max Increase** | How many times the original triangles the cloth may have in the last pass. 2 is twice. The default is 3. The line below shows the numbers. <!-- [feature] prop:State.run_max_increase --> |

## What Gets Finer

- **Max Increase** counts all cloth together, and each pass grows by the same factor.
- Only objects in a Shell group get more triangles.
- The box lists the cloth of the Shell groups under **Refine in Passes**. <!-- [feature] list:SOLVER_UL_RefineObjects --> <!-- [feature] prop:State.refine_objects_index --> Turn an object off and it keeps your mesh in every pass, for example a shirt under a coat. <!-- [feature] prop:AssignedObject.refine_in_passes -->
- The cloth never gets coarser than your mesh.

## While the Passes Run

- The closed box still says *Multi-Pass Cloth (3 Passes)*, and the button *Run 3 Passes*.
- The progress display shows *Pass 2 of 3*. **Abort** or **Terminate** ends all the passes.
- Other solves wait. **Run**, **Resume**, **Transfer**, baking and **Delete Remote Data** are greyed with *The passes are running*. Their MCP tools are refused too.
- When a pass fails, the rest do not run. The reason is shown below the button.
- Press the button again to start over from the original mesh. The animation of the last passes is replaced.

## How Fine the Folds Can Be

- Your mesh decides which folds form. On one that is too coarse they come out few and broad, and later passes sharpen those rather than add new ones.
- No edge gets much shorter than about 2.3 times **Contact Gap** and **Contact Offset** together. Lower these for finer folds.
- Beside a pressed fold or a narrow wedge the cloth stays coarser, where finer triangles would start too close to each other.

:::{note}
In our tests, the folds were resolved as well as or better than on a uniform mesh with the same number of triangles.
All passes together took longer to solve than one run on that uniform mesh.
Each pass is a new simulation, so folds may form in other places than in the pass before.
:::

## The Original Mesh Is Kept

The refined mesh is temporary. The **Solver** panel says *Refined mesh, temporary until baked*. <!-- [feature] hint:_draw_run.refined_mesh_temporary_until_baked -->

**Restore Original Mesh** puts your mesh back exactly as it was, with its pins and seams. <!-- [feature] op:object.restore_original_meshes --> <!-- [feature] msg:OBJECT_OT_RestoreOriginalMeshes.restored_the_original_mesh_of -->

- It works for as long as the mesh is not baked, also after an abort, a failed pass, a disconnect or a rename.
- The original is saved in the `.blend`. <!-- [feature] prop:RefinedMesh.coarse -->
- After an abort or a failure the mesh stays as the last pass left it, and the button is there.
- The animation belongs to the refined mesh, so it is cleared.
- Edits made to the refined mesh are lost. You are asked first when its shape was edited.
- It is refused where a pin, seam or stitch made later needs vertices or edges the original does not have. The message names it.

**Bake Animation** and **Bake Single Frame** make the refined mesh final and let the original go. Objects that are not baked keep theirs.

## What Is Carried

Vertices are only added. The original ones keep their numbers.
The faces of the refined mesh are triangles, cut from the ones the solver was sent.
A **Finished View** of the pieces is made again for the new mesh, with its look.

- Vertex groups, UV maps, attributes, materials, shape keys and custom normals carry over.
- A vertex added between two pinned vertices is pinned. One beside a pin is not.
- Fold lines, stitch lines, turned edges, seams and sharp edges stay on their edges.
- Seams and snapped stitches between pieces carry over. A welded seam is cut alike on both sides.

These are refused by name before the first pass, and nothing is changed:

- keyframed vertices, and pins with a captured deformation
- a rest angle taken from another object
- a mesh shared by several objects, or linked from another file
- text attributes
- a bound Surface Deform, Mesh Deform, Laplacian Deform or Corrective Smooth modifier
- a Hook on vertices, Multiresolution, Skin, hair, or a Mesh Cache of your own
- another object bound to the mesh

## Automate It

In the node editor, set **Passes** and **Max Increase** on the **Run Simulation** action. **Restore Original Mesh** and **Refine Shells** are actions too.

| MCP tool | Python API | What it does |
| -------- | ---------- | ------------ |
| `run_simulation` | `solver.run_simulation` | With `passes` above 1, runs the passes. `passes` in `get_remote_status` follows them. |
| `restore_original_meshes` <!-- [feature] tool:restore_original_meshes --> | `solver.restore_original_meshes` <!-- [feature] api:_Solver.restore_original_meshes --> | Puts the original meshes back. |
| `set_object_refine_in_passes` <!-- [feature] tool:set_object_refine_in_passes --> | `solver.set_object_refine_in_passes` | Turns **Refine in Passes** on or off for one object. |
| `refine_shells` <!-- [feature] tool:refine_shells --> <!-- [feature] op:object.refine_shells --> <!-- [feature] msg:OBJECT_OT_RefineShells.refined_objects_triangles_are_now --> | `solver.refine_shells` <!-- [feature] api:_Solver.refine_shells --> | Refines once by the fetched animation, without running. <!-- [feature] prop:OBJECT_OT_RefineShells.max_increase --> |

```python
solver.run_simulation(passes=3, max_increase=2.0)  # max_increase needs passes above 1
solver.restore_original_meshes()

# One step by hand, with an animation fetched.
solver.refine_shells(["Shirt"], max_increase=2.0)
```
