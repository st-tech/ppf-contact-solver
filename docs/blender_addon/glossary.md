# 📖 Glossary

Terms used across the add-on documentation, grouped by subject and
alphabetized within each group.

## Scene and Constraints

### Groups and objects

**Collision Active Duration Windows**
: A toggle that limits an object's contact to chosen frame ranges, called
  **Active Windows**. See
  [Active Collision Windows](workflow/scene/object_groups.md#active-collision-windows).

**Dynamics Groups**
: The sidebar panel where object groups are created and edited. See
  [The Dynamics Groups Panel](workflow/scene/object_groups.md#the-dynamics-groups-panel).

**Hair Curves**
: Blender's hair object, created by **Empty Hair**, **Fur** and **Quick Fur**.
  It joins a **Rod** group, and each curve point is a simulated vertex. See
  [Hair Curves](workflow/scene/hair_curves.md).

**Include**
: The checkbox on each row of a group's object list. Unchecking it leaves the
  object out of the next **Transfer**. See
  [The Object List](workflow/scene/object_groups.md#the-object-list).

**Object group**
: A named set of objects sharing one type and one set of material parameters.
  Some pages call it a dynamics group. See
  [Object Groups](workflow/scene/object_groups.md) and
  [Static Objects](workflow/scene/static_objects.md).

**Overlay Color**
: A per-group viewport tint that shows which group an object belongs to. It is
  not sent to the solver. See
  [Overlay Colors](workflow/scene/object_groups.md#overlay-colors).

**PDRD**
: Group type for exactly rigid bodies with a closed surface. PDRD stands for
  Painless Differentiable Rotation Dynamics. See
  [PDRD-Specific](workflow/params/material.md#pdrd-specific).

**Rod**
: Group type for 1D structures (ropes, wires, threads, hair), from mesh, curve
  or Hair Curves objects. See
  [Group Types](workflow/scene/object_groups.md#group-types).

**Sand**
: Group type for granular bodies: a cloud of grains of one radius. **Convert To
  Solid Particle Mesh** makes the grains. See
  [Sand-Specific](workflow/params/material.md#sand-specific).

**Shell**
: Group type for thin deformable surfaces (cloth, fabric). Accepts mesh
  objects. See [Group Types](workflow/scene/object_groups.md#group-types).

**Solid**
: Group type for volumetric deformable bodies, which the solver
  tetrahedralizes. See
  [Group Types](workflow/scene/object_groups.md#group-types).

**Static**
: Group type for collision objects that the solver does not deform, also called
  Static colliders. See
  [Static Objects](workflow/scene/static_objects.md).

**UUID**
: The stable ID on each group and assigned object, so renaming keeps references
  intact. **Run UUID Migration** adds missing IDs. See
  [UUID Migration](troubleshooting.md#uuid-migration).

### Pins, motion, and colliders

**Apply Soft Constraints**
: A checkbox on a **Static** group that holds the collider with springs, so it
  can yield in a pinch. **Stiffness** sets how firm they are. See
  [Apply Soft Constraints](workflow/params/material.md#apply-soft-constraints).

**Capture Deformation**
: Records how a mesh driven by an **Armature**, **Lattice** or similar deformer
  moves, so a pin or a **Static** collider follows it. See
  [Capture Deformation](workflow/constraints/pins.md#capture-deformation),
  [Armature-Driven Static Objects](workflow/scene/static_objects.md#armature-driven-static-objects),
  and
  [Re-capturing Every Deformation at Once](workflow/scene/static_objects.md#re-capturing-every-deformation-at-once).

**Center**
: The dropdown that sets the pivot of a pin's **Spin** or **Scale**:
  **Centroid**, **Fixed**, **Max Towards**, or **Vertex**. See
  [Center-Mode Dropdown and Overlays](workflow/constraints/pins.md#center-mode-dropdown-and-overlays).

**Duration**
: A pin setting that releases the pin **Active For** a number of frames after
  the **Starting Frame**. On a **PDRD** group it reads **Release** and **After
  (frames)**. See [Pin Settings](workflow/constraints/pins.md#pin-settings).

**[Embedded] Move**
: A pin row that **Make Keyframe** or **Capture Deformation** adds to replay
  recorded motion. After a capture it reads **[Embedded] Move (Captured)**. See
  [Pins That Follow Animation](workflow/constraints/pins.md#pins-that-follow-animation).

**Invisible collider**
: A wall or sphere without a mesh that the solver treats as a collision
  boundary. It differs from a **Static** collider. See
  [Invisible Colliders](workflow/constraints/colliders.md).

**Operation**
: A timed action on a pin: **Move By**, **Spin**, **Scale**, or **Torque**. A
  **PDRD** pin offers **Translate** and **Rotate** instead. See
  [Pins and Operations](workflow/constraints/pins.md).

**Pin**
: A named set of vertices that the solver holds in place. It can carry
  operations, recorded motion, **Pull**, and **Duration**. See
  [Pins and Operations](workflow/constraints/pins.md).

**Pull**
: A pin setting that replaces the exact hold with a soft force of a chosen
  **Strength**. See [Pin Settings](workflow/constraints/pins.md#pin-settings).

**Static ops**
: **Move By**, **Spin**, and **Scale** motions added to a **Static** object in
  its group's **Transform** sub-box. See
  [The Transform Sub-Box](workflow/scene/static_objects.md#the-transform-sub-box).

**Torque**
: A pin **Operation** that applies a rotational force about a principal axis of
  the pinned vertices. See [Torque](workflow/constraints/pins.md#torque).

### Stitching and merging

**Finished View**
: One smooth object with thickness that shows sewn pieces as a garment and
  follows them. See
  [Finished View](workflow/tailor_finished.md).

**Merge pair**
: Two objects that the solver sews together with a soft stitch. **Snap A to B**
  creates the pair. See [Snap and Merge](workflow/constraints/snap_merge.md).

**Seam**
: A run of edges of one **Shell** sewn to a run of edges of another. See
  [Tailoring Seams](workflow/tailor.md).

**Snap A to B**
: Moves object A next to object B, records stitch points, and registers a
  **merge pair**. When A is **Static**, B moves instead. See
  [Snap and Merge](workflow/constraints/snap_merge.md).

**Snap and Merge**
: The panel with **Snap A to B**, the **Merge Pairs** box, and **Post Snap
  Exactly**. See [Snap and Merge](workflow/constraints/snap_merge.md).

**Stitch points**
: The target points that **Snap A to B** records for a **merge pair**. Some
  pages call them stitch anchors, and the stitch a cross-stitch. See
  [What a Snap Records](workflow/constraints/snap_merge.md#what-a-snap-records).

**Stitch Stiffness**
: Strength of a stitch's soft force (default 1.0). A stitch is never an exact
  weld. See [Snap and Merge](workflow/constraints/snap_merge.md).

**Tailor Mode**
: The viewport mode of the **Tailor** panel for picking seams. See
  [Tailor Mode](workflow/tailor.md#tailor-mode).

### Panels and mesh tools

**Examples**
: The sidebar panel that builds a bundled example scene without downloading a
  script. See [Examples](getting_started/tour.md#examples).

**Mesh Cleaning**
: The box that scans selected meshes for geometry that stops a **Transfer** or
  a solve, and offers repairs. See
  [Mesh Cleaning](workflow/scene/mesh_cleaning.md).

**Mesh Repair**
: The panel of mesh preparation tools: **Mesh Cleaning**, **Symmetric
  Triangulate**, **Intersection Correction** and **Resolve All Intersections**.
  See [Mesh Cleaning](workflow/scene/mesh_cleaning.md).

**Node Interface**
: A node graph, edited in **Contact Solver Nodes**, that can hold the whole
  solver setup in place of the panels. See
  [Node Interface](workflow/node_editor.md).

**Resolve All Intersections**
: A **Mesh Repair** button that moves overlapping **Solid** and **PDRD** objects
  apart, then reshapes **Shell** cloth. See
  [Resolve All Intersections](workflow/scene/mesh_cleaning.md#resolve-all-intersections).

**Visualization**
: The panel of checkboxes that hide viewport overlay categories. See
  [Hiding Viewport Overlays](workflow/index.md#hiding-viewport-overlays).

## Parameters and Simulation

### Material and object settings

**Allow Intersections**
: Per-group and per-pin checkboxes that take chosen pairs out of contact, with
  no overlap errors. **Allow Rest Proximity** does this for close starts. See
  [Allow Intersections](workflow/params/material.md#allow-intersections).

**Bend Stiffness**
: Per-group resistance to bending on **Shell** and **Rod** groups. See
  [Bend Stiffness on a Rod](workflow/params/material.md#bend-stiffness-on-a-rod).

**Contact Gap**
: The distance at which the solver starts pushing two surfaces apart. See
  [Contact Gap and Contact Offset](workflow/params/material.md#contact-gap-and-contact-offset).

**Contact Offset**
: Per-group padding added on top of the **Contact Gap**. See
  [Contact Gap and Contact Offset](workflow/params/material.md#contact-gap-and-contact-offset).

**Density-Normalized (Pa/ρ)**
: A checkbox beside **Young's Modulus**. On (default), changing **Density**
  alone does not change the motion. Off, the value is in pascals. See
  [Density-Normalized (Pa/ρ)](workflow/params/material.md#density-normalized-paρ).

**Fasten**
: Puts a trimming, such as a button, on a piece of cloth. It follows the cloth
  and is never simulated. See
  [Fasten a Trimming](workflow/tailor_trimmings.md#fasten-a-trimming).

**Hinge**
: A per-object **PDRD** setting that pins the body and lets it rotate about one
  principal axis only. See
  [Hinge Joints](workflow/params/material.md#hinge-joints).

**Local Gap Limit**
: A percentage (default `25`) that lowers the contact gap where the mesh is
  fine. It applies to every group type but **Sand**. See
  [Local Gap Limit](workflow/params/material.md#local-gap-limit).

**Lock Translation / Lock Rotation**
: Per-object checkboxes that restrict a dynamic object's rigid motion, while
  deformation stays free. See
  [Lock Translation and Lock Rotation](workflow/params/material.md#lock-translation-and-lock-rotation).

**Material parameter**
: A per-group property that controls deformation, density, stiffness, friction,
  or contact. See [Material Parameters](workflow/params/material.md).

**Model**
: A group's material model: **Baraff-Witkin** or **ARAP** for **Shell**,
  **Stable NeoHookean** or **ARAP** for **Solid**. A **Rod** always uses ARAP.
  See [Rows by Group Type](workflow/params/material.md#rows-by-group-type).

**Padlock**
: A lock icon that keeps a material row through presets, profiles and pastes. It
  does not stop keyframes. See
  [Padlocks](workflow/params/material.md#padlocks).

**Plasticity**
: A **Shell** and **Solid** setting that lets the rest shape drift permanently.
  **Bend Plasticity** (**Shell**, **Rod**) does this for bending. See
  [Plasticity](workflow/params/material.md#plasticity).

**Preset**
: A dropdown that applies a bundled material to a **Shell** or **Solid** group.
  A **Profile** is a file you save yourself. See
  [Fabric Presets](workflow/params/fabric_presets.md).

**Profile**
: A named set of values in a TOML file: scene, material, pin-operations, or
  connection (see **Connection profile**). See
  [Scene Profiles](workflow/params/scene.md#scene-profiles),
  [Material Profiles](workflow/params/material.md#material-profiles), and
  [Saving Operations to a Profile](workflow/constraints/pins.md#saving-operations-to-a-profile).

**Rayleigh Damping**
: Stiffness-proportional damping, set by **Deformation Damping** and **Bending
  Damping** (both default 0.0, off). See
  [Rayleigh Damping](workflow/params/material.md#rayleigh-damping).

**Shrink**
: Rest-shape scale: below 1.0 shrinks it, above 1.0 enlarges it. See
  [Shrink X / Shrink Y](workflow/params/material.md#shrink-x--shrink-y),
  [Shrink](workflow/params/material.md#shrink), and
  [Shrink on a Rod](workflow/params/material.md#shrink-on-a-rod).

**Spatial Material Map**
: Varies one material parameter across a surface or strand, using vertex
  weights. See
  [Spatial Material Maps](workflow/params/material.md#spatial-material-maps).

**Strain Limit**
: Stops **Shell** and **Rod** edges stretching past a percentage of rest length
  (default 5), when **Enable Strain Limit** is on. See
  [Strain Limit](workflow/params/material.md#strain-limit).

**Tetrahedralizer**
: The per-object choice of **fTetWild** (default) or **TetGen** for a **Solid**.
  See
  [Tetrahedralizer (per object)](workflow/params/material.md#tetrahedralizer-per-object).

**Velocity Overwrite**
: Per-object keyframes that set linear or spin velocity at chosen frames. On
  **PDRD** it is titled **Velocity (free launch)**. See
  [Velocity Overwrite](workflow/params/material.md#velocity-overwrite).

### Scene-wide settings and forces

**Dynamic parameter**
: A scene setting whose value is keyframed over time. See
  [Dynamic Parameters](workflow/params/dynamic.md).

**Fluid Simulator**
: Air that pushes the simulated objects and is pushed by them. See
  [Fluid Simulator](workflow/params/fluid_simulator.md).

**Force Fields**
: The box that sends Blender's **Force**, **Wind**, **Vortex**, and
  **Turbulence** fields, or a short script, to the solver. See
  [Force Fields](workflow/params/force_fields.md).

**Scene Configuration**
: The sidebar panel for settings that apply to the whole simulation. See
  [Scene Configuration Panel](workflow/params/scene.md#scene-configuration-panel).

**Scene parameter**
: A setting for the whole scene rather than one group, such as **Frame Count**
  or **Gravity**. See [Scene Parameters](workflow/params/scene.md).

**Starting Frame**
: The Blender frame of the first solver frame and simulated time zero (default
  1, minimum 0). See [Scene Parameters](workflow/params/scene.md#basic).

**Time Scale**
: A slider (default 1.0) for the speed of Blender animation in simulated time.
  Solve cost grows as 1 / Time Scale. See
  [Scene Parameters](workflow/params/scene.md#basic).

**World Scaling**
: The physical size a scene is simulated at (default 1.0). The result keeps its
  authored size. See [World Scaling](workflow/params/scene.md#world-scaling).

### Running a simulation

**Check Start Pose**
: A button that lists what a **Transfer** would refuse in the first frame,
  without a connection. See
  [Check Start Pose](workflow/sim/simulating.md#check-start-pose).

**Checkpoint**
: A saved state of a run that **Resume** can continue from. See
  [Save and Checkpoints](workflow/params/scene.md#save-and-checkpoints).

**Delete Remote Data**
: Wipes the project data on the solver host, cached results included. The next
  step is **Transfer**. See
  [The Buttons](workflow/sim/simulating.md#the-buttons).

**JupyterLab**
: The notebook environment on the solver host, which can run a transferred
  simulation while Blender is closed. See
  [JupyterLab](workflow/sim/jupyterlab.md).

**Mesh topology changed warning**
: The warning *Mesh topology changed since last transfer (groups differing:
  ...). Re-transfer to sync.* It does not block the action. See
  [Mesh Topology Changed Warning](workflow/sim/simulating.md#mesh-topology-changed-warning).

**Resume**
: Continues a stopped or failed simulation from a saved checkpoint. Frames after
  that checkpoint are overwritten. See
  [Resuming a Run](workflow/sim/simulating.md#resuming-a-run).

**Run**
: Starts the simulation on the solver host. See
  [Running the Simulation](workflow/sim/simulating.md).

**Save and Quit**
: A button that asks a running solve to save its state and stop. See
  [The Buttons](workflow/sim/simulating.md#the-buttons).

**Solver**
: The sidebar panel with the buttons that drive a simulation, such as
  **Transfer**, **Run**, and **Bake Animation**. See
  [The Solver Panel](workflow/sim/simulating.md#the-solver-panel).

**Status line**
: The `Status:` line of **Backend Communicator**, showing the solver's state.
  See [Status Line States](workflow/sim/simulating.md#status-line-states).

**Terminate**
: A button that stops a running solve at once without saving state. Simulated
  frames can still be fetched. See
  [The Buttons](workflow/sim/simulating.md#the-buttons).

**Transfer**
: Uploads geometry, pins, colliders, and parameters, then builds the scene. It
  removes simulated frames and checkpoints already on the solver host. See
  [The Buttons](workflow/sim/simulating.md#the-buttons).

**Update Params on Remote**
: Uploads parameters without geometry and rebuilds. Checkpoints are kept. See
  [Update Params vs Transfer](workflow/sim/simulating.md#update-params-vs-transfer).

### Results and playback

**Bake**
: Converts fetched animation into shape keys and keyframes that play without the
  add-on. See [Baking Animation](workflow/sim/baking.md).

**Clear Local Animation**
: Removes the fetched animation from simulated objects, so **Run** becomes
  available again. The solver host is not touched. See
  [The Buttons](workflow/sim/simulating.md#the-buttons).

**Export USD and Export Alembic (ABC)**
: Buttons that write fetched animation to a point cache for another application.
  Rod curves and Hair Curves are not carried. See
  [Exporting USD and Alembic Caches](workflow/sim/exporting.md).

**Fetch All Animation**
: Downloads the frames the scene does not have yet and applies them to the
  simulated objects. See
  [How Animation Plays Back](workflow/sim/simulating.md#how-animation-plays-back).

**Object Statistics**
: The panel showing what the solver measured for one object, with **Export CSV**
  for every fetched frame. See
  [Reading Per-Frame Statistics](workflow/sim/simulating.md#reading-per-frame-statistics).

**PC2**
: The file format of the `ContactSolverCache` modifier, which plays back fetched
  animation on meshes. See
  [How Animation Plays Back](workflow/sim/simulating.md#how-animation-plays-back).

## Connections and Integrations

### Connecting and the server

**Backend Communicator**
: The main sidebar panel for connecting, starting the server, and reading the
  status line. See
  [Tour of the UI](getting_started/tour.md#backend-communicator).

**Compute Device**
: Chooses whether a run uses the solver host's **GPU** (CUDA, ROCm or Metal) or
  the **CPU** build. See {ref}`Choosing the build <choosing-the-build>`.

**Connect**
: Opens the connection to the solver host and checks the solver folder. It does
  not start the server. See
  [What Happens When You Connect](connections/index.md#what-happens-when-you-connect).

**Connection profile**
: A named TOML entry with one host's connection fields. See
  [Connection Profiles](connections/profiles.md).

**Disconnect**
: Closes the connection and leaves the server running. See
  [Disconnecting and Stopping the Server](connections/index.md#disconnecting-and-stopping-the-server).

**Force Terminate Process**
: A recovery button shown under a connection error. It can end programs that are
  not the solver, so read the line under it. See
  [What Force Terminate Process Ends](connections/index.md#what-force-terminate-process-ends).

**GPU Backend**
: Picks **Automatic**, **CUDA**, or **ROCm** when the host holds several GPU
  builds. See {ref}`Choosing the build <choosing-the-build>`.

**`ppf-cts-server`**
: The server program on the solver host that receives the scene and runs the
  solver, on port 9090 by default. **Start Server on Remote** starts it. See
  [Port Usage at a Glance](connections/index.md#port-usage-at-a-glance).

**Project Name**
: The project's name on the solver host (default `unnamed`). It takes letters,
  digits, `.`, `-`, and `_`. See
  [When Connect Is Unavailable](connections/index.md#when-connect-is-unavailable).

**Protocol version**
: The version of the add-on and server exchange. **Protocol Version Mismatch**
  means one of them is out of date. See
  [Protocol version mismatch](troubleshooting.md#status-protocol-version-mismatch).

**Session ID**
: An ID created at each connect, saved with the `.blend` and stamped on
  animation. A mismatch only logs a `Reconcile` line. See
  [Sessions and Recovery](workflow/sim/simulating.md#sessions-and-recovery).

**Solver host**
: The machine or container that runs `ppf-cts-server` and holds the project's
  scene and frames. See [Connections](connections/index.md).

**Solver Path**
: On a native type, the folder holding the solver distribution or checkout. See
  [What Happens When You Connect](connections/index.md#what-happens-when-you-connect).

**Start Server on Remote**
: Starts `ppf-cts-server` on the solver host and waits until it is ready. See
  [What Happens When You Connect](connections/index.md#what-happens-when-you-connect).

**Stop Server on Remote**
: Ends the server on the solver host. See
  [Disconnecting and Stopping the Server](connections/index.md#disconnecting-and-stopping-the-server).

### Connection types

**Docker**
: A connection type that runs the solver in a container on this machine's Docker
  daemon. See [Docker (Local)](connections/docker.md).

**Docker over SSH**
: A connection type that runs the solver in a container on a Docker host reached
  through SSH. See [Docker over SSH](connections/docker_over_ssh.md).

**Docker over SSH Command**
: **Docker over SSH**, with the SSH details taken from a pasted `ssh ...`
  command. See [Docker over SSH](connections/docker_over_ssh.md).

**Linux Native**
: A connection type that runs the solver as a child process on this Linux
  machine. See [Linux Native](connections/linux.md).

**macOS Native**
: A connection type that runs the solver as a child process on an Apple-silicon
  Mac. See {ref}`macOS Native <macos-native>`.

**Native type**
: A connection type whose solver is a local child process. These are
  [Windows Native](connections/windows.md),
  {ref}`macOS Native <macos-native>`, or
  [Linux Native](connections/linux.md). Only your platform's type works. See
  [Connections](connections/index.md).

**Remote type**
: A connection type using SSH or Docker: **SSH**, **SSH Command**, **Docker**,
  **Docker over SSH**, or **Docker over SSH Command**. See
  [Connections](connections/index.md).

**SSH**
: A connection type that runs the solver on a remote Linux host, with
  credentials entered as fields. See [SSH (Direct)](connections/ssh.md).

**SSH Command**
: Takes the connection details from a pasted `ssh ...` command, and still reads
  `~/.ssh/config`. See [SSH (Direct)](connections/ssh.md).

**Windows Native**
: A connection type that runs the solver as a Windows subprocess with a bundled
  Python. See [Windows Native](connections/windows.md).

### Scripting and MCP

**Blender Python API**
: The add-on's scripting API, separate from the
  [JupyterLab Python API](../jupyterlab_api/index.rst). See
  [Blender Python API](integrations/python_api.md) and its
  [Import](integrations/python_api.md#import) section.

**`execute_shell_command`**
: MCP tool that runs shell commands on the connected solver host, inside the
  container for Docker types. See [MCP Server](integrations/mcp.md).

<!-- [feature] prompt:run_simulation -->
**MCP prompt**
: A workflow starting point offered by the MCP server, such as
  `run_simulation`. See
  [Instructions and Prompts](integrations/mcp.md#instructions-and-prompts).

**MCP resource**
: A read-only asset of the MCP server. The one resource is the scene snapshot
  `blender://scene/current`. See [MCP Server](integrations/mcp.md).

**MCP server**
: The bundled Model Context Protocol server on `localhost`, port 9633 by
  default, that lets external agents drive the add-on. See
  [MCP Server](integrations/mcp.md).

**MCP tool**
: An operation the MCP server offers to agents through `tools/call`. It skips
  confirmation dialogs. See
  [MCP Server](integrations/mcp.md) and
  [Baking Animation](workflow/sim/baking.md#blender-python-api).

**`run_python_script`**
: MCP tool that runs Python inside Blender. See the security note in
  [MCP Server](integrations/mcp.md).

**Streamable HTTP**
: The MCP transport of the bundled server, through a single `/mcp` endpoint. See
  [Protocol](integrations/mcp.md#protocol).
