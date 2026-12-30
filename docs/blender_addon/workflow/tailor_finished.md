# Finished View

Press ![](../images/snap_merge/icons/finished.png){width=22px} **Finished View** in the **Tailor** panel to see the
garment instead of its pieces: seams joined, cloth smooth, with a thickness. The
button stays pressed in while the view is on. Press it again
(**Remove Finished View**) to turn the view off; the pieces come back as they were. <!-- [feature] op:object.tailor_finished_view --> <!-- [feature] op:object.tailor_remove_finished_view -->

MCP `list_finished_views` lists each view, its pieces and look, and why one is out of date. <!-- [feature] tool:list_finished_views -->

## What the View Shows

- It adds one object, *Finished View*, that follows the pieces on every frame.
  It takes no part in the simulation, and no group accepts it.
- The group colors of the body and the cloth step back while it is on.
- A pleated seam moves each vertex of the pleats onto the edge of the band. The
  layers stay apart and the band does not move.
- Only sewn seams join. Layers that touch stay apart, and so does what is sewn
  on the face of a piece, such as a pocket.
- A seam that is still open on a frame stays open there.
- Each piece keeps its materials and its render UV map. A piece turned inside
  out is turned to match the others.

## What Is Drawn and Rendered

- The view is drawn and rendered, and the pieces are not. Select a piece in the
  Outliner. It is drawn while you edit it, and all are when you hide the view.
- A piece that is the parent of another object stays drawn in the viewport.
- Stitch lines between its pieces are not drawn. During **Fetch All Animation** the
  pieces show instead of the view, which returns on the last frame.
- A deleted piece is no longer shown, and the view goes with its last piece. Undo
  brings both back.

## Several Garments and Selections

- With pieces selected, only they and what is sewn to them are finished.
- Each garment can have a view of its own, with its own settings. Select a piece
  of the next garment and press **+** beside the button.
- With several views, a list shows them. Its round button (**Pick Garment**)
  selects the pieces of a view, and the settings below are those of that view.
  Click a name to change it. <!-- [feature] op:object.tailor_pick_garment --> <!-- [feature] prop:OBJECT_OT_TailorPickGarment.view -->
- A piece is in one view. Garments sewn together are finished as one.
- Naming other pieces in `add_finished_view` adds a view. It no longer replaces
  the one there is.
- Cloth that no seam joins, such as a belt, is shown when its group holds sewn
  pieces, or when you select it. A message names the cloth left out.

## Settings

| Setting | Effect |
| --- | --- |
| **Smoothness** | How often each face is divided, 0 to 3 (default 1). The render divides once more. When a whole garment fills the picture, 1 is enough: 2 doubled the render time of a skirt and changed next to nothing. 0 shows the simulated faces. It plays fastest. Cloth of triangles gets a smooth surface made for triangles, so folds cast even shadows. A fold tighter than one triangle still shows the triangles. <!-- [feature] prop:FinishedLook.smoothness --> <!-- [feature] prop:State.finished_smoothness --> |
| **Thickness** | How thick the cloth is shown, default 0.002. 0 shows a single surface. <!-- [feature] prop:FinishedLook.thickness --> <!-- [feature] prop:State.finished_thickness --> |
| **Seam Lines** (icon) | Presses the closed seams into a shallow groove, about 1 mm wide, as where two rolled edges meet. Its own shadow darkens it, in the color of the cloth. There is none where a facing meets its edge. <!-- [feature] prop:FinishedLook.seam_lines --> <!-- [feature] prop:State.finished_seam_lines --> |
| **Lining** | Material of the inside. Empty shows the same cloth on both sides. It needs a thickness. <!-- [feature] prop:FinishedLook.lining --> <!-- [feature] prop:State.finished_lining --> |
| **Facing** | Shown with a lining: a vertex group of the pieces where the inside keeps the outer cloth, such as a front edge, a vent, a hem, or a lapel that turns over. It ends where the weight is one half, in an even line and not along the faces. Press the rebuild button after painting it. Red when no piece has the group. <!-- [feature] prop:FinishedLook.facing --> <!-- [feature] prop:State.finished_facing --> |
| **Edge** | Material of the cut edges, as painted leather has. It goes a little way over both faces, 0.3 mm, so no line shows where they meet. Turned edges keep the cloth. Empty shows the cloth. It needs a thickness. <!-- [feature] prop:FinishedLook.edge --> <!-- [feature] prop:State.finished_edge --> |
| **Handmade** | How much the stitches and round buttons look sewn by hand, 0 to 1 (default 0, a machine's work). The stitches get uneven, the row wanders a little, and buttons sit slightly turned and tilted. 0.25 suits most garments, and 1 looks clumsy. Each row and button keeps its own look on every frame; its name decides it. Bar tacks stay even. <!-- [feature] prop:FinishedLook.handmade --> <!-- [feature] prop:State.finished_handmade --> |
| **Stitch Dents** | How deep rows of stitches draw the cloth in, 0 to 1 (default 1). A row gets a shallow furrow, and a small pit at each hole. It shows only on materials made for it, see below. <!-- [feature] prop:FinishedLook.stitch_dents --> <!-- [feature] prop:State.finished_stitch_dents --> |
| **Wear** | How worn the cloth looks, 0 to 1 (default 0). It is measured on the fetched frames, and shows only on materials that read it, see below. <!-- [feature] prop:FinishedLook.wear --> <!-- [feature] prop:State.finished_wear --> |
| **Fuzz** | How much loose fiber stands off the cloth, 0 to 1 (default 0). It shows in the render only, see below. <!-- [feature] prop:FinishedLook.fuzz --> <!-- [feature] prop:State.finished_fuzz --> |
| **Plies** (selected piece) | Of how many layers of cloth the piece is made, default 1. A strap of two glued layers has 2, and is shown twice as thick. At a seam the thickness changes over one face. <!-- [feature] prop:TailorPiece.plies --> |

## Edges and Surface

A cut edge is slightly round, and the pattern goes on over it. A turned edge is a
half circle. You see a plain cut edge round only in the render, which keeps
playback fast. With an **Edge** material, or a piece of several plies, you see it
in the viewport too.

The smooth surface does not run through every solved point. Over triangles, 95 of
100 points lie within 1 mm of it, and 99 within 2.5 mm. That was measured on a
coat, a shirt and a pleated skirt. The simulation is not changed by it.

## Attributes for Materials

A material can read how near a point is to a seam or to an edge, for worn or
faded cloth. Use an **Attribute** node with one of these names:

| Attribute | 1 at |
| --- | --- |
| `ppf_seam_near` | a sewn seam |
| `ppf_edge_near` | an edge: an open one, such as a hem, a seam the cloth turns over at, or a fold line folded over |

Both fall evenly to 0 at 20 mm along the cloth, whatever the mesh. The edge of a
piece sewn on the face of another, such as a pocket, counts as an open one.

### Wear

With **Wear** above 0, a material can also read `ppf_wear`. It says how the
garment was worn, and nothing has to be painted:

- 1 is pale, as on the ridge of a crease. -1 stays dark, as in its valley. 0 is
  cloth that does not wear, and what a view without wear gives.
- The add-on measures how far each point stands out of the cloth 16 mm round it.
  It takes up to 60 frames, spread over the fetched ones. Frames with a deep crease count
  more, so a crouch leaves whiskers at the lap though the figure stands afterwards.
- Seams and edges are thicker and rub first, so they pale too, within 4 mm.
- It is measured again after each fetch. Frames where the seams are still open do
  not count.
- Before the first fetch only the seams and edges pale, and the panel says
  **No frames yet: only the edges are worn**.
- After you delete the animation the wear stays as it was measured, also when you
  press **Finished View** again.

Measured wear is one number for each point of the simulated mesh, so a mesh with
long edges shows broad creases only.

### Fuzz

With **Fuzz** above 0, short loose fibers stand off the cloth, as on wool or worn
cotton. They are hair curves in an object of their own, below the finished view:

- They take the color of the cloth where they root, checks and stripes too. They
  stay on their spot while the cloth moves.
- The viewport does not show them, so playback stays as fast as before.
- The nearer the camera comes, the more and the finer fibers are drawn. That is
  settled when you make the view. Press **Finished View** again after you set the camera.
- Use it for stills, and leave it at 0 in films. Only fibers the camera sees are
  made, so their number follows the camera, and motion blur may leave them out.
- The pieces need a material and a UV map, or the panel says
  **No fuzz: the cloth needs a material and a UV map**.
- Hiding the finished view in the render hides its fibers too. The inside with a **Lining**, and an
  **Edge** material, get no fibers.

### Stitch Dents

Thread pulled tight presses into the cloth. To show it, put the node group
**Stitch Dents** into the material of the cloth:

1. Lay the rows, and press **Finished View**. The file now has the group.
2. In the Shader Editor choose **Add > Group > Stitch Dents**. Link it between what
   goes into **Normal** and the shader.
3. Make the view again.

The rows are painted into one image for the whole file, saved with it. On an apron
with 3000 stitches it took 0.9 seconds and 1 MB. It is painted again only when a row
or a piece changed. Moving or deleting a row by hand shows after the next
**Finished View**. **Handmade** needs no new image. A bar tack has a furrow
without pits. The neighbor piece across a seam gets no furrow.

## Older Files

The saved file also renders in a Blender without the add-on, such as on a render farm.
Files saved by an older version lose the dents there: open the file with the add-on,
press **Finished View** again and save.
If a render shows a thin spike at a corner or a rim, an earlier version made the view.
Press **Finished View** again and save.

## Layer Attributes

Against the light, a hem or a felled seam is a darker strip with a sharp border.
Five more attributes tell a material how many layers of cloth lie at a point:

| Attribute | Value |
| --- | --- |
| `ppf_strip_depth` | How deep the point lies in the strip of the nearest turned edge, in meters. It is below 0 outside. |
| `ppf_strip_layers` | How many layers that strip has, the piece itself included: 3 in a hem turned twice. Outside it still tells the strip's number. |
| `ppf_allowance_depth` | The same depth, in the **Allowance** of the nearest seam. |
| `ppf_allowance_layers` | How many layers that allowance has on this side of the seam, the piece itself included. |
| `ppf_piece_plies` | The **Plies** of the piece. |

The layers are `ppf_piece_plies`, times `ppf_strip_layers` where `ppf_strip_depth`
is above 0, times `ppf_allowance_layers` where `ppf_allowance_depth` is above 0. So
an open seam that runs into a hem of 3 layers has 6 there. Compare with **Greater
Than**, not a ramp: the border is then sharp, also where the hem is narrower than a
face of the mesh. Where a hem turns a corner, the border cuts that corner short, by
less than a face of the simulated mesh. Each side of a seam has its own values. In a
view made before these were added, all five read 0.

## Lining, Facing and Seam Closing

A piece sewn on as a facing or a lining shows its own material; the settings
above are for cloth without one. A seam closes halfway between its two edges, in an even line. A gathered edge
gives way to the shorter one. To close the seams of a piece on its own edge, as
for a waistband, make it active and press
![](../images/snap_merge/icons/firm_edge.png){width=22px} **Firm Edge**. <!-- [feature] op:object.tailor_firm_edge -->

```{figure} ../images/snap_merge/finished_view.png
:alt: Tailor panel with the Finished View button pressed in, the Firm Edge and red rebuild buttons beside it, the Smoothness, Thickness and Seam Lines settings, and the Lining and Facing fields.
:width: 360px

The view is on, and a seam was added since.
```

```{figure} ../images/snap_merge/finished_views.png
:alt: Tailor panel with two finished views in a list, Shirt and Vest, each with a round button, and the settings of the marked one below.
:width: 360px

Two garments, each with a view of its own.
```

## Rebuilding and Modifiers

The rebuild button beside it makes the view again. It turns red after a
mesh or a seam changed; its tooltip says which. <!-- [feature] prop:OBJECT_OT_TailorFinishedView.again -->
A piece whose mesh changed is shown unsewn until then.

The view replaces the Subdivision Surface, Multiresolution, Solidify and Bevel
modifiers of the pieces, which are off while it is on. Another modifier that adds
or removes vertices is refused.
