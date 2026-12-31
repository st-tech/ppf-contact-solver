# Fit on the Figure

## Start From a Solved Frame

A figure is dressed in the order of life: solve the shirt, then put the waistcoat
over it as it hangs, and solve again.

1. Solve the shirt, and go to a frame where it hangs well.
2. Select it and press ![](../images/snap_merge/icons/start_here.png){width=22px} **Start From This Frame**. All that is sewn or tacked to it goes along, and so do buttons and buckles with **Simulate** on. <!-- [feature] op:object.start_from_frame -->
3. Place the waistcoat over it. Transfer again.

The cloth keeps the cut of its [Flat Pattern](params/material.md#rest-shape-per-object), its seams, pins and settings, and starts at
rest. Closed seams stay closed. The shape comes from the solver, so stay connected to it.
Cloth that [Keeps Folds](params/material.md) keeps the folds pressed so far. A closed seam folds from its own angle again.
With a [Fold Share](params/material.md) below 1, the same press after a new start folds the cloth further than it would have without one.
The frames in Blender are no substitute: [Post Snap Exactly](constraints/snap_merge.md#post-snap-exactly) closes their seams for the eye.

![](../images/snap_merge/icons/first_start.png){width=22px} **Back to the First Start** puts the cloth where it was before. The first start is kept in the file,
also when a later frame is taken. Both buttons clear the fetched frames, as **Transfer** does.
The solver has the new start after the next **Transfer**. <!-- [feature] prop:State.start_not_sent --> <!-- [feature] op:object.back_to_first_start --> <!-- [feature] msg:OBJECT_OT_BackToFirstStart.back_to_the_first_start -->

```{figure} ../images/snap_merge/tailor_start_frame.png
:alt: A solved skirt on a figure at frame 55, and the Tailor panel with the button Start From This Frame.
:width: 700px

**Start From This Frame** shows while the selected cloth is at a solved frame.
```

It refuses, and says what to do, in these cases:

| It refuses when | Why, or what to do |
| --- | --- |
| a piece has no Flat Pattern | The solved shape would become its cut. Press [Flatten to Pattern](tailor.md#flatten-to-pattern). |
| the **Rest Angle** of its group is taken from the shape it starts in | Set it to **Flat / Straight**. For cloth that is curved at rest, as a stiff waistband, set it to **From Reference Geometry** with a **Shape Key** that holds the bend. The new start goes into the Basis, and that key stays as it is. Its **Value** has to be 0, and the piece has no other key. |
| a piece has **Plasticity** on | The solver alone knows its stretch, and that would be lost. |
| a pin moves the piece | It would move it a second time. |
| keyframes or a constraint place a button or buckle that is simulated | The message names it. |
| a body does not stand as it did at that frame | The message names a frame that fits. A body that moves at the start of the first solve: remove those keys, so it starts where it ended. |

```python
solver.start_from_frame("Shirt front", frame=39)   # all that is sewn to it goes along
print(solver.list_started_pieces())                # filled a moment later
solver.back_to_first_start("Shirt front")
```

## Hold a Waist

A skirt or trousers stay up by their waistband. **Hold** keeps an edge of the cloth
on the body: it moves and turns with the body and does not slide.

1. Press **Check**. When a garment would slide, a row says how far. Press ![](../images/snap_merge/icons/hold.png){width=22px} **Hold** beside it. It holds the whole waist, over all its pieces. <!-- [feature] op:object.tailor_hold --> <!-- [feature] prop:OBJECT_OT_TailorHold.sliding -->
2. Transfer again.

Any other edge, such as a cuff or the top of a sock: select its edges in Edit Mode and
press **Hold**. The button is pressed in while the selected edges are held, and a
second press lets go. In Object Mode it lets go of all that is held of the active piece.

```{figure} ../images/snap_merge/tailor_hold.png
:alt: A skirt on a dress form with a violet band along its waist.
:width: 700px

A held waist is drawn as a violet band.
```

**Check** measures the top opening of each garment along the cloth, and looks how far
down the body becomes as wide. It counts no friction. A garment with a pin anywhere is taken as held.

A hold is a pin named **Hold** with [Follow Surface](constraints/pins.md#follow-surface) on the body, so it is in the **Pins** list
of the group too. A vertex that has a pin already keeps it.

```python
for edge in solver.check_start_pose()["slides"]:
    for run in edge["runs"]:
        solver.hold_edge(run["object"], run["vertices"])
for edge in solver.get_held_edges():
    print(edge["object"], edge["body"], len(edge["vertices"]))
solver.release_edge("Waistband")
```

## Sew First

Without it all seams snap shut within a frame or two while the cloth already falls, and
loose parts such as pocket flaps swing. **Sew First** sews for a while before anything
falls.

1. Press ![](../images/snap_merge/icons/sew_first.png){width=22px} **Sew First** above **Simulate**. It starts with one second; the field beside it holds the frames. <!-- [feature] op:object.tailor_sew_first --> <!-- [feature] prop:State.sew_first_frames -->
2. Transfer again.

During these frames the gaps shrink at an even pace and the cloth keeps still. Gravity, wind and force
fields come in when they are over. Their keyframes stay as they are.

Keep the figure still for as long. A red line names a body that moves earlier, and the frame:
start its motion later, or sew for fewer frames. Motion from a driver or an NLA strip is not seen.

Once the sewing is over, a red line such as "Open 7 mm at Sleeve L" names the widest seam that is
still open. A seam open by less than 5 mm of real cloth counts as
closed. Something holds an open seam apart: a body in between, or cloth that is too short there.

Parts that were joined into one mesh are sewn from the start, so nothing draws together there.

```python
solver.param.sew_first_frames = 24
for body in solver.check_start_pose()["moves_early"]:
    print(body["object"], body["frame"])
```

## Tack Two Pieces at a Spot

A tack holds two pieces of cloth together at one spot in the simulation, as a
done-up button holds the two fronts of a jacket. The hold is spread over a disc,
so it leaves no dent, and the pieces stay a set distance apart.

1. Press ![](../images/snap_merge/icons/tack.png){width=22px} **Tack** in the **Tailor** panel. It shows in Object Mode with two pieces or more. <!-- [feature] op:object.tailor_tack -->
2. Click where two layers lie on each other. The tack goes straight through the
   cloth there. **Esc** leaves.
3. Transfer again, or press **Update Params**.

**A tack holds pieces that already meet; if it has to pull them, change the cut.**
Pulled cloth bows out beside the tack.

| Setting | Effect |
| --- | --- |
| **Radius** | Radius of the disc, default 10 mm. The part beyond the edge of a piece is left out. <!-- [feature] prop:TackItem.radius --> |
| **Distance** | How far apart the pieces are held, default 4 mm, as by the shank of a button. <!-- [feature] prop:TackItem.distance --> |
| **Strength** | How hard it holds, over the whole disc, default 4. <!-- [feature] prop:TackItem.strength --> |
| ![](../images/snap_merge/icons/trash.png){width=22px} **Remove Tack** | The pieces are free there again. <!-- [feature] op:object.tailor_remove_tack --> |

A tack is a place on the pattern of each piece, **Place on A** and **Place on B** <!-- [feature] prop:TackItem.object_a --> <!-- [feature] prop:TackItem.object_b --> <!-- [feature] prop:State.tacks_index -->, so it holds when a piece gets a new
mesh. <!-- [feature] prop:TackItem.point_a --> <!-- [feature] prop:TackItem.point_b --> The
button itself is a trimming: fasten it at the same spot.

```python
solver.tack("Front L", (0.0, -0.17), "Front R")       # straight through to the second piece
for one in solver.get_tacks():
    print(one["name"], one["distance"])
solver.remove_tack("Tack 1")
```
