# 🎭 Scene

The solver receives a scene as **object groups**: type, material, objects.

- [Object Groups](object_groups.md): groups, assignment, **PDRD** rigid bodies.
- [Static Objects](static_objects.md): unsimulated, possibly moving, colliders.
- [Hair Curves](hair_curves.md): hair as strands.
- [Mesh Cleaning](mesh_cleaning.md): pre-**Transfer** checks.

:::{warning}
**No object may intersect itself or another object at the start.** The build
refuses a scene where:

- a face passes through another face, on any object;
- two elements start closer than their contact offsets allow;
- vertices start on the wrong side of an invisible wall or sphere.

Exceptions: **Static** colliders may overlap themselves and each other. Pinned
vertices skip the wall and sphere check.

To fix overlaps, use **Mesh Repair**.
[Intersection Correction](mesh_cleaning.md#intersection-correction) moves
**Solid** and **PDRD** objects.
[Resolve All Intersections](mesh_cleaning.md#resolve-all-intersections) also
reshapes **Shell** cloth.

To let geometry pass through, use the
[Allow Intersections](../params/material.md#allow-intersections) box (three
settings on **Sand**, else five). They drop contact for whole objects, except
[Allow Existing Intersections](../params/material.md#allow-existing-intersections)
and **Allow Rest Proximity**, which drop only pairs overlapping or close at the start. Set them on the moving
object's group. A **Static** collider left in its rest pose ignores its own
group's boxes.
:::

(accepted-geometry)=

:::{note}
**Accepted geometry.** Meshes may contain triangles, quads, and n-gons.
**Transfer** triangulates them as the viewport does. It refuses too-thin
triangles with a dialog, offering
[**Triangulate Faces**](mesh_cleaning.md#triangulate-faces) when that can fix
all.

By group type:

- **Solid**: tetrahedralized internally, with a
  [tetrahedralizer chosen per object](../params/material.md#tetrahedralizer-per-object).
  [fTetWild](https://github.com/wildmeshing/fTetWild), the tolerant default,
  does not strictly need a closed manifold. It handles small cracks and
  near-duplicate vertices. [TetGen](https://www.wias-berlin.de/software/tetgen/)
  preserves the input surface exactly but requires a clean, closed, manifold
  mesh.
- **PDRD**: an exactly rigid body driven by its surface mesh, not
  tetrahedralized. The surface must be closed and consistently wound, facing
  either way, at any size.
- **Rod**: a mesh (edges become rod elements), a Blender curve, or a Hair Curves
  object. See [Group Types](object_groups.md#group-types) and
  [Hair Curves](hair_curves.md).
- **Sand**: only a particle mesh made with **Convert To Solid Particle Mesh**.
  Any other mesh is refused when it is added. A group given the Sand type
  after its meshes were added keeps them: each vertex is then a separate grain,
  so faces come apart. Transfer, Run and the group's material box say so.
- **Static**: any mesh that passes
  [the Transfer checks](mesh_cleaning.md#which-errors-transfer-also-refuses).
  These refuse points that belong to no face.
:::

```{toctree}
:maxdepth: 1
:hidden:

object_groups
static_objects
hair_curves
mesh_cleaning
```
