// File: aabb.kernel.cpp
// Code: GitHub Copilot
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#pragma once

// A NEUTRAL KERNEL SOURCE. This file is plain C++ and belongs to no backend: no
// preprocessor conditional, no macro of its own, and no spelling that only nvcc
// or only the Metal shader compiler accepts. ppf-cts-compute/seam/kernelgen.py renders it
// into the three forms the three compilers read. The two facts a backend cannot
// infer are written as C++ attributes: `[[seam::device_fn]]` is the execution
// space, and `[[seam::thread]]` is the address space of a reference parameter,
// which MSL requires on every reference and pointer type.
//
// No include of its own. `AABB` and `Vec3f` arrive from whatever declares them
// for the backend that is compiling, which is data.hpp under nvcc and on the
// host and the shader prologue's aliases under MSL.
//
// Every bound here is a POSITION, and the margin is added to the coordinate
// directly. `aabb_min` and `aabb_max` are templates, so one definition orders
// whichever scalar a box carries.

template <class T>
[[seam::device_fn]] inline T aabb_min(T a, T b) {
    return a < b ? a : b;
}

template <class T>
[[seam::device_fn]] inline T aabb_max(T a, T b) {
    return a > b ? a : b;
}

[[seam::device_fn]] inline AABB aabb_make_edge(
    const Vec3f &x0, const Vec3f &x1,
    float margin_float) {
    AABB result;
    for (unsigned dimension = 0; dimension < 3; ++dimension) {
        result.min[dimension] =
            aabb_min(x0[dimension], x1[dimension]);
        result.max[dimension] =
            aabb_max(x0[dimension], x1[dimension]);
    }
    result.active = true;
    if (margin_float != 0.0f) {
        const float margin(margin_float);
        for (unsigned dimension = 0; dimension < 3; ++dimension) {
            result.min[dimension] -= margin;
            result.max[dimension] += margin;
        }
    }
    return result;
}

[[seam::device_fn]] inline AABB aabb_make_point(
    const Vec3f &x, float margin_float) {
    const float margin(margin_float);
    AABB result;
    for (unsigned dimension = 0; dimension < 3; ++dimension) {
        result.min[dimension] = x[dimension] - margin;
        result.max[dimension] = x[dimension] + margin;
    }
    result.active = true;
    return result;
}

[[seam::device_fn]] inline AABB aabb_make_swept_triangle(
    const Vec3f &x00, const Vec3f &x01,
    const Vec3f &x02, const Vec3f &x10,
    const Vec3f &x11, const Vec3f &x12,
    float extrapolate, float margin_float) {
    const float scale(extrapolate);
    const float margin(margin_float);
    AABB result;
    for (unsigned dimension = 0; dimension < 3; ++dimension) {
        const float z10 =
            x00[dimension] + scale * (x10[dimension] - x00[dimension]);
        const float z11 =
            x01[dimension] + scale * (x11[dimension] - x01[dimension]);
        const float z12 =
            x02[dimension] + scale * (x12[dimension] - x02[dimension]);
        const float minimum0 =
            aabb_min(x00[dimension],
                         aabb_min(x01[dimension], x02[dimension]));
        const float maximum0 =
            aabb_max(x00[dimension],
                         aabb_max(x01[dimension], x02[dimension]));
        const float minimum1 =
            aabb_min(z10, aabb_min(z11, z12));
        const float maximum1 =
            aabb_max(z10, aabb_max(z11, z12));
        result.min[dimension] = aabb_min(minimum0, minimum1) - margin;
        result.max[dimension] = aabb_max(maximum0, maximum1) + margin;
    }
    result.active = true;
    return result;
}

[[seam::device_fn]] inline AABB aabb_make_swept_edge(
    const Vec3f &x00, const Vec3f &x01,
    const Vec3f &x10, const Vec3f &x11,
    float extrapolate, float margin_float) {
    const float scale(extrapolate);
    const float margin(margin_float);
    AABB result;
    for (unsigned dimension = 0; dimension < 3; ++dimension) {
        const float z10 =
            x00[dimension] + scale * (x10[dimension] - x00[dimension]);
        const float z11 =
            x01[dimension] + scale * (x11[dimension] - x01[dimension]);
        result.min[dimension] =
            aabb_min(aabb_min(x00[dimension], x01[dimension]),
                         aabb_min(z10, z11)) -
            margin;
        result.max[dimension] =
            aabb_max(aabb_max(x00[dimension], x01[dimension]),
                         aabb_max(z10, z11)) +
            margin;
    }
    result.active = true;
    return result;
}

[[seam::device_fn]] inline AABB aabb_make_swept_point(
    const Vec3f &x0, const Vec3f &x1,
    float extrapolate, float margin_float) {
    const float scale(extrapolate);
    const float margin(margin_float);
    AABB result;
    for (unsigned dimension = 0; dimension < 3; ++dimension) {
        const float z1 =
            x0[dimension] + scale * (x1[dimension] - x0[dimension]);
        result.min[dimension] = aabb_min(x0[dimension], z1) - margin;
        result.max[dimension] = aabb_max(x0[dimension], z1) + margin;
    }
    result.active = true;
    return result;
}

[[seam::device_fn]] inline bool aabb_overlap(
    const AABB &a, const AABB &b) {
    if (!a.active || !b.active) {
        return false;
    }
    return (a.min[0] <= b.max[0] && a.max[0] >= b.min[0]) &&
           (a.min[1] <= b.max[1] && a.max[1] >= b.min[1]) &&
           (a.min[2] <= b.max[2] && a.max[2] >= b.min[2]);
}

// A tree node's box takes a new value and its links stay.
//
// A BOX THAT TAKES NO PART IS INVERTED, lower above upper: it overlaps nothing
// and it adds nothing to a union, so neither the walk nor the merge tests a flag.
[[seam::device_fn]] inline void tree_node_clear(TreeNode &node) {
    for (unsigned d = 0; d < 3; ++d) {
        node.lower[d] = 1.0e8f;
        node.upper[d] = -1.0e8f;
    }
}

[[seam::device_fn]] inline void tree_node_grow(TreeNode &node, const TreeNode &other) {
    for (unsigned d = 0; d < 3; ++d) {
        node.lower[d] = aabb_min(node.lower[d], other.lower[d]);
        node.upper[d] = aabb_max(node.upper[d], other.upper[d]);
    }
}

[[seam::device_fn]] inline void tree_node_store(TreeNode *tree, unsigned at,
                                                const AABB &box) {
    TreeNode node = tree[at];
    for (unsigned d = 0; d < 3; ++d) {
        node.lower[d] = box.min[d];
        node.upper[d] = box.max[d];
    }
    tree[at] = node;
}

[[seam::device_fn]] inline AABB tree_node_box(const TreeNode &node) {
    AABB box;
    for (unsigned d = 0; d < 3; ++d) {
        box.min[d] = node.lower[d];
        box.max[d] = node.upper[d];
    }
    box.active = true;
    return box;
}

// THE BROAD-PHASE INFLATION, and moving it here CLOSES A FORK rather than
// merely converting a launcher. It composes a candidate-set decision from two
// authored lengths: the box must reach at least as far as the narrow phase can,
// and the backends must agree or one of them generates a different candidate
// set from the same scene. It was spelled in the CPU shim and again in the CUDA
// orchestrator's three leaf launchers, which is two statements of one rule.
[[seam::device_fn]] inline float aabb_leaf_margin(float ghat,
                                                      float offset) {
    return 0.5f * ghat + offset;
}

// THE FINAL GATE'S FACE LEAF MARGIN. The gate asks whether an edge crosses a
// triangle, a question with no reach in it: an edge and a triangle that cross
// share a point, so their boxes, which are exact minima and maxima of the
// stored coordinates, overlap with no margin at all. The contact margin would
// only add faces that lie near the edge and cannot be crossed by it.
//
// What is kept, 2^-20 of the largest coordinate (8 units in the last place or
// more), is for the ROUNDED predicate: it may call a pair that grazes within
// rounding crossed, and such a pair is still visited. The edge's query box
// carries its own share, for an edge that reaches farther than the face.
[[seam::device_fn]] inline float aabb_gate_margin(
    const Vec3f &a, const Vec3f &b, const Vec3f &c) {
    float reach = 0.0f;
    for (unsigned dimension = 0; dimension < 3; ++dimension) {
        reach = aabb_max(reach, aabb_max(a[dimension], -a[dimension]));
        reach = aabb_max(reach, aabb_max(b[dimension], -b[dimension]));
        reach = aabb_max(reach, aabb_max(c[dimension], -c[dimension]));
    }
    return 9.5367431640625e-7f * reach;
}

// ONE LEAF'S BOX, per primitive arity. Each reads the leaf's primitive out of
// the tree's own node array and inflates the swept box by that primitive's
// material margin.
//
// THE NODE ENTRY IS BIASED BY ONE and that is what keeps `nodes` a BASE POINTER
// rather than a `[[seam::indices]]` list: a slot list is read and checked
// against the bound as it stands, and `nodes[2 * leaf]` is the primitive index
// plus one, so the check would test the biased number. The three arrays it then
// addresses are base pointers for the same reason. The hand-written launcher
// checked none of them either, so this conversion neither adds nor loses a
// bound; what it removes is a mirror pair.
//
// A LEAF IS WRITTEN WHERE THE WALK READS IT, at `place[leaf]`, its position in
// the preorder tree. The box goes in; the links the build wrote stay.
[[seam::entry(leaf)]]
[[seam::device_fn]] inline void aabb_leaf_face(
    const Vec3f *x0, const Vec3f *x1,
    float extrapolate, const Vec3u *face,
    const FaceProp *prop,
    const FaceParam *params,
    const unsigned *nodes, const unsigned *place, TreeNode *aabb,
    unsigned gate, unsigned leaf) {
    const unsigned primitive = nodes[2 * leaf] - 1u;
    const Vec3u f = face[primitive];
    // EVERY ELEMENT IS COPIED INTO THREAD SPACE BEFORE IT IS PASSED, and that
    // is a Metal requirement rather than a style: an array reached through a
    // `[[seam::device]]` base pointer yields a DEVICE-space lvalue, and MSL
    // cannot bind one to the thread-space reference the box builders above
    // take. The copy is what the generator already emits for a
    // `[[seam::gather]]` parameter, so it costs nothing, and these stay base
    // pointers for the reasons stated above: `nodes` is biased by one and
    // `params[prop[i].param_index]` is a two-level indirection.
    const Vec3f x0_a = x0[f[0]];
    const Vec3f x0_b = x0[f[1]];
    const Vec3f x0_c = x0[f[2]];
    const Vec3f x1_a = x1[f[0]];
    const Vec3f x1_b = x1[f[1]];
    const Vec3f x1_c = x1[f[2]];
    float margin = 0.0f;
    if (gate != 0u) {
        margin = aabb_gate_margin(x1_a, x1_b, x1_c);
    } else {
        const FaceParam p = params[prop[primitive].param_index];
        margin = aabb_leaf_margin(p.ghat, p.offset);
    }
    const AABB box = aabb_make_swept_triangle(x0_a, x0_b, x0_c, x1_a, x1_b,
                                              x1_c, extrapolate, margin);
    tree_node_store(aabb, place[leaf], box);
}

[[seam::entry(leaf)]]
[[seam::device_fn]] inline void aabb_leaf_edge(
    const Vec3f *x0, const Vec3f *x1,
    float extrapolate, const Vec2u *edge,
    const EdgeProp *prop,
    const EdgeParam *params,
    const unsigned *nodes, const unsigned *place, TreeNode *aabb,
    unsigned leaf) {
    const unsigned primitive = nodes[2 * leaf] - 1u;
    const Vec2u e = edge[primitive];
    const EdgeParam p = params[prop[primitive].param_index];
    // Thread-space copies, for the reason `aabb_leaf_face` above states.
    const Vec3f x0_a = x0[e[0]];
    const Vec3f x0_b = x0[e[1]];
    const Vec3f x1_a = x1[e[0]];
    const Vec3f x1_b = x1[e[1]];
    const AABB box = aabb_make_swept_edge(x0_a, x0_b, x1_a, x1_b, extrapolate,
                                          aabb_leaf_margin(p.ghat, p.offset));
    tree_node_store(aabb, place[leaf], box);
}

[[seam::entry(leaf)]]
[[seam::device_fn]] inline void aabb_leaf_vertex(
    const Vec3f *x0, const Vec3f *x1,
    float extrapolate, const VertexProp *prop,
    const VertexParam *params,
    const unsigned *nodes, const unsigned *place, TreeNode *aabb,
    unsigned leaf) {
    const unsigned primitive = nodes[2 * leaf] - 1u;
    const VertexParam p = params[prop[primitive].param_index];
    // Thread-space copies, for the reason `aabb_leaf_face` above states.
    const Vec3f x0_i = x0[primitive];
    const Vec3f x1_i = x1[primitive];
    const AABB box = aabb_make_swept_point(x0_i, x1_i, extrapolate,
                                           aabb_leaf_margin(p.ghat, p.offset));
    tree_node_store(aabb, place[leaf], box);
}

// A LEAF THE COLLISION WINDOW SWITCHES OFF has its box inverted, so no query
// reaches it and its parents do not cover it. A leaf the window leaves on is
// untouched.
[[seam::entry(leaf)]]
[[seam::device_fn]] inline void aabb_leaf_active(
    const unsigned *active,
    const unsigned *nodes, const unsigned *place, TreeNode *aabb,
    unsigned leaf) {
    if (active[nodes[2 * leaf] - 1u] == 0u) {
        const unsigned at = place[leaf];
        TreeNode node = aabb[at];
        tree_node_clear(node);
        aabb[at] = node;
    }
}

// THE ASSEMBLY QUERY BOXES, and they come in PAIRS because the mask is a
// per-DISPATCH configuration rather than a per-element fact.
//
// A scene that authored no collision window has no mask at all, and testing
// `active != nullptr` per element would be one way for a body to find that out.
// That test is a configuration the DRIVER already knows: a dispatch decision
// belongs to the driver rather than to a kernel body, and a record field is a
// handle with no spelling for absent, so the answer is two entry points over
// one body and the driver picks. The masked form is a thin wrapper, so the box
// itself is stated once.
//
// The bodies below take `prop` and `params` as BASE POINTERS, because
// `params[prop[i].param_index]` is a two-level indirection: a record carries one
// index list and it is spent on neither of them.
[[seam::entry(element, out)]]
// UNDER RESTITUTION (`sweep`) the box covers the vertex from the step's start
// pose to the iterate: a restitution contact keeps pushing while it leaves the
// band (its secant over the step), so a pair that was in the band at the start
// is assembled even after its sides have moved apart.
[[seam::device_fn]] inline AABB aabb_point_contact_query(
    const Vec3f *x, const Vec3f *x0, unsigned sweep,
    const VertexProp *prop,
    const VertexParam *params, unsigned element) {
    const VertexParam p = params[prop[element].param_index];
    // A thread-space copy, for the reason `aabb_leaf_face` above states.
    const Vec3f x_i = x[element];
    const float margin = aabb_leaf_margin(p.ghat, p.offset);
    if (sweep != 0u) {
        const Vec3f x0_i = x0[element];
        return aabb_make_swept_point(x0_i, x_i, 1.0f, margin);
    }
    return aabb_make_point(x_i, margin);
}

[[seam::entry(element, out)]]
[[seam::device_fn]] inline AABB aabb_point_contact_query_masked(
    const Vec3f *x, const Vec3f *x0, unsigned sweep,
    const VertexProp *prop,
    const VertexParam *params,
    const unsigned *active, unsigned element) {
    AABB box = aabb_point_contact_query(x, x0, sweep, prop, params, element);
    if (active[element] == 0u) {
        box.active = false;
    }
    return box;
}

[[seam::entry(element, out)]]
[[seam::device_fn]] inline AABB aabb_edge_contact_query(
    const Vec3f *x, const Vec3f *x0, unsigned sweep, const Vec2u *edge,
    const EdgeProp *prop,
    const EdgeParam *params, unsigned element) {
    const Vec2u e = edge[element];
    const EdgeParam p = params[prop[element].param_index];
    // Thread-space copies, for the reason `aabb_leaf_face` above states.
    const Vec3f x_a = x[e[0]];
    const Vec3f x_b = x[e[1]];
    const float margin = aabb_leaf_margin(p.ghat, p.offset);
    if (sweep != 0u) {
        const Vec3f x0_a = x0[e[0]];
        const Vec3f x0_b = x0[e[1]];
        return aabb_make_swept_edge(x0_a, x0_b, x_a, x_b, 1.0f, margin);
    }
    return aabb_make_edge(x_a, x_b, margin);
}

[[seam::entry(element, out)]]
[[seam::device_fn]] inline AABB aabb_edge_contact_query_masked(
    const Vec3f *x, const Vec3f *x0, unsigned sweep, const Vec2u *edge,
    const EdgeProp *prop,
    const EdgeParam *params,
    const unsigned *active, unsigned element) {
    AABB box = aabb_edge_contact_query(x, x0, sweep, edge, prop, params, element);
    if (active[element] == 0u) {
        box.active = false;
    }
    return box;
}

// THE INTERSECTION SCAN'S QUERY BOXES, in the same masked and unmasked pair the
// assembly query boxes above come in: the mask is a per-DISPATCH configuration,
// so the driver picks the entry and no body carries a null test.
//
// A SCAN box carries the rounding allowance alone for an edge
// (`aabb_gate_margin`), and a grain's own contact offset for a point: it is
// the box the final penetration gate walks.
//
// THE LINE SEARCH'S SWEPT BOXES ARE NOT HERE, by design. Each of its six sweeps
// builds the query box INSIDE the kernel that traverses with it, from the
// primitive's own two poses and its own contact margin. A pre-pass writing an
// array of them would only serve a broad phase that materializes candidate
// pairs, and this traversal materializes none.
[[seam::entry(element, out)]]
[[seam::device_fn]] inline AABB aabb_edge_scan_query(
    const Vec3f *vert, const Vec2u *edge,
    unsigned element) {
    const Vec2u e = edge[element];
    // Thread-space copies, for the reason `aabb_leaf_face` above states.
    const Vec3f vert_a = vert[e[0]];
    const Vec3f vert_b = vert[e[1]];
    return aabb_make_edge(vert_a, vert_b,
                          aabb_gate_margin(vert_a, vert_b, vert_b));
}

[[seam::entry(element, out)]]
[[seam::device_fn]] inline AABB aabb_edge_scan_query_masked(
    const Vec3f *vert, const Vec2u *edge,
    const unsigned *active, unsigned element) {
    AABB box = aabb_edge_scan_query(vert, edge, element);
    if (active[element] == 0u) {
        box.active = false;
    }
    return box;
}

[[seam::entry(element, out)]]
[[seam::device_fn]] inline AABB aabb_vertex_scan_query(
    const Vec3f *vert,
    const VertexProp *prop,
    const VertexParam *params, unsigned element) {
    // A thread-space copy, for the reason `aabb_leaf_face` above states.
    const Vec3f vert_i = vert[element];
    return aabb_make_point(vert_i,
                               params[prop[element].param_index].offset);
}

[[seam::entry(element, out)]]
[[seam::device_fn]] inline AABB aabb_vertex_scan_query_masked(
    const Vec3f *vert,
    const VertexProp *prop,
    const VertexParam *params,
    const unsigned *active, unsigned element) {
    AABB box = aabb_vertex_scan_query(vert, prop, params, element);
    if (active[element] == 0u) {
        box.active = false;
    }
    return box;
}

// ONE LEVEL OF THE BOTTOM-UP MERGE: a node's box is the union of its children's,
// which the chain of `next` links names whatever their number.
//
// THE RACE DISCIPLINE lives in the kernel table's `Scatter`, and this row is
// `Disjoint`: a level's nodes are distinct, their children sit strictly deeper,
// and each child has one parent, so no two threads write one node.
[[seam::device_fn]] inline TreeNode aabb_merged(const TreeNode *aabb, unsigned at) {
    TreeNode node = aabb[at];
    tree_node_clear(node);
    unsigned child = node.child;
    while (child != node.next) {
        const TreeNode part = aabb[child];
        tree_node_grow(node, part);
        child = part.next;
    }
    return node;
}

// TWO DEPTHS PER DISPATCH when `fused` is set: a thread of depth `d` first
// forms each interior child from the grandchildren (depth `d + 2`, merged by an
// earlier dispatch), writes it, and then merges the children into its own node.
// The boxes are unions, so they are the per-level passes' boxes exactly.
//
[[seam::entry(element)]]
[[seam::device_fn]] inline void aabb_merge_level(
    const unsigned *level, TreeNode *aabb,
    unsigned fused,
    unsigned element) {
    const unsigned at = level[element];
    if (fused != 0u) {
        const TreeNode own = aabb[at];
        unsigned child = own.child;
        while (child != own.next) {
            const TreeNode part = aabb[child];
            if (part.child < TREE_LEAF) {
                const TreeNode merged = aabb_merged(aabb, child);
                aabb[child] = merged;
            }
            child = part.next;
        }
    }
    const TreeNode node = aabb_merged(aabb, at);
    aabb[at] = node;
}
