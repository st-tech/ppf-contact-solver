// File: entrypoints/shim_contact.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The CPU backend's CONTACT shim helpers: the layout queries, the intersection
// allowance rule, the dynamic matrix's zero rule and the ACCD sweeps, each a
// single-element call Rust makes into a shared body.
//
// Same contract as kernel_shim.cpp, and it is the whole point of this file: a
// loop, a gather and a scatter, with no arithmetic of its own. Every value
// below comes from a neutral kernel body or a shared header that nvcc and the
// Metal shader compiler compile from the same bytes. A float expression written
// here would be a second implementation of a numerical kernel, which is a fork
// and not a port.
//
// Nothing here is under the kernel-body rule that a `.kernel.cpp` may name no
// backend and take no branch: this file is a backend's launcher.

// data.hpp first, as in kernel_shim.cpp: it brings the shared scalar and vector
// types (`float`, `Vec3f`), the linalg pack, `AABB`, `IntersectionRecord` and
// the property and parameter structs, and it is the one header that reaches the
// backend seam.
#include "../src/kernels/data.hpp"

// The shared narrow-phase headers. These are NOT kernel bodies: they carry
// their own `SM_*` seam and compile unchanged as host C++. They are included
// from
// `src/kernels` directly, not from the rendered root, because the renderer has
// nothing to do to them.
// `accd.hpp` loops its fixed-size matrices with `int k` against an `unsigned`
// template parameter, in twelve places. That is a property of a header written
// for nvcc, which does not warn on it, and it produces about a hundred lines of
// `-Wsign-compare` here that would drown a real warning from this file. The
// suppression is scoped to the include rather than passed as a build flag for
// exactly that reason: a sign comparison written IN this shim must still be
// reported.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "../src/kernels/contact/accd.hpp"
#pragma GCC diagnostic pop

#include "../src/kernels/contact/intersect_policy.hpp"

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// The diagnostic channel.
//
// `aabb_traversal.kernel.cpp` records four invariants through `DIAG_ASSERT4`,
// and every one of them is guarantee-class: a node index past the end, a leaf
// with no primitive, or a traversal stack that ran out of room. The last is the
// one that must never pass quietly, because the body's response is to `break`
// out of the walk, which SILENTLY TRUNCATES the traversal and drops whatever
// candidate pairs the abandoned subtrees held. A dropped candidate pair is a
// missed contact, and a missed contact is a penetration.
//
// So the CPU backend gives the macro a real channel rather than the `((void)0)`
// stub a pure host oracle uses. Each traversal chunk carries its own record,
// which Rust merges first-writer-wins in ascending chunk order, so the report
// does not depend on the thread count. The record and the macros live in
// `src/kernels/seam/seam_host.h`, which this file reaches through `data.hpp`:
// more than one shim expands them, Rust mirrors the record's layout, and a
// NEUTRAL kernel body reaching the same names is what lets a body with an
// invariant to report become a generated entry point.
// ---------------------------------------------------------------------------

// The rendered neutral bodies. They come after `data.hpp` above, because the
// traversal body expands the macro it brings.
#include "contact/aabb.kernel.cpp"
#include "contact/aabb_traversal.kernel.cpp"

// ---------------------------------------------------------------------------
// Layout agreement.
//
// `AABB` is device-only and is not part of the Rust wire ABI, so Rust mirrors
// it by hand. A mirror that drifts is a silent wrong answer rather than a link
// error, so the size and the offsets are published for a Rust test to compare
// against rather than left to inspection.
// ---------------------------------------------------------------------------

extern "C" {

uint32_t aabb_sizeof_abi(void) { return (uint32_t)sizeof(AABB); }
uint32_t aabb_offset_min_abi(void) { return (uint32_t)offsetof(AABB, min); }
uint32_t aabb_offset_max_abi(void) { return (uint32_t)offsetof(AABB, max); }
uint32_t aabb_offset_active_abi(void) {
    return (uint32_t)offsetof(AABB, active);
}
uint32_t tree_node_sizeof_abi(void) { return (uint32_t)sizeof(TreeNode); }
uint32_t tree_node_offset_child_abi(void) {
    return (uint32_t)offsetof(TreeNode, child);
}
uint32_t tree_node_offset_upper_abi(void) {
    return (uint32_t)offsetof(TreeNode, upper);
}
uint32_t tree_node_offset_next_abi(void) {
    return (uint32_t)offsetof(TreeNode, next);
}
uint32_t intersection_record_sizeof_abi(void) {
    return (uint32_t)sizeof(IntersectionRecord);
}
uint32_t diag_sizeof_abi(void) { return (uint32_t)sizeof(ChunkDiag); }
uint32_t max_intersection_records_abi(void) {
    return (uint32_t)MAX_INTERSECTION_RECORDS;
}

} // extern "C"

// ---------------------------------------------------------------------------
// The intersection gate.
//
// `check_intersection` is one half of what makes this solver penetration-free
// (the ACCD-filtered line search is the other), so the allowance rule below is
// the shared one and is not re-derived here.
// ---------------------------------------------------------------------------

extern "C" {

// The allowance rule, as `isect::intersection_tolerated` defines it. Given
// its own entry point so a Rust test can compare against the shared body rather
// than against a second statement of the rule.
int intersection_tolerated_abi(uint32_t a_object_index,
                                   uint32_t a_group_index,
                                   unsigned char a_intersect_policy,
                                   uint32_t b_object_index,
                                   uint32_t b_group_index,
                                   unsigned char b_intersect_policy,
                                   int a_pin_allows, int b_pin_allows) {
    return isect::intersection_tolerated(
               a_object_index, a_group_index, a_intersect_policy,
               b_object_index, b_group_index, b_intersect_policy,
               a_pin_allows != 0, b_pin_allows != 0)
               ? 1
               : 0;
}

uint32_t no_object_index_abi(void) { return (uint32_t)NO_OBJECT_INDEX; }

} // extern "C"

// ---------------------------------------------------------------------------
// The DYNAMIC CSR matrix, which is CONTACT's matrix.
//
// Elastic and bending assemble into the FIXED matrix, whose pattern is known at
// build time. Contact cannot: which pairs touch is discovered per step, so its
// rows grow and shrink and the pattern is carried forward. That is why the
// dynamic matrix lives beside the contact entry points rather than beside the
// elastic ones.
//
// `kernel_shim.cpp` already exposes the four row primitives (sort, bisect,
// merge, compaction). This adds the compaction's zero rule.
// ---------------------------------------------------------------------------

#include "csrmat/dynamic_csr.kernel.cpp"

extern "C" {

// True when a block is zero by the rule the compaction applies, which is
// Eigen's dummy precision and NOT exact equality. Exposed so a caller can ask
// the same question the compaction will, rather than restate the threshold.
int block_is_zero_abi(const float *value) {
    return dynamic_csr_block_is_zero(
               reinterpret_cast<const Mat3x3f *>(value), 0)
               ? 1
               : 0;
}

} // extern "C"

// ---------------------------------------------------------------------------
// ACCD: the conservative advance the line search filters every step with.
//
// This is the OTHER half of the penetration guarantee, beside
// `check_intersection` above. The barrier does not provide it: the cubic
// barrier is finite at the surface, so what actually stops a crossing is that
// the line search never takes a step past the time of impact this returns.
//
// Every one of the four entry points is `accd.hpp`, unmodified and shared. This
// file adds the gather (which primitive indices, out of which two position
// arrays) and hands back the two `OverlapInfo` fields as plain floats.
//
// TWO PROPERTIES OF THAT HEADER A CALLER MUST NOT UNDO, restated where a caller
// will read them:
//
//   * A returned time of exactly ZERO means the pair began the step already
//     inside the contact offset, and `overlap` was written. That is not "no
//     advance this step, carry on": the conservative advance cannot resolve a
//     start state that is already overlapping, and the run must end naming the
//     pair.
//   * `ccd_helper` works in a RESCALED frame, normalized by each pair's own
//     largest coordinate, which is why the entry points multiply `offset`,
//     `ccd_eps` and `park_floor(ghat)` by `scale` before passing them down. A
//     length handed in unrescaled is a size-dependent bug: its world value
//     would be `literal * max_entry / 0.99`, so it would behave differently on
//     a domino and against a six-metre ground triangle. Nothing here introduces
//     a length of its own, and nothing here may.
// ---------------------------------------------------------------------------

extern "C" {

// `accd::OverlapInfo` as two plain floats, so Rust need not mirror a C++ struct
// for a two-field out-parameter.
struct Overlap {
    float d2;
    float offset;
    // `accd::OverlapInfo::flagged`. `overlap_sizeof_abi` below is what catches
    // a half-applied change to this record.
    uint32_t flagged;
};

uint32_t overlap_sizeof_abi(void) {
    return (uint32_t)sizeof(Overlap);
}

// The parking floor, exposed so a Rust test can check that it is the shared
// one. It is a CONDITIONING parameter and not a safety one: `park > offset`
// holds for any positive floor and the entry check gives `clearance > 0`, so
// non-penetration does not depend on its magnitude. It reads a world `ghat` and
// returns a world length; the entry points rescale it.
float park_floor_abi(float ghat) { return accd::park_floor(ghat); }

// The ANALYTIC parking rule, exposed for the same reason and checked the same
// way. Unlike the mesh floor above these two are a SAFETY property rather than
// a conditioning one: they are what keeps a swept vertex off the surface, so a
// zero clearance never reaches the `mass / gap^2` the collider assembly forms.
// A Rust test asserts the three properties the sweeps rely on, which no call
// site can state for itself.
float park_gap_analytic_abi(float clearance0, float ghat, float eps) {
    return accd::park_gap_analytic(clearance0, ghat, eps);
}

float park_crossing_analytic_abi(float clearance0, float clearance1,
                                     float park) {
    return accd::park_crossing_analytic(clearance0, clearance1, park);
}

float point_triangle_ccd_abi(const Vec3f *x0, const Vec3f *x1,
                                 uint32_t point, uint32_t t0, uint32_t t1,
                                 uint32_t t2, float offset, float ghat,
                                 const ParamSet *param,
                                 Overlap *overlap) {
    accd::OverlapInfo info{0.0f, 0.0f, 0u};
    const float toi = accd::point_triangle_ccd(
        x0[point], x1[point], x0[t0], x0[t1], x0[t2], x1[t0], x1[t1], x1[t2],
        offset, ghat, param->line_search_max_t, param->line_search_max_t, param->ccd_eps, &info);
    overlap->d2 = info.d2;
    overlap->offset = info.offset;
    overlap->flagged = info.flagged;
    return toi;
}

float point_edge_ccd_abi(const Vec3f *x0, const Vec3f *x1, uint32_t point,
                             uint32_t e0, uint32_t e1, float offset, float ghat,
                             const ParamSet *param, Overlap *overlap) {
    accd::OverlapInfo info{0.0f, 0.0f, 0u};
    const float toi =
        accd::point_edge_ccd(x0[point], x1[point], x0[e0], x0[e1], x1[e0],
                             x1[e1], offset, ghat, param->line_search_max_t, param->line_search_max_t, param->ccd_eps, &info);
    overlap->d2 = info.d2;
    overlap->offset = info.offset;
    overlap->flagged = info.flagged;
    return toi;
}

// THE ARGUMENT ORDER IS (a's start, a's end, b's start, b's end), which is NOT
// the order the other three sweeps take and is the one this entry point had
// wrong. `accd::point_point_ccd` reads its four positions as two TRAJECTORIES,
// one per point, while `point_triangle_ccd` and `edge_edge_ccd` take every
// start before every end. Passing the start-major order here builds a frame out
// of one vertex at two times, whose start separation is that vertex's own step:
// smaller than any contact offset, so every pair is reported as beginning
// already inside its offset and every contact scene stops at its first step.
float point_point_ccd_abi(const Vec3f *x0, const Vec3f *x1, uint32_t a,
                              uint32_t b, float offset, float ghat,
                              const ParamSet *param, Overlap *overlap) {
    accd::OverlapInfo info{0.0f, 0.0f, 0u};
    const float toi = accd::point_point_ccd(x0[a], x1[a], x0[b], x1[b], offset,
                                            ghat, param->line_search_max_t, param->line_search_max_t, param->ccd_eps, &info);
    overlap->d2 = info.d2;
    overlap->offset = info.offset;
    overlap->flagged = info.flagged;
    return toi;
}

float edge_edge_ccd_abi(const Vec3f *x0, const Vec3f *x1, uint32_t a0,
                            uint32_t a1, uint32_t b0, uint32_t b1, float offset,
                            float ghat, const ParamSet *param,
                            Overlap *overlap) {
    accd::OverlapInfo info{0.0f, 0.0f, 0u};
    const float toi =
        accd::edge_edge_ccd(x0[a0], x0[a1], x0[b0], x0[b1], x1[a0], x1[a1],
                            x1[b0], x1[b1], offset, ghat, param->line_search_max_t, param->line_search_max_t, param->ccd_eps, &info);
    overlap->d2 = info.d2;
    overlap->offset = info.offset;
    overlap->flagged = info.flagged;
    return toi;
}

// THE THREE COLLISION-MESH SWEEPS. The static side is a rest-pose pool with one
// pose, so the same position is passed as both its start and its end and the
// swept frame carries the motion of the dynamic side alone. They sit in this
// file rather than in a collider shim of their own because `accd.hpp` declares
// its four entry points without `inline`, so a second translation unit
// including it would be a duplicate symbol at link.

// A moving dynamic vertex against a collider triangle.
float collision_point_triangle_ccd_abi(const Vec3f *x0, const Vec3f *x1,
                                           uint32_t point,
                                           const Vec3f *statics, uint32_t t0,
                                           uint32_t t1, uint32_t t2,
                                           float offset, float ghat,
                                           const ParamSet *param,
                                           Overlap *overlap) {
    accd::OverlapInfo info{0.0f, 0.0f, 0u};
    const float toi = accd::point_triangle_ccd(
        x0[point], x1[point], statics[t0], statics[t1], statics[t2],
        statics[t0], statics[t1], statics[t2], offset, ghat, param->line_search_max_t, param->line_search_max_t, param->ccd_eps, &info);
    overlap->d2 = info.d2;
    overlap->offset = info.offset;
    overlap->flagged = info.flagged;
    return toi;
}

// A collider vertex against a moving dynamic triangle.
float collision_point_triangle_ccd_static_point_abi(
    const Vec3f *statics, uint32_t point, const Vec3f *x0, const Vec3f *x1,
    uint32_t t0, uint32_t t1, uint32_t t2, float offset, float ghat,
    const ParamSet *param, Overlap *overlap) {
    accd::OverlapInfo info{0.0f, 0.0f, 0u};
    const float toi = accd::point_triangle_ccd(
        statics[point], statics[point], x0[t0], x0[t1], x0[t2], x1[t0], x1[t1],
        x1[t2], offset, ghat, param->line_search_max_t, param->line_search_max_t, param->ccd_eps, &info);
    overlap->d2 = info.d2;
    overlap->offset = info.offset;
    overlap->flagged = info.flagged;
    return toi;
}

// A moving dynamic edge against a collider edge.
float collision_edge_edge_ccd_abi(const Vec3f *x0, const Vec3f *x1,
                                      uint32_t a0, uint32_t a1,
                                      const Vec3f *statics, uint32_t b0,
                                      uint32_t b1, float offset, float ghat,
                                      const ParamSet *param,
                                      Overlap *overlap) {
    accd::OverlapInfo info{0.0f, 0.0f, 0u};
    const float toi = accd::edge_edge_ccd(
        x0[a0], x0[a1], statics[b0], statics[b1], x1[a0], x1[a1], statics[b0],
        statics[b1], offset, ghat, param->line_search_max_t, param->line_search_max_t, param->ccd_eps, &info);
    overlap->d2 = info.d2;
    overlap->offset = info.offset;
    overlap->flagged = info.flagged;
    return toi;
}

} // extern "C"
