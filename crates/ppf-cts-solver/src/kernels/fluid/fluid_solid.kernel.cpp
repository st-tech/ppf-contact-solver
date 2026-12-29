// File: fluid_solid.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Cells inside solid objects. A solid is full of its own material, so the cells in
// it hold no air: they are in no pocket, and their velocity and pressure stay zero.
// The air then acts on a solid's surface from outside only.
//
// WHICH CELLS THEY ARE follows from the surface's triangles, each of which knows
// the side its element is on. A closed surface parts the cells in it from the rest,
// so they are whole regions, and every blocked face of one shows it a side of the
// material.

#pragma once

#include "fluid_surface.kernel.cpp"

// One vote for the region of the cell on each side of a blocked face, by the
// crossing nearest to the cell: up where it sees the material, down where not. Bit
// s of `material` is set where a triangle's side s has the material, side 1 being
// the one its normal points to. A region's votes are at its root.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_solid_vote(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *face_record, const unsigned *run,
    const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *pose, const unsigned *material,
    const unsigned *root, compute::atomic_uint_t *vote, unsigned face) {
    const unsigned owner = face_record[4u * face];
    const unsigned dir = face_record[4u * face + 1u];
    const unsigned from = face_record[4u * face + 2u];
    const unsigned end = from + face_record[4u * face + 3u];
    unsigned low = from, high = from;
    for (unsigned at = from + 1u; at < end; ++at) {
        const float depth = hit_place[3u * run[at] + 2u];
        if (depth < hit_place[3u * run[low] + 2u]) {
            low = at;
        }
        if (depth >= hit_place[3u * run[high] + 2u]) {
            high = at;
        }
    }
    const FluidFace f = fluid_face(coord, side_kind, side_node, owner, dir);
    const bool up = (dir & 1u) != 0u;
    for (unsigned upper = 0; upper < 2u; ++upper) {
        const bool mine = (upper == 0u) == up;
        if (!mine && f.kind == AIR_EDGE) {
            continue;
        }
        const unsigned tri = hit_triangle[run[upper == 0u ? low : high]];
        float n[3];
        fluid_triangle_normal(triangle, pose, tri, n);
        const unsigned side = (n[dir / 2u] > 0.0f ? 0u : 1u) ^ upper;
        const bool full = ((material[tri] >> side) & 1u) != 0u;
        compute::atomic_add(vote + root[mine ? owner : f.other],
                            full ? 1u : 0xFFFFFFFFu);
    }
}

// Whether a cell is full of a solid. The region then counts as the outside, which
// has no pressure of its own.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_solid_cell(const unsigned *root,
                                                 const unsigned *vote,
                                                 unsigned *full,
                                                 unsigned *outside,
                                                 unsigned cell) {
    const unsigned votes = vote[root[cell]];
    full[cell] = votes != 0u && votes < 0x80000000u ? 1u : 0u;
    if (full[cell] != 0u && root[cell] == cell) {
        outside[cell] = 1u;
    }
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_solid_clear(const unsigned *full,
                                                  float *value, unsigned stride,
                                                  unsigned channels,
                                                  unsigned cell) {
    if (full[cell] != 0u) {
        for (unsigned c = 0; c < channels; ++c) {
            value[stride * c + cell] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// A RIGID BODY'S PUSH. The solver gives each of its vertices a mass that makes its
// turning right, and their sum is then not the body's mass but `scale` times it.
// The push over that mass turns the body as it should and moves it 1 / `scale` as
// far. So every vertex gets the same change more, which turns nothing and makes the
// mean what the whole force does to the whole mass.

// The changes of a run of a body's vertices, summed. The runs are short, so the sum
// is quick and the same every time.
[[seam::entry(run)]]
[[seam::device_fn]] inline void fluid_rigid_run(const unsigned *run_start,
                                                const unsigned *member,
                                                const float *change, float *part,
                                                unsigned run) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned at = run_start[run]; at < run_start[run + 1u]; ++at) {
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += change[3u * member[at] + k];
        }
    }
    for (unsigned k = 0; k < 3u; ++k) {
        part[3u * run + k] = sum[k];
    }
}

// `share` is `scale` - 1 over the number of the body's vertices.
[[seam::entry(body)]]
[[seam::device_fn]] inline void fluid_rigid_body(const unsigned *body_start,
                                                 const float *part,
                                                 const float *share, float *more,
                                                 unsigned body) {
    for (unsigned k = 0; k < 3u; ++k) {
        float sum = 0.0f;
        for (unsigned run = body_start[body]; run < body_start[body + 1u]; ++run) {
            sum += part[3u * run + k];
        }
        more[3u * body + k] = share[body] * sum;
    }
}

[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_rigid_vertex(const unsigned *body,
                                                   const float *more,
                                                   float *change, unsigned slot) {
    if (body[slot] != AIR_NONE) {
        for (unsigned k = 0; k < 3u; ++k) {
            change[3u * slot + k] += more[3u * body[slot] + k];
        }
    }
}
