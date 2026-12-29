// File: fluid_beside.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The air that goes with a surface: half of each cell beside it.
//
// WHY. A cell's velocity is the mean of its two faces' on each axis, so the half of a
// cell that lies against a surface takes the surface's speed along the normal. That
// takes momentum, and the surface has to give it: its pressure is not the one at the
// cell's center but the one at the surface, half a cell further, and the difference
// is what moves this half cell. Left out, a body in still air gains speed by itself.
//
// HOW. The surface and those half cells meet at one speed along the normal, as in a
// blow without rebound, and the pressure then acts on the surface and them together.
// So a vertex has a weight of air beside its own, a symmetric matrix since the air
// slides freely along the surface. The operator stays the product of a push, a mass
// and its transpose, and what the surface loses is what the air gets.

#pragma once

#include "fluid_surface.kernel.cpp"

// The cells on both sides of a face, up to five of them where the size changes.
[[seam::device_fn]] inline void fluid_face_cells(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *face_record, unsigned face, [[seam::thread]] unsigned *cells) {
    const unsigned owner = face_record[4u * face];
    const FluidFace f = fluid_face(coord, side_kind, side_node, owner,
                                   face_record[4u * face + 1u]);
    cells[0] = owner;
    cells[1] = f.kind != AIR_EDGE ? f.other : AIR_NONE;
    cells[2] = cells[3] = cells[4] = AIR_NONE;
    if (f.kind == AIR_COARSE) {
        cells[0] = f.quad[0];
        for (unsigned k = 1; k < 4u; ++k) {
            cells[k + 1u] = f.quad[k];
        }
    }
}

// A cell's number among those that keep the hair's, or AIR_NONE.
[[seam::device_fn]] inline unsigned fluid_hair_slot(const unsigned *place,
                                                    unsigned cell) {
    const unsigned leaf = cell / AIR_CELLS;
    return place[leaf + 1u] != place[leaf]
               ? AIR_CELLS * place[leaf] + cell % AIR_CELLS
               : (unsigned)AIR_NONE;
}

// One of the six sums in a cell, zero away from the strands.
[[seam::device_fn]] inline float fluid_hair_at(const unsigned *place,
                                               const float *load, unsigned cell,
                                               unsigned which) {
    const unsigned slot = fluid_hair_slot(place, cell);
    return slot == AIR_NONE ? 0.0f : load[6u * slot + which];
}

// Four values a face: half the volume of the cells on both sides, and that times
// their velocity. Hair in a cell goes with it as the drag has it: it adds to the
// weight, by the drag along the face's axis, and to the momentum. In a solid there is no air. Of the closed cells, whose half goes
// with the surface's whole motion, they are in the second half.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_beside_face(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *face_record, const unsigned *full,
    const unsigned *closed, const unsigned *place, const float *load,
    const float *velocity, float *beside, unsigned stride, unsigned solids,
    unsigned hair, unsigned faces, unsigned tight, unsigned face) {
    unsigned cells[5];
    fluid_face_cells(coord, side_kind, side_node, face_record, face, cells);
    float sum[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (unsigned k = 0; k < 5u; ++k) {
        const unsigned cell = cells[k];
        if (cell == AIR_NONE || (solids != 0u && full[cell] != 0u)) {
            continue;
        }
        const float size = fluid_size(level[cell / AIR_CELLS]);
        const float half_cell = 0.5f * size * size * size;
        const unsigned rule = fluid_side_rule(closed, tight, cell);
        const unsigned along = face_record[4u * face + 1u] / 2u;
        sum[rule][0] +=
            half_cell *
            (1.0f + (hair != 0u ? fluid_hair_at(place, load, cell, along) : 0.0f));
        for (unsigned axis = 0; axis < 3u; ++axis) {
            const float drawn =
                hair != 0u ? fluid_hair_at(place, load, cell, 3u + axis) : 0.0f;
            sum[rule][1u + axis] +=
                half_cell * (velocity[stride * axis + cell] + drawn);
        }
    }
    for (unsigned k = 0; k < 4u; ++k) {
        beside[4u * face + k] = sum[0][k];
        if (tight != 0u) {
            beside[4u * (faces + face) + k] = sum[1][k];
        }
    }
}

// What a triangle's crossings put on its corners, of the three triples a vertex
// gathers: 0 the weight's diagonal, 1 the rest of it (yz, zx, xy), 2 the momentum.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_beside_triangle(
    const unsigned *pairs, const unsigned *hits, const unsigned *hit_key,
    const unsigned *hit_face, const float *hit_place, const float *hit_share,
    const unsigned *triangle, const float *pose, const float *beside,
    float *corner, unsigned triple, unsigned tri) {
    float sum[3] = {0.0f, 0.0f, 0.0f}, n[3];
    fluid_triangle_normal(triangle, pose, tri, n);
    const unsigned end = hits[pairs[tri + 1u]];
    for (unsigned hit = hits[pairs[tri]]; hit < end; ++hit) {
        const unsigned axis = hit_key[2u * hit + 1u] / 2u;
        const float *air = beside + 4u * hit_face[hit];
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        const float amount =
            hit_share[hit] * n[axis] * n[axis] *
            (triple < 2u ? air[0]
                         : n[0] * air[1] + n[1] * air[2] + n[2] * air[3]);
        sum[0] += (1.0f - b1 - b2) * amount;
        sum[1] += b1 * amount;
        sum[2] += b2 * amount;
    }
    for (unsigned k = 0; k < 9u; ++k) {
        const unsigned i = k % 3u;
        const float part = triple == 0u   ? n[i] * n[i]
                           : triple == 1u ? n[(i + 1u) % 3u] * n[(i + 2u) % 3u]
                                          : n[i];
        corner[9u * tri + k] = sum[k / 3u] * part;
    }
}

// What the closed cells add, along the grid's axes.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_beside_whole(
    const unsigned *pairs, const unsigned *hits, const unsigned *hit_key,
    const unsigned *hit_face, const float *hit_place, const float *hit_share,
    const float *beside, float *corner, unsigned faces, unsigned triple,
    unsigned tri) {
    if (triple == 1u) {
        return;
    }
    const unsigned end = hits[pairs[tri + 1u]];
    for (unsigned hit = hits[pairs[tri]]; hit < end; ++hit) {
        const unsigned axis = hit_key[2u * hit + 1u] / 2u;
        const float *air = beside + 4u * (faces + hit_face[hit]);
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        const float amount = hit_share[hit] * air[triple == 0u ? 0u : 1u + axis];
        corner[9u * tri + axis] += (1.0f - b1 - b2) * amount;
        corner[9u * tri + 3u + axis] += b1 * amount;
        corner[9u * tri + 6u + axis] += b2 * amount;
    }
}

// One triple of the nine a vertex keeps.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_beside_keep(const float *gathered,
                                                  float *carried, unsigned triple,
                                                  unsigned vert) {
    for (unsigned k = 0; k < 3u; ++k) {
        carried[9u * vert + 3u * triple + k] = gathered[3u * vert + k];
    }
}

// `give`, the inverse mass, with the weight of air W in it: (1 / give + scale W)^-1,
// as its diagonal and then yz, zx, xy. `lead` is what the blow with that air changes
// the velocity by.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_beside_vertex(
    const float *give, const float *carried, const float *velocity, float *inverse,
    float *lead, float scale, unsigned vert) {
    const float g = give[vert];
    const float *w = carried + 9u * vert;
    const float rate = scale * g;
    // The matrix 1 + rate W, whose inverse times g is wanted.
    const float a = 1.0f + rate * w[0], b = 1.0f + rate * w[1], c = 1.0f + rate * w[2];
    const float d = rate * w[3], e = rate * w[4], f = rate * w[5];
    const float m[6] = {b * c - d * d, a * c - e * e, a * b - f * f,
                        e * f - a * d, d * f - b * e, d * e - c * f};
    const float part = fmath::div(g, a * m[0] + f * m[5] + e * m[4]);
    for (unsigned k = 0; k < 6u; ++k) {
        inverse[6u * vert + k] = part * m[k];
    }
    const float *v = velocity + 3u * vert;
    const float force[3] = {
        w[6] - (w[0] * v[0] + w[5] * v[1] + w[4] * v[2]),
        w[7] - (w[5] * v[0] + w[1] * v[1] + w[3] * v[2]),
        w[8] - (w[4] * v[0] + w[3] * v[1] + w[2] * v[2])};
    float by[3];
    fluid_yield(inverse, scale, vert, force, by);
    for (unsigned k = 0; k < 3u; ++k) {
        lead[3u * vert + k] = by[k];
    }
}
