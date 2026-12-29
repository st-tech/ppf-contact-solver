// File: fluid_emit.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Emitters: closed meshes that blow the air inside them.
//
// WHAT IS INSIDE. Each leaf near an emitter counts, along the lines through its
// cell centers, how often the mesh is entered less how often it is left before
// each center. That is the winding number, and any but zero is inside, so a mesh
// turned inside out or mirrored counts as well. The crossings are the surface's
// own test, so a line does not slip between two triangles.
//
// A MESH THINNER THAN A CELL, a flat card at the end, may hold no center. Where it
// crosses a line between two centers that are both outside, the cell it crosses is
// marked.
//
// A SHEET BESIDE IT. A cell belongs to the side of a sheet its center is on. So a
// thin mesh marks the cell whose center it reaches without crossing the sheet.

#pragma once

#include "fluid_surface.kernel.cpp"

// An emitter's vertex in the world: `transform` is a row-major 3x4.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_emit_place(const float *local,
                                                 const float *transform,
                                                 float *placed, unsigned vert) {
    for (unsigned k = 0; k < 3u; ++k) {
        placed[3u * vert + k] = transform[4u * k] * local[3u * vert] +
                                transform[4u * k + 1u] * local[3u * vert + 1u] +
                                transform[4u * k + 2u] * local[3u * vert + 2u] +
                                transform[4u * k + 3u];
    }
}

// Which of the leaf's cells on a line a thin mesh at `at` marks, 0 to 7, or 8 for
// none of them. `lower` is the last center below it, from -1.
[[seam::device_fn]] inline unsigned fluid_emit_target(
    const unsigned *side_kind, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const unsigned *face_record, const unsigned *run,
    const float *hit_place, unsigned node, unsigned axis, unsigned line,
    int lower, float at) {
    int target = at < (float)(lower + 1) ? lower : lower + 1;
    const unsigned up = lower >= 0 ? 1u : 0u;
    const unsigned beside = (unsigned)(lower >= 0 ? lower : 0);
    const unsigned cell =
        AIR_CELLS * node + fluid_with_coord(line, axis, beside);
    const unsigned dir = 2u * axis + up;
    if (((word[cell] >> dir) & 1u) != 0u) {
        const bool edge = up == 0u || beside == 7u;
        if (edge && side_kind[6u * node + dir] != AIR_SAME) {
            return 8u;
        }
        const unsigned face = cut_face[6u * cut[cell] + dir];
        const unsigned first = face_record[4u * face + 2u];
        const float depth = at - ((float)lower + 0.5f);
        bool below = false, above = false;
        for (unsigned k = first; k < first + face_record[4u * face + 3u]; ++k) {
            if (hit_place[3u * run[k] + 2u] < depth) {
                below = true;
            } else {
                above = true;
            }
        }
        if (below && above) {
            return 8u;
        }
        // Its own cell if it can be reached, and else the one beyond.
        const bool barred = target == lower ? below : above;
        if (barred) {
            target = below ? lower + 1 : lower;
        }
    }
    return target >= 0 && target < 8 ? (unsigned)target : 8u;
}

// Fill the leaf's cells an emitter is in. `state` holds the emitter's box, low
// then high; and the linear map and the offset that give its velocity at a
// place, 3x4.
//
// THE VELOCITY IS A LEAST ONE: the air inside goes along the emitter's velocity at
// least as fast as that. An emitter with none does nothing.
[[seam::entry(node)]]
[[seam::device_fn]] inline void fluid_emit_node(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const unsigned *face_record, const unsigned *run, const float *hit_place,
    const unsigned *triangle, const float *placed, const float *state,
    float *value, unsigned triangles, unsigned stride, float origin_x,
    float origin_y, float origin_z, float size, unsigned node) {
    const float origin[3] = {origin_x, origin_y, origin_z};
    const float h = size * fluid_size(level[node]);
    for (unsigned k = 0; k < 3u; ++k) {
        const float low = origin[k] + 8.0f * h * (float)coord[3u * node + k];
        if (state[k] > low + 9.0f * h || state[3u + k] < low - h) {
            return;
        }
    }
    unsigned marked[16];
    for (unsigned k = 0; k < 16u; ++k) {
        marked[k] = 0u;
    }
    unsigned any = 0u;
    for (unsigned axis = 0; axis < 3u; ++axis) {
        const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
        // Over the 64 lines: the winding at the centers -1 to 8, and two bits a
        // step between centers for the cells a thin mesh there would mark.
        int wind[640];
        unsigned seen[64];
        for (unsigned k = 0; k < 640u; ++k) {
            wind[k] = 0;
        }
        for (unsigned k = 0; k < 64u; ++k) {
            seen[k] = 0u;
        }
        for (unsigned tri = 0; tri < triangles; ++tri) {
            float local[9];
            unsigned index[3];
            fluid_triangle_local(triangle, placed, level, coord, tri, node,
                                 origin_x, origin_y, origin_z, size, local, index);
            if (fmath::min(local[axis], fmath::min(local[3u + axis],
                                                   local[6u + axis])) >= 8.5f) {
                continue;
            }
            const int i0 = fluid_first_line(
                fmath::min(local[s], fmath::min(local[3u + s], local[6u + s])));
            const int i1 = fluid_last_line(
                fmath::max(local[s], fmath::max(local[3u + s], local[6u + s])));
            const int j0 = fluid_first_line(
                fmath::min(local[t], fmath::min(local[3u + t], local[6u + t])));
            const int j1 = fluid_last_line(
                fmath::max(local[t], fmath::max(local[3u + t], local[6u + t])));
            for (int j = j0; j <= j1; ++j) {
                for (int i = i0; i <= i1; ++i) {
                    float b1 = 0.0f, b2 = 0.0f, at = 0.0f, total = 0.0f;
                    if (!fluid_line_meets(local, index, axis, (float)i + 0.5f,
                                          (float)j + 0.5f, b1, b2, at, total) ||
                        at >= 8.5f) {
                        continue;
                    }
                    const unsigned row = (unsigned)i + 8u * (unsigned)j;
                    const int lower = at < -0.5f ? -2 : fluid_floor(at - 0.5f);
                    wind[10u * row + (unsigned)(lower + 2)] +=
                        total > 0.0f ? 1 : -1;
                    if (lower < -1) {
                        continue;
                    }
                    const unsigned line = fluid_with_coord(
                        fluid_with_coord(0u, s, (unsigned)i), t, (unsigned)j);
                    const unsigned target = fluid_emit_target(
                        side_kind, word, cut, cut_face, face_record, run,
                        hit_place, node, axis, line, lower, at);
                    if (target < 8u) {
                        seen[row] |= 1u << (2u * (unsigned)(lower + 1) +
                                            ((int)target == lower ? 0u : 1u));
                    }
                }
            }
        }
        for (unsigned row = 0; row < 64u; ++row) {
            const unsigned line = fluid_with_coord(
                fluid_with_coord(0u, s, row & 7u), t, row >> 3u);
            int before = 0;
            for (unsigned k = 0; k < 10u; ++k) {
                const int now = before + wind[10u * row + k];
                if (axis == 0u && now != 0 && k >= 1u && k <= 8u) {
                    const unsigned local = fluid_with_coord(line, axis, k - 1u);
                    marked[local >> 5u] |= 1u << (local & 31u);
                    any = 1u;
                }
                if (k >= 1u && before == 0 && now == 0) {
                    const unsigned bits = seen[row] >> (2u * (k - 1u));
                    for (unsigned side = 0; side < 2u; ++side) {
                        if (((bits >> side) & 1u) != 0u) {
                            const unsigned local =
                                fluid_with_coord(line, axis, k + side - 2u);
                            marked[local >> 5u] |= 1u << (local & 31u);
                            any = 1u;
                        }
                    }
                }
                before = now;
            }
        }
    }
    if (any == 0u) {
        return;
    }
    for (unsigned local = 0; local < AIR_CELLS; ++local) {
        if (((marked[local >> 5u] >> (local & 31u)) & 1u) == 0u) {
            continue;
        }
        const unsigned cell = AIR_CELLS * node + local;
        float x[3], given[3];
        fluid_cell_center(level, coord, cell, origin_x, origin_y, origin_z, size,
                          x);
        float square = 0.0f, along = 0.0f;
        for (unsigned k = 0; k < 3u; ++k) {
            given[k] = state[4u * k + 6u] * x[0] + state[4u * k + 7u] * x[1] +
                       state[4u * k + 8u] * x[2] + state[4u * k + 9u];
            square += given[k] * given[k];
            along += given[k] * value[stride * k + cell];
        }
        if (along < square) {
            const float lack = fmath::div(square - along, square);
            for (unsigned k = 0; k < 3u; ++k) {
                value[stride * k + cell] += lack * given[k];
            }
        }
    }
}
