// File: fluid_pressure.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The pressure solve: conjugate gradients on the coupled operator, with one
// multigrid cycle as its preconditioner.
//
// UNITS. The unknown is x = dt p / (density h), a velocity, with h the finest
// cell. A row is the volume leaving the cell in units of h^2.
//
// THE OPERATOR. An open face passes `weight * jump`. A blocked face passes what
// its surface does, and the surface moves by the pressure on it over its
// inertia, so pressure and surface are solved together. A cell also stores
// volume as air does under pressure, `store` times its volume times x, which is
// what keeps a sealed pocket's system regular.
//
// THE CYCLE. Each coarser level joins the cells of a cube of two a side that
// reach each other through open faces. Cells that a sheet separates stay
// separate, so a coarse cell never averages across a sheet. There a blocked
// face is a link of its own: how far the surface gives under pressure.
// What that link gets wrong, `fluid_band.kernel.cpp` takes out before the cycle and
// after it.

#pragma once

#include "fluid_surface.kernel.cpp"

enum : unsigned { AIR_OPEN = 0x80000000u };

// How far each blocked face gives, from the unit push and the most it can move.
// With this on the diagonal the cycle's operator is never below the true one.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_face_ease(const float *push,
                                                 const float *speed,
                                                 float *ease, unsigned face) {
    ease[face] = push[face] * speed[face];
}

[[seam::device_fn]] inline bool fluid_is_blocked(unsigned word, unsigned dir) {
    return ((word >> dir) & 1u) != 0u;
}

// The part of an open face's weight that hair leaves it, 1 where there is none.
// `fluid_hair.kernel.cpp` keeps it where a blocked face has its number.
[[seam::device_fn]] inline float
fluid_open_part(const unsigned *word, const unsigned *cut,
                const unsigned *cut_face, unsigned cell, unsigned dir) {
    if ((word[cell] & AIR_HAIR) == 0u) {
        return 1.0f;
    }
    const unsigned part = cut_face[6u * cut[cell] + dir];
    return part == AIR_NONE ? 1.0f : 2.3283064365386963e-10f * (float)part;
}

// A link of the cycle's fine level: open, or a blocked face that gives.
[[seam::device_fn]] inline FluidLink fluid_cycle_link(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const float *ease, const float *x, unsigned cell, unsigned dir,
    float size) {
    FluidLink link = fluid_link(coord, side_kind, side_node, x, cell, dir, size);
    if (fluid_is_blocked(word[cell], dir)) {
        const float give = ease[cut_face[6u * cut[cell] + dir]];
        link.weight = link.kind == AIR_COARSE ? 0.25f * give : give;
    } else if ((word[cell] & AIR_HAIR) != 0u) {
        link.weight *= fluid_open_part(word, cut, cut_face, cell, dir);
    }
    return link;
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_diagonal_cell(
    const unsigned *level, const unsigned *side_kind, const unsigned *word,
    const unsigned *cut, const unsigned *cut_face, const float *ease,
    float *diagonal, float store, unsigned cell) {
    const unsigned node = cell / AIR_CELLS;
    const unsigned local = cell % AIR_CELLS;
    const float size = fluid_size(level[node]);
    float sum = store * size * size * size;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const unsigned at = fluid_axis_coord(local, dir / 2u);
        const bool inside = (dir & 1u) != 0u ? at < 7u : at > 0u;
        const unsigned kind = inside ? (unsigned)AIR_SAME
                                     : side_kind[6u * node + dir];
        float weight = kind == AIR_SAME     ? size
                       : kind == AIR_COARSE ? 0.66666667f * size
                       : kind == AIR_FINE   ? 1.33333333f * size
                                            : 2.0f * size;
        if (fluid_is_blocked(word[cell], dir)) {
            const float give = ease[cut_face[6u * cut[cell] + dir]];
            weight = kind == AIR_COARSE ? 0.25f * give : give;
        } else if ((word[cell] & AIR_HAIR) != 0u) {
            weight *= fluid_open_part(word, cut, cut_face, cell, dir);
        }
        sum += kind == AIR_COARSE ? 0.25f * weight : weight;
    }
    diagonal[cell] = sum;
}

// A row of the coupled operator. `speed` is what the pressure moved the blocked
// faces by.
[[seam::device_fn]] inline float fluid_coupled_row(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *speed, const float *x, float store,
    unsigned cell) {
    const float size = fluid_size(level[cell / AIR_CELLS]);
    float sum = store * size * size * size * x[cell];
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (fluid_is_blocked(word[cell], dir)) {
            const float out =
                size * size * speed[cut_face[6u * cut[cell] + dir]];
            sum += (dir & 1u) != 0u ? out : -out;
        } else {
            FluidLink link =
                fluid_link(coord, side_kind, side_node, x, cell, dir, size);
            if ((word[cell] & AIR_HAIR) != 0u) {
                link.weight *= fluid_open_part(word, cut, cut_face, cell, dir);
            }
            sum += link.weight * link.jump;
        }
    }
    return sum;
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_apply_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *speed, const float *x, float *y,
    float store, unsigned cell) {
    y[cell] = fluid_coupled_row(level, coord, side_kind, side_node, word, cut,
                                cut_face, speed, x, store, cell);
}

// The velocity through an open face along its axis, from the cells' centers.
[[seam::device_fn]] inline float fluid_open_speed(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const float *along, unsigned cell, unsigned dir) {
    const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
    if (face.kind == AIR_SAME) {
        return 0.5f * (along[cell] + along[face.other]);
    }
    if (face.kind == AIR_COARSE) {
        return 0.66666667f * fluid_quad_mean(along, face) +
               0.33333333f * along[face.other];
    }
    if (face.kind == AIR_FINE) {
        return 0.66666667f * fluid_quad_mean(along, face) +
               0.33333333f * along[cell];
    }
    return along[cell];
}

// The right side: the volume flowing into the cell before pressure acts, plus
// what the cell stored at the last pressure. `stride` separates the velocity's
// components. Of a blocked face it is the sheet's motion; `fluid_slide_cell` has
// the rest.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_inflow_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *speed, const float *velocity,
    const float *stored, float *b, unsigned stride, float store,
    unsigned cell) {
    const float size = fluid_size(level[cell / AIR_CELLS]);
    float sum = 0.0f;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const float along =
            fluid_is_blocked(word[cell], dir)
                ? speed[cut_face[6u * cut[cell] + dir]]
                : fluid_open_speed(coord, side_kind, side_node,
                                   velocity + stride * (dir / 2u), cell, dir);
        sum += (dir & 1u) != 0u ? -along : along;
    }
    b[cell] = size * size * sum + store * size * size * size * stored[cell];
}

// The velocity `u` without its part along the normal of the sheet in a blocked face,
// which is all of it that the sheet stops.
[[seam::device_fn]] inline void fluid_along_sheet(
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_share, const unsigned *triangle, const float *pose,
    unsigned face, [[seam::thread]] const float *u,
    [[seam::thread]] float *along) {
    const unsigned first = face_record[4u * face + 2u];
    const unsigned end = first + face_record[4u * face + 3u];
    for (unsigned k = 0; k < 3u; ++k) {
        along[k] = u[k];
    }
    for (unsigned at = first; at < end; ++at) {
        const unsigned hit = run[at];
        float n[3];
        fluid_triangle_normal(triangle, pose, hit_triangle[hit], n);
        const float off =
            hit_share[hit] * (n[0] * u[0] + n[1] * u[1] + n[2] * u[2]);
        for (unsigned k = 0; k < 3u; ++k) {
            along[k] -= off * n[k];
        }
    }
}

// A cell's velocity `own`, with the drag of hair on it, and what the pressure on the
// whole of it makes of that, by its open faces' change, with the speeds through those in `face`. An axis
// without an open face has no pressure of its own: there the air is held to the sheet's
// speed.
[[seam::device_fn]] inline void fluid_pushed_cell(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_place, const float *hit_share, const unsigned *triangle,
    const float *motion, const float *x, const float *velocity, unsigned stride,
    float size, unsigned cell, [[seam::thread]] float *own,
    [[seam::thread]] float *face, [[seam::thread]] float *pushed) {
    for (unsigned axis = 0; axis < 3u; ++axis) {
        own[axis] = velocity[stride * axis + cell];
        float open = 0.0f, sum = 0.0f;
        for (unsigned dir = 2u * axis; dir < 2u * axis + 2u; ++dir) {
            if (fluid_is_blocked(word[cell], dir)) {
                continue;
            }
            const FluidLink link =
                fluid_link(coord, side_kind, side_node, x, cell, dir, size);
            const float change =
                fluid_open_part(word, cut, cut_face, cell, dir) *
                fmath::div(link.weight * link.jump, size * size);
            face[dir] = own[axis] + ((dir & 1u) != 0u ? change : -change);
            sum += face[dir];
            open += 1.0f;
        }
        if (open > 0.0f) {
            pushed[axis] = fmath::div(sum, open);
            continue;
        }
        for (unsigned up = 0; up < 2u; ++up) {
            sum += 0.5f * fluid_sheet_speed(
                              face_record, run, hit_triangle, hit_place,
                              hit_share, triangle, motion,
                              cut_face[6u * cut[cell] + 2u * axis + up]);
        }
        // No faster than the air goes, or a sheet that slides would drive it.
        const float held = fmath::max(fmath::min(0.0f, sum),
                                      fmath::min(fmath::max(0.0f, sum), own[axis]));
        own[axis] = held;
        pushed[axis] = held;
    }
}

// THE AIR THAT SLIDES PAST A SHEET, as a flow into its cell. The steps that the
// grid takes for a sloped sheet would stop it: seen by a step's face, air along the
// sheet runs into it. So a blocked face passes the cell's own velocity along the
// sheet, beside what the sheet moves by.
//
// The pressure takes from that slide too: a closed shell stops the air in it. This
// is no transpose of a push, so it stays out of the operator: `x` is the last
// step's pressure, and then the solve's own where that differs. Of the slide a part
// passes, no more than all of it and no less than none, so a pressure that is not
// yet the right one can take from the air and never adds to it.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_slide_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const unsigned *face_record, const unsigned *run,
    const unsigned *hit_triangle, const float *hit_place, const float *hit_share,
    const unsigned *triangle, const float *pose, const float *motion,
    const float *x, const float *velocity, const unsigned *closed, float *slide,
    unsigned stride, unsigned tight, unsigned cell) {
    slide[cell] = 0.0f;
    // A closed cell's air goes with the sheet.
    if ((word[cell] & AIR_CUT) == 0u ||
        fluid_side_rule(closed, tight, cell) != 0u) {
        return;
    }
    const float size = fluid_size(level[cell / AIR_CELLS]);
    float own[3], face[6], pushed[3], sum = 0.0f;
    fluid_pushed_cell(coord, side_kind, side_node, word, cut, cut_face,
                      face_record, run, hit_triangle, hit_place, hit_share,
                      triangle, motion, x, velocity, stride, size, cell, own, face,
                      pushed);
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (!fluid_is_blocked(word[cell], dir)) {
            continue;
        }
        const unsigned at_face = cut_face[6u * cut[cell] + dir];
        float before[3], after[3];
        fluid_along_sheet(face_record, run, hit_triangle, hit_share, triangle,
                          pose, at_face, own, before);
        fluid_along_sheet(face_record, run, hit_triangle, hit_share, triangle,
                          pose, at_face, pushed, after);
        const float square = before[0] * before[0] + before[1] * before[1] +
                             before[2] * before[2];
        const float with = before[0] * after[0] + before[1] * after[1] +
                           before[2] * after[2];
        const float part =
            with >= square
                ? 1.0f
                : (with > 0.0f ? fmath::div(with, square) : 0.0f);
        const float along = part * before[dir / 2u];
        sum += (dir & 1u) != 0u ? -along : along;
    }
    slide[cell] = size * size * sum;
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_slide_add(const float *slide, float *b,
                                                unsigned cell) {
    b[cell] += slide[cell];
}

// The residual with the slide `next` in place of `slide`.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_slide_change(const float *slide,
                                                   const float *next, float *b,
                                                   unsigned cell) {
    b[cell] += next[cell] - slide[cell];
}

// The pressure's change of a cell's velocity: the mean of its two faces' along
// each axis. A change is averaged and never the velocity, which would blur it.
// `speed` here is the blocked faces' final one.
//
// A SHEET CHANGES THE SPEED ALONG ITS NORMAL ONLY. The pressure acts on the whole
// cell, by its open faces' change; a blocked face then takes from that velocity
// its part along the sheet and from the sheet the part along the normal. So air
// slides along a sheet however the sheet lies to the grid.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_correct_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const unsigned *face_record, const unsigned *run,
    const unsigned *hit_triangle, const float *hit_place, const float *hit_share,
    const unsigned *triangle, const float *pose, const float *motion,
    const float *speed, const float *x, const float *velocity,
    const unsigned *closed, float *corrected, unsigned stride, unsigned faces,
    unsigned tight, unsigned cell) {
    const float size = fluid_size(level[cell / AIR_CELLS]);
    float own[3], face[6], pushed[3];
    fluid_pushed_cell(coord, side_kind, side_node, word, cut, cut_face,
                      face_record, run, hit_triangle, hit_place, hit_share,
                      triangle, motion, x, velocity, stride, size, cell, own, face,
                      pushed);
    for (unsigned axis = 0; axis < 3u; ++axis) {
        for (unsigned dir = 2u * axis; dir < 2u * axis + 2u; ++dir) {
            if (!fluid_is_blocked(word[cell], dir)) {
                continue;
            }
            const unsigned at_face = cut_face[6u * cut[cell] + dir];
            if (fluid_side_rule(closed, tight, cell) != 0u) {
                face[dir] = speed[faces + at_face];
                continue;
            }
            float along[3];
            fluid_along_sheet(face_record, run, hit_triangle, hit_share, triangle,
                              pose, at_face, pushed, along);
            face[dir] = speed[at_face] + along[axis];
        }
        corrected[stride * axis + cell] =
            0.5f * (face[2u * axis] + face[2u * axis + 1u]);
    }
}

// ---------------------------------------------------------------------------
// The cycle's fine level, without a matrix.

[[seam::device_fn]] inline float fluid_cycle_row(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const float *ease, const float *x, float store, float size,
    unsigned cell) {
    float sum = store * size * size * size * x[cell];
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const FluidLink link =
            fluid_cycle_link(coord, side_kind, side_node, word, cut, cut_face,
                             ease, x, cell, dir, size);
        sum += link.weight * link.jump;
    }
    return sum;
}

// One color of a sweep, read from `x` and written to `next`.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_sweep_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *ease, const float *diagonal,
    const float *b, const float *x, float *next, float store, unsigned color,
    unsigned cell) {
    const unsigned parity = (cell ^ (cell >> 3u) ^ (cell >> 6u)) & 1u;
    if (parity != color) {
        next[cell] = x[cell];
        return;
    }
    const float row = fluid_cycle_row(
        coord, side_kind, side_node, word, cut, cut_face, ease, x, store,
        fluid_size(level[cell / AIR_CELLS]), cell);
    next[cell] = x[cell] + fmath::div(b[cell] - row, diagonal[cell]);
}

// The first color of a sweep that starts from zero, where a row is its right side.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void
fluid_sweep_first(const float *diagonal, const float *b, float *next,
                  unsigned color, unsigned cell) {
    const unsigned parity = (cell ^ (cell >> 3u) ^ (cell >> 6u)) & 1u;
    next[cell] =
        parity == color ? fmath::div(b[cell], diagonal[cell]) : 0.0f;
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_residual_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *ease, const float *b,
    const float *x, float *r, float store, unsigned cell) {
    r[cell] = b[cell] - fluid_cycle_row(coord, side_kind, side_node, word, cut,
                                        cut_face, ease, x, store,
                                        fluid_size(level[cell / AIR_CELLS]),
                                        cell);
}

// ---------------------------------------------------------------------------
// Joining a level's cells into the next one's.

// A finest-level cell's label: the lowest cell of its cube it reaches through
// open faces.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void
fluid_label_cell(const unsigned *word, unsigned *label, unsigned cell) {
    const unsigned base = cell & ~73u;
    unsigned reached = 1u << ((cell & 1u) + 2u * ((cell >> 3u) & 1u) +
                              4u * ((cell >> 6u) & 1u));
    for (unsigned pass = 0; pass < 7u; ++pass) {
        for (unsigned k = 0; k < 8u; ++k) {
            if (((reached >> k) & 1u) == 0u) {
                continue;
            }
            const unsigned bits =
                word[base + (k & 1u) + 8u * ((k >> 1u) & 1u) + 64u * (k >> 2u)];
            for (unsigned axis = 0; axis < 3u; ++axis) {
                const unsigned up = ((k >> axis) & 1u) ^ 1u;
                if (!fluid_is_blocked(bits, 2u * axis + up)) {
                    reached |= 1u << (k ^ (1u << axis));
                }
            }
        }
    }
    unsigned low = 0u;
    while (((reached >> low) & 1u) == 0u) {
        ++low;
    }
    label[cell] = base + (low & 1u) + 8u * ((low >> 1u) & 1u) + 64u * (low >> 2u);
}

// The cube a cube of stage `stage` joins. Stage 0 is a leaf's 8 x 8 x 8 cells,
// 1 its 4 x 4 x 4, 2 its 2 x 2 x 2, and from 3 on a cube is a node.
[[seam::device_fn]] inline unsigned fluid_cube_above(const unsigned *parent,
                                                     unsigned cube,
                                                     unsigned stage) {
    if (stage == 0u) {
        const unsigned l = cube % 512u;
        return 64u * (cube / 512u) + ((l & 7u) >> 1u) +
               4u * (((l >> 3u) & 7u) >> 1u) + 16u * (l >> 7u);
    }
    if (stage == 1u) {
        const unsigned l = cube % 64u;
        return 8u * (cube / 64u) + ((l & 3u) >> 1u) +
               2u * (((l >> 2u) & 3u) >> 1u) + 4u * (l >> 5u);
    }
    if (stage == 2u) {
        return cube / 8u;
    }
    const unsigned above = parent[cube];
    return above == AIR_NONE ? cube : above;
}

[[seam::device_fn]] inline unsigned fluid_cube_color(const unsigned *coord,
                                                     unsigned cube,
                                                     unsigned stage) {
    if (stage == 1u) {
        return (cube ^ (cube >> 2u) ^ (cube >> 4u)) & 1u;
    }
    if (stage == 2u) {
        return (cube ^ (cube >> 1u) ^ (cube >> 2u)) & 1u;
    }
    return (coord[3u * cube] ^ coord[3u * cube + 1u] ^ coord[3u * cube + 2u]) &
           1u;
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_label_first(unsigned *label,
                                                  unsigned row) {
    label[row] = row;
}

// One pass of the lowest label through open links within a cube. A label that
// has not settled leaves a smaller group, which is still connected.
[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_label_pass(
    const unsigned *parent, const unsigned *cube, const unsigned *start,
    const unsigned *length, const unsigned *column, const unsigned *label,
    unsigned *next, unsigned stage, unsigned row) {
    const unsigned mine = fluid_cube_above(parent, cube[row], stage);
    unsigned low = label[row];
    for (unsigned at = start[row]; at < start[row] + length[row]; ++at) {
        const unsigned other = column[at] & ~(unsigned)AIR_OPEN;
        if ((column[at] & AIR_OPEN) != 0u && label[other] < low &&
            fluid_cube_above(parent, cube[other], stage) == mine) {
            low = label[other];
        }
    }
    next[row] = low;
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_label_count(const unsigned *label,
                                                  compute::atomic_uint_t *used,
                                                  unsigned row) {
    compute::atomic_add(used + label[row], 1u);
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_label_flag(unsigned *used, unsigned row) {
    used[row] = used[row] != 0u ? 1u : 0u;
}

// Each cell's group in the next level, and one count on the group.
[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_group_count(
    const unsigned *label, const unsigned *used, unsigned *group,
    compute::atomic_uint_t *members, unsigned row) {
    const unsigned at = used[label[row]];
    group[row] = at;
    compute::atomic_add(members + at, 1u);
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_member_claim(
    const unsigned *group, const unsigned *members,
    compute::atomic_uint_t *cursor, unsigned *member, unsigned row) {
    const unsigned to = group[row];
    member[members[to] + compute::atomic_add(cursor + to, 1u)] = row;
}

// A group's members in order, and its cube and color. `cube` is not read at
// stage 0, where a cell is its own cube.
[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_member_sort(
    const unsigned *parent, const unsigned *coord, const unsigned *cube,
    const unsigned *members, unsigned *member, unsigned *next_cube,
    unsigned *color, unsigned stage, unsigned row) {
    const unsigned first = members[row], end = members[row + 1u];
    for (unsigned at = first + 1u; at < end; ++at) {
        const unsigned value = member[at];
        unsigned to = at;
        while (to > first && member[to - 1u] > value) {
            member[to] = member[to - 1u];
            --to;
        }
        member[to] = value;
    }
    const unsigned below = member[first];
    const unsigned above = fluid_cube_above(
        parent, stage == 0u ? below : cube[below], stage);
    next_cube[row] = above;
    color[row] = fluid_cube_color(coord, above, stage + 1u);
}

// ---------------------------------------------------------------------------
// The next level's matrix: the links between groups summed, and halved. A
// piecewise constant correction is half as long as it should be, which the half
// makes up for; what a cell stores is not a link and stays whole.
//
// A row's slots are those of its members' links that leave the group, an upper
// bound, and `length` says how many it uses.

[[seam::device_fn]] inline void fluid_row_add(unsigned *column, float *value,
                                              unsigned start,
                                              [[seam::thread]] unsigned &used,
                                              unsigned other, unsigned open,
                                              float amount) {
    for (unsigned at = start; at < start + used; ++at) {
        if ((column[at] & ~(unsigned)AIR_OPEN) == other) {
            column[at] |= open;
            value[at] += amount;
            return;
        }
    }
    column[start + used] = other | open;
    value[start + used] = amount;
    ++used;
}

// The cells a finest-level cell's face couples it to, itself left out.
struct FluidReach {
    unsigned count;
    unsigned cell[5];
    float share[5];
    float own;
    bool open;
};

[[seam::device_fn]] inline FluidReach fluid_cell_reach(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const float *ease, unsigned cell, unsigned dir, float size) {
    const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
    FluidReach reach;
    reach.count = 0u;
    reach.open = !fluid_is_blocked(word[cell], dir);
    float weight = face.kind == AIR_SAME     ? size
                   : face.kind == AIR_COARSE ? 0.66666667f * size
                   : face.kind == AIR_FINE   ? 1.33333333f * size
                                             : 2.0f * size;
    if (!reach.open) {
        const float give = ease[cut_face[6u * cut[cell] + dir]];
        weight = face.kind == AIR_COARSE ? 0.25f * give : give;
    } else if ((word[cell] & AIR_HAIR) != 0u) {
        weight *= fluid_open_part(word, cut, cut_face, cell, dir);
    }
    reach.own = weight;
    if (face.kind == AIR_SAME) {
        reach.cell[0] = face.other;
        reach.share[0] = -weight;
        reach.count = 1u;
    } else if (face.kind == AIR_COARSE) {
        reach.own = 0.25f * weight;
        reach.cell[0] = face.other;
        reach.share[0] = -weight;
        reach.count = 1u;
        for (unsigned k = 0; k < 4u; ++k) {
            if (face.quad[k] != cell) {
                reach.cell[reach.count] = face.quad[k];
                reach.share[reach.count] = 0.25f * weight;
                ++reach.count;
            }
        }
    } else if (face.kind == AIR_FINE) {
        for (unsigned k = 0; k < 4u; ++k) {
            reach.cell[k] = face.quad[k];
            reach.share[k] = -0.25f * weight;
        }
        reach.count = 4u;
    }
    return reach;
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_first_count(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *ease, const unsigned *group,
    const unsigned *members, const unsigned *member, unsigned *slots,
    unsigned row) {
    unsigned total = 0u;
    for (unsigned at = members[row]; at < members[row + 1u]; ++at) {
        const unsigned cell = member[at];
        const float size = fluid_size(level[cell / AIR_CELLS]);
        for (unsigned dir = 0; dir < 6u; ++dir) {
            const FluidReach reach =
                fluid_cell_reach(coord, side_kind, side_node, word, cut,
                                 cut_face, ease, cell, dir, size);
            for (unsigned k = 0; k < reach.count; ++k) {
                total += group[reach.cell[k]] != row ? 1u : 0u;
            }
        }
    }
    slots[row] = total;
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_first_fill(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *ease, const unsigned *group,
    const unsigned *members, const unsigned *member, const unsigned *start,
    unsigned *length, unsigned *column, float *value, float *diagonal,
    float *stores, float store, unsigned row) {
    unsigned used = 0u;
    float own = 0.0f, kept = 0.0f;
    for (unsigned at = members[row]; at < members[row + 1u]; ++at) {
        const unsigned cell = member[at];
        const float size = fluid_size(level[cell / AIR_CELLS]);
        kept += store * size * size * size;
        for (unsigned dir = 0; dir < 6u; ++dir) {
            const FluidReach reach =
                fluid_cell_reach(coord, side_kind, side_node, word, cut,
                                 cut_face, ease, cell, dir, size);
            own += 0.5f * reach.own;
            for (unsigned k = 0; k < reach.count; ++k) {
                const unsigned other = group[reach.cell[k]];
                if (other == row) {
                    own += 0.5f * reach.share[k];
                } else {
                    fluid_row_add(column, value, start[row], used, other,
                                  reach.open ? (unsigned)AIR_OPEN : 0u,
                                  0.5f * reach.share[k]);
                }
            }
        }
    }
    length[row] = used;
    diagonal[row] = own + kept;
    stores[row] = kept;
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_next_count(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const unsigned *group, const unsigned *members, const unsigned *member,
    unsigned *slots, unsigned row) {
    unsigned total = 0u;
    for (unsigned at = members[row]; at < members[row + 1u]; ++at) {
        const unsigned below = member[at];
        for (unsigned k = start[below]; k < start[below] + length[below]; ++k) {
            total += group[column[k] & ~(unsigned)AIR_OPEN] != row ? 1u : 0u;
        }
    }
    slots[row] = total;
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_next_fill(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const float *value, const float *diagonal, const float *stores,
    const unsigned *group, const unsigned *members, const unsigned *member,
    const unsigned *next_begin, unsigned *next_length, unsigned *next_column,
    float *next_value, float *next_diagonal, float *next_stores, unsigned row) {
    unsigned used = 0u;
    float own = 0.0f, kept = 0.0f;
    for (unsigned at = members[row]; at < members[row + 1u]; ++at) {
        const unsigned below = member[at];
        kept += stores[below];
        own += 0.5f * (diagonal[below] - stores[below]);
        for (unsigned k = start[below]; k < start[below] + length[below]; ++k) {
            const unsigned other = group[column[k] & ~(unsigned)AIR_OPEN];
            if (other == row) {
                own += 0.5f * value[k];
            } else {
                fluid_row_add(next_column, next_value, next_begin[row], used,
                              other, column[k] & AIR_OPEN, 0.5f * value[k]);
            }
        }
    }
    next_length[row] = used;
    next_diagonal[row] = own + kept;
    next_stores[row] = kept;
}

// ---------------------------------------------------------------------------
// The coarser levels' sweeps, and the way down and up.

[[seam::device_fn]] inline float fluid_matrix_row(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const float *value, const float *diagonal, const float *x, unsigned row) {
    float sum = diagonal[row] * x[row];
    for (unsigned at = start[row]; at < start[row] + length[row]; ++at) {
        sum += value[at] * x[column[at] & ~(unsigned)AIR_OPEN];
    }
    return sum;
}

// A row whose links and storage are all zero has nothing to solve.
[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_sweep_row(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const float *value, const float *diagonal, const unsigned *color,
    const float *b, const float *x, float *next, unsigned turn, unsigned row) {
    if (color[row] != turn || !(diagonal[row] > 0.0f)) {
        next[row] = x[row];
        return;
    }
    next[row] =
        x[row] + fmath::div(b[row] - fluid_matrix_row(start, length, column,
                                                      value, diagonal, x, row),
                            diagonal[row]);
}

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_residual_row(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const float *value, const float *diagonal, const float *b, const float *x,
    float *r, unsigned row) {
    r[row] = b[row] -
             fluid_matrix_row(start, length, column, value, diagonal, x, row);
}

// A group's right side, with its first guess of zero.
[[seam::entry(row)]]
[[seam::device_fn]] inline void
fluid_restrict_row(const unsigned *members, const unsigned *member,
                   const float *r, float *b, float *x, unsigned row) {
    float sum = 0.0f;
    for (unsigned at = members[row]; at < members[row + 1u]; ++at) {
        sum += r[member[at]];
    }
    b[row] = sum;
    x[row] = 0.0f;
}

// The same with the first turn of the sweeps on it, which needs no link.
[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_restrict_turn(
    const unsigned *members, const unsigned *member, const float *r,
    const float *diagonal, const unsigned *color, float *b, float *next,
    unsigned row) {
    float sum = 0.0f;
    for (unsigned at = members[row]; at < members[row + 1u]; ++at) {
        sum += r[member[at]];
    }
    b[row] = sum;
    next[row] = color[row] == 0u && diagonal[row] > 0.0f
                    ? fmath::div(sum, diagonal[row])
                    : 0.0f;
}

// ALL TURNS OF A SMALL LEVEL IN ONE GROUP. A level of a few hundred rows takes a
// dispatch no longer than an empty one, so its turns, and at the last level there
// are many, cost what dispatches do. Here the lanes share the rows and meet
// between turns. `forward` sweeps take color 0 first, then `backward` ones color
// 1. With `rest` the residual is left in `r`.
enum : unsigned { AIR_SMALL = 256u };

[[seam::device_fn]] [[seam::cooperative]] inline void fluid_small_sweeps(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const float *value, const float *diagonal, const unsigned *color,
    const float *b, float *x, float *r, unsigned rows, unsigned forward,
    unsigned backward, unsigned rest, float *held, unsigned lane,
    unsigned threads, unsigned block) {
    for (unsigned row = lane; row < rows; row += threads) {
        held[row] = x[row];
    }
    compute::threadgroup_barrier();
    unsigned from = 0u;
    const unsigned turns = 2u * (forward + backward);
    for (unsigned turn = 0; turn <= turns; ++turn) {
        const unsigned now = (turn ^ (turn >= 2u * forward ? 1u : 0u)) & 1u;
        for (unsigned row = lane; row < rows; row += threads) {
            const bool idle = color[row] != now || !(diagonal[row] > 0.0f);
            const float own = held[from + row];
            if (turn < turns && idle) {
                held[(from ^ AIR_SMALL) + row] = own;
                continue;
            }
            float sum = diagonal[row] * own;
            if (turn < turns || rest != 0u) {
                for (unsigned at = start[row]; at < start[row] + length[row];
                     ++at) {
                    sum += value[at] *
                           held[from + (column[at] & ~(unsigned)AIR_OPEN)];
                }
            }
            if (turn < turns) {
                held[(from ^ AIR_SMALL) + row] =
                    own + fmath::div(b[row] - sum, diagonal[row]);
            } else {
                x[row] = own;
                if (rest != 0u) {
                    r[row] = b[row] - sum;
                }
            }
        }
        compute::threadgroup_barrier();
        from ^= AIR_SMALL;
    }
}

[[seam::device_fn]] [[seam::serial]] inline void fluid_small_sweeps(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const float *value, const float *diagonal, const unsigned *color,
    const float *b, float *x, float *r, unsigned rows, unsigned forward,
    unsigned backward, unsigned rest, float *held, unsigned lane,
    unsigned threads, unsigned block) {
    if (!compute::is_block_writer(lane, threads)) {
        return;
    }
    const unsigned turns = 2u * (forward + backward);
    for (unsigned turn = 0; turn < turns; ++turn) {
        const unsigned now = (turn ^ (turn >= 2u * forward ? 1u : 0u)) & 1u;
        for (unsigned row = 0; row < rows; ++row) {
            held[row] = x[row];
            if (color[row] == now && diagonal[row] > 0.0f) {
                held[row] += fmath::div(
                    b[row] - fluid_matrix_row(start, length, column, value,
                                              diagonal, x, row),
                    diagonal[row]);
            }
        }
        for (unsigned row = 0; row < rows; ++row) {
            x[row] = held[row];
        }
    }
    for (unsigned row = 0; row < rows && rest != 0u; ++row) {
        r[row] = b[row] - fluid_matrix_row(start, length, column, value,
                                           diagonal, x, row);
    }
}

[[seam::entry(blocks, block)]] [[seam::group]] void fluid_small_sweeps(
    const unsigned *start, const unsigned *length, const unsigned *column,
    const float *value, const float *diagonal, const unsigned *color,
    const float *b, float *x, float *r, unsigned rows, unsigned forward,
    unsigned backward, unsigned rest,
    [[seam::scratch(512)]] float *held,
    [[seam::lane]] unsigned lane,
    [[seam::width]] unsigned threads,
    unsigned block,
    unsigned blocks);

[[seam::entry(row)]]
[[seam::device_fn]] inline void fluid_prolong_row(const unsigned *group,
                                                  const float *coarse, float *x,
                                                  unsigned row) {
    x[row] += coarse[group[row]];
}

// ---------------------------------------------------------------------------
// Conjugate gradients.

//
// THE SCALARS LIVE ON THE DEVICE, so a batch of iterations is one submission
// and the host reads the residual once a batch. Past the target the step length
// is zero, so the iterations left in a batch change nothing. AIR_TAKEN counts
// those that changed something.

enum : unsigned { AIR_RZ = 0u };
enum : unsigned { AIR_PQ = 1u };
enum : unsigned { AIR_RZ_NEXT = 2u };
enum : unsigned { AIR_RR = 3u };
enum : unsigned { AIR_ALPHA = 4u };
enum : unsigned { AIR_BETA = 5u };
enum : unsigned { AIR_TAKEN = 6u };
enum : unsigned { AIR_FOLD = 64u };

// A line of eight cells' share of a dot product. The fold over 64 of them is a
// leaf's.
[[seam::entry(line)]]
[[seam::device_fn]] inline void fluid_dot_line(const float *a, const float *b,
                                               float *sum, unsigned line) {
    float total = 0.0f;
    for (unsigned k = 0; k < 8u; ++k) {
        total += a[8u * line + k] * b[8u * line + k];
    }
    sum[line] = total;
}

// One level of the sum over the lines, a fixed block at a time, so the result
// does not depend on how many threads run it.
[[seam::entry(block)]]
[[seam::device_fn]] inline void fluid_sum_block(const float *input,
                                                float *output, unsigned total,
                                                unsigned block) {
    const unsigned first = AIR_FOLD * block;
    const unsigned left = total - first;
    const unsigned many = left < AIR_FOLD ? left : (unsigned)AIR_FOLD;
    float sum = 0.0f;
    for (unsigned k = 0; k < many; ++k) {
        sum += input[first + k];
    }
    output[block] = sum;
}

[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_step_length(float *scalar, float target,
                                                  unsigned slot) {
    const float pq = scalar[slot + AIR_PQ];
    scalar[slot + AIR_ALPHA] =
        scalar[slot + AIR_RR] > target && pq > 0.0f
            ? fmath::div(scalar[slot + AIR_RZ], pq)
            : 0.0f;
    scalar[slot + AIR_TAKEN] += scalar[slot + AIR_ALPHA] != 0.0f ? 1.0f : 0.0f;
}

[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_step_turn(float *scalar, unsigned slot) {
    const float rz = scalar[slot + AIR_RZ];
    scalar[slot + AIR_BETA] = scalar[slot + AIR_ALPHA] != 0.0f && rz > 0.0f
                                  ? fmath::div(scalar[slot + AIR_RZ_NEXT], rz)
                                  : 0.0f;
    scalar[slot + AIR_RZ] = scalar[slot + AIR_RZ_NEXT];
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void
fluid_advance_cell(const float *scalar, const float *p, const float *q,
                   float *x, float *r, unsigned cell) {
    const float alpha = scalar[AIR_ALPHA];
    x[cell] += alpha * p[cell];
    r[cell] -= alpha * q[cell];
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_direction_cell(const float *scalar,
                                                     const float *z, float *p,
                                                     unsigned cell) {
    p[cell] = z[cell] + scalar[AIR_BETA] * p[cell];
}
