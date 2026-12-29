// File: fluid_advect.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Advection: each cell of the new tree is traced back through the old one, and
// takes the value found there. The two trees need not be the same, so a change
// of the tree costs no transfer of its own and no blur of its own.
//
// POSITIONS are a whole number of finest cells and a fraction, so a slow drift
// far from the domain's corner is not lost to rounding.
//
// ACROSS A LEVEL CHANGE the value is continuous. Near a coarser neighbor a leaf
// blends into what the coarser level would say, which on the shared side is what
// the neighbor itself says.
//
// NEAR A SHEET the path goes cell by cell and stops at a blocked face, and the
// sample there takes nothing from across one.

#pragma once

#include "fluid_pressure.kernel.cpp"

struct FluidSpot {
    int whole[3];
    float part[3];
};

[[seam::device_fn]] inline void
fluid_spot_move([[seam::thread]] FluidSpot &spot, float x, float y, float z) {
    const float by[3] = {x, y, z};
    for (unsigned k = 0; k < 3u; ++k) {
        const float at = spot.part[k] + by[k];
        const int step = fluid_floor(at);
        spot.whole[k] += step;
        spot.part[k] = at - (float)step;
    }
}

// The leaf a spot is in, or AIR_NONE outside the domain, and the spot in cells
// of that leaf.
[[seam::device_fn]] inline unsigned
fluid_locate(const unsigned *child, unsigned root, unsigned leaves,
             unsigned top, [[seam::thread]] const FluidSpot &spot,
             [[seam::thread]] float *at, [[seam::thread]] unsigned &level) {
    const int side = (int)(8u << top);
    for (unsigned k = 0; k < 3u; ++k) {
        if (spot.whole[k] < 0 || spot.whole[k] >= side) {
            return AIR_NONE;
        }
    }
    unsigned node = root;
    level = top;
    while (node >= leaves) {
        unsigned slot = 0u;
        for (unsigned k = 0; k < 3u; ++k) {
            slot |= (((unsigned)spot.whole[k] >> (level + 2u)) & 1u) << k;
        }
        node = child[8u * node + slot];
        --level;
    }
    const float inverse = fmath::div(1.0f, fluid_size(level));
    for (unsigned k = 0; k < 3u; ++k) {
        const int inside = spot.whole[k] & (int)((8u << level) - 1u);
        at[k] = ((float)inside + spot.part[k]) * inverse;
    }
    return node;
}

// The same from a leaf the spot is likely in still, which saves the way down.
[[seam::device_fn]] inline unsigned fluid_locate_near(
    const unsigned *level_of, const unsigned *coord, const unsigned *child,
    unsigned root, unsigned leaves, unsigned top, unsigned home,
    [[seam::thread]] const FluidSpot &spot, [[seam::thread]] float *at,
    [[seam::thread]] unsigned &level) {
    level = level_of[home];
    const float inverse = fmath::div(1.0f, fluid_size(level));
    for (unsigned k = 0; k < 3u; ++k) {
        const int inside =
            spot.whole[k] - (int)((8u * coord[3u * home + k]) << level);
        if (inside < 0 || inside >= (int)(8u << level)) {
            return fluid_locate(child, root, leaves, top, spot, at, level);
        }
        at[k] = ((float)inside + spot.part[k]) * inverse;
    }
    return home;
}

[[seam::device_fn]] inline unsigned
fluid_cell_at(unsigned node, [[seam::thread]] const float *at) {
    unsigned index[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const int v = fluid_floor(at[k]);
        index[k] = (unsigned)(v < 0 ? 0 : (v > 7 ? 7 : v));
    }
    return fluid_cell(node, index[0], index[1], index[2]);
}

// A cubic through four samples, between the middle two. With `limit` its slopes
// are held to what keeps it between them, so it makes no new extreme.
[[seam::device_fn]] inline float fluid_cubic(float a, float b, float c, float d,
                                             float t, bool limit) {
    const float rise = c - b;
    float m0 = 0.5f * (c - a), m1 = 0.5f * (d - b);
    if (limit) {
        const float most = 3.0f * fmath::abs(rise);
        m0 = m0 * rise <= 0.0f ? 0.0f : fmath::max(-most, fmath::min(most, m0));
        m1 = m1 * rise <= 0.0f ? 0.0f : fmath::max(-most, fmath::min(most, m1));
    }
    return b + t * (m0 + t * (3.0f * rise - 2.0f * m0 - m1 +
                              t * (m0 + m1 - 2.0f * rise)));
}

struct FluidSample {
    float value[3];
};

// The 4 x 4 x 4 cells of a node's level from `base` less one a side. Where the level
// has no neighbor the node's own edge cell stands in, which the caller lets happen
// only at the end of the domain.
[[seam::device_fn]] inline void
fluid_stencil(const unsigned *around, unsigned node,
              [[seam::thread]] const int *base, [[seam::thread]] unsigned *cell) {
    // The four cells an axis are in one node or two, so the 64 are in eight at
    // most: `side` is which of the two and `in_node` the cell's place there.
    // `held` is its place where the node's own edge cell stands in.
    unsigned side[3][4], in_node[3][4], held[3][4];
    int step[3][2];
    for (unsigned k = 0; k < 3u; ++k) {
        const int low = base[k] - 1;
        step[k][0] = low < 0 ? -1 : (low > 7 ? 1 : 0);
        step[k][1] = low + 3 < 0 ? -1 : (low + 3 > 7 ? 1 : 0);
        for (int i = 0; i < 4; ++i) {
            const int v = low + i;
            const int s = v < 0 ? -1 : (v > 7 ? 1 : 0);
            side[k][i] = s == step[k][0] ? 0u : 1u;
            in_node[k][i] = (unsigned)(v - 8 * s) << (3u * k);
            held[k][i] = (unsigned)(v < 0 ? 0 : (v > 7 ? 7 : v)) << (3u * k);
        }
    }
    unsigned nodes[8];
    for (unsigned h = 0; h < 8u; ++h) {
        const int x = step[0][h & 1u], y = step[1][(h >> 1u) & 1u],
                  z = step[2][h >> 2u];
        nodes[h] = x == 0 && y == 0 && z == 0
                       ? node
                       : fluid_around(around, node, x, y, z);
    }
    for (unsigned k = 0; k < 64u; ++k) {
        const unsigned x = k & 3u, y = (k >> 2u) & 3u, z = k >> 4u;
        const unsigned at_node =
            nodes[side[0][x] + 2u * side[1][y] + 4u * side[2][z]];
        cell[k] = at_node != AIR_NONE
                      ? AIR_CELLS * at_node + in_node[0][x] + in_node[1][y] +
                            in_node[2][z]
                      : AIR_CELLS * node + held[0][x] + held[1][y] + held[2][z];
    }
}

// The tricubic through a stencil, `t` past its second cell a side.
[[seam::device_fn]] inline FluidSample
fluid_tricubic(const float *value, unsigned stride, unsigned channels,
               [[seam::thread]] const unsigned *cell,
               [[seam::thread]] const float *t) {
    FluidSample sample;
    for (unsigned c = 0; c < 3u; ++c) {
        sample.value[c] = 0.0f;
    }
    for (unsigned c = 0; c < channels; ++c) {
        // The eight cells around the spot. A value past them is a new extreme,
        // which the next steps would read again and raise: it is taken with the
        // limited slopes instead. Elsewhere it keeps the full cubic, since limited
        // slopes flatten every top a little each step.
        float least = value[stride * c + cell[21]], most = least;
        for (unsigned k = 1; k < 8u; ++k) {
            const float v = value[stride * c + cell[21u + (k & 1u) + 4u * ((k >> 1) & 1u) + 16u * (k >> 2)]];
            least = fmath::min(least, v);
            most = fmath::max(most, v);
        }
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const bool limit = pass == 1u;
            float plane[4];
            for (unsigned z = 0; z < 4u; ++z) {
                float line[4];
                for (unsigned y = 0; y < 4u; ++y) {
                    const unsigned first = 4u * y + 16u * z;
                    line[y] = fluid_cubic(value[stride * c + cell[first]],
                                          value[stride * c + cell[first + 1u]],
                                          value[stride * c + cell[first + 2u]],
                                          value[stride * c + cell[first + 3u]],
                                          t[0], limit);
                }
                plane[z] = fluid_cubic(line[0], line[1], line[2], line[3], t[1],
                                       limit);
            }
            const float found = fluid_cubic(plane[0], plane[1], plane[2],
                                            plane[3], t[2], limit);
            // The limited one can still pass the bounds by a rounding.
            sample.value[c] =
                limit ? fmath::max(least, fmath::min(most, found)) : found;
            if (found >= least && found <= most) {
                break;
            }
        }
    }
    return sample;
}

// The tricubic at a node of any level, `at` in its cells.
[[seam::device_fn]] inline FluidSample
fluid_smooth_sample(const unsigned *around, const float *value, unsigned stride,
                    unsigned channels, unsigned node,
                    [[seam::thread]] const float *at) {
    int base[3];
    float t[3];
    for (unsigned k = 0; k < 3u; ++k) {
        base[k] = fluid_floor(at[k] - 0.5f);
        t[k] = at[k] - 0.5f - (float)base[k];
    }
    // On a cell's center the cubic is that cell's value.
    if (t[0] == 0.0f && t[1] == 0.0f && t[2] == 0.0f) {
        const unsigned found =
            fluid_reach(around, node, base[0], base[1], base[2]);
        if (found != AIR_NONE) {
            FluidSample sample;
            for (unsigned c = 0; c < 3u; ++c) {
                sample.value[c] = c < channels ? value[stride * c + found] : 0.0f;
            }
            return sample;
        }
    }
    unsigned cell[64];
    fluid_stencil(around, node, base, cell);
    return fluid_tricubic(value, stride, channels, cell, t);
}

// How much of a leaf's sample comes from the coarser level: all of it where the
// tricubic would reach past the level, none of it two cells further in.
[[seam::device_fn]] inline float
fluid_coarse_share(const unsigned *coord, const unsigned *around, unsigned node,
                   unsigned side, [[seam::thread]] const float *at) {
    float share = 0.0f;
    for (unsigned k = 0; k < 27u; ++k) {
        if (around[27u * node + k] != AIR_NONE) {
            continue;
        }
        const unsigned step[3] = {k % 3u, (k / 3u) % 3u, k / 9u};
        bool inside = true;
        float away = 0.0f;
        for (unsigned a = 0; a < 3u; ++a) {
            const unsigned c = coord[3u * node + a];
            if ((step[a] == 0u && c == 0u) || (step[a] == 2u && c + 1u >= side)) {
                inside = false;
            }
            if (step[a] == 0u) {
                away = fmath::max(away, at[a]);
            } else if (step[a] == 2u) {
                away = fmath::max(away, 8.0f - at[a]);
            }
        }
        if (inside) {
            share = fmath::max(share, 0.5f * (3.5f - away));
        }
    }
    return fmath::min(1.0f, share);
}

// The sample away from sheets.
[[seam::device_fn]] inline FluidSample fluid_open_sample(
    const unsigned *coord, const unsigned *parent, const unsigned *around,
    const float *value, unsigned stride, unsigned channels, unsigned top,
    unsigned node, unsigned level, [[seam::thread]] const float *at) {
    const float share =
        level == top ? 0.0f
                     : fluid_coarse_share(coord, around, node,
                                          1u << (top - level), at);
    FluidSample sample;
    if (share < 1.0f) {
        sample = fluid_smooth_sample(around, value, stride, channels, node, at);
    }
    if (share > 0.0f) {
        float above[3];
        for (unsigned k = 0; k < 3u; ++k) {
            above[k] = 0.5f * (at[k] + 8.0f * (float)(coord[3u * node + k] & 1u));
        }
        const FluidSample coarse = fluid_smooth_sample(
            around, value, stride, channels, parent[node], above);
        for (unsigned c = 0; c < 3u; ++c) {
            sample.value[c] = share >= 1.0f
                                  ? coarse.value[c]
                                  : sample.value[c] +
                                        share * (coarse.value[c] - sample.value[c]);
        }
    }
    return sample;
}

// The cell across an open face, the small one nearest to `s` and `t` halves
// where there are four.
[[seam::device_fn]] inline unsigned
fluid_across(const unsigned *coord, const unsigned *side_kind,
             const unsigned *side_node, const unsigned *word, unsigned cell,
             unsigned dir, unsigned quarter) {
    if (((word[cell] >> dir) & 1u) != 0u) {
        return cell;
    }
    const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
    if (face.kind == AIR_EDGE) {
        return cell;
    }
    return face.kind == AIR_FINE ? face.quad[quarter] : face.other;
}

// The trilinear sample beside a sheet, each corner reached from the spot's own cell
// through open faces, and the last cell reached standing in for the rest.
[[seam::device_fn]] inline FluidSample fluid_linear_sample(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const float *value, unsigned stride,
    unsigned channels, unsigned cell, [[seam::thread]] const float *at) {
    unsigned dir[3];
    float weight[3];
    unsigned half_bit[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const float inside =
            at[k] - (float)fluid_axis_coord(cell % AIR_CELLS, k) - 0.5f;
        dir[k] = 2u * k + (inside >= 0.0f ? 1u : 0u);
        weight[k] = fmath::min(0.5f, fmath::abs(inside));
        half_bit[k] = inside >= 0.0f ? 1u : 0u;
    }
    unsigned corner[8];
    corner[0] = cell;
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned quarter =
            half_bit[(k + 1u) % 3u] + 2u * half_bit[(k + 2u) % 3u];
        for (unsigned c = 0; c < (1u << k); ++c) {
            corner[c + (1u << k)] = fluid_across(
                coord, side_kind, side_node, word, corner[c], dir[k], quarter);
        }
    }
    FluidSample sample;
    for (unsigned c = 0; c < 3u; ++c) {
        sample.value[c] = 0.0f;
    }
    for (unsigned c = 0; c < channels; ++c) {
        float sum = 0.0f;
        for (unsigned k = 0; k < 8u; ++k) {
            const float w = ((k & 1u) != 0u ? weight[0] : 1.0f - weight[0]) *
                            ((k & 2u) != 0u ? weight[1] : 1.0f - weight[1]) *
                            ((k & 4u) != 0u ? weight[2] : 1.0f - weight[2]);
            sum += w * value[stride * c + corner[k]];
        }
        sample.value[c] = sum;
    }
    return sample;
}

// Whether open faces lead from `home`, the spot's own cell at `place` a side, to every
// cell of a stencil, straight or around a corner. Not where the stencil has cells that
// are finer in truth: their averages do not tell the sides of a sheet apart.
[[seam::device_fn]] inline bool
fluid_all_reached(const unsigned *word, unsigned leaves,
                  [[seam::thread]] const unsigned *place,
                  [[seam::thread]] const unsigned *cell) {
    unsigned any = 0u;
    for (unsigned k = 0; k < 64u; ++k) {
        if (cell[k] >= AIR_CELLS * leaves) {
            return false;
        }
        any |= word[cell[k]];
    }
    if (any == 0u) {
        return true;
    }
    bool reached[64];
    for (unsigned k = 0; k < 64u; ++k) {
        // Counted from the place of `home`: that one, then up, then down.
        unsigned at[3];
        for (unsigned a = 0; a < 3u; ++a) {
            const unsigned turn = (k >> (2u * a)) & 3u;
            at[a] = place[a] + turn < 4u ? place[a] + turn : 3u - turn;
        }
        const unsigned mine = at[0] + 4u * at[1] + 16u * at[2];
        reached[mine] = k == 0u;
        for (unsigned a = 0; a < 3u && !reached[mine]; ++a) {
            if (at[a] == place[a]) {
                continue;
            }
            const bool up = at[a] > place[a];
            const unsigned step = 1u << (2u * a);
            const unsigned before = up ? mine - step : mine + step;
            reached[mine] =
                reached[before] &&
                ((word[cell[before]] >> (2u * a + (up ? 1u : 0u))) & 1u) == 0u;
        }
        if (!reached[mine]) {
            return false;
        }
    }
    return true;
}

// The sample beside a sheet, in the leaf cell `cell`: the tricubic where all its cells
// are on the spot's own side, and else linear. Toward a coarser neighbor it turns
// linear too, whose averages do not tell the sides apart.
[[seam::device_fn]] inline FluidSample fluid_near_sample(
    const unsigned *coord, const unsigned *around, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const float *value,
    unsigned stride, unsigned channels, unsigned leaves, unsigned top,
    unsigned level, unsigned cell, [[seam::thread]] const float *at) {
    const unsigned node = cell / AIR_CELLS;
    float share =
        level == top ? 0.0f
                     : fluid_coarse_share(coord, around, node,
                                          1u << (top - level), at);
    FluidSample sample;
    if (share < 1.0f) {
        int base[3];
        float t[3];
        unsigned place[3], cells[64];
        for (unsigned k = 0; k < 3u; ++k) {
            const int home = (int)fluid_axis_coord(cell % AIR_CELLS, k);
            const float inside =
                fmath::max(0.0f, fmath::min(1.0f, at[k] - (float)home));
            base[k] = inside >= 0.5f ? home : home - 1;
            place[k] = inside >= 0.5f ? 1u : 2u;
            t[k] = inside >= 0.5f ? inside - 0.5f : inside + 0.5f;
        }
        fluid_stencil(around, node, base, cells);
        if (fluid_all_reached(word, leaves, place, cells)) {
            sample = fluid_tricubic(value, stride, channels, cells, t);
        } else {
            share = 1.0f;
        }
    }
    if (share > 0.0f) {
        const FluidSample linear =
            fluid_linear_sample(coord, side_kind, side_node, word, value, stride,
                                channels, cell, at);
        for (unsigned c = 0; c < 3u; ++c) {
            sample.value[c] = share >= 1.0f
                                  ? linear.value[c]
                                  : sample.value[c] +
                                        share * (linear.value[c] - sample.value[c]);
        }
    }
    return sample;
}

// Walk from a spot in leaf cell `cell` along a move, given in finest cells, and
// stop at a blocked face or the end of the domain. Returns the cell it ends in,
// with `spot` there, or AIR_NONE past the domain's end. `stopped` is the direction
// of the blocked face, or 6.
[[seam::device_fn]] inline unsigned
fluid_walk(const unsigned *level, const unsigned *coord,
           const unsigned *side_kind, const unsigned *side_node,
           const unsigned *word, unsigned cell,
           [[seam::thread]] FluidSpot &spot, float x, float y, float z,
           [[seam::thread]] unsigned &stopped) {
    const float move[3] = {x, y, z};
    stopped = 6u;
    const FluidSpot start = spot;
    float gone = 0.0f;
    for (unsigned step = 0; step < 256u; ++step) {
        const unsigned node = cell / AIR_CELLS;
        const float size = fluid_size(level[node]);
        float leave = 1.0f;
        unsigned dir = 6u;
        for (unsigned k = 0; k < 3u; ++k) {
            if (move[k] == 0.0f) {
                continue;
            }
            const unsigned index = 8u * coord[3u * node + k] +
                                   fluid_axis_coord(cell % AIR_CELLS, k);
            const int low = (int)(index << level[node]) - start.whole[k];
            const float edge =
                (float)low + (move[k] > 0.0f ? size : 0.0f) - start.part[k];
            const float when = fmath::max(gone, fmath::div(edge, move[k]));
            if (when < leave) {
                leave = when;
                dir = 2u * k + (move[k] > 0.0f ? 1u : 0u);
            }
        }
        if (dir == 6u) {
            spot = start;
            fluid_spot_move(spot, move[0], move[1], move[2]);
            return cell;
        }
        gone = leave;
        const bool blocked = ((word[cell] >> dir) & 1u) != 0u;
        const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
        if (blocked || step == 255u) {
            // Just inside the face, a thousandth of the way back.
            const float stop = 0.999f * gone;
            stopped = dir;
            spot = start;
            fluid_spot_move(spot, stop * move[0], stop * move[1], stop * move[2]);
            return cell;
        }
        if (face.kind == AIR_EDGE) {
            return AIR_NONE;
        }
        if (face.kind == AIR_FINE) {
            const unsigned axis = dir / 2u;
            unsigned quarter = 0u;
            for (unsigned q = 0; q < 2u; ++q) {
                const unsigned k = (axis + 1u + q) % 3u;
                const unsigned index = 8u * coord[3u * node + k] +
                                       fluid_axis_coord(cell % AIR_CELLS, k);
                const float middle = (float)((int)(index << level[node]) -
                                             start.whole[k]) +
                                     0.5f * size - start.part[k];
                quarter |= (gone * move[k] >= middle ? 1u : 0u) << q;
            }
            cell = face.quad[quarter];
        } else {
            cell = face.other;
        }
    }
    return cell;
}

// The value at the end of a move from a leaf cell: `careful` where a sheet is
// near enough to be in the way. Past the domain's end it is the outside air's.
[[seam::device_fn]] inline FluidSample fluid_carry_sample(
    const unsigned *level, const unsigned *coord, const unsigned *parent,
    const unsigned *child, const unsigned *around, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *near_sheet,
    const float *value, unsigned stride, unsigned channels, unsigned root,
    unsigned leaves, unsigned top, [[seam::thread]] const float *outside,
    unsigned cell, [[seam::thread]] const FluidSpot &from, float x, float y,
    float z) {
    const float reach = 8.0f * fluid_size(level[cell / AIR_CELLS]);
    const bool careful = near_sheet[cell / AIR_CELLS] != 0u ||
                         fmath::abs(x) > reach || fmath::abs(y) > reach ||
                         fmath::abs(z) > reach;
    FluidSpot spot = from;
    unsigned end = cell;
    if (careful) {
        unsigned stopped = 6u;
        end = fluid_walk(level, coord, side_kind, side_node, word, cell, spot, x,
                         y, z, stopped);
    } else {
        fluid_spot_move(spot, x, y, z);
    }
    float at[3];
    unsigned found = 0u;
    unsigned node = AIR_NONE;
    if (end != AIR_NONE) {
        node = fluid_locate_near(level, coord, child, root, leaves, top,
                                 end / AIR_CELLS, spot, at, found);
    }
    FluidSample sample;
    if (node == AIR_NONE) {
        for (unsigned c = 0; c < 3u; ++c) {
            sample.value[c] = outside[c];
        }
        return sample;
    }
    if (near_sheet[node] == 0u) {
        return fluid_open_sample(coord, parent, around, value, stride, channels,
                                 top, node, found, at);
    }
    if (!careful) {
        end = fluid_cell_at(node, at);
    } else {
        // The walk names the cell. The spot may round to the one beside it.
        const unsigned home = end / AIR_CELLS;
        const float inverse = fmath::div(1.0f, fluid_size(level[home]));
        for (unsigned k = 0; k < 3u; ++k) {
            const int low =
                (int)((8u * coord[3u * home + k]) << level[home]);
            at[k] = ((float)(spot.whole[k] - low) + spot.part[k]) * inverse;
        }
    }
    return fluid_near_sample(coord, around, side_kind, side_node, word, value,
                             stride, channels, leaves, top,
                             level[end / AIR_CELLS], end, at);
}

// Whether two cells' centers are on one side of the triangle that a guide names.
[[seam::device_fn]] inline bool fluid_same_side(
    const unsigned *guide, const unsigned *hit_triangle, const unsigned *triangle,
    const float *pose, unsigned cell, [[seam::thread]] const float *x,
    [[seam::thread]] const float *y) {
    if (guide[cell] == AIR_NONE) {
        return true;
    }
    const unsigned tri = hit_triangle[guide[cell] / 2u];
    const float *a = pose + 3u * triangle[3u * tri];
    const float *b = pose + 3u * triangle[3u * tri + 1u];
    const float *c = pose + 3u * triangle[3u * tri + 2u];
    const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const float v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const float n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0]};
    float one = 0.0f, other = 0.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        one += (x[k] - a[k]) * n[k];
        other += (y[k] - a[k]) * n[k];
    }
    return one * other > 0.0f;
}

// Whether a trace may start `off` from where its cell was, in finest cells: 6 if
// so, the direction of a sheet in the way, or 7 where the last tree's cell there
// has its center behind the sheet that is nearest then. `was` leads from the cell
// to where it was. `spot` is how far the way is free, as the sheets are now.
[[seam::device_fn]] inline unsigned fluid_start_clear(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *old_child,
    unsigned root, unsigned leaves, unsigned top, const unsigned *guide,
    const unsigned *hit_triangle, const unsigned *triangle, const float *pose,
    float origin_x, float origin_y, float origin_z, float size, unsigned cell,
    [[seam::thread]] const FluidSpot &center, [[seam::thread]] const float *was,
    [[seam::thread]] const float *off, [[seam::thread]] FluidSpot &spot) {
    unsigned stopped = 6u;
    spot = center;
    unsigned end = fluid_walk(level, coord, side_kind, side_node, word, cell, spot,
                              off[0], off[1], off[2], stopped);
    if (stopped < 6u && end == cell) {
        // A larger cell's face is blocked whole where a sheet crosses any quarter
        // of it. The way is free to a cell on this one's side all the same.
        const FluidFace face =
            fluid_face(coord, side_kind, side_node, cell, stopped);
        float x[3], y[3];
        if (face.kind == AIR_COARSE) {
            fluid_cell_center(level, coord, cell, origin_x, origin_y, origin_z,
                              size, x);
            fluid_cell_center(level, coord, face.other, origin_x, origin_y,
                              origin_z, size, y);
        }
        if (face.kind == AIR_COARSE &&
            fluid_same_side(guide, hit_triangle, triangle, pose, cell, x, y) &&
            fluid_same_side(guide, hit_triangle, triangle, pose, face.other, x,
                            y)) {
            float rest[3];
            for (unsigned k = 0; k < 3u; ++k) {
                rest[k] = off[k] - ((float)(spot.whole[k] - center.whole[k]) +
                                    (spot.part[k] - center.part[k]));
            }
            end = fluid_walk(level, coord, side_kind, side_node, word, face.other,
                             spot, rest[0], rest[1], rest[2], stopped);
        }
    }
    if (stopped != 6u || end == AIR_NONE || guide[end] == AIR_NONE) {
        return stopped;
    }
    FluidSpot old = center;
    fluid_spot_move(old, was[0] + off[0], was[1] + off[1], was[2] + off[2]);
    float at[3];
    unsigned wide = 0u;
    if (fluid_locate(old_child, root, leaves, top, old, at, wide) == AIR_NONE) {
        return 6u;
    }
    const unsigned tri = hit_triangle[guide[end] / 2u];
    const float *a = pose + 3u * triangle[3u * tri];
    const float *b = pose + 3u * triangle[3u * tri + 1u];
    const float *c = pose + 3u * triangle[3u * tri + 2u];
    const float origin[3] = {origin_x, origin_y, origin_z};
    float x[3], u[3], v[3];
    for (unsigned k = 0; k < 3u; ++k) {
        // The old cell's center, moved on with the sheet.
        const float to = (float)(unsigned)at[k] + 0.5f - at[k];
        x[k] = origin[k] - a[k] +
               size * ((float)spot.whole[k] + spot.part[k] + fluid_size(wide) * to);
        u[k] = b[k] - a[k];
        v[k] = c[k] - a[k];
    }
    const float side = x[0] * (u[1] * v[2] - u[2] * v[1]) +
                       x[1] * (u[2] * v[0] - u[0] * v[2]) +
                       x[2] * (u[0] * v[1] - u[1] * v[0]);
    return (guide[end] & 1u) != 0u ? (side > 0.0f ? 6u : 7u)
                                   : (side < 0.0f ? 6u : 7u);
}

// Turn `off`, a cell's way from the sheet beside it, along any other sheet it
// meets, as long as it was. Where that fails it leads from the cell's blocked faces
// to its open ones, and between two sheets half way to the other. True if it was
// changed.
[[seam::device_fn]] inline bool fluid_turn_off(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *old_child,
    unsigned root, unsigned leaves, unsigned top, const unsigned *guide,
    const unsigned *hit_triangle, const unsigned *triangle, const float *pose,
    float origin_x, float origin_y, float origin_z, float size, unsigned cell,
    [[seam::thread]] const FluidSpot &center, [[seam::thread]] const float *was,
    [[seam::thread]] float *off) {
    const float length =
        fmath::sqrt(off[0] * off[0] + off[1] * off[1] + off[2] * off[2]);
    if (!(length > 0.0f)) {
        return false;
    }
    float last[3] = {off[0], off[1], off[2]};
    bool turned = false;
    for (unsigned turn = 0; turn < 4u; ++turn) {
        FluidSpot spot;
        const unsigned stopped = fluid_start_clear(
            level, coord, side_kind, side_node, word, old_child, root, leaves, top,
            guide, hit_triangle, triangle, pose, origin_x, origin_y, origin_z, size,
            cell, center, was, off, spot);
        if (stopped == 6u) {
            return turned;
        }
        float left = 0.0f;
        if (stopped < 6u) {
            for (unsigned k = 0; k < 3u && turn == 0u; ++k) {
                last[k] = 0.5f * ((float)(spot.whole[k] - center.whole[k]) +
                                  (spot.part[k] - center.part[k]));
            }
            off[stopped / 2u] = 0.0f;
            left = fmath::sqrt(off[0] * off[0] + off[1] * off[1] +
                               off[2] * off[2]);
        }
        if (left < 0.25f * length || turn == 2u) {
            turn = turn < 2u ? 2u : turn;
            for (unsigned k = 0; k < 3u; ++k) {
                off[k] = (float)((word[cell] >> (2u * k)) & 1u) -
                         (float)((word[cell] >> (2u * k + 1u)) & 1u);
            }
            left = fmath::sqrt(off[0] * off[0] + off[1] * off[1] +
                               off[2] * off[2]);
            if (left == 0.0f) {
                break;
            }
        }
        for (unsigned k = 0; k < 3u; ++k) {
            off[k] *= fmath::div(length, left);
        }
        turned = true;
    }
    for (unsigned k = 0; k < 3u; ++k) {
        off[k] = last[k];
    }
    return true;
}

// Where a cell's trace starts: its center, or beside a sheet where the sheet's own
// point was. `shift` leads from there back to the center, in finest cells, so a
// trace ends at the same place whichever way it starts. Where the last tree had
// larger cells the start is as much further from the sheet, or it would fall in
// one whose center is behind it.
[[seam::device_fn]] inline FluidSpot fluid_trace_start(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *old_child,
    unsigned root, unsigned leaves, unsigned top, const unsigned *guide,
    const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *past, const float *pose,
    float origin_x, float origin_y, float origin_z, float size, unsigned cell,
    [[seam::thread]] float *shift) {
    const unsigned node = cell / AIR_CELLS;
    const unsigned scale = level[node];
    FluidSpot from;
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned index = 8u * coord[3u * node + k] +
                               fluid_axis_coord(cell % AIR_CELLS, k);
        from.whole[k] = (int)(index << scale) + (int)((1u << scale) >> 1u);
        from.part[k] = scale == 0u ? 0.5f : 0.0f;
        shift[k] = 0.0f;
    }
    if (guide[cell] != AIR_NONE) {
        const unsigned hit = guide[cell] / 2u;
        float x[3], then[3], still[3], off[3], was[3];
        fluid_cell_center(level, coord, cell, origin_x, origin_y, origin_z, size,
                          x);
        const FluidSpot center = from;
        const float inverse = fmath::div(1.0f, size);
        unsigned wide = scale;
        for (unsigned turn = 0; turn < 3u; ++turn) {
            if (!fluid_beside(triangle, past, pose, hit_triangle[hit],
                              guide[cell] & 1u, hit_place[3u * hit],
                              hit_place[3u * hit + 1u], size * fluid_size(wide), x,
                              then, still, off)) {
                break;
            }
            for (unsigned k = 0; k < 3u; ++k) {
                off[k] *= inverse;
                was[k] = (still[k] - x[k]) * inverse;
            }
            if (fluid_turn_off(level, coord, side_kind, side_node, word, old_child,
                               root, leaves, top, guide, hit_triangle, triangle,
                               pose, origin_x, origin_y, origin_z, size, cell,
                               center, was, off)) {
                for (unsigned k = 0; k < 3u; ++k) {
                    then[k] = still[k] + size * off[k];
                }
            }
            for (unsigned k = 0; k < 3u; ++k) {
                shift[k] = (x[k] - then[k]) * inverse;
            }
            from = center;
            fluid_spot_move(from, -shift[0], -shift[1], -shift[2]);
            float at[3];
            unsigned found = 0u;
            if (fluid_locate(old_child, root, leaves, top, from, at, found) ==
                    AIR_NONE ||
                found <= wide) {
                break;
            }
            wide = found;
        }
    }
    return from;
}

// The velocity that carries: along each axis the mean of the cell's two faces', a
// blocked one having the cell's own. The faces' is what the pressure made free of
// divergence. The cells' own may alternate from cell to cell, and air carried by
// that gains energy from nothing: thin jets that grow. What is carried stays the
// cells' own velocity, so nothing is smoothed by this.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_carrier_cell(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const float *value, float *carrier, unsigned stride,
    unsigned cell) {
    for (unsigned axis = 0; axis < 3u; ++axis) {
        const float *along = value + stride * axis;
        float sum = 0.0f;
        for (unsigned dir = 2u * axis; dir < 2u * axis + 2u; ++dir) {
            sum += fluid_is_blocked(word[cell], dir)
                       ? along[cell]
                       : fluid_open_speed(coord, side_kind, side_node, along,
                                          cell, dir);
        }
        carrier[stride * axis + cell] = 0.5f * sum;
    }
}

// One cell of the new tree. The `old_` tables and `value` are the tree and the
// fields the last step left; `reach` is dt over the finest cell, so velocity
// times it is a move in finest cells.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_advect_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *old_level,
    const unsigned *old_coord, const unsigned *old_parent,
    const unsigned *old_child, const unsigned *old_around,
    const unsigned *old_side_kind, const unsigned *old_side_node,
    const unsigned *old_word, const unsigned *old_near, const unsigned *guide,
    const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *past, const float *pose,
    const float *value, const float *carrier, float *next_value, unsigned old_stride, unsigned stride, unsigned root,
    unsigned leaves, unsigned top, float wind_x, float wind_y, float wind_z,
    float reach, float origin_x, float origin_y, float origin_z, float size,
    unsigned cell) {
    const float outside[3] = {wind_x, wind_y, wind_z};
    float shift[3];
    const FluidSpot from = fluid_trace_start(
        level, coord, side_kind, side_node, word, old_child, root, leaves, top, guide,
        hit_triangle, hit_place, triangle, past, pose, origin_x, origin_y, origin_z, size, cell, shift);
    float at[3];
    unsigned found = 0u;
    const unsigned old_node =
        fluid_locate(old_child, root, leaves, top, from, at, found);
    if (old_node == AIR_NONE) {
        for (unsigned c = 0; c < AIR_CHANNELS; ++c) {
            next_value[stride * c + cell] = outside[c];
        }
        return;
    }
    const unsigned start = fluid_cell_at(old_node, at);
    // Three stages, through the carrying velocity: at the start, half way and three quarters of the way.
    float sum[3] = {0.0f, 0.0f, 0.0f};
    float move[3] = {shift[0], shift[1], shift[2]};
    for (unsigned stage = 0; stage < 3u; ++stage) {
        const FluidSample sample = fluid_carry_sample(
            old_level, old_coord, old_parent, old_child, old_around,
            old_side_kind, old_side_node, old_word, old_near, carrier, old_stride,
            3u, root, leaves, top, outside, start, from, move[0], move[1],
            move[2]);
        const float share = stage == 0u   ? 0.22222222f
                            : stage == 1u ? 0.33333333f
                                          : 0.44444444f;
        const float ahead = stage == 0u ? 0.5f : 0.75f;
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += share * sample.value[k];
            move[k] = shift[k] - reach * ahead * sample.value[k];
        }
    }
    const FluidSample sample = fluid_carry_sample(
        old_level, old_coord, old_parent, old_child, old_around, old_side_kind,
        old_side_node, old_word, old_near, value, old_stride, AIR_CHANNELS, root,
        leaves, top, outside, start, from, shift[0] - reach * sum[0],
        shift[1] - reach * sum[1], shift[2] - reach * sum[2]);
    for (unsigned c = 0; c < AIR_CHANNELS; ++c) {
        next_value[stride * c + cell] = sample.value[c];
    }
}

// One channel read where the cell is, without a move: how the last pressure
// comes to a new tree. `ratio` is this step's length over the last one's, since
// the pressure is held as what it does over a step.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_hold_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *old_level,
    const unsigned *old_coord, const unsigned *old_parent,
    const unsigned *old_child, const unsigned *old_around,
    const unsigned *old_side_kind, const unsigned *old_side_node,
    const unsigned *old_word, const unsigned *old_near, const unsigned *guide,
    const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *past, const float *pose,
    const float *value, float *held, unsigned old_stride, unsigned root,
    unsigned leaves, unsigned top, float origin_x, float origin_y,
    float origin_z, float size, float ratio, unsigned cell) {
    const float outside[3] = {0.0f, 0.0f, 0.0f};
    float shift[3];
    const FluidSpot from = fluid_trace_start(
        level, coord, side_kind, side_node, word, old_child, root, leaves, top, guide,
        hit_triangle, hit_place, triangle, past, pose, origin_x, origin_y, origin_z, size, cell, shift);
    float at[3];
    unsigned found = 0u;
    const unsigned old_node =
        fluid_locate(old_child, root, leaves, top, from, at, found);
    if (old_node == AIR_NONE) {
        held[cell] = 0.0f;
        return;
    }
    const FluidSample sample = fluid_carry_sample(
        old_level, old_coord, old_parent, old_child, old_around, old_side_kind,
        old_side_node, old_word, old_near, value, old_stride, 1u, root, leaves,
        top, outside, fluid_cell_at(old_node, at), from, 0.0f, 0.0f, 0.0f);
    held[cell] = ratio * sample.value[0];
}

// Undisturbed air, moving with the wind.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_still_cell(float *value, float *held,
                                                 unsigned stride, float wind_x,
                                                 float wind_y, float wind_z,
                                                 unsigned cell) {
    value[cell] = wind_x;
    value[stride + cell] = wind_y;
    value[2u * stride + cell] = wind_z;
    held[cell] = 0.0f;
}
