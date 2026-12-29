// File: fluid_refine.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Where the next tree needs its blocks: finest around the surfaces, and fine
// where the flow turns within a cell. A request is two words, a level and a
// block's key there, and the build adds what the one-level rule needs.

#pragma once

#include "fluid_tree.kernel.cpp"

// The blocks of one level a triangle's box covers, `margin` cells wider on each
// side, clipped to the domain. False when none is.
struct FluidRange {
    int low[3];
    int high[3];
};

[[seam::device_fn]] inline bool fluid_triangle_range(
    const unsigned *triangle, const float *pose, unsigned tri, float origin_x,
    float origin_y, float origin_z, float cell, float margin, unsigned top,
    unsigned scale, [[seam::thread]] FluidRange &range) {
    const float origin[3] = {origin_x, origin_y, origin_z};
    const float block = cell * 8.0f * fluid_size(scale);
    const int side = (int)(1u << (top - scale));
    for (unsigned k = 0; k < 3u; ++k) {
        const float a = pose[3u * triangle[3u * tri] + k];
        const float b = pose[3u * triangle[3u * tri + 1u] + k];
        const float c = pose[3u * triangle[3u * tri + 2u] + k];
        const float low =
            fmath::div(fmath::min(a, fmath::min(b, c)) - origin[k] -
                           margin * cell,
                       block);
        const float high =
            fmath::div(fmath::max(a, fmath::max(b, c)) - origin[k] +
                           margin * cell,
                       block);
        if (high < 0.0f || low >= (float)side) {
            return false;
        }
        range.low[k] = low < 0.0f ? 0 : fluid_floor(low);
        range.high[k] = high >= (float)side ? side - 1 : fluid_floor(high);
    }
    return true;
}

// Whether a block of the range is near the triangle's plane, which leaves out
// most of a large slanted triangle's box.
[[seam::device_fn]] inline bool fluid_block_meets(
    const unsigned *triangle, const float *pose, unsigned tri, float origin_x,
    float origin_y, float origin_z, float cell, float margin, unsigned scale,
    int x, int y, int z) {
    const float origin[3] = {origin_x, origin_y, origin_z};
    const int at[3] = {x, y, z};
    const float block = 8.0f * fluid_size(scale);
    float a[3], e1[3], e2[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const float p0 = pose[3u * triangle[3u * tri] + k];
        a[k] = fmath::div(p0 - origin[k], cell) - block * ((float)at[k] + 0.5f);
        e1[k] = fmath::div(pose[3u * triangle[3u * tri + 1u] + k] - p0, cell);
        e2[k] = fmath::div(pose[3u * triangle[3u * tri + 2u] + k] - p0, cell);
    }
    const float n0 = e1[1] * e2[2] - e1[2] * e2[1];
    const float n1 = e1[2] * e2[0] - e1[0] * e2[2];
    const float n2 = e1[0] * e2[1] - e1[1] * e2[0];
    return fmath::abs(n0 * a[0] + n1 * a[1] + n2 * a[2]) <=
           1.0001f * (0.5f * block + margin) *
               (fmath::abs(n0) + fmath::abs(n1) + fmath::abs(n2));
}

[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_triangle_ask_count(
    const unsigned *triangle, const float *pose, unsigned *asks, float origin_x,
    float origin_y, float origin_z, float cell, float margin, unsigned top,
    unsigned scale, unsigned tri) {
    FluidRange range;
    unsigned found = 0u;
    if (fluid_triangle_range(triangle, pose, tri, origin_x, origin_y, origin_z,
                             cell, margin, top, scale, range)) {
        for (int z = range.low[2]; z <= range.high[2]; ++z) {
            for (int y = range.low[1]; y <= range.high[1]; ++y) {
                for (int x = range.low[0]; x <= range.high[0]; ++x) {
                    found += fluid_block_meets(triangle, pose, tri, origin_x,
                                               origin_y, origin_z, cell, margin,
                                               scale, x, y, z)
                                 ? 1u
                                 : 0u;
                }
            }
        }
    }
    asks[tri] = found;
}

// The requests, from slot `first` of the list on.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_triangle_ask_fill(
    const unsigned *triangle, const float *pose, const unsigned *asks,
    unsigned *request, unsigned first, float origin_x, float origin_y,
    float origin_z, float cell, float margin, unsigned top, unsigned scale,
    unsigned tri) {
    FluidRange range;
    if (!fluid_triangle_range(triangle, pose, tri, origin_x, origin_y, origin_z,
                              cell, margin, top, scale, range)) {
        return;
    }
    unsigned slot = first + asks[tri];
    for (int z = range.low[2]; z <= range.high[2]; ++z) {
        for (int y = range.low[1]; y <= range.high[1]; ++y) {
            for (int x = range.low[0]; x <= range.high[0]; ++x) {
                if (fluid_block_meets(triangle, pose, tri, origin_x, origin_y,
                                      origin_z, cell, margin, scale, x, y, z)) {
                    request[2u * slot] = scale;
                    request[2u * slot + 1u] =
                        fluid_key((unsigned)x, (unsigned)y, (unsigned)z);
                    ++slot;
                }
            }
        }
    }
}

// WHAT THE FLOW AS A WHOLE IS MEASURED BY: a leaf's mean speed against the wind.
// The largest of them is the scale the loss below is a share of, so a fast flow and a
// slow one get the same grid. A mean over a block keeps one wild cell from setting it.
// Summed over a line of eight cells here, with the velocity behind it, four a line,
// and over a leaf's lines after.
// A cell inside a solid has a velocity of exactly zero, and is no still air in a wind.
[[seam::entry(line)]]
[[seam::device_fn]] inline void
fluid_line_typical(const float *value, float *lines, unsigned stride,
                   float wind_x, float wind_y, float wind_z, unsigned line) {
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned cell = 8u * line; cell < 8u * line + 8u; ++cell) {
        const float u = value[cell];
        const float v = value[stride + cell];
        const float w = value[2u * stride + cell];
        if (u == 0.0f && v == 0.0f && w == 0.0f) {
            continue;
        }
        const float du = u - wind_x, dv = v - wind_y, dw = w - wind_z;
        sum[0] += fmath::sqrt(du * du + dv * dv + dw * dw);
        sum[1] += u;
        sum[2] += v;
        sum[3] += w;
    }
    for (unsigned k = 0; k < 4u; ++k) {
        lines[4u * line + k] = sum[k];
    }
}

[[seam::entry(node)]]
[[seam::device_fn]] inline void fluid_leaf_typical(const float *lines,
                                                   float *typical, float *mean,
                                                   unsigned node) {
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned line = 64u * node; line < 64u * node + 64u; ++line) {
        for (unsigned k = 0; k < 4u; ++k) {
            sum[k] += lines[4u * line + k];
        }
    }
    typical[node] = sum[0] * 0.001953125f;
    for (unsigned k = 0; k < 3u; ++k) {
        mean[3u * node + k] = sum[1u + k] * 0.001953125f;
    }
}

// The largest of each 64.
[[seam::entry(block)]]
[[seam::device_fn]] inline void fluid_most_block(const float *input,
                                                 float *output, unsigned total,
                                                 unsigned block) {
    float most = 0.0f;
    for (unsigned at = 64u * block; at < 64u * block + 64u && at < total; ++at) {
        most = fmath::max(most, input[at]);
    }
    output[block] = most;
}

// WHAT A LEAF LOSES BY ITS CELL SIZE. Straight lines between cells miss an eighth
// of the second difference, so where a field is straight the loss is nothing,
// however steep it is. It is the root of the mean over the leaf's cells, as a share
// of the flow's scale. Squares are summed over a line of cells first.
//
// The neighbors are the level's own, a finer one by its average. A difference is
// not taken across a blocked face, where the jump is a sheet's and not the flow's,
// nor into a coarser block.
[[seam::entry(line)]]
[[seam::device_fn]] inline void
fluid_line_loss(const unsigned *word, const unsigned *around, const float *value,
                float *lines, unsigned stride, unsigned line) {
    const unsigned node = line / 64u;
    float sum = 0.0f;
    for (unsigned x = 0; x < 8u; ++x) {
        const unsigned cell = 8u * line + x;
        const int in_x = (int)x, in_y = (int)(line & 7u),
                  in_z = (int)((line >> 3u) & 7u);
        float bend[3] = {0.0f, 0.0f, 0.0f};
        for (unsigned axis = 0; axis < 3u; ++axis) {
            if (((word[cell] >> (2u * axis)) & 3u) != 0u) {
                continue;
            }
            const int dx = axis == 0u ? 1 : 0, dy = axis == 1u ? 1 : 0,
                      dz = axis == 2u ? 1 : 0;
            const unsigned down =
                fluid_reach(around, node, in_x - dx, in_y - dy, in_z - dz);
            const unsigned up =
                fluid_reach(around, node, in_x + dx, in_y + dy, in_z + dz);
            if (down == AIR_NONE || up == AIR_NONE) {
                continue;
            }
            for (unsigned c = 0; c < 3u; ++c) {
                const unsigned base = stride * c;
                bend[c] += fmath::abs(value[base + down] -
                                      2.0f * value[base + cell] + value[base + up]);
            }
        }
        sum += bend[0] * bend[0] + bend[1] * bend[1] + bend[2] * bend[2];
    }
    lines[line] = sum;
}

// `still` is the least scale: under it there is no flow to refine for.
[[seam::entry(node)]]
[[seam::device_fn]] inline void
fluid_leaf_loss(const float *lines, const float *scale, float *loss, float still,
                unsigned node) {
    float sum = 0.0f;
    for (unsigned line = 64u * node; line < 64u * node + 64u; ++line) {
        sum += lines[line];
    }
    loss[node] = 0.125f * fmath::div(fmath::sqrt(sum * 0.001953125f),
                                     fmath::max(scale[0], still));
}

// A leaf's requests: its children where it loses more than `bar`, and otherwise the
// coarsest block over it that would lose less than half of that. The loss grows
// four times a level, so one look can join many levels. The half keeps a block from
// being split and joined in turn. No block is asked for under level `least`.
//
// THE FLOW ARRIVES IN CELLS THAT ARE READY. A leaf does not ask where it is but
// where its air will be at the next look, `ahead` seconds over a finest cell from
// now: eight requests, one a corner of the leaf moved with its `mean` velocity. The
// corners are drawn in by one of the leaf's cells, so air that goes no further asks
// for no more than the leaf itself.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void
fluid_leaf_ask(const unsigned *level, const unsigned *coord, const float *mean,
               const float *loss, unsigned *request, float bar, float ahead,
               unsigned least, unsigned top, unsigned slot) {
    const unsigned node = slot / 8u;
    unsigned scale = level[node];
    float lost = loss[node];
    request[2u * slot] = AIR_NONE;
    request[2u * slot + 1u] = 0u;
    if (lost > bar) {
        scale = scale > 0u ? scale - 1u : 0u;
    } else {
        lost *= 8.0f;
        while (scale < top && lost <= bar) {
            ++scale;
            lost *= 4.0f;
        }
    }
    scale = scale < least ? least : scale;
    if (scale >= top) {
        return;
    }
    const float size = fluid_size(level[node]);
    const float side = (float)(8u << top);
    unsigned at[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const float place = size * (8.0f * (float)coord[3u * node + k] +
                                    (((slot >> k) & 1u) != 0u ? 7.0f : 1.0f)) +
                            ahead * mean[3u * node + k];
        if (!(place >= 0.0f && place < side)) {
            return;
        }
        at[k] = (unsigned)fluid_floor(place) >> (3u + scale);
    }
    request[2u * slot] = scale;
    request[2u * slot + 1u] = fluid_key(at[0], at[1], at[2]);
}

// The whole domain at level `scale` or finer: one request a block over it.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_even_ask(unsigned *request, unsigned first,
                                               unsigned scale, unsigned slot) {
    request[2u * (first + slot)] = scale;
    request[2u * (first + slot) + 1u] = 8u * slot;
}
