// File: fluid_ask.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The blocks triangles of any size need, walked from the root down, so that a
// large triangle costs what it asks for and not its whole box.

#pragma once

#include "fluid_refine.kernel.cpp"

// The next block of the walk below, past everything under this one. False at the
// end.
[[seam::device_fn]] inline bool fluid_ask_past(unsigned top,
                                               [[seam::thread]] unsigned &level,
                                               [[seam::thread]] unsigned &key) {
    while (level < top && (key & 7u) == 7u) {
        key >>= 3u;
        ++level;
    }
    if (level >= top) {
        return false;
    }
    ++key;
    return true;
}

// Whether a block is within `margin` finest cells of a triangle.
[[seam::device_fn]] inline bool fluid_ask_meets(
    const unsigned *triangle, const float *pose, unsigned tri, float origin_x,
    float origin_y, float origin_z, float cell, float margin, unsigned level,
    unsigned key) {
    const float origin[3] = {origin_x, origin_y, origin_z};
    const float block = 8.0f * fluid_size(level);
    int at[3];
    for (unsigned k = 0; k < 3u; ++k) {
        at[k] = (int)fluid_gather_bits(key >> k);
        const float a = pose[3u * triangle[3u * tri] + k];
        const float b = pose[3u * triangle[3u * tri + 1u] + k];
        const float c = pose[3u * triangle[3u * tri + 2u] + k];
        const float low =
            fmath::div(fmath::min(a, fmath::min(b, c)) - origin[k], cell);
        const float high =
            fmath::div(fmath::max(a, fmath::max(b, c)) - origin[k], cell);
        if (high + margin < block * (float)at[k] ||
            low - margin > block * (float)(at[k] + 1)) {
            return false;
        }
    }
    return fluid_block_meets(triangle, pose, tri, origin_x, origin_y, origin_z,
                             cell, margin, level, at[0], at[1], at[2]);
}

// The blocks of level `scale` near a triangle of any size, found from the root
// down so that a large one costs what it asks for: counted, then written.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_wide_ask_count(
    const unsigned *triangle, const float *pose, unsigned *asks, float origin_x,
    float origin_y, float origin_z, float cell, float margin, unsigned top,
    unsigned scale, unsigned tri) {
    unsigned found = 0u, level = top, key = 0u;
    bool more = true;
    while (more) {
        const bool meets = fluid_ask_meets(triangle, pose, tri, origin_x, origin_y,
                                           origin_z, cell, margin, level, key);
        if (meets && level > scale) {
            --level;
            key <<= 3u;
            continue;
        }
        found += meets ? 1u : 0u;
        more = fluid_ask_past(top, level, key);
    }
    asks[tri] = found;
}

[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_wide_ask_fill(
    const unsigned *triangle, const float *pose, const unsigned *asks,
    unsigned *request, unsigned first, float origin_x, float origin_y,
    float origin_z, float cell, float margin, unsigned top, unsigned scale,
    unsigned tri) {
    unsigned slot = first + asks[tri], level = top, key = 0u;
    bool more = true;
    while (more) {
        const bool meets = fluid_ask_meets(triangle, pose, tri, origin_x, origin_y,
                                           origin_z, cell, margin, level, key);
        if (meets && level > scale) {
            --level;
            key <<= 3u;
            continue;
        }
        if (meets) {
            request[2u * slot] = scale;
            request[2u * slot + 1u] = key;
            ++slot;
        }
        more = fluid_ask_past(top, level, key);
    }
}
