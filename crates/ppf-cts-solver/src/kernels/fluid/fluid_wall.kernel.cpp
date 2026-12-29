// File: fluid_wall.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Colliders at rest on the fluid grid. Their triangles are cut with the cloth's,
// at whatever cells the tree has there, so the tree may grow finer beside one: a
// cell that was cut then has small ones on both sides of the collider.

#pragma once

#include "fluid_advect.kernel.cpp"

// How many levels finer a leaf near a sheet is than the last tree was there.
[[seam::entry(node)]]
[[seam::device_fn]] inline void fluid_level_gain(
    const unsigned *level, const unsigned *coord, const unsigned *near_sheet,
    const unsigned *old_child, float *gain, unsigned root, unsigned leaves,
    unsigned top, unsigned node) {
    gain[node] = 0.0f;
    if (near_sheet[node] == 0u) {
        return;
    }
    FluidSpot middle;
    for (unsigned k = 0; k < 3u; ++k) {
        middle.whole[k] =
            (int)((8u * coord[3u * node + k] + 4u) << level[node]);
        middle.part[k] = 0.0f;
    }
    float at[3];
    unsigned found = 0u;
    if (fluid_locate(old_child, root, leaves, top, middle, at, found) !=
            AIR_NONE &&
        found > level[node]) {
        gain[node] = (float)(found - level[node]);
    }
}
