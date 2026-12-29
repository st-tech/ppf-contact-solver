// File: fluid_report.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// What the log says of the air.

#pragma once

#include "fluid_grid.kernel.cpp"

// A leaf's largest speed. One that is not a number stays, so the fold sees it.
[[seam::entry(node)]]
[[seam::device_fn]] inline void fluid_speed_node(const float *value,
                                                 float *fastest, unsigned stride,
                                                 unsigned node) {
    float most = 0.0f;
    for (unsigned local = 0; local < AIR_CELLS; ++local) {
        const unsigned cell = AIR_CELLS * node + local;
        float square = 0.0f;
        for (unsigned c = 0; c < 3u; ++c) {
            const float v = value[stride * c + cell];
            square += v * v;
        }
        most = square > most || square != square ? square : most;
    }
    fastest[node] = fmath::sqrt(most);
}
