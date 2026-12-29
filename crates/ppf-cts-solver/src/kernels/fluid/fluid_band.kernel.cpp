// File: fluid_band.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The band: the cut cells alone, solved with the true coupling around the cycle.
//
// WHAT THE CYCLE MISSES. It gives every blocked face a link of its own, as stiff
// as a push on the whole sheet around it finds it. But the faces see the sheet's
// mean over about a cell, so a pressure that alternates from face to face hardly
// moves it, and there the link is too stiff by as much as the sheet is light.
// Such pressures live in the cut cells, so a few steps of Chebyshev's iteration
// there, with the operator itself, take them out. They run before the cycle and
// after it, which keeps the whole symmetric.
//
// ITS SCALE. A row's diagonal here is half the sum of the row's sizes, so the
// scaled operator lies in (0, 2] whatever the surface weighs, and no estimate of
// its largest value is needed. Each round is then a contraction, and the whole
// stays positive.

#pragma once

#include "fluid_pressure.kernel.cpp"

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_band_cell(const unsigned *word,
                                                const unsigned *cut,
                                                unsigned *band, unsigned cell) {
    if ((word[cell] & AIR_CUT) != 0u) {
        band[cut[cell]] = cell;
    }
}

// A cut cell's scale, and how much of it is the surface's against its open links.
// A cell with no open face is measured against one.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_band_scale(
    const unsigned *band, const unsigned *level, const unsigned *side_kind,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const float *ease, float *scale, float *lightness, float store, unsigned slot) {
    const unsigned cell = band[slot];
    const unsigned node = cell / AIR_CELLS;
    const float size = fluid_size(level[node]);
    float open = store * size * size * size, gives = 0.0f;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const unsigned at = fluid_axis_coord(cell % AIR_CELLS, dir / 2u);
        const bool inside = (dir & 1u) != 0u ? at < 7u : at > 0u;
        const unsigned kind = inside ? (unsigned)AIR_SAME
                                     : side_kind[6u * node + dir];
        if (fluid_is_blocked(word[cell], dir)) {
            const float give = ease[cut_face[6u * slot + dir]];
            gives += kind == AIR_COARSE ? 0.25f * give : give;
        } else {
            const float weight = kind == AIR_SAME     ? size
                                 : kind == AIR_COARSE ? 0.66666667f * size
                                 : kind == AIR_FINE   ? 1.33333333f * size
                                                      : 2.0f * size;
            open += weight * fluid_open_part(word, cut, cut_face, cell, dir);
        }
    }
    scale[slot] = open + gives;
    lightness[slot] = fmath::div(gives, fmath::max(open, size));
}

// The first step from `z`, and what it leaves to solve. `fresh` says `z` is zero.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_band_first(
    const unsigned *band, const unsigned *level, const unsigned *coord,
    const unsigned *side_kind, const unsigned *side_node, const unsigned *word,
    const unsigned *cut, const unsigned *cut_face, const float *speed,
    const float *scale, const float *b, const float *z, float *rest, float *sum,
    float *wave, float store, float gain, unsigned fresh, unsigned slot) {
    const unsigned cell = band[slot];
    float left = b[cell];
    if (fresh == 0u) {
        left -= fluid_coupled_row(level, coord, side_kind, side_node, word, cut,
                                  cut_face, speed, z, store, cell);
    }
    rest[slot] = left;
    sum[slot] = gain * fmath::div(left, scale[slot]);
    wave[cell] = sum[slot];
}

// One more step. `wave` is the last one, zero off the band.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_band_step(
    const unsigned *band, const unsigned *level, const unsigned *coord,
    const unsigned *side_kind, const unsigned *side_node, const unsigned *word,
    const unsigned *cut, const unsigned *cut_face, const float *speed,
    const float *scale, float *rest, float *sum, const float *wave, float *next,
    float store, float keep, float gain, unsigned slot) {
    const unsigned cell = band[slot];
    rest[slot] -= fluid_coupled_row(level, coord, side_kind, side_node, word, cut,
                                    cut_face, speed, wave, store, cell);
    next[cell] = keep * wave[cell] + gain * fmath::div(rest[slot], scale[slot]);
    sum[slot] += next[cell];
}

[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_band_put(const unsigned *band,
                                               const float *sum, float *z,
                                               unsigned slot) {
    z[band[slot]] = sum[slot];
}

[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_band_add(const unsigned *band,
                                               const float *sum, float *z,
                                               unsigned slot) {
    z[band[slot]] += sum[slot];
}

// What `x` leaves of `b`, in every cell.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_left_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const float *speed, const float *b,
    const float *x, float *r, float store, unsigned cell) {
    r[cell] = b[cell] - fluid_coupled_row(level, coord, side_kind, side_node,
                                          word, cut, cut_face, speed, x, store,
                                          cell);
}
