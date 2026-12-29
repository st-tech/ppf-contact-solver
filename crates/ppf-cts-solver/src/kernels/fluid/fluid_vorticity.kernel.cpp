// File: fluid_vorticity.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Vorticity confinement: gives small eddies back the spin the grid takes.
//
// THE PUSH IS A CURL, the form of Steinhoff et al. (2003): dt curl(A), with A
// along the vorticity w. A curl is an exchange across faces: what one cell gets its
// neighbor gives, so the air as a whole is not pushed. The faces of a sheet pass
// nothing, and no difference reads across one.
//
// THE SIZE is what the cell lost. The air is carried by interpolation, which wears
// it along each axis by the part f of a cell it moved there. With q = f (1 - f) and
// d the differences to the neighbor cells, a step of the cubic one takes
// (3/8) q^2 |d^2 u|^2  of a cell's energy, and beside a sheet the linear one takes
// (1/2) q |d u|^2.  With the sum over the axes of the lesser, as  L |w|^2,  A dt is
// strength L W,  and gives  strength L W |w|  back. W is the harmonic mean of |w|
// over the cell and its neighbors, or the cell's own if that is less, so an eddy is
// held together and not grown at its rim, and no cell gets back more than it lost:
// the strength is the share, whatever the cell size and the step, and at 1 the push
// still adds no energy.

#pragma once

#include "fluid_grid.kernel.cpp"

[[seam::device_fn]] inline float
fluid_swirl_size(const float *swirl, unsigned stride, unsigned cell) {
    const float x = swirl[cell], y = swirl[stride + cell],
                z = swirl[2u * stride + cell];
    return fmath::sqrt(x * x + y * y + z * z);
}

// The curl of the velocity, and in a fourth channel L over the cell's square. Along
// each axis the slope is the mean of the two sides', or the one side's that is
// open. `size` is the finest cell.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_swirl_cell(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const float *value,
    float *swirl, unsigned stride, unsigned width, float size, float dt,
    unsigned cell) {
    const float inverse =
        fmath::div(1.0f, size * fluid_size(level[cell / AIR_CELLS]));
    float slope[9], bend[9];
    for (unsigned axis = 0; axis < 3u; ++axis) {
        float sum[3] = {0.0f, 0.0f, 0.0f}, turn[3] = {0.0f, 0.0f, 0.0f};
        float sides = 0.0f;
        for (unsigned up = 0; up < 2u; ++up) {
            const unsigned dir = 2u * axis + up;
            if (((word[cell] >> dir) & 1u) != 0u) {
                continue;
            }
            const FluidFace face =
                fluid_face(coord, side_kind, side_node, cell, dir);
            if (face.kind == AIR_EDGE) {
                continue;
            }
            // The two centers are 1, 1.5 or 0.75 of this cell apart.
            const float reach = face.kind == AIR_SAME     ? 1.0f
                                : face.kind == AIR_COARSE ? 0.66666667f
                                                          : 1.33333333f;
            const float sign = up != 0u ? reach : -reach;
            for (unsigned c = 0; c < 3u; ++c) {
                const float *v = value + stride * c;
                const float mine =
                    face.kind == AIR_COARSE ? fluid_quad_mean(v, face) : v[cell];
                const float other =
                    face.kind == AIR_FINE ? fluid_quad_mean(v, face) : v[face.other];
                sum[c] += sign * (other - mine);
                turn[c] += reach * (other - mine);
            }
            sides += 1.0f;
        }
        const float share = sides > 1.0f ? 0.5f * inverse : inverse;
        for (unsigned c = 0; c < 3u; ++c) {
            slope[3u * axis + c] = share * sum[c];
            bend[3u * axis + c] = sides > 1.0f ? inverse * turn[c] : 0.0f;
        }
    }
    swirl[cell] = slope[3u * 1u + 2u] - slope[3u * 2u + 1u];
    swirl[width + cell] = slope[3u * 2u + 0u] - slope[3u * 0u + 2u];
    swirl[2u * width + cell] = slope[3u * 0u + 1u] - slope[3u * 1u + 0u];
    float lost = 0.0f, most = 0.0f;
    for (unsigned axis = 0; axis < 3u; ++axis) {
        const float gone = fmath::abs(value[stride * axis + cell]) * dt * inverse;
        // Past any speed that counts there is no part of a cell left to tell.
        const float part = gone < 1.0e6f ? gone - (float)(unsigned)gone : 0.0f;
        const float spread = 0.5f * part * (1.0f - part);
        [[seam::thread]] const float *a = slope + 3u * axis;
        [[seam::thread]] const float *b = bend + 3u * axis;
        lost += spread * fmath::min(a[0] * a[0] + a[1] * a[1] + a[2] * a[2],
                                    1.5f * spread *
                                        (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
        most = fmath::max(most, spread);
    }
    const float own = fluid_swirl_size(swirl, width, cell);
    // Where the air is stretched more than turned the curl cannot give it back.
    swirl[3u * width + cell] =
        lost < most * own * own ? fmath::div(lost, own * own) : most;
}

// A, times dt.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_swirl_hold(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const float *swirl,
    float *hold, unsigned width, float size, float strength, unsigned cell) {
    const float own = fluid_swirl_size(swirl, width, cell);
    for (unsigned k = 0; k < 3u; ++k) {
        hold[width * k + cell] = 0.0f;
    }
    if (!(own > 0.0f)) {
        return;
    }
    float sum = fmath::div(1.0f, own);
    float members = 1.0f;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (((word[cell] >> dir) & 1u) != 0u) {
            continue;
        }
        const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
        if (face.kind == AIR_EDGE) {
            continue;
        }
        float other = 0.0f;
        if (face.kind == AIR_FINE) {
            for (unsigned k = 0; k < 4u; ++k) {
                other += 0.25f * fluid_swirl_size(swirl, width, face.quad[k]);
            }
        } else {
            other = fluid_swirl_size(swirl, width, face.other);
        }
        if (!(other > 0.0f)) {
            return;
        }
        sum += fmath::div(1.0f, other);
        members += 1.0f;
    }
    const float mean = fmath::min(own, fmath::div(members, sum));
    const float h = size * fluid_size(level[cell / AIR_CELLS]);
    const float amount = strength * h * h * swirl[3u * width + cell] * mean;
    const float scale = fmath::div(amount, own);
    for (unsigned k = 0; k < 3u; ++k) {
        hold[width * k + cell] = scale * swirl[width * k + cell];
    }
}

// The push: over the open faces, the face's normal cross the A of the face.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_swirl_push(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const float *hold,
    float *value, unsigned stride, unsigned width, float size, unsigned cell) {
    const float inverse =
        fmath::div(1.0f, size * fluid_size(level[cell / AIR_CELLS]));
    float push[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (((word[cell] >> dir) & 1u) != 0u) {
            continue;
        }
        const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
        if (face.kind == AIR_EDGE) {
            continue;
        }
        const unsigned axis = dir / 2u;
        const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
        float at[3];
        for (unsigned k = 0; k < 3u; ++k) {
            const float *a = hold + width * k;
            const float mine =
                face.kind == AIR_COARSE ? fluid_quad_mean(a, face) : a[cell];
            const float other =
                face.kind == AIR_FINE ? fluid_quad_mean(a, face) : a[face.other];
            at[k] = 0.5f * (mine + other);
        }
        const float sign = (dir & 1u) != 0u ? inverse : -inverse;
        push[s] -= sign * at[t];
        push[t] += sign * at[s];
    }
    for (unsigned k = 0; k < 3u; ++k) {
        value[stride * k + cell] += push[k];
    }
}
