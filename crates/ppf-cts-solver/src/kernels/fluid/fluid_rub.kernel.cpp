// File: fluid_rub.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The friction of the air on a surface.
//
// The air slides past a surface in a layer far thinner than a cell, so its stress is
// taken from the speed at the cell's center by the law of the wall: in the layer
// where only the viscosity acts the speed grows with the distance y, above it as
// y^(1/7), which by Blasius' law of friction is
//     stress = 0.0225 density u^2 (viscosity / (u y))^(1/4).
// The larger of the two is the right one on either side of where they meet. The law
// is that of a turbulent layer, and says nothing of where a layer leaves the surface.
//
// The surface gets what the air loses, to the last bit of the sum: both are worked
// out from the same numbers.

#pragma once

#include "fluid_beside.kernel.cpp"
#include "fluid_pressure.kernel.cpp"

// What of its slip past the surface at a blocked face a cell of velocity `u` would
// lose in a step, and that slip.
[[seam::device_fn]] inline float fluid_rub_side(
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_place, const float *hit_share, const unsigned *triangle,
    const float *pose, const float *motion, unsigned face, float width, float dt,
    float viscosity, [[seam::thread]] const float *u, [[seam::thread]] float *slip) {
    const unsigned axis = face_record[4u * face + 1u] / 2u;
    const unsigned first = face_record[4u * face + 2u];
    const unsigned end = first + face_record[4u * face + 3u];
    slip[0] = slip[1] = slip[2] = 0.0f;
    // The surface at one face is 1 / n_axis of it large, and the three axes share it
    // by the squares of the normal.
    float area = 0.0f;
    for (unsigned at = first; at < end; ++at) {
        const unsigned hit = run[at];
        const unsigned tri = hit_triangle[hit];
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        float n[3], w[3];
        fluid_triangle_normal(triangle, pose, tri, n);
        for (unsigned k = 0; k < 3u; ++k) {
            w[k] = u[k] - (1.0f - b1 - b2) * motion[3u * triangle[3u * tri] + k] -
                   b1 * motion[3u * triangle[3u * tri + 1u] + k] -
                   b2 * motion[3u * triangle[3u * tri + 2u] + k];
        }
        const float off = n[0] * w[0] + n[1] * w[1] + n[2] * w[2];
        for (unsigned k = 0; k < 3u; ++k) {
            slip[k] += hit_share[hit] * (w[k] - off * n[k]);
        }
        area += hit_share[hit] * fmath::abs(n[axis]);
    }
    const float speed =
        fmath::sqrt(slip[0] * slip[0] + slip[1] * slip[1] + slip[2] * slip[2]);
    const float still = fmath::div(viscosity, 0.5f * width);
    const float friction = 0.0225f;
    const float rough =
        friction * fmath::sqrt(speed) * fmath::sqrt(fmath::sqrt(speed * still));
    return fmath::div(fmath::max(still, rough) * dt * area, width);
}

// The sum of a cell's rates by its blocked faces, and of each times its slip.
[[seam::device_fn]] inline float fluid_rub_sum(
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_place, const float *hit_share, const unsigned *triangle,
    const float *pose, const float *motion, unsigned cell, float width, float dt,
    float viscosity, [[seam::thread]] const float *u, [[seam::thread]] float *loss) {
    loss[0] = loss[1] = loss[2] = 0.0f;
    float sum = 0.0f;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (!fluid_is_blocked(word[cell], dir)) {
            continue;
        }
        float slip[3];
        const float rate = fluid_rub_side(
            face_record, run, hit_triangle, hit_place, hit_share, triangle, pose,
            motion, cut_face[6u * cut[cell] + dir], width, dt, viscosity, u, slip);
        for (unsigned k = 0; k < 3u; ++k) {
            loss[k] += rate * slip[k];
        }
        sum += rate;
    }
    return sum;
}

// The corrected velocity with the friction in it. A solid's cells have none.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_rub_cell(
    const unsigned *level, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const unsigned *face_record, const unsigned *run,
    const unsigned *hit_triangle, const float *hit_place, const float *hit_share,
    const unsigned *triangle, const float *pose, const float *motion,
    const unsigned *full, const float *corrected, float *velocity, unsigned stride,
    unsigned solids, float unit, float dt, float viscosity, unsigned cell) {
    const float u[3] = {corrected[cell], corrected[stride + cell],
                        corrected[2u * stride + cell]};
    float loss[3] = {0.0f, 0.0f, 0.0f};
    float part = 1.0f;
    if ((word[cell] & 63u) != 0u && (solids == 0u || full[cell] == 0u)) {
        const float width = unit * fluid_size(level[cell / AIR_CELLS]);
        part = fmath::div(
            1.0f, 1.0f + fluid_rub_sum(word, cut, cut_face, face_record, run,
                                       hit_triangle, hit_place, hit_share, triangle,
                                       pose, motion, cell, width, dt, viscosity, u,
                                       loss));
    }
    for (unsigned k = 0; k < 3u; ++k) {
        velocity[stride * k + cell] = u[k] - part * loss[k];
    }
}

// What the cells on both sides of a blocked face lose by it: volume times velocity.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_rub_face(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *cut,
    const unsigned *cut_face, const unsigned *face_record, const unsigned *run,
    const unsigned *hit_triangle, const float *hit_place, const float *hit_share,
    const unsigned *triangle, const float *pose, const float *motion,
    const unsigned *full, const float *corrected, float *rub, unsigned stride,
    unsigned solids, float unit, float dt, float viscosity, unsigned face) {
    unsigned cells[5];
    fluid_face_cells(coord, side_kind, side_node, face_record, face, cells);
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned at = 0; at < 5u; ++at) {
        const unsigned cell = cells[at];
        if (cell == AIR_NONE || (solids != 0u && full[cell] != 0u)) {
            continue;
        }
        const float size = fluid_size(level[cell / AIR_CELLS]);
        const float u[3] = {corrected[cell], corrected[stride + cell],
                            corrected[2u * stride + cell]};
        float slip[3], loss[3];
        const float whole = fluid_rub_sum(
            word, cut, cut_face, face_record, run, hit_triangle, hit_place,
            hit_share, triangle, pose, motion, cell, unit * size, dt, viscosity, u,
            loss);
        const float rate = fluid_rub_side(
            face_record, run, hit_triangle, hit_place, hit_share, triangle, pose,
            motion, face, unit * size, dt, viscosity, u, slip);
        const float amount = fmath::div(size * size * size * rate, 1.0f + whole);
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += amount * slip[k];
        }
    }
    for (unsigned k = 0; k < 3u; ++k) {
        rub[3u * face + k] = sum[k];
    }
}

// That on the corners of the triangles that block the face.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_rub_triangle(
    const unsigned *pairs, const unsigned *hits, const unsigned *hit_face,
    const float *hit_place, const float *hit_share, const float *rub,
    float *corner, unsigned tri) {
    float sum[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned end = hits[pairs[tri + 1u]];
    for (unsigned hit = hits[pairs[tri]]; hit < end; ++hit) {
        const float *force = rub + 3u * hit_face[hit];
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        for (unsigned k = 0; k < 3u; ++k) {
            const float part = hit_share[hit] * force[k];
            sum[k] += (1.0f - b1 - b2) * part;
            sum[3u + k] += b1 * part;
            sum[6u + k] += b2 * part;
        }
    }
    for (unsigned k = 0; k < 9u; ++k) {
        corner[9u * tri + k] = sum[k];
    }
}

// Added to what the air changed a vertex's velocity by.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_rub_vertex(const float *force,
                                                 const float *give, float *change,
                                                 float scale, unsigned vert) {
    for (unsigned k = 0; k < 3u; ++k) {
        change[3u * vert + k] += scale * give[vert] * force[3u * vert + k];
    }
}
