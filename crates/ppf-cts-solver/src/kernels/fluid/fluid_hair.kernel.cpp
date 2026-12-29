// File: fluid_hair.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Hair in the air. A strand is far thinner than a cell, so it blocks no face: the
// two exchange drag.
//
// THE EXCHANGE goes from points along the strands, `sample` here, to the eight
// cells around each. Every such weight is a damper between one cell and one hair
// vertex, and what it takes from one it gives to the other.
//
// IT IS IMPLICIT, with both masses in it. A vertex of mass m under a coefficient c
// (c is dt times the drag) answers an air that moves at u with the push
// m c / (m + c) (u - v), so it never passes the air. What the cells have left is a
// push C u - q a cell and axis, in units of the cell's mass: the air there is
// b = 1 + C times as heavy and drawn to q / C.
//
// WITH THE PRESSURE. The speed through an open face is
//     (mean u* + mean q + g) / mean b,
// u* being the cells' velocity before it and g what the pressure does to free
// air. So a face's weight in the pressure solve is divided by its mean b, which
// leaves the operator symmetric and positive, and a dense tuft resists the flow as
// a porous body does, however long the step. A cell then has the mean of its
// faces' final speeds, and what it was off their mean before is divided by its own
// b. Summed over the cells, the air's change is the pressure's push less exactly
// what the hair is given.
//
// THE DRAG of a length of cylinder: Sucker and Brauer's fit to measurements across
// it (Reynolds numbers of 1e-4 to 2e5), and along it half the viscous part, as for
// slow flow. Strands close together resist more than each alone: the viscous part
// is at least that of a field of fibers of the same solid fraction (Sangani and
// Acrivos 1982, Drummond and Tahir 1984).

#pragma once

#include "fluid_advect.kernel.cpp"
#include "fluid_beside.kernel.cpp"
#include "fluid_pocket.kernel.cpp"

// One, in the integers that sums over the strands are taken in.
[[seam::device_fn]] inline float fluid_hair_unit() { return 4294967296.0f; }

// The cell across a face, whether or not a sheet is between.
[[seam::device_fn]] inline unsigned
fluid_beyond(const unsigned *coord, const unsigned *side_kind,
             const unsigned *side_node, unsigned cell, unsigned dir,
             unsigned quarter) {
    const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
    if (face.kind == AIR_EDGE) {
        return cell;
    }
    return face.kind == AIR_FINE ? face.quad[quarter] : face.other;
}

[[seam::device_fn]] inline void
fluid_hair_point(const unsigned *segment, const float *along, const float *pose,
                 unsigned seg, unsigned sample, [[seam::thread]] float *x) {
    const float t = along[sample];
    for (unsigned k = 0; k < 3u; ++k) {
        x[k] = (1.0f - t) * pose[3u * segment[2u * seg] + k] +
               t * pose[3u * segment[2u * seg + 1u] + k];
    }
}

[[seam::device_fn]] inline FluidSpot
fluid_hair_spot([[seam::thread]] const float *x, float origin_x, float origin_y,
                float origin_z, float size) {
    const float origin[3] = {origin_x, origin_y, origin_z};
    FluidSpot spot;
    for (unsigned k = 0; k < 3u; ++k) {
        // Far outside is outside: an integer must still hold it.
        const float at = fmath::max(
            -1.0e6f, fmath::min(1.0e6f, fmath::div(x[k] - origin[k], size)));
        spot.whole[k] = fluid_floor(at);
        spot.part[k] = at - (float)spot.whole[k];
    }
    return spot;
}

// Whether a triangle lies between two points.
[[seam::device_fn]] inline bool
fluid_hair_parted(const unsigned *triangle, const float *pose, unsigned tri,
                  [[seam::thread]] const float *from,
                  [[seam::thread]] const float *to) {
    float e1[3], e2[3], way[3], off[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const float a = pose[3u * triangle[3u * tri] + k];
        e1[k] = pose[3u * triangle[3u * tri + 1u] + k] - a;
        e2[k] = pose[3u * triangle[3u * tri + 2u] + k] - a;
        way[k] = to[k] - from[k];
        off[k] = from[k] - a;
    }
    const float p[3] = {way[1] * e2[2] - way[2] * e2[1],
                        way[2] * e2[0] - way[0] * e2[2],
                        way[0] * e2[1] - way[1] * e2[0]};
    const float q[3] = {off[1] * e1[2] - off[2] * e1[1],
                        off[2] * e1[0] - off[0] * e1[2],
                        off[0] * e1[1] - off[1] * e1[0]};
    const float whole = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (whole == 0.0f) {
        return false;
    }
    const float b1 =
        fmath::div(off[0] * p[0] + off[1] * p[1] + off[2] * p[2], whole);
    const float b2 =
        fmath::div(way[0] * q[0] + way[1] * q[1] + way[2] * q[2], whole);
    const float at =
        fmath::div(e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2], whole);
    return b1 >= 0.0f && b2 >= 0.0f && b1 + b2 <= 1.0f && at >= 0.0f &&
           at <= 1.0f;
}

// Where a point meets the air: the eight cells around it with their trilinear
// weights, and a mark on their leaves. The first cell is AIR_NONE outside the
// domain.
//
// NEAR A SHEET a cell is on the side its center is on, which need not be the
// point's. The triangles that cross the lines between the eight centers tell: none
// may lie between the point and the cell the walk starts from, and that cell must be
// on the point's side of the crossing nearest to it. The heaviest such cell starts,
// and only cells it reaches through open faces take part.
[[seam::entry(sample)]]
[[seam::device_fn]] inline void fluid_hair_place(
    const unsigned *segment, const unsigned *owner, const float *along,
    const float *pose, const unsigned *level, const unsigned *coord,
    const unsigned *child, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const unsigned *face_record, const unsigned *run,
    const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *sheet_pose,
    const unsigned *near_sheet, unsigned *corner, float *weight,
    compute::atomic_uint_t *mark, unsigned root, unsigned leaves, unsigned top,
    float origin_x, float origin_y, float origin_z, float size,
    unsigned sample) {
    float x[3], at[3];
    fluid_hair_point(segment, along, pose, owner[sample], sample, x);
    const FluidSpot spot =
        fluid_hair_spot(x, origin_x, origin_y, origin_z, size);
    unsigned found = 0u;
    const unsigned node = fluid_locate(child, root, leaves, top, spot, at, found);
    if (node == AIR_NONE) {
        for (unsigned k = 0; k < 8u; ++k) {
            corner[8u * sample + k] = AIR_NONE;
            weight[8u * sample + k] = 0.0f;
        }
        return;
    }
    const unsigned home = fluid_cell_at(node, at);
    unsigned dir[3], bit[3], cell[8];
    float far[3], share[8];
    for (unsigned k = 0; k < 3u; ++k) {
        const float inside =
            at[k] - (float)fluid_axis_coord(home % AIR_CELLS, k) - 0.5f;
        bit[k] = inside >= 0.0f ? 1u : 0u;
        dir[k] = 2u * k + bit[k];
        far[k] = fmath::min(0.5f, fmath::abs(inside));
    }
    cell[0] = home;
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned quarter = bit[(k + 1u) % 3u] + 2u * bit[(k + 2u) % 3u];
        for (unsigned c = 0; c < (1u << k); ++c) {
            cell[c + (1u << k)] = fluid_beyond(coord, side_kind, side_node,
                                               cell[c], dir[k], quarter);
        }
    }
    for (unsigned k = 0; k < 8u; ++k) {
        share[k] = ((k & 1u) != 0u ? far[0] : 1.0f - far[0]) *
                   ((k & 2u) != 0u ? far[1] : 1.0f - far[1]) *
                   ((k & 4u) != 0u ? far[2] : 1.0f - far[2]);
    }
    if (near_sheet[node] != 0u) {
        float nearest = 1.0e30f, normal[3] = {0.0f, 0.0f, 0.0f};
        float on[3] = {0.0f, 0.0f, 0.0f};
        float center[24];
        for (unsigned k = 0; k < 8u; ++k) {
            fluid_cell_center(level, coord, cell[k], origin_x, origin_y,
                              origin_z, size, center + 3u * k);
        }
        unsigned parted = 0u;
        for (unsigned k = 0; k < 8u; ++k) {
            for (unsigned axis = 0; axis < 3u; ++axis) {
                if (((k >> axis) & 1u) != 0u ||
                    !fluid_is_blocked(word[cell[k]], dir[axis])) {
                    continue;
                }
                const unsigned face = cut_face[6u * cut[cell[k]] + dir[axis]];
                const unsigned first = face_record[4u * face + 2u];
                const unsigned end = first + face_record[4u * face + 3u];
                for (unsigned r = first; r < end; ++r) {
                    const unsigned hit = run[r];
                    const float b1 = hit_place[3u * hit];
                    const float b2 = hit_place[3u * hit + 1u];
                    const unsigned tri = hit_triangle[hit];
                    for (unsigned c = 0; c < 8u; ++c) {
                        if (((parted >> c) & 1u) == 0u &&
                            fluid_hair_parted(triangle, sheet_pose, tri, x,
                                              center + 3u * c)) {
                            parted |= 1u << c;
                        }
                    }
                    float p[3], square = 0.0f;
                    for (unsigned a = 0; a < 3u; ++a) {
                        p[a] = (1.0f - b1 - b2) *
                                   sheet_pose[3u * triangle[3u * tri] + a] +
                               b1 * sheet_pose[3u * triangle[3u * tri + 1u] + a] +
                               b2 * sheet_pose[3u * triangle[3u * tri + 2u] + a];
                        square += (x[a] - p[a]) * (x[a] - p[a]);
                    }
                    if (square < nearest) {
                        nearest = square;
                        fluid_triangle_normal(triangle, sheet_pose, tri, normal);
                        for (unsigned a = 0; a < 3u; ++a) {
                            on[a] = p[a];
                        }
                    }
                }
            }
        }
        float side = 0.0f;
        for (unsigned a = 0; a < 3u; ++a) {
            side += normal[a] * (x[a] - on[a]);
        }
        unsigned start = 0u;
        float best = -9.0f;
        for (unsigned k = 0; k < 8u; ++k) {
            float there = 0.0f;
            for (unsigned a = 0; a < 3u; ++a) {
                there += normal[a] * (center[3u * k + a] - on[a]);
            }
            const float fits = share[k] -
                               (((parted >> k) & 1u) != 0u ? 4.0f : 0.0f) -
                               (side * there < 0.0f ? 2.0f : 0.0f);
            if (fits > best) {
                best = fits;
                start = k;
            }
        }
        unsigned reached = 1u << start;
        for (unsigned pass = 0; pass < 7u; ++pass) {
            for (unsigned k = 0; k < 8u; ++k) {
                if (((reached >> k) & 1u) == 0u) {
                    continue;
                }
                for (unsigned axis = 0; axis < 3u; ++axis) {
                    const unsigned way = dir[axis] ^ ((k >> axis) & 1u);
                    if (!fluid_is_blocked(word[cell[k]], way)) {
                        reached |= 1u << (k ^ (1u << axis));
                    }
                }
            }
        }
        float sum = 0.0f;
        for (unsigned k = 0; k < 8u; ++k) {
            share[k] = ((reached >> k) & 1u) != 0u ? share[k] : 0.0f;
            sum += share[k];
        }
        for (unsigned k = 0; k < 8u; ++k) {
            share[k] = sum > 1.0e-6f ? fmath::div(share[k], sum)
                                     : (k == start ? 1.0f : 0.0f);
        }
    }
    for (unsigned k = 0; k < 8u; ++k) {
        corner[8u * sample + k] = cell[k];
        weight[8u * sample + k] = share[k];
        compute::atomic_store(mark + cell[k] / AIR_CELLS, 1u);
    }
}

// A point inside a solid is in no air. Its corners are all on its own side of the
// surface, so all are full.
[[seam::entry(sample)]]
[[seam::device_fn]] inline void
fluid_hair_leave(const unsigned *full, const unsigned *corner, float *weight,
                 unsigned sample) {
    if (corner[8u * sample] == AIR_NONE) {
        return;
    }
    for (unsigned k = 8u * sample; k < 8u * sample + 8u; ++k) {
        weight[k] = full[corner[k]] != 0u ? 0.0f : weight[k];
    }
}

// A leaf keeps the hair's numbers when a strand reaches it or a leaf across one of
// its sides.
[[seam::entry(leaf)]]
[[seam::device_fn]] inline void
fluid_hair_leaf(const unsigned *mark, const unsigned *side_kind,
                const unsigned *side_node, unsigned *place, unsigned leaf) {
    unsigned any = mark[leaf];
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const unsigned kind = side_kind[6u * leaf + dir];
        const unsigned many = kind == AIR_EDGE ? 0u : (kind == AIR_FINE ? 4u : 1u);
        for (unsigned k = 0; k < many; ++k) {
            any |= mark[side_node[24u * leaf + 4u * dir + k]];
        }
    }
    place[leaf] = any != 0u ? 1u : 0u;
}

[[seam::entry(leaf)]]
[[seam::device_fn]] inline void
fluid_hair_home(const unsigned *place, unsigned *home, unsigned leaf) {
    if (place[leaf + 1u] != place[leaf]) {
        home[place[leaf]] = leaf;
    }
}

// The solid's volume over a cell's.
[[seam::entry(sample)]]
[[seam::device_fn]] inline void fluid_hair_fill(
    const unsigned *owner, const float *length, const float *thick,
    const float *strands, const unsigned *corner, const float *weight,
    const unsigned *level, const unsigned *place, compute::atomic_uint_t *sum,
    float size, unsigned sample) {
    const unsigned seg = owner[sample];
    if (corner[8u * sample] == AIR_NONE) {
        return;
    }
    const float d = fmath::div(thick[seg], size);
    const float solid = strands[seg] * 0.78539816f * d * d *
                        fmath::div(length[sample], size);
    for (unsigned k = 0; k < 8u; ++k) {
        const unsigned cell = corner[8u * sample + k];
        const float wide = fluid_size(level[cell / AIR_CELLS]);
        fluid_long_add(sum, 2u * fluid_hair_slot(place, cell),
                       fluid_hair_unit() *
                           fmath::div(weight[8u * sample + k] * solid,
                                      wide * wide * wide));
    }
}

[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_hair_value(const unsigned *sum,
                                                 float *value, unsigned slot) {
    value[slot] = fluid_long_value(sum[2u * slot], sum[2u * slot + 1u]) *
                  2.3283064365386963e-10f;
}

// The air's velocity at a point of a strand.
[[seam::device_fn]] inline void
fluid_hair_read(const unsigned *corner, const float *weight,
                const float *velocity, unsigned stride, float wind_x,
                float wind_y, float wind_z, unsigned sample,
                [[seam::thread]] float *u) {
    if (corner[8u * sample] == AIR_NONE) {
        u[0] = wind_x;
        u[1] = wind_y;
        u[2] = wind_z;
        return;
    }
    for (unsigned axis = 0; axis < 3u; ++axis) {
        u[axis] = 0.0f;
        for (unsigned k = 0; k < 8u; ++k) {
            u[axis] += weight[8u * sample + k] *
                       velocity[stride * axis + corner[8u * sample + k]];
        }
    }
}

// The drag on a length of one strand over the speed `w` past it: `across` and
// `along` the strand. `fraction` is the solid fraction of the others around it.
struct FluidHairDrag {
    float across;
    float along;
};

[[seam::device_fn]] inline FluidHairDrag
fluid_hair_drag(float w, float w_across, float thick, float density,
                float viscosity, float fraction) {
    const float re = fmath::max(
        1.0e-4f, fmath::div(density * w * thick, viscosity));
    const float alone = viscosity * (3.4f * fmath::exp(0.11f * fmath::log(re)) +
                                     0.98f * fmath::sqrt(re));
    float viscous = alone;
    if (fraction > 0.0f) {
        const float f = fmath::min(0.5f, fraction);
        const float room = -0.5f * fmath::log(f) - 0.738f +
                           f * (1.0f - f * (0.887f - 2.038f * f));
        viscous = fmath::max(alone, fmath::div(12.5663706f * viscosity, room));
    }
    const float shape =
        1.18f - fmath::div(4.0e-4f * re, 1.0f + 3.64e-7f * re * re);
    FluidHairDrag drag;
    drag.across = viscous + 0.5f * density * thick * w_across * shape;
    drag.along = 0.5f * viscous;
    return drag;
}

// Each point's coefficient by axis, dt times the drag, and what the axes' own
// coefficients leave out. The drag's tensor K ties the axes together where a strand
// is slanted. Its rows' sizes D bound it, so D acts implicitly and the rest,
// (D - K) times the speed known, goes with it: in a steady flow the two make K, and
// on the way there neither side can pass the other.
//
// THE SPEED KNOWN is the one expected at the step's end. A first pass takes the
// strand's before the air's push, `held` 0, and a second what is left of it by the
// drag of the first.
//
// A LONE STRAND READS ITS OWN WAKE: the cells around it hold the air it has slowed.
// In a steady wind they lack 0.12 of the strand's drag over the wind's dynamic
// pressure on a cell, measured for diameters of 0.016 to 1 cell, so that part is
// added to the speed again.
[[seam::entry(sample)]]
[[seam::device_fn]] inline void fluid_hair_pull(
    const unsigned *segment, const unsigned *owner, const float *along,
    const float *length, const float *thick, const float *strands,
    const float *pose, const float *moving, const unsigned *corner,
    const float *weight, const unsigned *level, const unsigned *place,
    const float *filled, const float *velocity, const float *hold, float *pull,
    float *lag, unsigned held, unsigned stride, float wind_x, float wind_y, float wind_z, float density,
    float viscosity, float size, float dt, unsigned sample) {
    const unsigned seg = owner[sample];
    const unsigned a = segment[2u * seg], b = segment[2u * seg + 1u];
    const float t = along[sample];
    float u[3], w[3], way[3];
    fluid_hair_read(corner, weight, velocity, stride, wind_x, wind_y, wind_z,
                    sample, u);
    float square = 0.0f, reach = 0.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        const float left_a = held != 0u ? hold[3u * a + k] : 1.0f;
        const float left_b = held != 0u ? hold[3u * b + k] : 1.0f;
        w[k] = (1.0f - t) * left_a * (u[k] - moving[3u * a + k]) +
               t * left_b * (u[k] - moving[3u * b + k]);
        way[k] = pose[3u * b + k] - pose[3u * a + k];
        square += w[k] * w[k];
        reach += way[k] * way[k];
    }
    const float inverse =
        reach > 0.0f ? fmath::div(1.0f, fmath::sqrt(reach)) : 0.0f;
    float slide = 0.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        way[k] *= inverse;
        slide += way[k] * w[k];
    }
    float fraction = 0.0f, wide = 0.0f;
    if (corner[8u * sample] != AIR_NONE) {
        for (unsigned k = 0; k < 8u; ++k) {
            fraction += weight[8u * sample + k] *
                        filled[fluid_hair_slot(place, corner[8u * sample + k])];
        }
        // A strand is not its own neighbor.
        wide = size * fluid_size(level[corner[8u * sample] / AIR_CELLS]);
        const float d = fmath::div(thick[seg], wide);
        fraction -= 0.78539816f * d * d;
    }
    const float speed = fmath::sqrt(square);
    const float cross = fmath::sqrt(fmath::max(0.0f, square - slide * slide));
    FluidHairDrag drag = fluid_hair_drag(speed, cross, thick[seg], density,
                                         viscosity, fraction);
    if (wide > 0.0f && square > 0.0f) {
        const float lost = fmath::div(0.12f * drag.across * cross,
                                      0.5f * density * wide * square);
        const float more = fmath::div(1.0f, 1.0f - fmath::min(0.25f, lost));
        drag = fluid_hair_drag(more * speed, more * cross, thick[seg], density,
                               viscosity, fraction);
        drag.across *= more;
        drag.along *= more;
    }
    // Where every weight is 0 there is no air.
    float share = corner[8u * sample] == AIR_NONE ? 1.0f : 0.0f;
    for (unsigned k = 0; share == 0.0f && k < 8u; ++k) {
        share = weight[8u * sample + k] > 0.0f ? 1.0f : 0.0f;
    }
    const float amount = share * dt * length[sample] * strands[seg];
    for (unsigned k = 0; k < 3u; ++k) {
        float row = 0.0f, whole = 0.0f;
        for (unsigned j = 0; j < 3u; ++j) {
            const float one = (k == j ? drag.across : 0.0f) -
                              (drag.across - drag.along) * way[k] * way[j];
            row += fmath::abs(one);
            whole += one * w[j];
        }
        pull[3u * sample + k] = amount * row;
        lag[3u * sample + k] = amount * (row * w[k] - whole);
    }
}

// How far a vertex holds against the air: 1 / (1 + c / m) by axis.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_hair_hold(
    const unsigned *point_offset, const unsigned *point, const float *along,
    const float *pull, const float *give, float *hold, unsigned vert) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned at = point_offset[vert]; at < point_offset[vert + 1u]; ++at) {
        const unsigned sample = point[at] / 2u;
        const float share =
            (point[at] & 1u) != 0u ? along[sample] : 1.0f - along[sample];
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += share * pull[3u * sample + k];
        }
    }
    for (unsigned k = 0; k < 3u; ++k) {
        hold[3u * vert + k] = fmath::div(1.0f, 1.0f + give[vert] * sum[k]);
    }
}

// What the strands do to the cells: C and q, six sums a cell. `mass` is a finest
// cell's.
[[seam::entry(sample)]]
[[seam::device_fn]] inline void fluid_hair_load(
    const unsigned *segment, const unsigned *owner, const float *along,
    const float *moving, const float *hold, const float *pull, const float *lag,
    const unsigned *corner, const float *weight, const unsigned *level,
    const unsigned *place, compute::atomic_uint_t *sum, float mass,
    unsigned sample) {
    if (corner[8u * sample] == AIR_NONE) {
        return;
    }
    const float t = along[sample];
    float load[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned end = 0; end < 2u; ++end) {
        const unsigned vert = segment[2u * owner[sample] + end];
        const float share = end != 0u ? t : 1.0f - t;
        for (unsigned k = 0; k < 3u; ++k) {
            const float part = share * hold[3u * vert + k];
            load[k] += part * pull[3u * sample + k];
            load[3u + k] += part * (pull[3u * sample + k] * moving[3u * vert + k] +
                                    lag[3u * sample + k]);
        }
    }
    for (unsigned k = 0; k < 8u; ++k) {
        const unsigned cell = corner[8u * sample + k];
        const float wide = fluid_size(level[cell / AIR_CELLS]);
        const float by =
            fluid_hair_unit() *
            fmath::div(weight[8u * sample + k], mass * wide * wide * wide);
        const unsigned slot = 12u * fluid_hair_slot(place, cell);
        for (unsigned c = 0; c < 6u; ++c) {
            fluid_long_add(sum, slot + 2u * c, by * load[c]);
        }
    }
}

// Its mean at an open face, taken as `fluid_open_speed` takes a velocity's, and the
// same from both sides.
[[seam::device_fn]] inline float
fluid_hair_mean(const unsigned *coord, const unsigned *side_kind,
                const unsigned *side_node, const unsigned *place,
                const float *load, unsigned cell, unsigned dir,
                unsigned which) {
    const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
    if (face.kind == AIR_EDGE) {
        return fluid_hair_at(place, load, cell, which);
    }
    if (face.kind == AIR_SAME) {
        return 0.5f * (fluid_hair_at(place, load, cell, which) +
                       fluid_hair_at(place, load, face.other, which));
    }
    const float quad =
        0.25f * ((fluid_hair_at(place, load, face.quad[0], which) +
                  fluid_hair_at(place, load, face.quad[1], which)) +
                 (fluid_hair_at(place, load, face.quad[2], which) +
                  fluid_hair_at(place, load, face.quad[3], which)));
    return 0.66666667f * quad +
           0.33333333f * fluid_hair_at(
                             place, load,
                             face.kind == AIR_COARSE ? face.other : cell, which);
}

// Mark the cells with hair at a face, and keep each open face's 1 / b where
// `fluid_open_part` finds it. A cell that no sheet cuts takes a row of its own past
// the cut cells', from `rows` on.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_hair_mark(
    const unsigned *home, const unsigned *place, const unsigned *coord,
    const unsigned *side_kind, const unsigned *side_node, const float *load,
    unsigned *word, unsigned *cut, unsigned *cut_face, unsigned rows,
    unsigned slot) {
    const unsigned cell =
        AIR_CELLS * home[slot / AIR_CELLS] + slot % AIR_CELLS;
    unsigned part[6];
    bool any = false;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        part[dir] = AIR_NONE;
        if (fluid_is_blocked(word[cell], dir)) {
            continue;
        }
        const float open = fmath::div(
            1.0f, 1.0f + fluid_hair_mean(coord, side_kind, side_node, place,
                                         load, cell, dir, dir / 2u));
        if (open < 1.0f) {
            part[dir] = (unsigned)fmath::max(1.0f, open * fluid_hair_unit());
        }
        any = any || part[dir] != AIR_NONE;
    }
    for (unsigned k = 0; k < 6u; ++k) {
        any = any || load[6u * slot + k] != 0.0f;
    }
    if (!any) {
        return;
    }
    if ((word[cell] & AIR_CUT) == 0u) {
        cut[cell] = rows + slot;
    }
    word[cell] |= AIR_HAIR;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (!fluid_is_blocked(word[cell], dir)) {
            cut_face[6u * cut[cell] + dir] = part[dir];
        }
    }
}

// The speed through an open face near hair before the pressure acts.
[[seam::device_fn]] inline float fluid_hair_speed(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *place, const float *load, const float *velocity,
    unsigned stride, float part, unsigned cell, unsigned dir) {
    const float drawn = fluid_hair_mean(coord, side_kind, side_node, place, load,
                                        cell, dir, 3u + dir / 2u);
    return part * (fluid_open_speed(coord, side_kind, side_node,
                                    velocity + stride * (dir / 2u), cell, dir) +
                   drawn);
}

// The right side near hair: the faces' speeds with the drag on them in place of
// those without.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_hair_inflow(
    const unsigned *home, const unsigned *place, const unsigned *level,
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const float *load, const float *velocity, float *b, unsigned stride,
    unsigned slot) {
    const unsigned cell =
        AIR_CELLS * home[slot / AIR_CELLS] + slot % AIR_CELLS;
    if ((word[cell] & AIR_HAIR) == 0u) {
        return;
    }
    const float size = fluid_size(level[cell / AIR_CELLS]);
    float sum = 0.0f;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (fluid_is_blocked(word[cell], dir)) {
            continue;
        }
        const float free =
            fluid_open_speed(coord, side_kind, side_node,
                             velocity + stride * (dir / 2u), cell, dir);
        const float now = fluid_hair_speed(
            coord, side_kind, side_node, place, load, velocity, stride,
            fluid_open_part(word, cut, cut_face, cell, dir), cell, dir);
        sum += (dir & 1u) != 0u ? free - now : now - free;
    }
    b[cell] += size * size * sum;
}

// The same rows for the closed cells' rule, whose blocked faces are already there.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void
fluid_hair_side(const unsigned *home, const unsigned *word, const unsigned *cut,
                const unsigned *cut_face, unsigned *cut_side, unsigned slot) {
    const unsigned cell =
        AIR_CELLS * home[slot / AIR_CELLS] + slot % AIR_CELLS;
    for (unsigned dir = 0; (word[cell] & AIR_HAIR) != 0u && dir < 6u; ++dir) {
        if (!fluid_is_blocked(word[cell], dir)) {
            cut_side[6u * cut[cell] + dir] = cut_face[6u * cut[cell] + dir];
        }
    }
}

// The cells' velocity with the drag on it.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void
fluid_hair_slow(const unsigned *home, const float *load, float *velocity,
                unsigned stride, unsigned slot) {
    const unsigned cell =
        AIR_CELLS * home[slot / AIR_CELLS] + slot % AIR_CELLS;
    for (unsigned axis = 0; axis < 3u; ++axis) {
        velocity[stride * axis + cell] =
            fmath::div(velocity[stride * axis + cell] + load[6u * slot + 3u + axis],
                       1.0f + load[6u * slot + axis]);
    }
}

// A cell's velocity near hair once the pressure is known. One that a sheet cuts has
// it from `fluid_correct_cell`, which starts from the slowed air of that cell alone. Its
// open faces are the neighbors' too, and what those take there it has to give.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_hair_correct(
    const unsigned *home, const unsigned *place, const unsigned *level,
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *cut, const unsigned *cut_face,
    const float *load, const float *velocity, const float *x, float *corrected,
    unsigned stride, unsigned slot) {
    const unsigned cell =
        AIR_CELLS * home[slot / AIR_CELLS] + slot % AIR_CELLS;
    if ((word[cell] & AIR_HAIR) == 0u) {
        return;
    }
    const float size = fluid_size(level[cell / AIR_CELLS]);
    if ((word[cell] & AIR_CUT) != 0u) {
        for (unsigned dir = 0; dir < 6u; ++dir) {
            if (fluid_is_blocked(word[cell], dir)) {
                continue;
            }
            const unsigned axis = dir / 2u;
            const float own = fmath::div(1.0f, 1.0f + load[6u * slot + axis]);
            const float before = fluid_open_speed(coord, side_kind, side_node,
                                                  velocity + stride * axis, cell, dir);
            const float after = fluid_hair_speed(
                coord, side_kind, side_node, place, load, velocity, stride,
                fluid_open_part(word, cut, cut_face, cell, dir), cell, dir);
            corrected[stride * axis + cell] +=
                0.5f * (after - own * (before + load[6u * slot + 3u + axis]));
        }
        return;
    }
    for (unsigned axis = 0; axis < 3u; ++axis) {
        const float own = fmath::div(1.0f, 1.0f + load[6u * slot + axis]);
        const unsigned to = stride * axis + cell;
        float after = 0.0f, before = 0.0f;
        for (unsigned dir = 2u * axis; dir < 2u * axis + 2u; ++dir) {
            const float part = fluid_open_part(word, cut, cut_face, cell, dir);
            const FluidLink link =
                fluid_link(coord, side_kind, side_node, x, cell, dir, size);
            const float along =
                part * fmath::div(link.weight * link.jump, size * size);
            after += fluid_hair_speed(coord, side_kind, side_node, place, load,
                                      velocity, stride, part, cell, dir) +
                     ((dir & 1u) != 0u ? along : -along);
            before += fluid_open_speed(coord, side_kind, side_node,
                                       velocity + stride * axis, cell, dir);
        }
        corrected[to] =
            0.5f * after + own * (velocity[to] - 0.5f * before);
    }
}

// Each point's push at the air's final velocity, short of the vertices' own part.
[[seam::entry(sample)]]
[[seam::device_fn]] inline void fluid_hair_meet(
    const unsigned *corner, const float *weight, const float *velocity,
    const float *pull, const float *lag, float *push, unsigned stride,
    float wind_x, float wind_y, float wind_z, unsigned sample) {
    float u[3];
    fluid_hair_read(corner, weight, velocity, stride, wind_x, wind_y, wind_z,
                    sample, u);
    for (unsigned k = 0; k < 3u; ++k) {
        push[3u * sample + k] =
            pull[3u * sample + k] * u[k] - lag[3u * sample + k];
    }
}

// The air's push on a hair vertex, as an acceleration for the solver.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_hair_accelerate(
    const unsigned *source, const unsigned *point_offset, const unsigned *point,
    const float *along, const float *pull, const float *push, const float *hold,
    const float *give, const float *moving, float *acceleration, float *kept,
    float inverse_dt, unsigned vert) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned at = point_offset[vert]; at < point_offset[vert + 1u]; ++at) {
        const unsigned sample = point[at] / 2u;
        const float share =
            (point[at] & 1u) != 0u ? along[sample] : 1.0f - along[sample];
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += share * (push[3u * sample + k] -
                               pull[3u * sample + k] * moving[3u * vert + k]);
        }
    }
    for (unsigned k = 0; k < 3u; ++k) {
        const float a =
            inverse_dt * give[vert] * hold[3u * vert + k] * sum[k];
        acceleration[3u * source[vert] + k] += a;
        kept[3u * source[vert] + k] += a;
    }
}

// How much of a leaf's side the strands in and near it cover, for the next tree:
// the sum of thickness times length, in finest cells squared. A point counts in
// every leaf within `reach` finest cells of it, once. The same in the one cell that
// holds the point, `inner`, which finds a tuft in a leaf much larger than it.
[[seam::entry(sample)]]
[[seam::device_fn]] inline void fluid_hair_cover(
    const unsigned *segment, const unsigned *owner, const float *along,
    const float *length, const float *thick, const float *strands,
    const float *pose, const unsigned *child, compute::atomic_uint_t *cover,
    compute::atomic_uint_t *inner, unsigned root, unsigned leaves, unsigned top,
    float origin_x, float origin_y, float origin_z, float size, float reach,
    unsigned sample) {
    const unsigned seg = owner[sample];
    float x[3];
    fluid_hair_point(segment, along, pose, seg, sample, x);
    const FluidSpot center =
        fluid_hair_spot(x, origin_x, origin_y, origin_z, size);
    const float area = strands[seg] * fmath::div(thick[seg], size) *
                       fmath::div(length[sample], size);
    float at[3];
    unsigned level = 0u;
    const unsigned node =
        fluid_locate(child, root, leaves, top, center, at, level);
    if (node != AIR_NONE) {
        fluid_long_add(inner, 2u * fluid_cell_at(node, at),
                       fluid_hair_unit() * area);
    }
    unsigned seen[8];
    for (unsigned k = 0; k < 8u; ++k) {
        FluidSpot spot = center;
        fluid_spot_move(spot, (k & 1u) != 0u ? reach : -reach,
                        (k & 2u) != 0u ? reach : -reach,
                        (k & 4u) != 0u ? reach : -reach);
        seen[k] = fluid_locate(child, root, leaves, top, spot, at, level);
        bool fresh = seen[k] != AIR_NONE;
        for (unsigned j = 0; j < k; ++j) {
            fresh = fresh && seen[j] != seen[k];
        }
        if (fresh) {
            fluid_long_add(cover, 2u * seen[k], fluid_hair_unit() * area);
        }
    }
}

// A leaf's loss becomes the hair's where that is larger: `bar`, which splits a leaf,
// times the part covered of its side over `part`. A tuft may be small in a large
// leaf, so there the most covered of its cells counts too, at a quarter of `part`
// since a tuft may lie across four. In leaves larger still a tuft cannot be told
// from a strand, and both ask down to eight times the finest cells.
//
// `fluid_leaf_ask` joins leaves by a loss that grows four times a level from eight
// times its own, so the least a strand asks keeps them from joining past level 3.
//
// A leaf the hair decides for asks where it is: the hair does not go with the air.
[[seam::entry(leaf)]]
[[seam::device_fn]] inline void
fluid_hair_score(const unsigned *cover, const unsigned *inner,
                 const unsigned *level, float *loss, float *mean, float part,
                 float bar, unsigned leaf) {
    const float wide = fluid_size(level[leaf]);
    const float whole = fluid_long_value(cover[2u * leaf], cover[2u * leaf + 1u]);
    if (!(whole > 0.0f)) {
        return;
    }
    float most = 0.015625f * whole;
    for (unsigned c = AIR_CELLS * leaf;
         level[leaf] >= 2u && c < AIR_CELLS * (leaf + 1u); ++c) {
        most = fmath::max(
            most, 4.0f * fluid_long_value(inner[2u * c], inner[2u * c + 1u]));
    }
    float asked = fmath::div(2.3283064365386963e-10f * most, part * wide * wide);
    asked = fmath::max(
        asked, level[leaf] > 3u ? 2.0f : 0.1875f * 0.015625f * wide * wide);
    if (asked * bar > loss[leaf]) {
        loss[leaf] = asked * bar;
        for (unsigned k = 0; k < 3u; ++k) {
            mean[3u * leaf + k] = 0.0f;
        }
    }
}
