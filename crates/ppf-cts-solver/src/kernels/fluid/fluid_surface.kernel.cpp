// File: fluid_surface.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Surfaces on the fluid grid: which faces the triangles block, and the two
// transfers across them, surface velocity to faces and face pressure to
// vertices. The second is the first's transpose, term by term.
//
// WATERTIGHT. Along each axis the lines through the cell centers are tested
// against the triangles in projection. A shared edge is evaluated once, from
// its lower vertex index to its higher, on coordinates snapped to 1/512 of a
// cell, and a zero is decided by a fixed small push of the line. So a line meets
// a closed surface an even number of times and never slips between two
// triangles.
//
// ONE SURFACE AT EVERY LEVEL. The coordinates are snapped in finest cells
// whatever the leaf's level, and the whole surface is taken a fixed hair aside, so
// a plane through the cell centers, straight or at 45 degrees, is on one side of
// them for the lines of every axis and of both levels where the level changes.

#pragma once

#include "fluid_grid.kernel.cpp"

// The surface vertices' state, from the solver's positions: `pose` now, `past`
// the pose the fluid last saw, `velocity` the one expected at the end of the
// step, and `give` the inverse mass, 0 for a vertex the air cannot move.
//
// THE EXPECTED VELOCITY carries what the elastic, contact and body forces did
// over the last step, `drift`, so the air sees a taut sheet as taut and not as a
// free one. `drift` is taken from two steps and kept only where they agree: a
// steady force passes whole, a single impulse does not.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_surface_vertex(
    const unsigned *source, const float *current, const float *previous,
    const VertexProp *prop,
    const FixPair *fix, const float *acceleration,
    float *pose, float *past, float *velocity, float *give, float *last_velocity,
    float *drift, float previous_dt, float dt, float gravity_x, float gravity_y,
    float gravity_z, unsigned first, unsigned slot) {
    const unsigned vert = source[slot];
    const unsigned pin = prop[vert].fix_index;
    const float mass = prop[vert].mass;
    float now[3], fresh[3], older[3];
    const float gravity[3] = {gravity_x, gravity_y, gravity_z};
    float dot = 0.0f, square = 0.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        const float at = current[3u * vert + k];
        past[3u * slot + k] = first != 0u ? at : pose[3u * slot + k];
        pose[3u * slot + k] = at;
        now[k] = fmath::div(at - previous[3u * vert + k], previous_dt);
        fresh[k] = first != 0u ? gravity[k]
                               : fmath::div(now[k] - last_velocity[3u * slot + k],
                                            previous_dt) -
                                     acceleration[3u * vert + k];
        older[k] = drift[3u * slot + k];
        dot += fresh[k] * older[k];
        square += fresh[k] * fresh[k];
        last_velocity[3u * slot + k] = now[k];
        drift[3u * slot + k] = fresh[k];
    }
    float keep = 0.0f;
    if (first != 0u) {
        keep = 1.0f;
    } else if (dot > 0.0f && square > 0.0f) {
        keep = fmath::min(1.0f, fmath::div(dot, square));
    }
    if (pin > 0u) {
        const Vec3f goal = fix[pin - 1u].position;
        for (unsigned k = 0; k < 3u; ++k) {
            velocity[3u * slot + k] =
                fmath::div(goal[k] - current[3u * vert + k], dt);
        }
        give[slot] = 0.0f;
        return;
    }
    for (unsigned k = 0; k < 3u; ++k) {
        velocity[3u * slot + k] = now[k] + dt * keep * fresh[k];
    }
    give[slot] = mass > 0.0f ? fmath::div(1.0f, mass) : 0.0f;
}

// Whether a triangle can block a face the node owns. The node's lines reach one
// cell past its sides.
[[seam::device_fn]] inline bool fluid_node_meets(
    const unsigned *level, const unsigned *coord, const float *pose,
    unsigned v0, unsigned v1, unsigned v2, unsigned node, float origin_x,
    float origin_y, float origin_z, float cell) {
    const float h = cell * fluid_size(level[node]);
    const float origin[3] = {origin_x, origin_y, origin_z};
    float a[3], e1[3], e2[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const float corner = 8.0f * (float)coord[3u * node + k];
        const float p0 = fmath::div(pose[3u * v0 + k] - origin[k], h) - corner;
        const float p1 = fmath::div(pose[3u * v1 + k] - origin[k], h) - corner;
        const float p2 = fmath::div(pose[3u * v2 + k] - origin[k], h) - corner;
        if (fmath::min(p0, fmath::min(p1, p2)) > 9.01f ||
            fmath::max(p0, fmath::max(p1, p2)) < -1.01f) {
            return false;
        }
        a[k] = p0 - 4.0f;
        e1[k] = p1 - p0;
        e2[k] = p2 - p0;
    }
    const float n0 = e1[1] * e2[2] - e1[2] * e2[1];
    const float n1 = e1[2] * e2[0] - e1[0] * e2[2];
    const float n2 = e1[0] * e2[1] - e1[1] * e2[0];
    const float reach =
        5.02f * (fmath::abs(n0) + fmath::abs(n1) + fmath::abs(n2));
    return fmath::abs(n0 * a[0] + n1 * a[1] + n2 * a[2]) <= reach;
}

// The leaves a triangle may block faces of: counted, then written. The walk
// starts at the root and goes into a node the triangle meets, and past one it
// does not.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_pair_count(
    const unsigned *triangle, const float *pose, const unsigned *level,
    const unsigned *coord, const unsigned *child, const unsigned *next,
    unsigned *pairs, unsigned root, unsigned leaves, float origin_x,
    float origin_y, float origin_z, float cell, unsigned tri) {
    unsigned found = 0u;
    unsigned node = root;
    while (node != AIR_NONE) {
        if (!fluid_node_meets(level, coord, pose, triangle[3u * tri],
                              triangle[3u * tri + 1u], triangle[3u * tri + 2u],
                              node, origin_x, origin_y, origin_z, cell)) {
            node = next[node];
            continue;
        }
        if (node < leaves) {
            ++found;
            node = next[node];
        } else {
            node = child[8u * node];
        }
    }
    pairs[tri] = found;
}

[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_pair_fill(
    const unsigned *triangle, const float *pose, const unsigned *level,
    const unsigned *coord, const unsigned *child, const unsigned *next,
    const unsigned *pairs, unsigned *pair_triangle, unsigned *pair_node,
    unsigned root, unsigned leaves, float origin_x, float origin_y,
    float origin_z, float cell, unsigned tri) {
    unsigned slot = pairs[tri];
    unsigned node = root;
    while (node != AIR_NONE) {
        if (!fluid_node_meets(level, coord, pose, triangle[3u * tri],
                              triangle[3u * tri + 1u], triangle[3u * tri + 2u],
                              node, origin_x, origin_y, origin_z, cell)) {
            node = next[node];
            continue;
        }
        if (node < leaves) {
            pair_triangle[slot] = tri;
            pair_node[slot] = node;
            ++slot;
            node = next[node];
        } else {
            node = child[8u * node];
        }
    }
}

// The side of the line (p, q) a triangle's edge a to b lies on, +1 or -1,
// evaluated in the order of the vertices' indices so both triangles of an edge
// get the same number.
[[seam::device_fn]] inline float
fluid_edge(unsigned ia, unsigned ib, float ap, float aq, float bp, float bq,
           float p, float q, [[seam::thread]] float &value) {
    const bool swap = ia > ib;
    const float cp = swap ? bp : ap, cq = swap ? bq : aq;
    const float dp = swap ? ap : bp, dq = swap ? aq : bq;
    const float e = (dp - cp) * (q - cq) - (dq - cq) * (p - cp);
    float sign = e > 0.0f ? 1.0f : -1.0f;
    if (e == 0.0f) {
        const float push = dp != cp ? dp - cp : cq - dq;
        sign = push > 0.0f ? 1.0f : -1.0f;
    }
    value = swap ? -e : e;
    return swap ? -sign : sign;
}

struct FluidHit {
    unsigned owner;
    unsigned dir;
    float b1;
    float b2;
    float depth;
};

// Where the line along `axis` at (p, q) crosses a triangle: the weights of its
// second and third corner, the place `at` on the line, and in `total` which way
// the triangle faces. False when it does not.
[[seam::device_fn]] inline bool fluid_line_meets(
    [[seam::thread]] const float *local, [[seam::thread]] const unsigned *index,
    unsigned axis, float p, float q, [[seam::thread]] float &b1,
    [[seam::thread]] float &b2, [[seam::thread]] float &at,
    [[seam::thread]] float &total) {
    const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;
    const float s0 = fluid_edge(index[1], index[2], local[3u + s], local[3u + t],
                                local[6u + s], local[6u + t], p, q, e0);
    const float s1 = fluid_edge(index[2], index[0], local[6u + s], local[6u + t],
                                local[s], local[t], p, q, e1);
    const float s2 = fluid_edge(index[0], index[1], local[s], local[t],
                                local[3u + s], local[3u + t], p, q, e2);
    if (s0 != s1 || s1 != s2) {
        return false;
    }
    total = e0 + e1 + e2;
    if (total == 0.0f) {
        return false;
    }
    b1 = fmath::max(0.0f, fmath::min(1.0f, fmath::div(e1, total)));
    b2 = fmath::max(0.0f, fmath::min(1.0f - b1, fmath::div(e2, total)));
    at = (1.0f - b1 - b2) * local[axis] + b1 * local[3u + axis] +
         b2 * local[6u + axis];
    return true;
}

// The crossing of one center line of a leaf with a triangle, if the leaf owns
// the face it falls on.
//
// WHO OWNS A FACE. Between equal cells the upper cell, as its lower face. At a
// level change the fine side, on the first of the four small cells. `depth` is
// the distance from the lower cell's center in cells of the owner.
[[seam::device_fn]] inline bool fluid_line_hit(
    const unsigned *side_kind, [[seam::thread]] const float *local,
    [[seam::thread]] const unsigned *index, unsigned node, unsigned axis,
    unsigned i, unsigned j, [[seam::thread]] FluidHit &hit) {
    const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
    float at = 0.0f, total = 0.0f;
    if (!fluid_line_meets(local, index, axis, (float)i + 0.5f, (float)j + 0.5f,
                          hit.b1, hit.b2, at, total)) {
        return false;
    }
    if (!(at >= -1.0f && at < 9.0f)) {
        return false;
    }
    const int below = fluid_floor(at - 0.5f);
    unsigned x = 0u;
    unsigned small = 0u;
    if (below >= 0 && below < 7) {
        x = (unsigned)(below + 1);
        hit.dir = 2u * axis;
        hit.depth = at - ((float)below + 0.5f);
    } else if (below < 0) {
        const unsigned kind = side_kind[6u * node + 2u * axis];
        if (kind == AIR_FINE || (kind == AIR_SAME && at < -0.5f) ||
            (kind == AIR_EDGE && at < 0.0f)) {
            return false;
        }
        x = 0u;
        small = kind == AIR_COARSE ? 1u : 0u;
        hit.dir = 2u * axis;
        hit.depth = small != 0u ? at + 1.0f : at + 0.5f;
    } else {
        const unsigned kind = side_kind[6u * node + 2u * axis + 1u];
        if (kind == AIR_FINE || kind == AIR_SAME ||
            (kind == AIR_EDGE && at >= 8.0f)) {
            return false;
        }
        x = 7u;
        small = kind == AIR_COARSE ? 1u : 0u;
        hit.dir = 2u * axis + 1u;
        hit.depth = at - 7.5f;
    }
    const unsigned mask = small != 0u ? 6u : 7u;
    hit.owner = AIR_CELLS * node +
                fluid_with_coord(
                    fluid_with_coord(fluid_with_coord(0u, axis, x), s, i & mask),
                    t, j & mask);
    return true;
}

// WHERE THE LEVEL CHANGES a big cell's center lies beside the lines of the four
// small cells it faces, and a sheet that runs along those lines may pass between.
// So the way from the center to each line is tested too, along one axis and then
// the other: three segments a big face, sixteen faces a side. A crossing blocks
// the whole face, which leaves an open one with all its five cells on one side.
enum : unsigned { AIR_STEPS = 48u };

// Whether a triangle reaches the plane of the big cells' centers behind a side.
[[seam::device_fn]] inline bool fluid_step_meets(
    const unsigned *side_kind, [[seam::thread]] const float *local, unsigned node,
    unsigned dir) {
    if (side_kind[6u * node + dir] != AIR_COARSE) {
        return false;
    }
    const unsigned axis = dir / 2u;
    const float plane = (dir & 1u) != 0u ? 9.0f : -1.0f;
    return fmath::min(local[axis], fmath::min(local[3u + axis],
                                              local[6u + axis])) <= plane &&
           fmath::max(local[axis], fmath::max(local[3u + axis],
                                              local[6u + axis])) >= plane;
}

[[seam::device_fn]] inline bool fluid_step_hit(
    [[seam::thread]] const float *local, [[seam::thread]] const unsigned *index,
    unsigned node, unsigned dir, unsigned step, [[seam::thread]] FluidHit &hit) {
    const unsigned axis = dir / 2u;
    const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
    const unsigned i = 2u * (step & 3u), j = 2u * ((step >> 2u) & 3u);
    const unsigned part = step >> 4u;
    const float plane = (dir & 1u) != 0u ? 9.0f : -1.0f;
    const float cs = (float)(i + 1u), ct = (float)(j + 1u);
    float at = 0.0f, total = 0.0f;
    const bool meets =
        part == 0u ? fluid_line_meets(local, index, s, ct, plane, hit.b1, hit.b2,
                                      at, total)
                   : fluid_line_meets(local, index, t, plane,
                                      cs + (part == 1u ? -0.5f : 0.5f), hit.b1,
                                      hit.b2, at, total);
    const float middle = part == 0u ? cs : ct;
    if (!meets || !(at >= middle - 0.5f && at < middle + 0.5f)) {
        return false;
    }
    hit.owner =
        AIR_CELLS * node +
        fluid_with_coord(
            fluid_with_coord(fluid_with_coord(0u, axis, (dir & 1u) != 0u ? 7u : 0u),
                             s, i),
            t, j);
    hit.dir = dir;
    // Between the two centers, which are 1.5 cells apart.
    hit.depth = 0.75f;
    return true;
}

// The triangle in the leaf's cells, and its lines' range along an axis.
[[seam::device_fn]] inline void fluid_triangle_local(
    const unsigned *triangle, const float *pose, const unsigned *level,
    const unsigned *coord, unsigned tri, unsigned node, float origin_x,
    float origin_y, float origin_z, float cell, [[seam::thread]] float *local,
    [[seam::thread]] unsigned *index) {
    const float size = fluid_size(level[node]);
    const float inverse = fmath::div(1.0f, size);
    const float origin[3] = {origin_x, origin_y, origin_z};
    // No two of them are equal or opposite, and no two make up the third.
    const float aside[3] = {0.00018310546875f, 0.00030517578125f,
                            0.00054931640625f};
    for (unsigned v = 0; v < 3u; ++v) {
        const unsigned vert = triangle[3u * tri + v];
        index[v] = vert;
        for (unsigned k = 0; k < 3u; ++k) {
            const float at = fmath::div(pose[3u * vert + k] - origin[k], cell) -
                             8.0f * size * (float)coord[3u * node + k];
            local[3u * v + k] =
                inverse * ((float)fluid_floor(at * 512.0f + 0.5f) * 0.001953125f +
                           aside[k]);
        }
    }
}

[[seam::device_fn]] inline int fluid_first_line(float lowest) {
    const int line = -fluid_floor(0.5f - lowest);
    return line < 0 ? 0 : line;
}

[[seam::device_fn]] inline int fluid_last_line(float highest) {
    const int line = fluid_floor(highest - 0.5f);
    return line > 7 ? 7 : line;
}

[[seam::entry(pair)]]
[[seam::device_fn]] inline void fluid_hit_count(
    const unsigned *triangle, const float *pose, const unsigned *level,
    const unsigned *coord, const unsigned *side_kind,
    const unsigned *pair_triangle, const unsigned *pair_node, unsigned *hits,
    float origin_x, float origin_y, float origin_z, float cell, unsigned pair) {
    float local[9];
    unsigned index[3];
    const unsigned node = pair_node[pair];
    fluid_triangle_local(triangle, pose, level, coord, pair_triangle[pair], node,
                         origin_x, origin_y, origin_z, cell, local, index);
    unsigned found = 0u;
    FluidHit hit;
    for (unsigned axis = 0; axis < 3u; ++axis) {
        const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
        const int i0 = fluid_first_line(
            fmath::min(local[s], fmath::min(local[3u + s], local[6u + s])));
        const int i1 = fluid_last_line(
            fmath::max(local[s], fmath::max(local[3u + s], local[6u + s])));
        const int j0 = fluid_first_line(
            fmath::min(local[t], fmath::min(local[3u + t], local[6u + t])));
        const int j1 = fluid_last_line(
            fmath::max(local[t], fmath::max(local[3u + t], local[6u + t])));
        for (int j = j0; j <= j1; ++j) {
            for (int i = i0; i <= i1; ++i) {
                if (fluid_line_hit(side_kind, local, index, node, axis,
                                   (unsigned)i, (unsigned)j, hit)) {
                    ++found;
                }
            }
        }
    }
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (!fluid_step_meets(side_kind, local, node, dir)) {
            continue;
        }
        for (unsigned step = 0; step < AIR_STEPS; ++step) {
            found += fluid_step_hit(local, index, node, dir, step, hit) ? 1u : 0u;
        }
    }
    hits[pair] = found;
}

// The crossings themselves, and one count on the cell that owns each.
[[seam::entry(pair)]]
[[seam::device_fn]] inline void fluid_hit_fill(
    const unsigned *triangle, const float *pose, const unsigned *level,
    const unsigned *coord, const unsigned *side_kind,
    const unsigned *pair_triangle, const unsigned *pair_node,
    const unsigned *hits, unsigned *hit_key, unsigned *hit_triangle,
    float *hit_place, compute::atomic_uint_t *owned, float origin_x,
    float origin_y, float origin_z, float cell, unsigned pair) {
    float local[9];
    unsigned index[3];
    const unsigned node = pair_node[pair];
    fluid_triangle_local(triangle, pose, level, coord, pair_triangle[pair], node,
                         origin_x, origin_y, origin_z, cell, local, index);
    unsigned slot = hits[pair];
    FluidHit hit;
    for (unsigned axis = 0; axis < 3u; ++axis) {
        const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
        const int i0 = fluid_first_line(
            fmath::min(local[s], fmath::min(local[3u + s], local[6u + s])));
        const int i1 = fluid_last_line(
            fmath::max(local[s], fmath::max(local[3u + s], local[6u + s])));
        const int j0 = fluid_first_line(
            fmath::min(local[t], fmath::min(local[3u + t], local[6u + t])));
        const int j1 = fluid_last_line(
            fmath::max(local[t], fmath::max(local[3u + t], local[6u + t])));
        for (int j = j0; j <= j1; ++j) {
            for (int i = i0; i <= i1; ++i) {
                if (!fluid_line_hit(side_kind, local, index, node, axis,
                                    (unsigned)i, (unsigned)j, hit)) {
                    continue;
                }
                hit_key[2u * slot] = hit.owner;
                hit_key[2u * slot + 1u] = hit.dir;
                hit_triangle[slot] = pair_triangle[pair];
                hit_place[3u * slot] = hit.b1;
                hit_place[3u * slot + 1u] = hit.b2;
                hit_place[3u * slot + 2u] = hit.depth;
                compute::atomic_add(owned + hit.owner, 1u);
                ++slot;
            }
        }
    }
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (!fluid_step_meets(side_kind, local, node, dir)) {
            continue;
        }
        for (unsigned step = 0; step < AIR_STEPS; ++step) {
            if (!fluid_step_hit(local, index, node, dir, step, hit)) {
                continue;
            }
            hit_key[2u * slot] = hit.owner;
            hit_key[2u * slot + 1u] = hit.dir;
            hit_triangle[slot] = pair_triangle[pair];
            hit_place[3u * slot] = hit.b1;
            hit_place[3u * slot + 1u] = hit.b2;
            hit_place[3u * slot + 2u] = hit.depth;
            compute::atomic_add(owned + hit.owner, 1u);
            ++slot;
        }
    }
}

// Each crossing claims a slot in its owner's run.
[[seam::entry(hit)]]
[[seam::device_fn]] inline void fluid_hit_claim(
    const unsigned *hit_key, const unsigned *owned,
    compute::atomic_uint_t *cursor, unsigned *run, unsigned hit) {
    const unsigned owner = hit_key[2u * hit];
    run[owned[owner] + compute::atomic_add(cursor + owner, 1u)] = hit;
}

// A run put in order, direction first and then crossing, which takes back what
// the claims left to chance, and the owner's blocked faces counted.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_run_sort(const unsigned *hit_key,
                                               const unsigned *owned,
                                               unsigned *run, unsigned *faces,
                                               unsigned cell) {
    const unsigned begin = owned[cell], end = owned[cell + 1u];
    unsigned different = 0u;
    for (unsigned at = begin + 1u; at < end; ++at) {
        const unsigned hit = run[at];
        const unsigned dir = hit_key[2u * hit + 1u];
        unsigned to = at;
        while (to > begin) {
            const unsigned before = run[to - 1u];
            const unsigned other = hit_key[2u * before + 1u];
            if (other < dir || (other == dir && before < hit)) {
                break;
            }
            run[to] = before;
            --to;
        }
        run[to] = hit;
    }
    for (unsigned at = begin; at < end; ++at) {
        if (at == begin || hit_key[2u * run[at] + 1u] !=
                               hit_key[2u * run[at - 1u] + 1u]) {
            ++different;
        }
    }
    faces[cell] = different;
}

// One record a blocked face: its owner, direction, first crossing and count.
// Each crossing gets its face and an equal share of it.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_face_fill(
    const unsigned *hit_key, const unsigned *owned, const unsigned *run,
    const unsigned *faces, unsigned *face_record, unsigned *hit_face,
    float *hit_share, unsigned cell) {
    const unsigned end = owned[cell + 1u];
    unsigned at = owned[cell];
    unsigned face = faces[cell];
    while (at < end) {
        const unsigned dir = hit_key[2u * run[at] + 1u];
        unsigned stop = at;
        while (stop < end && hit_key[2u * run[stop] + 1u] == dir) {
            ++stop;
        }
        face_record[4u * face] = cell;
        face_record[4u * face + 1u] = dir;
        face_record[4u * face + 2u] = at;
        face_record[4u * face + 3u] = stop - at;
        const float share = fmath::div(1.0f, (float)(stop - at));
        for (unsigned k = at; k < stop; ++k) {
            hit_face[run[k]] = face;
            hit_share[run[k]] = share;
        }
        at = stop;
        ++face;
    }
}

// The blocked face on one side of a cell, or AIR_NONE.
[[seam::device_fn]] inline unsigned fluid_blocked_face(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *faces, const unsigned *face_record, unsigned cell,
    unsigned dir) {
    const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
    unsigned owner = cell;
    unsigned own_dir = dir;
    if (face.kind == AIR_SAME) {
        if ((dir & 1u) != 0u) {
            owner = face.other;
            own_dir = dir - 1u;
        }
    } else if (face.kind == AIR_COARSE) {
        owner = face.quad[0];
    } else if (face.kind == AIR_FINE) {
        owner = face.quad[0];
        own_dir = dir ^ 1u;
    }
    for (unsigned at = faces[owner]; at < faces[owner + 1u]; ++at) {
        if (face_record[4u * at + 1u] == own_dir) {
            return at;
        }
    }
    return AIR_NONE;
}

// A cell's word: its blocked directions, and whether it has any. `cut` counts
// the cut cells ahead of a scan.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_mark_cell(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *faces, const unsigned *face_record, unsigned *word,
    unsigned *cut, unsigned cell) {
    unsigned bits = 0u;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (fluid_blocked_face(coord, side_kind, side_node, faces, face_record,
                               cell, dir) != AIR_NONE) {
            bits |= 1u << dir;
        }
    }
    word[cell] = bits != 0u ? (bits | AIR_CUT) : 0u;
    cut[cell] = bits != 0u ? 1u : 0u;
}

// A cut cell's six faces by number, and its node and every node over it marked.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_cut_fill(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *faces, const unsigned *face_record, const unsigned *word,
    const unsigned *cut, const unsigned *parent, unsigned *cut_face,
    compute::atomic_uint_t *node_cut, unsigned cell) {
    if (word[cell] == 0u) {
        return;
    }
    const unsigned slot = cut[cell];
    for (unsigned dir = 0; dir < 6u; ++dir) {
        cut_face[6u * slot + dir] =
            fluid_blocked_face(coord, side_kind, side_node, faces, face_record,
                               cell, dir);
    }
    unsigned node = cell / AIR_CELLS;
    while (node != AIR_NONE) {
        compute::atomic_add(node_cut + node, 1u);
        node = parent[node];
    }
}

// Whether a sheet is in a node or in one that touches it, at any level: an inner
// neighbor carries its leaves' marks, and where the level has no neighbor the
// parent's stands for the coarser leaf there.
[[seam::entry(node)]]
[[seam::device_fn]] inline void
fluid_node_near(const unsigned *parent, const unsigned *coord,
                const unsigned *around, const unsigned *node_cut,
                unsigned *near_sheet, unsigned node) {
    unsigned any = 0u;
    for (unsigned k = 0; k < 27u; ++k) {
        unsigned other = around[27u * node + k];
        if (other == AIR_NONE && parent[node] != AIR_NONE) {
            const unsigned step[3] = {k % 3u, (k / 3u) % 3u, k / 9u};
            unsigned above = 0u;
            unsigned stride = 1u;
            for (unsigned a = 0; a < 3u; ++a) {
                const unsigned odd = coord[3u * node + a] & 1u;
                above += stride * (step[a] == 0u   ? odd
                                   : step[a] == 2u ? 1u + odd
                                                   : 1u);
                stride *= 3u;
            }
            other = around[27u * parent[node] + above];
        }
        if (other != AIR_NONE && node_cut[other] != 0u) {
            any = 1u;
        }
    }
    near_sheet[node] = any;
}

// ---------------------------------------------------------------------------
// The transfers.

// SURFACE TO FACE: the velocity along a face's axis, the mean over its
// crossings of the triangles' velocity there.
// THE AIR FEELS A SHEET'S NORMAL MOTION ONLY. A sloped sheet meets the grid as
// steps, and a step's face read along its own axis would see the sheet slide and
// push it sideways. So a face sees (v . n) n, and the push is along n.
[[seam::device_fn]] inline void
fluid_triangle_normal(const unsigned *triangle, const float *pose, unsigned tri,
                      [[seam::thread]] float *n) {
    float e1[3], e2[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const float a = pose[3u * triangle[3u * tri] + k];
        e1[k] = pose[3u * triangle[3u * tri + 1u] + k] - a;
        e2[k] = pose[3u * triangle[3u * tri + 2u] + k] - a;
    }
    n[0] = e1[1] * e2[2] - e1[2] * e2[1];
    n[1] = e1[2] * e2[0] - e1[0] * e2[2];
    n[2] = e1[0] * e2[1] - e1[1] * e2[0];
    const float size = fmath::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    const float inverse = size > 0.0f ? fmath::div(1.0f, size) : 0.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        n[k] *= inverse;
    }
}

// The bound on a face's give takes every part of a normal as positive, so that no
// two pushes on a vertex cancel.
[[seam::device_fn]] inline void
fluid_without_signs([[seam::thread]] float *n) {
    for (unsigned k = 0; k < 3u; ++k) {
        n[k] = fmath::abs(n[k]);
    }
}

[[seam::device_fn]] inline float fluid_face_speed(
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_place, const float *hit_share, const unsigned *triangle,
    const float *pose, const float *velocity, unsigned unit, unsigned face) {
    const unsigned axis = face_record[4u * face + 1u] / 2u;
    const unsigned begin = face_record[4u * face + 2u];
    const unsigned end = begin + face_record[4u * face + 3u];
    float sum = 0.0f;
    for (unsigned at = begin; at < end; ++at) {
        const unsigned hit = run[at];
        const unsigned tri = hit_triangle[hit];
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        float n[3], along = 0.0f;
        fluid_triangle_normal(triangle, pose, tri, n);
        if (unit != 0u) {
            fluid_without_signs(n);
        }
        for (unsigned k = 0; k < 3u; ++k) {
            along += n[k] *
                     ((1.0f - b1 - b2) * velocity[3u * triangle[3u * tri] + k] +
                      b1 * velocity[3u * triangle[3u * tri + 1u] + k] +
                      b2 * velocity[3u * triangle[3u * tri + 2u] + k]);
        }
        sum += hit_share[hit] * along * n[axis];
    }
    return sum;
}

// A CLOSED CELL SEES THE WHOLE MOTION. The air in a small space that touching sheets
// or a sheet's own fold close is taken along by it. Of a few faces, though, the
// normal parts do not add up to zero when the space only moves: the solve would see
// it shrink, and nothing but the air's stiffness would answer. So a cell in there
// sees the velocity itself, and its pressure pushes along the grid's axis. A motion
// that keeps the shape then has no flow: a face takes the velocity on the line
// through its middle, where moving and turning have no divergence. (Of a turn the
// averaging below leaves a small part.) The cell on the other side of the same face
// keeps the rule above.
//
// These sides have a second half of the faces' values, and `cut_side` says for a cut
// cell's face which half it reads.

// Which rule a cell's side of a blocked face has, and so which half: 0 the normal's,
// 1 the whole motion's. Without a closed cell `tight` is 0 and `closed` is not read.
[[seam::device_fn]] inline unsigned fluid_side_rule(const unsigned *closed,
                                                    unsigned tight,
                                                    unsigned cell) {
    return tight != 0u ? closed[cell] : 0u;
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_side_close(
    const unsigned *pocket, const unsigned *part_of, const unsigned *word,
    const unsigned *cut, const unsigned *cut_face, unsigned *closed,
    unsigned *cut_side, unsigned pockets, unsigned faces, unsigned cell) {
    const unsigned id = pocket[cell];
    closed[cell] = id < pockets && part_of[id] == 0u ? 1u : 0u;
    if (word[cell] == 0u) {
        return;
    }
    const unsigned skip = fluid_side_rule(closed, 1u, cell) * faces;
    for (unsigned at = 6u * cut[cell]; at < 6u * cut[cell] + 6u; ++at) {
        cut_side[at] = cut_face[at] + skip;
    }
}

// The sheet's own velocity along the axis of a blocked face, whole.
[[seam::device_fn]] inline float fluid_sheet_speed(
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_place, const float *hit_share, const unsigned *triangle,
    const float *motion, unsigned face) {
    const unsigned axis = face_record[4u * face + 1u] / 2u;
    const unsigned first = face_record[4u * face + 2u];
    const unsigned end = first + face_record[4u * face + 3u];
    float sum = 0.0f;
    for (unsigned at = first; at < end; ++at) {
        const unsigned hit = run[at];
        const unsigned tri = hit_triangle[hit];
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        sum += hit_share[hit] *
               ((1.0f - b1 - b2) * motion[3u * triangle[3u * tri] + axis] +
                b1 * motion[3u * triangle[3u * tri + 1u] + axis] +
                b2 * motion[3u * triangle[3u * tri + 2u] + axis]);
    }
    return sum;
}

[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_face_whole(
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_place, const float *hit_share, const unsigned *triangle,
    const float *velocity, float *speed, unsigned faces, unsigned face) {
    speed[faces + face] =
        fluid_sheet_speed(face_record, run, hit_triangle, hit_place, hit_share,
                          triangle, velocity, face);
}

// With `unit` it is the bound's, for speeds that are all positive.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_face_gather(
    const unsigned *face_record, const unsigned *run, const unsigned *hit_triangle,
    const float *hit_place, const float *hit_share, const unsigned *triangle,
    const float *pose, const float *velocity, float *speed, unsigned unit,
    unsigned face) {
    speed[face] =
        fluid_face_speed(face_record, run, hit_triangle, hit_place, hit_share,
                         triangle, pose, velocity, unit, face);
}

// A face's pressure difference, lower side minus upper, in cells' faces of its
// owner's size: what pushes the surface along +axis. `unit` replaces it by one,
// which measures how far a face gives.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_face_jump(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *face_record, const float *x,
    float *push, unsigned unit, unsigned face) {
    const unsigned owner = face_record[4u * face];
    const unsigned dir = face_record[4u * face + 1u];
    const float size = fluid_size(level[owner / AIR_CELLS]);
    const FluidFace f = fluid_face(coord, side_kind, side_node, owner, dir);
    const float area = f.kind == AIR_COARSE ? 4.0f * size * size : size * size;
    float jump = 1.0f;
    if (unit == 0u) {
        const float mine =
            f.kind == AIR_COARSE ? fluid_quad_mean(x, f) : x[owner];
        const float other = f.kind == AIR_EDGE ? 0.0f : x[f.other];
        jump = (dir & 1u) != 0u ? mine - other : other - mine;
    }
    push[face] = area * jump;
}

// The same with the closed cells' part in the second half.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_face_split(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *face_record,
    const unsigned *closed, const float *x, float *push, unsigned faces,
    unsigned face) {
    const unsigned owner = face_record[4u * face];
    const unsigned dir = face_record[4u * face + 1u];
    const float size = fluid_size(level[owner / AIR_CELLS]);
    const FluidFace f = fluid_face(coord, side_kind, side_node, owner, dir);
    const unsigned many = f.kind == AIR_COARSE ? 4u : 1u;
    float part[2] = {0.0f, 0.0f};
    for (unsigned k = 0; k < many; ++k) {
        const unsigned cell = f.kind == AIR_COARSE ? f.quad[k] : owner;
        part[fluid_side_rule(closed, 1u, cell)] += x[cell];
    }
    if (f.kind != AIR_EDGE) {
        part[fluid_side_rule(closed, 1u, f.other)] -= (float)many * x[f.other];
    }
    const float area = (dir & 1u) != 0u ? size * size : -size * size;
    push[face] = area * part[0];
    push[faces + face] = area * part[1];
}

// FACE TO VERTEX, the transpose, in two gathers so no sum depends on order.
// First each triangle collects what its crossings put on its three corners. Its
// crossings are the consecutive runs of its pairs.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_triangle_push(
    const unsigned *pairs, const unsigned *hits, const unsigned *hit_key,
    const unsigned *hit_face, const float *hit_place, const float *hit_share,
    const unsigned *triangle, const float *pose, const float *push,
    float *corner, unsigned unit, unsigned tri) {
    float sum[3] = {0.0f, 0.0f, 0.0f}, n[3];
    fluid_triangle_normal(triangle, pose, tri, n);
    if (unit != 0u) {
        fluid_without_signs(n);
    }
    const unsigned end = hits[pairs[tri + 1u]];
    for (unsigned hit = hits[pairs[tri]]; hit < end; ++hit) {
        const unsigned axis = hit_key[2u * hit + 1u] / 2u;
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        const float force = n[axis] * hit_share[hit] * push[hit_face[hit]];
        sum[0] += (1.0f - b1 - b2) * force;
        sum[1] += b1 * force;
        sum[2] += b2 * force;
    }
    for (unsigned k = 0; k < 9u; ++k) {
        corner[9u * tri + k] = sum[k / 3u] * n[k % 3u];
    }
}

// What the closed cells add, along the grid's axes.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_triangle_whole(
    const unsigned *pairs, const unsigned *hits, const unsigned *hit_key,
    const unsigned *hit_face, const float *hit_place, const float *hit_share,
    const float *push, float *corner, unsigned faces, unsigned tri) {
    const unsigned end = hits[pairs[tri + 1u]];
    for (unsigned hit = hits[pairs[tri]]; hit < end; ++hit) {
        const unsigned axis = hit_key[2u * hit + 1u] / 2u;
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        const float force = hit_share[hit] * push[faces + hit_face[hit]];
        corner[9u * tri + axis] += (1.0f - b1 - b2) * force;
        corner[9u * tri + 3u + axis] += b1 * force;
        corner[9u * tri + 6u + axis] += b2 * force;
    }
}

// Then each vertex collects its triangles' corners.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_vertex_push(
    const unsigned *corner_offset, const unsigned *corner_index,
    const float *corner, float *force, unsigned vert) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned at = corner_offset[vert]; at < corner_offset[vert + 1u];
         ++at) {
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += corner[3u * corner_index[at] + k];
        }
    }
    for (unsigned k = 0; k < 3u; ++k) {
        force[3u * vert + k] = sum[k];
    }
}

// THE AIR MEETS THE SURFACE'S MEAN OVER ABOUT A CELL. The grid's lines cross a
// surface once a cell, and on a finer mesh most vertices lie between them: they
// would feel no air, and the few that do would seem to be all the surface weighs.
// So the faces see the velocity averaged over the mesh, and the push goes back by
// the transpose, which leaves the whole force what it was.
//
// EVEN PRESSURE STAYS EVEN. In a pass a triangle takes `weight` of area from each
// corner, puts its mean there instead, and a corner's share is that area over the
// corner's own. Two vertices so trade the same area both ways, whatever the mesh,
// and one velocity everywhere and one push per area everywhere both pass unchanged.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_mean_triangle(const unsigned *triangle,
                                                    const float *weight,
                                                    const float *velocity,
                                                    float *mean, unsigned tri) {
    for (unsigned k = 0; k < 3u; ++k) {
        mean[3u * tri + k] =
            0.33333333f * weight[tri] *
            (velocity[3u * triangle[3u * tri] + k] +
             velocity[3u * triangle[3u * tri + 1u] + k] +
             velocity[3u * triangle[3u * tri + 2u] + k]);
    }
}

[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_mean_vertex(
    const unsigned *corner_offset, const unsigned *corner_index,
    const float *weight, const float *inverse_area, const float *mean,
    const float *velocity, float *next, unsigned vert) {
    float sum[3] = {0.0f, 0.0f, 0.0f}, traded = 0.0f;
    for (unsigned at = corner_offset[vert]; at < corner_offset[vert + 1u];
         ++at) {
        const unsigned tri = corner_index[at] / 3u;
        traded += weight[tri];
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += mean[3u * tri + k];
        }
    }
    const float own = 1.0f - inverse_area[vert] * traded;
    for (unsigned k = 0; k < 3u; ++k) {
        next[3u * vert + k] =
            own * velocity[3u * vert + k] + inverse_area[vert] * sum[k];
    }
}

[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_spread_triangle(
    const unsigned *triangle, const float *weight, const float *inverse_area,
    const float *force, float *mean, unsigned tri) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned c = 0; c < 3u; ++c) {
        const unsigned vert = triangle[3u * tri + c];
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += inverse_area[vert] * force[3u * vert + k];
        }
    }
    for (unsigned k = 0; k < 3u; ++k) {
        mean[3u * tri + k] = 0.33333333f * weight[tri] * sum[k];
    }
}

[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_spread_vertex(
    const unsigned *corner_offset, const unsigned *corner_index,
    const float *weight, const float *inverse_area, const float *mean,
    const float *force, float *next, unsigned vert) {
    float sum[3] = {0.0f, 0.0f, 0.0f}, traded = 0.0f;
    for (unsigned at = corner_offset[vert]; at < corner_offset[vert + 1u];
         ++at) {
        const unsigned tri = corner_index[at] / 3u;
        traded += weight[tri];
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += mean[3u * tri + k];
        }
    }
    const float own = 1.0f - inverse_area[vert] * traded;
    for (unsigned k = 0; k < 3u; ++k) {
        next[3u * vert + k] = own * force[3u * vert + k] + sum[k];
    }
}

// A force as a change of velocity: `scale` times the inverse of the mass with its air,
// six values a vertex (`fluid_beside_vertex`).
[[seam::device_fn]] inline void
fluid_yield(const float *inverse, float scale, unsigned vert,
            [[seam::thread]] const float *force,
            [[seam::thread]] float *change) {
    float g[6];
    for (unsigned k = 0; k < 6u; ++k) {
        g[k] = inverse[6u * vert + k];
    }
    change[0] = scale * (g[0] * force[0] + g[5] * force[1] + g[4] * force[2]);
    change[1] = scale * (g[5] * force[0] + g[1] * force[1] + g[3] * force[2]);
    change[2] = scale * (g[4] * force[0] + g[3] * force[1] + g[2] * force[2]);
}

// With `unit` it is the bound's: no part of the inverse takes from another.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void
fluid_vertex_change(const float *force, const float *inverse, float *change,
                    float scale, unsigned unit, unsigned vert) {
    const float *f = force + 3u * vert;
    const float push[3] = {f[0], f[1], f[2]};
    if (unit == 0u) {
        float by[3];
        fluid_yield(inverse, scale, vert, push, by);
        for (unsigned k = 0; k < 3u; ++k) {
            change[3u * vert + k] = by[k];
        }
        return;
    }
    float g[6];
    for (unsigned k = 0; k < 6u; ++k) {
        g[k] = inverse[6u * vert + k];
    }
    const float yz = fmath::abs(g[3]), zx = fmath::abs(g[4]), xy = fmath::abs(g[5]);
    change[3u * vert] = scale * (g[0] * push[0] + xy * push[1] + zx * push[2]);
    change[3u * vert + 1u] = scale * (xy * push[0] + g[1] * push[1] + yz * push[2]);
    change[3u * vert + 2u] = scale * (zx * push[0] + yz * push[1] + g[2] * push[2]);
}

// The air's push as an acceleration of the solver's vertices, added to what the
// external force field put there, and kept for the next step's `drift`.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_vertex_accelerate(
    const unsigned *source, const float *change, float *acceleration,
    float *kept, float inverse_dt, unsigned slot) {
    const unsigned vert = source[slot];
    for (unsigned k = 0; k < 3u; ++k) {
        const float a = inverse_dt * change[3u * slot + k];
        acceleration[3u * vert + k] += a;
        kept[3u * vert + k] = a;
    }
}

// How far a vertex is from where the tree was built around it, in finest cells.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void
fluid_vertex_drift(const float *pose, const float *built, float *drifted,
                   float cell, unsigned vert) {
    float most = 0.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        most = fmath::max(
            most, fmath::abs(pose[3u * vert + k] - built[3u * vert + k]));
    }
    drifted[vert] = fmath::div(most, cell);
}

// The vertices' velocity once the air has pushed them.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_vertex_settle(const float *change,
                                                    float *velocity,
                                                    unsigned slot) {
    velocity[slot] += change[slot];
}

// ---------------------------------------------------------------------------
// The cells beside a sheet follow it. Such a cell's trace starts where the sheet's
// own point beside it was, so it starts on its own side however far the sheet
// went, and what is left of the trace is the flow past the sheet.

// Where `x`, beside the point (b1, b2) of a triangle now, was beside it before:
// along the plane as far, and off it as far but at least 1.25 cells: a cell's
// half diagonal, so that the cell it falls in is on the same side, and a little
// more, since a curved sheet leaves the plane. `still` is where `x` itself was,
// and `off` how much further from the sheet `from` is. False for a triangle
// without a plane.
//
// `guide` names the crossing and, in its lowest bit, the side: 1 for the one the
// normal points to. The side comes from the cut and not from the distance to the
// plane, whose sign is rounding for a cell the sheet all but touches.
[[seam::device_fn]] inline bool fluid_beside(
    const unsigned *triangle, const float *past, const float *pose,
    unsigned tri, unsigned side, float b1, float b2, float cell,
    [[seam::thread]] const float *x, [[seam::thread]] float *from,
    [[seam::thread]] float *still, [[seam::thread]] float *off) {
    float then_at[3], then_n[3], now_at[3], now_n[3];
    for (unsigned when = 0; when < 2u; ++when) {
        float at[3], e1[3], e2[3];
        for (unsigned k = 0; k < 3u; ++k) {
            const unsigned i = 3u * triangle[3u * tri] + k;
            const unsigned j = 3u * triangle[3u * tri + 1u] + k;
            const unsigned l = 3u * triangle[3u * tri + 2u] + k;
            const float a = when == 0u ? past[i] : pose[i];
            const float b = when == 0u ? past[j] : pose[j];
            const float c = when == 0u ? past[l] : pose[l];
            e1[k] = b - a;
            e2[k] = c - a;
            at[k] = a + b1 * e1[k] + b2 * e2[k];
        }
        const float n0 = e1[1] * e2[2] - e1[2] * e2[1];
        const float n1 = e1[2] * e2[0] - e1[0] * e2[2];
        const float n2 = e1[0] * e2[1] - e1[1] * e2[0];
        const float size = fmath::sqrt(n0 * n0 + n1 * n1 + n2 * n2);
        if (!(size > 0.0f)) {
            return false;
        }
        const float inverse = fmath::div(1.0f, size);
        const float n[3] = {n0 * inverse, n1 * inverse, n2 * inverse};
        for (unsigned k = 0; k < 3u; ++k) {
            if (when == 0u) {
                then_at[k] = at[k];
                then_n[k] = n[k];
            } else {
                now_at[k] = at[k];
                now_n[k] = n[k];
            }
        }
    }
    float now_side = 0.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        now_side += (x[k] - now_at[k]) * now_n[k];
    }
    const float sign = side != 0u ? 1.0f : -1.0f;
    const float to = sign * fmath::max(sign * now_side, 1.25f * cell);
    for (unsigned k = 0; k < 3u; ++k) {
        const float along = (x[k] - now_at[k]) - now_side * now_n[k];
        from[k] = then_at[k] + along + to * then_n[k];
        still[k] = then_at[k] + along + now_side * then_n[k];
        off[k] = (to - now_side) * now_n[k];
    }
    return true;
}

[[seam::device_fn]] inline void
fluid_cell_center(const unsigned *level, const unsigned *coord, unsigned cell,
                  float origin_x, float origin_y, float origin_z, float size,
                  [[seam::thread]] float *x) {
    const float origin[3] = {origin_x, origin_y, origin_z};
    const unsigned node = cell / AIR_CELLS;
    const float h = size * fluid_size(level[node]);
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned at = 8u * coord[3u * node + k] +
                            fluid_axis_coord(cell % AIR_CELLS, k);
        x[k] = origin[k] + h * ((float)at + 0.5f);
    }
}

// The crossing nearest to a cut cell, or AIR_NONE.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_guide_first(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *word,
    const unsigned *cut, const unsigned *cut_face, const unsigned *face_record,
    const unsigned *run, const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *pose, unsigned *guide, float origin_x, float origin_y, float origin_z, float size,
    unsigned cell) {
    guide[cell] = AIR_NONE;
    if (word[cell] == 0u) {
        return;
    }
    float x[3];
    fluid_cell_center(level, coord, cell, origin_x, origin_y, origin_z, size, x);
    float nearest = 1.0e30f;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const unsigned face = cut_face[6u * cut[cell] + dir];
        if (face == AIR_NONE) {
            continue;
        }
        const unsigned place = fluid_axis_coord(cell % AIR_CELLS, dir / 2u);
        const bool at_change =
            place == ((dir & 1u) != 0u ? 7u : 0u) &&
            side_kind[6u * (cell / AIR_CELLS) + dir] != AIR_SAME;
        const unsigned begin_at = face_record[4u * face + 2u];
        for (unsigned at = begin_at; at < begin_at + face_record[4u * face + 3u];
             ++at) {
            const unsigned hit = run[at];
            const unsigned tri = hit_triangle[hit];
            const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
            float square = 0.0f;
            for (unsigned k = 0; k < 3u; ++k) {
                const float now = (1.0f - b1 - b2) *
                                      pose[3u * triangle[3u * tri] + k] +
                                  b1 * pose[3u * triangle[3u * tri + 1u] + k] +
                                  b2 * pose[3u * triangle[3u * tri + 2u] + k];
                square += (x[k] - now) * (x[k] - now);
            }
            if (square < nearest) {
                nearest = square;
                // The cell is at the near end of the line, against `dir`.
                const unsigned axis = dir / 2u;
                const unsigned i1 = (axis + 1u) % 3u, i2 = (axis + 2u) % 3u;
                const float *a = pose + 3u * triangle[3u * tri];
                const float *b = pose + 3u * triangle[3u * tri + 1u];
                const float *c = pose + 3u * triangle[3u * tri + 2u];
                const float normal = (b[i1] - a[i1]) * (c[i2] - a[i2]) -
                                     (b[i2] - a[i2]) * (c[i1] - a[i1]);
                bool with = (dir & 1u) != 0u ? normal < 0.0f : normal > 0.0f;
                if (at_change) {
                    // The crossing may be on another small cell's line.
                    const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
                    const float v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
                    with = (x[0] - a[0]) * (u[1] * v[2] - u[2] * v[1]) +
                               (x[1] - a[1]) * (u[2] * v[0] - u[0] * v[2]) +
                               (x[2] - a[2]) * (u[0] * v[1] - u[1] * v[0]) >
                           0.0f;
                }
                guide[cell] = 2u * hit + (with ? 1u : 0u);
            }
        }
    }
}

// One cell further from the sheet: a cell takes the nearest of the crossings that
// it and its open neighbors follow. `far` is set where cells further than a block
// from the sheet need one.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_guide_pass(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *word, const unsigned *near_sheet,
    const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *pose, const unsigned *guide,
    unsigned *next, float origin_x, float origin_y, float origin_z, float size,
    unsigned far, unsigned cell) {
    next[cell] = guide[cell];
    if (far == 0u && near_sheet[cell / AIR_CELLS] == 0u) {
        return;
    }
    float x[3];
    fluid_cell_center(level, coord, cell, origin_x, origin_y, origin_z, size, x);
    float nearest = 1.0e30f;
    for (unsigned dir = 0; dir < 7u; ++dir) {
        unsigned follow = guide[cell];
        if (dir < 6u) {
            if (((word[cell] >> dir) & 1u) != 0u) {
                continue;
            }
            const FluidFace face =
                fluid_face(coord, side_kind, side_node, cell, dir);
            if (face.kind == AIR_EDGE) {
                continue;
            }
            follow = guide[face.kind == AIR_FINE ? face.quad[0] : face.other];
            for (unsigned k = 1; face.kind == AIR_FINE && k < 4u; ++k) {
                follow = follow == AIR_NONE ? guide[face.quad[k]] : follow;
            }
        }
        if (follow == AIR_NONE) {
            continue;
        }
        const unsigned hit = follow / 2u;
        const unsigned tri = hit_triangle[hit];
        const float b1 = hit_place[3u * hit], b2 = hit_place[3u * hit + 1u];
        float square = 0.0f;
        for (unsigned k = 0; k < 3u; ++k) {
            const float away =
                x[k] - ((1.0f - b1 - b2) * pose[3u * triangle[3u * tri] + k] +
                        b1 * pose[3u * triangle[3u * tri + 1u] + k] +
                        b2 * pose[3u * triangle[3u * tri + 2u] + k]);
            square += away * away;
        }
        if (square < nearest) {
            nearest = square;
            next[cell] = follow;
        }
    }
}
