// File: fluid_pocket.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Sealed pockets of air: the regions of cells that open faces join and that do
// not reach the outside. `driver/fluid_sim/pockets.rs` keeps each one's amount.
//
// A POCKET'S BALANCE. The grid takes a curved sheet as steps, so the volume its
// blocked faces sweep is off by about a hundredth, and a stiff pocket makes a
// false pressure of that. The triangles know the volume exactly. So a pocket's
// mean pressure acts on its triangles and not on the grid's faces, and the flow
// into a pocket is its triangles'. With D the faces' flow out of the cells, G
// the triangles' flow out of the pocket and w a cell's share of its volume, the
// pressure solve uses D + w (G - sum of D over the pocket) in place of D, and
// the transpose of that for the push, so the operator stays symmetric.
//
// SUMS over a pocket are 64 bit integers in two words, added with a carry. They
// come out the same in any order, and a pocket that stands still keeps its
// volume to the last bit.

#pragma once

#include "fluid_pressure.kernel.cpp"

// A cell that is in no pocket, and a triangle's side that no cell tells about.
enum : unsigned { AIR_OUTSIDE = 0xFFFFFFFEu };
enum : unsigned { AIR_UNKNOWN = 0xFFFFFFFDu };
// Pockets a triangle's side can be shared by.
enum : unsigned { AIR_SHARERS = 4u };
// Words a pocket's tally has: its cells' volume, its open edges, one unused, and
// eight sums each over the pose now and the one before.
enum : unsigned { AIR_TALLY = 4u, AIR_HELD = 10u };

// `value`, of a size under 2^63, as a whole number.
[[seam::device_fn]] inline void fluid_long_from(float value,
                                                [[seam::thread]] unsigned &low,
                                                [[seam::thread]] unsigned &high) {
    const float size = fmath::min(fmath::abs(value), 9.0e18f);
    high = (unsigned)(size * 2.3283064365386963e-10f);
    low = (unsigned)(size - (float)high * 4294967296.0f);
    if (value < 0.0f) {
        low = ~low + 1u;
        high = ~high + (low == 0u ? 1u : 0u);
    }
}

[[seam::device_fn]] inline void fluid_long_put(compute::atomic_uint_t *sum,
                                               unsigned slot, unsigned low,
                                               unsigned high) {
    if (low == 0u && high == 0u) {
        return;
    }
    const unsigned before = compute::atomic_add(sum + slot, low);
    compute::atomic_add(sum + slot + 1u,
                        high + (before + low < before ? 1u : 0u));
}

// Add `value` to the number at `slot`.
[[seam::device_fn]] inline void fluid_long_add(compute::atomic_uint_t *sum,
                                               unsigned slot, float value) {
    unsigned low, high;
    fluid_long_from(value, low, high);
    fluid_long_put(sum, slot, low, high);
}

[[seam::device_fn]] inline float fluid_long_value(unsigned low, unsigned high) {
    const bool negative = (high >> 31u) != 0u;
    if (negative) {
        low = ~low + 1u;
        high = ~high + (low == 0u ? 1u : 0u);
    }
    const float size = (float)high * 4294967296.0f + (float)low;
    return negative ? -size : size;
}

// ---------------------------------------------------------------------------
// The regions. Every cell points to one of its region with a number no lower
// than its own. A round halves the paths and then hangs each root that meets a
// higher one under it, so the rounds grow with the logarithm of a region's
// length. At the end every cell points to its region's highest cell.

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_region_first(const unsigned *word,
                                                   const unsigned *node_cut,
                                                   unsigned *link,
                                                   unsigned cell) {
    const unsigned local = cell % AIR_CELLS;
    if (node_cut[cell / AIR_CELLS] == 0u) {
        link[cell] = cell - local + 511u;
        return;
    }
    link[cell] = cell;
    for (unsigned axis = 3u; axis-- > 0u;) {
        if (fluid_axis_coord(local, axis) < 7u &&
            !fluid_is_blocked(word[cell], 2u * axis + 1u)) {
            link[cell] = cell + (1u << (3u * axis));
            return;
        }
    }
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_region_jump(const unsigned *link,
                                                  unsigned *root,
                                                  unsigned cell) {
    root[cell] = link[link[cell]];
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_region_hook(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *word, const unsigned *node_cut, const unsigned *root,
    compute::atomic_uint_t *link, compute::atomic_uint_t *unsettled,
    unsigned cell) {
    const unsigned local = cell % AIR_CELLS;
    const bool whole = node_cut[cell / AIR_CELLS] == 0u;
    const unsigned mine = root[cell];
    unsigned high = mine;
    bool differ = false;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const unsigned at = fluid_axis_coord(local, dir / 2u);
        const bool inside = (dir & 1u) != 0u ? at < 7u : at > 0u;
        if ((whole && inside) || fluid_is_blocked(word[cell], dir)) {
            continue;
        }
        const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
        if (face.kind == AIR_EDGE) {
            continue;
        }
        const unsigned many = face.kind == AIR_FINE ? 4u : 1u;
        for (unsigned k = 0; k < many; ++k) {
            const unsigned other =
                root[face.kind == AIR_FINE ? face.quad[k] : face.other];
            differ = differ || other != mine;
            high = other > high ? other : high;
        }
    }
    if (differ) {
        compute::atomic_store(unsettled, 1u);
    }
    // Only a root is hung, and only by a cell of its own tree; any other cell
    // writes its own pointer alone.
    if (high > mine && root[mine] == mine) {
        compute::atomic_store(link + mine, high);
    }
    if (mine != cell) {
        compute::atomic_store(link + cell, mine);
    }
}

// Mark the regions that reach the domain's edge.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_region_edge(
    const unsigned *side_kind, const unsigned *word, const unsigned *root,
    compute::atomic_uint_t *outside, unsigned cell) {
    const unsigned node = cell / AIR_CELLS, local = cell % AIR_CELLS;
    for (unsigned dir = 0; dir < 6u; ++dir) {
        if (side_kind[6u * node + dir] == AIR_EDGE &&
            fluid_axis_coord(local, dir / 2u) == ((dir & 1u) != 0u ? 7u : 0u) &&
            !fluid_is_blocked(word[cell], dir)) {
            compute::atomic_store(outside + root[cell], 1u);
            return;
        }
    }
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_region_flag(const unsigned *root,
                                                  const unsigned *outside,
                                                  unsigned *number,
                                                  unsigned cell) {
    number[cell] = root[cell] == cell && outside[cell] == 0u ? 1u : 0u;
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_region_number(
    const unsigned *root, const unsigned *outside, const unsigned *number,
    unsigned *pocket, unsigned cell) {
    pocket[cell] = outside[root[cell]] == 0u ? number[root[cell]]
                                             : (unsigned)AIR_OUTSIDE;
}

// ---------------------------------------------------------------------------
// The triangles' sides. Side 0 is behind a triangle, side 1 the one its normal
// points to.

// A crossing's side that faces another crossing and no cell: the triangle's side
// it faces, with this added.
enum : unsigned { AIR_GAP = 0x80000000u };

[[seam::device_fn]] inline bool fluid_is_gap(unsigned region) {
    return (region >> 30u) == 2u;
}

// What each crossing of a face has on its two sides. The crossing nearest to a
// cell has that cell's region on the side toward it. Between two crossings there
// is no cell to tell, and each has the other's side.
[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_hit_side(
    const unsigned *coord, const unsigned *side_kind, const unsigned *side_node,
    const unsigned *face_record, const unsigned *run,
    const unsigned *hit_triangle, const float *hit_place,
    const unsigned *triangle, const float *pose, const unsigned *pocket,
    unsigned *hit_side, unsigned face) {
    const unsigned owner = face_record[4u * face];
    const unsigned dir = face_record[4u * face + 1u];
    const unsigned from = face_record[4u * face + 2u];
    const unsigned end = from + face_record[4u * face + 3u];
    const FluidFace f = fluid_face(coord, side_kind, side_node, owner, dir);
    const unsigned mine = pocket[owner];
    const unsigned other =
        f.kind == AIR_EDGE ? (unsigned)AIR_OUTSIDE : pocket[f.other];
    const bool up = (dir & 1u) != 0u;
    // From the lower cell to the upper one, by depth and then by place in the run.
    unsigned below = AIR_NONE, below_side = 0u;
    for (unsigned step = from; step < end; ++step) {
        unsigned next = AIR_NONE;
        for (unsigned at = from; at < end; ++at) {
            const float depth = hit_place[3u * run[at] + 2u];
            const float last =
                below == AIR_NONE ? 0.0f : hit_place[3u * run[below] + 2u];
            const bool past = below == AIR_NONE || depth > last ||
                              (depth == last && at > below);
            if (past && (next == AIR_NONE ||
                         depth < hit_place[3u * run[next] + 2u])) {
                next = at;
            }
        }
        if (next == AIR_NONE) {
            return;
        }
        const unsigned hit = run[next];
        const unsigned tri = hit_triangle[hit];
        float n[3];
        fluid_triangle_normal(triangle, pose, tri, n);
        const unsigned lower = n[dir / 2u] > 0.0f ? 0u : 1u;
        if (below == AIR_NONE) {
            hit_side[2u * hit + lower] = up ? mine : other;
        } else {
            const unsigned under = run[below];
            hit_side[2u * hit + lower] =
                AIR_GAP + 2u * hit_triangle[under] + below_side;
            hit_side[2u * under + below_side] = AIR_GAP + 2u * tri + lower;
        }
        hit_side[2u * hit + 1u - lower] = up ? other : mine;
        below = next;
        below_side = 1u - lower;
    }
}

// Each side of a triangle takes the regions its crossings tell, each by its share
// of them, and `side` the one with the most.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_side_vote(
    const unsigned *pairs, const unsigned *hits, const unsigned *hit_side,
    unsigned *sharer, float *share, unsigned *side, float *away, unsigned tri) {
    const unsigned from = hits[pairs[tri]], end = hits[pairs[tri + 1u]];
    for (unsigned s = 0; s < 2u; ++s) {
        unsigned label[AIR_SHARERS] = {AIR_NONE, AIR_NONE, AIR_NONE, AIR_NONE};
        unsigned votes[AIR_SHARERS] = {0u, 0u, 0u, 0u};
        unsigned told = 0u;
        for (unsigned hit = from; hit < end; ++hit) {
            const unsigned region = hit_side[2u * hit + s];
            if (fluid_is_gap(region)) {
                continue;
            }
            ++told;
            for (unsigned k = 0; k < AIR_SHARERS; ++k) {
                if (votes[k] == 0u || label[k] == region) {
                    label[k] = region;
                    ++votes[k];
                    break;
                }
            }
        }
        unsigned best = 0u;
        for (unsigned k = 0; k < AIR_SHARERS; ++k) {
            const unsigned slot = 2u * AIR_SHARERS * tri + AIR_SHARERS * s + k;
            sharer[slot] = label[k];
            share[slot] =
                told > 0u ? fmath::div((float)votes[k], (float)told) : 0.0f;
            if (votes[k] > votes[best] ||
                (votes[k] == votes[best] && label[k] < label[best])) {
                best = k;
            }
        }
        side[2u * tri + s] = told > 0u ? label[best] : (unsigned)AIR_UNKNOWN;
        away[2u * tri + s] = 0.0f;
    }
}

// A triangle between the grid's lines has no crossing, and one that a line only
// grazes may have no cell on a side. Such a side takes the region of the sides it
// meets over its edges, one triangle further a pass and no more than two cells:
// past that two sheets lie on each other, and there is no air between them.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_side_spread(
    const unsigned *beside, const unsigned *triangle, const float *pose,
    const unsigned *side, const float *away, unsigned *next, float *next_away,
    unsigned *sharer, float *share, compute::atomic_uint_t *unsettled,
    float cell, unsigned slot) {
    next[slot] = side[slot];
    next_away[slot] = away[slot];
    if (side[slot] != AIR_UNKNOWN) {
        return;
    }
    unsigned region = AIR_UNKNOWN;
    float nearest = 2.0f;
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned other = beside[3u * slot + k];
        if (other == AIR_NONE || side[other] == AIR_UNKNOWN) {
            continue;
        }
        float square = 0.0f;
        for (unsigned a = 0; a < 3u; ++a) {
            float apart = 0.0f;
            for (unsigned c = 0; c < 3u; ++c) {
                apart += pose[3u * triangle[3u * (slot / 2u) + c] + a] -
                         pose[3u * triangle[3u * (other / 2u) + c] + a];
            }
            square += apart * apart;
        }
        const float far =
            away[other] + fmath::div(0.33333333f * fmath::sqrt(square), cell);
        // A neighbor a cell knows of tells its side whatever its size.
        if ((away[other] == 0.0f && region == AIR_UNKNOWN) || far < nearest ||
            (far == nearest && side[other] < region)) {
            nearest = far;
            region = side[other];
        }
    }
    if (region != AIR_UNKNOWN) {
        next[slot] = region;
        next_away[slot] = fmath::max(nearest, 1.0e-6f);
        sharer[AIR_SHARERS * slot] = region;
        share[AIR_SHARERS * slot] = 1.0f;
        compute::atomic_store(unsettled, 1u);
    }
}

// Two sides that face each other over a gap have the same air between them, a
// pocket's where a line grazes a bulge, or none where one sheet lies on another.
// Sides that do not agree are of the second kind. With `mend` they are given to
// the outside, and the sides no line tells about are asked again.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_side_agree(
    const unsigned *pairs, const unsigned *hits, const unsigned *hit_side,
    const unsigned *side, const float *away, unsigned *next, float *next_away,
    unsigned *sharer, float *share, compute::atomic_uint_t *disagree,
    unsigned mend, unsigned tri) {
    const unsigned from = hits[pairs[tri]], end = hits[pairs[tri + 1u]];
    for (unsigned s = 0; s < 2u; ++s) {
        const unsigned slot = 2u * tri + s;
        bool same = true;
        if (away[slot] > 0.0f || side[slot] == AIR_UNKNOWN) {
            for (unsigned hit = from; hit < end; ++hit) {
                const unsigned facing = hit_side[2u * hit + s] - AIR_GAP;
                same = same && side[facing] == side[slot];
            }
        }
        if (mend == 0u) {
            if (!same) {
                compute::atomic_store(disagree, 1u);
            }
            continue;
        }
        next[slot] = side[slot];
        next_away[slot] = 0.0f;
        if (!same) {
            next[slot] = AIR_OUTSIDE;
            sharer[AIR_SHARERS * slot] = AIR_OUTSIDE;
            share[AIR_SHARERS * slot] = 1.0f;
        } else if (away[slot] > 0.0f && end == from) {
            next[slot] = AIR_UNKNOWN;
            sharer[AIR_SHARERS * slot] = AIR_NONE;
            share[AIR_SHARERS * slot] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// A pocket's measures.

// The volume of its cells, in finest cells.
[[seam::entry(node)]]
[[seam::device_fn]] inline void fluid_tally_node(const unsigned *level,
                                                 const unsigned *pocket,
                                                 compute::atomic_uint_t *tally,
                                                 unsigned node) {
    const float volume = fluid_size(level[node]) * fluid_size(level[node]) *
                         fluid_size(level[node]);
    unsigned current = AIR_OUTSIDE;
    float sum = 0.0f;
    for (unsigned k = 0; k <= AIR_CELLS; ++k) {
        const unsigned id = k < AIR_CELLS ? pocket[AIR_CELLS * node + k]
                                          : (unsigned)AIR_OUTSIDE;
        if (id != current) {
            if (current != AIR_OUTSIDE) {
                fluid_long_add(tally, AIR_TALLY * current, sum);
            }
            current = id;
            sum = 0.0f;
        }
        sum += volume;
    }
}

// Whether a pocket has a side with no neighbor or one of another region: its word 2
// is then 1. Word 3 is 1 where it has a side at all. A pocket with the second and
// not the first is closed by the mesh alone, and one that sheets close by touching
// has their rims.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_tally_open(
    const unsigned *beside, const unsigned *side, const unsigned *sharer,
    const float *share, compute::atomic_uint_t *tally, unsigned tri) {
    for (unsigned at = 0; at < 2u * AIR_SHARERS; ++at) {
        const unsigned slot = 2u * AIR_SHARERS * tri + at;
        const unsigned id = sharer[slot];
        if (id >= AIR_UNKNOWN || !(share[slot] > 0.0f)) {
            continue;
        }
        bool open = share[slot] < 1.0f;
        for (unsigned k = 0; k < 3u; ++k) {
            const unsigned other =
                beside[3u * (2u * tri + at / AIR_SHARERS) + k];
            open = open || other == AIR_NONE || side[other] != id;
        }
        compute::atomic_store(tally + AIR_TALLY * id + (open ? 2u : 3u), 1u);
    }
}

// ---------------------------------------------------------------------------
// The air a closed mesh holds. `held` says for a triangle's side which one it
// encloses, and goes on saying it when a fold hides the side from the grid, so the
// sides of one are always a closed surface.

// Which held air each pocket is a part of, plus one. All its sides that hold any
// hold the same.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_held_find(
    const unsigned *held, const unsigned *sharer, const float *share,
    compute::atomic_uint_t *part_of, unsigned slot) {
    if (held[slot] == AIR_NONE) {
        return;
    }
    for (unsigned k = 0; k < AIR_SHARERS; ++k) {
        const unsigned id = sharer[AIR_SHARERS * slot + k];
        if (id < AIR_UNKNOWN && share[AIR_SHARERS * slot + k] > 0.0f) {
            compute::atomic_store(part_of + id, held[slot] + 1u);
        }
    }
}

// The sides of a pocket that a mesh was found to close.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_held_take(const unsigned *side,
                                                const unsigned *part_of,
                                                unsigned *held, unsigned slot) {
    if (held[slot] == AIR_NONE && side[slot] < AIR_UNKNOWN &&
        part_of[side[slot]] != 0u) {
        held[slot] = part_of[side[slot]] - 1u;
    }
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_held_cell(const unsigned *pocket,
                                                const unsigned *part_of,
                                                unsigned *air, unsigned cell) {
    const unsigned id = pocket[cell];
    air[cell] = id < AIR_UNKNOWN && part_of[id] != 0u
                    ? part_of[id] - 1u
                    : (unsigned)AIR_OUTSIDE;
}

// Triangles one thread sums for itself first, as most add to the same few airs and
// a device takes such sums one after another. They are whole numbers, which come
// out the same in any order.
enum : unsigned { AIR_RUN = 32u };

struct FluidHeld {
    unsigned word[AIR_HELD];
};

[[seam::device_fn]] inline void fluid_held_put(compute::atomic_uint_t *tally,
                                               unsigned id,
                                               [[seam::thread]] FluidHeld &own) {
    if (id != AIR_NONE) {
        for (unsigned k = 0; k < AIR_HELD; k += 2u) {
            fluid_long_put(tally, AIR_HELD * id + k, own.word[k],
                           own.word[k + 1u]);
        }
    }
    for (unsigned k = 0; k < AIR_HELD; ++k) {
        own.word[k] = 0u;
    }
}

[[seam::device_fn]] inline void fluid_held_add([[seam::thread]] FluidHeld &own,
                                               unsigned slot, float value) {
    unsigned low, high;
    fluid_long_from(value, low, high);
    const unsigned sum = own.word[slot] + low;
    own.word[slot + 1u] += high + (sum < low ? 1u : 0u);
    own.word[slot] = sum;
}

// The volume of each held air in finest cells, by the tetrahedra from its `apex` to
// its sides, then the sum of the sides' first corners from there, for the next
// apex, and their number. A sum's unit is 2^-20.
[[seam::entry(run)]]
[[seam::device_fn]] inline void fluid_held_run(
    const unsigned *triangle, const float *pose, const unsigned *held,
    const float *apex, compute::atomic_uint_t *tally, float size,
    unsigned triangles, unsigned run) {
    FluidHeld own;
    unsigned current = AIR_NONE;
    fluid_held_put(tally, current, own);
    for (unsigned turn = 0; turn < 2u * AIR_RUN; ++turn) {
        const unsigned tri = AIR_RUN * run + turn / 2u;
        if (tri >= triangles) {
            break;
        }
        const unsigned s = turn & 1u;
        const unsigned id = held[2u * tri + s];
        if (id == AIR_NONE) {
            continue;
        }
        if (id != current) {
            fluid_held_put(tally, current, own);
            current = id;
        }
        float a[3], e1[3], e2[3];
        for (unsigned k = 0; k < 3u; ++k) {
            const float p = pose[3u * triangle[3u * tri] + k];
            a[k] = fmath::div(p - apex[3u * id + k], size);
            e1[k] = fmath::div(pose[3u * triangle[3u * tri + 1u] + k] - p, size);
            e2[k] = fmath::div(pose[3u * triangle[3u * tri + 2u] + k] - p, size);
        }
        const float six = a[0] * (e1[1] * e2[2] - e1[2] * e2[1]) +
                          a[1] * (e1[2] * e2[0] - e1[0] * e2[2]) +
                          a[2] * (e1[0] * e2[1] - e1[1] * e2[0]);
        fluid_held_add(own, 0u, (s == 0u ? 174762.67f : -174762.67f) * six);
        for (unsigned k = 0; k < 3u; ++k) {
            fluid_held_add(own, 2u + 2u * k, 1048576.0f * a[k]);
        }
        fluid_held_add(own, 8u, 1.0f);
    }
    fluid_held_put(tally, current, own);
}

// ---------------------------------------------------------------------------
// The pockets in the pressure solve.

// Cells one thread sums, a part of a leaf: a whole one takes longer than the
// sums it saves.
enum : unsigned { AIR_PART = 64u };

// The mean of `x` over each pocket: a part of a leaf at a time, then the sums as
// numbers, which also clears them.
[[seam::entry(piece)]]
[[seam::device_fn]] inline void fluid_pocket_mean_part(
    const unsigned *level, const unsigned *pocket, const float *inverse,
    const float *x, compute::atomic_uint_t *sum, float per_unit, unsigned piece) {
    const unsigned node = piece / (AIR_CELLS / AIR_PART);
    const float volume = fluid_size(level[node]) * fluid_size(level[node]) *
                         fluid_size(level[node]);
    unsigned current = AIR_OUTSIDE;
    float part = 0.0f;
    for (unsigned k = 0; k <= AIR_PART; ++k) {
        const unsigned cell = AIR_PART * piece + k;
        const unsigned id =
            k < AIR_PART ? pocket[cell] : (unsigned)AIR_OUTSIDE;
        if (id != current) {
            if (current != AIR_OUTSIDE) {
                fluid_long_add(sum, 2u * current,
                               per_unit * (volume * inverse[current]) * part);
            }
            current = id;
            part = 0.0f;
        }
        if (id != AIR_OUTSIDE) {
            part += x[cell];
        }
    }
}

[[seam::entry(id)]]
[[seam::device_fn]] inline void fluid_pocket_settle(unsigned *sum, float *value,
                                                    float unit, unsigned id) {
    value[id] = unit * fluid_long_value(sum[2u * id], sum[2u * id + 1u]);
    sum[2u * id] = 0u;
    sum[2u * id + 1u] = 0u;
}

// y = x + sign * value of the cell's pocket.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_pocket_shift(
    const unsigned *pocket, const float *value, const float *x, float *y,
    float sign, unsigned cell) {
    const unsigned id = pocket[cell];
    y[cell] = id < AIR_UNKNOWN ? x[cell] + sign * value[id] : x[cell];
}

// The held airs' pressure on a triangle, a third of it for each corner.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_pocket_force(
    const unsigned *triangle, const float *pose, const unsigned *held,
    const float *value, float *third, float cell, unsigned tri) {
    float sum = 0.0f;
    for (unsigned s = 0; s < 2u; ++s) {
        const unsigned id = held[2u * tri + s];
        if (id != AIR_NONE) {
            sum += s == 0u ? value[id] : -value[id];
        }
    }
    float e1[3], e2[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const float a = pose[3u * triangle[3u * tri] + k];
        e1[k] = fmath::div(pose[3u * triangle[3u * tri + 1u] + k] - a, cell);
        e2[k] = fmath::div(pose[3u * triangle[3u * tri + 2u] + k] - a, cell);
    }
    const float part = 0.16666667f * sum;
    third[3u * tri] = part * (e1[1] * e2[2] - e1[2] * e2[1]);
    third[3u * tri + 1u] = part * (e1[2] * e2[0] - e1[0] * e2[2]);
    third[3u * tri + 2u] = part * (e1[0] * e2[1] - e1[1] * e2[0]);
}

// That push as a change of velocity, added to `change`.
[[seam::entry(vert)]]
[[seam::device_fn]] inline void fluid_pocket_change(
    const unsigned *corner_offset, const unsigned *corner_index,
    const float *third, const float *inverse, float *change, float scale,
    unsigned vert) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (unsigned at = corner_offset[vert]; at < corner_offset[vert + 1u];
         ++at) {
        for (unsigned k = 0; k < 3u; ++k) {
            sum[k] += third[3u * (corner_index[at] / 3u) + k];
        }
    }
    float by[3];
    fluid_yield(inverse, scale, vert, sum, by);
    for (unsigned k = 0; k < 3u; ++k) {
        change[3u * vert + k] += by[k];
    }
}

// The flow out of each held air by its triangles, and from that the flow by the
// grid's faces taken off.
[[seam::entry(tri)]]
[[seam::device_fn]] inline void fluid_pocket_flow(
    const unsigned *triangle, const float *pose, const unsigned *held,
    const float *velocity, compute::atomic_uint_t *sum, float cell,
    float per_unit, unsigned tri) {
    if (held[2u * tri] == AIR_NONE && held[2u * tri + 1u] == AIR_NONE) {
        return;
    }
    float e1[3], e2[3], mean[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned i = 3u * triangle[3u * tri] + k;
        const unsigned j = 3u * triangle[3u * tri + 1u] + k;
        const unsigned l = 3u * triangle[3u * tri + 2u] + k;
        e1[k] = fmath::div(pose[j] - pose[i], cell);
        e2[k] = fmath::div(pose[l] - pose[i], cell);
        mean[k] = velocity[i] + velocity[j] + velocity[l];
    }
    const float flow = 0.16666667f * per_unit *
                       (mean[0] * (e1[1] * e2[2] - e1[2] * e2[1]) +
                        mean[1] * (e1[2] * e2[0] - e1[0] * e2[2]) +
                        mean[2] * (e1[0] * e2[1] - e1[1] * e2[0]));
    for (unsigned s = 0; s < 2u; ++s) {
        const unsigned id = held[2u * tri + s];
        if (id != AIR_NONE) {
            fluid_long_add(sum, 2u * id, s == 0u ? flow : -flow);
        }
    }
}

[[seam::entry(face)]]
[[seam::device_fn]] inline void fluid_pocket_face_flow(
    const unsigned *level, const unsigned *coord, const unsigned *side_kind,
    const unsigned *side_node, const unsigned *face_record,
    const unsigned *pocket, const float *speed, compute::atomic_uint_t *sum,
    float per_unit, unsigned face) {
    const unsigned owner = face_record[4u * face];
    const unsigned dir = face_record[4u * face + 1u];
    const float size = fluid_size(level[owner / AIR_CELLS]);
    const FluidFace f = fluid_face(coord, side_kind, side_node, owner, dir);
    const float flow = per_unit * size * size *
                       ((dir & 1u) != 0u ? speed[face] : -speed[face]);
    const unsigned many = f.kind == AIR_COARSE ? 4u : 1u;
    for (unsigned k = 0; k < many; ++k) {
        const unsigned id = pocket[f.kind == AIR_COARSE ? f.quad[k] : owner];
        if (id < AIR_UNKNOWN) {
            fluid_long_add(sum, 2u * id, -flow);
        }
    }
    if (f.kind != AIR_EDGE && pocket[f.other] < AIR_UNKNOWN) {
        fluid_long_add(sum, 2u * pocket[f.other], (float)many * flow);
    }
}

// The difference spread over the pocket's cells, and what the pocket stores
// beside `store`, which the grid's rows already have.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void fluid_pocket_balance(
    const unsigned *level, const unsigned *pocket, const float *inverse,
    const float *more, const float *flow, const float *x, float *y, float sign,
    unsigned cell) {
    const unsigned id = pocket[cell];
    if (id >= AIR_UNKNOWN) {
        return;
    }
    const float size = fluid_size(level[cell / AIR_CELLS]);
    y[cell] += size * size * size *
               (sign * inverse[id] * flow[id] + more[id] * x[cell]);
}

// Air that slides along a sheet leaves no pocket: what the grid's steps make of
// `fluid_slide_cell` in sum over one is taken off its cells again.
[[seam::entry(cell)]]
[[seam::device_fn]] inline void
fluid_pocket_slide_sum(const unsigned *pocket, const float *slide,
                       compute::atomic_uint_t *sum, float per_unit,
                       unsigned cell) {
    if (slide[cell] != 0.0f && pocket[cell] < AIR_UNKNOWN) {
        fluid_long_add(sum, 2u * pocket[cell], per_unit * slide[cell]);
    }
}

[[seam::entry(cell)]]
[[seam::device_fn]] inline void
fluid_pocket_slide_even(const unsigned *level, const unsigned *pocket,
                        const float *inverse, const float *flow, float *slide,
                        unsigned cell) {
    const unsigned id = pocket[cell];
    if (id < AIR_UNKNOWN) {
        const float size = fluid_size(level[cell / AIR_CELLS]);
        slide[cell] -= size * size * size * inverse[id] * flow[id];
    }
}
