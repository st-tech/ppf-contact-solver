// File: fluid_grid.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The fluid simulator's grid: an octree whose nodes hold 8 x 8 x 8 cells, and
// the walks every fluid kernel shares.
//
// THE TREE. A leaf's cells carry the unknowns. An inner node's cells hold the
// averages of its children, so a coarser reader finds a value at every level
// above a leaf. The host builds the tree (`driver/fluid_sim/tree.rs`) and keeps
// two leaves that touch, by a face, an edge or a corner, within one level.
//
// CELLS. Cell (x, y, z) of node n is `512 n + x + 8 y + 64 z`. Leaves come first
// in the node order. A direction is 0..5: -x, +x, -y, +y, -z, +z.
//
// SHEETS. A surface is a set of blocked faces: a face is blocked when the
// segment between its two cell centers crosses a triangle. Every cell is then on
// one side of the surface as a whole, and any walk that refuses blocked faces
// stays on its side.

#pragma once

enum : unsigned { AIR_NONE = 0xFFFFFFFFu };
enum : unsigned { AIR_CELLS = 512u };
enum : unsigned { AIR_CHANNELS = 3u };

// How a leaf's side meets what is behind it.
enum : unsigned { AIR_SAME = 0u };
enum : unsigned { AIR_COARSE = 1u };
enum : unsigned { AIR_FINE = 2u };
enum : unsigned { AIR_EDGE = 3u };

// A cell's word: six blocked bits by direction, then marks.
enum : unsigned { AIR_BLOCKED = 63u };
enum : unsigned { AIR_CUT = 64u };
// Hair in the cell or across a face of it: its open faces have a part of their own.
enum : unsigned { AIR_HAIR = 128u };

[[seam::device_fn]] inline int fluid_floor(float v) {
    const int whole = (int)v;
    return v < (float)whole ? whole - 1 : whole;
}

// 2^level.
[[seam::device_fn]] inline float fluid_size(unsigned level) {
    return (float)(1u << level);
}

[[seam::device_fn]] inline unsigned fluid_cell(unsigned node, unsigned x,
                                               unsigned y, unsigned z) {
    return AIR_CELLS * node + x + 8u * y + 64u * z;
}

[[seam::device_fn]] inline unsigned fluid_axis_coord(unsigned local,
                                                     unsigned axis) {
    return (local >> (3u * axis)) & 7u;
}

[[seam::device_fn]] inline unsigned fluid_with_coord(unsigned local,
                                                     unsigned axis,
                                                     unsigned value) {
    return (local & ~(7u << (3u * axis))) | (value << (3u * axis));
}

// What lies across one face of a leaf's cell. `kind` SAME: the one neighbor is
// `other`. COARSE: `quad` holds the four small cells of the big face, this cell
// among them, and `other` the big cell. FINE: `quad` holds the four small cells
// behind this big cell's face. EDGE: the domain ends here.
struct FluidFace {
    unsigned kind;
    unsigned other;
    unsigned quad[4];
};

[[seam::device_fn]] inline FluidFace fluid_face(const unsigned *coord,
                                                const unsigned *side_kind,
                                                const unsigned *side_node,
                                                unsigned cell, unsigned dir) {
    FluidFace face;
    face.kind = AIR_SAME;
    face.other = AIR_NONE;
    const unsigned node = cell / AIR_CELLS;
    const unsigned local = cell % AIR_CELLS;
    const unsigned axis = dir / 2u;
    const unsigned up = dir & 1u;
    const unsigned at = fluid_axis_coord(local, axis);
    if (up != 0u ? at < 7u : at > 0u) {
        face.other = AIR_CELLS * node +
                     fluid_with_coord(local, axis, up != 0u ? at + 1u : at - 1u);
        return face;
    }
    const unsigned kind = side_kind[6u * node + dir];
    const unsigned behind = up != 0u ? 0u : 7u;
    face.kind = kind;
    if (kind == AIR_SAME) {
        face.other = AIR_CELLS * side_node[24u * node + 4u * dir] +
                     fluid_with_coord(local, axis, behind);
        return face;
    }
    if (kind == AIR_EDGE) {
        return face;
    }
    const unsigned s = (axis + 1u) % 3u;
    const unsigned t = (axis + 2u) % 3u;
    const unsigned as = fluid_axis_coord(local, s);
    const unsigned at_t = fluid_axis_coord(local, t);
    if (kind == AIR_COARSE) {
        for (unsigned k = 0; k < 4u; ++k) {
            face.quad[k] =
                AIR_CELLS * node +
                fluid_with_coord(
                    fluid_with_coord(local, s, (as & 6u) + (k & 1u)), t,
                    (at_t & 6u) + (k >> 1u));
        }
        const unsigned bs = 4u * (coord[3u * node + s] & 1u) + as / 2u;
        const unsigned bt = 4u * (coord[3u * node + t] & 1u) + at_t / 2u;
        face.other =
            AIR_CELLS * side_node[24u * node + 4u * dir] +
            fluid_with_coord(
                fluid_with_coord(fluid_with_coord(0u, axis, behind), s, bs), t,
                bt);
        return face;
    }
    const unsigned child = as / 4u + 2u * (at_t / 4u);
    const unsigned small = side_node[24u * node + 4u * dir + child];
    for (unsigned k = 0; k < 4u; ++k) {
        face.quad[k] =
            AIR_CELLS * small +
            fluid_with_coord(
                fluid_with_coord(fluid_with_coord(0u, axis, behind), s,
                                 2u * (as % 4u) + (k & 1u)),
                t, 2u * (at_t % 4u) + (k >> 1u));
    }
    return face;
}

[[seam::device_fn]] inline float
fluid_quad_mean(const float *value, [[seam::thread]] const FluidFace &face) {
    return 0.25f * ((value[face.quad[0]] + value[face.quad[1]]) +
                    (value[face.quad[2]] + value[face.quad[3]]));
}

// THE COUPLING ACROSS AN OPEN FACE: its weight, and the difference of the two
// pressures it acts on, this cell's side first.
//
// At a level change the gradient of the big face is taken between the mean of
// the four small cells and the big one, over the 1.5 small cells between them
// (Losasso et al. 2006, Ando and Batty 2020), so it points along the face's
// normal and the pressure stays second order. Each small cell carries a quarter
// of the big face's flux. Weights are in units of the finest cell.
struct FluidLink {
    unsigned kind;
    float weight;
    float jump;
};

[[seam::device_fn]] inline FluidLink
fluid_link(const unsigned *coord, const unsigned *side_kind,
           const unsigned *side_node, const float *x, unsigned cell,
           unsigned dir, float size) {
    const FluidFace face = fluid_face(coord, side_kind, side_node, cell, dir);
    FluidLink link;
    link.kind = face.kind;
    if (face.kind == AIR_SAME) {
        link.weight = size;
        link.jump = x[cell] - x[face.other];
    } else if (face.kind == AIR_COARSE) {
        link.weight = 0.66666667f * size;
        link.jump = fluid_quad_mean(x, face) - x[face.other];
    } else if (face.kind == AIR_FINE) {
        link.weight = 1.33333333f * size;
        link.jump = x[cell] - fluid_quad_mean(x, face);
    } else {
        link.weight = 2.0f * size;
        link.jump = x[cell];
    }
    return link;
}

// The node of the same level at an offset of -1, 0 or 1 a side.
[[seam::device_fn]] inline unsigned
fluid_around(const unsigned *around, unsigned node, int dx, int dy, int dz) {
    return around[27u * node +
                  (unsigned)((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1))];
}

// The cell of `node`'s level at (x, y, z), up to one node outside it on each
// side, or AIR_NONE where that level has no node.
[[seam::device_fn]] inline unsigned
fluid_reach(const unsigned *around, unsigned node, int x, int y, int z) {
    const int nx = x < 0 ? -1 : (x > 7 ? 1 : 0);
    const int ny = y < 0 ? -1 : (y > 7 ? 1 : 0);
    const int nz = z < 0 ? -1 : (z > 7 ? 1 : 0);
    unsigned at = node;
    if (nx != 0 || ny != 0 || nz != 0) {
        at = fluid_around(around, node, nx, ny, nz);
        if (at == AIR_NONE) {
            return AIR_NONE;
        }
    }
    return fluid_cell(at, (unsigned)(x - 8 * nx), (unsigned)(y - 8 * ny),
                      (unsigned)(z - 8 * nz));
}

// One cell's share of the averages an inner node holds. `first` is the first
// inner node of the level being filled; levels go from the finest up.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void
fluid_average_cell(const unsigned *child, float *value, unsigned stride,
                   unsigned channels, unsigned first, unsigned slot) {
    const unsigned node = first + slot / AIR_CELLS;
    const unsigned local = slot % AIR_CELLS;
    const unsigned x = local & 7u, y = (local >> 3u) & 7u, z = local >> 6u;
    const unsigned below =
        child[8u * node + (x >> 2u) + 2u * (y >> 2u) + 4u * (z >> 2u)];
    const unsigned base =
        fluid_cell(below, 2u * (x & 3u), 2u * (y & 3u), 2u * (z & 3u));
    for (unsigned c = 0; c < channels; ++c) {
        float sum = 0.0f;
        for (unsigned k = 0; k < 8u; ++k) {
            sum += value[stride * c + base + (k & 1u) + 8u * ((k >> 1u) & 1u) +
                         64u * (k >> 2u)];
        }
        value[stride * c + AIR_CELLS * node + local] = 0.125f * sum;
    }
}
