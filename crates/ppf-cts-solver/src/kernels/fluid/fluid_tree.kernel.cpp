// File: fluid_tree.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The octree's build on the device. The domain is one cube of side 2^top
// blocks, and a block's key is the Morton code of its place at its level.
//
// THE SPLIT LISTS ARE THE WHOLE TREE. `split` holds, a level at a time from
// `offset[level]` on, the sorted keys of the blocks split there, `splits[level]`
// of them. The blocks of a level are the eight children of each block split one
// level up, so a block's number follows from two binary searches: a split block
// takes its place in its own list, a leaf its slot less the split blocks before
// it. No block needs a thread to have numbered another.
//
// ONE LEVEL AT A TIME. A split block asks for the 26 blocks around it, so for
// the split of their parents, and those are at most eight. Going from the finest
// level up once settles it.

#pragma once

#include "fluid_grid.kernel.cpp"

// The bits of a coordinate, three apart.
[[seam::device_fn]] inline unsigned fluid_spread(unsigned v) {
    v &= 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v << 8u)) & 0x0300F00Fu;
    v = (v | (v << 4u)) & 0x030C30C3u;
    v = (v | (v << 2u)) & 0x09249249u;
    return v;
}

[[seam::device_fn]] inline unsigned fluid_gather_bits(unsigned v) {
    v &= 0x09249249u;
    v = (v | (v >> 2u)) & 0x030C30C3u;
    v = (v | (v >> 4u)) & 0x0300F00Fu;
    v = (v | (v >> 8u)) & 0x030000FFu;
    v = (v | (v >> 16u)) & 0x3FFu;
    return v;
}

[[seam::device_fn]] inline unsigned fluid_key(unsigned x, unsigned y,
                                              unsigned z) {
    return fluid_spread(x) | (fluid_spread(y) << 1u) | (fluid_spread(z) << 2u);
}

// How many keys of a level's split list are below `key`.
[[seam::device_fn]] inline unsigned
fluid_split_below(const unsigned *split, const unsigned *offset,
                  const unsigned *splits, unsigned level, unsigned key) {
    unsigned low = 0u, high = splits[level];
    while (low < high) {
        const unsigned mid = (low + high) / 2u;
        if (split[offset[level] + mid] < key) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    return low;
}

[[seam::device_fn]] inline bool
fluid_split_has(const unsigned *split, const unsigned *offset,
                const unsigned *splits, unsigned level, unsigned key,
                unsigned at) {
    return at < splits[level] && split[offset[level] + at] == key;
}

// The block with `key` at `level`, or AIR_NONE. `first_leaf` and `first_inner`
// are where the level's numbers start.
[[seam::device_fn]] inline unsigned fluid_block_at(
    const unsigned *split, const unsigned *offset, const unsigned *splits,
    const unsigned *first_leaf, const unsigned *first_inner, unsigned top,
    unsigned level, unsigned key) {
    unsigned slot = 0u;
    if (level < top) {
        const unsigned at =
            fluid_split_below(split, offset, splits, level + 1u, key >> 3u);
        if (!fluid_split_has(split, offset, splits, level + 1u, key >> 3u, at)) {
            return AIR_NONE;
        }
        slot = 8u * at + (key & 7u);
    }
    const unsigned below = fluid_split_below(split, offset, splits, level, key);
    if (fluid_split_has(split, offset, splits, level, key, below)) {
        return first_inner[level] + below;
    }
    return first_leaf[level] + slot - below;
}

// What is asked to be split at `level`: first eight a block split one level
// down, then the requests of that level. A request is the level a block must
// exist at and the block's key there, so its parent is split.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_split_ask(
    const unsigned *split, const unsigned *offset, const unsigned *splits,
    const unsigned *request, unsigned *asked, unsigned top, unsigned level,
    unsigned below_slots, unsigned slot) {
    asked[slot] = AIR_NONE;
    if (slot >= below_slots) {
        const unsigned at = 2u * (slot - below_slots);
        if (request[at] + 1u == level) {
            asked[slot] = request[at + 1u] >> 3u;
        }
        return;
    }
    if (slot / 8u >= splits[level - 1u]) {
        return;
    }
    const unsigned key = split[offset[level - 1u] + slot / 8u];
    const unsigned side = 1u << (top + 1u - level);
    unsigned at[3];
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned v = fluid_gather_bits(key >> k);
        if (((slot >> k) & 1u) == 0u) {
            at[k] = v / 2u;
        } else if ((v & 1u) != 0u) {
            if (v + 1u >= side) {
                return;
            }
            at[k] = (v + 1u) / 2u;
        } else {
            if (v == 0u) {
                return;
            }
            at[k] = (v - 1u) / 2u;
        }
    }
    asked[slot] = fluid_key(at[0], at[1], at[2]);
}

// The first of each run of equal keys, counted ahead of a scan.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void
fluid_split_flag(const unsigned *sorted, unsigned *flag, unsigned slot) {
    const bool fresh = sorted[slot] != AIR_NONE &&
                       (slot == 0u || sorted[slot - 1u] != sorted[slot]);
    flag[slot] = fresh ? 1u : 0u;
}

// The level's list. It counts past `room` and writes none past it, so the host
// learns how much was needed.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_split_keep(
    const unsigned *sorted, const unsigned *flag, unsigned *split,
    unsigned *splits, unsigned level, unsigned at, unsigned room,
    unsigned total, unsigned slot) {
    if (slot == total) {
        splits[level] = flag[total];
        return;
    }
    if (flag[slot + 1u] != flag[slot] && flag[slot] < room) {
        split[at + flag[slot]] = sorted[slot];
    }
}

// One block of a level: its place and its links to blocks of other numbers.
// `next` is where a walk goes past its subtree.
[[seam::entry(slot)]]
[[seam::device_fn]] inline void fluid_block_fill(
    const unsigned *split, const unsigned *offset, const unsigned *splits,
    const unsigned *first_leaf, const unsigned *first_inner, unsigned *level_of,
    unsigned *coord, unsigned *parent, unsigned *child, unsigned *around,
    unsigned *next, unsigned top, unsigned level, unsigned slot) {
    const unsigned key =
        level == top ? 0u
                     : 8u * split[offset[level + 1u] + slot / 8u] + (slot & 7u);
    const unsigned below = fluid_split_below(split, offset, splits, level, key);
    const bool inner = fluid_split_has(split, offset, splits, level, key, below);
    const unsigned node = inner ? first_inner[level] + below
                                : first_leaf[level] + slot - below;
    const int side = (int)(1u << (top - level));
    int at[3];
    level_of[node] = level;
    for (unsigned k = 0; k < 3u; ++k) {
        const unsigned v = fluid_gather_bits(key >> k);
        coord[3u * node + k] = v;
        at[k] = (int)v;
    }
    parent[node] = level == top ? (unsigned)AIR_NONE
                                : first_inner[level + 1u] + slot / 8u;
    for (unsigned k = 0; k < 8u; ++k) {
        child[8u * node + k] =
            inner ? fluid_block_at(split, offset, splits, first_leaf, first_inner,
                                   top, level - 1u, 8u * key + k)
                  : (unsigned)AIR_NONE;
    }
    for (unsigned k = 0; k < 27u; ++k) {
        const int x = at[0] + (int)(k % 3u) - 1;
        const int y = at[1] + (int)((k / 3u) % 3u) - 1;
        const int z = at[2] + (int)(k / 9u) - 1;
        const bool out = x < 0 || y < 0 || z < 0 || x >= side || y >= side ||
                         z >= side;
        around[27u * node + k] =
            out ? (unsigned)AIR_NONE
                : fluid_block_at(split, offset, splits, first_leaf, first_inner,
                                 top, level,
                                 fluid_key((unsigned)x, (unsigned)y,
                                           (unsigned)z));
    }
    unsigned up = level, over = key;
    while (up < top && (over & 7u) == 7u) {
        over >>= 3u;
        ++up;
    }
    next[node] = up == top
                     ? (unsigned)AIR_NONE
                     : fluid_block_at(split, offset, splits, first_leaf,
                                      first_inner, top, up, over + 1u);
}

// How a leaf's six sides meet what is behind them.
[[seam::entry(node)]]
[[seam::device_fn]] inline void fluid_block_sides(
    const unsigned *level_of, const unsigned *coord, const unsigned *parent,
    const unsigned *child, const unsigned *around, unsigned *side_kind,
    unsigned *side_node, unsigned leaves, unsigned top, unsigned node) {
    const unsigned side = 1u << (top - level_of[node]);
    for (unsigned dir = 0; dir < 6u; ++dir) {
        const unsigned axis = dir / 2u, up = dir & 1u;
        const unsigned slot = 24u * node + 4u * dir;
        for (unsigned k = 0; k < 4u; ++k) {
            side_node[slot + k] = AIR_NONE;
        }
        const unsigned at = coord[3u * node + axis];
        if (up != 0u ? at + 1u >= side : at == 0u) {
            side_kind[6u * node + dir] = AIR_EDGE;
            continue;
        }
        const unsigned step = axis == 0u ? 1u : (axis == 1u ? 3u : 9u);
        const unsigned k = up != 0u ? 13u + step : 13u - step;
        const unsigned other = around[27u * node + k];
        if (other == AIR_NONE) {
            side_kind[6u * node + dir] = AIR_COARSE;
            side_node[slot] = around[27u * parent[node] + k];
        } else if (other < leaves) {
            side_kind[6u * node + dir] = AIR_SAME;
            side_node[slot] = other;
        } else {
            side_kind[6u * node + dir] = AIR_FINE;
            const unsigned s = (axis + 1u) % 3u, t = (axis + 2u) % 3u;
            for (unsigned q = 0; q < 4u; ++q) {
                side_node[slot + q] =
                    child[8u * other + ((1u - up) << axis) + ((q & 1u) << s) +
                          ((q >> 1u) << t)];
            }
        }
    }
}
