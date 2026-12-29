// File: aabb_traversal.kernel.cpp
// Code: GitHub Copilot
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#pragma once

// A NEUTRAL KERNEL SOURCE. This file is plain C++ and belongs to no backend: no
// preprocessor conditional, no macro of its own, and no spelling that only nvcc
// or only the Metal shader compiler accepts. ppf-cts-compute/seam/kernelgen.py
// renders it into the three forms the three compilers read. The two facts a
// backend cannot infer are written as C++ attributes: `[[seam::device_fn]]` is
// the execution space, and `[[seam::device]]` and `[[seam::thread]]` are the
// address spaces MSL requires on every pointer and reference type; CUDA and the
// host have one address space and are handed the same declarations with it
// removed.
//
// The tree is `[[seam::device]]` because it is one allocation every thread
// reads. Everything else the query touches is this thread's own: the visitor,
// the query primitive and the diagnostic handle.
//
// No include of its own. `AABB` arrives from whatever declares it for the
// backend that is compiling, which is data.hpp under nvcc and on the host and
// the shader prologue's aliases under MSL.
//
// DIAG_ASSERT4 IS NOT A PLATFORM BRANCH AND STAYS A MACRO. It records __FILE__
// and __LINE__ of the failing check, which no function can read for its caller,
// and it is defined outside this file by each backend's diagnostic channel:
// diagnostics/diagnostics.hpp under nvcc, metal/diagnostics.mm for the
// shader, and a `((void)0)` stub in the host oracle. Nothing about its spelling
// differs between backends here.

// THE PRUNE TEST LIVES NEXT DOOR. `aabb_overlap` is in `aabb.kernel.cpp`, and
// this file is rendered and compiled ON ITS OWN by `entry-check`, so the symbol
// has to arrive by a quoted include rather than by whatever the host
// translation unit happened to pull in first.
#include "aabb.kernel.cpp"

// EVERY LEAF WHOSE BOX THE QUERY TOUCHES, in the tree's own order.
//
// NO STACK. A node says where to go next either way: into its first child when
// the query touches its box, past its whole subtree when it does not. The nodes
// lie in preorder, so both links point forward, and a walk is one pass over the
// array that skips what it does not need.
//
// A LINK THAT DOES NOT POINT FORWARD IS A BROKEN TREE. It is reported, since a
// walk that stopped there would miss pairs, and it ends the walk, which
// otherwise might never end.
//
// `first` is where the walk starts, `TREE_END` for a walk of nothing.
template <typename F, typename T, typename D>
[[seam::device_fn]] inline unsigned aabb_query_from(
    const TreeNode *tree, unsigned node_count, unsigned first, F &op,
    const T &query, D diag) {
    unsigned count = 0;
    unsigned index = first;
    while (index < node_count) {
        // A LOCAL COPY: the visitor's `test` takes a thread-space reference
        // under MSL.
        const TreeNode node = tree[index];
        unsigned next = node.next;
        if (op.test(tree_node_box(node), query)) {
            if (node.child >= TREE_LEAF) {
                if (op(node.child & ~TREE_LEAF)) {
                    ++count;
                }
            } else {
                next = node.child;
            }
        }
        DIAG_ASSERT4(diag, next > index, static_cast<float>(next),
                     static_cast<float>(index), static_cast<float>(node_count),
                     0.0f);
        if (next <= index) {
            return count;
        }
        index = next;
    }
    DIAG_ASSERT4(diag, index == TREE_END, static_cast<float>(index),
                 static_cast<float>(node_count), 0.0f, 0.0f);
    return count;
}

// The whole tree.
template <typename F, typename T, typename D>
[[seam::device_fn]] inline unsigned aabb_query(
    const TreeNode *tree, unsigned node_count, F &op,
    const T &query, D diag) {
    return aabb_query_from(tree, node_count,
                           node_count == 0u ? static_cast<unsigned>(TREE_END) : 0u,
                           op, query, diag);
}

// THE TREE AGAINST ITS OWN LEAVES, EACH PAIR ONCE. `at` is the place of the
// query's own leaf, and the walk starts at the node after it.
//
// In preorder the nodes after a leaf hold exactly the leaves after it, and the
// chain of `next` links from the leaf is the same chain a walk of the whole tree
// follows once it is past that leaf. The links go over the small nodes the
// build leaves out, here as there, and a leaf is always linked to. So of two
// overlapping leaves the earlier one reaches the later one, once, and the later
// one never reaches the earlier. The pair then comes in the tree's order, not in
// the primitives' order; a visitor that needs index order sorts it.
template <typename F, typename T, typename D>
[[seam::device_fn]] inline unsigned aabb_query_after(
    const TreeNode *tree, unsigned node_count, unsigned at, F &op,
    const T &query, D diag) {
    DIAG_ASSERT4(diag, at < node_count, static_cast<float>(at),
                 static_cast<float>(node_count), 0.0f, 0.0f);
    if (at >= node_count) {
        return 0u;
    }
    const unsigned first = tree[at].next;
    return aabb_query_from(tree, node_count, first, op, query, diag);
}

// THE QUERY A THREAD RUNS, when the queries are the primitives of a tree of
// their own: thread `t` takes the primitive of that tree's leaf `t`, so
// neighboring threads run neighboring queries and read the same nodes. Each
// query still reads and writes its own primitive's slots; only the assignment
// of queries to threads changes. `order` is that tree's `node` array.
[[seam::device_fn]] inline unsigned query_of_leaf(
    const unsigned *order, unsigned leaf) {
    return order[2u * leaf] - 1u;
}

// ---------------------------------------------------------------------------
// The broad phase as ONE DISPATCH, one thread per query box.
// ---------------------------------------------------------------------------

// The per-hit visitor, writing this thread's own slot.
//
// EACH QUERY OWNS `capacity` PAIRS AND WRITES NO OTHER THREAD'S. The shim this
// replaces packed sequentially against a count shared across a host chunk, so
// the pair list depended on where the chunk boundaries fell and the caller had
// to concatenate per-chunk buffers in ascending order to hide it. A per-query
// slot needs none of that: the layout is the same whatever the backend's
// partition is, which is what lets the partition BE the backend's.
//
// COUNTS PAST CAPACITY ON PURPOSE: the requirement is knowable even on the pass that could not meet it, so the
// caller sizes the retry instead of guessing.
struct AabbPairCollect {
    unsigned *out;
    unsigned base;
    unsigned capacity;
    unsigned count;
    unsigned query_index;

    // BOTH METHODS CARRY THE EXECUTION SPACE, and neither may go without it.
    // `test` calls `aabb_overlap`, which is `[[seam::device_fn]]`, and a member
    // function with no annotation is a HOST function to nvcc: the CUDA build
    // fails with "calling a __device__ function from a __host__ function".
    // Neither the Metal shader compiler nor the host oracle sees this, because
    // MSL has no host/device split and the host build compiles everything for
    // the host, so only a CUDA build catches it.
    [[seam::device_fn]] bool test(const AABB &box,
                                  const AABB &q) const {
        return aabb_overlap(box, q);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        if (count < capacity) {
            out[base + 2u * count] = query_index;
            out[base + 2u * count + 1u] = primitive;
        }
        ++count;
        return true;
    }
};

[[seam::device_fn]] inline unsigned aabb_query_pairs(
    const TreeNode *aabb, unsigned node_count,
    const AABB *query, unsigned *out,
    unsigned capacity, DiagHandle diag, unsigned element) {
    const AABB box = query[element];
    if (!box.active) {
        return 0u;
    }
    AabbPairCollect collect{out, 2u * element * capacity, capacity, 0u,
                            element};
    aabb_query(aabb, node_count, collect, box, diag);
    // THE COUNT THIS QUERY WANTED, not the count it wrote. A value above
    // `capacity` is the retry size the caller needs and is not an error here.
    // RETURNED rather than written: the entry's one `[[seam::scatter]]` puts it
    // at this thread's index, which is the one shape a return value reaches
    // memory in.
    return collect.count;
}

// The entry.
//
// `out` IS A BASE POINTER AND `found` IS THE SCATTER, which is the seam's rule
// read correctly rather than worked around: a thread writes a RANGE of `out`,
// indexed by the `base` the body computes, and that is the base-pointer shape.
// What it RETURNS is one value at its own index, the count this query wanted,
// and that is the scatter. One call returns one value, so there is one scatter.
[[seam::entry(count, element)]] void aabb_query_pairs(
    const TreeNode *aabb, unsigned node_count,
    const AABB *query,
    unsigned *out,
    [[seam::scatter]] unsigned *found, unsigned capacity,
    DiagHandle diag, unsigned element,
    unsigned count);
