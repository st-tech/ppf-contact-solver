// File: fluid_sim/tree.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The octree of 8 x 8 x 8 cell blocks, built on the host: the oracle the device's
//! tree (`blocks.rs`) is tested against.
//!
//! ONE LEVEL AT A TIME. Two leaves that touch, by a face, an edge or a corner,
//! differ by at most one level. It holds by construction: a node is split only
//! after all 26 nodes around it exist at its own level, so no leaf that touches
//! its children is more than one level coarser than they are.
//!
//! ORDER. Leaves first, in preorder, so cells near each other in space are near
//! each other in memory. Then the inner nodes, the finest level first, which is
//! the order their averages are filled in.

use std::collections::HashMap;

pub const NONE: u32 = u32::MAX;

/// How a leaf's side meets what is behind it, as `fluid_grid.kernel.cpp` reads it.
pub const SAME: u32 = 0;
pub const COARSE: u32 = 1;
pub const FINE: u32 = 2;
pub const EDGE: u32 = 3;

/// A node's level and its place in blocks of that level.
pub type Place = (u32, [u32; 3]);

/// The box the tree fills: `roots` blocks a side at level `top`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Domain {
    pub top: u32,
    pub roots: [u32; 3],
}

impl Domain {
    /// The number of blocks along each side at a level.
    fn extent(&self, level: u32) -> [u32; 3] {
        self.roots.map(|n| n << (self.top - level))
    }

    /// The block at an offset, or `None` outside the domain.
    fn shifted(&self, level: u32, at: [u32; 3], by: [i32; 3]) -> Option<[u32; 3]> {
        let extent = self.extent(level);
        let mut out = [0; 3];
        for k in 0..3 {
            let moved = at[k] as i64 + by[k] as i64;
            if moved < 0 || moved >= extent[k] as i64 {
                return None;
            }
            out[k] = moved as u32;
        }
        Some(out)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub leaves: usize,
    pub level: Vec<u32>,
    /// Three a node.
    pub coord: Vec<u32>,
    /// `NONE` for a root.
    pub parent: Vec<u32>,
    /// Eight a node, x fastest, `NONE` for a leaf.
    pub child: Vec<u32>,
    /// Twenty-seven a node: the node of the same level at each offset.
    pub around: Vec<u32>,
    /// Six a node; set for leaves only.
    pub side_kind: Vec<u32>,
    /// Four a side; the four small blocks behind a `FINE` one.
    pub side_node: Vec<u32>,
    /// The nodes in preorder, and where a walk goes past each one's subtree.
    pub order: Vec<u32>,
    pub skip: Vec<u32>,
    /// The inner nodes of each level that has any, finest first: first node, count.
    pub inner: Vec<(u32, u32)>,
}

impl Tree {
    /// The coarsest tree that has a node at every place asked for.
    pub fn build(domain: Domain, wanted: &[Place]) -> Tree {
        let split = split_sets(domain, wanted);
        let mut walk = Walk { domain, split: &split, found: Vec::new(), skip: Vec::new() };
        for z in 0..domain.roots[2] {
            for y in 0..domain.roots[1] {
                for x in 0..domain.roots[0] {
                    walk.visit(domain.top, [x, y, z]);
                }
            }
        }
        let Walk { found, skip, .. } = walk;

        // Leaves in the order met, then the inner nodes by level.
        let mut ranked: Vec<usize> = (0..found.len()).collect();
        ranked.sort_by_key(|&i| if found[i].1 { found[i].0 .0 + 1 } else { 0 });
        let leaves = found.iter().filter(|(_, inner)| !inner).count();
        let count = found.len();
        let mut order = vec![0; count];
        let mut index = HashMap::with_capacity(count);
        for (node, &met) in ranked.iter().enumerate() {
            order[met] = node as u32;
            index.insert(found[met].0, node as u32);
        }

        let mut tree = Tree {
            leaves,
            level: Vec::with_capacity(count),
            coord: Vec::with_capacity(3 * count),
            parent: Vec::with_capacity(count),
            child: vec![NONE; 8 * count],
            around: vec![NONE; 27 * count],
            side_kind: vec![EDGE; 6 * count],
            side_node: vec![NONE; 24 * count],
            order,
            skip,
            inner: Vec::new(),
        };
        for (node, &met) in ranked.iter().enumerate() {
            let ((level, at), inner) = found[met];
            tree.level.push(level);
            tree.coord.extend(at);
            tree.parent.push(if level == domain.top {
                NONE
            } else {
                index[&(level + 1, at.map(|v| v / 2))]
            });
            if inner {
                for k in 0..8u32 {
                    let below = [2 * at[0] + (k & 1), 2 * at[1] + (k >> 1 & 1), 2 * at[2] + (k >> 2)];
                    tree.child[8 * node + k as usize] = index[&(level - 1, below)];
                }
                match tree.inner.last_mut() {
                    Some((first, n)) if tree.level[*first as usize] == level => *n += 1,
                    _ => tree.inner.push((node as u32, 1)),
                }
            }
            for k in 0..27usize {
                let by = [(k % 3) as i32 - 1, (k / 3 % 3) as i32 - 1, (k / 9) as i32 - 1];
                if let Some(other) = domain.shifted(level, at, by) {
                    if let Some(&found) = index.get(&(level, other)) {
                        tree.around[27 * node + k] = found;
                    }
                }
            }
        }
        for node in 0..leaves {
            tree.fill_sides(domain, node);
        }
        tree
    }

    fn fill_sides(&mut self, domain: Domain, node: usize) {
        let level = self.level[node];
        let at = [self.coord[3 * node], self.coord[3 * node + 1], self.coord[3 * node + 2]];
        for dir in 0..6usize {
            let (axis, up) = (dir / 2, dir % 2);
            let mut by = [0; 3];
            by[axis] = if up == 1 { 1 } else { -1 };
            if domain.shifted(level, at, by).is_none() {
                continue;
            }
            let slot = 24 * node + 4 * dir;
            let k = (by[0] + 1) + 3 * (by[1] + 1) + 9 * (by[2] + 1);
            let other = self.around[27 * node + k as usize];
            if other == NONE {
                let above = self.parent[node] as usize;
                self.side_kind[6 * node + dir] = COARSE;
                self.side_node[slot] = self.around[27 * above + k as usize];
            } else if (other as usize) < self.leaves {
                self.side_kind[6 * node + dir] = SAME;
                self.side_node[slot] = other;
            } else {
                self.side_kind[6 * node + dir] = FINE;
                let (s, t) = ((axis + 1) % 3, (axis + 2) % 3);
                for q in 0..4usize {
                    let mut bit = [0; 3];
                    bit[axis] = 1 - up;
                    bit[s] = q & 1;
                    bit[t] = q >> 1;
                    self.side_node[slot + q] =
                        self.child[8 * other as usize + bit[0] + 2 * bit[1] + 4 * bit[2]];
                }
            }
        }
    }
}

/// The nodes that must be split at each level, sorted, index 0 unused.
///
/// One pass from the finest level up settles it. A node at level l exists when
/// its parent is split, and splitting a node asks for the 26 around it.
fn split_sets(domain: Domain, wanted: &[Place]) -> Vec<Vec<[u32; 3]>> {
    let mut split: Vec<Vec<[u32; 3]>> = vec![Vec::new(); domain.top as usize + 1];
    for &(level, at) in wanted {
        if level < domain.top {
            split[level as usize + 1].push(at.map(|v| v / 2));
        }
    }
    for level in 1..=domain.top {
        let here = &mut split[level as usize];
        here.sort_unstable();
        here.dedup();
        if level == domain.top {
            break;
        }
        let mut above = Vec::new();
        for &at in &split[level as usize] {
            for k in 0..27 {
                let by = [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1];
                if let Some(other) = domain.shifted(level, at, by) {
                    above.push(other.map(|v| v / 2));
                }
            }
        }
        split[level as usize + 1].extend(above);
    }
    split
}

struct Walk<'a> {
    domain: Domain,
    split: &'a [Vec<[u32; 3]>],
    /// Each node met, and whether it is an inner one.
    found: Vec<(Place, bool)>,
    skip: Vec<u32>,
}

impl Walk<'_> {
    fn visit(&mut self, level: u32, at: [u32; 3]) {
        debug_assert!(level <= self.domain.top);
        let inner = level > 0 && self.split[level as usize].binary_search(&at).is_ok();
        let slot = self.found.len();
        self.found.push(((level, at), inner));
        self.skip.push(0);
        if inner {
            for k in 0..8u32 {
                self.visit(
                    level - 1,
                    [2 * at[0] + (k & 1), 2 * at[1] + (k >> 1 & 1), 2 * at[2] + (k >> 2)],
                );
            }
        }
        self.skip[slot] = self.found.len() as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (Domain, Tree) {
        let domain = Domain { top: 5, roots: [2, 1, 2] };
        // Lone fine blocks: mid-domain, at a corner, and against a root's side.
        let wanted = [(0, [21, 13, 40]), (0, [0, 0, 0]), (0, [31, 31, 31]), (2, [15, 3, 1])];
        (domain, Tree::build(domain, &wanted))
    }

    /// A leaf's box in finest blocks.
    fn bounds(tree: &Tree, node: usize) -> ([i64; 3], [i64; 3]) {
        let size = 1i64 << tree.level[node];
        let low = [0, 1, 2].map(|k| tree.coord[3 * node + k] as i64 * size);
        (low, low.map(|v| v + size))
    }

    #[test]
    fn touching_leaves_differ_by_one_level_at_most() {
        let (_, tree) = sample();
        let mut steps = 0;
        for a in 0..tree.leaves {
            for b in 0..a {
                let ((la, ha), (lb, hb)) = (bounds(&tree, a), bounds(&tree, b));
                if (0..3).all(|k| la[k] <= hb[k] && lb[k] <= ha[k]) {
                    let gap = tree.level[a].abs_diff(tree.level[b]);
                    assert!(gap <= 1, "leaves {a} and {b} touch {gap} levels apart");
                    steps += gap;
                }
            }
        }
        assert!(steps > 0, "the sample has no level change to test");
    }

    #[test]
    fn leaves_fill_the_domain_once_and_hold_what_was_asked() {
        let (domain, tree) = sample();
        let volume: u64 = (0..tree.leaves).map(|n| 1u64 << (3 * tree.level[n])).sum();
        let whole: u64 = domain.extent(0).iter().map(|&n| n as u64).product();
        assert_eq!(volume, whole);
        for (level, at) in [(0, [21, 13, 40]), (0, [0, 0, 0]), (0, [31, 31, 31]), (2, [15, 3, 1])] {
            assert!((0..tree.level.len())
                .any(|n| tree.level[n] == level && tree.coord[3 * n..3 * n + 3] == at));
        }
    }

    #[test]
    fn sides_agree_from_both_sides() {
        let (_, tree) = sample();
        let mut met = [0; 4];
        for node in 0..tree.leaves {
            for dir in 0..6 {
                let kind = tree.side_kind[6 * node + dir];
                met[kind as usize] += 1;
                let behind = &tree.side_node[24 * node + 4 * dir..24 * node + 4 * dir + 4];
                let (many, back, step) = match kind {
                    SAME => (1, SAME, 0),
                    COARSE => (1, FINE, 1),
                    FINE => (4, COARSE, -1),
                    _ => continue,
                };
                for &other in &behind[..many] {
                    let other = other as usize;
                    assert!(other < tree.leaves);
                    assert_eq!(tree.level[other] as i32 - tree.level[node] as i32, step);
                    assert_eq!(tree.side_kind[6 * other + (dir ^ 1)], back);
                    let start = 24 * other + 4 * (dir ^ 1);
                    assert!(tree.side_node[start..start + 4].contains(&(node as u32)));
                    let ((la, ha), (lb, hb)) = (bounds(&tree, node), bounds(&tree, other));
                    let axis = dir / 2;
                    assert_eq!(if dir % 2 == 1 { ha[axis] } else { la[axis] },
                               if dir % 2 == 1 { lb[axis] } else { hb[axis] });
                }
            }
        }
        assert!(met.iter().all(|&n| n > 0), "a kind of side is untested: {met:?}");
    }

    #[test]
    fn preorder_skips_whole_subtrees_and_inner_levels_rise() {
        let (_, tree) = sample();
        let mut at = 0;
        let mut roots = 0;
        while at < tree.order.len() {
            assert_eq!(tree.parent[tree.order[at] as usize], NONE);
            at = tree.skip[at] as usize;
            roots += 1;
        }
        assert_eq!((at, roots), (tree.order.len(), 4));
        let mut next = tree.leaves as u32;
        let mut last = 0;
        for &(first, count) in &tree.inner {
            assert_eq!(first, next);
            assert!(tree.level[first as usize] > last);
            last = tree.level[first as usize];
            next += count;
        }
        assert_eq!(next as usize, tree.level.len());
    }
}
