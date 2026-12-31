// File: crates/ppf-cts-solver/src/union_find.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Classes of indices joined pair by pair. A class is named by its smallest
// member, so what is built from the names does not depend on the pair order.

/// Every index of `0..n` in a class of its own.
pub fn new(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

/// The name of the class `v` is in.
pub fn root(parent: &mut [u32], mut v: u32) -> u32 {
    while parent[v as usize] != v {
        parent[v as usize] = parent[parent[v as usize] as usize];
        v = parent[v as usize];
    }
    v
}

/// Join the classes of `a` and `b`.
pub fn union(parent: &mut [u32], a: u32, b: u32) {
    let (a, b) = (root(parent, a), root(parent, b));
    parent[a.max(b) as usize] = a.min(b);
}
