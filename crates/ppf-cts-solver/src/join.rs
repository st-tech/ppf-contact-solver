// File: join.rs
// Code: Claude Code
// License: Apache v2.0

//! Joining the vertices of closed stitches during a run.
//!
//! A seam sewn by stitches becomes a real weld once it has closed: the two
//! vertices of each closed stitch turn into one. [`Join`] is the renumbering.
//! The kept vertices close up in order, so the rod, shell and interior ranges
//! stay contiguous, as in the weld the frontend makes before a run.

use crate::driver::friction_memory::{FrictionMemoryState, CONE_FLOATS, MEMORY_FLOATS};

// The kinds of contact in the first word of a friction key, as
// `kernels/contact/friction_memory.kernel.cpp` numbers them.
const KIND_SHIFT: u32 = 28;
const POINT_SURFACE: u32 = 1;
const POINT_SURFACE_BACK: u32 = 2;
const POINT_POINT: u32 = 3;
const EDGE_EDGE: u32 = 4;
const MESH_TO_COLLIDER: u32 = 5;
const COLLIDER_TO_MESH: u32 = 6;
const EDGE_COLLIDER_EDGE: u32 = 7;
const SPHERE: u32 = 8;
const FLOOR: u32 = 9;
const SPHERE_FEATURE: u32 = 10;

/// Which vertex each vertex of the scene becomes.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Join {
    /// The new number of every old vertex.
    pub new_of: Vec<u32>,
    /// How many vertices remain.
    pub count: usize,
}

fn root(parent: &mut [u32], mut v: u32) -> u32 {
    while parent[v as usize] != v {
        parent[v as usize] = parent[parent[v as usize] as usize];
        v = parent[v as usize];
    }
    v
}

impl Join {
    /// Join the two vertices of every pair among `vertices` of them.
    pub fn new(vertices: usize, pairs: &[[u32; 2]]) -> Self {
        let mut parent: Vec<u32> = (0..vertices as u32).collect();
        for &[a, b] in pairs {
            let (a, b) = (root(&mut parent, a), root(&mut parent, b));
            // The smallest member names its class.
            parent[a.max(b) as usize] = a.min(b);
        }
        let mut new_of = vec![0u32; vertices];
        let mut count = 0;
        for v in 0..vertices as u32 {
            let first = root(&mut parent, v);
            new_of[v as usize] = if first == v {
                count += 1;
                count - 1
            } else {
                new_of[first as usize]
            };
        }
        Self { new_of, count: count as usize }
    }

    /// `N` floats a vertex, each joined vertex taking the mean of its members.
    pub fn mean<const N: usize>(&self, values: &[f32]) -> Vec<f32> {
        assert_eq!(values.len(), N * self.new_of.len(), "one entry per vertex");
        let (mut total, mut share) = (vec![0.0f64; N * self.count], vec![0u32; self.count]);
        for (value, &new) in values.chunks_exact(N).zip(&self.new_of) {
            share[new as usize] += 1;
            for k in 0..N {
                total[N * new as usize + k] += f64::from(value[k]);
            }
        }
        total.iter().enumerate().map(|(i, t)| (t / f64::from(share[i / N])) as f32).collect()
    }

    /// This join and then `next`, as one.
    pub fn then(&self, next: &Join) -> Join {
        Join { new_of: self.new_of.iter().map(|&v| next.new_of[v as usize]).collect(), count: next.count }
    }

    /// Which of the joined vertices came from more than one.
    pub fn shared(&self) -> Vec<bool> {
        let mut members = vec![0u32; self.count];
        self.new_of.iter().for_each(|&v| members[v as usize] += 1);
        members.into_iter().map(|m| m > 1).collect()
    }

    /// One entry a vertex, each joined vertex taking that of its first member.
    pub fn first<T: Copy>(&self, values: &[T]) -> Vec<T> {
        assert_eq!(values.len(), self.new_of.len(), "one entry per vertex");
        let mut out = Vec::with_capacity(self.count);
        for (value, &new) in values.iter().zip(&self.new_of) {
            if new as usize == out.len() {
                out.push(*value);
            }
        }
        out
    }

    /// `N` floats a joined vertex, written out for every vertex it came from.
    pub fn spread<const N: usize>(&self, values: &[f32]) -> Vec<f32> {
        assert_eq!(values.len(), N * self.count, "one entry per joined vertex");
        self.new_of.iter().flat_map(|&new| values[N * new as usize..][..N].iter().copied()).collect()
    }
}

/// One join of a run; `files::JOINED` holds them in order. Each leaves fewer
/// vertices, so a checkpoint's count tells which of them it has.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Joined {
    /// The rows that were joined, among the stitches left by the joins before.
    pub rows: Vec<u32>,
    pub join: Join,
}

/// The rows whose two vertices have come together at the pose `x`: no farther
/// apart than a quarter of the shortest triangle edge at either, the reach a
/// weld made before a run has.
pub fn closed(x: &[f32], faces: &[[u32; 3]], rows: &[(usize, [u32; 2])]) -> Vec<(usize, [u32; 2])> {
    let apart = |a: u32, b: u32| {
        (0..3).map(|k| f64::from(x[3 * a as usize + k] - x[3 * b as usize + k]).powi(2)).sum::<f64>().sqrt()
    };
    let mut shortest = std::collections::HashMap::new();
    for f in faces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            for v in [a, b] {
                let least = shortest.entry(v).or_insert(f64::INFINITY);
                *least = apart(a, b).min(*least);
            }
        }
    }
    // A vertex of no shell triangle has no side to join.
    rows.iter().filter(|(_, [a, b])| match (shortest.get(a), shortest.get(b)) {
        (Some(p), Some(q)) => apart(*a, *b) <= 0.25 * p.min(*q),
        _ => false,
    }).copied().collect()
}

/// Which of `pairs`, by index, can be joined and leave one sheet: `held` marks
/// the vertices with a pin, of which a class holds one at most, no triangle
/// loses a corner, no two triangles become one, and no edge of a joined seam
/// gets a third triangle. The others stay stitches.
pub fn joinable(vertices: usize, faces: &[[u32; 3]], held: &[bool], pairs: &[[u32; 2]]) -> Vec<usize> {
    let mut parent: Vec<u32> = (0..vertices as u32).collect();
    let mut held = held.to_vec();
    let mut kept: Vec<usize> = Vec::new();
    for (k, &[a, b]) in pairs.iter().enumerate() {
        let (a, b) = (root(&mut parent, a), root(&mut parent, b));
        if a != b && held[a as usize] && held[b as usize] {
            continue;
        }
        let (low, high) = (a.min(b), a.max(b));
        parent[high as usize] = low;
        held[low as usize] |= held[high as usize];
        kept.push(k);
    }
    // Every round leaves out the pairs of the classes at fault, and only a
    // round without one ends the loop, so what remains is sound as a whole.
    loop {
        let join = Join::new(vertices, &kept.iter().map(|&k| pairs[k]).collect::<Vec<_>>());
        let shared = join.shared();
        let joined = |v: u32| shared[v as usize];
        let (mut fault, mut edges, mut seen) =
            (std::collections::HashSet::new(), std::collections::HashMap::new(), std::collections::HashSet::new());
        for face in faces {
            let mut f = face.map(|v| join.new_of[v as usize]);
            for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                if a == b {
                    fault.insert(a);
                } else if joined(a) && joined(b) {
                    let count = edges.entry((a.min(b), a.max(b))).or_insert(0);
                    *count += 1;
                    if *count > 2 {
                        fault.extend([a, b]);
                    }
                }
            }
            f.sort_unstable();
            if !seen.insert(f) {
                fault.extend(f.into_iter().filter(|&v| joined(v)));
            }
        }
        if fault.is_empty() {
            return kept;
        }
        let before = kept.len();
        kept.retain(|&k| !fault.contains(&join.new_of[pairs[k][0] as usize]));
        assert!(kept.len() < before, "a fault of the join names a joined vertex");
    }
}

/// How the edges and hinges of the mesh before a join are numbered after it.
/// Triangles, tetrahedra and rods keep their numbers.
pub struct Elements<'a> {
    join: &'a Join,
    faces: u32,
    /// The new number of every old edge. An edge between two joined vertices
    /// of one class would have none, and `joinable` leaves no such class.
    edge: Vec<u32>,
    /// The new number of every old hinge; none where the join gave its edge a
    /// third triangle.
    hinge: Vec<Option<u32>>,
    hinges: usize,
}

fn key(join: Option<&Join>, a: usize, b: usize) -> (usize, usize) {
    let (a, b) = join.map_or((a, b), |j| (j.new_of[a] as usize, j.new_of[b] as usize));
    (a.min(b), a.max(b))
}

impl<'a> Elements<'a> {
    pub fn new(join: &'a Join, old: &crate::mesh::MeshInfo, new: &crate::mesh::MeshInfo) -> Self {
        assert_eq!(old.face.ncols(), new.face.ncols(), "a join keeps every triangle");
        // The rods lead the edges and keep their order; two may share a pair.
        let edges: std::collections::HashMap<_, _> = new.edge.column_iter().enumerate().skip(new.rod_count)
            .map(|(i, e)| (key(None, e[0], e[1]), i as u32)).collect();
        let hinges: std::collections::HashMap<_, _> = new.hinge.column_iter().enumerate()
            .map(|(i, h)| (key(None, h[0], h[1]), i as u32)).collect();
        Self {
            join,
            faces: new.face.ncols() as u32,
            edge: old.edge.column_iter().enumerate().map(|(i, e)| {
                if i < old.rod_count { i as u32 } else { edges[&key(Some(join), e[0], e[1])] }
            }).collect(),
            hinge: old.hinge.column_iter().map(|h| hinges.get(&key(Some(join), h[0], h[1])).copied()).collect(),
            hinges: new.hinge.ncols(),
        }
    }

    /// The new number of every old edge.
    pub fn edges(&self) -> &[u32] {
        &self.edge
    }

    /// One value a hinge, in the new numbers; a hinge the join made takes
    /// `fresh`. An empty table stays empty.
    pub fn hinges(&self, old: &[f32], fresh: impl Fn(usize) -> f32) -> Vec<f32> {
        if old.is_empty() {
            return Vec::new();
        }
        assert_eq!(old.len(), self.hinge.len(), "one entry per hinge");
        let mut out: Vec<Option<f32>> = vec![None; self.hinges];
        for (value, new) in old.iter().zip(&self.hinge) {
            if let Some(new) = new {
                out[*new as usize] = Some(*value);
            }
        }
        out.into_iter().enumerate().map(|(i, v)| match v {
            Some(kept) => kept,
            None => fresh(i),
        }).collect()
    }

    /// The friction memory in the new numbers. Two contacts that the join makes
    /// one keep the slip of the first; a joined vertex carries the load of all
    /// its members.
    pub fn friction(&self, old: &FrictionMemoryState) -> FrictionMemoryState {
        let vertex = |v: u32| self.join.new_of[v as usize];
        let mut entries: Vec<([u32; 2], &[f32])> = Vec::with_capacity(old.word0.len());
        for ((&word, &b), slip) in old.word0.iter().zip(&old.word1).zip(old.slip.chunks_exact(MEMORY_FLOATS)) {
            let (kind, a) = (word >> KIND_SHIFT, word & ((1 << KIND_SHIFT) - 1));
            let (a, b) = match kind {
                POINT_POINT => (vertex(a), vertex(b)),
                POINT_SURFACE | POINT_SURFACE_BACK | MESH_TO_COLLIDER | SPHERE | FLOOR => (vertex(a), b),
                EDGE_EDGE | EDGE_COLLIDER_EDGE => (self.edge[a as usize], b),
                SPHERE_FEATURE if a >= self.faces => (self.faces + self.edge[(a - self.faces) as usize], b),
                // The collision mesh's vertices and the triangles keep theirs.
                COLLIDER_TO_MESH | SPHERE_FEATURE => (a, b),
                _ => panic!("the friction memory holds a contact of the unknown kind {kind}"),
            };
            entries.push(([kind << KIND_SHIFT | a, b], slip));
        }
        entries.sort_by_key(|(word, _)| *word);
        entries.dedup_by_key(|(word, _)| *word);
        let mut committed_cone = vec![0.0f32; CONE_FLOATS * self.join.count];
        for (sums, &new) in old.committed_cone.chunks_exact(CONE_FLOATS).zip(&self.join.new_of) {
            for (total, sum) in committed_cone[CONE_FLOATS * new as usize..].iter_mut().zip(sums) {
                *total += sum;
            }
        }
        FrictionMemoryState {
            word0: entries.iter().map(|(word, _)| word[0]).collect(),
            word1: entries.iter().map(|(word, _)| word[1]).collect(),
            slip: entries.iter().flat_map(|(_, slip)| slip.iter().copied()).collect(),
            committed_cone,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kept_vertices_close_up_in_order() {
        // 1-4 and 4-6 make one class of three; 2-5 is another.
        let join = Join::new(8, &[[4, 1], [6, 4], [2, 5]]);
        assert_eq!(join.new_of, [0, 1, 2, 3, 1, 2, 1, 4]);
        assert_eq!(join.count, 5);
        assert_eq!(Join::new(3, &[]), Join { new_of: vec![0, 1, 2], count: 3 });
    }

    #[test]
    fn two_joins_are_one() {
        let first = Join::new(6, &[[1, 4]]);
        let second = Join::new(5, &[[0, 3]]);
        assert_eq!(first.then(&second), Join::new(6, &[[1, 4], [0, 3]]));
    }

    #[test]
    fn a_joined_vertex_is_the_mean_and_every_member_shows_it() {
        let join = Join::new(4, &[[0, 3]]);
        let mean = join.mean::<2>(&[1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 3.0, 6.0]);
        assert_eq!(mean, [2.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(join.spread::<2>(&mean), [2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 2.0, 4.0]);
    }

    /// Two strips of two triangles, 0-1-2-3 and 4-5-6-7, whose edges 1-2 and
    /// 4-7 are sewn together.
    const STRIPS: [[u32; 3]; 4] = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];

    #[test]
    fn a_border_seam_joins_whole() {
        let pairs = [[1, 4], [2, 7]];
        assert_eq!(joinable(8, &STRIPS, &[false; 8], &pairs), [0, 1]);
    }

    #[test]
    fn what_would_not_be_one_sheet_stays_stitched() {
        // Both ends held.
        let mut held = [false; 8];
        (held[1], held[4]) = (true, true);
        assert_eq!(joinable(8, &STRIPS, &held, &[[1, 4], [2, 7]]), [1]);
        // Two corners of one triangle; the other pair is untouched.
        assert_eq!(joinable(8, &STRIPS, &[false; 8], &[[1, 2], [3, 5]]), [1]);
        // A third triangle at the edge 1-2.
        let mut three = STRIPS.to_vec();
        three.push([8, 9, 10]);
        assert!(joinable(11, &three, &[false; 11], &[[1, 4], [2, 7], [1, 8], [2, 9]]).is_empty());
        // Two triangles on each other.
        assert!(joinable(8, &STRIPS, &[false; 8], &[[0, 4], [1, 5], [2, 6]]).is_empty());
    }

    fn mesh(faces: &[[u32; 3]], vertices: usize) -> crate::mesh::MeshInfo {
        let face = na::Matrix3xX::from_iterator(faces.len(), faces.iter().flatten().map(|&v| v as usize));
        crate::mesh::Mesh::new(na::Matrix2xX::zeros(0), face, na::Matrix4xX::zeros(0), faces.len(), vertices).mesh
    }

    #[test]
    fn hinges_and_contacts_follow_their_edges() {
        let join = Join::new(8, &[[1, 4], [2, 7]]);
        let faces = STRIPS.map(|f| f.map(|v| join.new_of[v as usize]));
        let (old, new) = (mesh(&STRIPS, 8), mesh(&faces, join.count));
        assert_eq!((old.hinge.ncols(), new.hinge.ncols()), (2, 3));
        let elements = Elements::new(&join, &old, &new);

        let angle = elements.hinges(&[0.3, 0.6], |_| -1.0);
        for (h, value) in new.hinge.column_iter().zip(&angle) {
            let want = match key(None, h[0], h[1]) {
                (0, 2) => 0.3,
                // The seam, and the second strip's own diagonal, 4-6 before.
                (1, 2) => -1.0,
                (1, 5) => 0.6,
                other => panic!("a hinge at {other:?}"),
            };
            assert_eq!(*value, want);
        }
        assert!(elements.hinges(&[], |_| -1.0).is_empty());

        // Vertices 1 and 4 touch the same object 3; edge 1-2 touches object 9.
        let edge = old.edge.column_iter().position(|e| key(None, e[0], e[1]) == (1, 2)).unwrap() as u32;
        let state = FrictionMemoryState {
            word0: vec![1 << 28 | 1, 1 << 28 | 4, 1 << 28 | 5, 4 << 28 | edge],
            word1: vec![3, 3, 3, 9],
            slip: (0..16).map(|x| x as f32).collect(),
            committed_cone: (0..40).map(|x| (x / 5) as f32).collect(),
        };
        let moved = elements.friction(&state);
        moved.check(join.count).unwrap();
        let edge = new.edge.column_iter().position(|e| key(None, e[0], e[1]) == (1, 2)).unwrap() as u32;
        assert_eq!(moved.word0, [1 << 28 | 1, 1 << 28 | 4, 4 << 28 | edge]);
        assert_eq!(moved.word1, [3, 3, 9]);
        assert_eq!(moved.slip[..8], [0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]);
        // Vertex 1 carries what 1 and 4 did, vertex 2 what 2 and 7 did.
        assert_eq!(moved.committed_cone.iter().step_by(5).copied().collect::<Vec<_>>(), [0.0, 5.0, 9.0, 3.0, 5.0, 6.0]);
    }
}
