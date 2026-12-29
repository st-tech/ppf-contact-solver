// File: seam_bend.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Bending across a stitched seam.
//!
//! A soft stitch holds two sheets together but shares no edge between them, so
//! nothing resists folding along the seam. A stitch row flagged `bend` asks
//! for that resistance. For each boundary edge of the source sheet whose two
//! vertices are both stitched, a hinge is formed over four points: the vertex
//! opposite the edge on the source side, the two ends of a shared edge, and
//! the vertex opposite the matching edge on the target side. Each end of the
//! shared edge is the middle of a source vertex and its stitch target, so the
//! hinge is the one the two sheets would have as one mesh once the seam has
//! closed, and it works for eased seams, whose targets lie along edges.
//!
//! The hinge is inactive while the seam is open: pieces still apart must not
//! be turned into one plane. Its weight is read from the positions at the
//! start of the step and held for the whole Newton loop.
//!
//! A hinge rests flat unless its stitches carry a rest angle, which a collar's
//! fold or a turned hem needs.

use crate::data::Stitch;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// The most vertices one seam hinge reads: the two wings, the two source ends
/// and up to three target slots for each of them.
pub const MAX_VERTICES: usize = 10;

/// The seam gap, as a multiple of the source edge length, at or below which a
/// hinge acts in full.
const FULL_GAP: f32 = 0.5;
/// The gap at or above which it does not act at all.
const OPEN_GAP: f32 = 1.0;

/// One hinge across a seam. Its four points, in order the source wing, the two
/// ends of the shared edge and the target wing, are each a weighted sum of the
/// hinge's vertices.
#[derive(Clone, Debug)]
pub struct SeamHinge {
    pub count: usize,
    pub vertex: [u32; MAX_VERTICES],
    pub weight: [[f32; MAX_VERTICES]; 4],
    /// The source face and the target face.
    pub face: [u32; 2],
    /// The slot of each end's source vertex.
    pub source: [usize; 2],
    /// The edge length the two faces' rest areas stand for.
    pub length: f32,
    /// The rest angle, radians, zero when flat. Positive closes the side the
    /// source face's normal points to.
    pub rest: f32,
    /// What turns the angle of `angle`, whose sign follows the order of the
    /// two ends, into one signed as `rest` is.
    pub turn: f32,
}

type Point = [f32; 3];

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add_scaled(a: Point, s: f32, b: Point) -> Point {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: Point) -> f32 {
    dot(a, a).sqrt()
}

/// The `(vertex, weight)` pairs of three stitch slots, repeats summed.
fn side(index: [u32; 3], weight: [f32; 3]) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = Vec::with_capacity(3);
    for (&v, &w) in index.iter().zip(&weight) {
        match out.iter_mut().find(|(u, _)| *u == v) {
            Some(entry) => entry.1 += w,
            None => out.push((v, w)),
        }
    }
    out.retain(|&(_, w)| w > 0.0);
    out
}

/// What a source vertex is stitched to, with the seam's rest angle there.
struct Target {
    point: Vec<(u32, f32)>,
    rest: Option<f32>,
    /// Whether the two are one vertex: joined during the run, or a dart's tip.
    one: bool,
}

/// The shell faces and the stitches of a scene with a welded seam, in vertices
/// numbered as before the weld, where each piece still has its own boundary.
#[derive(Clone, Serialize, Deserialize)]
pub struct Unwelded {
    pub face: Vec<[u32; 3]>,
    pub stitch: Vec<[u32; 6]>,
    /// The stitches that joined during the run, in the same numbers. One left
    /// beside them still bends with the edge between them.
    pub joined: Vec<Stitch>,
}

impl Unwelded {
    /// The seam hinges, as [`hinges`], of a scene whose mesh is `faces`.
    pub fn hinges(
        &self,
        stitch: &[Stitch],
        faces: &[[u32; 3]],
        area: impl Fn(usize) -> f32,
    ) -> Vec<SeamHinge> {
        let mut own = faces.to_vec();
        own[..self.face.len()].copy_from_slice(&self.face);
        let rows: Vec<Stitch> = stitch
            .iter()
            .zip(&self.stitch)
            .map(|(&row, &index)| Stitch { index: index.into(), ..row })
            .collect();
        let of_faces = own.iter().flatten().copied().zip(faces.iter().flatten().copied());
        let of_rows = rows.iter().zip(stitch).flat_map(|(a, b)| (0..6).map(|k| (a.index[k], b.index[k])));
        let solved: HashMap<u32, u32> = of_faces.chain(of_rows).collect();
        hinges_beside(&rows, &self.joined, &own, area, |v| solved[&v])
    }
}

/// Every seam hinge of the flagged rows of `stitch` over the triangles
/// `faces`, with `area` giving each face's rest area and `solved` the vertex a
/// hinge reads for one of theirs. Nothing here reads a position, so a resumed
/// run forms the hinges the first run did.
pub fn hinges(
    stitch: &[Stitch],
    faces: &[[u32; 3]],
    area: impl Fn(usize) -> f32,
    solved: impl Fn(u32) -> u32,
) -> Vec<SeamHinge> {
    hinges_beside(stitch, &[], faces, area, solved)
}

/// [`hinges`], where `joined` were stitches as well and are vertices now.
/// Between two of those the edge is the mesh's and bends as one of its own.
fn hinges_beside(
    stitch: &[Stitch],
    joined: &[Stitch],
    faces: &[[u32; 3]],
    area: impl Fn(usize) -> f32,
    solved: impl Fn(u32) -> u32,
) -> Vec<SeamHinge> {
    if stitch.iter().all(|s| s.bend == 0) {
        return Vec::new();
    }
    let flagged: Vec<(&Stitch, bool)> = stitch.iter().map(|s| (s, false))
        .chain(joined.iter().map(|s| (s, true)))
        .filter(|(s, _)| s.bend != 0)
        .collect();
    // Boundary edges, the ones exactly one triangle has: the edge to that
    // triangle and its third vertex.
    let mut edges: HashMap<(u32, u32), (usize, u32, u32)> = HashMap::new();
    for (f, face) in faces.iter().enumerate() {
        for k in 0..3 {
            let (a, b, c) = (face[k], face[(k + 1) % 3], face[(k + 2) % 3]);
            let entry = edges.entry((a.min(b), a.max(b))).or_insert((f, c, 0));
            entry.2 += 1;
        }
    }
    edges.retain(|_, e| e.2 == 1);
    let mut around: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut ordered: Vec<(u32, u32)> = edges.keys().copied().collect();
    ordered.sort_unstable();
    for &(a, b) in &ordered {
        around.entry(a).or_default().push((a, b));
        around.entry(b).or_default().push((a, b));
    }
    // Each source vertex's target points. A corner where one seam ends and the
    // next begins has one on each.
    let mut target: HashMap<u32, Vec<Target>> = HashMap::new();
    for &(s, one) in &flagged {
        let i = s.index;
        let w = s.weight;
        let from = side([i[0], i[1], i[2]], [w[0], w[1], w[2]]);
        let Some(&(a, _)) = from.iter().max_by(|x, y| x.1.total_cmp(&y.1)) else {
            continue;
        };
        target
            .entry(a)
            .or_default()
            .push(Target {
                point: side([i[3], i[4], i[5]], [w[3], w[4], w[5]]),
                rest: Some(s.bend_angle),
                one,
            });
    }
    let mut out = Vec::new();
    for &(a0, a1) in &ordered {
        // The two sides of a seam within one sheet can meet at a vertex, the
        // tip of a dart. No stitch ties it to itself, so it is its own target
        // where the other end's target shares a boundary edge with it.
        let meets = |end: u32, other: &Vec<Target>| {
            other.iter().flat_map(|t| &t.point).any(|&(v, _)| {
                v != end && (v, end) != (a0, a1) && edges.contains_key(&(v.min(end), v.max(end)))
                    && (v.min(end), v.max(end)) != (a0, a1)
            })
        };
        let itself = |end: u32| {
            vec![Target {
                point: vec![(end, 1.0f32)],
                rest: None,
                one: true,
            }]
        };
        let (own0, own1);
        let (to0, to1) = match (target.get(&a0), target.get(&a1)) {
            (Some(to0), Some(to1)) => (to0, to1),
            (Some(to0), None) if meets(a1, to0) => {
                own1 = itself(a1);
                (to0, &own1)
            }
            (None, Some(to1)) if meets(a0, to1) => {
                own0 = itself(a0);
                (&own0, to1)
            }
            _ => continue,
        };
        let (face_a, wing_a, _) = edges[&(a0, a1)];
        // The two targets and the target boundary edge that carries most of
        // them: at a corner that is the seam this source edge lies on.
        let mut best: Option<(f32, (u32, u32), &Target, &Target)> = None;
        for t0 in to0 {
            for t1 in to1 {
                let both = || t0.point.iter().chain(t1.point.iter());
                for &e in both().flat_map(|&(v, _)| around.get(&v).into_iter().flatten()) {
                    if e == (a0, a1) || edges[&e].0 == face_a {
                        continue;
                    }
                    let carried: f32 = both()
                        .filter(|&&(v, _)| v == e.0 || v == e.1)
                        .map(|&(_, w)| w)
                        .sum();
                    let better = best.is_none_or(|(most, edge, ..)| {
                        carried > most || (carried == most && e < edge)
                    });
                    if better {
                        best = Some((carried, e, t0, t1));
                    }
                }
            }
        }
        let Some((_, edge_b, t0, t1)) = best else {
            continue;
        };
        if t0.one && t1.one {
            continue;
        }
        let (face_b, wing_b, _) = edges[&edge_b];
        // The mean over the ends a stitch names; a dart's tip has none.
        let named = || [t0.rest, t1.rest].into_iter().flatten();
        let rest = named().sum::<f32>() / named().count().max(1) as f32;
        // `angle` is negative for a fold toward the normal when the ends run
        // the way the source face does.
        let face = faces[face_a];
        let along = (0..3).any(|k| (face[k], face[(k + 1) % 3]) == (a0, a1));
        let mut hinge = SeamHinge {
            count: 0,
            vertex: [0; MAX_VERTICES],
            weight: [[0.0; MAX_VERTICES]; 4],
            face: [face_a as u32, face_b as u32],
            source: [0; 2],
            length: 0.5 * ((2.0 * area(face_a)).sqrt() + (2.0 * area(face_b)).sqrt()),
            rest,
            turn: if along { -1.0 } else { 1.0 },
        };
        let mut put = |point: usize, v: u32, w: f32| {
            let v = solved(v);
            let slot = match hinge.vertex[..hinge.count].iter().position(|&u| u == v) {
                Some(slot) => slot,
                None => {
                    hinge.vertex[hinge.count] = v;
                    hinge.count += 1;
                    hinge.count - 1
                }
            };
            hinge.weight[point][slot] += w;
        };
        put(0, wing_a, 1.0);
        for (end, a, to) in [(1, a0, t0), (2, a1, t1)] {
            put(end, a, 0.5);
            for &(v, w) in &to.point {
                put(end, v, 0.5 * w);
            }
        }
        put(3, wing_b, 1.0);
        for (end, a) in [a0, a1].into_iter().enumerate() {
            hinge.source[end] = hinge.vertex[..hinge.count]
                .iter()
                .position(|&u| u == solved(a))
                .expect("the end was put with its source vertex");
        }
        out.push(hinge);
    }
    out
}

/// How much of the hinge acts at these positions: 1 with the seam closed, 0
/// while it is open.
pub fn closed_weight(hinge: &SeamHinge, position: impl Fn(u32) -> Point) -> f32 {
    // Each end is the middle of a source vertex and its target, so twice the
    // distance from the source vertex to that middle is the gap.
    let mut gap = 0.0f32;
    for end in 0..2 {
        let mut middle = [0.0; 3];
        for slot in 0..hinge.count {
            let w = hinge.weight[end + 1][slot];
            if w != 0.0 {
                middle = add_scaled(middle, w, position(hinge.vertex[slot]));
            }
        }
        let source = position(hinge.vertex[hinge.source[end]]);
        gap = gap.max(2.0 * norm(sub(source, middle)));
    }
    let ratio = gap / hinge.length;
    ((OPEN_GAP - ratio) / (OPEN_GAP - FULL_GAP)).clamp(0.0, 1.0)
}

/// The dihedral angle across the shared edge `p1 p2` with wings `p0` and `p3`,
/// zero when flat, and its gradient in the four points. `None` when a triangle
/// has no area, where the angle is undefined.
pub fn angle(p: [Point; 4]) -> Option<(f32, [Point; 4])> {
    let e = sub(p[2], p[1]);
    let n1 = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    let n2 = cross(sub(p[2], p[3]), sub(p[1], p[3]));
    let (l, s1, s2) = (norm(e), dot(n1, n1), dot(n2, n2));
    if !(l > 0.0 && s1 > 0.0 && s2 > 0.0) {
        return None;
    }
    let theta = (dot(cross(n1, n2), e) / l).atan2(dot(n1, n2));
    let scaled = |s: f32, v: Point| [s * v[0], s * v[1], s * v[2]];
    let g0 = scaled(-l / s1, n1);
    let g3 = scaled(-l / s2, n2);
    let g1 = add_scaled(
        scaled(-dot(sub(p[0], p[2]), e) / (l * s1), n1),
        -dot(sub(p[3], p[2]), e) / (l * s2),
        n2,
    );
    let g2 = add_scaled(
        scaled(dot(sub(p[0], p[1]), e) / (l * s1), n1),
        dot(sub(p[3], p[1]), e) / (l * s2),
        n2,
    );
    Some((theta, [g0, g1, g2, g3]))
}

/// How far the angle `theta` of `angle` is from the hinge's rest angle, signed
/// as `theta` is.
///
/// An angle is known up to a full turn, and which turn is meant is a choice. A
/// flat hinge resting at half a turn must fold the way its sign says, and one
/// pressed a little past half a turn must come back, not unfold all the way
/// round. So the jump sits halfway between those two: at half a turn from flat
/// for a hinge that rests flat, and at a quarter turn on the far side of flat
/// for one that rests at half a turn.
pub fn deviation(hinge: &SeamHinge, theta: f32) -> f32 {
    use std::f32::consts::PI;
    let side = if hinge.rest < 0.0 { -1.0 } else { 1.0 };
    let rest = side * hinge.rest;
    let mut folded = side * hinge.turn * theta;
    if folded < 0.5 * rest - PI {
        folded += 2.0 * PI;
    }
    side * hinge.turn * (folded - rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> [Point; 4] {
        [
            [0.2, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.7, -0.8, 0.0],
        ]
    }

    #[test]
    fn a_flat_pair_has_no_angle() {
        assert!(angle(flat()).unwrap().0.abs() < 1e-6);
    }

    #[test]
    fn the_gradient_is_the_angle_differenced() {
        let mut p = flat();
        p[0] = [0.1, 0.9, 0.3];
        p[3] = [0.8, -0.7, 0.4];
        p[2] = [1.1, 0.1, -0.1];
        let (_, gradient) = angle(p).unwrap();
        let h = 1e-3;
        for point in 0..4 {
            for axis in 0..3 {
                let (mut up, mut down) = (p, p);
                up[point][axis] += h;
                down[point][axis] -= h;
                let numeric = (angle(up).unwrap().0 - angle(down).unwrap().0) / (2.0 * h);
                assert!(
                    (numeric - gradient[point][axis]).abs() < 2e-3,
                    "point {point} axis {axis}: {numeric} against {}",
                    gradient[point][axis]
                );
            }
        }
    }

    /// Two unit squares side by side, `gap` apart, stitched edge to edge.
    fn side_by_side(gap: f32) -> (Vec<Point>, Vec<[u32; 3]>, Vec<Stitch>) {
        let position = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0 + gap, 0.0, 0.0],
            [2.0 + gap, 0.0, 0.0],
            [2.0 + gap, 1.0, 0.0],
            [1.0 + gap, 1.0, 0.0],
        ];
        let faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 7], [5, 6, 7]];
        let row = |a: u32, b: u32| Stitch {
            index: [a, a, a, b, b, b].into(),
            weight: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into(),
            stiffness: 1.0,
            rest_length: 0.0,
            has_rest_length: 0,
            start: 0.0,
            bend: 1,
            bend_angle: 0.0,
        };
        (position, faces, vec![row(1, 4), row(2, 7)])
    }

    #[test]
    fn one_hinge_crosses_the_seam_and_acts_only_once_closed() {
        for (gap, expected) in [(0.0, 1.0), (0.75, 0.5), (2.0, 0.0)] {
            let (position, faces, stitch) = side_by_side(gap);
            let found = hinges(&stitch, &faces, |_| 0.5, |v| v);
            assert_eq!(found.len(), 1);
            let weight = closed_weight(&found[0], |v| position[v as usize]);
            assert!((weight - expected).abs() < 1e-5, "gap {gap}: {weight}");
        }
    }

    #[test]
    fn a_corner_shared_by_two_seams_takes_the_target_on_its_own_edge() {
        let (mut position, mut faces, mut stitch) = side_by_side(0.0);
        // A third sheet, also stitched to the source's vertex 1, listed first.
        position.extend([[1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [2.0, -1.0, 0.0]]);
        faces.push([8, 9, 10]);
        let mut other = stitch[0];
        other.index = [1, 1, 1, 9, 9, 9].into();
        stitch.insert(0, other);
        let found = hinges(&stitch, &faces, |_| 0.5, |v| v);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].face, [0, 2]);
        assert_eq!(closed_weight(&found[0], |v| position[v as usize]), 1.0);
    }

    #[test]
    fn a_dart_tip_no_stitch_names_is_its_own_target() {
        // Two triangles sharing only vertex 0, the tip; side 0-1 of one is
        // stitched to side 0-3 of the other, at its far vertex alone.
        let position = vec![
            [0.0, 0.0, 0.0],
            [-0.1, -1.0, 0.0],
            [-1.0, -0.5, 0.0],
            [0.1, -1.0, 0.0],
            [1.0, -0.5, 0.0],
        ];
        let faces = vec![[0, 2, 1], [0, 3, 4]];
        let stitch = vec![Stitch {
            index: [1, 1, 1, 3, 3, 3].into(),
            weight: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into(),
            stiffness: 1.0,
            rest_length: 0.0,
            has_rest_length: 0,
            start: 0.0,
            bend: 1,
            bend_angle: 0.0,
        }];
        let found = hinges(&stitch, &faces, |_| 0.5, |v| v);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].face, [0, 1]);
        assert_eq!(closed_weight(&found[0], |v| position[v as usize]), 1.0);
    }

    #[test]
    fn a_seam_with_one_stitched_end_forms_no_hinge() {
        let (_, faces, stitch) = side_by_side(0.0);
        assert!(hinges(&stitch[..1], &faces, |_| 0.5, |v| v).is_empty());
    }

    /// A flap stitched to the seam of two welded squares bends with the one it
    /// is sewn to, whichever that is and whichever way round it is sewn.
    #[test]
    fn a_flap_on_a_welded_seam_bends_with_its_own_piece() {
        // The squares share the edge 1-2; before the weld the right one had 10-11.
        let faces = vec![[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2], [6, 7, 8]];
        let face = vec![[0, 1, 2], [0, 2, 3], [10, 4, 5], [10, 5, 11], [6, 7, 8]];
        let row = |a: u32, b: u32| Stitch { index: [a, a, a, b, b, b].into(), ..side_by_side(0.0).2[0] };
        for (at, wing, side) in [([1, 2], 0, 0), ([10, 11], 5, 3)] {
            for turned in [false, true] {
                let pair = |a: u32, b: u32| if turned { (b, a) } else { (a, b) };
                let rows = [pair(6, 1), pair(7, 2)].map(|(a, b)| row(a, b));
                let stitch = [pair(6, at[0]), pair(7, at[1])].map(|(a, b)| [a, a, a, b, b, b]);
                let own = Unwelded { face: face.clone(), stitch: stitch.to_vec(), joined: Vec::new() };
                let found = own.hinges(&rows, &faces, |_| 0.5);
                assert_eq!(found.len(), 1);
                assert_eq!(found[0].face, if turned { [side, 4] } else { [4, side] });
                let mut read = found[0].vertex[..found[0].count].to_vec();
                read.sort_unstable();
                let mut want = vec![1, 2, 6, 7, 8, wing];
                want.sort_unstable();
                assert_eq!(read, want);
            }
        }
    }

    /// A stitch left open beside one that joined bends with the edge between
    /// them, and an edge between two that joined is the mesh's own.
    #[test]
    fn a_stitch_left_beside_a_joined_one_still_bends() {
        let (position, face, mut stitch) = side_by_side(0.0);
        stitch.iter_mut().for_each(|s| s.bend_angle = 0.4);
        // Vertices 1 and 4 have become 1.
        let faces = vec![[0, 1, 2], [0, 2, 3], [1, 5, 7], [5, 6, 7]];
        let own = Unwelded { face, stitch: vec![[2, 2, 2, 7, 7, 7]], joined: vec![stitch[0]] };
        let found = own.hinges(&stitch[1..], &faces, |_| 0.5);
        assert_eq!(found.len(), 1);
        let mut read = found[0].vertex[..found[0].count].to_vec();
        read.sort_unstable();
        assert_eq!((read, found[0].rest), (vec![0, 1, 2, 5, 7], 0.4));
        assert_eq!(closed_weight(&found[0], |v| position[v as usize]), 1.0);
        // Alone, it was never beside an edge to bend with.
        assert!(Unwelded { joined: Vec::new(), ..own.clone() }.hinges(&stitch[1..], &faces, |_| 0.5).is_empty());
        // With both joined, a stitch further on bends with its own edge alone.
        let both = Unwelded { stitch: vec![[3, 3, 3, 6, 6, 6]], joined: stitch.clone(), ..own };
        let elsewhere = Stitch { index: [3, 3, 3, 6, 6, 6].into(), ..stitch[0] };
        let faces = vec![[0, 1, 2], [0, 2, 3], [1, 5, 2], [5, 6, 2]];
        let found = both.hinges(&[elsewhere], &faces, |_| 0.5);
        assert_eq!(found.iter().map(|h| h.face).collect::<Vec<_>>(), [[1, 3]]);
    }

    /// The hinge of two squares sewn at rest angle `rest`, after `change`.
    fn folded_hinge(rest: f32, change: impl Fn(&mut Vec<[u32; 3]>, &mut Vec<Stitch>)) -> SeamHinge {
        let (_, mut faces, mut stitch) = side_by_side(0.0);
        for row in &mut stitch {
            row.bend_angle = rest;
        }
        change(&mut faces, &mut stitch);
        let mut found = hinges(&stitch, &faces, |_| 0.5, |v| v);
        assert_eq!(found.len(), 1);
        found.remove(0)
    }

    /// The deviation with the target square turned up about the seam by
    /// `fold`, toward the +z side its faces look to.
    fn deviation_at(hinge: &SeamHinge, fold: f32) -> f32 {
        let (mut position, ..) = side_by_side(0.0);
        for p in &mut position[4..] {
            let reach = p[0] - 1.0;
            *p = [1.0 + reach * fold.cos(), p[1], reach * fold.sin()];
        }
        let mut point = [[0.0f32; 3]; 4];
        for (k, p) in point.iter_mut().enumerate() {
            for slot in 0..hinge.count {
                *p = add_scaled(*p, hinge.weight[k][slot], position[hinge.vertex[slot] as usize]);
            }
        }
        deviation(hinge, angle(point).unwrap().0)
    }

    #[test]
    fn a_seam_rests_at_its_angle_on_the_side_the_source_normal_points_to() {
        for rest in [-3.0f32, -1.2, 0.0, 0.7, 2.5] {
            let plain = folded_hinge(rest, |_, _| {});
            assert!(deviation_at(&plain, rest).abs() < 1e-5, "rest {rest}");
            // Turning the source over turns the side over.
            let over = folded_hinge(rest, |faces, _| faces[..2].iter_mut().for_each(|f| f.swap(0, 1)));
            assert!(deviation_at(&over, -rest).abs() < 1e-5, "rest {rest}, source over");
            // Which piece is the source does not matter when both face one way.
            let swapped = folded_hinge(rest, |_, stitch| {
                for s in stitch {
                    let i = s.index;
                    s.index = [i[3], i[4], i[5], i[0], i[1], i[2]].into();
                }
            });
            assert!(deviation_at(&swapped, rest).abs() < 1e-5, "rest {rest}, swapped");
        }
    }

    #[test]
    fn half_a_turn_folds_the_way_its_sign_says_and_comes_back_from_beyond() {
        use std::f32::consts::PI;
        for side in [1.0f32, -1.0] {
            let hinge = folded_hinge(side * PI, |_, _| {});
            // Signed as the fold is: a negative value drives the fold up.
            let along = |fold: f32| side * hinge.turn * deviation_at(&hinge, side * fold);
            assert!((along(0.0) + PI).abs() < 1e-4);
            assert!((along(-0.3) + PI + 0.3).abs() < 1e-4);
            assert!((along(PI + 0.2) - 0.2).abs() < 1e-4);
        }
    }

    #[test]
    fn a_flat_rest_leaves_the_angle_as_it_is() {
        let hinge = folded_hinge(0.0, |_, _| {});
        for theta in [-std::f32::consts::PI, -1.1, 0.0, 0.3, std::f32::consts::PI] {
            assert_eq!(deviation(&hinge, theta), theta);
        }
    }
}
