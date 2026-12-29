// File: stitch_line.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Stitch lines: chosen edges of a shell that carry a thread.
//!
//! A line adds a stretch and a bending stiffness along edges the cloth already
//! has, and may ask those edges to be shorter than they were drawn, which
//! puckers the cloth. It adds no mass, no thickness and no contact. The thread is
//! elastic: it keeps its rest length where the cloth creeps.
//!
//! BOTH TERMS ARE THE ROD'S, dispatched over tables of their own
//! (`driver::assemble::stitch_lines`): a line edge is not a rod of the scene,
//! whose edges carry mass and contact.
//!
//! THE REFERENCE WEIGHT. The material values of this solver are divided by
//! density, so a line needs one: that of a strip of its own cloth `WIDTH` wide.
//! The stretch stiffness is the Young's modulus of that strip, whatever the
//! cloth weighs and however it is meshed.
//!
//! The rest length comes from the rest shape of the triangles beside the edge,
//! so it follows a flat pattern and a shrink. The rest angle at a vertex is the
//! one the line was drawn with, so a curved line rests in its curve.

use crate::cvec::CVec;
use crate::data::{DataSet, EdgeParam, EdgeProp, Mat2x2f, Vec2u, Vec3u};
use std::collections::{BTreeMap, HashMap};

/// The width of the strip of cloth a line is compared with, in meters.
const WIDTH: f32 = 0.01;

/// One edge of a line, as the scene states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineEdge {
    pub vertex: [u32; 2],
    pub line: u32,
    pub stretch: f32,
    pub bend: f32,
    /// How much shorter than drawn the edge rests, as a share of its length.
    pub shorten: f32,
}

/// A vertex where a line bends: the vertex between its two neighbors along the
/// line, and the two edges that meet there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    pub node: [u32; 3],
    pub edge: [u32; 2],
    /// How many sites before this one have the same middle vertex. Lines that
    /// cross have one there each, and the rod's kernel reads one rest angle per
    /// vertex, so each layer is a dispatch of its own.
    pub layer: u32,
}

/// Where the lines bend: every vertex exactly two edges of one line share.
pub fn sites(lines: &[LineEdge]) -> Vec<Site> {
    let mut meet: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
    for (i, e) in lines.iter().enumerate() {
        for v in e.vertex {
            meet.entry((v, e.line)).or_default().push(i as u32);
        }
    }
    let mut layers: HashMap<u32, u32> = HashMap::new();
    meet.iter()
        .filter(|(_, edges)| edges.len() == 2)
        .map(|(&(v, _), edges)| {
            let other = |e: u32| {
                let [a, b] = lines[e as usize].vertex;
                if a == v { b } else { a }
            };
            let next = layers.entry(v).or_insert(0);
            let layer = *next;
            *next += 1;
            Site { node: [other(edges[0]), v, other(edges[1])], edge: [edges[0], edges[1]], layer }
        })
        .collect()
}

/// The rest length of the edge between corners `a` and `b` of a triangle whose
/// inverse rest matrix is `inv`.
fn rest_length(inv: &Mat2x2f, a: usize, b: usize) -> f64 {
    let rest = inv
        .cast::<f64>()
        .try_inverse()
        .expect("a shell triangle's rest shape has area");
    let corner = |k: usize| match k {
        0 => na::Vector2::zeros(),
        k => rest.column(k - 1).into_owned(),
    };
    (corner(b) - corner(a)).norm()
}

/// The two edges of a line that meet at `v`, from there outward, as they rest.
/// Each edge is its two vertices and where they rest in each triangle beside it.
/// Along a welded seam those triangles may lie in two patterns, so the two are
/// read where `v` rests in one place; a line that crosses from one pattern to
/// the other has no such place, and each edge is read in its own.
fn arms(v: u32, edges: [([u32; 2], &[[na::Vector3<f64>; 2]]); 2]) -> (na::Vector3<f64>, na::Vector3<f64>) {
    // Where `v` rests and where the other end does.
    let [first, second] = edges.map(|(vertex, ends)| {
        ends.iter().map(move |&[p, q]| if vertex[0] == v { (p, q) } else { (q, p) })
    });
    let pairs: Vec<_> = first.flat_map(|a| second.clone().map(move |b| (a, b))).collect();
    let together = pairs.iter().position(|(a, b)| a.0 == b.0);
    let ((v0, a), (v1, b)) = match together {
        Some(k) => pairs[k],
        None => pairs[0],
    };
    (a - v0, b - v1)
}

/// Fill the stitch line tables of `data` from `lines`. `rest` holds the rest
/// position of a vertex.
pub fn attach(data: &mut DataSet, faces: &[[u32; 3]], lines: &[LineEdge], rest: impl Fn(usize, usize) -> na::Vector3<f64>) {
    if lines.is_empty() {
        return;
    }
    let key = |a: u32, b: u32| (a.min(b), a.max(b));
    // Several lines may share an edge: a seam sewn into one and topstitched from
    // both pieces.
    let mut wanted: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, e) in lines.iter().enumerate() {
        wanted.entry(key(e.vertex[0], e.vertex[1])).or_default().push(i);
    }
    // Of the triangles beside each edge: how many, the edge's rest length, the
    // cloth's mass per area and its two damping values, summed.
    let mut beside = vec![[0.0f64; 5]; lines.len()];
    // Where the two ends of each edge rest, in each of those triangles.
    let mut ends = vec![Vec::new(); lines.len()];
    let shells = data.shell_face_count as usize;
    for (f, face) in faces.iter().enumerate().take(shells) {
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let Some(on_it) = wanted.get(&key(face[a], face[b])) else {
                continue;
            };
            let prop = &data.prop.face.as_slice()[f];
            let param = &data.param_arrays.face.as_slice()[prop.param_index as usize];
            let add = [
                1.0,
                rest_length(&data.inv_rest2x2.as_slice()[f], a, b),
                f64::from(prop.mass) / f64::from(prop.area),
                f64::from(param.deform_damping),
                f64::from(param.bend_damping),
            ];
            for &i in on_it {
                for (sum, x) in beside[i].iter_mut().zip(add) {
                    *sum += x;
                }
                let (first, last) = if lines[i].vertex[0] == face[a] { (a, b) } else { (b, a) };
                ends[i].push([rest(f, first), rest(f, last)]);
            }
        }
    }
    let mut prop = Vec::with_capacity(lines.len());
    let mut param = Vec::with_capacity(lines.len());
    let mut weight = Vec::with_capacity(lines.len());
    for (i, (e, sum)) in lines.iter().zip(&beside).enumerate() {
        let [a, b] = e.vertex;
        assert!(sum[0] > 0.0, "stitch line {a}-{b} is not an edge of a shell triangle");
        let [length, density, deform, bend] = [1, 2, 3, 4].map(|k| (sum[k] / sum[0]) as f32);
        // Mass per length of the strip.
        let strip = WIDTH * density;
        weight.push(strip);
        let length = (1.0 - e.shorten) * length;
        prop.push(EdgeProp {
            length,
            initial_length: length,
            // The rod's force is its stiffness times this times the strain, so
            // a mass per length keeps the force free of the edge's own length.
            mass: strip,
            param_index: i as u32,
            ..Default::default()
        });
        param.push(EdgeParam {
            stiffness: e.stretch,
            bend: e.bend,
            deform_damping: deform,
            bend_damping: bend,
            ..Default::default()
        });
    }
    let sites = sites(lines);
    let mut mass = Vec::with_capacity(sites.len());
    let mut angle = Vec::with_capacity(sites.len());
    for s in &sites {
        let [i, j] = s.edge.map(|e| e as usize);
        mass.push(0.25 * (weight[i] + weight[j]) * (prop[i].length + prop[j].length));
        let (a, b) = arms(s.node[1], [i, j].map(|e| (lines[e].vertex, &ends[e][..])));
        angle.push(a.cross(&b).norm().atan2(a.dot(&b)) as f32);
    }
    let edge: Vec<Vec2u> = lines.iter().map(|e| Vec2u::from(e.vertex)).collect();
    let node: Vec<Vec3u> = sites.iter().map(|s| Vec3u::from(s.node)).collect();
    let pair: Vec<Vec2u> = sites.iter().map(|s| Vec2u::from(s.edge)).collect();
    let layer: Vec<u32> = sites.iter().map(|s| s.layer).collect();
    data.line_edge = CVec::from(&edge[..]);
    data.line_prop = CVec::from(&prop[..]);
    data.line_param = CVec::from(&param[..]);
    data.line_node = CVec::from(&node[..]);
    data.line_site_edge = CVec::from(&pair[..]);
    data.line_layer = CVec::from(&layer[..]);
    data.line_site_mass = CVec::from(&mass[..]);
    data.line_site_angle = CVec::from(&angle[..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(a: u32, b: u32, line: u32) -> LineEdge {
        LineEdge { vertex: [a, b], line, stretch: 1.0, bend: 1.0, shorten: 0.0 }
    }

    #[test]
    fn a_line_bends_where_two_of_its_own_edges_meet() {
        // Lines 7 and 9 cross at vertex 1; line 5 branches at vertex 20.
        let lines = [
            edge(0, 1, 7), edge(2, 1, 7), edge(10, 1, 9), edge(1, 11, 9),
            edge(20, 21, 5), edge(20, 22, 5), edge(20, 23, 5),
        ];
        let found = sites(&lines);
        assert_eq!(
            found,
            [
                Site { node: [0, 1, 2], edge: [0, 1], layer: 0 },
                Site { node: [10, 1, 11], edge: [2, 3], layer: 1 },
            ]
        );
    }

    #[test]
    fn a_closed_line_bends_at_every_vertex() {
        let lines = [edge(0, 1, 0), edge(1, 2, 0), edge(2, 0, 0)];
        assert_eq!(sites(&lines).len(), 3);
    }

    #[test]
    fn the_arms_of_a_line_are_read_in_one_pattern() {
        let at = |x: f64, y: f64| na::Vector3::new(x, y, 0.0);
        // Edge 1-2 lies on a seam, in a pattern turned a quarter and in this one.
        let seam = [[at(9.0, 0.0), at(9.0, 1.0)], [at(1.0, 0.0), at(2.0, 0.0)]];
        let inner = [[at(0.0, 0.0), at(1.0, 0.0)]];
        let (a, b) = arms(1, [([0, 1], &inner[..]), ([1, 2], &seam[..])]);
        assert_eq!((a, b), (at(-1.0, 0.0), at(1.0, 0.0)));
        let (a, b) = arms(1, [([0, 1], &inner[..]), ([1, 2], &seam[..1])]);
        assert_eq!((a, b), (at(-1.0, 0.0), at(0.0, 1.0)));
    }

    #[test]
    fn the_rest_length_is_read_off_the_triangle() {
        // Corners (0, 0), (3, 0) and (0, 4).
        let inv = Mat2x2f::new(3.0, 0.0, 0.0, 4.0).try_inverse().unwrap();
        for (a, b, want) in [(0, 1, 3.0), (1, 2, 5.0), (2, 0, 4.0)] {
            assert!((rest_length(&inv, a, b) - want).abs() < 1e-6);
        }
    }
}
