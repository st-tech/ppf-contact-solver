// File: limiting.rs
// Code: Claude Code
// License: Apache v2.0

//! What cut a step: the pair whose time of impact the line search took.
//!
//! The contact sweep keeps, in the slot of every vertex and edge, the pair that
//! set that slot's time (`ccd_record_limit`, `contact/ccd_sweep.kernel.cpp`).
//! The driver reads the smallest slot only when a Newton iteration was cut more
//! than any before it in the same step, so a step that is not cut costs nothing
//! and one that is costs two array reads. `backend.rs` prints the line, because
//! it knows the objects by name.

use super::ccd::{Limit, LimitKind};
use crate::data::{DataSet, IntersectionRecord, VertexProp, NO_OBJECT_INDEX};
use ppf_cts_core::kernels::proximity::{edge_edge_dist_sq, point_triangle_dist_sq};

/// One side of the pair.
#[derive(Clone, Debug, PartialEq)]
pub struct Side {
    /// One vertex, or the two of an edge, or the three of a face.
    pub vertices: Vec<u32>,
    /// On the static collision mesh, which numbers its vertices by itself.
    pub collider: bool,
    pub object: Option<u32>,
}

/// The pair, with every length in the solver's units.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub sides: [Side; 2],
    /// Their distance where the iteration began, and where the cut left it.
    pub distance: [f64; 2],
    pub offset: f64,
    /// The pair's contact gap, over which the contact pushes.
    pub ghat: f64,
    /// How far the whole iteration would have moved one side against the other.
    pub moving: f64,
}

/// What limited an iteration.
#[derive(Clone, Debug, PartialEq)]
pub enum Cause {
    Pair(Pair),
    /// The strain limit, and the face or the rod's edge that reached it.
    StrainLimit(Side),
    /// Something without a pair: a floor, a sphere, or a rigid body's turn.
    Other,
}

/// The most severe cut of one step.
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub cause: Cause,
    /// The share of the iteration that was allowed.
    pub share: f32,
    pub iteration: u32,
}

static LAST: std::sync::Mutex<Option<Cut>> = std::sync::Mutex::new(None);

pub fn record(cut: Option<Cut>) {
    *LAST.lock().unwrap() = cut;
}

/// Take the cut of the step that just ran, if it had one.
pub fn take() -> Option<Cut> {
    LAST.lock().unwrap().take()
}

fn object_of(props: &[VertexProp], vertex: u32) -> Option<u32> {
    let object = props[vertex as usize].object_index;
    (object != NO_OBJECT_INDEX).then_some(object)
}

/// The face, or with `rod` the edge, that the strain limiter keeps at `slot`.
pub fn strained(data: &DataSet, props: &[VertexProp], slot: usize, rod: bool) -> Side {
    let mesh = &data.mesh.mesh;
    let vertices = if rod {
        let e = mesh.edge.as_slice()[slot];
        vec![e[0], e[1]]
    } else {
        let f = mesh.face.as_slice()[slot];
        vec![f[0], f[1], f[2]]
    };
    Side { object: object_of(props, vertices[0]), vertices, collider: false }
}

/// The vertex, edge or face numbered `index`, by its `corners` vertices.
fn element(data: &DataSet, props: &[VertexProp], corners: usize, collider: bool, index: u32) -> Side {
    let still = &data.constraint.mesh;
    let (faces, edges, props) = if collider {
        (&still.face, &still.edge, still.prop.vertex.as_slice())
    } else {
        (&data.mesh.mesh.face, &data.mesh.mesh.edge, props)
    };
    let vertices = match corners {
        1 => vec![index],
        2 => edges.as_slice()[index as usize].as_slice().to_vec(),
        _ => faces.as_slice()[index as usize].as_slice().to_vec(),
    };
    Side { object: object_of(props, vertices[0]), vertices, collider }
}

/// The two elements of `limit`, by their vertices.
pub fn sides(data: &DataSet, props: &[VertexProp], limit: &Limit) -> [Side; 2] {
    let [a, b] = match limit.kind {
        LimitKind::VertexFace => [(1, false), (3, false)],
        LimitKind::VertexVertex => [(1, false), (1, false)],
        LimitKind::VertexEdge => [(1, false), (2, false)],
        LimitKind::EdgeEdge => [(2, false), (2, false)],
        LimitKind::VertexColliderFace => [(1, false), (3, true)],
        LimitKind::ColliderVertexFace => [(1, true), (3, false)],
        LimitKind::EdgeColliderEdge => [(2, false), (2, true)],
    };
    [
        element(data, props, a.0, a.1, limit.elements.0),
        element(data, props, b.0, b.1, limit.elements.1),
    ]
}

/// One line for a pair the intersection scan found: both elements with their
/// objects, and the mean of their corners.
pub fn describe_crossing(
    data: &DataSet,
    record: &IntersectionRecord,
    scale: f64,
    name: &dyn Fn(Option<u32>) -> String,
) -> String {
    use super::intersection::{
        RECORD_COLLISION_EDGE, RECORD_COLLISION_MESH, RECORD_EDGE_EDGE, RECORD_FACE_EDGE,
        RECORD_POINT_POINT,
    };
    let [a, b] = match record.itype {
        RECORD_FACE_EDGE => [(3, false), (2, false)],
        RECORD_EDGE_EDGE => [(2, false), (2, false)],
        RECORD_COLLISION_MESH => [(3, true), (2, false)],
        RECORD_POINT_POINT => [(1, false), (1, false)],
        RECORD_COLLISION_EDGE => [(3, false), (2, true)],
        other => unreachable!("intersection record of kind {other}"),
    };
    let props = data.prop.vertex.as_slice();
    let corners = (record.num_verts0 + record.num_verts1) as usize;
    let near: [f64; 3] = std::array::from_fn(|k| {
        let sum: f64 = (0..corners).map(|c| f64::from(record.positions[3 * c + k])).sum();
        sum * scale / corners as f64
    });
    // Two vertices never cross: the scan takes them by their distance, and the
    // two ends of one short edge count.
    let how = if record.itype == RECORD_POINT_POINT {
        let p = &record.positions;
        let apart: f64 =
            (0..3).map(|k| f64::from(p[k] - p[3 + k]).powi(2)).sum::<f64>().sqrt();
        let offset = |v: u32| {
            f64::from(data.param_arrays.vertex.as_slice()[props[v as usize].param_index as usize].offset)
        };
        let e = |value: f64| super::log::c_exponential(value * scale, 2);
        let offsets = offset(record.elem0) + offset(record.elem1);
        format!("too close, {} apart and their contact offsets add up to {}", e(apart), e(offsets))
    } else {
        "intersecting".to_string()
    };
    format!(
        "{how}: {} and {}, near ({:.4}, {:.4}, {:.4})",
        describe_side(&element(data, props, a.0, a.1, record.elem0), name),
        describe_side(&element(data, props, b.0, b.1, record.elem1), name),
        near[0],
        near[1],
        near[2]
    )
}

type Point = [f64; 3];

/// The distance the sweep measures between two sides: of the elements
/// themselves, or, where they share a vertex, of a free end to the other side.
pub fn distance(sides: &[Side; 2], at: &[Vec<Point>; 2]) -> f64 {
    let [a, b] = at;
    let shared = |v: &u32, other: &Side| other.vertices.contains(v);
    let connected = sides[0].collider == sides[1].collider
        && sides[0].vertices.iter().any(|v| shared(v, &sides[1]));
    let squared = match (connected, a.len(), b.len()) {
        (false, 1, 3) => point_triangle_dist_sq(a[0], b[0], b[1], b[2]),
        // The far edge of the vertex's own triangle.
        (true, 1, 3) => {
            let far: Vec<Point> = (0..3)
                .filter(|&k| sides[1].vertices[k] != sides[0].vertices[0])
                .map(|k| b[k])
                .collect();
            edge_edge_dist_sq(a[0], a[0], far[0], far[1])
        }
        (true, 2, 2) => {
            let ends = |s: usize| {
                (0..2).filter(move |&k| !shared(&sides[s].vertices[k], &sides[1 - s]))
            };
            ends(0)
                .map(|k| edge_edge_dist_sq(a[k], a[k], b[0], b[1]))
                .chain(ends(1).map(|k| edge_edge_dist_sq(b[k], b[k], a[0], a[1])))
                .fold(f64::INFINITY, f64::min)
        }
        _ => edge_edge_dist_sq(a[0], a[a.len() - 1], b[0], b[b.len() - 1]),
    };
    squared.sqrt()
}

/// The pair of `limit`, from the positions the iteration began and would have
/// ended at. `share` is how far along it went.
pub fn measure(sides: [Side; 2], limit: &Limit, share: f64, from: &[Vec<Point>; 2], to: &[Vec<Point>; 2]) -> Pair {
    let moved = |s: usize, k: usize, t: f64| -> Point {
        std::array::from_fn(|i| from[s][k][i] + t * (to[s][k][i] - from[s][k][i]))
    };
    let pose = |t: f64| -> [Vec<Point>; 2] {
        std::array::from_fn(|s| (0..from[s].len()).map(|k| moved(s, k, t)).collect())
    };
    let mut moving = 0.0f64;
    for a in 0..from[0].len() {
        for b in 0..from[1].len() {
            let step = |s: usize, k: usize, i: usize| to[s][k][i] - from[s][k][i];
            let relative: f64 = (0..3).map(|i| (step(0, a, i) - step(1, b, i)).powi(2)).sum();
            moving = moving.max(relative.sqrt());
        }
    }
    Pair {
        distance: [distance(&sides, &pose(0.0)), distance(&sides, &pose(share))],
        offset: f64::from(limit.offset),
        ghat: f64::from(limit.ghat),
        moving,
        sides,
    }
}

fn describe_side(side: &Side, name: &dyn Fn(Option<u32>) -> String) -> String {
    let kind = ["vertex", "edge", "face"][side.vertices.len() - 1];
    let vertices: Vec<String> = side.vertices.iter().map(u32::to_string).collect();
    let vertices = vertices.join("-");
    // A session need not say which object a static collider's vertex is of.
    match (side.collider, side.object) {
        (true, None) => format!("collider {kind} {vertices}"),
        (true, object) => format!("collider {kind} {vertices} of {}", name(object)),
        (false, object) => format!("{kind} {vertices} of {}", name(object)),
    }
}

/// The line of the log. `name` turns an object into the user's name for it, and
/// `scale` the solver's lengths into the scene's.
pub fn describe(cut: &Cut, scale: f64, name: &dyn Fn(Option<u32>) -> String) -> String {
    let e = |value: f64| super::log::c_exponential(value * scale, 2);
    let side = |side: &Side| describe_side(side, name);
    let by = match &cut.cause {
        Cause::Pair(pair) => format!(
            "{} and {}, distance {} -> {}, offset {}, contact gap {}, moving {}",
            side(&pair.sides[0]),
            side(&pair.sides[1]),
            e(pair.distance[0]),
            e(pair.distance[1]),
            e(pair.offset),
            e(pair.ghat),
            e(pair.moving)
        ),
        Cause::StrainLimit(element) => format!("the strain limit at {}", side(element)),
        Cause::Other => "a floor, a sphere or a rigid body's turn".to_string(),
    };
    format!(
        "step limited to {} in newton step {} by {by}",
        super::log::c_exponential(f64::from(cut.share), 2),
        cut.iteration
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn side(vertices: &[u32], object: u32) -> Side {
        Side { vertices: vertices.to_vec(), collider: false, object: Some(object) }
    }

    #[test]
    fn a_falling_edge_is_measured_at_both_ends_of_the_cut() {
        let limit = Limit { kind: LimitKind::EdgeEdge, elements: (0, 1), offset: 0.1, ghat: 0.2 };
        let sides = [side(&[0, 1], 3), side(&[2, 3], 4)];
        let below = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
        let from = [vec![[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], below.clone()];
        let to = [vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0]], below];
        let pair = measure(sides, &limit, 0.25, &from, &to);
        assert!((pair.distance[0] - 1.0).abs() < 1e-12 && (pair.distance[1] - 0.5).abs() < 1e-12);
        assert!((pair.moving - 2.0).abs() < 1e-12);
        let cut = Cut { cause: Cause::Pair(pair), share: 0.25, iteration: 2 };
        let name = |object: Option<u32>| format!("'{}'", object.unwrap());
        assert_eq!(
            describe(&cut, 1.0, &name),
            "step limited to 2.50e-01 in newton step 2 by edge 0-1 of '3' and edge 2-3 of '4', \
             distance 1.00e+00 -> 5.00e-01, offset 1.00e-01, contact gap 2.00e-01, \
             moving 2.00e+00"
        );
    }

    #[test]
    fn connected_elements_are_measured_from_their_free_ends() {
        // Two edges folded at vertex 1: the shared end is not a distance.
        let sides = [side(&[0, 1], 0), side(&[1, 2], 0)];
        let at = [
            vec![[1.0, 0.1, 0.0], [0.0, 0.0, 0.0]],
            vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        ];
        assert!((distance(&sides, &at) - 0.1).abs() < 1e-12);
        // A vertex and its own triangle: the far edge.
        let sides = [side(&[0], 0), side(&[0, 1, 2], 0)];
        let face = vec![[0.0, 0.3, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert!((distance(&sides, &[vec![face[0]], face]) - 0.3).abs() < 1e-12);
    }
}
