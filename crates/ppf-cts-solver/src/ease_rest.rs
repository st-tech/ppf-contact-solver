// File: ease_rest.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! A shell that starts stretched past its strain limit, eased onto its rest
//! shape.
//!
//! The strain limit is a barrier the cloth must be inside of from the first
//! step, so cloth laid round a body larger than its pattern cannot start. Here
//! each triangle that starts past its limit gets a rest triangle enlarged just
//! enough to be inside it, and the enlargement is taken back while the cloth
//! follows. A triangle within its limit keeps its rest shape throughout.
//!
//! ONE NUMBER PER TRIANGLE. The enlargement at the start is `G`, symmetric with
//! no singular value below one (but see a woven triangle below), along the axes the triangle is stretched in.
//! With `left` of it remaining the rest edge matrix is `(I + left (G - I)) D`,
//! where `D` is the authored one. `left` only falls. All enlargements of one
//! triangle share their axes, so a larger `left` is a larger rest shape in every
//! direction and the stretch measured against it never rises with `left`: any
//! `left` between the smallest one that keeps the stretch within a bound and
//! the present one is inside the bound too, which is what the bisection uses.
//!
//! A WOVEN TRIANGLE, one with a shear limit, may also start sheared past it, which
//! no enlargement along its axes takes away. Its `G` is then the stretch it starts
//! at, so the rest triangle has the shape of the start. The shear need not fall
//! with every rise of `left`, so the bisection may keep more than it must; what it
//! keeps is inside the bound.
//!
//! THE LIMIT IS NEVER CROSSED. The step before left the triangle inside its
//! limit against the present rest shape, and `left` falls only to a value
//! whose stretch at the present positions is inside it as well.
//!
//! At `left = 0` the authored matrix is written back bit for bit and the
//! triangle is dropped, so nothing of the enlargement outlives it.

use crate::data::{FaceParam, Mat2x2f};
use na::{Matrix2, Matrix3x2, Vector3};
use serde::{Deserialize, Serialize};

/// The share of the limit a triangle is stretched to at the start: under
/// tension, which is what draws the cloth in, with room to the barrier.
const START: f64 = 0.5;
/// The share of the limit the rest shape may bring a triangle to at once.
const FOLLOW: f64 = 0.9;
/// The share it may bring a triangle to that stays where it is. The limit pulls
/// with a finite force at `FOLLOW`, and a triangle under a greater load comes
/// to rest there; the pull grows without bound toward the limit, so each step
/// halves the room left until the cloth follows. Below `ARRIVE`: cloth held
/// here goes on to its authored rest shape.
const PRESS: f64 = 0.97;
/// The share of the limit within which a triangle takes its authored rest
/// shape. Above `FOLLOW`, so cloth that rests near its limit under load alone
/// is not left on an enlarged rest shape.
const ARRIVE: f64 = 0.98;
/// The shortest time, in seconds of the simulation, the easing takes: `left`
/// is no less than one minus the time over this.
const SHORTEST: f64 = 0.2;
/// The least a woven triangle's rest shape takes of an edge the start squeezed
/// flat, the ratio below which a rest triangle cannot be inverted.
const THINNEST: f64 = 0.01;
/// The most triangles a report names.
const NAMED: usize = 100;

/// What a triangle is held to, as `FaceParam` gives it.
#[derive(Clone, Copy)]
pub struct Limit {
    stretch: f64,
    shear: f64,
}

impl Limit {
    pub fn of(material: &FaceParam) -> Self {
        Self { stretch: material.strainlimit.into(), shear: material.shear_limit.into() }
    }

    /// The share of the limit `f` is at, 0 without one.
    fn share(&self, f: &Matrix3x2<f64>) -> f64 {
        if !(self.stretch > 0.0) {
            return 0.0;
        }
        if !(self.shear > 0.0) {
            return (largest(f) - 1.0) / self.stretch;
        }
        let (warp, weft) = (f.column(0), f.column(1));
        let (u, v) = (warp.norm(), weft.norm());
        let sheared = warp.dot(&weft).abs() / (u * v * self.shear);
        ((u.max(v) - 1.0) / self.stretch).max(sheared)
    }

    /// Whether `f` is inside `share` of the limit, as everything is without one.
    fn holds(&self, f: &Matrix3x2<f64>, share: f64) -> bool {
        self.share(f) <= share
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Face {
    face: u32,
    /// Where the three vertices are in `EaseRest::vertices`.
    slot: [u32; 3],
    /// `G`, as its two diagonal entries and the one off the diagonal.
    grown: [f64; 3],
    left: f64,
}

/// The triangles still easing. Saved with every checkpoint, so a resumed run
/// goes on from the same rest shapes.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct EaseRest {
    /// How many triangles started past their limit.
    started: u32,
    vertices: Vec<u32>,
    faces: Vec<Face>,
}

/// The deformation gradient of a triangle at `slot` against `inv_rest`.
fn gradient(position: &[f32], slot: [u32; 3], inv_rest: &Mat2x2f) -> Matrix3x2<f64> {
    let at = |s: u32| {
        let s = 3 * s as usize;
        Vector3::new(position[s], position[s + 1], position[s + 2]).cast::<f64>()
    };
    let origin = at(slot[0]);
    Matrix3x2::from_columns(&[at(slot[1]) - origin, at(slot[2]) - origin])
        * inv_rest.cast::<f64>()
}

/// The right singular vectors and the singular values, from `F^T F`.
fn stretches(f: &Matrix3x2<f64>) -> (Matrix2<f64>, [f64; 2]) {
    let eigen = (f.transpose() * f).symmetric_eigen();
    let s = |i: usize| eigen.eigenvalues[i].max(0.0).sqrt();
    (eigen.eigenvectors, [s(0), s(1)])
}

fn largest(f: &Matrix3x2<f64>) -> f64 {
    let (_, s) = stretches(f);
    s[0].max(s[1])
}

impl Face {
    /// The inverse of `I + left (G - I)`.
    fn shrink_back(&self, left: f64) -> Matrix2<f64> {
        let [a, d, b] = self.grown;
        let (a, d, b) = (1.0 + left * (a - 1.0), 1.0 + left * (d - 1.0), left * b);
        // Between the identity and a positive definite matrix, so one itself.
        Matrix2::new(d, -b, -b, a) / (a * d - b * b)
    }
}

impl EaseRest {
    /// The triangles of `faces` past their `limit` at `position`, or `None`.
    /// `inv_rest` holds the authored inverse rest matrices.
    pub fn new(
        faces: &[[u32; 3]],
        position: &[f32],
        inv_rest: &[Mat2x2f],
        limit: impl Fn(usize) -> Limit,
    ) -> Option<Self> {
        let mut found = Vec::new();
        for (i, (&vertices, inv)) in faces.iter().zip(inv_rest).enumerate() {
            let limit = limit(i);
            let f = gradient(position, vertices, inv);
            if limit.holds(&f, ARRIVE) {
                continue;
            }
            let (axes, s) = stretches(&f);
            let along = |grow: [f64; 2]| {
                axes * Matrix2::new(grow[0], 0.0, 0.0, grow[1]) * axes.transpose()
            };
            let enlarged = s.map(|s| (s / (1.0 + START * limit.stretch)).max(1.0));
            let relieved = f * along(enlarged.map(|g| 1.0 / g));
            let g = if limit.holds(&relieved, FOLLOW) {
                along(enlarged)
            } else {
                along(s.map(|s| s.max(THINNEST)))
            };
            found.push(Face {
                face: i as u32,
                slot: vertices,
                grown: [g[(0, 0)], g[(1, 1)], g[(0, 1)]],
                left: 1.0,
            });
        }
        if found.is_empty() {
            return None;
        }
        let mut vertices: Vec<u32> = found.iter().flat_map(|f| f.slot).collect();
        vertices.sort_unstable();
        vertices.dedup();
        for f in &mut found {
            f.slot = f.slot.map(|v| {
                vertices.binary_search(&v).expect("every vertex was listed") as u32
            });
        }
        Some(Self {
            started: found.len() as u32,
            vertices,
            faces: found,
        })
    }

    /// The vertices whose positions `advance` and `report` read, in order.
    pub fn vertices(&self) -> &[u32] {
        &self.vertices
    }

    /// Name the vertices as after a join.
    pub fn renumber(&mut self, join: &crate::join::Join) {
        self.vertices.iter_mut().for_each(|v| *v = join.new_of[*v as usize]);
    }

    /// The triangles still easing, by their numbers in the scene.
    pub fn faces(&self) -> impl Iterator<Item = usize> + '_ {
        self.faces.iter().map(|f| f.face as usize)
    }

    /// Its triangles with a vertex in `at`, or `None`.
    pub fn touching(mut self, at: &[bool]) -> Option<Self> {
        let vertices = &self.vertices;
        self.faces.retain(|f| f.slot.iter().any(|&s| at[vertices[s as usize] as usize]));
        self.started = self.faces.len() as u32;
        (!self.faces.is_empty()).then_some(self)
    }

    /// Both: of a triangle in each, `other`'s.
    pub fn with(self, other: EaseRest) -> EaseRest {
        let named = |ease: &EaseRest| -> Vec<([u32; 3], Face)> {
            ease.faces.iter().map(|f| (f.slot.map(|s| ease.vertices[s as usize]), f.clone())).collect()
        };
        let mut all: std::collections::BTreeMap<u32, ([u32; 3], Face)> =
            named(&self).into_iter().map(|f| (f.1.face, f)).collect();
        let mut fresh = 0;
        for f in named(&other) {
            fresh += u32::from(all.insert(f.1.face, f).is_none());
        }
        let mut vertices: Vec<u32> = all.values().flat_map(|(v, _)| *v).collect();
        vertices.sort_unstable();
        vertices.dedup();
        let faces = all.into_values().map(|(v, f)| Face {
            slot: v.map(|v| vertices.binary_search(&v).expect("every vertex was listed") as u32),
            ..f
        }).collect();
        EaseRest { started: self.started + fresh, vertices, faces }
    }

    pub fn done(&self) -> bool {
        self.faces.is_empty()
    }

    /// How many triangles have not reached their rest shape.
    pub fn waiting(&self) -> usize {
        self.faces.len()
    }

    /// Take back as much of the enlargement as the cloth at `position` allows,
    /// for a step that ends at `time`, and write the rest matrices of the
    /// triangles this holds into `inv_rest`.
    pub fn advance(
        &mut self,
        position: &[f32],
        time: f64,
        authored: &[Mat2x2f],
        limit: impl Fn(usize) -> Limit,
        inv_rest: &mut [Mat2x2f],
    ) {
        let least = (1.0 - time / SHORTEST).max(0.0);
        self.faces.retain_mut(|face| {
            let i = face.face as usize;
            let limit = limit(i);
            let f = gradient(position, face.slot, &authored[i]);
            let within = |left: f64, share: f64| {
                limit.holds(&(f * face.shrink_back(left)), share)
            };
            if least == 0.0 && within(0.0, ARRIVE) {
                inv_rest[i] = authored[i];
                return false;
            }
            if least < face.left {
                let now = limit.share(&(f * face.shrink_back(face.left)));
                let follow = (0.5 * (1.0 + now)).clamp(FOLLOW, PRESS);
                if within(least, follow) {
                    // Nothing is left only by arriving, above.
                    face.left = least.max(f64::MIN_POSITIVE);
                } else if now <= follow {
                    let (mut out, mut inside) = (least, face.left);
                    for _ in 0..30 {
                        let middle = 0.5 * (out + inside);
                        if within(middle, follow) {
                            inside = middle;
                        } else {
                            out = middle;
                        }
                    }
                    face.left = inside;
                }
            }
            inv_rest[i] = (authored[i].cast::<f64>() * face.shrink_back(face.left)).cast::<f32>();
            true
        });
    }

    /// What is left at `position`: how many triangles started past their
    /// limit, how many still wait, and the largest stretch over the authored
    /// rest shape among those, with the worst of them by their vertices.
    pub fn report(
        &self,
        position: &[f32],
        time: f64,
        frame: i32,
        authored: &[Mat2x2f],
    ) -> serde_json::Value {
        let mut waiting: Vec<(f64, &Face)> = self
            .faces
            .iter()
            .map(|f| (largest(&gradient(position, f.slot, &authored[f.face as usize])) - 1.0, f))
            .collect();
        waiting.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.face.cmp(&b.1.face)));
        let named: Vec<serde_json::Value> = waiting
            .iter()
            .take(NAMED)
            .map(|(stretch, f)| {
                let vertices = f.slot.map(|s| self.vertices[s as usize]);
                serde_json::json!({ "vertices": vertices, "stretch": stretch, "left": f.left })
            })
            .collect();
        serde_json::json!({
            "frame": frame,
            "time": time,
            "started": self.started,
            "waiting": self.faces.len(),
            "worst_stretch": waiting.first().map_or(0.0, |w| w.0),
            "worst": named,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_easings_are_one() {
        let ease = |face: u32, vertices: [u32; 3], left: f64| EaseRest {
            started: 1,
            vertices: vertices.to_vec(),
            faces: vec![Face { face, slot: [0, 1, 2], grown: [1.1, 1.1, 0.0], left }],
        };
        let both = ease(4, [2, 5, 7], 0.5).with(ease(1, [1, 2, 7], 1.0));
        assert_eq!(both.vertices(), [1, 2, 5, 7]);
        assert_eq!(both.faces().collect::<Vec<_>>(), [1, 4]);
        assert_eq!([both.faces[0].slot, both.faces[1].slot], [[0, 1, 3], [1, 2, 3]]);
        assert_eq!(both.started, 2);
        let again = both.with(ease(4, [2, 5, 7], 1.0));
        assert_eq!((again.started, again.waiting(), again.faces[1].left), (2, 2, 1.0));
        let at = |v: usize| (0..8).map(|i| i == v).collect::<Vec<_>>();
        assert_eq!(again.clone().touching(&at(5)).unwrap().faces().collect::<Vec<_>>(), [4]);
        assert!(again.touching(&at(3)).is_none());
    }

    const FACE: [[u32; 3]; 1] = [[0, 1, 2]];
    const LIMIT: f32 = 0.05;

    fn limit() -> Limit {
        Limit { stretch: LIMIT.into(), shear: 0.0 }
    }

    /// A right triangle of legs one, stretched by `x` and `y` along axes turned
    /// by `turn`, somewhere in space.
    fn placed(x: f32, y: f32, turn: f32) -> Vec<f32> {
        let (c, s) = (turn.cos(), turn.sin());
        let point = |u: f32, v: f32| {
            let (p, q) = (x * (c * u + s * v), y * (c * v - s * u));
            [0.6 * p + 2.0, q - 1.0, 0.8 * p]
        };
        [point(0.0, 0.0), point(1.0, 0.0), point(0.0, 1.0)].concat()
    }

    fn against(position: &[f32], inv_rest: &Mat2x2f) -> f64 {
        largest(&gradient(position, [0, 1, 2], inv_rest)) - 1.0
    }

    #[test]
    fn a_triangle_within_its_limit_or_without_one_is_left_alone() {
        let authored = [Mat2x2f::identity()];
        let start = placed(1.04, 0.7, 0.4);
        assert!(EaseRest::new(&FACE, &start, &authored, |_| limit()).is_none());
        assert!(EaseRest::new(&FACE, &placed(1.4, 1.2, 0.4), &authored, |_| Limit { stretch: 0.0, shear: 0.0 }).is_none());
    }

    #[test]
    fn the_start_is_inside_the_limit_and_grows_only_where_stretched() {
        let authored = [Mat2x2f::identity()];
        let start = placed(1.29, 0.9, 0.7);
        let mut ease = EaseRest::new(&FACE, &start, &authored, |_| limit()).unwrap();
        let mut rest = authored;
        ease.advance(&start, 0.0, &authored, |_| limit(), &mut rest);
        let (_, mut s) = stretches(&gradient(&start, [0, 1, 2], &rest[0]));
        s.sort_by(f64::total_cmp);
        assert!((s[0] - 0.9).abs() < 1e-5 && (s[1] - 1.025).abs() < 1e-5, "{s:?}");
    }

    #[test]
    fn the_rest_shape_follows_the_cloth_and_never_puts_it_past_the_limit() {
        let authored = [Mat2x2f::new(1.1, 0.2, 0.0, 0.9)];
        let shape = |x: f32| {
            // The cloth turns its axes as it draws in, so they are not the start's.
            placed(x, 0.95, 0.7 - x)
        };
        let start = shape(1.4);
        let mut ease = EaseRest::new(&FACE, &start, &authored, |_| limit()).unwrap();
        let mut rest = authored;
        let mut before = f64::INFINITY;
        for k in 0..200 {
            let now = shape(1.4 - 0.0035 * k as f32);
            ease.advance(&now, 0.01 * k as f64, &authored, |_| limit(), &mut rest);
            let Some(face) = ease.faces.first() else { break };
            assert!(face.left <= before, "step {k}: the rest shape grew");
            // The cloth moves on its own here, so only what the rest shape
            // changed this step is held to the bound.
            if face.left < before && before.is_finite() {
                assert!(against(&now, &rest[0]) <= PRESS * f64::from(LIMIT) + 1e-5, "step {k}");
            }
            before = face.left;
        }
        assert!(ease.done());
        assert_eq!(rest, authored, "an enlarged rest shape was left behind");
    }

    #[test]
    fn a_triangle_that_stays_is_brought_nearer_to_its_limit() {
        let authored = [Mat2x2f::identity()];
        let start = placed(1.2, 1.0, 0.0);
        let mut ease = EaseRest::new(&FACE, &start, &authored, |_| limit()).unwrap();
        let mut rest = authored;
        let mut share = |time: f64| {
            ease.advance(&start, time, &authored, |_| limit(), &mut rest);
            against(&start, &rest[0]) / f64::from(LIMIT)
        };
        share(0.0);
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3, "{a} is not {b}");
        near(share(1.0), FOLLOW);
        near(share(1.1), 0.95);
        for _ in 0..50 {
            near(share(1.2), PRESS);
        }
    }

    #[test]
    fn cloth_that_cannot_follow_waits_and_is_reported() {
        let authored = [Mat2x2f::identity()];
        let start = placed(1.2, 1.0, 0.0);
        let mut ease = EaseRest::new(&FACE, &start, &authored, |_| limit()).unwrap();
        let mut rest = authored;
        for k in 0..100 {
            ease.advance(&start, 0.1 * k as f64, &authored, |_| limit(), &mut rest);
        }
        assert!(!ease.done());
        assert!(against(&start, &rest[0]) < f64::from(LIMIT));
        let report = ease.report(&start, 9.9, 7, &authored);
        assert_eq!((&report["started"], &report["waiting"]), (&1.into(), &1.into()));
        assert!((report["worst_stretch"].as_f64().unwrap() - 0.2).abs() < 1e-6);
        assert_eq!(report["worst"][0]["vertices"], serde_json::json!([0, 1, 2]));
    }

    #[test]
    fn the_easing_takes_its_shortest_time_however_long_the_steps_are() {
        let authored = [Mat2x2f::identity()];
        let start = placed(1.2, 1.0, 0.0);
        let relaxed = placed(1.0, 1.0, 0.0);
        for steps in [4usize, 40] {
            let mut ease = EaseRest::new(&FACE, &start, &authored, |_| limit()).unwrap();
            let mut rest = authored;
            for k in 0..steps {
                let time = SHORTEST * k as f64 / steps as f64;
                ease.advance(&relaxed, time, &authored, |_| limit(), &mut rest);
                assert!((ease.faces[0].left - (1.0 - time / SHORTEST)).abs() < 1e-9);
            }
            ease.advance(&relaxed, SHORTEST, &authored, |_| limit(), &mut rest);
            assert!(ease.done());
        }
    }

    #[test]
    fn a_woven_triangle_starts_inside_its_shear_limit_and_comes_back() {
        let authored = [Mat2x2f::identity()];
        let limit = |_| Limit { stretch: LIMIT.into(), shear: 30f64.to_radians().sin() };
        // Warp and weft of length one, closed by `shear` degrees.
        let sheared = |shear: f32| {
            let (s, c) = shear.to_radians().sin_cos();
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, s, c, 0.0]
        };
        assert!(EaseRest::new(&FACE, &sheared(29.0), &authored, limit).is_none());
        // Stretched on the bias past what the strain limit alone would allow.
        assert!(largest(&gradient(&sheared(29.0), [0, 1, 2], &authored[0])) > 1.2);
        let start = sheared(50.0);
        let mut ease = EaseRest::new(&FACE, &start, &authored, limit).unwrap();
        let mut rest = authored;
        ease.advance(&start, 0.0, &authored, limit, &mut rest);
        let (_, s) = stretches(&gradient(&start, [0, 1, 2], &rest[0]));
        assert!(s.iter().all(|s| (s - 1.0).abs() < 1e-5), "{s:?}");
        for k in 0..60 {
            let now = sheared(50.0 - k as f32);
            let before = ease.faces.first().map(|f| f.left);
            ease.advance(&now, 0.01 * k as f64, &authored, limit, &mut rest);
            if ease.faces.first().map(|f| f.left) < before {
                assert!(limit(0).holds(&gradient(&now, [0, 1, 2], &rest[0]), ARRIVE + 1e-4), "{k}");
            }
        }
        assert!(ease.done());
        assert_eq!(rest, authored);
    }
}
