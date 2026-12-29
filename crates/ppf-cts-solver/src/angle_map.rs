// File: angle_map.rs
// Code: Claude Code
// License: Apache v2.0

//! Offsets on the rest angles of chosen hinges, constant or keyed over time.
//!
//! An offset adds to whatever rest angle the hinge has otherwise: its pose, its
//! reference shape, that reference animated, or a fold line. A positive offset
//! folds toward the side the face normals point to.
//!
//! A hinge whose offset never changes takes it once, when the scene is built,
//! so bend plasticity creeps from there. Every other hinge is written each step.

use crate::builder::{fold_hinges, hinge_rest_angle, wrap_angle};
use crate::data::{HingeParam, HingeProp};
use crate::mesh::Mesh;
use na::Matrix3xX;
use std::collections::HashMap;

/// The offsets as the scene states them, in radians.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AngleMap {
    pub edge: Vec<[u32; 2]>,
    /// Key times in seconds, strictly increasing.
    pub time: Vec<f64>,
    /// One value per edge, key by key.
    pub value: Vec<f32>,
}

/// The two keys around `t` and how far it is from the first to the second.
fn keys(time: &[f64], t: f64) -> (usize, usize, f32) {
    let hi = time.partition_point(|&k| k < t);
    if hi == 0 {
        return (0, 0, 0.0);
    }
    if hi == time.len() {
        return (hi - 1, hi - 1, 0.0);
    }
    (hi - 1, hi, ((t - time[hi - 1]) / (time[hi] - time[hi - 1])) as f32)
}

impl AngleMap {
    pub fn check(&self) {
        assert!(
            !self.time.is_empty() && self.time.windows(2).all(|w| w[0] < w[1]),
            "the key times of a rest angle map must strictly increase"
        );
        assert_eq!(self.value.len(), self.edge.len() * self.time.len(), "a rest angle map has a value per edge and key");
        assert!(
            self.time.iter().all(|t| t.is_finite()) && self.value.iter().all(|v| v.is_finite()),
            "a rest angle map holds a value that is not finite"
        );
    }

    fn at(&self, row: usize, k: (usize, usize, f32)) -> f32 {
        let value = |key: usize| self.value[key * self.edge.len() + row];
        let (a, b) = (value(k.0), value(k.1));
        a + k.2 * (b - a)
    }

    fn constant(&self, row: usize) -> bool {
        self.value.iter().skip(row).step_by(self.edge.len()).all(|&v| v == self.value[row])
    }

    /// Add the offsets that never change to the hinges' rest angles.
    pub fn apply_constant(&self, mesh: &Mesh, hinge: &mut [HingeProp]) {
        for (row, (h, side)) in fold_hinges(mesh, &self.edge).into_iter().enumerate() {
            if self.constant(row) {
                hinge[h].rest_angle = wrap_angle(hinge[h].rest_angle + side * self.value[row]);
            }
        }
    }
}

/// How far the rest angle of each listed hinge is from the `authored` one, in
/// degrees and signed as an offset is.
pub fn crept(folds: &[(usize, f32)], hinge: &[HingeProp], authored: &[f32]) -> Vec<f32> {
    folds
        .iter()
        .map(|&(h, side)| (side * wrap_angle(hinge[h].rest_angle - authored[h])).to_degrees())
        .collect()
}

/// The reference shape of the bending rest angle, keyed over time.
pub struct Reference<'a> {
    pub time: Vec<f64>,
    pub vertex: Vec<Matrix3xX<f32>>,
    /// Whether the reference covers a vertex.
    pub mask: &'a [bool],
}

/// The rest angles written every step: those that follow an animated reference
/// shape and those whose offset is keyed.
#[derive(Debug, Default)]
pub struct Stream {
    pub index: Vec<u32>,
    /// The angles the first hinges of `index` have at the reference's keys.
    time: Vec<f64>,
    angle: Vec<Vec<f32>>,
    /// The angles the others have without their offset.
    still: Vec<f32>,
    /// Where in `index` an offset goes, its row in the map and its sign.
    offset: Vec<(usize, usize, f32)>,
}

impl Stream {
    /// `hinge` holds the angles of the built scene, constant offsets included.
    pub fn new(
        mesh: &Mesh,
        hinge: &[HingeProp],
        param: &[HingeParam],
        folds: &[([u32; 2], f32)],
        reference: Option<Reference<'_>>,
        map: &AngleMap,
    ) -> Self {
        let mut out = Self::default();
        if let Some(reference) = reference {
            // A fold line rests at its own angle, not the reference's.
            let folded: std::collections::HashSet<[usize; 2]> =
                folds.iter().map(|&([a, b], _)| [a.min(b) as usize, a.max(b) as usize]).collect();
            let hinges: Vec<[usize; 4]> = mesh.mesh.hinge.column_iter().map(|h| [h[0], h[1], h[2], h[3]]).collect();
            out.index = (0..hinges.len())
                .filter(|&i| {
                    let [a, b, ..] = hinges[i];
                    reference.mask[a] && !folded.contains(&[a.min(b), a.max(b)])
                })
                .map(|i| i as u32)
                .collect();
            out.time = reference.time;
            out.angle = reference
                .vertex
                .iter()
                .map(|v| out.index.iter().map(|&i| hinge_rest_angle(hinges[i as usize], v)).collect())
                .collect();
        }
        let follows: HashMap<u32, usize> = out.index.iter().enumerate().map(|(slot, &h)| (h, slot)).collect();
        for (row, (h, side)) in fold_hinges(mesh, &map.edge).into_iter().enumerate() {
            if let Some(&slot) = follows.get(&(h as u32)) {
                out.offset.push((slot, row, side));
            } else if !map.constant(row) {
                out.offset.push((out.index.len(), row, side));
                out.index.push(h as u32);
                out.still.push(hinge[h].rest_angle);
            }
        }
        // Bend plasticity and recovery rewrite the same angle every step, so the two cannot
        // both own it. The frontend refuses the pair by name.
        for &i in &out.index {
            let material = &param[hinge[i as usize].param_index as usize];
            assert!(
                material.plasticity <= 0.0 && material.recovery <= 0.0,
                "hinge {i} takes an animated bending rest angle and also has bend plasticity or \
                 bend recovery; an object cannot have both"
            );
        }
        out
    }

    /// The angles of `index` at time `t`.
    pub fn at(&self, map: &AngleMap, t: f64) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.index.len());
        if !self.time.is_empty() {
            let (lo, hi, share) = keys(&self.time, t);
            // The short way round, so a fold may pass through half a turn.
            out.extend(
                self.angle[lo].iter().zip(&self.angle[hi]).map(|(&a, &b)| wrap_angle(a + share * wrap_angle(b - a))),
            );
        }
        out.extend(&self.still);
        if !self.offset.is_empty() {
            let k = keys(&map.time, t);
            for &(slot, row, side) in &self.offset {
                out[slot] = wrap_angle(out[slot] + side * map.at(row, k));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn near(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    fn follows(time: Vec<f64>, angle: Vec<Vec<f32>>) -> Stream {
        Stream { index: (0..angle[0].len() as u32).collect(), time, angle, ..Default::default() }
    }

    #[test]
    fn a_crept_angle_is_the_way_from_the_authored_one_signed_as_an_offset() {
        let rest = |a: f32| HingeProp { rest_angle: a.to_radians(), ..Default::default() };
        let hinge = [rest(30.0), rest(-170.0)];
        let authored = [10f32.to_radians(), 170f32.to_radians()];
        let got = crept(&[(1, 1.0), (0, -1.0)], &hinge, &authored);
        assert!((got[0] - 20.0).abs() < 1e-3 && (got[1] + 20.0).abs() < 1e-3, "{got:?}");
    }

    #[test]
    fn a_reference_is_linear_between_its_keys_and_held_outside() {
        let s = follows(vec![0.0, 2.0], vec![vec![0.0, 0.5], vec![1.0, -0.5]]);
        let map = AngleMap::default();
        for (t, want) in [(0.0, [0.0, 0.5]), (2.0, [1.0, -0.5]), (1.0, [0.5, 0.0]), (-3.0, [0.0, 0.5]), (9.0, [1.0, -0.5])] {
            assert!(near(&s.at(&map, t), &want), "at {t}");
        }
    }

    #[test]
    fn a_reference_crosses_half_a_turn_the_short_way() {
        let s = follows(vec![0.0, 1.0], vec![vec![PI - 0.1], vec![-PI + 0.1]]);
        let map = AngleMap::default();
        assert!((s.at(&map, 0.5)[0].abs() - PI).abs() < 1e-5);
        assert!((s.at(&map, 0.25)[0] - (PI - 0.05)).abs() < 1e-5);
    }

    #[test]
    fn an_offset_adds_to_a_moving_reference_and_to_a_still_angle() {
        let mut s = follows(vec![0.0, 1.0], vec![vec![0.0, 1.0], vec![1.0, 1.0]]);
        s.index.push(5);
        s.still = vec![0.25];
        s.offset = vec![(0, 1, -1.0), (2, 0, 1.0)];
        let map = AngleMap {
            edge: vec![[0, 1], [1, 2]],
            time: vec![1.0, 3.0],
            value: vec![0.0, 0.5, 2.0, 0.5],
        };
        map.check();
        assert!(!map.constant(0) && map.constant(1));
        assert!(near(&s.at(&map, 0.0), &[-0.5, 1.0, 0.25]));
        assert!(near(&s.at(&map, 2.0), &[0.5, 1.0, 1.25]));
        assert!(near(&s.at(&map, 9.0), &[0.5, 1.0, 2.25]));
    }
}
