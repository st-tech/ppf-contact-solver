// File: fluid_sim/walls.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The static colliders at rest in a sim. They block the air as cloth does and do
//! not give. One that moves is among the solver's own vertices, pinned, and meets
//! the air as those do.
//!
//! THEIR CELLS. A floor may be as wide as the whole domain, so it does not ask for
//! the finest cells: only for some `FINEST` levels up or coarser, as its area
//! allows. Where cloth, an emitter or the flow asks for finer cells, the collider is
//! cut on those.

use std::collections::HashMap;

use ppf_cts_compute::{AllocLabel, Buffer, Device, EncoderExt, Fault};

use super::super::kernels::*;
use super::super::scan::ScanScratch;
use super::surface::Frame;

/// The finest level a collider at rest asks for by itself.
const FINEST: u32 = 2;
/// The share of the sim's blocks they may ask for before they take coarser ones.
const SHARE: f32 = 0.125;
/// The longest edge, in finest cells: beyond some hundreds a crossing's place is
/// no longer good to a thousandth of a cell in single precision.
const LONGEST: f32 = 64.0;

/// A triangle mesh in the solver's units.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mesh<'a> {
    pub points: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
}

fn away(p: [f32; 3], low: [f32; 3], high: [f32; 3]) -> f32 {
    (0..3)
        .map(|k| (low[k] - p[k]).max(p[k] - high[k]).max(0.0).powi(2))
        .sum::<f32>()
        .sqrt()
}

fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

/// The mesh with its long edges halved until each is under `longest`, or under its
/// distance from the domain where it is outside of it. An edge is halved for both
/// its triangles or for neither, so the mesh stays closed where it was.
pub fn split(
    mesh: Mesh, low: [f32; 3], high: [f32; 3], longest: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut number = HashMap::new();
    let mut points = Vec::new();
    let mut open: Vec<[u32; 3]> = mesh
        .triangles
        .iter()
        .map(|t| {
            t.map(|v| {
                *number.entry(v).or_insert_with(|| {
                    points.push(mesh.points[v as usize]);
                    points.len() as u32 - 1
                })
            })
        })
        .collect();
    let mut middles: HashMap<(u32, u32), u32> = HashMap::new();
    let mut done = Vec::with_capacity(open.len());
    while let Some(t) = open.pop() {
        let mut half = [None; 3];
        for (k, half) in half.iter_mut().enumerate() {
            let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
            let (p, q) = (points[a as usize], points[b as usize]);
            let middle = [0, 1, 2].map(|c| 0.5 * (p[c] + q[c]));
            if apart(p, q) > longest.max(away(middle, low, high)) {
                *half = Some(*middles.entry((a, b)).or_insert_with(|| {
                    points.push(middle);
                    points.len() as u32 - 1
                }));
            }
        }
        let [a, b, c] = t;
        match half {
            [None, None, None] => done.push(t),
            [Some(x), Some(y), Some(z)] => {
                open.extend([[a, x, z], [x, b, y], [z, y, c], [x, y, z]]);
            }
            // Turned so that the first edge is halved, and the third is not.
            _ => {
                let turn = (0..3)
                    .find(|&k| half[k].is_some() && half[(k + 2) % 3].is_none())
                    .expect("one or two edges are halved");
                let [a, b, c] = [0, 1, 2].map(|k| t[(turn + k) % 3]);
                let x = half[turn].expect("just found");
                match half[(turn + 1) % 3] {
                    None => open.extend([[a, x, c], [x, b, c]]),
                    Some(y) => open.extend([[x, b, y], [a, x, y], [a, y, c]]),
                }
            }
        }
    }
    (points, done)
}

/// The blocks the colliders at rest ask of every tree, which never change.
#[derive(Debug, Default)]
pub struct Walls {
    pub count: u32,
    level: u32,
    keys: Vec<u32>,
    request: Buffer<u32>,
}

impl Walls {
    /// Split a sim's colliders for `frame`'s domain and find the blocks they ask.
    /// Returns their points and triangles.
    ///
    /// # Safety
    /// The device must be the sim's own.
    pub unsafe fn install<D: Device>(
        &mut self, device: &mut D, mesh: Mesh, frame: Frame, top: u32, max_leaves: u32,
    ) -> Result<(Vec<[f32; 3]>, Vec<[u32; 3]>), Fault> {
        const REGION: &str = "fluid.walls";
        let label = AllocLabel("fluid.walls");
        self.count = 0;
        self.request.size(device, 2, label)?;
        let side = 8.0 * frame.cell * (1u32 << top) as f32;
        let low = frame.origin;
        let high = low.map(|v| v + side);
        let (points, triangles) = split(mesh, low, high, LONGEST * frame.cell);
        if triangles.is_empty() {
            return Ok((points, triangles));
        }
        // The area in the domain, each side of which is covered by blocks.
        let area: f32 = triangles
            .iter()
            .map(|t| t.map(|v| points[v as usize]))
            .filter(|t| {
                let middle = [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0);
                away(middle, low, high) == 0.0
            })
            .map(|[a, b, c]| {
                let (p, q) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
                let n = [0, 1, 2].map(|k| p[(k + 1) % 3] * q[(k + 2) % 3] - p[(k + 2) % 3] * q[(k + 1) % 3]);
                0.5 * apart(n, [0.0; 3])
            })
            .sum();
        let blocks = |level: u32| 2.0 * area / (8.0 * frame.cell * (1u32 << level) as f32).powi(2);
        let mut level = FINEST.min(top);
        while level < top && blocks(level) > SHARE * max_leaves as f32 {
            level += 1;
        }

        let count = triangles.len() as u32;
        let (mut triangle, mut pose) = (Buffer::<u32>::default(), Buffer::<f32>::default());
        let mut asks = Buffer::<u32>::default();
        triangle.size(device, 3 * triangles.len(), label)?;
        triangle.write(device, 0, triangles.as_flattened())?;
        pose.size(device, 3 * points.len(), label)?;
        pose.write(device, 0, points.as_flattened())?;
        asks.size(device, triangles.len() + 1, label)?;
        let [origin_x, origin_y, origin_z] = frame.origin;
        // One cell of that level around.
        let margin = (1u32 << level) as f32;
        launch!(device, REGION, count, FluidWideAskCountArgs {
            triangle: triangle.handle(), pose: pose.handle(), asks: asks.handle(),
            origin_x, origin_y, origin_z, cell: frame.cell, margin, top, scale: level,
        });
        ScanScratch::default().exclusive(device, REGION, asks.handle(), count)?;
        let asked = asks.read_one(device, count as usize)? as usize;
        self.request.size(device, 2 * asked + 2, label)?;
        launch!(device, REGION, count, FluidWideAskFillArgs {
            triangle: triangle.handle(), pose: pose.handle(), asks: asks.handle(),
            request: self.request.handle(), first: 0, origin_x, origin_y, origin_z,
            cell: frame.cell, margin, top, scale: level,
        });
        // Many triangles ask for one block.
        let mut words = vec![0u32; 2 * asked];
        self.request.read(device, 0, &mut words)?;
        let mut keys: Vec<u32> = words.iter().skip(1).step_by(2).copied().collect();
        keys.sort_unstable();
        keys.dedup();
        let words: Vec<u32> = keys.iter().flat_map(|&key| [level, key]).collect();
        self.request.write(device, 0, &words)?;
        self.count = keys.len() as u32;
        (self.level, self.keys) = (level, keys);
        for buffer in [&mut triangle, &mut asks] {
            buffer.free(device)?;
        }
        pose.free(device)?;
        Ok((points, triangles))
    }

    /// Copy the requests to slot `first` of a tree's, whose surfaces take cells of
    /// level `scale`. No collider has smaller ones.
    pub fn ask(
        &self, device: &mut impl Device, request: &mut Buffer<u32>, first: u32, scale: u32,
    ) -> Result<(), Fault> {
        if self.count == 0 {
            return Ok(());
        }
        if scale > self.level {
            let up = 3 * (scale - self.level);
            let words: Vec<u32> = self.keys.iter().flat_map(|&key| [scale, key >> up]).collect();
            return request.write(device, 2 * first as usize, &words);
        }
        let word = std::mem::size_of::<u32>();
        device.copy(
            request.handle(), 2 * first as usize * word, self.request.handle(), 0,
            2 * self.count as usize * word,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every edge of a split closed mesh is still walked once each way, the area is
    /// what it was, and edges are short in the domain.
    #[test]
    fn a_split_mesh_stays_closed() {
        let points: Vec<[f32; 3]> = (0..8u32)
            .map(|c| [c & 1, c >> 1 & 1, c >> 2].map(|b| if b == 0 { -300.0 } else { 700.0 }))
            .collect();
        let triangles: Vec<[u32; 3]> = [
            [0u32, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6],
        ]
        .iter()
        .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
        .collect();
        let mesh = Mesh { points: &points, triangles: &triangles };
        let (p, t) = split(mesh, [-320.0; 3], [-200.0; 3], 16.0);
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for f in &t {
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        assert!(edges.values().all(|&n| n == 0), "the split opened the mesh");
        for &(a, b) in edges.keys() {
            let (a, b) = (p[a as usize], p[b as usize]);
            let middle = [0, 1, 2].map(|c| 0.5 * (a[c] + b[c]));
            assert!(apart(a, b) <= 16.0f32.max(away(middle, [-320.0; 3], [-200.0; 3])));
        }
        println!("  measured split: {} triangles of 12", t.len());
        assert!(t.len() < 20_000);
    }
}
