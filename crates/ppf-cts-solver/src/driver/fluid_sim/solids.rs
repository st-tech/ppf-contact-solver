// File: fluid_sim/solids.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The cells inside solid objects, which hold no air. `fluid_solid.kernel.cpp` says
//! how they are found. The pressure solve leaves them out by keeping zero in them:
//! its operator and its preconditioner, both cleared there on the way in and out,
//! stay symmetric.

use std::collections::{HashMap, HashSet};

use ppf_cts_compute::{encode_zero, AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::blocks::Blocks;
use super::surface::Surface;
use super::CELLS;

/// Which sides of each of `triangles` a tetrahedron is on: bit 0 for the side behind
/// it, bit 1 for the one its normal points to. A shell's triangle has neither.
/// `rest` holds the vertices.
pub fn material_sides(
    triangles: &[[u32; 3]], tets: impl IntoIterator<Item = [u32; 4]>, rest: &[[f32; 3]],
) -> Vec<u32> {
    let sorted = |mut t: [u32; 3]| {
        t.sort_unstable();
        t
    };
    let mut number: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    for (at, t) in triangles.iter().enumerate() {
        number.entry(sorted(*t)).or_default().push(at);
    }
    let mut out = vec![0u32; triangles.len()];
    for tet in tets {
        for apex in 0..4 {
            let face = [1, 2, 3].map(|k| tet[(apex + k) % 4]);
            for &at in number.get(&sorted(face)).into_iter().flatten() {
                let [a, b, c] = triangles[at].map(|v| rest[v as usize].map(f64::from));
                let p = rest[tet[apex] as usize].map(f64::from);
                let [u, v, w] = [b, c, p].map(|q| [0, 1, 2].map(|k| q[k] - a[k]));
                let up: f64 = (0..3)
                    .map(|k| {
                        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                        (u[i] * v[j] - u[j] * v[i]) * w[k]
                    })
                    .sum();
                out[at] |= if up > 0.0 { 2 } else { 1 };
            }
        }
    }
    out
}

/// A body the solver moves as one, by the vertices it has in the scene. Its closed
/// surface is all there is of it, and its mass is that of what the surface encloses.
#[derive(Clone, Debug, Default)]
pub struct Rigid {
    pub vertices: Vec<u32>,
    /// The sum of its vertices' masses over its own mass.
    pub scale: f32,
}

impl Rigid {
    /// The body with these `vertices`, and which side of each of `triangles` its
    /// material is on, 0 for those that are not its own. The scene has checked that
    /// the surface is closed and wound one way, cavities against the rest.
    pub fn new(vertices: &[u32], triangles: &[[u32; 3]], rest: &[[f32; 3]]) -> (Self, Vec<u32>) {
        let own: HashSet<u32> = vertices.iter().copied().collect();
        let at = |v: u32| rest[v as usize].map(f64::from);
        let count = vertices.len() as f64;
        let mut middle = [0.0f64; 3];
        for &v in vertices {
            middle = [0, 1, 2].map(|k| middle[k] + at(v)[k] / count);
        }
        let square = |p: [f64; 3]| p.iter().map(|x| x * x).sum::<f64>();
        let off = |v: u32| [0, 1, 2].map(|k| at(v)[k] - middle[k]);
        // The volume, and the integral of the squared distance to the middle, over
        // the tetrahedra from there to the triangles.
        let (mut volume, mut spread) = (0.0f64, 0.0f64);
        let mine: Vec<bool> = triangles.iter().map(|t| t.iter().all(|v| own.contains(v))).collect();
        for t in triangles.iter().zip(&mine).filter(|(_, &mine)| mine).map(|(t, _)| t) {
            let [a, b, c] = t.map(off);
            let part = (0..3)
                .map(|k| {
                    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                    a[k] * (b[i] * c[j] - b[j] * c[i])
                })
                .sum::<f64>()
                / 6.0;
            volume += part;
            let sum = [0, 1, 2].map(|k| a[k] + b[k] + c[k]);
            spread += part / 20.0 * (square(sum) + square(a) + square(b) + square(c));
        }
        let vertex: f64 = vertices.iter().map(|&v| square(off(v))).sum();
        let side = if volume > 0.0 { 1 } else { 2 };
        // The solver's vertex masses make the trace of the inertia the solid's.
        let scale = (spread / volume) / (vertex / count);
        let sides = mine.iter().map(|&mine| if mine { side } else { 0 }).collect();
        (Rigid { vertices: vertices.to_vec(), scale: scale as f32 }, sides)
    }
}

/// Vertices of a body that one thread sums.
const RUN: usize = 64;

#[derive(Debug, Default)]
pub struct Rigids {
    bodies: u32,
    runs: u32,
    run_start: Buffer<u32>,
    member: Buffer<u32>,
    part: Buffer<f32>,
    body_start: Buffer<u32>,
    share: Buffer<f32>,
    more: Buffer<f32>,
    /// Over the surface's vertices.
    body: Buffer<u32>,
}

impl Rigids {
    /// Take the bodies. `source` has the scene's vertex for each of the surface's.
    pub fn install(
        &mut self, device: &mut impl Device, bodies: &[Rigid], source: &[u32],
    ) -> Result<(), Fault> {
        let label = AllocLabel("fluid.rigid");
        self.bodies = bodies.len() as u32;
        self.runs = 0;
        if bodies.is_empty() {
            return Ok(());
        }
        let slot: HashMap<u32, u32> =
            source.iter().enumerate().map(|(at, &v)| (v, at as u32)).collect();
        let (mut run_start, mut member, mut body_start) = (vec![0u32], Vec::new(), vec![0u32]);
        let (mut share, mut body) = (Vec::new(), vec![u32::MAX; source.len()]);
        for (at, one) in bodies.iter().enumerate() {
            // A vertex no triangle uses is not on the surface and takes no push.
            let slots: Vec<u32> =
                one.vertices.iter().filter_map(|v| slot.get(v).copied()).collect();
            for run in slots.chunks(RUN) {
                member.extend_from_slice(run);
                run_start.push(member.len() as u32);
            }
            for &s in &slots {
                body[s as usize] = at as u32;
            }
            body_start.push(run_start.len() as u32 - 1);
            share.push((one.scale - 1.0) / slots.len().max(1) as f32);
        }
        self.runs = run_start.len() as u32 - 1;
        for (buffer, words) in [
            (&mut self.run_start, &run_start), (&mut self.member, &member),
            (&mut self.body_start, &body_start), (&mut self.body, &body),
        ] {
            buffer.size(device, words.len().max(1), label)?;
            buffer.write(device, 0, words)?;
        }
        self.share.size(device, share.len(), label)?;
        self.share.write(device, 0, &share)?;
        self.part.size(device, 3 * self.runs.max(1) as usize, label)?;
        self.more.size(device, 3 * bodies.len(), label)
    }

    /// Make `change`, the push over the vertices' own masses, what the bodies' whole
    /// masses take.
    pub unsafe fn encode_whole(
        &self, e: &mut dyn Encoder, change: Handle, vertices: u32,
    ) -> Result<(), Fault> {
        if self.runs == 0 {
            return Ok(());
        }
        encode!(e, self.runs, FluidRigidRunArgs {
            run_start: self.run_start.handle(), member: self.member.handle(), change,
            part: self.part.handle(),
        });
        encode!(e, self.bodies, FluidRigidBodyArgs {
            body_start: self.body_start.handle(), part: self.part.handle(),
            share: self.share.handle(), more: self.more.handle(),
        });
        encode!(e, vertices, FluidRigidVertexArgs {
            body: self.body.handle(), more: self.more.handle(), change,
        });
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct Solids {
    /// Whether the scene has any, and whether the last cut did.
    any: bool,
    found: bool,
    material: Buffer<u32>,
    vote: Buffer<u32>,
    /// Over the cells, 1 where one is inside a solid.
    full: Buffer<u32>,
}

impl Solids {
    /// Take [`material_sides`] of the surface's first triangles. The rest have none.
    pub fn install(
        &mut self, device: &mut impl Device, sides: &[u32], triangles: usize,
    ) -> Result<(), Fault> {
        self.any = sides.iter().any(|&s| s != 0);
        self.found = false;
        if !self.any {
            return Ok(());
        }
        let mut all = sides.to_vec();
        all.resize(triangles, 0);
        self.material.size(device, triangles, AllocLabel("fluid.solid"))?;
        self.material.write(device, 0, &all)
    }

    /// Before a cut that may block no face.
    pub fn forget(&mut self) {
        self.found = false;
    }

    /// Find the full cells of the regions `root` tells, and count those regions as
    /// `outside`.
    ///
    /// # Safety
    /// `surface` must be cut on `blocks`, and the handles hold a value a cell.
    pub unsafe fn find<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface, root: Handle,
        outside: Handle,
    ) -> Result<(), Fault> {
        if !self.any {
            return Ok(());
        }
        let label = AllocLabel("fluid.solid");
        let cells = CELLS * blocks.leaves;
        self.vote.size(device, cells as usize, label)?;
        self.full.size(device, cells as usize, label)?;
        self.found = true;
        device.run("fluid.solid", |e| {
            encode_zero(e, self.vote.handle(), 4 * cells as usize)?;
            encode!(e, surface.faces, FluidSolidVoteArgs {
                coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), face_record: surface.face_record.handle(),
                run: surface.run.handle(), hit_triangle: surface.hit_triangle.handle(),
                hit_place: surface.hit_place.handle(), triangle: surface.triangle.handle(),
                pose: surface.pose.handle(), material: self.material.handle(), root,
                vote: self.vote.handle(),
            });
            encode!(e, cells, FluidSolidCellArgs {
                root, vote: self.vote.handle(), full: self.full.handle(), outside,
            });
            Ok(())
        })?;
        Ok(())
    }

    /// Which cells are full, where the scene has a solid.
    pub fn cells(&self) -> Option<Handle> {
        self.found.then(|| self.full.handle())
    }

    /// Put zero in the full cells, in each of `channels` that lie `stride` apart.
    pub unsafe fn encode_clear(
        &self, e: &mut dyn Encoder, blocks: &Blocks, value: Handle, stride: u32, channels: u32,
    ) -> Result<(), Fault> {
        if self.found {
            encode!(e, CELLS * blocks.leaves, FluidSolidClearArgs {
                full: self.full.handle(), value, stride, channels,
            });
        }
        Ok(())
    }

    /// The full cells of the last cut, if it found any.
    pub fn full_handle(&self) -> Option<Handle> {
        self.found.then(|| self.full.handle())
    }

    /// Which cells are full, none where the scene has no solid.
    #[cfg(test)]
    pub fn full(&self, device: &mut impl Device, cells: usize) -> Vec<bool> {
        let mut out = vec![0u32; cells];
        if self.found {
            self.full.read(device, 0, &mut out).unwrap();
        }
        out.iter().map(|&f| f != 0).collect()
    }
}
