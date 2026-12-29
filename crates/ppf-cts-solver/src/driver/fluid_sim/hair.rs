// File: fluid_sim/hair.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The solver's rods in the air, coupled both ways by drag. All of it on the
//! device, from the solver's own buffers. `fluid_hair.kernel.cpp` says how.

use ppf_cts_compute::{encode_zero, AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::super::scan::ScanScratch;
use super::air::{Coupling, Settings};
use super::blocks::Blocks;
use super::solids::Solids;
use super::surface::{Frame, Surface};
use super::CELLS;

/// Air's viscosity at room temperature, in pascal seconds.
const VISCOSITY: f32 = 1.81e-5;
/// What hair, wool and most fibers weigh, in kilograms a cubic meter.
const FIBER_DENSITY: f64 = 1300.0;
/// Strands that cover more than this of a block's side ask for smaller cells: about
/// the part of the wind's push that they take away there.
const COVERED: f32 = 0.02;
/// Finest cells around a point that count as reached by it, for the next tree.
const REACH: f32 = 4.0;

/// One segment of a rod.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub ends: [u32; 2],
    /// At rest.
    pub length: f32,
    /// The diameter of one strand, and how many of them the segment stands for.
    pub thick: f32,
    pub strands: f32,
}

/// How many strands of diameter `thick` a rod of mass `line` a meter stands for.
/// One where it is lighter than a strand.
pub fn strands_of(line: f64, thick: f64) -> f64 {
    let one = FIBER_DENSITY * std::f64::consts::FRAC_PI_4 * thick * thick;
    (line / one).max(1.0)
}

#[derive(Debug, Default)]
pub struct Hair {
    samples: u32,
    vertices: u32,
    /// The cells of the leaves that keep the strands' numbers.
    slots: u32,
    /// The first row of `cut_face` past those of the cells a sheet cuts.
    rows: u32,
    /// The solver's vertex for each of the hair's.
    source: Buffer<u32>,
    segment: Buffer<u32>,
    thick: Buffer<f32>,
    strands: Buffer<f32>,
    /// Over the points: the segment, how far along it, and the length each has.
    owner: Buffer<u32>,
    along: Buffer<f32>,
    length: Buffer<f32>,
    /// Each vertex's points, twice their number plus the end the vertex is.
    point_offset: Buffer<u32>,
    point: Buffer<u32>,
    pose: Buffer<f32>,
    past: Buffer<f32>,
    /// The velocity expected at the step's end, before the air's push.
    moving: Buffer<f32>,
    give: Buffer<f32>,
    last_velocity: Buffer<f32>,
    drift: Buffer<f32>,
    corner: Buffer<u32>,
    weight: Buffer<f32>,
    pull: Buffer<f32>,
    lag: Buffer<f32>,
    push: Buffer<f32>,
    hold: Buffer<f32>,
    mark: Buffer<u32>,
    place: Buffer<u32>,
    home: Buffer<u32>,
    sum: Buffer<u32>,
    filled: Buffer<f32>,
    load: Buffer<f32>,
    cover: Buffer<u32>,
    inner: Buffer<u32>,
    spare: Buffer<u32>,
    /// The air's velocity with the drag on it.
    slow: Buffer<f32>,
    scan: ScanScratch,
    /// Finest cells around every strand, for a test of one that would get none.
    #[cfg(test)]
    pub(super) finest: bool,
}

const LABEL: AllocLabel = AllocLabel("fluid.hair");
const REGION: &str = "fluid.hair";

impl Hair {
    /// Take the segments, by the solver's vertices.
    pub fn install(
        &mut self,
        device: &mut impl Device,
        segments: &[Segment],
        cell: f32,
    ) -> Result<(), Fault> {
        let mut number = std::collections::HashMap::new();
        let (mut source, mut ends) = (Vec::new(), Vec::new());
        let (mut owner, mut along, mut length) = (Vec::new(), Vec::new(), Vec::new());
        for (at, segment) in segments.iter().enumerate() {
            for v in segment.ends {
                ends.push(*number.entry(v).or_insert_with(|| {
                    source.push(v);
                    source.len() as u32 - 1
                }));
            }
            // A point a finest cell of length, or the air between two would miss
            // the strand.
            let points = (segment.length / cell).ceil().max(1.0) as u32;
            for point in 0..points {
                owner.push(at as u32);
                along.push((point as f32 + 0.5) / points as f32);
                length.push(segment.length / points as f32);
            }
        }
        let mut offset = vec![0u32; source.len() + 1];
        for &at in &owner {
            for end in 0..2 {
                offset[ends[2 * at as usize + end] as usize + 1] += 1;
            }
        }
        for v in 0..source.len() {
            offset[v + 1] += offset[v];
        }
        let mut next = offset.clone();
        let mut point = vec![0u32; 2 * owner.len()];
        for (sample, &at) in owner.iter().enumerate() {
            for end in 0..2 {
                let v = ends[2 * at as usize + end] as usize;
                point[next[v] as usize] = 2 * sample as u32 + end as u32;
                next[v] += 1;
            }
        }
        self.samples = owner.len() as u32;
        self.vertices = source.len() as u32;
        let words = |device: &mut _, buffer: &mut Buffer<u32>, data: &[u32]| {
            buffer.size(device, data.len().max(1), LABEL)?;
            buffer.write(device, 0, data)
        };
        let floats = |device: &mut _, buffer: &mut Buffer<f32>, data: &[f32]| {
            buffer.size(device, data.len().max(1), LABEL)?;
            buffer.write(device, 0, data)
        };
        words(device, &mut self.source, &source)?;
        words(device, &mut self.segment, &ends)?;
        words(device, &mut self.owner, &owner)?;
        words(device, &mut self.point_offset, &offset)?;
        words(device, &mut self.point, &point)?;
        floats(device, &mut self.along, &along)?;
        floats(device, &mut self.length, &length)?;
        let of = |f: fn(&Segment) -> f32| segments.iter().map(f).collect::<Vec<_>>();
        floats(device, &mut self.thick, &of(|s| s.thick))?;
        floats(device, &mut self.strands, &of(|s| s.strands))?;
        for buffer in [
            &mut self.pose, &mut self.past, &mut self.moving, &mut self.last_velocity,
            &mut self.drift, &mut self.hold,
        ] {
            buffer.size(device, (3 * source.len()).max(1), LABEL)?;
        }
        self.give.size(device, source.len().max(1), LABEL)?;
        self.corner.size(device, (8 * owner.len()).max(1), LABEL)?;
        self.weight.size(device, (8 * owner.len()).max(1), LABEL)?;
        for buffer in [&mut self.pull, &mut self.lag, &mut self.push] {
            buffer.size(device, (3 * owner.len()).max(1), LABEL)?;
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.samples == 0
    }

    /// Take the strands where they are, and the velocity the solver's other forces
    /// are about to give them.
    ///
    /// # Safety
    /// As [`super::air::Air::step`].
    pub unsafe fn follow<D: Device>(
        &mut self, device: &mut D, coupling: Coupling, kept: Handle, first: bool,
    ) -> Result<(), Fault> {
        let [gravity_x, gravity_y, gravity_z] = coupling.gravity;
        launch!(device, REGION, self.vertices, FluidSurfaceVertexArgs {
            source: self.source.handle(), current: coupling.current,
            previous: coupling.previous, prop: coupling.prop, fix: coupling.fix,
            acceleration: kept, pose: self.pose.handle(), past: self.past.handle(),
            velocity: self.moving.handle(), give: self.give.handle(),
            last_velocity: self.last_velocity.handle(), drift: self.drift.handle(),
            previous_dt: coupling.previous_dt, dt: coupling.dt, gravity_x, gravity_y,
            gravity_z, first: first as u32,
        });
        Ok(())
    }

    /// The strands move the air and feel nothing of it, like held ones.
    ///
    /// # Safety
    /// After [`Self::follow`].
    pub unsafe fn hold_all(&mut self, device: &mut impl Device) -> Result<(), Fault> {
        device.fill_zero(self.give.handle(), 4 * self.give.len())
    }

    /// Raise the leaves' `loss` where the strands ask for smaller cells, `bar` being
    /// the loss that splits a leaf: a tuft gets the finest, and a strand alone cells
    /// eight times as large.
    ///
    /// # Safety
    /// `loss` must hold a value a leaf of `blocks`, and `mean` three.
    pub unsafe fn ask<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, frame: Frame, loss: Handle,
        mean: Handle, bar: f32,
    ) -> Result<(), Fault> {
        if self.is_empty() || blocks.leaves == 0 {
            return Ok(());
        }
        #[allow(unused_mut)]
        let mut part = COVERED;
        #[cfg(test)]
        if self.finest {
            part = 1.0e-9;
        }
        let [origin_x, origin_y, origin_z] = frame.origin;
        let leaves = blocks.leaves as usize;
        self.cover.size(device, 2 * leaves, LABEL)?;
        self.inner.size(device, 2 * CELLS as usize * leaves, LABEL)?;
        device.run(REGION, |e| {
            encode_zero(e, self.cover.handle(), 8 * leaves)?;
            encode_zero(e, self.inner.handle(), 8 * CELLS as usize * leaves)?;
            encode!(e, self.samples, FluidHairCoverArgs {
                segment: self.segment.handle(), owner: self.owner.handle(),
                along: self.along.handle(), length: self.length.handle(),
                thick: self.thick.handle(), strands: self.strands.handle(),
                pose: self.pose.handle(), child: blocks.child.handle(),
                cover: self.cover.handle(), inner: self.inner.handle(), root: blocks.root(), leaves: blocks.leaves,
                top: blocks.top, origin_x, origin_y, origin_z, size: frame.cell, reach: REACH,
            });
            encode!(e, blocks.leaves, FluidHairScoreArgs {
                cover: self.cover.handle(), inner: self.inner.handle(),
                level: blocks.level.handle(), loss, mean, part, bar,
            });
            Ok(())
        })?;
        Ok(())
    }

    /// Find what the strands do to the cells over a step of `dt`, and mark the
    /// cells and their open faces with it on `surface`.
    ///
    /// # Safety
    /// `surface` must have been cut on `blocks`, and `velocity` must hold the air's,
    /// `stride` apart.
    pub unsafe fn load<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &mut Surface,
        solids: &Solids,
        frame: Frame,
        settings: Settings,
        velocity: Handle,
        stride: u32,
        dt: f32,
    ) -> Result<(), Fault> {
        self.slots = 0;
        if self.is_empty() {
            return Ok(());
        }
        let leaves = blocks.leaves;
        let [origin_x, origin_y, origin_z] = frame.origin;
        let size = frame.cell;
        self.mark.size(device, leaves as usize, LABEL)?;
        self.place.size(device, leaves as usize + 1, LABEL)?;
        self.scan.size(device, leaves)?;
        device.run(REGION, |e| {
            encode_zero(e, self.mark.handle(), 4 * leaves as usize)?;
            encode!(e, self.samples, FluidHairPlaceArgs {
                segment: self.segment.handle(), owner: self.owner.handle(),
                along: self.along.handle(), pose: self.pose.handle(),
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                child: blocks.child.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), word: surface.word.handle(),
                cut: surface.cut.handle(), cut_face: surface.cut_face.handle(),
                face_record: surface.face_record.handle(), run: surface.run.handle(),
                hit_triangle: surface.hit_triangle.handle(),
                hit_place: surface.hit_place.handle(), triangle: surface.triangle.handle(),
                sheet_pose: surface.pose.handle(), near_sheet: surface.near_sheet.handle(),
                corner: self.corner.handle(), weight: self.weight.handle(),
                mark: self.mark.handle(), root: blocks.root(), leaves, top: blocks.top,
                origin_x, origin_y, origin_z, size,
            });
            if let Some(full) = solids.full_handle() {
                encode!(e, self.samples, FluidHairLeaveArgs {
                    full, corner: self.corner.handle(), weight: self.weight.handle(),
                });
            }
            encode!(e, leaves, FluidHairLeafArgs {
                mark: self.mark.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), place: self.place.handle(),
            });
            self.scan.encode_exclusive(e, self.place.handle(), leaves)
        })?;
        let homes = self.place.read_one(device, leaves as usize)?;
        self.slots = CELLS * homes;
        let slots = self.slots as usize;
        self.home.size(device, homes as usize + 1, LABEL)?;
        self.sum.size(device, 12 * slots + 1, LABEL)?;
        self.filled.size(device, slots + 1, LABEL)?;
        self.load.size(device, 6 * slots + 1, LABEL)?;
        self.rows = 5 * (surface.faces + 1);
        surface.more_rows(device, self.rows as usize + slots, &mut self.spare)?;
        let [wind_x, wind_y, wind_z] = settings.wind;
        let mass = settings.density * size.powi(3);
        device.run(REGION, |e| {
            encode!(e, leaves, FluidHairHomeArgs {
                place: self.place.handle(), home: self.home.handle(),
            });
            encode_zero(e, self.sum.handle(), 8 * slots)?;
            encode!(e, self.samples, FluidHairFillArgs {
                owner: self.owner.handle(), length: self.length.handle(),
                thick: self.thick.handle(), strands: self.strands.handle(),
                corner: self.corner.handle(), weight: self.weight.handle(),
                level: blocks.level.handle(), place: self.place.handle(),
                sum: self.sum.handle(), size,
            });
            encode!(e, self.slots, FluidHairValueArgs {
                sum: self.sum.handle(), value: self.filled.handle(),
            });
            for held in 0..2 {
                encode!(e, self.samples, FluidHairPullArgs {
                    segment: self.segment.handle(), owner: self.owner.handle(),
                    along: self.along.handle(), length: self.length.handle(),
                    thick: self.thick.handle(), strands: self.strands.handle(),
                    pose: self.pose.handle(), moving: self.moving.handle(),
                    corner: self.corner.handle(), weight: self.weight.handle(),
                    level: blocks.level.handle(), place: self.place.handle(),
                    filled: self.filled.handle(), velocity, hold: self.hold.handle(),
                    pull: self.pull.handle(),
                    lag: self.lag.handle(), held, stride, wind_x, wind_y, wind_z,
                    density: settings.density, viscosity: VISCOSITY, size, dt,
                });
                encode!(e, self.vertices, FluidHairHoldArgs {
                    point_offset: self.point_offset.handle(), point: self.point.handle(),
                    along: self.along.handle(), pull: self.pull.handle(),
                    give: self.give.handle(), hold: self.hold.handle(),
                });
            }
            encode_zero(e, self.sum.handle(), 48 * slots)?;
            encode!(e, self.samples, FluidHairLoadArgs {
                segment: self.segment.handle(), owner: self.owner.handle(),
                along: self.along.handle(), moving: self.moving.handle(),
                hold: self.hold.handle(), pull: self.pull.handle(), lag: self.lag.handle(),
                corner: self.corner.handle(), weight: self.weight.handle(),
                level: blocks.level.handle(), place: self.place.handle(),
                sum: self.sum.handle(), mass,
            });
            encode!(e, 6 * self.slots, FluidHairValueArgs {
                sum: self.sum.handle(), value: self.load.handle(),
            });
            encode!(e, self.slots, FluidHairMarkArgs {
                home: self.home.handle(), place: self.place.handle(),
                coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), load: self.load.handle(),
                word: surface.word.handle(), cut: surface.cut.handle(),
                cut_face: surface.cut_face.handle(), rows: self.rows,
            });
            if surface.tight {
                encode!(e, self.slots, FluidHairSideArgs {
                    home: self.home.handle(), word: surface.word.handle(),
                    cut: surface.cut.handle(), cut_face: surface.cut_face.handle(),
                    cut_side: surface.cut_side(),
                });
            }
            Ok(())
        })?;
        if surface.faces > 0 {
            self.slow.size(device, 3 * stride as usize, LABEL)?;
            device.copy(self.slow.handle(), 0, velocity, 0, 12 * stride as usize)?;
            launch!(device, REGION, self.slots, FluidHairSlowArgs {
                home: self.home.handle(), load: self.load.handle(),
                velocity: self.slow.handle(), stride,
            });
        }
        Ok(())
    }

    /// Which leaves have hair near them, and their cells' drag, where any does.
    pub fn drag(&self) -> Option<[Handle; 2]> {
        (self.slots > 0).then(|| [self.place.handle(), self.load.handle()])
    }

    /// The air's `velocity` with the drag on it, where a sheet cuts cells and hair is
    /// near.
    pub fn slowed(&self, surface: &Surface, velocity: Handle) -> Handle {
        if self.slots > 0 && surface.faces > 0 { self.slow.handle() } else { velocity }
    }

    /// Put the drag into the pressure's right side.
    pub unsafe fn encode_inflow(
        &self, e: &mut dyn Encoder, blocks: &Blocks, surface: &Surface, velocity: Handle,
        stride: u32, b: Handle,
    ) -> Result<(), Fault> {
        encode!(e, self.slots, FluidHairInflowArgs {
            home: self.home.handle(), place: self.place.handle(),
            level: blocks.level.handle(), coord: blocks.coord.handle(),
            side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
            word: surface.word.handle(), cut: surface.cut.handle(),
            cut_face: surface.cut_face.handle(), load: self.load.handle(), velocity, b, stride,
        });
        Ok(())
    }

    /// Give the cells near hair their final velocity, in `corrected`, once it holds
    /// what the pressure `x` makes of free air.
    pub unsafe fn encode_correct(
        &self, e: &mut dyn Encoder, blocks: &Blocks, surface: &Surface, velocity: Handle,
        stride: u32, x: Handle, corrected: Handle,
    ) -> Result<(), Fault> {
        encode!(e, self.slots, FluidHairCorrectArgs {
            home: self.home.handle(), place: self.place.handle(),
            level: blocks.level.handle(), coord: blocks.coord.handle(),
            side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
            word: surface.word.handle(), cut: surface.cut.handle(),
            cut_face: surface.cut_face.handle(), load: self.load.handle(), velocity, x,
            corrected, stride,
        });
        Ok(())
    }

    /// Add the push of the air, whose final velocity is `corrected`, to the solver's
    /// accelerations and to `kept`.
    pub unsafe fn encode_push(
        &self, e: &mut dyn Encoder, settings: Settings, corrected: Handle, stride: u32,
        acceleration: Handle, kept: Handle, inverse_dt: f32,
    ) -> Result<(), Fault> {
        let [wind_x, wind_y, wind_z] = settings.wind;
        encode!(e, self.samples, FluidHairMeetArgs {
            corner: self.corner.handle(), weight: self.weight.handle(), velocity: corrected,
            pull: self.pull.handle(), lag: self.lag.handle(), push: self.push.handle(),
            stride, wind_x, wind_y, wind_z,
        });
        encode!(e, self.vertices, FluidHairAccelerateArgs {
            source: self.source.handle(), point_offset: self.point_offset.handle(),
            point: self.point.handle(), along: self.along.handle(), pull: self.pull.handle(),
            push: self.push.handle(), hold: self.hold.handle(), give: self.give.handle(),
            moving: self.moving.handle(), acceleration, kept, inverse_dt,
        });
        Ok(())
    }

    /// What a step reads of the steps before it, for a checkpoint.
    pub fn save(&self, device: &mut impl Device) -> Result<Vec<f32>, Fault> {
        let floats = 3 * self.vertices as usize;
        let mut out = vec![0.0; 3 * floats];
        if floats > 0 {
            let parts = [&self.pose, &self.last_velocity, &self.drift];
            for (buffer, to) in parts.into_iter().zip(out.chunks_mut(floats)) {
                buffer.read(device, 0, to)?;
            }
        }
        Ok(out)
    }

    /// Go on from [`Self::save`]'s. False when it is of other strands.
    pub fn restore(&mut self, device: &mut impl Device, saved: &[f32]) -> Result<bool, Fault> {
        let floats = 3 * self.vertices as usize;
        if saved.len() != 3 * floats {
            return Ok(false);
        }
        if floats > 0 {
            let parts = [&mut self.pose, &mut self.last_velocity, &mut self.drift];
            for (buffer, from) in parts.into_iter().zip(saved.chunks(floats)) {
                buffer.write(device, 0, from)?;
            }
        }
        Ok(true)
    }

    /// Let every segment stand for `strands`, whatever its mass says.
    #[cfg(test)]
    pub(super) fn strands_for_test(&mut self, device: &mut impl Device, strands: f32) {
        self.strands.write(device, 0, &vec![strands; self.strands.len()]).unwrap();
    }

    /// Every point, and the cells it meets with their weights.
    #[cfg(test)]
    pub(super) fn reached_for_test(
        &self, device: &mut impl Device,
    ) -> Vec<([f32; 3], Vec<(usize, f32)>)> {
        let many = self.samples as usize;
        let (mut owner, mut ends) = (vec![0u32; many], vec![0u32; self.segment.len()]);
        let (mut along, mut pose) = (vec![0.0f32; many], vec![0.0f32; self.pose.len()]);
        let (mut corner, mut weight) = (vec![0u32; 8 * many], vec![0.0f32; 8 * many]);
        self.owner.read(device, 0, &mut owner).unwrap();
        self.segment.read(device, 0, &mut ends).unwrap();
        self.along.read(device, 0, &mut along).unwrap();
        self.pose.read(device, 0, &mut pose).unwrap();
        self.corner.read(device, 0, &mut corner).unwrap();
        self.weight.read(device, 0, &mut weight).unwrap();
        (0..many)
            .map(|s| {
                let end = |e: usize| 3 * ends[2 * owner[s] as usize + e] as usize;
                let at = [0, 1, 2].map(|k| {
                    (1.0 - along[s]) * pose[end(0) + k] + along[s] * pose[end(1) + k]
                });
                let reached = (8 * s..8 * s + 8)
                    .filter(|&k| weight[k] > 0.0)
                    .map(|k| (corner[k] as usize, weight[k]))
                    .collect();
                (at, reached)
            })
            .collect()
    }
}
