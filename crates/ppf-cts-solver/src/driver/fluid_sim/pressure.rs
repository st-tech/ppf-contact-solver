// File: fluid_sim/pressure.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The pressure solve on the device: conjugate gradients on the coupled
//! operator, preconditioned by one multigrid cycle. `fluid_pressure.kernel.cpp`
//! says what the operator and the coarser levels are.

use ppf_cts_compute::{encode_zero, AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::super::scan::ScanScratch;
use super::band::Band;
use super::blocks::Blocks;
use super::pockets::Pockets;
use super::surface::Surface;
use super::CELLS;

/// Passes that carry the lowest label through a cube's cells.
const LABEL_PASSES: usize = 8;
const _: () = assert!(LABEL_PASSES % 2 == 0, "the last pass must leave the labels in place");
/// Sweeps on the last level, and the size at which a level is the last.
const LAST_SWEEPS: u32 = 16;
const LAST_ROWS: u32 = 16;
/// A level of so many rows takes its sweeps in one group, `AIR_SMALL` in the
/// kernel, of so many lanes.
const SMALL_ROWS: u32 = 256;
const LANES: u32 = 64;
const FOLD: u32 = 64;
/// Lines of eight cells in a block, the first terms of a dot product.
const LINES: u32 = CELLS / 8;

/// Slots of the device's scalars, as the kernel numbers them.
const PQ: usize = 1;
const RZ_NEXT: usize = 2;
const RR: usize = 3;
const ALPHA: usize = 4;
const TAKEN: usize = 6;
/// The right side's, which only the host reads.
const WHOLE: usize = 7;
const SCALARS: usize = 8;
/// How far the pressure is solved before the air's slide along the surfaces is taken by
/// it, over the right side.
const ROUGH: f32 = 0.03;

/// One joined level: its matrix, and how the finer level's cells group into it.
#[derive(Debug, Default)]
struct Level {
    rows: u32,
    /// Over the finer level's cells: the group each is in.
    group: Buffer<u32>,
    member: Buffer<u32>,
    /// Over this level's rows from here on.
    members: Buffer<u32>,
    cube: Buffer<u32>,
    color: Buffer<u32>,
    start: Buffer<u32>,
    length: Buffer<u32>,
    column: Buffer<u32>,
    value: Buffer<f32>,
    diagonal: Buffer<f32>,
    stores: Buffer<f32>,
    b: Buffer<f32>,
    x: Buffer<f32>,
    x_next: Buffer<f32>,
    r: Buffer<f32>,
}

/// When a solve is done, and how much its cycle smooths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effort {
    /// The residual to reach, over the right side.
    pub relative: f32,
    /// Or the flow still into a cell, in the mean over the cells, in meters a second
    /// through a finest face. Zero for never.
    pub absolute: f32,
    pub most: u32,
    /// Sweeps, two colors each, before and after a level's correction.
    pub sweeps: u32,
}

impl Default for Effort {
    fn default() -> Effort {
        Effort { relative: 1.0e-4, absolute: 0.0, most: 200, sweeps: 2 }
    }
}

#[derive(Debug, Default)]
pub struct Pressure {
    pub effort: Effort,
    levels: Vec<Level>,
    used_levels: usize,
    ease: Buffer<f32>,
    band: Band,
    /// The blocked faces' speeds inside the solve.
    speed: Buffer<f32>,
    diagonal: Buffer<f32>,
    /// The right side, which the solve turns into the residual.
    pub b: Buffer<f32>,
    pub x: Buffer<f32>,
    q: Buffer<f32>,
    z: Buffer<f32>,
    z_next: Buffer<f32>,
    rest: Buffer<f32>,
    /// Over the cells: the air's flow along the surface that the right side has.
    pub slide: Buffer<f32>,
    /// The solve's direction, and before it the coarsening's count of groups.
    ///
    /// THE COARSENING AND THE SOLVE take turns on their scratch: the labels are in
    /// `z` and `z_next`, and the members' cursor in `rest`.
    used: Buffer<u32>,
    terms: Buffer<f32>,
    scalar: Buffer<f32>,
    scan: ScanScratch,
    /// The iterations the last solve took to its rough end and from there on, which the
    /// next one's first submissions run before the host looks at the residual.
    expected: [u32; 2],
    /// The square of the right side's length in the solve that runs.
    whole: f32,
    /// The sealed pockets of air, whose mean pressure the operator treats apart.
    pub pockets: Pockets,
}

/// What a solve took.
#[derive(Clone, Copy, Debug, Default)]
pub struct Solved {
    pub iterations: u32,
    /// The residual's length over the right side's.
    pub residual: f32,
    /// Whether it ran out of iterations.
    pub cut_short: bool,
}

/// The two numbers the operator needs beside the grid.
#[derive(Clone, Copy, Debug)]
pub struct Medium {
    /// (h / (c dt))^2, how much a cell stores under pressure.
    pub store: f32,
    /// density h^3, which over a mass is how far a face's push moves a vertex.
    pub scale: f32,
}

impl Pressure {
    /// The cells' arrays, sized for a tree. `x` and `b` are the caller's to fill.
    pub fn size(&mut self, device: &mut impl Device, blocks: &Blocks) -> Result<(), Fault> {
        let label = AllocLabel("fluid.pressure");
        let cells = (CELLS * blocks.leaves) as usize;
        for buffer in [
            &mut self.diagonal, &mut self.b, &mut self.x, &mut self.q,
            &mut self.z, &mut self.z_next, &mut self.rest, &mut self.slide,
        ] {
            buffer.size(device, cells, label)?;
        }
        // One more, for the count behind the groups.
        self.used.size(device, cells + 1, label)?;
        self.scalar.size(device, SCALARS, label)?;
        self.terms.size(device, (LINES as usize + 2) * blocks.leaves as usize + 8, label)
    }

    /// Build the cycle's levels for the tree and the faces the surface blocks.
    ///
    /// # Safety
    /// `surface` must have been cut on `blocks`, and `self` sized for it.
    pub unsafe fn prepare<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
    ) -> Result<(), Fault> {
        const REGION: &str = "fluid.coarsen";
        let label = AllocLabel("fluid.coarsen");
        let cells = CELLS * blocks.leaves;
        let faces = surface.faces as usize + 1;
        self.ease.size(device, faces, label)?;
        self.speed.size(device, surface.speeds(), label)?;
        device.run(REGION, |e| {
            surface.encode_give(e, blocks, self.x.handle(), medium.scale, self.speed.handle())?;
            encode!(e, surface.faces, FluidFaceEaseArgs {
                push: surface.push(), speed: self.speed.handle(), ease: self.ease.handle(),
            });
            encode!(e, cells, FluidDiagonalCellArgs {
                level: blocks.level.handle(), side_kind: blocks.side_kind.handle(),
                word: surface.word.handle(), cut: surface.cut.handle(),
                cut_face: surface.cut_face.handle(), ease: self.ease.handle(),
                diagonal: self.diagonal.handle(), store: medium.store,
            });
            encode!(e, cells, FluidLabelCellArgs {
                word: surface.word.handle(), label: self.z.handle(),
            });
            Ok(())
        })?;

        self.band.prepare(device, blocks, surface, medium, self.ease.handle())?;

        let mut rows = cells;
        self.used_levels = 0;
        // Three times within a block, then once a level of the tree.
        for stage in 0..3 + blocks.top {
            if rows <= LAST_ROWS {
                break;
            }
            if self.levels.len() <= stage as usize {
                self.levels.push(Level::default());
            }
            let (done, open) = self.levels.split_at_mut(stage as usize);
            let next = &mut open[0];
            let below = done.last();
            self.scan.size(device, rows)?;
            let labels = [self.z.handle(), self.z_next.handle()];
            device.run(REGION, |e| {
                if let Some(below) = below {
                    encode!(e, rows, FluidLabelFirstArgs { label: labels[0] });
                    for pass in 0..LABEL_PASSES {
                        encode!(e, rows, FluidLabelPassArgs {
                            parent: blocks.parent.handle(), cube: below.cube.handle(),
                            start: below.start.handle(), length: below.length.handle(),
                            column: below.column.handle(), label: labels[pass % 2],
                            next: labels[1 - pass % 2], stage,
                        });
                    }
                }
                encode_zero(e, self.used.handle(), 4 * (rows as usize + 1))?;
                encode!(e, rows, FluidLabelCountArgs {
                    label: labels[0], used: self.used.handle(),
                });
                encode!(e, rows, FluidLabelFlagArgs { used: self.used.handle() });
                self.scan.encode_exclusive(e, self.used.handle(), rows)
            })?;
            next.rows = self.used.read_one(device, rows as usize)?;
            let coarse = next.rows as usize;
            next.group.size(device, rows as usize, label)?;
            next.member.size(device, rows as usize, label)?;
            for buffer in [&mut next.members, &mut next.start] {
                buffer.size(device, coarse + 1, label)?;
            }
            for buffer in [&mut next.cube, &mut next.color, &mut next.length] {
                buffer.size(device, coarse, label)?;
            }
            for buffer in [
                &mut next.diagonal, &mut next.stores, &mut next.b, &mut next.x,
                &mut next.x_next, &mut next.r,
            ] {
                buffer.size(device, coarse, label)?;
            }
            let cube = below.map_or(self.used.handle(), |below| below.cube.handle());
            device.run(REGION, |e| {
                encode_zero(e, next.members.handle(), 4 * (coarse + 1))?;
                encode_zero(e, self.rest.handle(), 4 * coarse)?;
                encode!(e, rows, FluidGroupCountArgs {
                    label: self.z.handle(), used: self.used.handle(),
                    group: next.group.handle(), members: next.members.handle(),
                });
                self.scan.encode_exclusive(e, next.members.handle(), next.rows)?;
                encode!(e, rows, FluidMemberClaimArgs {
                    group: next.group.handle(), members: next.members.handle(),
                    cursor: self.rest.handle(), member: next.member.handle(),
                });
                encode!(e, next.rows, FluidMemberSortArgs {
                    parent: blocks.parent.handle(), coord: blocks.coord.handle(), cube,
                    members: next.members.handle(), member: next.member.handle(),
                    next_cube: next.cube.handle(), color: next.color.handle(), stage,
                });
                match below {
                    None => encode!(e, next.rows, FluidFirstCountArgs {
                        level: blocks.level.handle(), coord: blocks.coord.handle(),
                        side_kind: blocks.side_kind.handle(),
                        side_node: blocks.side_node.handle(), word: surface.word.handle(),
                        cut: surface.cut.handle(), cut_face: surface.cut_face.handle(),
                        ease: self.ease.handle(), group: next.group.handle(),
                        members: next.members.handle(), member: next.member.handle(),
                        slots: next.start.handle(),
                    }),
                    Some(below) => encode!(e, next.rows, FluidNextCountArgs {
                        start: below.start.handle(), length: below.length.handle(),
                        column: below.column.handle(), group: next.group.handle(),
                        members: next.members.handle(), member: next.member.handle(),
                        slots: next.start.handle(),
                    }),
                }
                self.scan.encode_exclusive(e, next.start.handle(), next.rows)
            })?;
            let slots = next.start.read_one(device, coarse)? as usize;
            next.column.size(device, slots + 1, label)?;
            next.value.size(device, slots + 1, label)?;
            match below {
                None => launch!(device, REGION, next.rows, FluidFirstFillArgs {
                    level: blocks.level.handle(), coord: blocks.coord.handle(),
                    side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                    word: surface.word.handle(), cut: surface.cut.handle(),
                    cut_face: surface.cut_face.handle(), ease: self.ease.handle(),
                    group: next.group.handle(), members: next.members.handle(),
                    member: next.member.handle(), start: next.start.handle(),
                    length: next.length.handle(), column: next.column.handle(),
                    value: next.value.handle(), diagonal: next.diagonal.handle(),
                    stores: next.stores.handle(), store: medium.store,
                }),
                Some(below) => launch!(device, REGION, next.rows, FluidNextFillArgs {
                    start: below.start.handle(), length: below.length.handle(),
                    column: below.column.handle(), value: below.value.handle(),
                    diagonal: below.diagonal.handle(), stores: below.stores.handle(),
                    group: next.group.handle(), members: next.members.handle(),
                    member: next.member.handle(), next_begin: next.start.handle(),
                    next_length: next.length.handle(), next_column: next.column.handle(),
                    next_value: next.value.handle(), next_diagonal: next.diagonal.handle(),
                    next_stores: next.stores.handle(),
                }),
            }
            rows = next.rows;
            self.used_levels += 1;
        }
        Ok(())
    }

    /// Sweeps of both colors on the finest level, in the order given; `fresh`
    /// ones start from zero.
    unsafe fn encode_fine_sweeps(
        &self, e: &mut dyn Encoder, blocks: &Blocks, surface: &Surface, medium: Medium,
        b: Handle, colors: [u32; 2], fresh: bool,
    ) -> Result<(), Fault> {
        for sweep in 0..self.effort.sweeps {
            for (color, x, next) in [
                (colors[0], &self.z, &self.z_next),
                (colors[1], &self.z_next, &self.z),
            ] {
                if fresh && sweep == 0 && color == colors[0] {
                    encode!(e, CELLS * blocks.leaves, FluidSweepFirstArgs {
                        diagonal: self.diagonal.handle(), b, next: next.handle(), color,
                    });
                    continue;
                }
                encode!(e, CELLS * blocks.leaves, FluidSweepCellArgs {
                    level: blocks.level.handle(), coord: blocks.coord.handle(),
                    side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                    word: surface.word.handle(), cut: surface.cut.handle(),
                    cut_face: surface.cut_face.handle(), ease: self.ease.handle(),
                    diagonal: self.diagonal.handle(), b, x: x.handle(), next: next.handle(),
                    store: medium.store, color,
                });
            }
        }
        Ok(())
    }

    /// A small level's sweeps in one group, and its residual with `rest`.
    unsafe fn encode_small(
        e: &mut dyn Encoder, level: &Level, forward: u32, backward: u32, rest: bool,
    ) -> Result<(), Fault> {
        e.groups(&FluidSmallSweepsArgs {
            start: level.start.handle(), length: level.length.handle(),
            column: level.column.handle(), value: level.value.handle(),
            diagonal: level.diagonal.handle(), color: level.color.handle(),
            b: level.b.handle(), x: level.x.handle(), r: level.r.handle(), rows: level.rows,
            forward, backward, rest: rest as u32, blocks: 1, seam_arena_count: 0,
        }, 1, LANES)
    }

    /// `done` turns were taken already, and left the iterate where they would.
    unsafe fn encode_sweeps(
        e: &mut dyn Encoder, level: &Level, sweeps: u32, colors: [u32; 2], done: usize,
    ) -> Result<(), Fault> {
        for sweep in 0..sweeps as usize {
            for (at, turn, x, next) in [
                (0, colors[0], &level.x, &level.x_next),
                (1, colors[1], &level.x_next, &level.x),
            ] {
                if 2 * sweep + at < done {
                    continue;
                }
                encode!(e, level.rows, FluidSweepRowArgs {
                    start: level.start.handle(), length: level.length.handle(),
                    column: level.column.handle(), value: level.value.handle(),
                    diagonal: level.diagonal.handle(), color: level.color.handle(),
                    b: level.b.handle(), x: x.handle(), next: next.handle(), turn,
                });
            }
        }
        Ok(())
    }

    /// z = M^-1 r, one V-cycle from zero between two solves on the cut cells. The
    /// way up mirrors the way down, which is what keeps M symmetric.
    unsafe fn encode_cycle(
        &self, e: &mut dyn Encoder, blocks: &Blocks, surface: &Surface, medium: Medium,
        r: Handle,
    ) -> Result<(), Fault> {
        let speed = self.speed.handle();
        let left = self.band.encode_before(e, blocks, surface, medium, r, speed)?;
        self.encode_levels(e, blocks, surface, medium, left)?;
        self.band.encode_after(e, blocks, surface, medium, r, self.z.handle(), speed)?;
        self.pockets.solids.encode_clear(e, blocks, self.z.handle(), 0, 1)
    }

    unsafe fn encode_levels(
        &self, e: &mut dyn Encoder, blocks: &Blocks, surface: &Surface, medium: Medium,
        r: Handle,
    ) -> Result<(), Fault> {
        let cells = CELLS * blocks.leaves;
        let levels = &self.levels[..self.used_levels];
        let sweeps = self.effort.sweeps;
        self.encode_fine_sweeps(e, blocks, surface, medium, r, [0, 1], true)?;
        if !levels.is_empty() {
            encode!(e, cells, FluidResidualCellArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                word: surface.word.handle(), cut: surface.cut.handle(),
                cut_face: surface.cut_face.handle(), ease: self.ease.handle(), b: r,
                x: self.z.handle(), r: self.rest.handle(), store: medium.store,
            });
        }
        for (at, level) in levels.iter().enumerate() {
            let finer = if at == 0 { self.rest.handle() } else { levels[at - 1].r.handle() };
            let last = at + 1 == levels.len();
            if level.rows <= SMALL_ROWS {
                encode!(e, level.rows, FluidRestrictRowArgs {
                    members: level.members.handle(), member: level.member.handle(), r: finer,
                    b: level.b.handle(), x: level.x.handle(),
                });
                let (forward, backward) =
                    if last { (LAST_SWEEPS, LAST_SWEEPS) } else { (sweeps, 0) };
                Self::encode_small(e, level, forward, backward, !last)?;
                continue;
            }
            encode!(e, level.rows, FluidRestrictTurnArgs {
                members: level.members.handle(), member: level.member.handle(), r: finer,
                diagonal: level.diagonal.handle(), color: level.color.handle(),
                b: level.b.handle(), next: level.x_next.handle(),
            });
            if last {
                Self::encode_sweeps(e, level, LAST_SWEEPS, [0, 1], 1)?;
                Self::encode_sweeps(e, level, LAST_SWEEPS, [1, 0], 0)?;
            } else {
                Self::encode_sweeps(e, level, self.effort.sweeps, [0, 1], 1)?;
                encode!(e, level.rows, FluidResidualRowArgs {
                    start: level.start.handle(), length: level.length.handle(),
                    column: level.column.handle(), value: level.value.handle(),
                    diagonal: level.diagonal.handle(), b: level.b.handle(),
                    x: level.x.handle(), r: level.r.handle(),
                });
            }
        }
        for at in (0..levels.len()).rev() {
            let (rows, x) = if at == 0 {
                (cells, self.z.handle())
            } else {
                (levels[at - 1].rows, levels[at - 1].x.handle())
            };
            encode!(e, rows, FluidProlongRowArgs {
                group: levels[at].group.handle(), coarse: levels[at].x.handle(), x,
            });
            if at > 0 && rows <= SMALL_ROWS {
                Self::encode_small(e, &levels[at - 1], 0, self.effort.sweeps, false)?;
            } else if at > 0 {
                Self::encode_sweeps(e, &levels[at - 1], self.effort.sweeps, [1, 0], 0)?;
            }
        }
        self.encode_fine_sweeps(e, blocks, surface, medium, r, [1, 0], false)
    }

    /// y = A x, the surface's inertia included, for `x` with nothing in a solid.
    unsafe fn encode_apply(
        &self, e: &mut dyn Encoder, blocks: &Blocks, surface: &Surface, medium: Medium,
        x: Handle, y: Handle,
    ) -> Result<(), Fault> {
        self.pockets.encode_push(e, surface, blocks, x, medium.scale)?;
        surface.encode_gather(e, surface.change.handle(), self.speed.handle())?;
        encode!(e, CELLS * blocks.leaves, FluidApplyCellArgs {
            level: blocks.level.handle(), coord: blocks.coord.handle(),
            side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
            word: surface.word.handle(), cut: surface.cut.handle(),
            cut_face: surface.cut_side(), speed: self.speed.handle(), x, y,
            store: medium.store,
        });
        self.pockets.encode_balance(
            e, surface, blocks, surface.change.handle(), self.speed.handle(), x, y, 1.0,
        )?;
        self.pockets.solids.encode_clear(e, blocks, y, 0, 1)
    }

    unsafe fn encode_dot(
        &self, e: &mut dyn Encoder, blocks: &Blocks, a: Handle, b: Handle, slot: usize,
    ) -> Result<(), Fault> {
        let mut total = LINES * blocks.leaves;
        encode!(e, total, FluidDotLineArgs {
            a, b, sum: self.terms.span(0, total as usize),
        });
        let mut at = 0;
        loop {
            let folded = total.div_ceil(FOLD);
            let input = self.terms.span(at, total as usize);
            let output = if folded == 1 {
                self.scalar.span(slot, 1)
            } else {
                self.terms.span(at + total as usize, folded as usize)
            };
            encode!(e, folded, FluidSumBlockArgs { input, output, total });
            if folded == 1 {
                return Ok(());
            }
            at += total as usize;
            total = folded;
        }
    }

    /// Solve A x = b as well as [`Self::effort`] asks, from the `x` given.
    ///
    /// # Safety
    /// [`Self::prepare`] must have run for the same tree, surface and medium.
    pub unsafe fn solve<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
    ) -> Result<Solved, Fault> {
        self.open(device, blocks, surface, medium)?;
        self.iterate(device, blocks, surface, medium, self.effort.relative, 1)
    }

    /// The same where the right side has a [`Self::slide`] by a guess of the pressure.
    /// Once the pressure is known roughly, the slide that `slide_with` writes for it
    /// takes the guess's place, and the solve goes on.
    ///
    /// # Safety
    /// As for [`Self::solve`]; `slide_with` must write a value a cell.
    pub unsafe fn solve_sliding<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
        slide_with: impl FnOnce(&mut dyn Encoder, &Pockets, Handle, Handle) -> Result<(), Fault>,
    ) -> Result<Solved, Fault> {
        self.open(device, blocks, surface, medium)?;
        let relative = self.effort.relative;
        self.iterate(device, blocks, surface, medium, relative.max(ROUGH), 0)?;
        let this = &*self;
        // Free between two iterations.
        let next = this.q.handle();
        device.run("fluid.solve", |e| {
            slide_with(e, &this.pockets, this.x.handle(), next)?;
            encode!(e, CELLS * blocks.leaves, FluidSlideChangeArgs {
                slide: this.slide.handle(), next, b: this.b.handle(),
            });
            // Nothing is over this target, so the step length is zero and the next
            // direction starts afresh.
            encode!(e, 1, FluidStepLengthArgs {
                scalar: this.scalar.handle(), target: f32::INFINITY,
            });
            this.encode_dot(e, blocks, this.b.handle(), this.b.handle(), RR)
        })?;
        self.iterate(device, blocks, surface, medium, relative, 1)
    }

    /// The solve's start: the right side's length, and the first residual.
    unsafe fn open<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
    ) -> Result<(), Fault> {
        const REGION: &str = "fluid.solve";
        let cells = CELLS * blocks.leaves;
        let mut first = [0f32; SCALARS];
        first[ALPHA] = 1.0;
        self.scalar.write(device, 0, &first)?;
        let this = &*self;
        device.run(REGION, |e| this.encode_dot(e, blocks, this.b.handle(), this.b.handle(), WHOLE))?;
        let mut scalar = [0f32; SCALARS];
        this.scalar.read(device, 0, &mut scalar)?;
        let whole = scalar[WHOLE];
        self.whole = whole;
        if whole == 0.0 {
            device.fill_zero(self.x.handle(), 4 * cells as usize)?;
            return device.fill_zero(self.used.handle(), 4 * cells as usize);
        }
        // Before the operator is first applied, which sums by this measure.
        self.pockets.measure_by(whole.sqrt());
        let this = &*self;
        // The first residual: b has A x taken from it, which `alpha` one, `p` zero and
        // `q` = A x make of the step kernel.
        device.run(REGION, |e| {
            encode_zero(e, this.used.handle(), 4 * cells as usize)?;
            this.encode_apply(e, blocks, surface, medium, this.x.handle(), this.q.handle())?;
            encode!(e, cells, FluidAdvanceCellArgs {
                scalar: this.scalar.handle(), p: this.used.handle(), q: this.q.handle(),
                x: this.x.handle(), r: this.b.handle(),
            });
            this.encode_dot(e, blocks, this.b.handle(), this.b.handle(), RR)
        })?;
        Ok(())
    }

    /// Bring the residual to `relative` of the right side, or to what else
    /// [`Self::effort`] allows. The iterations are all that the solve took so far.
    unsafe fn iterate<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
        relative: f32,
        part: usize,
    ) -> Result<Solved, Fault> {
        const REGION: &str = "fluid.solve";
        let cells = CELLS * blocks.leaves;
        let mut scalar = [0f32; SCALARS];
        self.scalar.read(device, 0, &mut scalar)?;
        // A right side of nothing may still have got a residual since.
        if self.whole == 0.0 {
            self.whole = scalar[RR];
            self.pockets.measure_by(self.whole.sqrt());
        }
        let (this, whole) = (&*self, self.whole);
        if whole == 0.0 {
            return Ok(Solved::default());
        }
        let Effort { absolute, most, .. } = this.effort;
        let before = scalar[TAKEN] as u32;
        let most = most - before.min(most);
        let target = (relative * relative * whole).max(absolute * absolute * cells as f32);
        // The cycle opens an iteration, so none is spent on a residual that is
        // small enough already. The first finds RZ zero, and so `p` = z.
        let iteration = |e: &mut dyn Encoder| -> Result<(), Fault> {
            this.encode_cycle(e, blocks, surface, medium, this.b.handle())?;
            this.encode_dot(e, blocks, this.b.handle(), this.z.handle(), RZ_NEXT)?;
            encode!(e, 1, FluidStepTurnArgs { scalar: this.scalar.handle() });
            encode!(e, cells, FluidDirectionCellArgs {
                scalar: this.scalar.handle(), z: this.z.handle(), p: this.used.handle(),
            });
            this.encode_apply(e, blocks, surface, medium, this.used.handle(), this.q.handle())?;
            this.encode_dot(e, blocks, this.used.handle(), this.q.handle(), PQ)?;
            encode!(e, 1, FluidStepLengthArgs { scalar: this.scalar.handle(), target });
            encode!(e, cells, FluidAdvanceCellArgs {
                scalar: this.scalar.handle(), p: this.used.handle(), q: this.q.handle(),
                x: this.x.handle(), r: this.b.handle(),
            });
            this.encode_dot(e, blocks, this.b.handle(), this.b.handle(), RR)
        };
        // As many as the last solve took, then one at a time: a look costs far
        // less than an iteration that changes nothing.
        let mut submitted = 0;
        while scalar[RR] > target && submitted < most {
            let batch = if submitted == 0 { this.expected[part].clamp(1, most) } else { 1 };
            // Issued as it is encoded, not recorded: a recording costs a millisecond
            // and more to make, and would serve these few iterations only.
            device.run(REGION, |e| (0..batch).try_for_each(|_| iteration(e)))?;
            submitted += batch;
            this.scalar.read(device, 0, &mut scalar)?;
        }
        let iterations = scalar[TAKEN] as u32;
        self.expected[part] = iterations - before;
        let residual = (scalar[RR] / whole).sqrt();
        Ok(Solved { iterations, residual, cut_short: scalar[RR] > target })
    }

    /// The operator on `x`, into [`Self::product`].
    #[cfg(test)]
    pub(super) unsafe fn apply_for_test<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface, medium: Medium,
    ) {
        device
            .run("test", |e| {
                self.encode_apply(e, blocks, surface, medium, self.x.handle(), self.q.handle())
            })
            .unwrap();
    }

    /// The cycle on the right side, into [`Self::cycled`].
    #[cfg(test)]
    pub(super) unsafe fn cycle_for_test<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface, medium: Medium,
    ) {
        device
            .run("test", |e| self.encode_cycle(e, blocks, surface, medium, self.b.handle()))
            .unwrap();
    }

    #[cfg(test)]
    pub(super) fn band_steps(&self) -> usize {
        self.band.steps()
    }

    #[cfg(test)]
    pub(super) fn cycled(&self) -> &Buffer<f32> {
        &self.z
    }

    #[cfg(test)]
    pub(super) fn product(&self) -> &Buffer<f32> {
        &self.q
    }
}
