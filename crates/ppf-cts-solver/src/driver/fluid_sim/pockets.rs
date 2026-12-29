// File: fluid_sim/pockets.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Pockets of air, and the air that a closed mesh holds.
//!
//! A pocket is a region of cells that open faces join and that does not reach the
//! domain's edge. The device finds them; the host keeps a few numbers a pocket and
//! reads nothing that grows with the grid or the mesh.
//!
//! WHAT IS AIRTIGHT is a pocket that the mesh alone closes, a balloon or a room. It
//! holds its amount of air from the step it is first found on, and goes on holding
//! it when folds part it into several pockets or press it flatter than a cell: the
//! triangles' sides around it are remembered. They are a closed surface always, so
//! its volume by signed tetrahedra is exact, and its parts have one pressure, as air
//! goes from one to the other through the fold.
//!
//! SHEETS THAT TOUCH are not airtight. The pocket between them holds nothing from
//! step to step: air leaves it through the gap at the speed of sound, which crosses
//! a pocket shorter than c dt, 35 cm in 1 ms, within the step. So its mean pressure
//! starts each step at the outside's. Within the step the grid's air resists being
//! pressed as it does everywhere. This holds no energy, so it cannot chatter: the
//! solve is implicit and takes speed from the sheets only.
//!
//! THE PRESSURE of held air is p = (B / g) ((V0 / V)^g - 1), with V0 the volume it
//! has at the outside's pressure, g = 1.4 and B = density c^2 the bulk modulus the
//! grid's cells have too. Air loses its heat over about R^2 / (10 x 2e-5 m^2/s), 50 s
//! for a radius of 10 cm, so over a simulation's seconds the change is adiabatic. For
//! small changes it is p = B (V0 / V - 1).
//!
//! WHAT IS CORRECTED, in each pocket by itself. The mean pressure of held air, to its
//! amount and volume; the differences within it stay the grid's.

use std::collections::HashMap;

use ppf_cts_compute::{encode_zero, AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::super::scan::ScanScratch;
use super::blocks::Blocks;
use super::pressure::Medium;
use super::solids::Solids;
use super::surface::{Frame, Surface};
use super::CELLS;

/// Heat capacity ratio of air.
const GAMMA: f64 = 1.4;
/// Air pressed to a tenth of its volume, 25 atmospheres, stops the run: no cloth holds
/// that, so the mesh was crushed or crossed itself.
pub const MOST_RATIO: f64 = 10.0;
/// Passes between two looks at whether a labelling has settled.
const ROUNDS: u32 = 4;
/// Words of a pocket's tally and of a held air's, and the unit of their sums, as the
/// kernel has them.
const TALLY: usize = 4;
const HELD: usize = 10;
const TALLY_UNIT: f64 = 1.0 / 1048576.0;
/// Triangles and parts of a leaf a thread sums for itself, `AIR_RUN` and `AIR_PART` in
/// the kernel.
const RUN: u32 = 32;
const PARTS: u32 = CELLS / 64;
/// The unit of a sum over a pocket, in m/s times finest faces.
const UNIT: f32 = 1.0 / 16777216.0;
const NONE: u32 = u32::MAX;

/// One pocket. Volumes are in finest cells.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Pocket {
    /// The held air it is a part of, or none where sheets that touch close it.
    pub held: Option<u32>,
    /// The volume its air has at the outside's pressure.
    pub amount: f64,
    pub volume: f64,
    /// Its cells' volume.
    pub cells: f64,
    /// Its pressure over the bulk modulus.
    pub strain: f64,
}

/// Why the air cannot go on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Refusal {
    /// Held air is pressed past [`MOST_RATIO`]. Volumes are in cells.
    Crushed { surface_vertex: u32, amount: f64, volume: f64 },
}

/// Air that a closed mesh holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Held {
    pub amount: f64,
    pub volume: f64,
    /// The volume of its pockets' cells, 0 while it is flatter than a cell.
    pub cells: f64,
    /// Where its volume is measured from, the middle of its sides a step ago.
    apex: [f32; 3],
}

impl Held {
    fn strain(&self) -> f64 {
        ((self.amount / self.volume).powf(GAMMA) - 1.0) / GAMMA
    }
}

/// The pockets as a checkpoint carries them.
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SavedPockets {
    list: Vec<Pocket>,
    held: Vec<Held>,
    /// Over the triangles' sides, which air each holds.
    side: Vec<u32>,
}

#[derive(Debug, Default)]
pub struct Pockets {
    pub list: Vec<Pocket>,
    pub held: Vec<Held>,
    /// The cells inside solid objects, which are in no pocket.
    pub solids: Solids,
    /// How many rounds the labels took.
    pub rounds: u32,
    cell: f32,
    /// The unit of the sums in the solve, which follows the right side.
    unit: f32,
    /// Over the triangles' sides: the three sides each meets over its edges.
    beside: Buffer<u32>,
    link: Buffer<u32>,
    root: Buffer<u32>,
    outside: Buffer<u32>,
    number: Buffer<u32>,
    unsettled: Buffer<u32>,
    /// Over the cells: the pocket each is in.
    pub pocket: Buffer<u32>,
    /// Over the triangles' sides: the air each holds. Over the pockets: the air each
    /// is a part of, plus one. Over the cells: the air each is in.
    holds: Buffer<u32>,
    part_of: Buffer<u32>,
    air: Buffer<u32>,
    apex: Buffer<f32>,
    held_tally: Buffer<u32>,
    hit_side: Buffer<u32>,
    sharer: Buffer<u32>,
    share: Buffer<f32>,
    side: Buffer<u32>,
    side_next: Buffer<u32>,
    /// How far from a side the grid tells about, in finest cells.
    away: [Buffer<f32>; 2],
    tally: Buffer<u32>,
    /// Over the held airs: the pressure at the step's start in the solve's unit, one
    /// over the cells' volume, and what a cell stores beside the grid's `store`.
    lift: Buffer<f32>,
    inverse: Buffer<f32>,
    more: Buffer<f32>,
    /// Over the pockets, one over the cells' volume.
    share_of_cell: Buffer<f32>,
    sum: Buffer<u32>,
    mean: Buffer<f32>,
    flow: Buffer<f32>,
    third: Buffer<f32>,
    level: Buffer<f32>,
    scan: ScanScratch,
}

/// Which side meets which over an edge. Around an edge the triangles are taken by
/// angle, and each side meets the next triangle's that faces it, so an inner wall
/// welded to a shell parts it as it should. A side at a rim meets nothing.
fn sides_beside(triangles: &[[u32; 3]], rest: &[[f32; 3]]) -> Vec<u32> {
    let sub = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|k| a[k] - b[k]);
    let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [0, 1, 2].map(|k| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            a[i] * b[j] - a[j] * b[i]
        })
    };
    let mut around: HashMap<(u32, u32), Vec<(u32, u32)>> = HashMap::new();
    for (t, tri) in triangles.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (tri[e], tri[(e + 1) % 3]);
            around.entry((a.min(b), a.max(b))).or_default().push((t as u32, e as u32));
        }
    }
    let mut beside = vec![NONE; 6 * triangles.len()];
    for ((low, high), list) in around {
        if list.len() < 2 {
            continue;
        }
        let at = |v: u32| rest[v as usize].map(f64::from);
        let axis = sub(at(high), at(low));
        let off = |t: u32, e: u32| {
            let w = sub(at(triangles[t as usize][(e as usize + 2) % 3]), at(low));
            let along = dot(w, axis) / dot(axis, axis).max(f64::MIN_POSITIVE);
            [0, 1, 2].map(|k| w[k] - along * axis[k])
        };
        let first = off(list[0].0, list[0].1);
        let turn = cross(axis, first);
        let scale = dot(axis, axis).sqrt();
        let mut sorted: Vec<(f64, u32, u32, usize)> = list
            .iter()
            .enumerate()
            .map(|(at_list, &(t, e))| {
                let u = off(t, e);
                let angle = if at_list == 0 {
                    0.0
                } else {
                    let angle = dot(u, turn).atan2(dot(u, first) * scale);
                    if angle < 0.0 { angle + std::f64::consts::TAU } else { angle }
                };
                let tri = triangles[t as usize];
                // Walking the edge from its lower to its higher vertex, the third
                // vertex on the left: the normal then points to growing angles.
                let forward = tri[e as usize] == low;
                (angle, t, e, forward as usize)
            })
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for at_sorted in 0..sorted.len() {
            let (_, t, e, up) = sorted[at_sorted];
            let (_, other, other_e, other_up) = sorted[(at_sorted + 1) % sorted.len()];
            let mine = 2 * t + up as u32;
            let theirs = 2 * other + 1 - other_up as u32;
            beside[(3 * mine + e) as usize] = theirs;
            beside[(3 * theirs + other_e) as usize] = mine;
        }
    }
    beside
}

impl Pockets {
    /// Take the triangles by the surface's own vertices, and those at rest.
    pub fn install(
        &mut self, device: &mut impl Device, triangles: &[[u32; 3]], rest: &[[f32; 3]],
    ) -> Result<(), Fault> {
        let label = AllocLabel("fluid.pocket");
        let count = triangles.len().max(1);
        let beside = sides_beside(triangles, rest);
        self.beside.size(device, 6 * count, label)?;
        self.beside.write(device, 0, &beside)?;
        for buffer in [&mut self.side, &mut self.side_next] {
            buffer.size(device, 2 * count, label)?;
        }
        for buffer in &mut self.away {
            buffer.size(device, 2 * count, label)?;
        }
        self.sharer.size(device, 8 * count, label)?;
        self.share.size(device, 8 * count, label)?;
        self.third.size(device, 3 * count, label)?;
        self.unsettled.size(device, 2, label)?;
        self.holds.size(device, 2 * count, label)?;
        self.holds.write(device, 0, &vec![NONE; 2 * count])?;
        self.list.clear();
        self.held.clear();
        self.unit = UNIT;
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Over the pockets, 0 for one that no mesh closes.
    pub fn part_of(&self) -> Handle {
        self.part_of.handle()
    }

    /// Whether any cell is in held air, which the solve then treats apart.
    fn holds_air(&self) -> bool {
        !self.list.is_empty() && self.held.iter().any(|h| h.cells > 0.0)
    }

    /// Find this step's pockets and set their pressures. `surface` was cut on `blocks`.
    ///
    /// # Safety
    /// `blocks` must hold a built tree, `surface` be cut on it, and
    /// [`Self::install`] have been told of its triangles.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn find<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &Surface,
        frame: Frame,
        medium: Medium,
        dt: f32,
    ) -> Result<Result<(), Refusal>, Fault> {
        const REGION: &str = "fluid.pocket";
        let label = AllocLabel("fluid.pocket");
        self.cell = frame.cell;
        self.unit = UNIT;
        self.list.clear();
        self.solids.forget();
        if surface.faces == 0 {
            return Ok(Ok(()));
        }
        let pockets = self.label(device, blocks, surface)?;
        if pockets == 0 {
            return Ok(Ok(()));
        }
        let many = pockets as usize;
        self.tally.size(device, TALLY * many, label)?;
        self.part_of.size(device, many, label)?;
        self.share_of_cell.size(device, many, label)?;
        self.level.size(device, (CELLS * blocks.leaves) as usize, label)?;
        self.air.size(device, (CELLS * blocks.leaves) as usize, label)?;
        self.sides(device, blocks, surface)?;
        device.run(REGION, |e| {
            encode_zero(e, self.tally.handle(), 4 * TALLY * many)?;
            encode_zero(e, self.part_of.handle(), 4 * many)?;
            encode!(e, blocks.leaves, FluidTallyNodeArgs {
                level: blocks.level.handle(), pocket: self.pocket.handle(),
                tally: self.tally.handle(),
            });
            encode!(e, surface.triangles, FluidTallyOpenArgs {
                beside: self.beside.handle(), side: self.side.handle(),
                sharer: self.sharer.handle(), share: self.share.handle(),
                tally: self.tally.handle(),
            });
            encode!(e, 2 * surface.triangles, FluidHeldFindArgs {
                held: self.holds.handle(), sharer: self.sharer.handle(),
                share: self.share.handle(), part_of: self.part_of.handle(),
            });
            Ok(())
        })?;
        let mut words = vec![0u32; TALLY * many];
        self.tally.read(device, 0, &mut words)?;
        let mut part_of = vec![0u32; many];
        self.part_of.read(device, 0, &mut part_of)?;
        // A pocket that the mesh closes and that holds no air yet does from now on.
        let old = self.held.len();
        for (word, part) in words.chunks_exact(TALLY).zip(&mut part_of) {
            if *part == 0 && word[2] == 0 && word[3] != 0 {
                self.held.push(Held { apex: frame.origin, ..Held::default() });
                *part = self.held.len() as u32;
            }
        }
        for held in &mut self.held {
            held.cells = 0.0;
        }
        let cells: Vec<f64> = words.chunks_exact(TALLY).map(|word| long(word, 0)).collect();
        for (cells, &part) in cells.iter().zip(&part_of) {
            if part != 0 {
                self.held[part as usize - 1].cells += cells;
            }
        }
        if !self.held.is_empty() {
            self.part_of.write(device, 0, &part_of)?;
            if let Err(refusal) = self.measure(device, blocks, surface, old)? {
                return Ok(Err(refusal));
            }
        }
        self.list = cells
            .iter()
            .zip(&part_of)
            .map(|(&cells, &part)| {
                if part == 0 {
                    return Pocket { amount: cells, volume: cells, cells, ..Pocket::default() };
                }
                let air = &self.held[part as usize - 1];
                let share = cells / air.cells;
                Pocket {
                    held: Some(part - 1), amount: share * air.amount, volume: share * air.volume,
                    cells, strain: air.strain(),
                }
            })
            .collect();
        let inverse: Vec<f32> = cells.iter().map(|cells| (1.0 / cells) as f32).collect();
        self.share_of_cell.write(device, 0, &inverse)?;

        // A cell stores (h / (c dt))^2, and x = dt p / (density h).
        let whole = f64::from(frame.cell) / (f64::from(dt) * f64::from(medium.store));
        let count = self.held.len();
        self.sum.size(device, 2 * many.max(count), label)?;
        device.fill_zero(self.sum.handle(), 8 * many.max(count))?;
        for buffer in [&mut self.mean, &mut self.flow] {
            buffer.size(device, many.max(count), label)?;
        }
        if count == 0 {
            return Ok(Ok(()));
        }
        let (mut lift, mut inverse, mut more) = (Vec::new(), Vec::new(), Vec::new());
        for held in &self.held {
            if held.cells == 0.0 {
                lift.push(0.0);
                inverse.push(0.0);
                more.push(0.0);
                continue;
            }
            let stiff = (held.amount / held.volume).powf(GAMMA);
            lift.push((whole * held.strain()) as f32);
            inverse.push((1.0 / held.cells) as f32);
            more.push(
                (f64::from(medium.store) * (held.volume / (held.cells * stiff) - 1.0)) as f32,
            );
        }
        for (buffer, values) in
            [&mut self.lift, &mut self.inverse, &mut self.more].into_iter().zip([lift, inverse, more])
        {
            buffer.size(device, count, label)?;
            buffer.write(device, 0, &values)?;
        }
        Ok(Ok(()))
    }

    /// Give the sides and the cells of held air its number, and measure its volume.
    /// The airs from `old` on are new, and have what they are found with.
    unsafe fn measure<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface, old: usize,
    ) -> Result<Result<(), Refusal>, Fault> {
        const REGION: &str = "fluid.pocket";
        let label = AllocLabel("fluid.pocket");
        let count = self.held.len();
        self.apex.size(device, 3 * count, label)?;
        self.held_tally.size(device, HELD * count, label)?;
        device.run(REGION, |e| {
            if count > old {
                encode!(e, 2 * surface.triangles, FluidHeldTakeArgs {
                    side: self.side.handle(), part_of: self.part_of.handle(),
                    held: self.holds.handle(),
                });
            }
            encode!(e, CELLS * blocks.leaves, FluidHeldCellArgs {
                pocket: self.pocket.handle(), part_of: self.part_of.handle(),
                air: self.air.handle(),
            });
            Ok(())
        })?;
        // A new one is measured from far off first, which tells where it is.
        for _ in 0..if count > old { 2 } else { 1 } {
            let apex: Vec<f32> = self.held.iter().flat_map(|h| h.apex).collect();
            self.apex.write(device, 0, &apex)?;
            device.run(REGION, |e| {
                encode_zero(e, self.held_tally.handle(), 4 * HELD * count)?;
                encode!(e, surface.triangles.div_ceil(RUN), FluidHeldRunArgs {
                    triangle: surface.triangle.handle(), pose: surface.pose.handle(),
                    held: self.holds.handle(), apex: self.apex.handle(),
                    tally: self.held_tally.handle(), size: self.cell,
                    triangles: surface.triangles,
                });
                Ok(())
            })?;
            let mut words = vec![0u32; HELD * count];
            self.held_tally.read(device, 0, &mut words)?;
            for (held, word) in self.held.iter_mut().zip(words.chunks_exact(HELD)) {
                held.volume = TALLY_UNIT * long(word, 0);
                let sides = long(word, 8).max(1.0);
                for k in 0..3 {
                    held.apex[k] += (f64::from(self.cell) * TALLY_UNIT * long(word, 2 + 2 * k)
                        / sides) as f32;
                }
            }
        }
        for (at, held) in self.held.iter_mut().enumerate() {
            if at >= old {
                held.amount = held.volume;
            }
            // Flatter than a cell it does not act on anything.
            if held.cells > 0.0 && !(held.volume * MOST_RATIO > held.amount && held.volume > 0.0) {
                let mut sides = vec![0u32; 2 * surface.triangles as usize];
                self.holds.read(device, 0, &mut sides)?;
                let Some(side) = sides.iter().position(|&h| h == at as u32) else {
                    return Err(Fault::Shape {
                        kernel: "fluid_held_take",
                        detail: format!("held air {at} has {} cells and no side of a triangle",
                                        held.cells),
                    });
                };
                let surface_vertex = surface.triangle.read_one(device, 3 * (side / 2))?;
                return Ok(Err(Refusal::Crushed {
                    surface_vertex, amount: held.amount, volume: held.volume,
                }));
            }
        }
        Ok(Ok(()))
    }

    /// The pockets for a checkpoint. Which cells and triangles are in each follows
    /// from the cut.
    pub fn save(&self, device: &mut impl Device) -> Result<SavedPockets, Fault> {
        let mut side = vec![0u32; if self.held.is_empty() { 0 } else { self.holds.len() }];
        if !side.is_empty() {
            self.holds.read(device, 0, &mut side)?;
        }
        Ok(SavedPockets { list: self.list.clone(), held: self.held.clone(), side })
    }

    /// Go on from a checkpoint's pockets. False when they are not this cut's.
    ///
    /// # Safety
    /// As for [`Self::find`], on the grid and the cut of the checkpoint's step.
    pub unsafe fn restore<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface, frame: Frame,
        saved: &SavedPockets,
    ) -> Result<bool, Fault> {
        self.cell = frame.cell;
        self.list.clone_from(&saved.list);
        self.held.clone_from(&saved.held);
        if !saved.held.is_empty() {
            if saved.side.len() != self.holds.len() {
                return Ok(false);
            }
            self.holds.write(device, 0, &saved.side)?;
        }
        let found = if surface.faces == 0 { 0 } else { self.label(device, blocks, surface)? };
        if found > 0 {
            self.sides(device, blocks, surface)?;
        }
        Ok(found as usize == self.list.len())
    }

    /// Number the cells' pockets.
    unsafe fn label<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface,
    ) -> Result<u32, Fault> {
        const REGION: &str = "fluid.pocket";
        let label = AllocLabel("fluid.pocket");
        let cells = CELLS * blocks.leaves;
        for buffer in [&mut self.link, &mut self.root, &mut self.outside, &mut self.pocket] {
            buffer.size(device, cells as usize, label)?;
        }
        self.number.size(device, cells as usize + 1, label)?;
        launch!(device, REGION, cells, FluidRegionFirstArgs {
            word: surface.word.handle(), node_cut: surface.node_cut.handle(),
            link: self.link.handle(),
        });
        self.rounds = 0;
        loop {
            device.run(REGION, |e| {
                for _ in 0..ROUNDS {
                    encode_zero(e, self.unsettled.handle(), 4)?;
                    encode!(e, cells, FluidRegionJumpArgs {
                        link: self.link.handle(), root: self.root.handle(),
                    });
                    encode!(e, cells, FluidRegionHookArgs {
                        coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                        side_node: blocks.side_node.handle(), word: surface.word.handle(),
                        node_cut: surface.node_cut.handle(), root: self.root.handle(),
                        link: self.link.handle(), unsettled: self.unsettled.handle(),
                    });
                }
                Ok(())
            })?;
            self.rounds += ROUNDS;
            if self.unsettled.read_one(device, 0)? == 0 {
                break;
            }
        }
        device.run(REGION, |e| {
            encode!(e, cells, FluidRegionJumpArgs {
                link: self.link.handle(), root: self.root.handle(),
            });
            encode_zero(e, self.outside.handle(), 4 * cells as usize)?;
            encode!(e, cells, FluidRegionEdgeArgs {
                side_kind: blocks.side_kind.handle(), word: surface.word.handle(),
                root: self.root.handle(), outside: self.outside.handle(),
            });
            Ok(())
        })?;
        self.solids.find(
            device, blocks, surface, self.root.handle(), self.outside.handle(),
        )?;
        launch!(device, REGION, cells, FluidRegionFlagArgs {
            root: self.root.handle(), outside: self.outside.handle(),
            number: self.number.handle(),
        });
        self.scan.exclusive(device, REGION, self.number.handle(), cells)?;
        let pockets = self.number.read_one(device, cells as usize)?;
        if pockets > 0 {
            launch!(device, REGION, cells, FluidRegionNumberArgs {
                root: self.root.handle(), outside: self.outside.handle(),
                number: self.number.handle(), pocket: self.pocket.handle(),
            });
        }
        Ok(pockets)
    }

    /// Say which pockets are on each triangle's two sides.
    unsafe fn sides<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface,
    ) -> Result<(), Fault> {
        const REGION: &str = "fluid.pocket";
        self.hit_side.size(device, 2 * surface.hits as usize + 2, AllocLabel("fluid.pocket"))?;
        device.run(REGION, |e| {
            encode!(e, surface.faces, FluidHitSideArgs {
                coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), face_record: surface.face_record.handle(),
                run: surface.run.handle(), hit_triangle: surface.hit_triangle.handle(),
                hit_place: surface.hit_place.handle(), triangle: surface.triangle.handle(),
                pose: surface.pose.handle(), pocket: self.pocket.handle(),
                hit_side: self.hit_side.handle(),
            });
            encode!(e, surface.triangles, FluidSideVoteArgs {
                pairs: surface.pairs.handle(), hits: surface.hit_offset.handle(),
                hit_side: self.hit_side.handle(), sharer: self.sharer.handle(),
                share: self.share.handle(), side: self.side.handle(),
                away: self.away[0].handle(),
            });
            Ok(())
        })?;
        // The passes end two cells from the last side the grid tells about, so they
        // follow the cell over the mesh's edge and not the domain.
        let mut mended = false;
        loop {
            for _ in 0..ROUNDS {
                device.run(REGION, |e| {
                    encode_zero(e, self.unsettled.handle(), 8)?;
                    encode!(e, 2 * surface.triangles, FluidSideSpreadArgs {
                        beside: self.beside.handle(), triangle: surface.triangle.handle(),
                        pose: surface.pose.handle(), side: self.side.handle(),
                        away: self.away[0].handle(), next: self.side_next.handle(),
                        next_away: self.away[1].handle(), sharer: self.sharer.handle(),
                        share: self.share.handle(), unsettled: self.unsettled.handle(),
                        cell: self.cell,
                    });
                    Ok(())
                })?;
                std::mem::swap(&mut self.side, &mut self.side_next);
                self.away.swap(0, 1);
            }
            self.agree(device, surface, false)?;
            let mut left = [0u32; 2];
            self.unsettled.read(device, 0, &mut left)?;
            if left[0] != 0 {
                continue;
            }
            if left[1] == 0 || mended {
                return Ok(());
            }
            self.agree(device, surface, true)?;
            std::mem::swap(&mut self.side, &mut self.side_next);
            self.away.swap(0, 1);
            mended = true;
        }
    }

    /// Look for sides that face each other and do not agree, or mend them.
    unsafe fn agree<D: Device>(
        &self, device: &mut D, surface: &Surface, mend: bool,
    ) -> Result<(), Fault> {
        launch!(device, "fluid.pocket", surface.triangles, FluidSideAgreeArgs {
            pairs: surface.pairs.handle(), hits: surface.hit_offset.handle(),
            hit_side: self.hit_side.handle(), side: self.side.handle(),
            away: self.away[0].handle(), next: self.side_next.handle(),
            next_away: self.away[1].handle(), sharer: self.sharer.handle(),
            share: self.share.handle(), disagree: self.unsettled.span(1, 1),
            mend: mend as u32,
        });
        Ok(())
    }

    /// Make the sums' unit follow the length of the solve's right side. Each part of a
    /// sum loses up to a unit, which a light film multiplies by its give, so the unit
    /// is far finer than the solve's tolerance; the sums still hold 2^25 times the
    /// length.
    pub(super) fn measure_by(&mut self, length: f32) {
        const FINE: f32 = (1u64 << 38) as f32;
        self.unit = (length / FINE).max(1.0e-20);
    }

    /// `value` over the cells of each `group`, taken off `x` into `y` or added.
    unsafe fn encode_shift(
        &self, e: &mut dyn Encoder, blocks: &Blocks, group: Handle, value: Handle, x: Handle,
        y: Handle, sign: f32,
    ) -> Result<(), Fault> {
        encode!(e, CELLS * blocks.leaves, FluidPocketShiftArgs {
            pocket: group, value, x, y, sign,
        });
        Ok(())
    }

    /// The mean of `x` over each of `many` groups of cells, into `mean`.
    unsafe fn encode_mean(
        &self, e: &mut dyn Encoder, blocks: &Blocks, x: Handle, group: Handle, inverse: Handle,
        many: usize,
    ) -> Result<(), Fault> {
        encode!(e, PARTS * blocks.leaves, FluidPocketMeanPartArgs {
            level: blocks.level.handle(), pocket: group, inverse, x, sum: self.sum.handle(),
            per_unit: 1.0 / self.unit,
        });
        encode!(e, many as u32, FluidPocketSettleArgs {
            sum: self.sum.handle(), value: self.mean.handle(), unit: self.unit,
        });
        Ok(())
    }

    unsafe fn encode_held_mean(
        &self, e: &mut dyn Encoder, blocks: &Blocks, x: Handle,
    ) -> Result<(), Fault> {
        self.encode_mean(
            e, blocks, x, self.air.handle(), self.inverse.handle(), self.held.len(),
        )
    }

    /// Add what a pressure of `value` in each held air does to the vertices.
    unsafe fn encode_change(
        &self, e: &mut dyn Encoder, surface: &Surface, value: Handle, change: Handle, scale: f32,
    ) -> Result<(), Fault> {
        encode!(e, surface.triangles, FluidPocketForceArgs {
            triangle: surface.triangle.handle(), pose: surface.pose.handle(),
            held: self.holds.handle(), value,
            third: self.third.handle(), cell: self.cell,
        });
        encode!(e, surface.vertices, FluidPocketChangeArgs {
            corner_offset: surface.corner_offset.handle(),
            corner_index: surface.corner_index.handle(), third: self.third.handle(),
            inverse: surface.inverse.handle(), change, scale,
        });
        Ok(())
    }

    /// The pressure at the step's start, which acts on the surfaces before the
    /// solve and is not in its unknown, added to the vertices' `change`.
    pub unsafe fn encode_lift(
        &self, e: &mut dyn Encoder, surface: &Surface, change: Handle, scale: f32,
    ) -> Result<(), Fault> {
        if !self.holds_air() {
            return Ok(());
        }
        self.encode_change(e, surface, self.lift.handle(), change, scale)
    }

    /// Take the mean over each pocket off `x`, which leaves the solve's guess: held air
    /// has its own pressure, and the others kept none.
    pub unsafe fn encode_level(
        &self, e: &mut dyn Encoder, blocks: &Blocks, x: Handle,
    ) -> Result<(), Fault> {
        if self.is_empty() {
            return Ok(());
        }
        let pocket = self.pocket.handle();
        self.encode_mean(e, blocks, x, pocket, self.share_of_cell.handle(), self.list.len())?;
        self.encode_shift(e, blocks, pocket, self.mean.handle(), x, x, -1.0)
    }

    /// Add the pressure at the step's start back to the solved change of it.
    pub unsafe fn encode_raise(
        &self, e: &mut dyn Encoder, blocks: &Blocks, x: Handle,
    ) -> Result<(), Fault> {
        if !self.holds_air() {
            return Ok(());
        }
        self.encode_shift(e, blocks, self.air.handle(), self.lift.handle(), x, x, 1.0)
    }

    /// [`Surface::encode_push`], with each held air's mean pressure on its triangles
    /// and only what differs from it on the grid's faces.
    pub unsafe fn encode_push(
        &self, e: &mut dyn Encoder, surface: &Surface, blocks: &Blocks, x: Handle, scale: f32,
    ) -> Result<(), Fault> {
        if !self.holds_air() {
            return surface.encode_push(e, blocks, x, false, scale);
        }
        self.encode_held_mean(e, blocks, x)?;
        self.encode_shift(e, blocks, self.air.handle(), self.mean.handle(), x, self.level.handle(), -1.0)?;
        surface.encode_push(e, blocks, self.level.handle(), false, scale)?;
        self.encode_change(e, surface, self.mean.handle(), surface.change.handle(), scale)
    }

    /// Make the flow in `y` out of each held air its triangles' at `velocity`, whose
    /// speeds at the faces are `speed`, and add what `x` stores beside the grid's.
    /// `sign` is -1 where `y` is a flow in.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_balance(
        &self, e: &mut dyn Encoder, surface: &Surface, blocks: &Blocks, velocity: Handle,
        speed: Handle, x: Handle, y: Handle, sign: f32,
    ) -> Result<(), Fault> {
        if !self.holds_air() {
            return Ok(());
        }
        let per_unit = 1.0 / self.unit;
        encode!(e, surface.triangles, FluidPocketFlowArgs {
            triangle: surface.triangle.handle(), pose: surface.pose.handle(),
            held: self.holds.handle(), velocity,
            sum: self.sum.handle(), cell: self.cell, per_unit,
        });
        encode!(e, surface.faces, FluidPocketFaceFlowArgs {
            level: blocks.level.handle(), coord: blocks.coord.handle(),
            side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
            face_record: surface.face_record.handle(), pocket: self.air.handle(), speed,
            sum: self.sum.handle(), per_unit,
        });
        encode!(e, self.held.len() as u32, FluidPocketSettleArgs {
            sum: self.sum.handle(), value: self.flow.handle(), unit: self.unit,
        });
        encode!(e, CELLS * blocks.leaves, FluidPocketBalanceArgs {
            level: blocks.level.handle(), pocket: self.air.handle(),
            inverse: self.inverse.handle(), more: self.more.handle(), flow: self.flow.handle(),
            x, y, sign,
        });
        Ok(())
    }

    /// Take its sum over each pocket off the flow `slide`: air along the walls of a
    /// pocket does not leave it. In one that no mesh closes nothing slides.
    pub unsafe fn encode_even_slide(
        &self, e: &mut dyn Encoder, blocks: &Blocks, slide: Handle,
    ) -> Result<(), Fault> {
        if !self.holds_air() {
            return Ok(());
        }
        let cells = CELLS * blocks.leaves;
        encode!(e, cells, FluidPocketSlideSumArgs {
            pocket: self.pocket.handle(), slide, sum: self.sum.handle(),
            per_unit: 1.0 / self.unit,
        });
        encode!(e, self.list.len() as u32, FluidPocketSettleArgs {
            sum: self.sum.handle(), value: self.mean.handle(), unit: self.unit,
        });
        encode!(e, cells, FluidPocketSlideEvenArgs {
            level: blocks.level.handle(), pocket: self.pocket.handle(),
            inverse: self.share_of_cell.handle(), flow: self.mean.handle(), slide,
        });
        Ok(())
    }
}

/// A sum of the device's, from its two words.
fn long(words: &[u32], at: usize) -> f64 {
    ((words[at + 1] as u64) << 32 | words[at] as u64) as i64 as f64
}
