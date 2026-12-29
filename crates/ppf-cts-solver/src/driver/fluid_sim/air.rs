// File: fluid_sim/air.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! One sim's air, and its step with the surfaces it is coupled to.
//!
//! THE STEP, on the solver's own device and buffers. The surface vertices are
//! taken where they are, with the velocity the solver's other forces are about
//! to give them. The grid follows them. The air is carried from the last step's
//! grid to this one and made free of divergence together with the surfaces, each
//! by its inertia. What the pressure did to the vertices goes to the solver as an
//! acceleration, and its Newton step adds contact and elasticity to it. No vertex, face or cell goes through the host.

use ppf_cts_compute::{encode_zero, AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::super::reduce::DeviceFold;
use super::super::scan::ScanScratch;
use super::blocks::{Blocks, TOP_LIMIT};
use super::emission::Emission;
use super::hair::{Hair, Segment};
use super::pockets::{Pocket, Pockets, Refusal, MOST_RATIO};
use super::pressure::{Effort, Medium, Pressure, Solved};
use super::solids::{Rigid, Rigids};
use super::surface::{Frame, Friction, Surface};
use super::vorticity::Vorticity;
use super::walls::{Mesh, Walls};
use super::CELLS;

mod saved;
pub use saved::Saved;

/// Velocity's three.
pub const CHANNELS: u32 = 3;
/// The held pressure's place behind them.
const HELD: u32 = CHANNELS;

/// What the cut and a trace beside a sheet read past the sheet, in its cells. The
/// rest of the margin is for the surface to move in before the grid follows, up to
/// `DRIFT`.
const BESIDE: f32 = 2.0;
const DRIFT: f32 = 2.0;
/// The share of the flow's own scale a cell size may lose, at a detail of one.
const LOSS: f32 = 0.005;
/// THE BUDGET is kept by easing that share. Over the first of these shares of the
/// cells allowed it rises a little a look, and under the second it falls again.
const FULL: f32 = 0.9;
const ROOMY: f32 = 0.8;
const EASE: f32 = 1.1;

/// The speed of sound in air at 300 K, in meters a second.
const SOUND: f32 = 347.0;
/// The viscosity of air at 300 K, in Pa s. It hardly depends on the density.
const VISCOSITY: f32 = 1.85e-5;

/// What a sim is told, in the solver's units.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub cell: f32,
    pub max_cells: u32,
    pub density: f32,
    pub wind: [f32; 3],
    /// Vorticity confinement, from 0 for none to 1.
    pub vorticity: f32,
    /// How readily the flow gets finer cells: twice the detail, half the loss.
    pub detail: f32,
    /// Finest cells kept on each side of a surface, 3 or more.
    pub margin: f32,
    /// Cell sizes the grid may use, as many as the domain has when that is fewer.
    pub levels: u32,
    /// Steps between two looks at where the flow needs cells.
    pub rebuild_every: u32,
    pub effort: Effort,
    /// Whether a solve that runs out of iterations ends the run.
    pub must_solve: bool,
    /// Whether the air pushes the surfaces. They move the air either way.
    pub pushes: bool,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            cell: 0.02, max_cells: 4_000_000, density: 1.2, wind: [0.0; 3],
            vorticity: 0.0, detail: 1.0, margin: 4.0, levels: TOP_LIMIT + 1,
            rebuild_every: 4, effort: Effort::default(), must_solve: false, pushes: true,
        }
    }
}

/// The solver's arrays a step reads, and the one it adds to.
#[derive(Clone, Copy, Debug)]
pub struct Coupling {
    pub current: Handle,
    pub previous: Handle,
    pub prop: Handle,
    pub fix: Handle,
    pub acceleration: Handle,
    /// The scene's time at the step's start and at the end it aims at, which the
    /// emitters go by. A slowed playback makes the step longer than the time between.
    pub time: f64,
    pub until: f64,
    /// The length of the step the solver took last, and of the one it aims at now.
    pub previous_dt: f32,
    pub dt: f32,
    pub gravity: [f32; 3],
}

/// What a step did, for the log.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub cells: u32,
    pub rebuilt: bool,
    /// Levels the surfaces are coarser than the cell size asked for.
    pub rough: u32,
    /// How many times more than asked for the flow loses, to fit the cells allowed.
    pub ease: f32,
    pub solved: Solved,
    /// The air's largest speed.
    pub speed: f32,
    /// How many pockets of air there are, and the largest pressure a closed mesh holds in
    /// pascals.
    pub pockets: u32,
    pub pocket_pressure: f32,
}

/// One tree and the fields on it: `CHANNELS` and the held pressure, a value a
/// cell of every node.
#[derive(Debug, Default)]
struct Grid {
    blocks: Blocks,
    value: Buffer<f32>,
}

impl Grid {
    fn stride(&self) -> u32 {
        CELLS * self.blocks.nodes
    }
}

#[derive(Debug, Default)]
pub struct Air {
    frame: Option<Frame>,
    top: u32,
    settings: Option<Settings>,
    /// The solver's vertex for each of the surface's.
    source: Buffer<u32>,
    grid: Grid,
    /// The tree the last one took the place of, which the trace reads.
    last: Blocks,
    pub surface: Surface,
    /// Air without friction, for a test against a flow that has none.
    #[cfg(test)]
    pub(super) slippery: bool,
    pub emission: Emission,
    pub hair: Hair,
    walls: Walls,
    vorticity: Vorticity,
    rigids: Rigids,
    pressure: Pressure,
    built: Buffer<f32>,
    drifted: Buffer<f32>,
    last_velocity: Buffer<f32>,
    drift: Buffer<f32>,
    /// The air's own acceleration of every solver vertex over the last step.
    kept: Buffer<f32>,
    speed: Buffer<f32>,
    /// The velocity that carries the air, on the tree of the last step.
    carrier: Buffer<f32>,
    moved: Buffer<f32>,
    request: Buffer<u32>,
    asks: Buffer<u32>,
    loss: Buffer<f32>,
    typical: Buffer<f32>,
    mean: Buffer<f32>,
    ease: f32,
    rough: u32,
    scan: ScanScratch,
    fold: DeviceFold,
    fastest: Buffer<f32>,
    steps: u32,
    /// How far the air is past the start of the solver's last step, in seconds.
    reached: f64,
    /// The length of the step the held pressure is of.
    held_dt: f32,
    /// Blocks a test wants whatever the flow is, as requests.
    #[cfg(test)]
    pub(super) forced: Vec<u32>,
    /// The velocity between the advection and the projection, for a test that put
    /// something here.
    #[cfg(test)]
    pub(super) carried_for_test: Option<Vec<f32>>,
    /// Three amounts a cell that the flow carries as it does its own velocity and that
    /// nothing else acts on, with a second buffer.
    #[cfg(test)]
    marker: Option<[Buffer<f32>; 2]>,
}

impl Air {
    /// Take the sim's settings, the triangles it is coupled to by the solver's
    /// vertices, those vertices at rest, its colliders at rest, and the box at the
    /// start of everything that moves in it.
    pub fn install(
        &mut self,
        device: &mut impl Device,
        settings: Settings,
        triangles: &[[u32; 3]],
        rest: &[[f32; 3]],
        walls: Mesh,
        bounds: ([f32; 3], [f32; 3]),
    ) -> Result<(), Fault> {
        let mut number = vec![u32::MAX; rest.len()];
        let mut source = Vec::new();
        let local: Vec<[u32; 3]> = triangles
            .iter()
            .map(|t| {
                t.map(|v| {
                    if number[v as usize] == u32::MAX {
                        number[v as usize] = source.len() as u32;
                        source.push(v);
                    }
                    number[v as usize]
                })
            })
            .collect();
        let label = AllocLabel("fluid.air");
        let (low, high) = bounds;
        let extent = (0..3).map(|k| high[k] - low[k]).fold(0.0, f32::max);
        // Sixteen times the scene a side, or what holds the walls, as far as the
        // keys reach.
        let block = 8.0 * settings.cell;
        let farthest = walls
            .triangles
            .iter()
            .flatten()
            .map(|&v| walls.points[v as usize])
            .flat_map(|p| [0, 1, 2].map(|k| (p[k] - 0.5 * (low[k] + high[k])).abs()))
            .fold(0.0, f32::max);
        let wide = (16.0 * extent).max(2.0 * farthest + 4.0 * block);
        let wanted = (wide / block).max(8.0).log2().ceil() as u32;
        self.top = wanted.min(TOP_LIMIT);
        let half = 0.5 * block * (1u32 << self.top) as f32;
        self.frame = Some(Frame {
            origin: [0, 1, 2].map(|k| 0.5 * (low[k] + high[k]) - half),
            cell: settings.cell,
        });
        self.settings = Some(settings);
        self.pressure.effort = settings.effort;
        self.source.size(device, source.len().max(1), label)?;
        self.source.write(device, 0, &source)?;
        let max_leaves = (settings.max_cells / CELLS).max(1);
        // Safety: the device is the sim's own.
        let (wall_points, wall_triangles) =
            unsafe { self.walls.install(device, walls, self.frame(), self.top, max_leaves) }?;
        let first = source.len() as u32;
        let mut joined = local.clone();
        joined.extend(wall_triangles.iter().map(|t| t.map(|v| first + v)));
        self.surface.install(device, &joined, local.len(), source.len(), &wall_points)?;
        // A sim may have no surface at all, only emitters.
        let vertices = self.surface.vertices as usize;
        for buffer in [
            &mut self.built, &mut self.last_velocity, &mut self.drift,
        ] {
            buffer.size(device, (3 * vertices).max(1), label)?;
        }
        self.drifted.size(device, source.len().max(1), label)?;
        self.kept.size(device, (3 * rest.len()).max(1), label)?;
        self.asks.size(device, triangles.len() + 1, label)?;
        let placed: Vec<[f32; 3]> = source.iter().map(|&v| rest[v as usize]).collect();
        (self.ease, self.rough) = (1.0, 0);
        // A wall may close a pocket too.
        let all = [&placed[..], &wall_points[..]].concat();
        self.pressure.pockets.install(device, &joined, &all)?;
        self.surface.average_over(device, &local, &placed, settings.cell)
    }

    /// Take the rods that are in the air too, after [`Self::install`].
    pub fn install_hair(
        &mut self, device: &mut impl Device, segments: &[Segment],
    ) -> Result<(), Fault> {
        self.hair.install(device, segments, self.settings().cell)
    }

    /// Which of the leaf cells are inside a solid.
    #[cfg(test)]
    pub(super) fn full_cells(&self, device: &mut impl Device) -> Vec<bool> {
        let cells = (CELLS * self.grid.blocks.leaves) as usize;
        self.pressure.pockets.solids.full(device, cells)
    }

    /// Say which sides of the installed triangles have a solid's material behind them,
    /// and the bodies that move as one.
    pub fn fill_solids(
        &mut self, device: &mut impl Device, sides: &[u32], rigid: &[Rigid],
    ) -> Result<(), Fault> {
        let triangles = self.surface.triangles as usize;
        let mut source = vec![0u32; self.surface.free_vertices as usize];
        self.source.read(device, 0, &mut source)?;
        self.rigids.install(device, rigid, &source)?;
        self.pressure.pockets.solids.install(device, sides, triangles)
    }

    fn settings(&self) -> Settings {
        self.settings.expect("an air is installed before it steps")
    }

    pub(super) fn frame(&self) -> Frame {
        self.frame.expect("an air is installed before it steps")
    }

    /// How far the air is past the start of the solver's last step, in seconds.
    pub fn reached(&self) -> f64 {
        self.reached
    }

    /// The tree and its fields.
    pub fn blocks(&self) -> &Blocks {
        &self.grid.blocks
    }

    pub fn value(&self) -> &Buffer<f32> {
        &self.grid.value
    }

    /// A refusal of the pockets in the scene's own terms.
    fn say(&self, device: &mut impl Device, refusal: Refusal) -> Result<String, Fault> {
        Ok(match refusal {
            Refusal::Crushed { surface_vertex, amount, volume } => {
                let place = if surface_vertex < self.surface.free_vertices {
                    let vertex = self.source.read_one(device, surface_vertex as usize)?;
                    format!("the closed mesh with vertex {vertex}")
                } else {
                    "a closed static collider".into()
                };
                let cell = f64::from(self.settings().cell).powi(3);
                format!(
                    "the air inside {place} had {:.3e} m^3 and now has {:.3e}, less than one part \
                     in {MOST_RATIO}: the mesh is crushed or crosses itself",
                    amount * cell, volume * cell,
                )
            }
        })
    }

    /// The pockets of air as the last step found them.
    pub fn pockets(&self) -> &[Pocket] {
        &self.pressure.pockets.list
    }

    /// A pocket's pressure over the outside's, in pascals.
    pub fn pocket_pressure(&self, pocket: &Pocket) -> f64 {
        f64::from(self.settings().density) * f64::from(SOUND).powi(2) * pocket.strain
    }

    /// Advance the air to the end of the step the solver is about to take, and add
    /// its push on the surfaces to the solver's accelerations.
    ///
    /// THE AIR KEEPS ITS OWN CLOCK. The solver may cut the step it aims at when
    /// contact asks for it, and the air is then ahead. The next step carries the
    /// air only over what is left to that step's end. The push is an acceleration
    /// over the solver's step, whatever the air has left to cover.
    ///
    /// # Safety
    /// `coupling`'s handles must name the solver's live arrays, for the vertices
    /// [`Self::install`] was told of.
    pub unsafe fn step<D: Device>(
        &mut self,
        device: &mut D,
        coupling: Coupling,
    ) -> Result<Result<Report, String>, Fault> {
        const REGION: &str = "fluid.step";
        let label = AllocLabel("fluid.air");
        let (settings, frame) = (self.settings(), self.frame());
        let first = self.steps == 0;
        let dt = coupling.dt;
        let ahead = if first { 0.0 } else { self.reached - f64::from(coupling.previous_dt) };
        // What the air has to cover. None when the step got shorter by more than
        // the last one was cut.
        let span = (f64::from(dt) - ahead).max(0.0) as f32;
        let [gravity_x, gravity_y, gravity_z] = coupling.gravity;
        // A collider that moves is among these, pinned. One at rest is a wall.
        let vertices = self.surface.free_vertices;
        launch!(device, REGION, vertices, FluidSurfaceVertexArgs {
            source: self.source.handle(), current: coupling.current,
            previous: coupling.previous, prop: coupling.prop, fix: coupling.fix,
            acceleration: self.kept.handle(), pose: self.surface.pose.handle(),
            past: self.surface.past.handle(), velocity: self.surface.velocity.handle(),
            give: self.surface.give.handle(), last_velocity: self.last_velocity.handle(),
            drift: self.drift.handle(), previous_dt: coupling.previous_dt, dt,
            gravity_x, gravity_y, gravity_z, first: first as u32,
        });
        self.hair.follow(device, coupling, self.kept.handle(), first)?;
        if !settings.pushes {
            // As if every vertex were held: it gives the air nothing and takes nothing.
            device.fill_zero(self.surface.give.handle(), 4 * self.surface.give.len())?;
            self.hair.hold_all(device)?;
        }

        self.emission.place(device, [coupling.time, coupling.until], f64::from(dt))?;
        let rebuilt = first
            || self.emission.left_the_tree(self.slack() * frame.cell)
            || self.must_rebuild(device)?;
        if rebuilt {
            if let Err(message) = self.rebuild(device, first)? {
                return Ok(Err(message));
            }
        }
        if first && !self.hair.is_empty() {
            // The strands ask by what a leaf holds of them, so their first grid is
            // refined a level at a time.
            for _ in 0..self.top {
                let leaves = self.grid.blocks.leaves;
                self.surface.cut(device, &self.grid.blocks, frame)?;
                self.pressure.size(device, &self.grid.blocks)?;
                self.fill_first(device, settings.wind)?;
                if let Err(message) = self.rebuild(device, false)? {
                    return Ok(Err(message));
                }
                let values = ((CHANNELS + 1) * self.grid.stride()) as usize;
                self.grid.value.size(device, values, label)?;
                if self.grid.blocks.leaves == leaves {
                    break;
                }
            }
        }
        self.surface.cut(device, &self.grid.blocks, frame)?;

        // Carry the air to this step's grid.
        let cells = CELLS * self.grid.blocks.leaves;
        let stride = self.grid.stride();
        self.pressure.size(device, &self.grid.blocks)?;
        if first {
            self.fill_first(device, settings.wind)?;
        } else {
            let past = self.surface.past.handle();
            let mut drift = self.farthest(device, past)?;
            if rebuilt && self.walls.count > 0 {
                drift = drift.max(self.refined(device)?);
            }
            self.surface.sweep(device, &self.grid.blocks, frame, drift)?;
            let [origin_x, origin_y, origin_z] = frame.origin;
            let surface = &self.surface;
            let old = if rebuilt { &self.last } else { &self.grid.blocks };
            // Without a new tree the fields still need a second buffer.
            self.moved.size(device, ((CHANNELS + 1) * stride) as usize, label)?;
            let old_value = &self.grid.value;
            let old_stride = CELLS * old.nodes;
            let new = &self.grid.blocks;
            self.carrier.size(device, 3 * old_stride as usize, label)?;
            launch!(device, "fluid.advect", CELLS * old.leaves, FluidCarrierCellArgs {
                coord: old.coord.handle(), side_kind: old.side_kind.handle(),
                side_node: old.side_node.handle(), word: self.surface.old_word.handle(),
                value: old_value.handle(), carrier: self.carrier.handle(), stride: old_stride,
            });
            for &(from, nodes) in &old.inner {
                launch!(device, "fluid.advect", CELLS * nodes, FluidAverageCellArgs {
                    child: old.child.handle(), value: self.carrier.handle(), stride: old_stride,
                    channels: 3, first: from,
                });
            }
            let carry = |device: &mut D, value: Handle, next_value: Handle, outside: [f32; 3]| -> Result<(), Fault> {
                launch!(device, "fluid.advect", cells, FluidAdvectCellArgs {
                    level: new.level.handle(), coord: new.coord.handle(),
                    side_kind: new.side_kind.handle(), side_node: new.side_node.handle(),
                    word: surface.word.handle(), old_level: old.level.handle(), old_coord: old.coord.handle(),
                    old_parent: old.parent.handle(), old_child: old.child.handle(),
                    old_around: old.around.handle(), old_side_kind: old.side_kind.handle(),
                    old_side_node: old.side_node.handle(), old_word: self.surface.old_word.handle(),
                    old_near: self.surface.old_near.handle(), guide: surface.guide(),
                    hit_triangle: surface.hit_triangle.handle(), hit_place: surface.hit_place.handle(),
                    triangle: surface.triangle.handle(), past: surface.past.handle(),
                    pose: surface.pose.handle(), origin_x, origin_y, origin_z, size: settings.cell,
                    value, carrier: self.carrier.handle(), next_value, old_stride, stride,
                    root: old.root(), leaves: old.leaves, top: old.top, wind_x: outside[0],
                    wind_y: outside[1], wind_z: outside[2],
                    reach: span / settings.cell,
                });
                Ok(())
            };
            carry(device, old_value.handle(), self.moved.handle(), settings.wind)?;
            #[cfg(test)]
            if let Some([marker, next]) = &mut self.marker {
                next.size(device, (3 * stride) as usize, label)?;
                carry(device, marker.handle(), next.handle(), [0.0; 3])?;
                std::mem::swap(marker, next);
                self.average_marker(device)?;
            }
            launch!(device, "fluid.advect", cells, FluidHoldCellArgs {
                level: new.level.handle(), coord: new.coord.handle(),
                side_kind: new.side_kind.handle(), side_node: new.side_node.handle(),
                word: surface.word.handle(), old_level: old.level.handle(), old_coord: old.coord.handle(),
                old_parent: old.parent.handle(), old_child: old.child.handle(),
                old_around: old.around.handle(), old_side_kind: old.side_kind.handle(),
                old_side_node: old.side_node.handle(), old_word: self.surface.old_word.handle(),
                old_near: self.surface.old_near.handle(), guide: surface.guide(),
                hit_triangle: surface.hit_triangle.handle(), hit_place: surface.hit_place.handle(),
                triangle: surface.triangle.handle(), past: surface.past.handle(),
                pose: surface.pose.handle(), origin_x, origin_y, origin_z, size: settings.cell,
                value: old_value.span((HELD * old_stride) as usize, old_stride as usize),
                held: self.pressure.x.handle(), old_stride, root: old.root(),
                leaves: old.leaves, top: old.top, ratio: dt / self.held_dt,
            });
            std::mem::swap(&mut self.grid.value, &mut self.moved);
        }

        // The pockets of air, and the pressure of what a closed mesh holds from its
        // amount and volume.
        let medium = Medium {
            store: (settings.cell / (SOUND * dt)).powi(2),
            scale: settings.density * settings.cell.powi(3),
        };
        let found = self.pressure.pockets.find(
            device, &self.grid.blocks, &self.surface, frame, medium, dt,
        )?;
        if let Err(refusal) = found {
            return Ok(Err(self.say(device, refusal)?));
        }
        let pockets = &self.pressure.pockets;
        self.surface.close(
            device, &self.grid.blocks, pockets.pocket.handle(), pockets.part_of(),
            pockets.list.len() as u32, pockets.list.iter().any(|p| p.held.is_none()),
        )?;
        // No air is in a solid: what was carried or held there is none.
        device.run(REGION, |e| {
            let (solids, blocks) = (&self.pressure.pockets.solids, &self.grid.blocks);
            solids.encode_clear(e, blocks, self.grid.value.handle(), stride, CHANNELS)?;
            solids.encode_clear(e, blocks, self.pressure.x.handle(), stride, 1)
        })?;

        let value = self.grid.value.handle();
        self.emission.release(device, &self.grid.blocks, &self.surface, frame, value, stride)?;

        #[cfg(test)]
        if let Some(carried) = &mut self.carried_for_test {
            carried.resize(3 * stride as usize, 0.0);
            self.grid.value.read(device, 0, carried)?;
        }

        let (blocks, surface) = (&self.grid.blocks, &self.surface);
        self.vorticity.push(
            device, blocks, surface, value, stride, settings.cell, settings.vorticity, span,
        )?;

        // The pressure, with the surfaces' inertia in it, and the hair's.
        let blocks = &self.grid.blocks;
        let velocity = self.grid.value.handle();
        self.hair.load(
            device, blocks, &mut self.surface, &self.pressure.pockets.solids, frame, settings,
            velocity, stride, dt,
        )?;
        let full = self.pressure.pockets.solids.cells();
        let drag = self.hair.drag();
        self.surface.meet_the_air(device, blocks, full, drag, velocity, stride, medium.scale)?;
        self.pressure.prepare(device, blocks, &self.surface, medium)?;
        self.speed.size(device, self.surface.speeds(), label)?;
        let (surface, speed) = (&self.surface, self.speed.handle());
        // A pocket's own pressure has already acted when the solve starts, which
        // finds how the step changes it.
        let (pockets, hair) = (&self.pressure.pockets, &self.hair);
        // The speed the hair leaves the air, which is what slides past a sheet.
        let slowed = hair.slowed(surface, velocity);
        let slide = self.pressure.slide.handle();
        let slide_with = |e: &mut dyn Encoder, pockets: &Pockets, x: Handle, slide: Handle| {
            encode!(e, cells, FluidSlideCellArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                word: surface.word.handle(), cut: surface.cut.handle(),
                cut_face: surface.cut_face.handle(), face_record: surface.face_record.handle(),
                run: surface.run.handle(), hit_triangle: surface.hit_triangle.handle(),
                hit_place: surface.hit_place.handle(), hit_share: surface.hit_share.handle(),
                triangle: surface.triangle.handle(), pose: surface.pose.handle(),
                motion: surface.velocity.handle(), x, velocity: slowed,
                closed: surface.closed.handle(),
                slide, stride, tight: surface.tight as u32,
            });
            // A solid's inside has no air to slide.
            pockets.solids.encode_clear(e, blocks, slide, stride, 1)?;
            pockets.encode_even_slide(e, blocks, slide)
        };
        device.run(REGION, |e| {
            pockets.encode_level(e, blocks, self.pressure.x.handle())?;
            pockets.encode_lift(e, surface, surface.velocity.handle(), medium.scale)?;
            surface.encode_gather(e, surface.velocity.handle(), speed)?;
            encode!(e, cells, FluidInflowCellArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                word: surface.word.handle(), cut: surface.cut.handle(),
                cut_face: surface.cut_side(), speed, velocity,
                stored: self.pressure.x.handle(), b: self.pressure.b.handle(), stride,
                store: medium.store,
            });
            hair.encode_inflow(
                e, blocks, surface, velocity, stride, self.pressure.b.handle(),
            )?;
            pockets.encode_balance(
                e, surface, blocks, surface.velocity.handle(), speed, self.pressure.x.handle(),
                self.pressure.b.handle(), -1.0,
            )?;
            pockets.solids.encode_clear(e, blocks, self.pressure.b.handle(), stride, 1)?;
            if surface.faces == 0 {
                return Ok(());
            }
            // With no pressure to go by nothing slides, and the solve goes on with what
            // does. The other way round a closed shell would keep some of a sudden wind.
            if first {
                return encode_zero(e, slide, 4 * cells as usize);
            }
            slide_with(e, pockets, self.pressure.x.handle(), slide)?;
            encode!(e, cells, FluidSlideAddArgs { slide, b: self.pressure.b.handle() });
            Ok(())
        })?;
        let solved = if surface.faces == 0 {
            self.pressure.solve(device, blocks, surface, medium)?
        } else {
            self.pressure.solve_sliding(device, blocks, surface, medium, slide_with)?
        };
        if !solved.residual.is_finite() {
            return Ok(Err("the air's pressure solve did not stay finite".into()));
        }
        if solved.cut_short && settings.must_solve {
            return Ok(Err(format!(
                "the pressure solve stopped at its {} iterations with a relative residual of {:.1e}: \
                 raise Max Iterations, allow a larger residual or turn off Stop at the Limit",
                solved.iterations, solved.residual
            )));
        }
        self.moved.size(device, ((CHANNELS + 1) * stride) as usize, label)?;
        let pockets = &self.pressure.pockets;
        device.run(REGION, |e| {
            pockets.encode_push(e, surface, blocks, self.pressure.x.handle(), medium.scale)?;
            encode!(e, 3 * surface.free_vertices, FluidVertexSettleArgs {
                change: surface.change.handle(), velocity: surface.velocity.handle(),
            });
            surface.encode_gather(e, surface.velocity.handle(), speed)?;
            encode!(e, cells, FluidCorrectCellArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                word: surface.word.handle(), cut: surface.cut.handle(),
                cut_face: surface.cut_face.handle(), face_record: surface.face_record.handle(),
                run: surface.run.handle(), hit_triangle: surface.hit_triangle.handle(),
                hit_place: surface.hit_place.handle(), hit_share: surface.hit_share.handle(),
                triangle: surface.triangle.handle(), pose: surface.pose.handle(),
                motion: surface.velocity.handle(), speed, x: self.pressure.x.handle(),
                velocity: slowed, closed: surface.closed.handle(), corrected: self.moved.handle(), stride,
                faces: surface.faces, tight: surface.tight as u32,
            });
            hair.encode_correct(
                e, blocks, surface, velocity, stride, self.pressure.x.handle(),
                self.moved.handle(),
            )?;
            pockets.solids.encode_clear(e, blocks, self.moved.handle(), stride, 3)?;
            encode!(e, 3 * surface.free_vertices, FluidVertexSettleArgs {
                change: surface.lead.handle(), velocity: surface.change.handle(),
            });
            pockets.encode_lift(e, surface, surface.change.handle(), medium.scale)?;
            pockets.encode_raise(e, blocks, self.pressure.x.handle())
        })?;
        let friction = Friction {
            unit: settings.cell, dt, viscosity: VISCOSITY / settings.density,
            scale: medium.scale,
        };
        #[cfg(test)]
        let friction = match self.slippery {
            true => Friction { viscosity: 0.0, ..friction },
            false => friction,
        };
        let corrected = self.moved.handle();
        self.surface.rub(device, blocks, full, [corrected, velocity], stride, friction)?;
        let surface = &self.surface;
        device.run(REGION, |e| {
            self.rigids.encode_whole(e, surface.change.handle(), surface.free_vertices)?;
            encode_zero(e, self.kept.handle(), 4 * self.kept.len())?;
            encode!(e, surface.free_vertices, FluidVertexAccelerateArgs {
                source: self.source.handle(), change: surface.change.handle(),
                acceleration: coupling.acceleration, kept: self.kept.handle(),
                inverse_dt: 1.0 / dt,
            });
            hair.encode_push(
                e, settings, self.moved.handle(), stride, coupling.acceleration,
                self.kept.handle(), 1.0 / dt,
            )
        })?;
        // The pressure goes behind them.
        let word = std::mem::size_of::<f32>();
        device.copy(
            velocity, (HELD * stride) as usize * word, self.pressure.x.handle(), 0,
            cells as usize * word,
        )?;
        for &(from, nodes) in &blocks.inner {
            launch!(device, REGION, CELLS * nodes, FluidAverageCellArgs {
                child: blocks.child.handle(), value: velocity, stride,
                channels: CHANNELS + 1, first: from,
            });
        }
        self.fastest.size(device, blocks.leaves as usize, label)?;
        launch!(device, REGION, blocks.leaves, FluidSpeedNodeArgs {
            value: velocity, fastest: self.fastest.handle(), stride,
        });
        let speed = self.fold.max(device, REGION, self.fastest.handle(), blocks.leaves, 0.0)?;
        if !speed.is_finite() {
            return Ok(Err("the air's speed did not stay finite".into()));
        }
        self.steps += 1;
        self.reached = ahead + f64::from(span);
        self.held_dt = dt;
        let pockets = &self.pressure.pockets;
        let highest = pockets.list.iter().map(|p| self.pocket_pressure(p)).fold(0.0, f64::max);
        Ok(Ok(Report {
            cells, rebuilt, rough: self.rough, ease: self.ease, solved, speed, pockets: pockets.list.len() as u32,
            pocket_pressure: highest as f32,
        }))
    }

    /// The steps the last solve took on the cut cells alone.
    #[cfg(test)]
    pub(super) fn band_steps(&self) -> usize {
        self.pressure.band_steps()
    }

    /// Still air moving with the wind.
    unsafe fn fill_first<D: Device>(
        &mut self, device: &mut D, wind: [f32; 3],
    ) -> Result<(), Fault> {
        let cells = CELLS * self.grid.blocks.leaves;
        launch!(device, "fluid.step", cells, FluidStillCellArgs {
            value: self.grid.value.handle(), held: self.pressure.x.handle(),
            stride: self.grid.stride(), wind_x: wind[0], wind_y: wind[1], wind_z: wind[2],
        });
        Ok(())
    }

    /// Whether a surface came too near the edge of its fine cells, or it is time
    /// to look at the flow again.
    unsafe fn must_rebuild<D: Device>(&mut self, device: &mut D) -> Result<bool, Fault> {
        if self.steps % self.settings().rebuild_every == 0 {
            return Ok(true);
        }
        let built = self.built.handle();
        Ok(!(self.farthest(device, built)? < self.slack()))
    }

    /// The farthest a vertex is from an earlier pose, in finest cells.
    unsafe fn farthest<D: Device>(
        &mut self, device: &mut D, earlier: Handle,
    ) -> Result<f32, Fault> {
        let vertices = self.surface.free_vertices;
        launch!(device, "fluid.step", vertices, FluidVertexDriftArgs {
            pose: self.surface.pose.handle(), built: earlier,
            drifted: self.drifted.handle(), cell: self.frame().cell,
        });
        self.fold.max(device, "fluid.step", self.drifted.handle(), vertices, 0.0)
    }

    /// How many of the new cells the largest old cell beside a sheet was across, or
    /// 0 where none got smaller.
    unsafe fn refined<D: Device>(&mut self, device: &mut D) -> Result<f32, Fault> {
        let (new, old) = (&self.grid.blocks, &self.last);
        self.loss.size(device, new.leaves as usize, AllocLabel("fluid.refine"))?;
        launch!(device, "fluid.refine", new.leaves, FluidLevelGainArgs {
            level: new.level.handle(), coord: new.coord.handle(),
            near_sheet: self.surface.near_sheet.handle(), old_child: old.child.handle(),
            gain: self.loss.handle(), root: old.root(), leaves: old.leaves, top: old.top,
        });
        let score = self.loss.handle();
        let levels = self.fold.max(device, "fluid.refine", score, new.leaves, 0.0)?;
        Ok(if levels > 0.0 { levels.exp2() } else { 0.0 })
    }

    /// How far a surface may go before the grid follows, in finest cells.
    fn slack(&self) -> f32 {
        (self.settings().margin - BESIDE).min(DRIFT) * (1u32 << self.rough) as f32
    }

    /// The coarsest level the settings allow. Its blocks alone may not take more
    /// than half the budget.
    fn coarsest(&self) -> u32 {
        let settings = self.settings();
        let mut level = (settings.levels.max(1) - 1).min(self.top);
        while level < self.top
            && 1u64 << (3 * (self.top - level)) > u64::from(settings.max_cells / CELLS / 2)
        {
            level += 1;
        }
        level
    }

    /// Give the surfaces cells `rough` levels coarser than the finest.
    fn roughen(&mut self, device: &mut impl Device, rough: u32) -> Result<(), Fault> {
        self.rough = rough;
        self.surface.average_by(device, (1u32 << (2 * rough)) as f32)
    }

    /// Build the grid the surfaces and the flow need now. The tree before stays in
    /// `last` and its fields in `grid.value` for the trace to read.
    ///
    /// THE BUDGET takes from the flow first, where it loses least by it, a little a
    /// look as the grid fills up. When the surfaces' own cells do not fit, all of
    /// them become a level coarser together: a sheet that crossed a level change
    /// would leak there.
    unsafe fn rebuild<D: Device>(
        &mut self,
        device: &mut D,
        first: bool,
    ) -> Result<Result<(), String>, Fault> {
        let max_leaves = (self.settings().max_cells / CELLS).max(1);
        std::mem::swap(&mut self.grid.blocks, &mut self.last);
        let leaves = if first { 0 } else { self.last.leaves };
        self.measure(device, leaves)?;
        let past = self.surface.past.handle();
        let step = if first { 0.0 } else { self.farthest(device, past)? };
        // Finer again when eight times the cells would fit.
        if self.rough > 0 && self.ease == 1.0 && 8 * leaves < max_leaves {
            self.roughen(device, self.rough - 1)?;
        }
        let mut raise = 1.25f32;
        while !self.ask_and_build(device, leaves, step, max_leaves)? {
            if leaves > 0 && self.ease.is_finite() {
                self.ease = if raise < 1.0e4 { self.ease * raise } else { f32::INFINITY };
                raise *= raise;
            } else if self.rough + 1 < self.top {
                self.roughen(device, self.rough + 1)?;
                (self.ease, raise) = (1.0, 1.25);
            } else {
                return Ok(Err(format!(
                    "the surfaces, colliders and emitters do not fit in the {} cells allowed at any cell \
                     size: raise Max Cells",
                    self.settings().max_cells
                )));
            }
        }
        let full = self.grid.blocks.leaves as f32 / max_leaves as f32;
        if full > FULL {
            self.ease *= EASE;
        } else if full < ROOMY {
            self.ease = (self.ease / EASE).max(1.0);
        }
        // Four levels coarser is as much as a grid needs to start back from.
        self.ease = self.ease.min(256.0);
        if first {
            let values = ((CHANNELS + 1) * self.grid.stride()) as usize;
            self.grid.value.size(device, values, AllocLabel("fluid.air"))?;
        }
        self.built.copy_from(device, &self.surface.pose)?;
        Ok(Ok(()))
    }

    /// What each leaf of the last tree loses by its cell size, and its mean velocity.
    unsafe fn measure<D: Device>(&mut self, device: &mut D, leaves: u32) -> Result<(), Fault> {
        const REGION: &str = "fluid.refine";
        let label = AllocLabel("fluid.refine");
        let (wind, stride) = (self.settings().wind, CELLS * self.last.nodes);
        self.loss.size(device, leaves as usize + 1, label)?;
        self.mean.size(device, 3 * leaves as usize + 1, label)?;
        // Every fold of the leaves' speeds, one behind the other.
        self.typical.size(device, (leaves + leaves / 32 + 8) as usize, label)?;
        // The step's second buffer of fields is free until the trace.
        let lines = CELLS / 8 * leaves;
        self.moved.size(device, 4 * lines as usize + 1, label)?;
        let (value, held) = (self.grid.value.handle(), self.moved.handle());
        // A tenth of the speed of a fall through one block is still air.
        let still = 0.1 * (9.8 * 8.0 * self.frame().cell).sqrt();
        device.run(REGION, |e| {
            encode!(e, lines, FluidLineTypicalArgs {
                value, lines: held, stride, wind_x: wind[0], wind_y: wind[1], wind_z: wind[2],
            });
            encode!(e, leaves, FluidLeafTypicalArgs {
                lines: held, typical: self.typical.handle(), mean: self.mean.handle(),
            });
            let (mut at, mut total) = (0, leaves);
            while total > 1 {
                let folded = total.div_ceil(64);
                encode!(e, folded, FluidMostBlockArgs {
                    input: self.typical.span(at as usize, total as usize),
                    output: self.typical.span((at + total) as usize, folded as usize),
                    total,
                });
                (at, total) = (at + total, folded);
            }
            encode!(e, lines, FluidLineLossArgs {
                word: self.surface.word.handle(), around: self.last.around.handle(), value,
                lines: held, stride,
            });
            encode!(e, leaves, FluidLeafLossArgs {
                lines: held, scale: self.typical.span(at as usize, 1),
                loss: self.loss.handle(), still,
            });
            Ok(())
        })?;
        let (frame, bar) = (self.frame(), LOSS / self.settings().detail);
        self.hair.ask(device, &self.last, frame, self.loss.handle(), self.mean.handle(), bar)
    }

    /// Ask for the blocks at the present ease and roughness, and build their tree.
    /// `step` is how far a surface came in this step, in finest cells: the cells it
    /// passed are traced from beside it, so they are fine too.
    unsafe fn ask_and_build<D: Device>(
        &mut self, device: &mut D, leaves: u32, step: f32, max_leaves: u32,
    ) -> Result<bool, Fault> {
        const REGION: &str = "fluid.refine";
        let label = AllocLabel("fluid.refine");
        let (settings, frame, top, scale) = (self.settings(), self.frame(), self.top, self.rough);
        let [origin_x, origin_y, origin_z] = frame.origin;
        let cell = frame.cell;
        let size = (1u32 << scale) as f32;
        let margin = (settings.margin * size).max(step.min(64.0) + BESIDE * size);
        let triangles = self.surface.free_triangles;
        launch!(device, REGION, triangles, FluidTriangleAskCountArgs {
            triangle: self.surface.triangle.handle(), pose: self.surface.pose.handle(),
            asks: self.asks.handle(), origin_x, origin_y, origin_z, cell, margin, top, scale,
        });
        self.scan.exclusive(device, REGION, self.asks.handle(), triangles)?;
        let asked = if triangles == 0 {
            0
        } else {
            self.asks.read_one(device, triangles as usize)?
        };
        let emitting = self.emission.ask(device, frame, top, margin, scale)?;
        let coarsest = self.coarsest().max(scale);
        let even = if coarsest < top { 1u32 << (3 * (top - 1 - coarsest)) } else { 0 };
        let mut requests = 8 * leaves;
        let even_from = requests;
        requests += even;
        let walls_from = requests;
        requests += self.walls.count;
        #[cfg(test)]
        let forced_from = requests;
        #[cfg(test)]
        {
            requests += self.forced.len() as u32 / 2;
        }
        // Past here every request is for a finest block, unless the surfaces are coarser.
        let mixed = requests;
        let surface_from = requests;
        requests += asked;
        let emitters_from = requests;
        requests += emitting;
        self.request.size(device, 2 * requests as usize + 2, label)?;
        let request = self.request.handle();
        #[cfg(test)]
        self.request.write(device, 2 * forced_from as usize, &self.forced)?;
        self.emission.fill_asks(device, frame, top, margin, scale, request, emitters_from)?;
        self.walls.ask(device, &mut self.request, walls_from, scale)?;
        device.run(REGION, |e| {
            encode!(e, triangles, FluidTriangleAskFillArgs {
                triangle: self.surface.triangle.handle(), pose: self.surface.pose.handle(),
                asks: self.asks.handle(), request, first: surface_from, origin_x, origin_y,
                origin_z, cell, margin, top, scale,
            });
            encode!(e, even, FluidEvenAskArgs { request, first: even_from, scale: coarsest });
            encode!(e, 8 * leaves, FluidLeafAskArgs {
                level: self.last.level.handle(), coord: self.last.coord.handle(),
                mean: self.mean.handle(), loss: self.loss.handle(), request,
                bar: LOSS / settings.detail * self.ease,
                ahead: settings.rebuild_every as f32 * self.held_dt / cell, least: scale, top,
            });
            Ok(())
        })?;
        let mixed = if scale == 0 { mixed } else { requests };
        self.grid.blocks.build(device, top, request, requests, mixed, max_leaves)
    }

    #[cfg(test)]
    pub(super) fn settings_for_edit(&mut self) -> &mut Settings {
        self.settings.as_mut().unwrap()
    }

    #[cfg(test)]
    pub(super) fn retune_for_test(&mut self, detail: f32, margin: f32) {
        let settings = self.settings.as_mut().unwrap();
        (settings.detail, settings.margin) = (detail, margin);
    }

    #[cfg(test)]
    pub(super) fn settings_for_test(&self) -> Settings {
        self.settings()
    }

    /// The domain's middle in finest blocks.
    #[cfg(test)]
    pub(super) fn half_blocks(&self) -> i32 {
        (1 << self.top) / 2
    }

    #[cfg(test)]
    pub(super) fn rounds(&self) -> u32 {
        self.pressure.pockets.rounds
    }

    /// Put amounts of a marker into the leaf cells.
    #[cfg(test)]
    pub(super) fn mark(&mut self, device: &mut impl Device, kind: usize, data: &[f32]) {
        let (label, stride) = (AllocLabel("test"), self.grid.stride() as usize);
        let [marker, _] = self.marker.get_or_insert_with(Default::default);
        if marker.len() < 3 * stride {
            marker.size(device, 3 * stride, label).unwrap();
            device.fill_zero(marker.handle(), 12 * stride).unwrap();
        }
        marker.write(device, kind * stride, data).unwrap();
        self.average_marker(device).unwrap();
    }

    /// The marker's amounts, three for every cell of the tree's nodes as the velocity
    /// is, or none where no test put any.
    #[cfg(test)]
    pub(super) fn marked(&self, device: &mut impl Device) -> Vec<f32> {
        let mut out = vec![0.0; 3 * self.grid.stride() as usize];
        if let Some([marker, _]) = &self.marker {
            marker.read(device, 0, &mut out).unwrap();
        }
        out
    }

    /// Bring the marker of the leaves to the blocks over them.
    #[cfg(test)]
    fn average_marker<D: Device>(&self, device: &mut D) -> Result<(), Fault> {
        let (blocks, stride) = (&self.grid.blocks, self.grid.stride());
        let Some([marker, _]) = &self.marker else { return Ok(()) };
        for &(from, nodes) in &blocks.inner {
            // Safety: the marker holds three values for each cell of the tree.
            unsafe {
                launch!(device, "test", CELLS * nodes, FluidAverageCellArgs {
                    child: blocks.child.handle(), value: marker.handle(), stride, channels: 3,
                    first: from,
                });
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn fill_for_test(&mut self, device: &mut impl Device, first: usize, data: &[f32]) {
        self.grid.value.write(device, first, data).unwrap();
    }
}
