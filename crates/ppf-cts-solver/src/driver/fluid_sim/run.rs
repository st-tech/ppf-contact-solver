// File: fluid_sim/run.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The scene's fluid sims in the solver's run: made from the session's inputs,
//! stepped with the solver, and handed to its frames and checkpoints.

use ppf_cts_compute::{AllocLabel, Buffer, Device, Handle};

use super::super::scene::{slice, Fatal, FatalResult};
use super::air::{Air, Coupling, Saved, Settings};
use super::emission::Emission;
use super::hair::{strands_of, Segment};
use super::solids::{material_sides, Rigid};
use super::walls::Mesh;
use crate::data::DataSet;
use super::pressure::Effort;
use crate::fluid_sim::{FluidSimData, NO_SIM};
use crate::fluid_sim_frame::{SimFrame, Work};

struct Sim {
    name: String,
    /// As authored, for the frame's header.
    cell: f64,
    wind: [f32; 3],
    air: Air,
    /// Levels its surfaces are coarser than asked for, as last logged.
    rough: u32,
    /// Since the last frame, with the seconds summed over its steps.
    work: Work,
    steps: u32,
    /// Whether a solve cut short has been logged.
    warned: bool,
}

/// Every fluid sim of the scene. They do not see each other.
#[derive(Default)]
pub struct Sims {
    sims: Vec<Sim>,
    /// Over the solver's vertices: 1 where a sim's air meets the surface.
    coupled: Buffer<u32>,
    world_scaling: f32,
    /// Where the air is on the scene's clock.
    time: f64,
}

/// What a step did over all the sims, for the log.
#[derive(Clone, Copy, Debug, Default)]
pub struct Done {
    pub iterations: u32,
    pub residual: f32,
    pub blocks: u64,
    pub cells: u64,
    pub speed: f32,
    pub pockets: u32,
    pub pocket_pressure: f32,
}

/// The air of every sim as a checkpoint carries it (`fluidstate_<N>.bin`).
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SavedSims {
    time: f64,
    /// By the sims' names, in the scene's order.
    sims: Vec<(String, Saved)>,
}

/// What the file starts with, and the version behind it.
const MAGIC: &[u8; 8] = b"PPFAIRCP";
const VERSION: u32 = 2;

impl SavedSims {
    /// The bytes of the checkpoint's file.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = [&MAGIC[..], &VERSION.to_le_bytes()].concat();
        bincode::serialize_into(&mut out, self).expect("the air is plain numbers");
        out
    }

    /// The air of a checkpoint's file, or why it is not read.
    pub fn decode(bytes: &[u8]) -> Result<SavedSims, String> {
        // Version 1 had no head.
        let Some((version, body)) =
            bytes.strip_prefix(MAGIC).and_then(|rest| rest.split_first_chunk::<4>())
        else {
            return Err("it is of version 1, whose air had smoke and heat, or cut short".into());
        };
        match u32::from_le_bytes(*version) {
            VERSION => bincode::deserialize(body).map_err(|e| format!("it is cut short: {e}")),
            other => Err(format!("it is of version {other}, and this solver reads {VERSION}")),
        }
    }
}

/// Which sim each vertex of `element` names, when they name one and the same.
fn shared(vertex_sim: &[u32], element: &[u32]) -> Option<usize> {
    let sim = vertex_sim[element[0] as usize];
    (sim != NO_SIM && element.iter().all(|&v| vertex_sim[v as usize] == sim)).then_some(sim as usize)
}

impl Sims {
    /// The empty table of a scene with no sim, which the drag's record names.
    pub fn allocate(&mut self, device: &mut impl Device) -> FatalResult<()> {
        if self.is_empty() {
            self.coupled.size(device, 0, AllocLabel("fluid.coupled"))?;
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.sims.is_empty()
    }

    /// Over the solver's vertices, whether the scene's own air leaves one alone.
    pub fn coupled(&self) -> Handle {
        self.coupled.handle()
    }

    #[cfg(test)]
    pub fn coupled_for_test(&self, device: &mut impl Device) -> Vec<u32> {
        let mut out = vec![0; self.coupled.len()];
        self.coupled.read(device, 0, &mut out).unwrap();
        out
    }

    /// Take the session's sims. `rest` holds the solver's vertices as the scene
    /// places them, which a resumed run is given too, so that its grid lies where
    /// the first run's did.
    ///
    /// # Safety
    /// `scene` must be live.
    pub unsafe fn install(
        &mut self,
        device: &mut impl Device,
        scene: &DataSet,
        rest: &[[f32; 3]],
        data: &FluidSimData,
        world_scaling: f32,
    ) -> FatalResult<()> {
        let refuse = |sim: usize, why: String| {
            Err(Fatal::invariant(format!("fluid simulator {:?}: {why}", data.sims[sim].name)))
        };
        let of = &data.vertex_sim;
        // Grains have no surface for the air to meet.
        let grain = slice(&scene.grain_inv_inertia).iter().zip(of);
        if let Some((_, &sim)) = grain.into_iter().find(|(&g, &sim)| g > 0.0 && sim != NO_SIM) {
            return refuse(sim as usize, "sand cannot take part in it".into());
        }

        let mut triangles = vec![Vec::new(); data.sims.len()];
        let mut coupled = vec![0u32; rest.len()];
        for face in slice(&scene.mesh.mesh.face) {
            let face = [face[0], face[1], face[2]];
            if let Some(sim) = shared(of, &face) {
                triangles[sim].push(face);
                for v in face {
                    coupled[v as usize] = 1;
                }
            }
        }
        let mut segments = vec![Vec::new(); data.sims.len()];
        let edges = slice(&scene.mesh.mesh.edge).iter().zip(slice(&scene.prop.edge));
        for (edge, prop) in edges.take(scene.rod_count as usize) {
            let ends = [edge[0], edge[1]];
            let Some(sim) = shared(of, &ends) else { continue };
            // An end may be welded to a vertex of another object, which has none.
            let thick = ends.map(|v| data.strand_diameter[v as usize]).into_iter().fold(0.0, f32::max);
            if !(thick > 0.0 && prop.initial_length > 0.0) {
                return refuse(sim, format!("the rod at vertex {} has no strand diameter or no length", ends[0]));
            }
            let line = f64::from(prop.mass) / f64::from(prop.initial_length);
            segments[sim].push(Segment {
                ends, length: prop.initial_length, thick,
                strands: strands_of(line, f64::from(thick)) as f32,
            });
            for v in ends {
                coupled[v as usize] = 1;
            }
        }
        // The collision mesh holds the static colliders at rest.
        let mesh = &scene.constraint.mesh;
        let still: Vec<[f32; 3]> = slice(&mesh.vertex).iter().map(|p| [p[0], p[1], p[2]]).collect();
        let mut walls = vec![Vec::new(); data.sims.len()];
        for face in slice(&mesh.face) {
            let face = [face[0], face[1], face[2]];
            if let Some(sim) = shared(&data.collision_vertex_sim, &face) {
                walls[sim].push(face);
            }
        }
        self.world_scaling = world_scaling;
        self.sims.clear();
        for (index, (sim, triangles)) in data.sims.iter().zip(&triangles).enumerate() {
            // THE BOX OF EVERYTHING THAT MOVES IN IT at the start, and of the
            // emitters' ways. The walls' own box where nothing does.
            let mut bounds = Emission::reach(&sim.emitters, f64::from(world_scaling));
            let hair = segments[index].iter().flat_map(|s: &Segment| s.ends);
            let movers = triangles.iter().flatten().copied().chain(hair).map(|v| rest[v as usize]);
            let walls_only =
                bounds.is_none() && triangles.is_empty() && segments[index].is_empty();
            let fixed = walls[index].iter().flatten().map(|&v| still[v as usize]);
            for x in movers.chain(fixed.filter(|_| walls_only)) {
                let (low, high) = bounds.unwrap_or((x, x));
                bounds = Some((
                    [0, 1, 2].map(|k| low[k].min(x[k])),
                    [0, 1, 2].map(|k| high[k].max(x[k])),
                ));
            }
            let settings = Settings {
                cell: (sim.cell_size * f64::from(world_scaling)) as f32,
                max_cells: sim.max_cells,
                density: sim.air_density,
                wind: sim.wind.map(|v| v * world_scaling),
                vorticity: sim.vorticity,
                detail: sim.detail,
                margin: sim.surface_cells as f32,
                levels: sim.levels,
                rebuild_every: sim.rebuild_every,
                effort: Effort {
                    relative: sim.residual,
                    absolute: sim.residual_speed * world_scaling,
                    most: sim.max_iterations,
                    sweeps: sim.sweeps,
                },
                must_solve: sim.stop_unsolved,
                pushes: sim.two_way,
            };
            if !(settings.cell >= f32::MIN_POSITIVE && settings.cell.is_finite())
                || settings.wind.iter().any(|v| !v.is_finite())
            {
                return refuse(index, "its cell size or wind is out of range after World Scaling".into());
            }
            let mut air = Air::default();
            let mesh = Mesh { points: &still, triangles: &walls[index] };
            air.install(device, settings, triangles, rest, mesh, bounds.unwrap_or_default())?;
            air.install_hair(device, &segments[index])?;
            let tets = slice(&scene.mesh.mesh.tet).iter().map(|t| [t[0], t[1], t[2], t[3]]);
            let mut sides = material_sides(triangles, tets, rest);
            let (list, mut rigid) = (slice(&scene.pdrd_vert_list), Vec::new());
            for body in slice(&scene.prop.pdrd_body) {
                let from = body.vertex_start as usize;
                let own = &list[from..from + body.vertex_count as usize];
                if !own.iter().any(|&v| of[v as usize] == index as u32) {
                    continue;
                }
                let (one, material) = Rigid::new(own, triangles, rest);
                sides.iter_mut().zip(material).for_each(|(side, m)| *side |= m);
                rigid.push(one);
            }
            air.fill_solids(device, &sides, &rigid)?;
            air.emission.install(device, &sim.emitters, f64::from(world_scaling))?;
            self.sims.push(Sim {
                name: sim.name.clone(), cell: sim.cell_size, wind: sim.wind, air, rough: 0,
                work: Work::default(), steps: 0, warned: false,
            });
        }
        self.coupled.size(device, coupled.len(), AllocLabel("fluid.coupled"))?;
        Ok(self.coupled.write(device, 0, &coupled)?)
    }

    /// Step every sim from `time` on the scene's clock, which runs `playback`
    /// times slower than the solver's.
    ///
    /// # Safety
    /// `coupling`'s handles must name the live arrays of the scene installed.
    pub unsafe fn step<D: Device>(
        &mut self,
        device: &mut D,
        coupling: Coupling,
        time: f64,
        playback: f32,
    ) -> FatalResult<Done> {
        let mut done = Done::default();
        for sim in &mut self.sims {
            let started = std::time::Instant::now();
            let report = sim.air.step(device, coupling)?.map_err(|why| {
                Fatal::invariant(format!("fluid simulator {:?}: {why}", sim.name))
            })?;
            if report.rough != sim.rough {
                sim.rough = report.rough;
                ::log::info!(
                    "fluid simulator {:?}: cells of {} m at the surfaces{}",
                    sim.name,
                    sim.cell * f64::from(1u32 << sim.rough),
                    if sim.rough > 0 { ", since finer ones do not fit in Max Cells" } else { "" }
                );
            }
            let (solved, work) = (report.solved, &mut sim.work);
            if solved.cut_short && !sim.warned {
                sim.warned = true;
                ::log::warn!(
                    "fluid simulator {:?}: the pressure solve stopped at its {} iterations with a \
                     relative residual of {:.1e}. Later ones are counted in the frames' files",
                    sim.name, solved.iterations, solved.residual
                );
            }
            work.last_iterations = solved.iterations;
            work.most_iterations = work.most_iterations.max(solved.iterations);
            work.last_residual = solved.residual;
            work.most_residual = work.most_residual.max(solved.residual);
            work.cut_short += u32::from(solved.cut_short);
            work.blocks = report.cells / super::CELLS;
            work.seconds += started.elapsed().as_secs_f32();
            sim.steps += 1;
            done.iterations = done.iterations.max(report.solved.iterations);
            done.residual = done.residual.max(report.solved.residual);
            done.blocks += u64::from(report.cells / super::CELLS);
            done.cells += u64::from(report.cells);
            done.speed = done.speed.max(report.speed);
            done.pockets += report.pockets;
            done.pocket_pressure = done.pocket_pressure.max(report.pocket_pressure);
            // Every sim keeps the same clock.
            self.time = time + sim.air.reached() / f64::from(playback);
        }
        Ok(done)
    }

    /// The air as it now is, in scene units, for a frame's file.
    pub fn frames(&mut self, device: &mut impl Device) -> FatalResult<Vec<SimFrame>> {
        let mut out = Vec::with_capacity(self.sims.len());
        for (index, sim) in self.sims.iter_mut().enumerate() {
            let mut work = std::mem::take(&mut sim.work);
            work.seconds /= std::mem::take(&mut sim.steps).max(1) as f32;
            out.push(SimFrame {
                work,
                sim_index: index as u32,
                cell: sim.cell,
                time: self.time,
                wind: sim.wind,
                ..sim.air.seen(device, self.world_scaling)?
            });
        }
        Ok(out)
    }

    /// The air as it now is, for a checkpoint.
    pub fn save(&self, device: &mut impl Device) -> FatalResult<SavedSims> {
        let mut sims = Vec::with_capacity(self.sims.len());
        for sim in &self.sims {
            sims.push((sim.name.clone(), sim.air.save(device)?));
        }
        Ok(SavedSims { time: self.time, sims })
    }

    /// Go on from a checkpoint's air, once the scene's sims are installed.
    pub fn restore(&mut self, device: &mut impl Device, saved: &SavedSims) -> FatalResult<()> {
        let names = |sims: Vec<&String>| format!("{sims:?}");
        let (ours, theirs) = (
            names(self.sims.iter().map(|s| &s.name).collect()),
            names(saved.sims.iter().map(|s| &s.0).collect()),
        );
        if ours != theirs {
            return Err(Fatal::invariant(format!(
                "the checkpoint holds the air of {theirs} and the scene has {ours}"
            )));
        }
        for (sim, (name, air)) in self.sims.iter_mut().zip(&saved.sims) {
            sim.air
                .restore(device, air)?
                .map_err(|why| Fatal::invariant(format!("fluid simulator {name:?}: {why}")))?;
        }
        self.time = saved.time;
        Ok(())
    }
}
