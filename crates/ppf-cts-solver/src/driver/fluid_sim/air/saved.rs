// File: fluid_sim/air/saved.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! What of a sim's air leaves the device: a frame for the viewer, and all of it
//! for a checkpoint.

use ppf_cts_compute::{AllocLabel, Buffer, Device, Fault};
use rayon::prelude::*;

use super::{Air, CHANNELS, HELD};
use crate::driver::fluid_sim::pockets::SavedPockets;
use crate::driver::fluid_sim::CELLS;
use crate::fluid_sim_frame::SimFrame;

/// A block is left out of a frame when all of it is under this share of the
/// frame's largest: what a half float, which the file holds, rounds away there.
const UNSEEN: f32 = 1.0 / 2048.0;

const BLOCK: usize = CELLS as usize;

/// One sim's air as a checkpoint carries it: everything a step reads of the
/// steps before it. What follows from this and from the scene is made again.
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Saved {
    cell: f32,
    origin: [f32; 3],
    top: u32,
    steps: u32,
    reached: f64,
    held_dt: f32,
    ease: f32,
    rough: u32,
    /// The leaves, a level and three coordinates each.
    level: Vec<u32>,
    coord: Vec<u32>,
    /// Every channel of every node, and the held pressure.
    value: Vec<f32>,
    /// Over the surface's vertices.
    pose: Vec<f32>,
    built: Vec<f32>,
    last_velocity: Vec<f32>,
    drift: Vec<f32>,
    /// Over the solver's vertices.
    kept: Vec<f32>,
    /// Over the hair's vertices.
    hair: Vec<f32>,
    /// The pockets of air, and the air that closed meshes hold.
    pockets: SavedPockets,
    /// Where the emitters were when the tree was built.
    emitters: Vec<Option<[[f64; 3]; 8]>>,
}

fn all<T: ppf_cts_compute::Pod + Default + Clone>(
    device: &mut impl Device,
    buffer: &Buffer<T>,
    count: usize,
) -> Result<Vec<T>, Fault> {
    let mut out = vec![T::default(); count];
    if count > 0 {
        buffer.read(device, 0, &mut out)?;
    }
    Ok(out)
}

/// A block's place as the tree's requests name it, `fluid_key` in the kernels.
fn key(at: &[u32]) -> u32 {
    (0..30).map(|bit| (at[bit % 3] >> (bit / 3) & 1) << bit).sum()
}

impl Air {
    /// The air as the frame's file holds it, in units `scale` times smaller than
    /// the solver's. The caller names the sim, its cell, its wind and the time.
    pub fn seen(&self, device: &mut impl Device, scale: f32) -> Result<SimFrame, Fault> {
        let (settings, frame) = (self.settings(), self.frame.expect("an installed air"));
        let mut out = SimFrame {
            origin: frame.origin.map(|v| f64::from(v) / f64::from(scale)),
            ..SimFrame::default()
        };
        if self.steps == 0 {
            // Still air everywhere, which is what lies outside every block.
            return Ok(out);
        }
        let blocks = &self.grid.blocks;
        let leaves = blocks.leaves as usize;
        let level = all(device, &blocks.level, leaves)?;
        let coord = all(device, &blocks.coord, 3 * leaves)?;
        let stride = self.grid.stride() as usize;
        let mut channel = Vec::with_capacity(HELD as usize + 1);
        for c in 0..=HELD as usize {
            let mut values = vec![0.0f32; BLOCK * leaves];
            self.grid.value.read(device, c * stride, &mut values)?;
            channel.push(values);
        }
        // How far each leaf's flow is from the air outside.
        let away: Vec<f32> = (0..leaves)
            .into_par_iter()
            .map(|n| {
                let cells = BLOCK * n..BLOCK * (n + 1);
                settings.wind.iter().zip(&channel).fold(0.0f32, |most, (wind, along)| {
                    along[cells.clone()].iter().fold(most, |most, v| most.max((v - wind).abs()))
                })
            })
            .collect();
        let largest = away.iter().copied().fold(0.0, f32::max);
        let seen: Vec<usize> = (0..leaves).filter(|&n| away[n] > UNSEEN * largest).collect();
        out.blocks = seen
            .iter()
            .map(|&n| {
                let at = |k: usize| coord[3 * n + k] as i32;
                [at(0), at(1), at(2), level[n] as i32]
            })
            .collect();
        let gather = |channels: &[usize], by: f32| -> Vec<f32> {
            seen.iter()
                .flat_map(|&n| channels.iter().map(move |&c| (n, c)))
                .flat_map(|(n, c)| &channel[c][BLOCK * n..BLOCK * (n + 1)])
                .map(|v| v * by)
                .collect()
        };
        out.velocity = gather(&[0, 1, 2], 1.0 / scale);
        // The solve's unknown is what the pressure does to the velocity over a
        // step and a finest cell.
        out.pressure = gather(&[HELD as usize], settings.density * frame.cell / self.held_dt);
        Ok(out)
    }

    /// All of the air, for a checkpoint.
    pub fn save(&self, device: &mut impl Device) -> Result<Saved, Fault> {
        let frame = self.frame.expect("an installed air");
        let mut out = Saved {
            cell: frame.cell,
            origin: frame.origin,
            top: self.top,
            steps: self.steps,
            reached: self.reached,
            held_dt: self.held_dt,
            ease: self.ease,
            rough: self.rough,
            ..Saved::default()
        };
        if self.steps == 0 {
            return Ok(out);
        }
        let blocks = &self.grid.blocks;
        let leaves = blocks.leaves as usize;
        let floats = 3 * self.surface.vertices as usize;
        out.level = all(device, &blocks.level, leaves)?;
        out.coord = all(device, &blocks.coord, 3 * leaves)?;
        out.value =
            all(device, &self.grid.value, (CHANNELS as usize + 1) * self.grid.stride() as usize)?;
        out.pose = all(device, &self.surface.pose, floats)?;
        out.built = all(device, &self.built, floats)?;
        out.last_velocity = all(device, &self.last_velocity, floats)?;
        out.drift = all(device, &self.drift, floats)?;
        out.kept = all(device, &self.kept, self.kept.len())?;
        out.hair = self.hair.save(device)?;
        out.pockets = self.pressure.pockets.save(device)?;
        out.emitters = self.emission.built();
        Ok(out)
    }

    /// Go on from a checkpoint's air, on an air just installed. The inner error
    /// says why it is not this scene's.
    pub fn restore(
        &mut self,
        device: &mut impl Device,
        saved: &Saved,
    ) -> Result<Result<(), String>, Fault> {
        let frame = self.frame.expect("an installed air");
        if (saved.cell, saved.origin, saved.top) != (frame.cell, frame.origin, self.top) {
            return Ok(Err(
                "its cell size, or the scene around it, is not what the checkpoint was made with"
                    .into(),
            ));
        }
        if saved.steps == 0 {
            return Ok(Ok(()));
        }
        let leaves = saved.level.len();
        let floats = 3 * self.surface.vertices as usize;
        let per_vertex = [&saved.pose, &saved.built, &saved.last_velocity, &saved.drift];
        if leaves == 0
            || saved.coord.len() != 3 * leaves
            || per_vertex.iter().any(|v| v.len() != floats)
            || saved.kept.len() != self.kept.len()
            || !self.emission.restore(&saved.emitters)
            || !self.hair.restore(device, &saved.hair)?
        {
            return Ok(Err("the objects and emitters in it are not the checkpoint's".into()));
        }
        // The tree is the coarsest that has the checkpoint's leaves, and the
        // order of its nodes follows from their places.
        let words: Vec<u32> = saved
            .level
            .iter()
            .zip(saved.coord.chunks_exact(3))
            .flat_map(|(&level, at)| [level, key(at)])
            .collect();
        let label = AllocLabel("fluid.air");
        self.request.size(device, words.len(), label)?;
        self.request.write(device, 0, &words)?;
        // Safety: `request` holds two words a leaf.
        let fits = unsafe {
            self.grid.blocks.build(
                device, self.top, self.request.handle(), leaves as u32, leaves as u32,
                leaves as u32,
            )
        }?;
        let blocks = &self.grid.blocks;
        let values = (CHANNELS as usize + 1) * BLOCK * blocks.nodes as usize;
        if !fits
            || blocks.leaves as usize != leaves
            || saved.value.len() != values
            || all(device, &blocks.level, leaves)? != saved.level
            || all(device, &blocks.coord, 3 * leaves)? != saved.coord
        {
            return Ok(Err("the checkpoint's blocks are not the leaves of a tree".into()));
        }
        self.grid.value.size(device, values, label)?;
        self.grid.value.write(device, 0, &saved.value)?;
        if floats > 0 {
            for (buffer, values) in [
                &mut self.surface.pose, &mut self.built, &mut self.last_velocity,
                &mut self.drift,
            ]
            .into_iter()
            .zip(per_vertex)
            {
                buffer.write(device, 0, values)?;
            }
        }
        self.kept.write(device, 0, &saved.kept)?;
        // The faces the surface blocked in the last step, which the next trace reads.
        // Safety: the tree was just built.
        unsafe { self.surface.cut(device, &self.grid.blocks, frame) }?;
        // Safety: the surface was just cut on this tree.
        let same = unsafe {
            self.pressure.pockets.restore(
                device, &self.grid.blocks, &self.surface, frame, &saved.pockets,
            )
        }?;
        if !same {
            return Ok(Err("its sealed pockets of air are not the checkpoint's".into()));
        }
        self.steps = saved.steps;
        self.reached = saved.reached;
        self.held_dt = saved.held_dt;
        self.ease = saved.ease;
        self.roughen(device, saved.rough)?;
        Ok(Ok(()))
    }
}
