// File: fluid_sim/band.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The cut cells alone, solved with the true coupling before and after the
//! multigrid cycle. `fluid_band.kernel.cpp` says what this takes out that the
//! cycle cannot.

use ppf_cts_compute::{AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::super::reduce::DeviceFold;
use super::blocks::Blocks;
use super::pressure::Medium;
use super::surface::Surface;
use super::CELLS;

/// Below this share of a row the surface's give is a small change of it, which
/// conjugate gradients take in without help.
const LIGHT: f32 = 0.25;
/// The most steps, enough for a surface a thousand times lighter than the air
/// beside it.
const MOST_STEPS: usize = 16;

#[derive(Debug, Default)]
pub struct Band {
    cells: u32,
    /// Each step's part of the last step and of the scaled rest.
    steps: Vec<(f32, f32)>,
    cell: Buffer<u32>,
    scale: Buffer<f32>,
    lightness: Buffer<f32>,
    rest: Buffer<f32>,
    sum: Buffer<f32>,
    /// A step in the grid's own cells, zero off the band.
    wave: [Buffer<f32>; 2],
    left: Buffer<f32>,
    fold: DeviceFold,
}

impl Band {
    /// Find the cut cells and how many steps their lightest surface needs.
    ///
    /// # Safety
    /// `ease` must hold the faces' gives for `surface`, cut on `blocks`.
    pub unsafe fn prepare<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
        ease: Handle,
    ) -> Result<(), Fault> {
        const REGION: &str = "fluid.band";
        let label = AllocLabel("fluid.band");
        let cells = CELLS * blocks.leaves;
        self.steps.clear();
        self.cells = if surface.faces == 0 {
            0
        } else {
            surface.cut.read_one(device, cells as usize)?
        };
        if self.cells == 0 {
            return Ok(());
        }
        self.cell.size(device, self.cells as usize, label)?;
        for buffer in [&mut self.scale, &mut self.lightness, &mut self.rest, &mut self.sum] {
            buffer.size(device, self.cells as usize, label)?;
        }
        device.run(REGION, |e| {
            encode!(e, cells, FluidBandCellArgs {
                word: surface.word.handle(), cut: surface.cut.handle(), band: self.cell.handle(),
            });
            encode!(e, self.cells, FluidBandScaleArgs {
                band: self.cell.handle(), level: blocks.level.handle(),
                side_kind: blocks.side_kind.handle(), word: surface.word.handle(),
                cut: surface.cut.handle(), cut_face: surface.cut_face.handle(), ease, scale: self.scale.handle(),
                lightness: self.lightness.handle(), store: medium.store,
            });
            Ok(())
        })?;
        let lightest = self.fold.max(device, REGION, self.lightness.handle(), self.cells, 0.0)?;
        self.steps = steps(lightest);
        if self.steps.is_empty() {
            return Ok(());
        }
        for buffer in self.wave.iter_mut().chain([&mut self.left]) {
            buffer.size(device, cells as usize, label)?;
        }
        for wave in &self.wave {
            device.fill_zero(wave.handle(), 4 * cells as usize)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn steps(&self) -> usize {
        self.steps.len()
    }

    /// Solve on the band from zero, and give what that leaves of `b` for the
    /// cycle to work on. Gives `b` itself when no surface here needs the band.
    pub unsafe fn encode_before(
        &self,
        e: &mut dyn Encoder,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
        b: Handle,
        speed: Handle,
    ) -> Result<Handle, Fault> {
        if self.steps.is_empty() {
            return Ok(b);
        }
        // Zero off the band already, so it stands for the whole guess.
        let guess = self.wave[0].handle();
        self.encode_steps(e, blocks, surface, medium, b, None, speed)?;
        encode!(e, self.cells, FluidBandPutArgs {
            band: self.cell.handle(), sum: self.sum.handle(), z: guess,
        });
        encode_speed(e, blocks, surface, medium, guess, speed)?;
        encode!(e, CELLS * blocks.leaves, FluidLeftCellArgs {
            level: blocks.level.handle(), coord: blocks.coord.handle(),
            side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
            word: surface.word.handle(), cut: surface.cut.handle(),
            cut_face: surface.cut_side(), speed, b, x: guess, r: self.left.handle(),
            store: medium.store,
        });
        Ok(self.left.handle())
    }

    /// Add what [`Self::encode_before`] found to the cycle's `z`, and solve on the
    /// band again for what is then left of `b`.
    pub unsafe fn encode_after(
        &self,
        e: &mut dyn Encoder,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
        b: Handle,
        z: Handle,
        speed: Handle,
    ) -> Result<(), Fault> {
        if self.steps.is_empty() {
            return Ok(());
        }
        let add = |e: &mut dyn Encoder| -> Result<(), Fault> {
            encode!(e, self.cells, FluidBandAddArgs {
                band: self.cell.handle(), sum: self.sum.handle(), z,
            });
            Ok(())
        };
        add(e)?;
        self.encode_steps(e, blocks, surface, medium, b, Some(z), speed)?;
        add(e)
    }

    /// The steps on b - A z, or on `b` where `z` is none, into `sum`.
    unsafe fn encode_steps(
        &self,
        e: &mut dyn Encoder,
        blocks: &Blocks,
        surface: &Surface,
        medium: Medium,
        b: Handle,
        z: Option<Handle>,
        speed: Handle,
    ) -> Result<(), Fault> {
        if let Some(z) = z {
            encode_speed(e, blocks, surface, medium, z, speed)?;
        }
        for (at, &(keep, gain)) in self.steps.iter().enumerate() {
            let next = self.wave[at % 2].handle();
            if at == 0 {
                encode!(e, self.cells, FluidBandFirstArgs {
                    band: self.cell.handle(), level: blocks.level.handle(),
                    coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                    side_node: blocks.side_node.handle(), word: surface.word.handle(),
                    cut: surface.cut.handle(), cut_face: surface.cut_side(), speed,
                    scale: self.scale.handle(), b, z: z.unwrap_or(b),
                    rest: self.rest.handle(), sum: self.sum.handle(), wave: next,
                    store: medium.store, gain, fresh: z.is_none() as u32,
                });
                continue;
            }
            let wave = self.wave[(at + 1) % 2].handle();
            encode_speed(e, blocks, surface, medium, wave, speed)?;
            encode!(e, self.cells, FluidBandStepArgs {
                band: self.cell.handle(), level: blocks.level.handle(),
                coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), word: surface.word.handle(),
                cut: surface.cut.handle(), cut_face: surface.cut_side(), speed,
                scale: self.scale.handle(), rest: self.rest.handle(), sum: self.sum.handle(),
                wave, next, store: medium.store, keep, gain,
            });
        }
        Ok(())
    }
}

/// What the pressure `x` moves the blocked faces by.
unsafe fn encode_speed(
    e: &mut dyn Encoder, blocks: &Blocks, surface: &Surface, medium: Medium, x: Handle,
    speed: Handle,
) -> Result<(), Fault> {
    surface.encode_push(e, blocks, x, false, medium.scale)?;
    surface.encode_gather(e, surface.change.handle(), speed)
}

/// Chebyshev's steps for a scaled operator between 1 / (1 + `lightest`) and 2:
/// as an open row is of the order of its scale, a surface that adds `lightest`
/// times as much to it leaves the pressures that do not move it that much
/// smaller. Their number goes with the root of that range, as the iteration does.
fn steps(lightest: f32) -> Vec<(f32, f32)> {
    // Written so that a bound that is not a number takes no steps.
    if !(lightest > LIGHT) {
        return Vec::new();
    }
    let many = ((0.5 * lightest.sqrt()).ceil() as usize).min(MOST_STEPS);
    let low = 1.0 / (1.0 + lightest);
    let (middle, half) = (0.5 * (2.0 + low), 0.5 * (2.0 - low));
    let mut turn = half / middle;
    let mut steps = vec![(0.0, 1.0 / middle)];
    while steps.len() < many {
        let next = 1.0 / (2.0 * middle / half - turn);
        steps.push((next * turn, 2.0 * next / half));
        turn = next;
    }
    steps
}
