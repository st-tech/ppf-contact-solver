// File: fluid_sim/vorticity.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Vorticity confinement, which gives small eddies back the spin the grid takes.
//! See `fluid_vorticity.kernel.cpp` for what it does.

use ppf_cts_compute::{AllocLabel, Buffer, Device, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::blocks::Blocks;
use super::surface::Surface;
use super::CELLS;

/// Its scratch, which a sim without confinement never allocates.
#[derive(Debug, Default)]
pub struct Vorticity {
    swirl: Buffer<f32>,
    hold: Buffer<f32>,
}

impl Vorticity {
    /// Push the velocity, the first three channels of `value`, over `dt`. A strength
    /// of 0 dispatches nothing.
    ///
    /// # Safety
    /// Every handle must be of `device`, and `value` hold three channels of `stride`.
    pub unsafe fn push<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, surface: &Surface, value: Handle, stride: u32,
        cell: f32, strength: f32, dt: f32,
    ) -> Result<(), Fault> {
        const REGION: &str = "fluid.vorticity";
        if strength <= 0.0 {
            return Ok(());
        }
        let width = blocks.leaves * CELLS;
        self.swirl.size(device, 4 * width as usize, AllocLabel(REGION))?;
        self.hold.size(device, 3 * width as usize, AllocLabel(REGION))?;
        let (level, coord) = (blocks.level.handle(), blocks.coord.handle());
        let (side_kind, side_node) = (blocks.side_kind.handle(), blocks.side_node.handle());
        let word = surface.word.handle();
        let (swirl, hold) = (self.swirl.handle(), self.hold.handle());
        launch!(device, REGION, width, FluidSwirlCellArgs {
            level, coord, side_kind, side_node, word, value, swirl, stride, width, size: cell, dt,
        });
        launch!(device, REGION, width, FluidSwirlHoldArgs {
            level, coord, side_kind, side_node, word, swirl, hold, width, size: cell, strength,
        });
        launch!(device, REGION, width, FluidSwirlPushArgs {
            level, coord, side_kind, side_node, word, hold, value, stride, width, size: cell,
        });
        Ok(())
    }
}
