// File: fluid_sim/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The air simulator, coupled both ways with the solver's surfaces.

/// Cells in a block, `AIR_CELLS` in the kernels.
pub const CELLS: u32 = 512;

/// One dispatch over `count` elements, appended to a region. None for none.
macro_rules! encode {
    ($encoder:expr, $count:expr, $args:ident { $($field:ident $(: $value:expr)?),* $(,)? }) => {{
        let count: u32 = $count;
        if count > 0 {
            let args = $args { $($field $(: $value)?,)* count, seam_arena_count: 0 };
            $encoder.elements(&args, count)?;
        }
    }};
}

/// [`encode!`] in a region of its own.
macro_rules! launch {
    ($device:expr, $region:expr, $count:expr, $args:ident { $($body:tt)* }) => {{
        let extent: u32 = $count;
        if extent > 0 {
            $device.run($region, |e| {
                encode!(e, extent, $args { $($body)* });
                Ok(())
            })?;
        }
    }};
}

pub mod air;
mod band;
pub mod blocks;
#[cfg(test)]
mod meter;
#[cfg(test)]
mod checks;
pub mod emission;
pub mod hair;
pub mod pockets;
pub mod pressure;
pub mod run;
pub mod solids;
pub mod surface;
pub mod vorticity;
pub mod walls;
#[cfg(test)]
mod emit_tests;
#[cfg(test)]
mod cycle_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod pocket_tests;
#[cfg(test)]
mod tree;
#[cfg(test)]
mod wall_tests;
#[cfg(test)]
mod hair_tests;
#[cfg(test)]
mod solid_tests;
