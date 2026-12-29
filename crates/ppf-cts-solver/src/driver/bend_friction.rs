// File: bend_friction.rs
// Code: Claude Code
// License: Apache v2.0

//! The friction of a shell's bending: a spring in parallel with the elastic
//! one whose moment is capped (`shell_bend_stiffness.kernel.cpp` states the
//! law). Each hinge has one slider, the angle its friction pulls toward.
//!
//! THE CAP ACTS INSIDE THE NEWTON ITERATION and the slider moves once the step
//! is committed, which is the return mapping of an implicit step: the moment a
//! step solves with never passes its limit, however far the step bends the
//! cloth. Moving the slider alone after a step solved with an uncapped spring
//! would make the cloth the stiffer the longer the step.
//!
//! THE SLIDER STARTS AT THE STARTING POSE, so cloth starts with no friction
//! moment, whatever its rest angle: how it came to be bent there is not known,
//! and a scene would otherwise start with a kick. Friction that a keyframe
//! turns on starts from the pose of that step for the same reason.
//!
//! Seam hinges (`crate::seam_bend`) are assembled on the host and keep their
//! sliders there; the law is the same.

use super::assemble::seam_point;
use super::kernels::ShellBendSlideArgs;
use super::scene::{Fatal, FatalResult};
use super::state::SolverState;
use crate::seam_bend::{angle, closed_weight, SeamHinge};
use ppf_cts_compute::{Device, ReadbackBuffer};

/// The sliders as a checkpoint carries them, radians. Each is empty while no
/// hinge of its kind has friction.
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Slider {
    pub hinge: Vec<f32>,
    pub seam: Vec<f32>,
}

#[derive(Default)]
pub struct BendFriction {
    /// One slider per mesh hinge, read by `shell_bend_embed` where the
    /// material has friction.
    pub hinge: ReadbackBuffer<f32>,
    /// Whether `hinge` holds the last committed step's sliders.
    active: bool,
    /// One slider per seam hinge, or none while no seam hinge has friction.
    pub seam: Vec<f32>,
}

/// Before a step's first assembly: start the sliders if friction begins here.
pub fn open(device: &mut impl Device, state: &mut SolverState) -> FatalResult<()> {
    let wanted = state.param_hinge.host().iter().any(|p| p.bend_friction > 0.0);
    if wanted && !state.bend_friction.active {
        slide(device, state, true)?;
    }
    state.bend_friction.active = wanted;
    Ok(())
}

/// After a step's positions are committed: drag the sliders along.
pub fn commit(device: &mut impl Device, state: &mut SolverState) -> FatalResult<()> {
    if state.bend_friction.active {
        slide(device, state, false)?;
    }
    if state.bend_friction.seam.is_empty() {
        return Ok(());
    }
    state.positions.download(device)?;
    let pose = state.positions.host();
    let hinges = &state.seam_bend.hinges;
    for ((hinge, bend), slider) in
        hinges.iter().zip(&state.seam_bend.bend).zip(&mut state.bend_friction.seam)
    {
        let Some((theta, _)) = angle(seam_point(hinge, pose)) else {
            continue;
        };
        let open = closed_weight(hinge, |v| super::assemble::point_of(pose, v)) <= 0.0;
        *slider = if open || bend.kept <= 0.0 {
            theta
        } else {
            slider_after(theta, *slider, bend.reach)
        };
    }
    Ok(())
}

fn slide(device: &mut impl Device, state: &mut SolverState, fresh: bool) -> FatalResult<()> {
    let count = state.sizes.hinges as u32;
    let args = ShellBendSlideArgs {
        x: state.positions.handle(),
        hinge: state.mesh_hinge.handle(),
        vertex_count: state.sizes.vertices as u32,
        prop: state.prop_hinge.handle(),
        hinge_param: state.param_hinge.handle(),
        fresh: u32::from(fresh),
        slider: state.bend_friction.hinge.handle(),
        count,
        seam_arena_count: 0,
    };
    // Safety: every handle names a live allocation for the whole call.
    unsafe { device.launch("bend_friction.slide", &args, count) }?;
    Ok(())
}

pub fn snapshot(device: &mut impl Device, state: &mut SolverState) -> FatalResult<Slider> {
    let friction = &mut state.bend_friction;
    let hinge = if friction.active {
        friction.hinge.download(device)?;
        friction.hinge.host().to_vec()
    } else {
        Vec::new()
    };
    Ok(Slider { hinge, seam: friction.seam.clone() })
}

pub fn restore(device: &mut impl Device, state: &mut SolverState, saved: &Slider) -> FatalResult<()> {
    let friction = &mut state.bend_friction;
    if !saved.hinge.is_empty() {
        if saved.hinge.len() != friction.hinge.len() {
            return Err(Fatal::invariant(format!(
                "solver driver: the checkpoint's bending friction covers {} hinges and the scene \
                 has {}; it was written for another scene",
                saved.hinge.len(),
                friction.hinge.len()
            )));
        }
        friction.hinge.seed(device, &saved.hinge)?;
        friction.active = true;
    }
    friction.seam = saved.seam.clone();
    Ok(())
}

/// The friction of a seam hinge, in angles: what its cloth keeps and over how
/// much its friction builds up.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeamFriction {
    pub kept: f32,
    pub reach: f32,
}

impl SeamFriction {
    /// `bend_curvature_to_angle` and `bend_friction_reach` of
    /// `shell_bend_stiffness.kernel.cpp`.
    pub fn new(kept: f32, range: f32, hinge: &SeamHinge, area: f32) -> Self {
        let across = area / hinge.length;
        Self {
            kept: kept * across,
            reach: (range * across).min(std::f32::consts::FRAC_PI_2),
        }
    }

    /// `bend_friction_ratio`.
    pub fn ratio(&self, stretch: f32) -> f32 {
        self.kept / self.reach.max(stretch.abs())
    }
}

/// `bend_slider_stretch`.
pub fn slider_stretch(angle: f32, slider: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let stretch = angle - slider;
    if stretch > PI {
        stretch - TAU
    } else if stretch < -PI {
        stretch + TAU
    } else {
        stretch
    }
}

/// `bend_slider_after`.
fn slider_after(angle: f32, slider: f32, reach: f32) -> f32 {
    let stretch = slider_stretch(angle, slider);
    if stretch.abs() <= reach {
        slider
    } else {
        angle - reach.copysign(stretch)
    }
}
