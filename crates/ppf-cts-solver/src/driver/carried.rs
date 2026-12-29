// File: carried.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! What a step reads from the steps before it beside the pose, the clock, the
//! rest shape, the friction memory and the rotational run state, which have
//! records of their own. It is written after the state in `state_<N>.bin.gz`
//! (`backend.rs`, `State::file_contents`).
//!
//! - THE EARLY STOP'S EXPECTATION is not here but beside this record
//!   (`cut_solve.rs`), since checkpoints carried it first.
//! - THE SCHWARZ PARTITION, made at a run's first solve from that solve's
//!   matrix and kept for the run (`schwarz.rs`).
//! - THE FRICTION RECORD'S CAPACITY, by which a step's first record overflows
//!   or not, and an overflow costs one more iteration (`friction_memory.rs`).
//! - THE RESTITUTION: each body's impulse so far in an open impact, its energy
//!   budget, the open impact groups, and the velocity every vertex carries,
//!   which under a coefficient is not the difference of the last two poses
//!   (`restitution.rs`).
//! - THE END OF THE KEYFRAME WINDOW, which after a cut step lies past the
//!   clock: a velocity keyframe between the two has fired (`backend.rs`,
//!   `State::keyframes_until`).
//!
//! ONE THING THE STEPS CARRY IS LEFT OUT ON PURPOSE: the contact matrix's
//! pattern (`dyncsr.rs`). Without it a resume adds the same terms in another
//! order, which changes the last bit of a sum and nothing else.

use ppf_cts_compute::Device;

use super::restitution::RestitutionState;
use super::scene::{Fatal, FatalResult};
use super::state::SolverState;

#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Carried {
    /// `None` when no body has a coefficient of restitution.
    pub restitution: Option<RestitutionState>,
    /// Per vertex its aggregate, empty under another preconditioner.
    pub schwarz_partition: Vec<u32>,
    pub friction_capacity: u64,
    /// `State::keyframes_until`.
    pub keyframes_until: f64,
}

impl Carried {
    pub fn snapshot(
        state: &mut SolverState,
        device: &mut impl Device,
        keyframes_until: f64,
    ) -> FatalResult<Self> {
        let restitution = match state.restitution.as_ref() {
            Some(restitution) if state.restitution_active => {
                state.positions_prev.download(device)?;
                Some(restitution.snapshot(state.positions_prev.host().to_vec()))
            }
            _ => None,
        };
        Ok(Self {
            restitution,
            schwarz_partition: state.schwarz.partition_for_checkpoint(),
            friction_capacity: state.friction_memory.wanted() as u64,
            keyframes_until,
        })
    }

    /// Install a checkpoint's record, once the scene's coefficients of
    /// restitution are the ones of the checkpoint's time.
    pub fn install(&self, state: &mut SolverState, device: &mut impl Device) -> FatalResult<()> {
        let vertices = state.sizes.vertices;
        state.friction_memory.resume_wanted(self.friction_capacity as usize);
        state.schwarz.resume_partition(&self.schwarz_partition, vertices).map_err(|what| {
            Fatal::invariant(format!(
                "solver driver: the checkpoint's Schwarz partition cannot be used, {what}; it \
                 was written for another scene"
            ))
        })?;
        if let Some(saved) = &self.restitution {
            if saved.carrier.len() != 3 * vertices {
                return Err(Fatal::invariant(format!(
                    "solver driver: the checkpoint's carried velocities take {} floats and the \
                     scene has {vertices} vertices; it was written for another scene",
                    saved.carrier.len()
                )));
            }
            state.positions_prev.seed(device, &saved.carrier)?;
            if let Some(restitution) = state.restitution.as_mut() {
                restitution.restore(saved);
            }
        }
        Ok(())
    }
}
