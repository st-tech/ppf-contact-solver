// File: crates/ppf-cts-solver/src/driver/cut_solve.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! Linear solves for Newton directions the line search is about to cut.
//!
//! # What this is for
//!
//! When the line search stops a Newton step at a contact, the step takes only
//! a part of its direction and the next iteration solves again from where it
//! stopped. In a scene where bodies meet many new contacts in one step this
//! happens tens of times a step, and each of those directions was solved to
//! `cg-tol` only to have most of it thrown away. Measured on a pile of four
//! hundred thousand vertices, the conjugate gradient iterate holds 99% of the
//! direction's energy after about ninety iterations and runs to four hundred
//! and fifty to meet the residual rule, and 97% of those directions are then
//! cut to a few percent of their length.
//!
//! So a Newton solve stops early, on a test that is a bound rather than an
//! estimate, and the line search says whether that was enough. If it cuts the
//! direction, the step takes what it allows. If it does not, the solve goes on
//! from where it stopped, to `cg-tol`, and the line search runs again. A sweep
//! costs a few tens of iterations and the rest of a long solve a hundred or
//! more.
//!
//! # The test
//!
//! The Newton matrix is the inertia term, `mass / dt^2` on the diagonal, plus
//! terms that are each positive semidefinite (elasticity after its
//! projection, the contact barrier, friction, the strain limiter). For an
//! iterate with residual `r` the part of the model's decrease it has not
//! captured is `r . A^-1 r`, and with the inertia term alone standing in for
//! `A` that is at most `dt^2 r . M^-1 r`: one scaled dot product of the
//! residual. The solve stops when that bound is at most
//! [`missed_energy_ratio`] times the decrease the iterate holds, which is to
//! say when it provably holds 99.7% of what the direction can give.
//! The bound is tight exactly for the modes conjugate gradients resolves last
//! (a body's rigid motion, where inertia is the whole matrix), so it cannot be
//! met while those are unresolved. An estimate from how fast the energy is
//! still growing can: it stops on a plateau, and a pile's collective modes are
//! such a plateau.
//!
//! A row with no inertia term of its own needs its own account, and each is
//! read off what the assembly writes there. An exact pin's row IS the identity
//! (the Dirichlet pass sets it), so the identity bounds it exactly. A pull pin
//! replaces the inertia term by its own weight, which bounds that row the same
//! way. A free vertex with no mass has no bound at all, and a scene with one
//! is never stopped early ([`Staging::bounded`]).
//!
//! # What keeps the result what it was
//!
//! A direction stopped early is never taken whole: it goes on to `cg-tol`
//! first, to the same answer as a solve never stopped. So every direction a
//! step applies in full, and the trailing iteration, is one solved to `cg-tol`.
//! Taking a part of a stopped direction that nothing cut is not enough: the
//! full solve's direction may meet a contact that the stopped one passes by,
//! and the step then goes another way than after a full solve.
//!
//! For a step that is cut the loss is exact: the squared error of the model
//! falls by `t (2 - t)` times the energy the iterate holds, where `t` is the
//! fraction taken, and the iterate holds all but `ratio` of it.
//!
//! # When it is armed
//!
//! Two conditions, both about cost and neither about correctness:
//!
//! - the last [`UNCUT_TO_GIVE_UP`] line searches were not all uncut (for a
//!   step's first solve, the first line searches of that many steps before it),
//!   because a stop whose direction is not cut costs a sweep;
//! - a Newton direction solved to `cg-tol` here takes [`SHORTEST_FULL_SOLVE`]
//!   iterations or more, as last measured. Where a full solve is a few tens of
//!   iterations there is nothing to save, and those are the scenes (stacked
//!   cloth, a hanging sheet) whose line searches are cut by contacts that already have barrier rows, where a
//!   looser direction is cut sooner and costs a Newton iteration. Measured
//!   without this condition: stack 106.5 s to 179.0 s, hang 67.3 s to 83.3 s.
//!
//! THE TRAILING ITERATION'S SOLVE IS NOT SUCH A MEASUREMENT. It runs in every
//! step, on the clock shrunk to what the step advanced, so its inertia term is
//! larger and it takes about half the iterations: 111 against 234 on woven
//! rods, 139 against 255 on pulled yarn. Read as the measure, it kept the first
//! solve of most steps there from stopping early. While every Newton solve
//! stops early none of them measures the full length, so a stop caps it at
//! [`FULL_OVER_EARLY`] times its own count: once the stops get short, one solve
//! runs to `cg-tol` and measures again.
//!

use crate::data::{PullPair, VertexProp};

/// The most energy an early-stopped solve may still be missing, as a fraction
/// of the energy it holds, whatever the tolerance. At 0.003 the iterate
/// provably holds 99.7% of the direction's energy.
const MOST_MISSED_ENERGY: f32 = 0.003;

/// The same fraction, per unit of `cg-tol`: at the default of 1e-3 the two
/// agree.
const MISSED_ENERGY_PER_TOLERANCE: f32 = 3.0;

/// The most energy an early-stopped solve may miss at this `cg-tol`, as a
/// fraction of the energy it holds. It shrinks with the tolerance, so a run
/// asked for tighter solves gets them for the cut directions too, and it does
/// not grow with a looser one.
///
/// THE LOSS OF ONE STEP HAS A DIRECTION, so over the steps it adds up instead
/// of averaging out, and the bound on one step does not show that. Conjugate
/// gradients resolves a body's net motion last, so what a stopped solve misses
/// is part of the push on the body, always short of it: a free chain pushed at
/// one end loses 9% of its net motion at a ratio of 0.1 and 1.6% at 0.003.
/// Measured on the drape example at 8000 vertices after 40 frames, as the
/// offset of the center of mass, averaged over up to 14 starts, from runs with
/// no early stop, which scatter by 3 mm: 30 mm at a ratio of 0.1, 16 mm at
/// 0.03, 8 mm at 0.01, 4 mm at 0.003 and 3 mm at 0.001. Judge a change of this
/// number by such runs, with the early stop off or tightened in the reference.
pub fn missed_energy_ratio(cg_tol: f32) -> f32 {
    (MISSED_ENERGY_PER_TOLERANCE * cg_tol).min(MOST_MISSED_ENERGY)
}

/// How many uncut line searches in a row end the early stops until one is cut
/// again. Counted on recorded runs, a rule that waits for two cuts in a row
/// misses 86 of 337 cut directions on pulled yarn and this one 4, for 16 more
/// sweeps of an uncut one.
const UNCUT_TO_GIVE_UP: u32 = 2;

/// The least iteration count of a Newton solve to `cg-tol` at which an early
/// stop is worth arming. The first two looks of an armed solve fall at
/// iterations 1 and 9, so below about a hundred iterations it could save at
/// most a few tens of iterations a solve.
const SHORTEST_FULL_SOLVE: u32 = 128;

/// The most a solve to `cg-tol` is taken to need, in units of the iterations
/// one stopped early took. Measured, 2.2 to 4.2.
const FULL_OVER_EARLY: u32 = 4;

/// Whether the next line search is expected to be cut, from the ones before.
///
/// Carried from step to step, so a checkpoint carries it too (`backend.rs`,
/// `State`): a resume without it solves its first steps to `cg-tol` where the
/// uninterrupted run stops early, and the two runs part there.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Expectation {
    /// How many more uncut line searches in a row the early stops go on
    /// through, starting each step at `first_tries`.
    tries: u32,
    /// The same over the FIRST line searches of the steps.
    first_tries: u32,
    /// The current step has not recorded a line search yet.
    first_search_pending: bool,
    /// The iterations a Newton solve to `cg-tol` takes, as last measured.
    full_solve: u32,
}

impl Default for Expectation {
    fn default() -> Self {
        Self {
            tries: UNCUT_TO_GIVE_UP,
            first_tries: UNCUT_TO_GIVE_UP,
            first_search_pending: false,
            full_solve: 0,
        }
    }
}

fn tries_after(tries: u32, cut: bool) -> u32 {
    if cut { UNCUT_TO_GIVE_UP } else { tries.saturating_sub(1) }
}

impl Expectation {
    /// A time step begins. Its first solve is expected to do as the first
    /// solves of the steps before it.
    pub fn begin_step(&mut self) {
        self.tries = self.first_tries;
        self.first_search_pending = true;
    }

    /// Whether the solve about to run may stop early.
    pub fn may_be_cut(&self) -> bool {
        self.tries > 0 && self.full_solve >= SHORTEST_FULL_SOLVE
    }

    /// The solve of a regular (not trailing) iteration ran to `cg-tol`.
    pub fn record_full_solve(&mut self, iterations: u32) {
        self.full_solve = iterations;
    }

    /// A solve stopped early.
    pub fn record_early_stop(&mut self, iterations: u32) {
        self.full_solve = self.full_solve.min(FULL_OVER_EARLY * iterations);
    }

    /// A line search of a regular (not trailing) iteration ended, cut or not.
    pub fn record_search(&mut self, cut: bool) {
        self.tries = tries_after(self.tries, cut);
        if std::mem::take(&mut self.first_search_pending) {
            self.first_tries = tries_after(self.first_tries, cut);
        }
    }
}

/// What the staged bound was built from. A change in any of them restages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StagedFor {
    rows: usize,
    dt_bits: u32,
    pin_generation: u64,
    pull_weights: u64,
}

/// The per-row inverse of the bound's diagonal, as staged on the device.
#[derive(Debug, Default)]
pub struct Staging {
    staged: Option<StagedFor>,
    /// Free rows with no inertia term and no pull weight, as last staged.
    unbounded_rows: usize,
}

impl Staging {
    /// Whether the staged blocks are the ones these inputs give.
    pub fn is_current(&self, rows: usize, dt: f32, pin_generation: u64, pulls: &[PullPair]) -> bool {
        self.staged == Some(staged_for(rows, dt, pin_generation, pulls))
    }

    /// Record that the blocks for these inputs are on the device.
    pub fn set_current(
        &mut self,
        rows: usize,
        dt: f32,
        pin_generation: u64,
        pulls: &[PullPair],
        unbounded_rows: usize,
    ) {
        self.staged = Some(staged_for(rows, dt, pin_generation, pulls));
        self.unbounded_rows = unbounded_rows;
    }

    /// Whether every free row has a bound, so the test is a bound at all.
    pub fn bounded(&self) -> bool {
        self.staged.is_some() && self.unbounded_rows == 0
    }
}

fn staged_for(rows: usize, dt: f32, pin_generation: u64, pulls: &[PullPair]) -> StagedFor {
    // FNV-1a over each pull pin's vertex and weight: a pull weight is scene
    // data that may be keyed over time without the pin set changing.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for pin in pulls {
        for word in [pin.index, pin.weight.to_bits()] {
            hash ^= u64::from(word);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    StagedFor { rows, dt_bits: dt.to_bits(), pin_generation, pull_weights: hash }
}

/// Fill `blocks`, nine floats a row, with the inverse of the part of each
/// row's diagonal block the bound may rely on, and return how many free rows
/// have none. Each case is what the assembly writes on that row:
///
/// - an exact pin (`fix_index > 0`): the identity. The Dirichlet pass makes
///   the row the identity and drops its couplings, so the identity is the
///   whole row.
/// - a pull pin: `1 / weight`. The pin's weight stands where the inertia term
///   would, and the FIRST pin in the list that names the vertex is the one
///   that applies, which is the momentum assembly's own rule.
/// - any other vertex: `dt^2 / mass`. A vertex of a body with a restitution
///   weighs its inertia against a shorter step, which only makes the true
///   term larger than this one.
pub fn inertia_inverse_blocks(
    props: &[VertexProp],
    pulls: &[PullPair],
    dt: f32,
    blocks: &mut [f32],
) -> usize {
    assert_eq!(blocks.len(), 9 * props.len(), "nine floats a row");
    blocks.fill(0.0);
    // First match wins, so later pins naming the same vertex are not inserted.
    let mut pull_weight = std::collections::HashMap::with_capacity(pulls.len());
    for pin in pulls {
        pull_weight.entry(pin.index).or_insert(pin.weight);
    }
    let mut unbounded = 0usize;
    for (row, prop) in props.iter().enumerate() {
        let diagonal = if prop.fix_index > 0 {
            1.0
        } else if let Some(weight) = pull_weight.get(&(row as u32)) {
            *weight
        } else {
            prop.mass / (dt * dt)
        };
        // NaN fails `> 0.0`, so a broken weight or mass counts as no bound.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(diagonal > 0.0) || !diagonal.is_finite() {
            unbounded += 1;
            continue;
        }
        let inverse = 1.0 / diagonal;
        blocks[9 * row] = inverse;
        blocks[9 * row + 4] = inverse;
        blocks[9 * row + 8] = inverse;
    }
    unbounded
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prop(mass: f32, fix_index: u32, pull_index: u32) -> VertexProp {
        VertexProp { mass, fix_index, pull_index, ..VertexProp::default() }
    }

    fn pull(index: u32, weight: f32) -> PullPair {
        PullPair { index, weight, ..PullPair::default() }
    }

    #[test]
    fn the_energy_a_stopped_solve_may_miss_follows_the_tolerance_down_and_not_up() {
        assert!((missed_energy_ratio(1.0e-3) - 0.003).abs() < 1.0e-6, "at the default");
        assert!((missed_energy_ratio(1.0e-5) - 3.0e-5).abs() < 1.0e-8, "a tighter run");
        assert_eq!(missed_energy_ratio(1.0e-1), 0.003, "a looser run");
    }

    #[test]
    fn a_solve_may_stop_until_two_searches_in_a_row_were_not_cut() {
        let mut e = Expectation::default();
        e.begin_step();
        assert!(!e.may_be_cut(), "no full solve was measured");
        e.record_full_solve(400);
        assert!(e.may_be_cut());
        e.record_search(false);
        assert!(e.may_be_cut());
        e.record_search(false);
        assert!(!e.may_be_cut(), "two uncut searches in a row");
        e.record_search(true);
        assert!(e.may_be_cut());
        e.record_full_solve(40);
        assert!(!e.may_be_cut(), "a short full solve leaves nothing to save");
    }

    #[test]
    fn short_early_stops_ask_for_a_full_solve_again() {
        let mut e = Expectation::default();
        e.record_full_solve(400);
        e.record_early_stop(60);
        assert!(e.may_be_cut(), "a full solve may still take 240");
        e.record_early_stop(20);
        assert!(!e.may_be_cut(), "a full solve is taken to need 80 at most");
        e.record_early_stop(100);
        assert!(!e.may_be_cut(), "an early stop never raises the measure");
        e.record_full_solve(300);
        assert!(e.may_be_cut());
    }

    #[test]
    fn a_steps_first_solve_follows_the_first_searches_of_the_steps_before() {
        let mut e = Expectation::default();
        e.record_full_solve(400);
        for _ in 0..2 {
            e.begin_step();
            e.record_search(false);
            e.record_search(true);
            e.record_search(true);
        }
        e.begin_step();
        assert!(!e.may_be_cut(), "two steps in a row opened uncut");
        e.record_search(true);
        assert!(e.may_be_cut(), "within the step, its own searches count");
        e.begin_step();
        assert!(e.may_be_cut(), "the last step opened on a cut");
    }

    #[test]
    fn each_row_gets_the_inverse_of_what_the_assembly_puts_on_its_diagonal() {
        let props = [prop(2.0, 0, 0), prop(1.0, 1, 0), prop(1.0, 0, 0), prop(4.0, 0, 0)];
        let pulls = [pull(2, 8.0)];
        let mut blocks = vec![f32::NAN; 36];
        let unbounded = inertia_inverse_blocks(&props, &pulls, 0.5, &mut blocks);
        assert_eq!(unbounded, 0);
        let diagonal = |row: usize| [blocks[9 * row], blocks[9 * row + 4], blocks[9 * row + 8]];
        assert_eq!(diagonal(0), [0.125; 3], "dt^2 / mass");
        assert_eq!(diagonal(1), [1.0; 3], "an exact pin's row is the identity");
        assert_eq!(diagonal(2), [0.125; 3], "1 / weight");
        assert_eq!(diagonal(3), [0.0625; 3]);
        let off: f32 = (0..36).filter(|i| i % 9 != 0 && i % 9 != 4 && i % 9 != 8).map(|i| blocks[i]).sum();
        assert_eq!(off, 0.0, "the blocks are diagonal");
    }

    #[test]
    fn the_first_pull_pin_that_names_a_vertex_is_the_one_that_bounds_it() {
        // The vertex property's own pin index is not consulted: it names the
        // second pin here, and the momentum assembly applies the first.
        let props = [prop(1.0, 0, 2)];
        let pulls = [pull(0, 4.0), pull(0, 100.0)];
        let mut blocks = vec![0.0f32; 9];
        assert_eq!(inertia_inverse_blocks(&props, &pulls, 0.01, &mut blocks), 0);
        assert_eq!(blocks[0], 0.25);
    }

    #[test]
    fn a_free_row_with_nothing_on_its_diagonal_is_counted() {
        let props = [prop(0.0, 0, 0), prop(1.0, 0, 0), prop(f32::NAN, 0, 0), prop(0.0, 3, 0)];
        let pulls = [pull(1, 0.0)];
        let mut blocks = vec![1.0f32; 36];
        let unbounded = inertia_inverse_blocks(&props, &pulls, 0.01, &mut blocks);
        // No mass, a pull of no weight (which also takes the inertia term
        // away), a mass that is not a number. The massless exact pin is bound
        // by its identity row.
        assert_eq!(unbounded, 3);
        assert!(blocks[..27].iter().all(|v| *v == 0.0));
        assert_eq!([blocks[27], blocks[31], blocks[35]], [1.0; 3]);
    }

    #[test]
    fn the_staging_goes_stale_when_anything_it_was_built_from_changes() {
        let pulls = [pull(3, 2.0)];
        let mut staging = Staging::default();
        assert!(!staging.bounded(), "nothing staged yet");
        staging.set_current(10, 0.01, 7, &pulls, 0);
        assert!(staging.is_current(10, 0.01, 7, &pulls));
        assert!(staging.bounded());
        assert!(!staging.is_current(11, 0.01, 7, &pulls), "rows");
        assert!(!staging.is_current(10, 0.02, 7, &pulls), "dt");
        assert!(!staging.is_current(10, 0.01, 8, &pulls), "the pin set");
        assert!(!staging.is_current(10, 0.01, 7, &[pull(3, 2.5)]), "a pull weight");
        staging.set_current(10, 0.01, 7, &pulls, 2);
        assert!(!staging.bounded(), "two free rows have no bound");
    }
}
