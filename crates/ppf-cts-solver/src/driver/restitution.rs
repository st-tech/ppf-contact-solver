// File: restitution.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//! A PDRD body's coefficient of restitution, applied once per impact.
//!
//! A body with `restitution > 0` integrates with weight `theta = 1/2`, whose
//! converged step with the contacts' secant pushes neither gains nor loses
//! energy, so an
//! impact through the barrier is elastic however many steps it spans and
//! wherever it falls within them. The coefficient is then applied ONCE, when
//! the impact is over: the body's velocity change while it was in contact
//! (gravity's share removed), linear and angular, is the elastic impulse, twice
//! the compression impulse, so scaling it by `(1 + e) / 2` leaves the body
//! moving apart at `e` times its approach speed (Poisson's restitution). Two
//! bodies of one coefficient change by equal and opposite impulses, so the
//! pair's momentum is kept. A coefficient applied this way does not depend on
//! the step size or on where in a step the impact lands, which a weight inside
//! the integrator cannot avoid (its loss is `(theta - 1/2) h^2 |a|^2` per
//! contact STEP, so it follows how the impact is split over steps).
//!
//! WHETHER A BODY IS IN CONTACT is read off the force: the contact passes add
//! into `force` after `residual` is snapshotted from it, and a vertex no
//! contact touched is left exactly at its snapshot. A body is in contact for a
//! step when any of its vertices was touched in any of the step's iterations.
//! Two more snapshots, after the walls' pass and after the collision meshes',
//! say WHAT touched it.
//!
//! THE ENERGY NEVER RISES, BY MEASUREMENT. The elastic step's bound holds only
//! for exact secant work and a converged step, which a rotating body's
//! nonlinear gap and a Newton tolerance do not give, so a bounce could come
//! back with more energy than it fell with. The guard does not try to make the
//! integrator exact. Instead it measures the energy where the measurement is
//! exact and corrects the velocity alone, never the pose, so every contact
//! guarantee of the step stands. A body that touches nothing holds no barrier
//! energy, so its energy there is its kinetic energy plus gravity's potential.
//! At each such step it is held to its BUDGET, the energy its last free step
//! left: a velocity above the budget is scaled down to meet it. An impact is
//! accounted as a GROUP, the bodies that touched each other while it lasted,
//! and when the group is free again its energy is held to the sum its members
//! entered with, so energy may pass between bodies but not appear. The release
//! itself is capped so it can only remove kinetic energy. Where an outside
//! force may have done work (a moving wall, a collision mesh, an object
//! without a coefficient, a pin, a stitch, a torque, a force field) the group
//! is not held, and the budget restarts from what is measured once it is free.
//! The correction follows You, Zheng and Li, "Energy-Controllable Time
//! Integration for Elastodynamic Contact" (ACM TOG 2027): leave the step's
//! positions alone and choose a velocity factor against a measured target.
//!
//! WHAT IS TAKEN FROM THAT PAPER:
//!
//! - Measure the energy and correct toward a target, rather than trust the
//!   integrator to conserve it. The paper's point is that symplectic and
//!   midpoint-type steps are only near-conservative on a nonlinear, stiff
//!   problem, and contact makes it worse; the same holds for the elastic step
//!   here, so the guard corrects by measurement (`commit`, step 3).
//! - Correct the velocity only, never the position. The paper's A-search keeps
//!   the implicit solve's positions and blends only the momentum, which is
//!   what keeps it free of inversion and penetration, where interpolating
//!   positions (Dinev et al.'s blending) is not. Here the guard (`rescale`)
//!   and the release (`release`) rewrite only the carried velocity.
//! - A clipped factor. The paper clips its blend `alpha` to
//!   `[alpha_min, alpha_max]` and accepts that the target is then sometimes
//!   missed. Here the factor is a velocity scale in `[0, 1]` (`hold`) or a cap
//!   on the release, and a missed target is recorded
//!   (`restitution.energy_excess`) rather than hidden.
//! - A target that never rises. The paper's target either keeps the energy or
//!   lets it decay toward a ground level. Here it is the energy a body had
//!   before its last impact, lowered and never raised, and energy may enter
//!   only from what is outside the system (the exemptions above).
//!
//! WHAT IS NOT TAKEN, on purpose:
//!
//! - The integrator. The paper's A-1 and A-search replace the step:
//!   implicit-Euler positions with a force-difference velocity correction.
//!   The step here stays the elastic `theta = 1/2` step with the secant push
//!   and the Poisson release, and the guard sits on top of it.
//! - Measuring the energy at every step. The paper's energy includes the
//!   elastic and barrier potential at every step. This solver evaluates no
//!   barrier energy, so the energy is measured only where the barrier holds
//!   none: a body touching nothing. A body in sustained contact (resting,
//!   sliding, stacked) is therefore checked only once it is free.
//! - Its choice of the factor. The paper solves a quadratic for `alpha` on its
//!   force-difference direction; here the factor is a uniform velocity scale
//!   in closed form, `sqrt((budget - U) / K)`. Its exponential decay targets,
//!   its `alpha_max > 1` (which can add energy) and its friction-loss estimate
//!   are not used either.
//!
//! WHAT IS ADDED, which the paper does not need: the impact GROUP, so energy
//! may pass between bodies but not appear; the split of the contact force by
//! pass (walls, collision meshes, self-contact) to tell a push from outside;
//! and the cap on the release's angular part.

use std::collections::HashMap;

use ppf_cts_compute::{AllocLabel, Buffer, Device, ReadbackBuffer};

use super::log;
use super::FatalResult;
use crate::data::DataSet;
use ppf_cts_core::kernels::geom_util::cross3;

/// One body with a coefficient of restitution.
struct Body {
    /// The body's row in the scene's PDRD body table.
    index: usize,
    vertices: Vec<u32>,
    /// Each vertex's mass, in the order of `vertices`.
    masses: Vec<f64>,
    restitution: f64,
    /// Whether the body touched anything in this step, and in the last.
    touched: bool,
    in_impact: bool,
    /// What touched it in this step: an analytic wall, a collision mesh, or a
    /// solved object (another body, a cloth, a solid).
    by_wall: bool,
    by_collider: bool,
    by_object: bool,
    /// The impact's velocity change so far, gravity's share removed.
    linear: [f64; 3],
    angular: [f64; 3],
    /// A pull pin, a torque or a stitch acts on the body, so an outside force
    /// can do work on it and its energy is held to no budget.
    driven: bool,
    /// The energy the body is held to while it touches nothing: what it had at
    /// its last contact-free commit, after that commit's guard. `None` until
    /// one has been measured, and while an outside force may work on it.
    budget: Option<f64>,
    /// The impact group it belongs to while one is open.
    group: Option<u64>,
}

/// The bodies whose impacts overlapped while they were close enough to touch
/// each other, so that energy may have passed between them. The group's
/// energy is held to the sum its members entered with.
///
/// NOT FROM THE PAPER (You, Zheng and Li 2027), which holds one system's total
/// energy and so needs no grouping: here each impact is accounted on its own,
/// and the group is what lets energy pass between bodies that struck each
/// other without letting it appear.
struct Group {
    /// The members' `Body::index`.
    members: Vec<usize>,
    /// The energy the members entered with: each one's budget when it joined.
    entry: f64,
    /// Something outside the group may have done work on it: a moving wall, a
    /// collision mesh, an object without a coefficient, a pin, a field, or a
    /// member with no budget yet. Such a group is not held to `entry`.
    driven: bool,
}

/// The bodies with a coefficient, the open impact groups, and per-vertex
/// scratch.
#[derive(Default)]
pub struct Restitution {
    bodies: Vec<Body>,
    /// The vertices of the rigid bodies with no coefficient.
    still: Vec<u32>,
    groups: HashMap<u64, Group>,
    next_group: u64,
    /// Every vertex outside the bodies with a coefficient, and every edge with
    /// an end among them: what else a body's self-contact could have touched.
    others: Vec<u32>,
    other_edges: Vec<[u32; 2]>,
    /// Twice the largest contact reach (`ghat + offset`) of any vertex: two
    /// vertices further apart than this exchange no contact force.
    reach: f64,
    /// Some analytic wall moves, so a wall can do work on a body.
    moving_walls: bool,
    /// Whether both force snapshots were taken since the last `mark_touched`.
    snapshots_fresh: bool,
    force: Vec<f32>,
    residual: Vec<f32>,
    walls: Vec<f32>,
    meshes: Vec<f32>,
    /// `force` after the analytic walls' pass, and after the collision
    /// meshes' pass (`driver/step.rs` runs walls, meshes, then self-contact).
    after_walls: Buffer<f32>,
    after_meshes: Buffer<f32>,
}

/// What a step reads of the restitution from the step before it, as a
/// checkpoint carries it (`driver/carried.rs`).
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RestitutionState {
    /// The history point of every vertex, three floats each: the position
    /// whose difference from the pose is the carried velocity times `prev_dt`.
    /// The checkpoint's own previous pose is where the bodies were, which
    /// under a coefficient is another point.
    pub carrier: Vec<f32>,
    pub bodies: Vec<BodyState>,
    /// The open impact groups, by ascending id.
    pub groups: Vec<GroupState>,
    pub next_group: u64,
}

/// The fields of [`Body`] that outlive a step.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BodyState {
    pub index: u64,
    pub in_impact: bool,
    pub linear: [f64; 3],
    pub angular: [f64; 3],
    pub budget: Option<f64>,
    pub group: Option<u64>,
}

/// A [`Group`] and its id.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GroupState {
    pub id: u64,
    pub members: Vec<u64>,
    pub entry: f64,
    pub driven: bool,
}

impl Restitution {
    /// The state between two steps, with the carrier read back beside it.
    pub fn snapshot(&self, carrier: Vec<f32>) -> RestitutionState {
        let mut groups: Vec<GroupState> = self
            .groups
            .iter()
            .map(|(id, group)| GroupState {
                id: *id,
                members: group.members.iter().map(|i| *i as u64).collect(),
                entry: group.entry,
                driven: group.driven,
            })
            .collect();
        groups.sort_by_key(|group| group.id);
        RestitutionState {
            carrier,
            bodies: self
                .bodies
                .iter()
                .map(|body| BodyState {
                    index: body.index as u64,
                    in_impact: body.in_impact,
                    linear: body.linear,
                    angular: body.angular,
                    budget: body.budget,
                    group: body.group,
                })
                .collect(),
            groups,
            next_group: self.next_group,
        }
    }

    /// Take up a checkpoint's bodies and groups. The coefficients are the
    /// scene's, which may have been edited since: a body that has none now is
    /// left out, as [`Restitution::with_coefficients`] leaves it out during a
    /// run, and one the checkpoint does not hold starts clear.
    pub fn restore(&mut self, state: &RestitutionState) {
        for body in &mut self.bodies {
            if let Some(saved) = state.bodies.iter().find(|s| s.index == body.index as u64) {
                body.in_impact = saved.in_impact;
                body.linear = saved.linear;
                body.angular = saved.angular;
                body.budget = saved.budget;
                body.group = saved.group;
            }
        }
        self.groups = state
            .groups
            .iter()
            .map(|saved| {
                let members = saved.members.iter().map(|i| *i as usize).collect();
                (saved.id, Group { members, entry: saved.entry, driven: saved.driven })
            })
            .collect();
        self.next_group = state.next_group;
        self.drop_absent_members();
    }

    /// AN OPEN GROUP THAT LOST A MEMBER is no longer a closed system: the
    /// member that left keeps exchanging energy with the rest uncounted.
    fn drop_absent_members(&mut self) {
        let bodies = &self.bodies;
        for group in self.groups.values_mut() {
            let before = group.members.len();
            group.members.retain(|i| bodies.iter().any(|b| b.index == *i));
            if group.members.len() != before {
                group.driven = true;
            }
        }
        self.groups.retain(|_, group| !group.members.is_empty());
    }

    /// The scene's bodies with `restitution > 0`, or `None` when it has none.
    ///
    /// # Safety
    /// `data` must address a live `DataSet`.
    pub unsafe fn build(data: &DataSet) -> Option<Self> {
        let values: Vec<f32> = super::scene::slice(&data.prop.pdrd_body)
            .iter()
            .map(|body| body.restitution)
            .collect();
        Self::with_coefficients(None, data, &values)
    }

    /// The bodies with `values[k] > 0` (one value per PDRD body, in the
    /// scene's table order), for a keyframed restitution. A body whose
    /// coefficient stays above zero keeps the impact it is in the middle of,
    /// and its energy budget; one that reaches zero leaves the table and takes
    /// no release, which is the plain implicit-Euler step's behaviour, and any
    /// impact group it was in is no longer held to its entry energy; one that
    /// rises above zero starts clear of any impact, with no budget until it
    /// is measured touching nothing.
    ///
    /// # Safety
    /// `data` must address a live `DataSet`.
    pub unsafe fn with_coefficients(
        previous: Option<Self>,
        data: &DataSet,
        values: &[f32],
    ) -> Option<Self> {
        let bodies = super::scene::slice(&data.prop.pdrd_body);
        let list = super::scene::slice(&data.pdrd_vert_list);
        let props = super::scene::slice(&data.prop.vertex);
        let previous = previous.unwrap_or_default();
        let mut kept = previous.bodies;
        let mut out = Vec::new();
        let mut still = Vec::new();
        for (index, (body, &value)) in bodies.iter().zip(values).enumerate() {
            if value <= 0.0 {
                still.extend_from_slice(
                    &list[body.vertex_start as usize..][..body.vertex_count as usize],
                );
                continue;
            }
            if let Some(at) = kept.iter().position(|b| b.index == index) {
                let mut old = kept.swap_remove(at);
                old.restitution = f64::from(value);
                out.push(old);
                continue;
            }
            let start = body.vertex_start as usize;
            let count = body.vertex_count as usize;
            let vertices = list[start..start + count].to_vec();
            let masses = vertices.iter().map(|&v| f64::from(props[v as usize].mass)).collect();
            out.push(Body {
                index,
                vertices,
                masses,
                restitution: f64::from(value),
                touched: false,
                in_impact: false,
                by_wall: false,
                by_collider: false,
                by_object: false,
                linear: [0.0; 3],
                angular: [0.0; 3],
                driven: false,
                budget: None,
                group: None,
            });
        }
        if out.is_empty() {
            return None;
        }
        // WHAT ELSE A BODY COULD TOUCH, and what can do work on it.
        let mut member = vec![false; props.len()];
        for body in &out {
            for &v in &body.vertices {
                member[v as usize] = true;
            }
        }
        let others: Vec<u32> =
            (0..props.len() as u32).filter(|&v| !member[v as usize]).collect();
        let mesh = &data.mesh.mesh;
        let faces = super::scene::slice(&mesh.face);
        let edges = super::scene::slice(&mesh.edge);
        let mut other_edges = Vec::new();
        let mut add_edge = |a: u32, b: u32| {
            if !member[a as usize] || !member[b as usize] {
                other_edges.push([a, b]);
            }
        };
        for e in edges {
            add_edge(e[0], e[1]);
        }
        for f in faces {
            add_edge(f[0], f[1]);
            add_edge(f[1], f[2]);
            add_edge(f[2], f[0]);
        }
        let reach = 2.0
            * super::scene::slice(&data.param_arrays.vertex)
                .iter()
                .map(|p| f64::from(p.ghat) + f64::from(p.offset.max(0.0)))
                .fold(0.0f64, f64::max);
        let moving_walls = super::scene::slice(&data.constraint.floor).iter().any(|w| w.kinematic)
            || super::scene::slice(&data.constraint.sphere).iter().any(|w| w.kinematic);
        // A BODY AN OUTSIDE FORCE ACTS ON: a pull pin, a torque, a stitch.
        let mut driven = vec![false; props.len()];
        for (v, prop) in props.iter().enumerate() {
            if prop.pull_index > 0 {
                driven[v] = true;
            }
        }
        for t in super::scene::slice(&data.constraint.torque_vertices) {
            driven[t.index as usize] = true;
        }
        for s in super::scene::slice(&data.constraint.stitch) {
            for k in 0..6 {
                if s.weight[k] != 0.0 {
                    driven[s.index[k] as usize] = true;
                }
            }
        }
        for body in &mut out {
            body.driven = body.vertices.iter().any(|&v| driven[v as usize]);
        }
        let mut built = Self {
            bodies: out,
            still,
            groups: previous.groups,
            next_group: previous.next_group,
            others,
            other_edges,
            reach,
            moving_walls,
            snapshots_fresh: false,
            after_walls: previous.after_walls,
            after_meshes: previous.after_meshes,
            ..Default::default()
        };
        built.drop_absent_members();
        Some(built)
    }

    /// The largest of `per_vertex` over the bodies with a coefficient.
    pub fn largest(&self, per_vertex: &[f32]) -> f32 {
        self.bodies
            .iter()
            .flat_map(|body| &body.vertices)
            .map(|&v| per_vertex[v as usize])
            .fold(0.0, f32::max)
    }

    /// The largest of `per_vertex` over the rigid bodies with no coefficient.
    pub fn largest_still(&self, per_vertex: &[f32]) -> f32 {
        self.still.iter().map(|&v| per_vertex[v as usize]).fold(0.0, f32::max)
    }

    /// Keep `force` as it stands after the analytic walls' pass.
    ///
    /// NOT FROM THE PAPER (You, Zheng and Li 2027): its target covers a closed
    /// system. Splitting the contact force by pass is how this solver tells a
    /// push from outside (a moving wall, a collision mesh, another object),
    /// where energy may legitimately enter and no budget is held.
    pub fn snapshot_walls<D: Device>(
        &mut self,
        device: &mut D,
        force: &mut ReadbackBuffer<f32>,
        count: usize,
    ) -> FatalResult<()> {
        snapshot(device, &mut self.after_walls, force, count)?;
        self.snapshots_fresh = false;
        Ok(())
    }

    /// Keep `force` as it stands after the collision meshes' pass. Called
    /// after `snapshot_walls` whether or not that pass ran.
    pub fn snapshot_meshes<D: Device>(
        &mut self,
        device: &mut D,
        force: &mut ReadbackBuffer<f32>,
        count: usize,
    ) -> FatalResult<()> {
        snapshot(device, &mut self.after_meshes, force, count)?;
        self.snapshots_fresh = true;
        Ok(())
    }

    /// Mark the bodies a contact touched in this iteration, and by what, from
    /// the force each contact pass added: the walls' on top of the residual
    /// snapshot, the collision meshes' on top of that, self-contact last.
    /// Without both snapshots of this iteration every touch counts as one an
    /// outside object may have worked through.
    pub fn mark_touched<D: Device>(
        &mut self,
        device: &mut D,
        force: &mut ReadbackBuffer<f32>,
        residual: &Buffer<f32>,
    ) -> FatalResult<()> {
        force.download(device)?;
        self.force.clear();
        self.force.extend_from_slice(force.host());
        let n = self.force.len();
        self.residual.resize(n, 0.0);
        residual.read(device, 0, &mut self.residual)?;
        let fresh = self.snapshots_fresh
            && self.after_walls.len() == n
            && self.after_meshes.len() == n;
        if fresh {
            self.walls.resize(n, 0.0);
            self.meshes.resize(n, 0.0);
            self.after_walls.read(device, 0, &mut self.walls)?;
            self.after_meshes.read(device, 0, &mut self.meshes)?;
        }
        self.snapshots_fresh = false;
        let (f, r, w, m) = (&self.force, &self.residual, &self.walls, &self.meshes);
        for body in &mut self.bodies {
            for &v in &body.vertices {
                let i = 3 * v as usize;
                for k in i..i + 3 {
                    if fresh {
                        body.by_wall |= w[k] != r[k];
                        body.by_collider |= m[k] != w[k];
                        body.by_object |= f[k] != m[k];
                    } else if f[k] != r[k] {
                        body.by_collider = true;
                    }
                }
            }
            body.touched = body.by_wall || body.by_collider || body.by_object;
        }
        Ok(())
    }

    /// At the commit: accumulate each body's impact and, on the first step
    /// after one ends, rescale it; then hold every body that touches nothing
    /// to its energy budget. `carrier` holds the history point the commit is
    /// about to store (the position whose difference from `end` is the carried
    /// velocity times `dt`), and is rewritten for a body whose velocity
    /// changes. `start` and `previous` are the committed pose and history
    /// point the step began from, over `previous_dt`. `fix_index` is this
    /// step's pins per vertex, and `field` whether a force field is installed.
    #[allow(clippy::too_many_arguments)]
    pub fn commit<D: Device>(
        &mut self,
        device: &mut D,
        start: &mut ReadbackBuffer<f32>,
        previous: &mut ReadbackBuffer<f32>,
        end: &mut ReadbackBuffer<f32>,
        carrier: &mut ReadbackBuffer<f32>,
        fix_index: &mut ReadbackBuffer<u32>,
        previous_dt: f32,
        dt: f32,
        gravity: [f32; 3],
        field: bool,
    ) -> FatalResult<()> {
        start.download(device)?;
        previous.download(device)?;
        end.download(device)?;
        carrier.download(device)?;
        fix_index.download(device)?;
        let (x0, p0, x1) = (start.host(), previous.host(), end.host());
        let fixed = fix_index.host();
        let mut history = carrier.host().to_vec();
        let (h0, h1) = (f64::from(previous_dt), f64::from(dt));
        let g = gravity.map(f64::from);
        let Self { bodies, groups, next_group, others, other_edges, reach, moving_walls, .. } =
            self;

        // 1. THE IMPACTS: accumulate the change of a body in contact, and
        // release one whose impact just ended.
        for body in bodies.iter_mut() {
            let before = rigid_velocity(&body.vertices, x0, p0, h0);
            let after = rigid_velocity(&body.vertices, x1, &history, h1);
            if body.touched {
                if !body.in_impact {
                    body.in_impact = true;
                    body.linear = [0.0; 3];
                    body.angular = [0.0; 3];
                }
                for k in 0..3 {
                    body.linear[k] += after.0[k] - before.0[k] - g[k] * h1;
                    body.angular[k] += after.1[k] - before.1[k];
                }
            } else if body.in_impact {
                body.in_impact = false;
                release(body, &after.0, x1, &mut history, h1);
            }
        }

        // 2. WHAT EACH BODY IN CONTACT COULD HAVE DRAWN ENERGY FROM, and the
        // groups of bodies that could have passed energy between themselves.
        let boxes: Vec<([f64; 3], [f64; 3])> =
            bodies.iter().map(|b| bounds(&b.vertices, x1)).collect();
        let mut edge_reach: Option<f64> = None;
        for slot in 0..bodies.len() {
            let body = &bodies[slot];
            if !body.touched {
                continue;
            }
            let mut outside = body.driven
                || field
                || pinned(body, fixed)
                || body.by_collider
                || (body.by_wall && *moving_walls);
            if !outside && body.by_object {
                let span = *edge_reach.get_or_insert_with(|| longest_edge(other_edges, x1));
                outside = near_any(others, x1, &boxes[slot], *reach + span);
            }
            let body = &mut bodies[slot];
            let id = match body.group {
                Some(id) => id,
                None => {
                    let id = *next_group;
                    *next_group += 1;
                    groups.insert(
                        id,
                        Group {
                            members: vec![body.index],
                            entry: body.budget.unwrap_or(0.0),
                            driven: body.budget.is_none(),
                        },
                    );
                    body.group = Some(id);
                    id
                }
            };
            if let Some(group) = groups.get_mut(&id) {
                group.driven |= outside;
            }
        }
        for a in 0..bodies.len() {
            for b in a + 1..bodies.len() {
                let (ba, bb) = (&bodies[a], &bodies[b]);
                if !(ba.touched && bb.touched && ba.by_object && bb.by_object) {
                    continue;
                }
                let (Some(ga), Some(gb)) = (ba.group, bb.group) else {
                    continue;
                };
                if ga == gb || !overlap(&boxes[a], &boxes[b], *reach) {
                    continue;
                }
                let Some(gone) = groups.remove(&gb) else {
                    continue;
                };
                for body in bodies.iter_mut() {
                    if body.group == Some(gb) {
                        body.group = Some(ga);
                    }
                }
                if let Some(kept) = groups.get_mut(&ga) {
                    kept.members.extend(gone.members);
                    kept.entry += gone.entry;
                    kept.driven |= gone.driven;
                }
            }
        }

        // 3. THE ENERGY GUARD, wherever the energy is measurable: a body that
        // touches nothing holds no barrier energy, so its energy is its
        // kinetic energy plus gravity's potential, exactly.
        //
        // FROM THE PAPER (You, Zheng and Li 2027): correct toward a measured
        // energy target instead of trusting the step to conserve it. NOT FROM
        // IT: the paper measures every step, barrier and elastic energy
        // included; this solver evaluates no barrier energy, so the
        // measurement waits for a step where a body touches nothing, and a
        // body in sustained contact is not checked until then.
        //
        // A GROUP CLOSES when none of its members touched anything in this
        // step. Unless something outside it may have worked on it, its
        // energy is then held to what its members entered with.
        let closing: Vec<u64> = groups
            .iter()
            .filter(|(_, group)| {
                group.members.iter().all(|i| bodies.iter().all(|b| b.index != *i || !b.touched))
            })
            .map(|(id, _)| *id)
            .collect();
        let mut settled = vec![false; bodies.len()];
        // Energy the guard could not remove: a pose that alone held more than
        // the budget.
        let mut excess = 0.0f64;
        for id in closing {
            let Some(group) = groups.remove(&id) else {
                continue;
            };
            let slots: Vec<usize> = (0..bodies.len())
                .filter(|&s| group.members.contains(&bodies[s].index))
                .collect();
            let (mut kinetic, mut potential) = (0.0, 0.0);
            for &s in &slots {
                let (k, u) = energy(&bodies[s], x1, &history, h1, g);
                kinetic += k;
                potential += u;
            }
            if !group.driven {
                let scale = hold(kinetic, potential, group.entry);
                if scale < 1.0 {
                    for &s in &slots {
                        rescale(&bodies[s], scale, x1, &mut history);
                    }
                }
                excess += (potential - group.entry).max(0.0);
            }
            for &s in &slots {
                let body = &mut bodies[s];
                body.group = None;
                settled[s] = true;
                body.budget = if body.driven || field || pinned(body, fixed) {
                    None
                } else {
                    Some(total(energy(body, x1, &history, h1, g)))
                };
            }
        }
        // A BODY IN FLIGHT is held to the budget its last free step left.
        for s in 0..bodies.len() {
            let body = &bodies[s];
            if body.touched || body.group.is_some() || settled[s] {
                continue;
            }
            if body.driven || field || pinned(body, fixed) {
                bodies[s].budget = None;
                continue;
            }
            let (kinetic, potential) = energy(body, x1, &history, h1, g);
            if let Some(budget) = body.budget {
                let scale = hold(kinetic, potential, budget);
                if scale < 1.0 {
                    rescale(body, scale, x1, &mut history);
                }
            }
            // THE NEW BUDGET IS WHAT THE GUARD LEFT, which is the old one or
            // less, except where the pose alone held more than the old budget
            // (the velocity is then zero and the excess is recorded): holding
            // that body to the old budget would stop it in the air.
            let now = total(energy(&bodies[s], x1, &history, h1, g));
            if let Some(budget) = bodies[s].budget {
                if now > budget {
                    excess += now - budget;
                }
            }
            bodies[s].budget = Some(now);
        }
        if bodies.iter().all(|b| !b.touched) && groups.is_empty() {
            let sum: f64 = bodies.iter().map(|b| total(energy(b, x1, &history, h1, g))).sum();
            // Name: Restitution Energy
            // Format: list[(time, float)]
            // Description:
            // The summed energy (kinetic plus gravity's potential) of the
            // bodies with a coefficient of restitution, recorded at a step
            // where none of them touches anything, which is where it is
            // measured exactly.
            log::mark("restitution", "energy", log::Marked::quiet(sum));
        }
        if excess > 0.0 {
            // Name: Restitution Energy Excess
            // Format: list[(time, float)]
            // Description:
            // Energy the restitution guard could not remove at a step: a body
            // or impact group whose pose alone held more than its budget.
            // Absent in a run that kept every budget.
            log::mark("restitution", "energy_excess", log::Marked::quiet(excess));
        }
        for body in bodies.iter_mut() {
            body.touched = false;
            body.by_wall = false;
            body.by_collider = false;
            body.by_object = false;
        }
        if history.as_slice() != carrier.host() {
            carrier.seed(device, &history)?;
        }
        Ok(())
    }
}

/// THE IMPACT IS OVER: keep `(1 + e) / 2` of its change, so remove `(1 - e) / 2`
/// of it from the carried velocity.
///
/// BOUNDED BY THE SPEED THE BODY LEAVES WITH. For a clean impact the change
/// `J` is twice the speed it separates at along `J` (the elastic step reverses
/// the approach), so the two readings agree and the removal leaves it at `e`
/// times that speed. A body that rested in contact before lifting off has also
/// collected its support against gravity in `J`, which is no impact at all,
/// while it leaves slowly: the removal then follows the speed it leaves with,
/// never more than all of it, so a contact that flickers open under a resting
/// body cannot throw it.
///
/// AND BY THE KINETIC ENERGY IT LEAVES WITH. The removal `s d` (per vertex,
/// linear and angular together) changes the kinetic energy by
/// `-s <v, d>_m + s^2 |d|_m^2 / 2`, which is not positive exactly while
/// `s <= 2 <v, d>_m / |d|_m^2`; the linear bound above does not see the
/// angular part, so the release is capped there too and can only remove
/// energy.
///
/// FROM THE PAPER (You, Zheng and Li 2027): the change is to the carried
/// velocity alone, never the pose, as its A-search blends only the momentum.
/// The angular cap is this solver's own; the paper has no release step.
fn release(body: &mut Body, leaving_velocity: &[f64; 3], x1: &[f32], history: &mut [f32], h1: f64) {
    let norm = body.linear.iter().map(|v| v * v).sum::<f64>().sqrt();
    let share = if norm > 0.0 {
        let leaving = (0..3).map(|k| leaving_velocity[k] * body.linear[k]).sum::<f64>() / norm;
        (2.0 * leaving / norm).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let center = centroid(&body.vertices, x1);
    let removal: Vec<[f64; 3]> = body
        .vertices
        .iter()
        .map(|&v| {
            let i = 3 * v as usize;
            let r = [
                f64::from(x1[i]) - center[0],
                f64::from(x1[i + 1]) - center[1],
                f64::from(x1[i + 2]) - center[2],
            ];
            let spin = cross3(body.angular, r);
            [body.linear[0] + spin[0], body.linear[1] + spin[1], body.linear[2] + spin[2]]
        })
        .collect();
    let (mut along, mut square) = (0.0, 0.0);
    for ((&v, d), m) in body.vertices.iter().zip(&removal).zip(&body.masses) {
        let i = 3 * v as usize;
        for k in 0..3 {
            let velocity = (f64::from(x1[i + k]) - f64::from(history[i + k])) / h1;
            along += m * velocity * d[k];
            square += m * d[k] * d[k];
        }
    }
    let cap = if square > 0.0 { (2.0 * along / square).max(0.0) } else { 0.0 };
    let scale = (0.5 * (1.0 - body.restitution) * share).min(cap);
    for (&v, d) in body.vertices.iter().zip(&removal) {
        let i = 3 * v as usize;
        for k in 0..3 {
            // `history = end - dt * velocity`, so a velocity change `-scale d`
            // moves it by `dt * scale d`.
            history[i + k] = (f64::from(history[i + k]) + h1 * scale * d[k]) as f32;
        }
    }
}

/// A body's kinetic energy and gravity's potential, from its pose `x` and the
/// history point `p` its velocity `(x - p) / h` is carried by.
fn energy(body: &Body, x: &[f32], p: &[f32], h: f64, g: [f64; 3]) -> (f64, f64) {
    let (mut kinetic, mut potential) = (0.0, 0.0);
    for (&v, m) in body.vertices.iter().zip(&body.masses) {
        let i = 3 * v as usize;
        for k in 0..3 {
            let velocity = (f64::from(x[i + k]) - f64::from(p[i + k])) / h;
            kinetic += 0.5 * m * velocity * velocity;
            potential -= m * g[k] * f64::from(x[i + k]);
        }
    }
    (kinetic, potential)
}

fn total((kinetic, potential): (f64, f64)) -> f64 {
    kinetic + potential
}

/// The factor on the velocities that brings `kinetic + potential` down to
/// `budget`, or 1 when it is not above it. When the potential alone exceeds
/// the budget no velocity can meet it, and the factor is 0.
///
/// FROM THE PAPER (You, Zheng and Li 2027): a clipped factor toward a target
/// that never rises, a missed target accepted rather than forced (here
/// recorded as `restitution.energy_excess`). NOT FROM IT: the paper's factor
/// `alpha` blends two momenta along a force difference and is found from a
/// quadratic, with `alpha_max > 1`, which can add energy. This one is a
/// uniform velocity scale in `[0, 1]` in closed form, so it can only remove
/// energy.
fn hold(kinetic: f64, potential: f64, budget: f64) -> f64 {
    if kinetic + potential <= budget || kinetic <= 0.0 {
        return 1.0;
    }
    ((budget - potential).max(0.0) / kinetic).sqrt().min(1.0)
}

/// Scale a body's carried velocity by `scale`, leaving its pose.
///
/// The pose is left on purpose: the paper's (You, Zheng and Li 2027) reason
/// A-search stays free of inversion and penetration is that it keeps the
/// solve's positions, unlike interpolating positions as Dinev et al.'s
/// blending does. Every contact guarantee of the committed step stands.
fn rescale(body: &Body, scale: f64, x1: &[f32], history: &mut [f32]) {
    for &v in &body.vertices {
        let i = 3 * v as usize;
        for k in i..i + 3 {
            let x = f64::from(x1[k]);
            history[k] = (x - scale * (x - f64::from(history[k]))) as f32;
        }
    }
}

/// Whether a pin holds any of the body's vertices in this step.
fn pinned(body: &Body, fixed: &[u32]) -> bool {
    body.vertices.iter().any(|&v| fixed.get(v as usize).is_some_and(|&f| f > 0))
}

fn bounds(vertices: &[u32], x: &[f32]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &v in vertices {
        for k in 0..3 {
            let c = f64::from(x[3 * v as usize + k]);
            lo[k] = lo[k].min(c);
            hi[k] = hi[k].max(c);
        }
    }
    (lo, hi)
}

fn overlap(a: &([f64; 3], [f64; 3]), b: &([f64; 3], [f64; 3]), margin: f64) -> bool {
    (0..3).all(|k| a.0[k] - margin <= b.1[k] && b.0[k] - margin <= a.1[k])
}

/// The longest edge among `edges`: every point of an element is within this
/// distance of each of its vertices.
fn longest_edge(edges: &[[u32; 2]], x: &[f32]) -> f64 {
    edges
        .iter()
        .map(|&[a, b]| {
            let (i, j) = (3 * a as usize, 3 * b as usize);
            (0..3)
                .map(|k| (f64::from(x[i + k]) - f64::from(x[j + k])).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0, f64::max)
}

/// Whether any of `vertices` lies within `margin` of the box.
fn near_any(vertices: &[u32], x: &[f32], bounds: &([f64; 3], [f64; 3]), margin: f64) -> bool {
    vertices.iter().any(|&v| {
        let i = 3 * v as usize;
        (0..3).all(|k| {
            let c = f64::from(x[i + k]);
            c >= bounds.0[k] - margin && c <= bounds.1[k] + margin
        })
    })
}

fn snapshot<D: Device>(
    device: &mut D,
    into: &mut Buffer<f32>,
    force: &mut ReadbackBuffer<f32>,
    count: usize,
) -> FatalResult<()> {
    if into.len() != count {
        into.size(device, count, AllocLabel("restitution.force_snapshot"))?;
    }
    device.copy(into.handle(), 0, force.handle(), 0, count * std::mem::size_of::<f32>())?;
    Ok(())
}

fn centroid(vertices: &[u32], x: &[f32]) -> [f64; 3] {
    let mut c = [0.0f64; 3];
    for &v in vertices {
        for k in 0..3 {
            c[k] += f64::from(x[3 * v as usize + k]);
        }
    }
    c.map(|s| s / vertices.len() as f64)
}

/// A body's linear and angular velocity, from its pose `x` and history point
/// `p` (`(x - p) / h` per vertex): the mean velocity, and the angular velocity
/// that best explains the rest, `I^-1 sum r x v` with the body's own (uniform)
/// vertex masses, which cancel.
fn rigid_velocity(vertices: &[u32], x: &[f32], p: &[f32], h: f64) -> ([f64; 3], [f64; 3]) {
    let center = centroid(vertices, x);
    let n = vertices.len() as f64;
    let mut linear = [0.0f64; 3];
    for &v in vertices {
        let i = 3 * v as usize;
        for k in 0..3 {
            linear[k] += (f64::from(x[i + k]) - f64::from(p[i + k])) / h;
        }
    }
    linear = linear.map(|s| s / n);
    let mut momentum = [0.0f64; 3];
    let mut inertia = [[0.0f64; 3]; 3];
    for &v in vertices {
        let i = 3 * v as usize;
        let r = [
            f64::from(x[i]) - center[0],
            f64::from(x[i + 1]) - center[1],
            f64::from(x[i + 2]) - center[2],
        ];
        let u = [
            (f64::from(x[i]) - f64::from(p[i])) / h - linear[0],
            (f64::from(x[i + 1]) - f64::from(p[i + 1])) / h - linear[1],
            (f64::from(x[i + 2]) - f64::from(p[i + 2])) / h - linear[2],
        ];
        let l = cross3(r, u);
        let rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for a in 0..3 {
            momentum[a] += l[a];
            for b in 0..3 {
                inertia[a][b] += if a == b { rr } else { 0.0 } - r[a] * r[b];
            }
        }
    }
    (linear, solve3(inertia, momentum))
}

/// `A^-1 b` for a symmetric positive definite 3x3, by Cramer's rule.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det == 0.0 {
        return [0.0; 3];
    }
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        let mut m = a;
        for r in 0..3 {
            m[r][c] = b[r];
        }
        out[c] = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
            / det;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(index: usize) -> Body {
        Body {
            index,
            vertices: vec![index as u32],
            masses: vec![1.0],
            restitution: 0.5,
            touched: false,
            in_impact: false,
            by_wall: false,
            by_collider: false,
            by_object: false,
            linear: [0.0; 3],
            angular: [0.0; 3],
            driven: false,
            budget: None,
            group: None,
        }
    }

    fn mid_impact() -> Restitution {
        let mut run = Restitution { bodies: vec![body(0), body(2)], next_group: 5, ..Default::default() };
        for (slot, b) in run.bodies.iter_mut().enumerate() {
            b.in_impact = true;
            b.linear = [0.1, 3.0 + slot as f64, 0.0];
            b.angular = [0.0, 0.0, 0.7];
            b.budget = Some(9.25);
            b.group = Some(4);
        }
        run.groups.insert(4, Group { members: vec![0, 2], entry: 18.5, driven: false });
        run
    }

    /// A checkpoint in the middle of an impact hands over all of it.
    #[test]
    fn an_open_impact_survives_a_checkpoint() {
        let saved = mid_impact().snapshot(vec![1.0, 2.0, 3.0]);
        let bytes = bincode::serialize(&saved).unwrap();
        let read: RestitutionState = bincode::deserialize(&bytes).unwrap();
        assert_eq!(read, saved);
        let mut resumed =
            Restitution { bodies: vec![body(0), body(2)], ..Default::default() };
        resumed.restore(&read);
        assert_eq!(resumed.snapshot(vec![1.0, 2.0, 3.0]), saved);
    }

    /// A coefficient edited before the resume: a body that lost its own leaves
    /// its group, which is then held to nothing, and a new one starts clear.
    #[test]
    fn a_resume_follows_the_scenes_coefficients() {
        let saved = mid_impact().snapshot(Vec::new());
        let mut resumed =
            Restitution { bodies: vec![body(1), body(2)], ..Default::default() };
        resumed.restore(&saved);
        assert!(!resumed.bodies[0].in_impact && resumed.bodies[0].budget.is_none());
        assert!(resumed.bodies[1].in_impact && resumed.bodies[1].group == Some(4));
        assert_eq!(resumed.groups[&4].members, vec![2]);
        assert!(resumed.groups[&4].driven);
    }
}
