// File: fluid_sim/tests/run.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The air's clock, its checkpoint and its frames.

use super::*;
use crate::data::{Vec2u, Vec3u};
use crate::driver::fluid_sim::air::Saved;
use crate::driver::fluid_sim::pressure::{Effort, Solved};
use crate::driver::fluid_sim::run::Sims;
use crate::driver::fluid_sim::walls::Mesh;
use crate::driver::test_scene::TestScene;
use crate::fluid_sim::{FluidSimData, SimSettings, NO_SIM};

const WIND: [f32; 3] = [2.0, 0.5, -1.0];

/// A sim with no object in it: a steady wind that carries a blob of a marker.
fn open_air() -> World {
    let mut world = World::ball(4.0, 1.0, true, WIND, [0.0; 3]);
    let settings = Settings {
        cell: CELL, max_cells: 4_000_000, density: DENSITY, wind: WIND,
        ..Settings::default()
    };
    world.air = Air::default();
    world
        .air
        .install(&mut world.device, settings, &[], &world.now, Mesh::default(), ([0.0; 3], [0.0; 3]))
        .unwrap();
    world
}

fn aim(world: &mut World, previous_dt: f32, dt: f32) {
    let coupling = Coupling {
        current: world.buffers[0].handle(),
        previous: world.buffers[1].handle(),
        prop: world.prop.handle(),
        fix: world.fix.handle(),
        acceleration: world.buffers[2].handle(),
        time: 0.0,
        until: f64::from(dt),
        previous_dt,
        dt,
        gravity: [0.0; 3],
    };
    // Safety: every handle is one of this world's own buffers.
    unsafe { world.air.step(&mut world.device, coupling) }.unwrap().unwrap();
}

/// Where the marker is on average.
fn middle(world: &mut World) -> [f64; 3] {
    let (mut sum, mut at) = (0.0, [0.0; 3]);
    for (center, size, value) in world.cells() {
        let amount = f64::from(value[4]) * f64::from(size).powi(3);
        sum += amount;
        for k in 0..3 {
            at[k] += amount * f64::from(center[k]);
        }
    }
    at.map(|v| v / sum)
}

/// Contact cuts some of the solver's steps short. The air is never carried twice
/// over the same time: it stays with the end of the step the solver aims at, or
/// waits when it is already past it.
#[test]
fn the_air_keeps_the_time_the_solver_really_took() {
    let mut world = open_air();
    aim(&mut world, 0.0, 0.005);
    // The finest cells wherever the blob comes, in which it is then set.
    let half = world.air.half_blocks();
    assert!(half >= 3, "{half} blocks are too few for the blob");
    let near = |block: u32| {
        let at = [block % 6, block / 6 % 6, block / 36].map(|k| (k as i32 - 3 + half) as u32);
        [0, (0..30).map(|b| (at[b % 3] >> (b / 3) & 1) << b).sum::<u32>()]
    };
    let mut asked: Vec<[u32; 2]> = (0..216).map(near).collect();
    asked.sort_unstable();
    world.air.forced = asked.concat();
    let mut time = 0.005f64;
    for steps in [10, 0] {
        let blob: Vec<f32> = world
            .cells()
            .iter()
            .map(|(at, _, _)| 50.0 * (1.0 - (length(*at) / (12.0 * CELL)).powi(2)).max(0.0).powi(2))
            .collect();
        world.air.mark(&mut world.device, 1, &blob);
        for _ in 0..steps {
            aim(&mut world, 0.005, 0.005);
            time += 0.005;
        }
    }
    let began = time;
    let start = middle(&mut world);

    // What each step aims at and what the solver takes of it.
    let steps = [
        (0.005, 0.005), (0.005, 0.002), (0.005, 0.005), (0.005, 0.0005), (0.001, 0.001),
        (0.005, 0.004), (0.005, 0.005), (0.008, 0.001), (0.005, 0.005), (0.005, 0.005),
    ];
    let (mut taken, mut air) = (0.005f32, began);
    for (dt, takes) in steps {
        aim(&mut world, taken, dt);
        air = air.max(time + f64::from(dt));
        let reached = time + world.air.reached();
        assert!((reached - air).abs() < 1.0e-9, "the air is at {reached} s, not {air} s");
        time += f64::from(takes);
        taken = takes;
    }
    let end = middle(&mut world);
    let (went, planned) = (air - began, steps.iter().map(|s| f64::from(s.0)).sum::<f64>());
    for k in 0..3 {
        let carried = (end[k] - start[k]) / f64::from(WIND[k]);
        println!("  measured time along axis {k}: {carried:.6} s of {went:.6}, {planned:.6} aimed at");
        assert!((carried - went).abs() < 0.02 * went, "the marker went {carried} s far, not {went} s");
    }
}

/// A falling, blown ball after `steps` steps.
fn blown(steps: usize) -> World {
    let mut world = World::ball(6.0, 2.0, false, [3.0, 0.0, 0.5], [0.0, -9.8, 0.0]);
    for _ in 0..steps {
        world.step([0.0; 3]);
    }
    world
}

/// A run that goes on from what a checkpoint's file holds is the unbroken run, to
/// the bit, through new trees and all.
#[test]
fn a_resumed_air_is_the_unbroken_one() {
    for steps in [0, 1, 5] {
        let mut whole = blown(steps);
        let saved = whole.air.save(&mut whole.device).unwrap();
        let bytes = bincode::serialize(&saved).unwrap();
        let read: Saved = bincode::deserialize(&bytes).unwrap();
        let (now, velocity) = (whole.now.clone(), whole.velocity.clone());
        let taken: Vec<u32> = (0..12).map(|_| whole.step([0.0; 3]).solved.iterations).collect();
        let end = (whole.now.clone(), whole.air.save(&mut whole.device).unwrap());
        // A device library keeps one device open at a time.
        drop(whole);
        let mut resumed = blown(0);
        resumed.now = now;
        resumed.velocity = velocity;
        resumed.air.restore(&mut resumed.device, &read).unwrap().unwrap();
        assert_eq!(resumed.air.save(&mut resumed.device).unwrap(), saved);
        let mut rebuilt = 0;
        for iterations in taken {
            let report = resumed.step([0.0; 3]);
            assert_eq!(iterations, report.solved.iterations);
            rebuilt += u32::from(report.rebuilt);
        }
        assert!(rebuilt > 0, "no step made a new tree");
        assert_eq!(end.0, resumed.now, "from step {steps}");
        assert!(end.1 == resumed.air.save(&mut resumed.device).unwrap());
        println!("  measured resume from step {steps}: {} bytes, {rebuilt} new trees", bytes.len());
    }
}

#[test]
fn a_checkpoint_of_another_scene_is_refused() {
    let mut world = blown(2);
    let saved = world.air.save(&mut world.device).unwrap();
    drop(world);
    let mut other = World::ball(9.0, 2.0, false, [0.0; 3], [0.0; 3]);
    assert!(other.air.restore(&mut other.device, &saved).unwrap().is_err());
    drop(other);
    let mut finer = World::ball_of(3, 6.0, 2.0, false, [0.0; 3], [0.0; 3]);
    assert!(finer.air.restore(&mut finer.device, &saved).unwrap().is_err());
}

/// A frame holds what the cells hold, in the scene's units, and leaves out only
/// blocks of still air.
#[test]
fn a_frame_shows_the_air() {
    let mut world = blown(4);
    let scale = 4.0;
    let frame = world.air.seen(&mut world.device, scale).unwrap();
    let (cells, blocks) = (world.cells(), frame.blocks.len());
    assert!(blocks > 0 && 512 * blocks <= cells.len());
    assert_eq!((frame.pressure.len(), frame.velocity.len()), (512 * blocks, 3 * 512 * blocks));
    let mut shown = std::collections::HashMap::new();
    for (n, at) in frame.blocks.iter().enumerate() {
        shown.insert(*at, n);
    }
    let half = frame.origin.map(|v| -v * f64::from(scale));
    let mut fastest = 0.0f32;
    let mut hidden = 0.0f32;
    for (i, (center, size, value)) in cells.iter().enumerate() {
        let side = 8.0 * f64::from(*size);
        let at = [0, 1, 2].map(|k| ((f64::from(center[k]) + half[k]) / side).floor() as i32);
        let level = (size / CELL).log2().round() as i32;
        let away = (0..3).map(|k| (value[k] - [3.0, 0.0, 0.5][k]).abs()).fold(0.0, f32::max);
        fastest = fastest.max(away);
        match shown.get(&[at[0], at[1], at[2], level]) {
            Some(n) => {
                for k in 0..3 {
                    let kept = frame.velocity[512 * (3 * n + k) + i % 512];
                    assert!((kept * scale - value[k]).abs() < 1.0e-5, "{kept} of {}", value[k]);
                }
            }
            None => hidden = hidden.max(away),
        }
    }
    println!("  measured frame: {blocks} of {} blocks, {hidden} m/s left out of {fastest}", cells.len() / 512);
    assert!(hidden <= fastest / 1024.0);
}

/// Four vertices, two triangles that share an edge: the first is the sim's, the
/// second only reaches into it.
fn install(edit: impl FnOnce(&mut TestScene, &mut FluidSimData)) -> (Result<(), String>, Vec<u32>) {
    let mut scene = TestScene::new(5)
        .with_faces(&[Vec3u::new(0, 1, 2), Vec3u::new(2, 1, 3)])
        .with_edges(&[Vec2u::new(3, 4), Vec2u::new(0, 1)]);
    scene.data.rod_count = 1;
    let rest = [[0.0; 3], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.3, 0.0, 0.1]];
    let mut data = FluidSimData {
        vertex_sim: vec![0, 0, 0, NO_SIM, NO_SIM],
        collision_vertex_sim: vec![],
        strand_diameter: vec![0.0; 5],
        sims: vec![SimSettings {
            name: "room".into(), cell_size: 0.02, max_cells: 1_000_000, air_density: 1.2,
            wind: [0.0; 3], vorticity: 0.0,
            detail: 1.0, surface_cells: 4, levels: 11, rebuild_every: 4,
            max_iterations: 200, residual: 1.0e-4, residual_speed: 0.0, sweeps: 2,
            stop_unsolved: false, two_way: true,
            emitters: vec![],
        }],
    };
    edit(&mut scene, &mut data);
    let mut device = crate::driver::fluid_sim::meter::Meter::new();
    let mut sims = Sims::default();
    sims.allocate(&mut device).unwrap();
    assert!(sims.is_empty());
    // Safety: the scene lives in this function.
    let done = unsafe { sims.install(&mut device, &scene.data, &rest, &data, 1.0) };
    let coupled = if done.is_ok() { sims.coupled_for_test(&mut device) } else { vec![] };
    (done.map_err(|fatal| fatal.detail), coupled)
}

#[test]
fn only_whole_triangles_of_a_sim_take_part() {
    assert_eq!(install(|_, _| {}), (Ok(()), vec![1, 1, 1, 0, 0]));
}

/// The edge that is a rod, with a hair's strands.
fn rod_joins(scene: &mut TestScene, data: &mut FluidSimData) {
    data.vertex_sim[3..].fill(0);
    data.strand_diameter[3..].fill(8.0e-5);
    scene.data.prop.edge = crate::cvec::CVec::from(
        &[crate::data::EdgeProp { initial_length: 0.2, mass: 1.3e-6, ..Default::default() }; 2][..],
    );
}

#[test]
fn a_rod_of_a_sim_takes_part() {
    // It is out of the scene's own wind, and so is the triangle that is whole now.
    assert_eq!(install(rod_joins), (Ok(()), vec![1, 1, 1, 1, 1]));
    let one_end = |_: &mut TestScene, data: &mut FluidSimData| data.vertex_sim[4] = 0;
    assert_eq!(install(one_end), (Ok(()), vec![1, 1, 1, 0, 0]));
}

#[test]
fn what_cannot_take_part_is_refused_by_name() {
    let refused = |what: &str, edit: fn(&mut TestScene, &mut FluidSimData)| {
        let why = install(edit).0.unwrap_err();
        assert!(why.contains("\"room\"") && why.contains(what), "{why}");
    };
    refused("strand diameter", |scene, data| {
        rod_joins(scene, data);
        data.strand_diameter[3..].fill(0.0);
    });
    refused("sand", |scene, _| {
        scene.data.grain_inv_inertia = crate::cvec::CVec::from(&[0.0f32, 1.0, 0.0, 0.0, 0.0][..]);
    });
}

/// A ball held in a wind, with settings of its own.
fn held_in_wind(edit: impl FnOnce(&mut Settings)) -> World {
    let mut settings = Settings { cell: CELL, density: DENSITY, wind: WIND, ..Settings::default() };
    edit(&mut settings);
    let (points, faces) = ball([0.003, -0.002, 0.001], 5.0 * CELL, 3);
    World::held(points, &faces, settings, 0.0, 0.0)
}

/// What each limit of the pressure solve does, on the same steps.
#[test]
fn the_solve_ends_where_the_settings_say() {
    let run = |effort: Effort| {
        let mut world = held_in_wind(|s| s.effort = effort);
        let steps: Vec<Solved> = (0..6).map(|_| world.step([0.0; 3]).solved).collect();
        println!("  measured {effort:?}: {steps:?}");
        steps
    };
    let usual = Effort::default();
    let free = run(usual);
    assert!(free.iter().all(|s| s.residual <= 1.0e-4 && !s.cut_short && s.iterations < 200));
    assert!(free[0].iterations > 3);
    let capped = run(Effort { most: 3, ..usual });
    assert!(capped.iter().all(|s| s.iterations <= 3 && s.cut_short == (s.residual > 1.0e-4)));
    assert!(capped[0].iterations == 3 && capped[0].cut_short);
    let tight = run(Effort { relative: 1.0e-5, ..usual });
    assert!(tight.iter().all(|s| s.residual <= 1.0e-5 && !s.cut_short));
    // Over the steps: a single one may end below both limits with the same iteration.
    let all = |steps: &[Solved]| steps.iter().map(|s| s.iterations).sum::<u32>();
    assert!(all(&tight) > all(&free));
    // A flow of a tenth of a meter a second left in a cell ends it sooner.
    let slack = run(Effort { absolute: 0.1, ..usual });
    assert!(slack[0].iterations < free[0].iterations && !slack[0].cut_short);
    assert!(slack[0].residual > 1.0e-4);
    let smooth = run(Effort { sweeps: 6, ..usual });
    assert!(smooth[0].iterations < free[0].iterations);
}

#[test]
#[should_panic(expected = "stopped at its 3 iterations")]
fn a_solve_that_must_end_ends_the_run() {
    held_in_wind(|s| (s.effort.most, s.must_solve) = (3, true)).step([0.0; 3]);
}

/// Air that does not push leaves a light ball where it is, and goes around it as
/// around one that is held.
#[test]
fn one_way_air_goes_around_and_does_not_push() {
    let run = |pushes: bool, held: bool| {
        let mut world = World::ball(5.0, 1.0, held, WIND, [0.0; 3]);
        world.air.settings_for_edit().pushes = pushes;
        for _ in 0..8 {
            world.step([0.0; 3]);
        }
        let speed = world.velocity.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs()));
        let count = (4 * world.air.blocks().leaves * 512) as usize;
        (speed, read(&mut world.device, world.air.value(), count))
    };
    let (pushed, _) = run(true, false);
    let (still, one_way) = run(false, false);
    let (_, held) = run(true, true);
    println!("  measured the ball's speed: {pushed} m/s pushed, {still} m/s with the push off");
    assert!(pushed > 0.1 && still == 0.0);
    assert!(one_way == held);
}
