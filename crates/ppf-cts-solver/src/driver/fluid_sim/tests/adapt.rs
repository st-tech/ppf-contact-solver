// File: fluid_sim/tests/adapt.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! What the grid costs, how it keeps its budget, and the first grids of a few scenes.

use super::*;
use crate::driver::fluid_sim::walls::Mesh;

impl World {
    /// A surface held still in the wind.
    ///
    /// The scene goes `reach` past it on every side.
    pub(super) fn held(
        now: Vec<[f32; 3]>, faces: &[[u32; 3]], settings: Settings, gravity: f32, reach: f32,
    ) -> World {
        let mut device = Meter::new();
        let label = AllocLabel("test");
        let count = now.len();
        let mut buffers: [Buffer<f32>; 3] = Default::default();
        for buffer in &mut buffers {
            buffer.size(&mut device, 3 * count, label).unwrap();
        }
        let prop: Vec<VertexProp> = (0..count)
            .map(|v| VertexProp { mass: 1.0, fix_index: v as u32 + 1, ..Default::default() })
            .collect();
        let (mut props, mut fix) = (Buffer::default(), Buffer::default());
        props.size(&mut device, count, label).unwrap();
        props.write(&mut device, 0, &prop).unwrap();
        fix.size(&mut device, count, label).unwrap();
        let mut air = Air::default();
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &now {
            for k in 0..3 {
                (low[k], high[k]) = (low[k].min(p[k]), high[k].max(p[k]));
            }
        }
        let bounds = (low.map(|v| v - reach), high.map(|v| v + reach));
        air.install(&mut device, settings, faces, &now, Mesh::default(), bounds).unwrap();
        World {
            device, air, velocity: vec![[0.0; 3]; count], buffers, prop: props, fix, now,
            gravity: [0.0, gravity, 0.0], dt: 0.005, time: 0.0, led: false, took: 0.0,
            last: Tally::default(), spent: Default::default(),
        }
    }
}

/// A flat sheet of `side` cells whose normal leans `lean` radians off the wind.
fn sheet(side: u32, lean: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let n = side / 2;
    let at = |i: u32| (i as f32 / n as f32 - 0.5) * side as f32 * CELL;
    let points = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| (i, j)))
        .map(|(i, j)| [at(j) * lean.sin() + 0.0031, at(j) * lean.cos() - 0.0017, at(i) + 0.0011])
        .collect();
    let faces = (0..n)
        .flat_map(|j| (0..n).map(move |i| j * (n + 1) + i))
        .flat_map(|a| [[a, a + 1, a + n + 1], [a + 1, a + n + 2, a + n + 1]])
        .collect();
    (points, faces)
}

/// The creeping ball of `no_air_crosses_a_creeping_sheet`, by the detail asked for.
#[test]
#[ignore = "a table to read, not a check"]
fn creeping_table() {
    for (detail, margin) in [(1.0, 4.0), (1.0, 6.0), (100.0, 4.0), (100.0, 12.0)] {
        let mut world = World::ball(10.0, 1.0, true, [0.0; 3], [0.0; 3]);
        world.air.retune_for_test(detail, margin);
        world.step([0.0; 3]);
        let center = world.center();
        let soft: Vec<f32> = world
            .cells()
            .iter()
            .map(|(at, _, _)| {
                let away = length([0, 1, 2].map(|k| at[k] - center[k])) / (7.0 * CELL);
                (1.0 - away * away).max(0.0).powi(2)
            })
            .collect();
        world.air.mark(&mut world.device, 1, &soft);
        let blob = |world: &mut World| -> f64 {
            world.cells().iter().map(|(_, size, v)| (v[4] * size.powi(3)) as f64).sum()
        };
        let before = blob(&mut world);
        for _ in 0..72 {
            world.step([0.11 * CELL / world.dt, 0.0, 0.0]);
        }
        println!("  measured creeping: detail {detail} margin {margin}: {} blocks {:?}",
                 blob(&mut world) / before, world.by_level());
    }
}

impl World {
    /// The blocks of each level.
    fn by_level(&mut self) -> Vec<u32> {
        let blocks = self.air.blocks();
        let level = read(&mut self.device, &blocks.level, blocks.leaves as usize);
        let mut count = vec![0; blocks.top as usize + 1];
        level.iter().for_each(|&l| count[l as usize] += 1);
        count
    }

    /// The largest speed inside a held ball of `radius` cells, over the wind's, in
    /// the cells its surface does not touch, and how many those are.
    fn leak(&mut self, radius: f32) -> (f32, usize) {
        let wind = length(self.air.settings_for_test().wind);
        let speeds: Vec<f32> = self
            .cells()
            .iter()
            .filter(|(at, size, _)| length(*at) + size < (radius - 0.5) * CELL)
            .map(|(_, _, v)| length([v[0], v[1], v[2]]) / wind)
            .collect();
        (speeds.iter().copied().fold(0.0, f32::max), speeds.len())
    }
}

fn windy_ball(settings: Settings) -> World {
    let (points, faces) = ball([0.003, -0.002, 0.001], 10.0 * CELL, 4);
    let settings = Settings { cell: CELL, density: DENSITY, wind: [5.0, 0.0, 0.0], ..settings };
    World::held(points, &faces, settings, 0.0, 0.0)
}

/// A budget the flow would pass is kept at every step by giving the flow less, a
/// little at a time, and the surface keeps its finest cells.
#[test]
fn a_tight_budget_takes_from_the_flow_and_not_the_surface() {
    let mut free = windy_ball(Settings { detail: 8.0, ..Settings::default() });
    let most = (0..60).map(|_| free.step([0.0; 3]).cells).max().unwrap();
    // One device at a time.
    drop(free);
    let mut tight = windy_ball(Settings { detail: 8.0, max_cells: 250_000, ..Settings::default() });
    let (mut last, mut jump) = (0u32, 0.0f32);
    for step in 0..60 {
        let report = tight.step([0.0; 3]);
        assert!(report.cells <= 250_000 && report.rough == 0, "step {step}: {report:?}");
        if step > 20 {
            jump = jump.max(report.cells.abs_diff(last) as f32 / last as f32);
        }
        last = report.cells;
    }
    let (leak, inside) = tight.leak(10.0);
    assert!(inside > 1000, "{inside} cells are inside");
    println!("  measured budget: {most} cells free, {last} held, jump {jump}, leak {leak}");
    assert!(most > 300_000, "{most} cells are no test of a budget of 250000");
    assert!(last > 170_000, "{last} cells leave much of the budget unused");
    assert!(jump < 0.25, "the grid jumped by {jump} of itself");
    assert!(leak < 5.0e-3);
}

/// When the surface's own cells do not fit, all of them get coarser, and the
/// surface stays tight. Never past the cells allowed.
#[test]
fn a_surface_past_the_budget_gets_coarser_and_stays_tight() {
    let mut world = windy_ball(Settings { max_cells: 130_000, ..Settings::default() });
    for _ in 0..12 {
        let report = world.step([0.0; 3]);
        assert!(report.cells <= 130_000 && report.rough == 1, "{report:?}");
    }
    let (levels, (leak, inside)) = (world.by_level(), world.leak(10.0));
    println!("  measured coarse surface: blocks {levels:?}, leak {leak} in {inside} cells");
    assert!(levels[0] == 0 && inside > 100);
    assert!(leak < 5.0e-3);
}

/// `levels` holds the coarsest cells, and gives way when they alone would not fit.
#[test]
fn the_number_of_cell_sizes_is_kept() {
    let mut world = windy_ball(Settings { levels: 4, ..Settings::default() });
    world.step([0.0; 3]);
    let few = world.by_level();
    drop(world);
    let mut world = windy_ball(Settings { levels: 1, max_cells: 400_000, ..Settings::default() });
    world.step([0.0; 3]);
    let held = world.by_level();
    println!("  measured levels: {few:?} and {held:?}");
    assert!(few[3] > 0 && few[4..].iter().all(|&n| n == 0), "{few:?}");
    assert!(512 * held.iter().sum::<u32>() <= 400_000, "{held:?}");
}

/// The first grids of a few scenes, which the add-on's preview is held to too
/// (`addon_host_tests/_fluid_grid_.py`).
fn starting_grids() -> String {
    let big = (vec![[-1.1, 0.02, -0.9], [1.3, 0.31, -0.7], [0.1, -0.4, 1.2]], vec![[0, 1, 2]]);
    let settings = |cell: f32| Settings { cell, density: DENSITY, ..Settings::default() };
    let cases = [
        ("ball", ball([0.013, -0.002, 0.031], 0.21, 2), settings(0.02)),
        ("ball, wide", ball([0.0; 3], 0.21, 2), Settings { margin: 12.0, ..settings(0.02) }),
        ("ball, few sizes", ball([0.0; 3], 0.21, 2), Settings { levels: 4, ..settings(0.02) }),
        ("sheet", sheet(8, 0.35), settings(0.013)),
        ("sheet, few cells", sheet(8, 0.35), Settings { max_cells: 300_000, ..settings(0.005) }),
        ("one triangle", big, settings(0.03)),
        ("sheet over a floor", sheet(8, 0.35), settings(0.013)),
        ("sheet over a floor, few cells", sheet(8, 0.35),
         Settings { max_cells: 300_000, ..settings(0.005) }),
    ];
    // Wide and slanted, and past the domain.
    let floor = (
        vec![[-9.0, -0.6, -9.0], [9.0, -0.4, -9.0], [9.0, -0.1, 9.0], [-9.0, -0.3, 9.0]],
        vec![[0u32, 2, 1], [0, 3, 2]],
    );
    let mut out = Vec::new();
    for (name, (points, faces), settings) in cases {
        let corners: Vec<[f32; 3]> =
            faces.iter().flat_map(|f: &[u32; 3]| f.map(|v| points[v as usize])).collect();
        let walls = if name.contains("floor") { floor.clone() } else { Default::default() };
        let still: Vec<[f32; 3]> = walls.1.iter().flat_map(|f| f.map(|v| walls.0[v as usize])).collect();
        let bounds = [f32::min, f32::max].map(|pick: fn(f32, f32) -> f32| {
            [0, 1, 2].map(|k| corners.iter().map(|p| p[k]).reduce(pick).unwrap())
        });
        let mut world = World::held(points, &faces, settings, 0.0, 0.0);
        let World { device, air, now, .. } = &mut world;
        let mesh = Mesh { points: &walls.0, triangles: &walls.1 };
        air.install(device, settings, &faces, now, mesh, (bounds[0], bounds[1])).unwrap();
        let report = world.step([0.0; 3]);
        let blocks = world.air.blocks();
        let level = read(&mut world.device, &blocks.level, blocks.leaves as usize);
        let coord = read(&mut world.device, &blocks.coord, 3 * blocks.leaves as usize);
        let mut leaves: Vec<[u32; 4]> = (0..level.len())
            .map(|n| [level[n], coord[3 * n + 2], coord[3 * n + 1], coord[3 * n]])
            .collect();
        leaves.sort_unstable();
        out.push(serde_json::json!({
            "name": name, "cell": settings.cell, "max_cells": settings.max_cells,
            "surface_cells": settings.margin, "levels": settings.levels, "rough": report.rough,
            "corners": corners, "walls": still, "level_z_y_x": leaves,
        }));
    }
    serde_json::to_string(&out).unwrap() + "\n"
}

fn starting_grids_file() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/fluid_sim/starting_grids.json")
}

#[test]
fn the_starting_grids_are_the_checked_in_ones() {
    assert!(starting_grids() == ppf_cts_disk::read_to_string(starting_grids_file()).unwrap());
}

#[test]
#[ignore = "writes into the source tree"]
fn write_the_starting_grids() {
    ppf_cts_disk::write(starting_grids_file(), starting_grids()).unwrap();
}
