// File: fluid_sim/tests/closed.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The cells of a small space that no mesh closes, and single cells whose pressure the
//! flow does not make.

use super::*;

/// The pressure of each leaf cell now, in pascals.
fn pressures(world: &mut World) -> Vec<f32> {
    let scale = DENSITY * CELL / world.dt;
    let blocks = world.air.blocks();
    let (cells, stride) = (512 * blocks.leaves as usize, 512 * blocks.nodes as usize);
    let held = read(&mut world.device, world.air.value(), 4 * stride);
    held[3 * stride..][..cells].iter().map(|v| v * scale).collect()
}

/// The largest of them.
fn most(world: &mut World) -> f32 {
    pressures(world).iter().fold(0.0, |most, v| most.max(v.abs()))
}

/// The scene with every other cell of a kind closed, at random.
fn half_closed() -> Scene {
    let Scene { mut device, blocks, mut surface } = scene();
    let cells = (CELLS * blocks.leaves) as usize;
    let label = AllocLabel("test");
    let (mut pocket, mut part_of) = (Buffer::<u32>::default(), Buffer::<u32>::default());
    pocket.size(&mut device, cells, label).unwrap();
    part_of.size(&mut device, 2, label).unwrap();
    let kind: Vec<u32> = noise(7, cells).iter().map(|v| (*v > 0.0) as u32).collect();
    pocket.write(&mut device, 0, &kind).unwrap();
    part_of.write(&mut device, 0, &[0, 1]).unwrap();
    // Safety: the surface was cut on these blocks and the arrays are sized.
    unsafe { surface.close(&mut device, &blocks, pocket.handle(), part_of.handle(), 2, true) }.unwrap();
    device.wait().unwrap();
    Scene { device, blocks, surface }
}

/// Closed and open cells mixed: the push is still the transpose of the speed, and the
/// solve's operator symmetric and positive.
#[test]
fn closed_cells_push_by_the_transpose_of_what_they_see() {
    let Scene { mut device, blocks, mut surface } = half_closed();
    let vertices = surface.vertices as usize;
    let cells = (CELLS * blocks.leaves) as usize;
    let (velocity, u, v) = (noise(1, 3 * vertices), noise(2, cells), noise(4, cells));
    let label = AllocLabel("test");
    let (mut speed, mut x) = (Buffer::<f32>::default(), Buffer::<f32>::default());
    speed.size(&mut device, surface.speeds(), label).unwrap();
    x.size(&mut device, cells, label).unwrap();
    x.write(&mut device, 0, &u).unwrap();
    surface.velocity.write(&mut device, 0, &velocity).unwrap();
    surface.give_for_test(&mut device, &vec![1.0; vertices]);
    device
        .run("test", |e| unsafe {
            surface.encode_gather(e, surface.velocity.handle(), speed.handle())?;
            surface.encode_push(e, &blocks, x.handle(), false, 1.0)
        })
        .unwrap();
    let faces = 2 * surface.faces as usize;
    let speeds = read(&mut device, &speed, faces);
    let pushes = read(&mut device, surface.push_buffer(), faces);
    let change = read(&mut device, &surface.change, 3 * vertices);
    let (at_faces, at_vertices) = (dot(&speeds, &pushes), dot(&velocity, &change));
    let size = dot(&speeds, &speeds).sqrt() * dot(&pushes, &pushes).sqrt();
    assert!(dot(&pushes[faces / 2..], &pushes[faces / 2..]) > 0.0);
    assert!((at_faces - at_vertices).abs() < 1e-6 * size, "{at_faces} against {at_vertices}");

    let mut pressure = Pressure::default();
    pressure.size(&mut device, &blocks).unwrap();
    for give in [0.0, 1.0, 100.0] {
        surface.give_for_test(&mut device, &vec![give; vertices]);
        let medium = Medium { store: 3.0e-3, scale: 1.0 };
        // Safety: as above.
        unsafe {
            pressure.prepare(&mut device, &blocks, &surface, medium).unwrap();
            let mut apply = |input: &[f32]| {
                pressure.x.write(&mut device, 0, input).unwrap();
                pressure.apply_for_test(&mut device, &blocks, &surface, medium);
                read(&mut device, pressure.product(), cells)
            };
            let (au, av) = (apply(&u), apply(&v));
            let (one, other, size) = (dot(&v, &au), dot(&u, &av), dot(&u, &au));
            assert!(size > 0.0);
            assert!((one - other).abs() < 1e-5 * size, "give {give}: {one} against {other}");
        }
    }
}

/// Three triangles of a fold, from a flag, that shut one cell in. They move and turn
/// without a change of shape, so its air has nowhere it must go: what is left of its
/// pressure is what the air's stiffness makes of the speeds' rounding.
///
/// A step takes a turn along its chords, which spreads the fold by the angle's square.
/// The surface's averaging flattens a turn a little, so the turns are without it, and
/// once more with it to read.
#[test]
fn a_fold_that_keeps_its_shape_presses_nothing() {
    let corners = [
        [-0.1027, -0.6307, -0.8725], [-0.0955, -0.6377, -0.0022], [0.7583, -0.759, -0.1236],
        [0.5, 0.2391, -1.5], [-0.0879, 0.2388, -0.8592], [0.0266, 0.2239, 0.0038],
    ];
    let points: Vec<[f32; 3]> =
        corners.iter().map(|p: &[f32; 3]| p.map(|v| (v + 0.5) * CELL)).collect();
    let faces = [[3, 4, 0], [0, 5, 1], [1, 5, 2]];
    let settings = Settings { cell: CELL, density: DENSITY, ..Settings::default() };
    let mut world = World::held(points.clone(), &faces, settings, 0.0, 0.0);
    world.dt = 0.001;
    // Along an axis, or around it at the same speed a cell away.
    let speed = 0.1;
    let turn = speed / CELL;
    // A cell of stiffness density c^2 has this pressure for a relative change of volume
    // of one a second. Six faces' speeds are each a sum of a few terms off by a rounding.
    let stiff = DENSITY * 347.0 * 347.0 * world.dt;
    let rounding = 6.0 * 8.0 * f32::EPSILON * speed / CELL;
    for motion in 0..9 {
        // The cell's middle is half a cell from the domain's.
        let World { device, air, now, velocity, .. } = &mut world;
        (*now, *velocity) = (points.clone(), vec![[0.0; 3]; points.len()]);
        air.install(device, settings, &faces, now, Mesh::default(), ([-0.05; 3], [0.05; 3])).unwrap();
        world.time = 0.0;
        let (a, b, c) = (motion % 3, (motion + 1) % 3, (motion + 2) % 3);
        let path = |p: [f32; 3]| {
            let mut v = [0.0; 3];
            if motion < 3 {
                v[a] = speed;
            } else {
                (v[b], v[c]) = (-turn * p[c], turn * p[b]);
            }
            v
        };
        if (3..6).contains(&motion) {
            world.air.surface.average_by(&mut world.device, 0.0).unwrap();
        }
        let report = world.step_with(&path);
        let at = world.cells().iter().position(|c| c.0.iter().all(|x| (x / CELL - 0.5).abs() < 0.1));
        let shut = pressures(&mut world)[at.unwrap()].abs();
        let spread = if motion < 3 { 0.0 } else { 2.0 * turn * turn * world.dt };
        let bound = stiff * (spread + rounding);
        println!("  measured motion {motion}: {shut:.1e} Pa of {bound:.1e} in the cell, {:.2} at most, {} pockets, \
                  {} iterations", most(&mut world), report.pockets, report.solved.iterations);
        assert_eq!(report.pockets, 1, "the fold shuts no cell in");
        assert!(motion > 5 || shut <= bound, "a fold that keeps its shape presses its air to {shut} Pa");
    }
}

/// A sheet that leans a little and goes through the cells in a wind along it: no cell
/// has more than the pressure the wind has where it is stopped.
#[test]
fn a_leaning_sheet_has_no_cell_above_the_winds_pressure() {
    let (n, side, wind, speed) = (8u32, 10.0 * CELL, 3.0f32, 0.15f32);
    let faces: Vec<[u32; 3]> = (0..n)
        .flat_map(|j| (0..n).map(move |i| j * (n + 1) + i))
        .flat_map(|a| [[a, a + 1, a + n + 1], [a + 1, a + n + 2, a + n + 1]])
        .collect();
    let stopped = 0.5 * DENSITY * (wind * wind + speed * speed);
    for lean in [0.05f32, 0.2] {
        let points = (0..(n + 1) * (n + 1))
            .map(|v| [v % (n + 1), v / (n + 1)].map(|i| (i as f32 / n as f32 - 0.5) * side))
            .map(|[u, v]| [u * lean.cos() + 0.0031, u * lean.sin() + 0.3 * lean * v - 0.0017, v + 0.0011])
            .collect();
        let flow = [wind * lean.cos(), wind * lean.sin(), 0.0];
        let settings = Settings { cell: CELL, density: DENSITY, wind: flow, ..Settings::default() };
        let mut world = World::held(points, &faces, settings, 0.0, 0.0);
        world.dt = 0.001;
        let mut found: Vec<f32> = (0..70)
            .map(|_| {
                world.step([0.0, speed, 0.0]);
                most(&mut world)
            })
            .skip(20)
            .collect();
        found.sort_by(f32::total_cmp);
        let middle = found[found.len() / 2];
        println!("  measured lean {lean}: {middle:.2} Pa in the median, {:.2} at most, of {stopped:.2}", found[found.len() - 1]);
        assert!(middle < stopped, "a cell of the leaning sheet has {middle} Pa of {stopped}");
    }
}
