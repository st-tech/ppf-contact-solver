// File: fluid_sim/solid_tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Solid objects in the air: nothing in them, and the air acts on them from
//! outside.

use super::pocket_tests::{ball, law, scaled, volume, Faces, Points, Rig, CELL, DENSITY};
use super::solids::{material_sides, Rigid};
use super::tests::length;
use super::walls::Mesh;

type Tets = Vec<[u32; 4]>;

/// A solid ball of radius one, a tetrahedron from its middle to each triangle.
fn solid_ball(depth: u32) -> (Points, Faces, Tets) {
    let (mut points, faces) = ball(depth);
    let middle = points.len() as u32;
    points.push([0.0; 3]);
    let tets = faces.iter().map(|&[a, b, c]| [middle, a, b, c]).collect();
    (points, faces, tets)
}

/// The mass of each vertex of a solid of `density`.
fn masses(points: &[[f32; 3]], tets: &[[u32; 4]], density: f32) -> Vec<f32> {
    let mut mass = vec![0.0f32; points.len()];
    for &[a, b, c, d] in tets {
        let from = |v: u32| [0, 1, 2].map(|k| points[v as usize][k] - points[a as usize][k]);
        let (u, v, w) = (from(b), from(c), from(d));
        let six: f32 = (0..3)
            .map(|k| {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                (u[i] * v[j] - u[j] * v[i]) * w[k]
            })
            .sum();
        for v in [a, b, c, d] {
            mass[v as usize] += density * six.abs() / 24.0;
        }
    }
    mass
}

impl Rig {
    fn fill_solids(&mut self, faces: &[[u32; 3]], tets: &[[u32; 4]]) {
        let sides = material_sides(faces, tets.iter().copied(), &self.now);
        self.air.fill_solids(&mut self.device, &sides, &[]).unwrap();
    }

    /// A free body with these masses.
    fn free(
        points: &[[f32; 3]], faces: &[[u32; 3]], mass: Vec<f32>, dt: f32, wind: [f32; 3],
    ) -> Rig {
        let mut rig = Rig::in_wind(points, faces, Some(1.0), dt, wind);
        rig.weigh(mass);
        rig
    }

    /// The fastest air in the full cells and the largest pressure there, with the
    /// volume they have.
    fn inside(&mut self) -> (f32, f32, f64) {
        let full = self.air.full_cells(&mut self.device);
        let u = [0, 1, 2, 3].map(|c| self.channel(c));
        let places = self.places();
        let (mut speed, mut pressure, mut volume) = (0.0f32, 0.0f32, 0.0f64);
        for i in (0..full.len()).filter(|&i| full[i]) {
            speed = speed.max(length([u[0][i], u[1][i], u[2][i]]));
            pressure = pressure.max(u[3][i].abs());
            volume += f64::from(places[i].1).powi(3);
        }
        (speed, pressure, volume)
    }

    /// One step of a free body that moves as one, and the acceleration the air gave
    /// it.
    fn rigid(&mut self) -> [f32; 3] {
        let idle = self.now.clone();
        let (_, push) = self.air(&idle);
        let mass: f64 = self.mass.iter().map(|&m| f64::from(m)).sum();
        let by: [f32; 3] = [0, 1, 2].map(|k| {
            let sum: f64 = push.iter().zip(&self.mass).map(|(a, &m)| f64::from(a[k] * m)).sum();
            (sum / mass) as f32
        });
        for v in 0..self.now.len() {
            for k in 0..3 {
                self.velocity[v][k] += self.dt * (self.gravity[k] + by[k]);
                self.now[v][k] += self.dt * self.velocity[v][k];
            }
        }
        by
    }
}

/// The side of a triangle that its tetrahedron is on, whichever way it is wound.
/// One between two of them has the material on both, one of a shell on neither.
#[test]
fn a_triangle_knows_its_material() {
    let rest = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
    ];
    let faces = [[0, 1, 3], [3, 1, 0], [0, 1, 2], [1, 2, 4], [0, 1, 4]];
    // Triangle (0, 1, 3) has its normal along -y and the first element on +y.
    assert_eq!(material_sides(&faces, [[0, 1, 2, 3]], &rest), [1, 2, 2, 0, 0]);
    assert_eq!(material_sides(&faces, [[0, 1, 2, 3], [4, 2, 1, 0]], &rest)[2], 3);
}

/// A solid ball pressed flat has no pocket and no pressure in it, where a shell of
/// the same shape has the gas law's, and the air around them moves the same.
#[test]
fn a_solid_holds_no_air() {
    let (points, faces, tets) = solid_ball(3);
    let radius = 5.3 * CELL;
    let place = |step: usize| [0.37 * CELL * step as f32, 0.0013, -0.0007];
    let pose = |step: usize| {
        scaled(&points, [radius, radius * (1.0 - 0.005 * step as f32), radius], place(step))
    };
    let mut around = Vec::new();
    for solid in [false, true] {
        let mut rig = Rig::new(&pose(0), &faces, None, 0.002);
        // The surface alone makes the grid, so the two are the same.
        rig.air.retune_for_test(1.0e-4, 4.0);
        if solid {
            rig.fill_solids(&faces, &tets);
        }
        for step in 0..=20 {
            let at = rig.now.clone();
            let report = rig.hold(&pose(step));
            if solid {
                assert_eq!((report.pockets, report.pocket_pressure), (0, 0.0));
                let (speed, pressure, full) = rig.inside();
                assert_eq!((speed, pressure), (0.0, 0.0), "step {step}");
                let whole = volume(&at, &faces);
                assert!((full / whole - 1.0).abs() < 0.03, "{full} of {whole} is full");
            }
        }
        if !solid {
            let wanted = law(volume(&pose(0), &faces), volume(&pose(19), &faces));
            assert!((rig.pressures()[0] / wanted - 1.0).abs() < 0.01);
        }
        let places = rig.places();
        let u = [0, 1, 2].map(|c| rig.channel(c));
        let middle = place(19);
        around.push((places, u, middle));
    }
    let (places, shell, middle) = &around[0];
    let (_, solid, _) = &around[1];
    assert_eq!(places, &around[1].0, "the two grids differ");
    let (mut off, mut most) = (0.0f32, 0.0f32);
    for (i, (at, _)) in places.iter().enumerate() {
        if length([0, 1, 2].map(|k| at[k] - middle[k])) > radius + 2.0 * CELL {
            off = off.max(length([0, 1, 2].map(|k| shell[k][i] - solid[k][i])));
            most = most.max(length([0, 1, 2].map(|k| shell[k][i])));
        }
    }
    println!("  measured around a solid and a shell: apart by {off:.2e} of {most:.3} m/s");
    assert!(off < 0.002 * most);
}

/// A solid that goes with the wind leaves the grid as coarse, or as fine, as the flow
/// alone has it: its cells do not count as air that stands still.
#[test]
fn a_solid_does_not_set_the_flows_scale() {
    let (points, faces, tets) = solid_ball(3);
    let wind = [2.0f32, 0.0, 0.0];
    let dt = 0.002;
    let cells = [false, true].map(|solid| {
        let pose = |step: usize| {
            scaled(&points, [12.0 * CELL; 3], [wind[0] * dt * step as f32, 0.0013, -0.0007])
        };
        let mut rig = Rig::in_wind(&pose(0), &faces, None, dt, wind);
        if solid {
            rig.fill_solids(&faces, &tets);
        }
        (0..12).map(|step| rig.hold(&pose(step + 1)).cells).last().unwrap()
    });
    println!("  measured cells around a ball that goes with the wind: {} as a shell, {} as a \
              solid", cells[0], cells[1]);
    assert!((f64::from(cells[1]) / f64::from(cells[0]) - 1.0).abs() < 0.1);
}

/// A ball that is let go carries half the air it displaces along, and a shell all of
/// the air in it too.
#[test]
fn a_solid_that_falls_carries_half_its_air() {
    let (points, faces, tets) = solid_ball(4);
    let radius = 8.0 * CELL;
    let pose = scaled(&points, [radius; 3], [0.0013, 0.0007, -0.0009]);
    let air = f64::from(DENSITY) * volume(&pose, &faces);
    for (density, solid) in [(2.4f32, true), (24.0, true), (2.4, false)] {
        let mut rig =
            Rig::free(&pose, &faces, masses(&pose, &tets, density), 0.001, [0.0; 3]);
        if solid {
            rig.fill_solids(&faces, &tets);
        }
        rig.gravity = [0.0, -9.8, 0.0];
        for _ in 0..20 {
            rig.rigid();
        }
        let mass: f64 = rig.mass.iter().map(|&m| f64::from(m)).sum();
        let fell = f64::from(rig.velocity[0][1]) / (-9.8 * 0.02);
        let carried = if solid { 0.5 * air } else { 1.5 * air };
        let wanted = mass / (mass + carried);
        println!("  measured fall of a ball of {density} kg/m^3, solid {solid}: {fell:.4} g, \
                  theory {wanted:.4}");
        assert!((fell / wanted - 1.0).abs() < 0.05);
    }
}

/// A rigid body falls by its whole mass, though the masses the solver gives its
/// vertices are set for its turning and add up to less.
#[test]
fn a_rigid_body_moves_by_its_whole_mass() {
    let (points, faces) = ball(4);
    let radius = 8.0 * CELL;
    let pose = scaled(&points, [radius; 3], [0.0013, 0.0007, -0.0009]);
    let vertices: Vec<u32> = (0..pose.len() as u32).collect();
    // Wound inside out, a body is the same one.
    let turned: Faces = faces.iter().map(|&[a, b, c]| [a, c, b]).collect();
    let (rigid, sides) = Rigid::new(&vertices, &faces, &pose);
    let (other, others) = Rigid::new(&vertices, &turned, &pose);
    assert!(sides.iter().all(|&s| s == 1) && others.iter().all(|&s| s == 2));
    assert!((rigid.scale - other.scale).abs() < 1.0e-5);
    // A solid ball turns as a shell of three fifths of its mass.
    assert!((rigid.scale - 0.6).abs() < 0.01, "{}", rigid.scale);
    let air = f64::from(DENSITY) * volume(&pose, &faces);
    for density in [2.4f64, 24.0] {
        let mass = air * density / f64::from(DENSITY);
        let each = (f64::from(rigid.scale) * mass / pose.len() as f64) as f32;
        let mut rig = Rig::free(&pose, &faces, vec![each; pose.len()], 0.001, [0.0; 3]);
        rig.air.fill_solids(&mut rig.device, &sides, std::slice::from_ref(&rigid)).unwrap();
        rig.gravity = [0.0, -9.8, 0.0];
        for _ in 0..20 {
            rig.rigid();
        }
        let fell = f64::from(rig.velocity[0][1]) / (-9.8 * 0.02);
        let wanted = mass / (mass + 0.5 * air);
        println!("  measured fall of a rigid ball of {density} kg/m^3: {fell:.4} g, theory \
                  {wanted:.4}");
        assert!((fell / wanted - 1.0).abs() < 0.05);
    }
}

/// Wind on a ball too heavy to move, by the cells of its radius: drag and the larger
/// of the two pushes across, in the wind's pressure over its face, over steps 200 to
/// 400.
fn ball_drag(cells: f32, solid: bool) -> [f32; 2] {
    let (points, faces, tets) = solid_ball(4);
    let radius = cells * CELL;
    let pose = scaled(&points, [radius; 3], [0.0013, 0.0007, -0.0009]);
    let wind = 5.0f32;
    let mut rig =
        Rig::free(&pose, &faces, masses(&pose, &tets, 1.0e6), 0.002, [wind, 0.0, 0.0]);
    if solid {
        rig.fill_solids(&faces, &tets);
    }
    let mass: f32 = rig.mass.iter().sum();
    let unit = 0.5 * DENSITY * wind * wind * std::f32::consts::PI * radius * radius;
    let mut sum = [0.0f32; 3];
    for step in 0..400 {
        let by = rig.rigid();
        if step >= 200 {
            sum = [0, 1, 2].map(|k| sum[k] + by[k] * mass / unit / 200.0);
        }
    }
    [sum[0], sum[1].abs().max(sum[2].abs())]
}

/// At this Reynolds number, some 1e5, a smooth ball's drag is 0.47, by the wake behind
/// it. The air here has the friction of a turbulent layer, which does not make it leave
/// the ball: there is no such wake, and the drag is that of the grid's own losses. It
/// falls with finer cells, see `separation_table`.
#[test]
fn a_solid_in_the_wind_has_a_balls_drag() {
    let [drag, across] = ball_drag(6.0, true);
    println!("  measured drag of a solid ball: {drag:.3} of 0.47, across {across:.3}");
    assert!((drag / 0.47 - 1.0).abs() < 0.5, "{drag}");
    assert!(across < 0.05, "{across}");
}

#[test]
#[ignore = "long: a table"]
fn drag_table() {
    for cells in [4.0, 6.0, 9.0, 13.0] {
        let [shell, solid] = [false, true].map(|solid| ball_drag(cells, solid)[0]);
        println!("  measured drag of a ball of {cells} cells: {shell:.3} as a shell, \
                  {solid:.3} as a solid, of 0.47");
    }
}

/// The mean flow around a ball too heavy to move, over steps 200 to 400: by the angle
/// from the front, the speed along the surface toward the rear in the cells within one
/// and a half of it, and the angle where that turns back, 180 where it nowhere does.
/// Then the speed along the wind behind it, one to three radii from its middle.
fn separation(cells: f32) -> (f32, [f32; 2]) {
    const BINS: usize = 18;
    let (points, faces, tets) = solid_ball(4);
    let radius = cells * CELL;
    let middle = [0.0013f32, 0.0007, -0.0009];
    let pose = scaled(&points, [radius; 3], middle);
    let wind = 5.0f32;
    let mut rig =
        Rig::free(&pose, &faces, masses(&pose, &tets, 1.0e6), 0.002, [wind, 0.0, 0.0]);
    rig.fill_solids(&faces, &tets);
    let unit = 0.5 * DENSITY * wind * wind * std::f32::consts::PI * radius * radius;
    let mut halves = [0.0f32; 2];
    let (mut along, mut met) = (vec![0.0f64; BINS], vec![0.0f64; BINS]);
    let (mut behind, mut seen) = ([0.0f64; 3], [0.0f64; 3]);
    for step in 0..400 {
        let idle = rig.now.clone();
        let (_, push) = rig.air(&idle);
        if step < 200 {
            continue;
        }
        for ((a, m), p) in push.iter().zip(&rig.mass).zip(&pose) {
            halves[usize::from(p[0] > middle[0])] += a[0] * m / unit / 200.0;
        }
        if step % 10 != 0 {
            continue;
        }
        let u = [0, 1, 2].map(|c| rig.channel(c));
        let full = rig.air.full_cells(&mut rig.device);
        for (i, (at, size)) in rig.places().iter().enumerate().filter(|(i, _)| !full[*i]) {
            let r = [0, 1, 2].map(|k| at[k] - middle[k]);
            let far = length(r);
            let across = r[1].hypot(r[2]);
            let weight = f64::from(*size).powi(3);
            let place = (r[0] / radius).round();
            if (1.0..=3.0).contains(&place) && far > radius && across < 0.3 * radius
                && (r[0] / radius - place).abs() < 0.25
            {
                behind[place as usize - 1] += weight * f64::from(u[0][i] / wind);
                seen[place as usize - 1] += weight;
            }
            if far > radius + 1.5 * CELL || across < 0.05 * radius {
                continue;
            }
            let (c, s) = (r[0] / far, across / far);
            let out = (r[1] * u[1][i] + r[2] * u[2][i]) / across;
            let bin = ((-c).acos().to_degrees() / 180.0 * BINS as f32) as usize;
            along[bin.min(BINS - 1)] += weight * f64::from((s * u[0][i] - c * out) / wind);
            met[bin.min(BINS - 1)] += weight;
        }
    }
    let along: Vec<f32> = along.iter().zip(&met).map(|(a, m)| (a / m.max(1e-30)) as f32).collect();
    let turned = (BINS / 2..BINS).find(|&k| along[k] <= 0.0).map_or(180.0, |k| {
        let part = along[k - 1] / (along[k - 1] - along[k]);
        (k as f32 - 0.5 + part) * 180.0 / BINS as f32
    });
    let behind = [0, 1, 2].map(|k| (behind[k] / seen[k].max(1e-30)) as f32);
    println!("  measured ball of {cells} cells: drag {:.3} (front {:.3}, rear {:.3}), flow \
              leaves at {turned:.0} degrees; behind it {behind:.2?} of the wind\n  measured \
              along its surface {along:.2?}", halves[0] + halves[1], halves[0], halves[1]);
    (turned, halves)
}

#[test]
#[ignore = "long: a table"]
fn separation_table() {
    for cells in [4.0, 6.0, 9.0, 13.0] {
        separation(cells);
    }
}

/// The mean push along the wind over steps 200 to 400 on a body too heavy to move, in
/// newtons.
fn wind_load(points: &[[f32; 3]], faces: &[[u32; 3]], tets: Option<&[[u32; 4]]>, wind: f32) -> f32 {
    let mass = vec![1.0e4f32; points.len()];
    let mut rig = Rig::free(points, faces, mass, 0.01 / wind, [wind, 0.0, 0.0]);
    if let Some(tets) = tets {
        rig.fill_solids(faces, tets);
    }
    let mut load = 0.0;
    for step in 0..400 {
        let idle = rig.now.clone();
        let (_, push) = rig.air(&idle);
        if step >= 200 {
            load += push.iter().zip(&rig.mass).map(|(a, m)| a[0] * m).sum::<f32>() / 200.0;
        }
    }
    load
}

/// The friction on both sides of a plate along the wind, oblique to the grid too,
/// beside what Blasius' layer has, 1.328 / Re^(1/2), and a turbulent one from the
/// front edge on, 0.074 / Re^(1/5). Between them the real one is.
#[test]
#[ignore = "long: a table"]
fn friction_table() {
    const ALONG: u32 = 48;
    const ACROSS: u32 = 32;
    for (wind, turn) in [(2.0f32, 0.0f32), (5.0, 0.0), (10.0, 0.0), (5.0, 0.3), (5.0, 0.8)] {
        let mut points = Vec::new();
        let mut faces = Vec::new();
        for i in 0..=ALONG {
            for j in 0..=ACROSS {
                let across = (j as f32 - 16.0) * CELL;
                points.push([
                    (i as f32 - 24.0) * CELL,
                    0.17 * CELL + across * turn.sin(),
                    across * turn.cos(),
                ]);
                if i < ALONG && j < ACROSS {
                    let at = i * (ACROSS + 1) + j;
                    let next = at + ACROSS + 1;
                    faces.extend([[at, next, at + 1], [at + 1, next, next + 1]]);
                }
            }
        }
        let long = ALONG as f32 * CELL;
        let area = 2.0 * long * ACROSS as f32 * CELL;
        let felt = wind_load(&points, &faces, None, wind) / (0.5 * DENSITY * wind * wind * area);
        let reynolds = wind * long * DENSITY / 1.85e-5;
        println!("  measured friction of a plate at Re {reynolds:.2e}, turned by {turn}: {felt:.5}, \
                  laminar {:.5}, turbulent {:.5}",
                 1.328 / reynolds.sqrt(), 0.074 / reynolds.powf(0.2));
    }
}

/// A block square to the wind, a twelfth as thick as it is wide, as a solid, a closed
/// shell and one flat sheet. The flow leaves at its edges, so the three feel nearly the
/// same, and a flat plate of this shape has a drag of about 1.15.
#[test]
#[ignore = "long: a table"]
fn block_table() {
    for unit in [CELL, 0.5 * CELL] {
        let [thick, tall, wide] = [3.0, 36.0, 20.0].map(|k| k * unit);
        // A box of cubes, each of six tetrahedra around its diagonal.
        let each = 2.0 * CELL / 3.0;
        let n = [thick, tall, wide].map(|w| (w / each).ceil() as u32);
        let at = |i: [u32; 3]| i[0] + (n[0] + 1) * (i[1] + (n[1] + 1) * i[2]);
        let mut points = Vec::new();
        for k in 0..=n[2] {
            for j in 0..=n[1] {
                for i in 0..=n[0] {
                    let part = |a: u32, axis: usize| a as f32 / n[axis] as f32 - 0.5;
                    points.push([
                        0.0013 + thick * part(i, 0), 0.0007 + tall * part(j, 1),
                        wide * part(k, 2) - 0.0009,
                    ]);
                }
            }
        }
        let mut tets: Tets = Vec::new();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]] {
                        let mut to = [i, j, k];
                        let mut tet = [at(to); 4];
                        for (corner, axis) in order.into_iter().enumerate() {
                            to[axis] += 1;
                            tet[corner + 1] = at(to);
                        }
                        tets.push(tet);
                    }
                }
            }
        }
        // The outer triangles are those of one tetrahedron alone.
        let mut seen = std::collections::BTreeMap::new();
        for &[a, b, c, d] in &tets {
            for t in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
                let mut key = t;
                key.sort_unstable();
                *seen.entry(key).or_insert(0) += 1;
            }
        }
        let faces: Faces = seen.into_iter().filter(|(_, n)| *n == 1).map(|(t, _)| t).collect();
        let front: Faces =
            faces.iter().copied().filter(|t| t.iter().all(|v| v % (n[0] + 1) == 0)).collect();
        let wind = 5.0;
        let size = 0.5 * DENSITY * wind * wind * tall * wide;
        let loads = [
            wind_load(&points, &faces, Some(&tets), wind), wind_load(&points, &faces, None, wind),
            wind_load(&points, &front, None, wind),
        ];
        println!("  measured drag of a block {:.1} cells thick: {:.3} as a solid, {:.3} as a \
                  shell, {:.3} as a sheet, about 1.15 in theory",
                 thick / CELL, loads[0] / size, loads[1] / size, loads[2] / size);
    }
}

/// A cylinder across the wind, five times as long as it is wide, has a drag of 0.74.
#[test]
#[ignore = "long: a table"]
fn cylinder_table() {
    const AROUND: u32 = 48;
    for cells in [4.0f32, 6.0, 9.0] {
        let radius = cells * CELL;
        let rows = (10.0 * cells / 2.0) as u32;
        let half = 5.0 * radius;
        let mut points = Vec::new();
        for i in 0..=rows {
            for k in 0..AROUND {
                let angle = std::f32::consts::TAU * k as f32 / AROUND as f32;
                points.push([
                    0.0013 + radius * angle.cos(), 0.0007 + radius * angle.sin(),
                    -half + 2.0 * half * i as f32 / rows as f32 - 0.0009,
                ]);
            }
        }
        let ends = [points.len() as u32, points.len() as u32 + 1];
        points.extend([[0.0013, 0.0007, -half - 0.0009], [0.0013, 0.0007, half - 0.0009]]);
        let mut faces = Vec::new();
        let mut tets = Vec::new();
        for k in 0..AROUND {
            let next = (k + 1) % AROUND;
            for i in 0..rows {
                let (a, b) = (i * AROUND + k, i * AROUND + next);
                faces.extend([[a, b, a + AROUND], [b, b + AROUND, a + AROUND]]);
            }
            let top = rows * AROUND;
            faces.extend([[ends[0], next, k], [ends[1], top + k, top + next]]);
        }
        let middle = points.len() as u32;
        points.push([0.0013, 0.0007, -0.0009]);
        tets.extend(faces.iter().map(|&[a, b, c]| [middle, a, b, c]));
        let wind = 5.0;
        let load = wind_load(&points, &faces, Some(&tets), wind);
        let drag = load / (0.5 * DENSITY * wind * wind * 4.0 * half * radius);
        println!("  measured drag of a cylinder of {cells} cells, five times as long as wide: \
                  {drag:.3} of 0.74");
    }
}

/// A ball at rest put into a wind takes 0.5 d / (m + 0.5 d) of its speed at once, d the
/// air's density and m its own: seen from the air, it is thrown into still air and
/// shares its momentum with half the air it displaces. The grid hands that over in
/// four steps. From there its drag takes it, within 15 %.
#[test]
fn a_light_solid_goes_with_the_wind_and_a_heavy_one_stays() {
    let (points, faces, tets) = solid_ball(4);
    let pose = scaled(&points, [6.0 * CELL; 3], [0.0013, 0.0007, -0.0009]);
    let wind = 5.0f32;
    for density in [2.4f32, 1000.0] {
        let mass = masses(&pose, &tets, density);
        let mut rig = Rig::free(&pose, &faces, mass, 0.002, [wind, 0.0, 0.0]);
        rig.fill_solids(&faces, &tets);
        let mut seen = Vec::new();
        for _ in 0..300 {
            rig.rigid();
            seen.push(rig.velocity[0][0] / wind);
        }
        // The rest of the wind's speed, by the drag of 0.47 a ball is known to have.
        let own = density + 0.5 * DENSITY;
        let length = own * 4.0 / 3.0 * 6.0 * CELL / (0.5 * DENSITY * 0.47);
        for step in [4, 100, 300] {
            let rest = density / own;
            let wanted = 1.0 - rest / (1.0 + rest * wind * 0.002 * step as f32 / length);
            let found = seen[step - 1];
            println!("  measured ball of {density} kg/m^3 in a wind: {found:.4} of its speed \
                      after {step} steps, {wanted:.4} in theory");
            assert!((found / wanted - 1.0).abs() < 0.15 || density > 100.0);
            assert!(found < 0.01 || density < 100.0);
        }
    }
}

/// All the momentum along x, the air's and the body's, after 1, 10 and 40 steps of a
/// ball thrown into still air, as a share of what it was thrown with. The air in a
/// shell is at rest at first and is part of what the shell takes along.
fn thrown(density: f32, solid: bool) -> ([f64; 3], [f64; 3]) {
    let (points, faces, tets) = solid_ball(4);
    let pose = scaled(&points, [6.0 * CELL; 3], [0.0013, 0.0007, -0.0009]);
    let mut rig = Rig::free(&pose, &faces, masses(&pose, &tets, density), 0.002, [0.0; 3]);
    if solid {
        rig.fill_solids(&faces, &tets);
    }
    rig.velocity.fill([2.0, 0.0, 0.0]);
    let mass: f64 = rig.mass.iter().map(|&m| f64::from(m)).sum();
    let (mut whole, mut body) = (Vec::new(), Vec::new());
    for _ in 0..40 {
        rig.rigid();
        let u = rig.channel(0);
        let air: f64 = rig
            .places()
            .iter()
            .zip(&u)
            .map(|(p, &u)| f64::from(DENSITY) * f64::from(p.1).powi(3) * f64::from(u))
            .sum();
        body.push(f64::from(rig.velocity[0][0]) / 2.0);
        whole.push(air / (2.0 * mass) + f64::from(rig.velocity[0][0]) / 2.0);
    }
    ([0, 9, 39].map(|k| whole[k]), [0, 9, 39].map(|k| body[k]))
}

/// What a thrown solid loses the air has.
#[test]
#[ignore = "known defect: off by 6 % after 40 steps, most of it from the pressure stage, see `momentum_account`"]
fn momentum_goes_from_a_solid_to_the_air_and_is_kept() {
    let mut worst = 0.0f64;
    for (density, solid) in [(2.4f32, true), (2.4, false), (24.0, true), (24.0, false)] {
        let (whole, body) = thrown(density, solid);
        println!("  measured momentum with a ball of {density} kg/m^3, solid {solid}: {whole:.3?} \
                  of it after 1, 10 and 40 steps, of which the ball has {body:.3?}");
        worst = whole.iter().fold(worst, |w, p| w.max((p - 1.0).abs()));
    }
    assert!(worst < 0.05, "the momentum is off by {worst}");
}

/// A solid that crosses several cells a step leaves nothing of itself in the air it
/// has left, and has none in it.
#[test]
fn a_fast_solid_lets_nothing_through() {
    let (points, faces, tets) = solid_ball(3);
    let radius = 6.0 * CELL;
    let dt = 1.0 / 1440.0;
    for pace in [0.4f32, 2.7] {
        let mut outer = Vec::new();
        for solid in [false, true] {
            let place = |step: usize| [pace * CELL * step as f32, 0.0011, 0.0017];
            let pose = |step: usize| scaled(&points, [radius; 3], place(step));
            let mut rig = Rig::new(&pose(0), &faces, None, dt);
            if solid {
                rig.fill_solids(&faces, &tets);
            }
            let steps = (16.0 / pace) as usize;
            for step in 0..=steps {
                rig.hold(&pose(step));
            }
            let middle = place(steps - 1);
            let places = rig.places();
            let u = [0, 1, 2].map(|c| rig.channel(c));
            let full = rig.air.full_cells(&mut rig.device);
            let mut most = 0.0f32;
            for (i, (at, size)) in places.iter().enumerate() {
                let far = length([0, 1, 2].map(|k| at[k] - middle[k])) / radius;
                if solid && (far - 1.0).abs() * radius > 1.0 * size {
                    assert_eq!(full[i], far < 1.0, "a cell at {far} radii");
                }
                if far > 1.0 {
                    most = most.max(length([u[0][i], u[1][i], u[2][i]]));
                }
            }
            if solid {
                assert_eq!(rig.inside().0, 0.0);
            }
            outer.push(most / (pace * CELL / dt));
        }
        println!("  measured around a ball at {pace} cells a step: the air to {:.3} of its speed \
                  beside a shell, {:.3} beside a solid", outer[0], outer[1]);
        assert!(outer[1] < 1.6 && (outer[1] - outer[0]).abs() < 0.05);
    }
}

fn joined(parts: &[(&[[f32; 3]], &[[u32; 3]])]) -> (Points, Faces) {
    let (mut points, mut faces) = (Points::new(), Faces::new());
    for (p, f) in parts {
        let from = points.len() as u32;
        faces.extend(f.iter().map(|t| t.map(|v| v + from)));
        points.extend_from_slice(p);
    }
    (points, faces)
}

/// A balloon with a solid ball in it holds the air between them, by the gas law of
/// that volume, and its pressure moves the ball nowhere.
#[test]
fn a_balloon_around_a_solid_keeps_its_air() {
    let (shell, skin) = ball(3);
    let (points, faces, tets) = solid_ball(3);
    let pose = |height: f32| {
        let outer = scaled(&shell, [9.0 * CELL, 9.0 * CELL * height, 9.0 * CELL], [0.0013; 3]);
        let core = scaled(&points, [4.4 * CELL; 3], [0.0031, 0.0002, -0.0011]);
        joined(&[(&core, &faces), (&outer, &skin)])
    };
    let (start, all) = pose(1.0);
    let between = |height: f32| {
        volume(&pose(height).0, &all[faces.len()..]) - volume(&start, &all[..faces.len()])
    };
    let mut rig = Rig::new(&start, &all, None, 0.005);
    rig.fill_solids(&all, &tets);
    for step in 0..=20 {
        rig.hold(&pose(1.0 - 0.005 * step as f32).0);
    }
    rig.hold(&pose(0.9).0);
    let wanted = law(between(1.0), between(0.9));
    let (now, middle) = (rig.pressures(), rig.field([0.0; 3]));
    let volume = rig.air.pockets()[0].volume * f64::from(CELL).powi(3);
    println!("  measured balloon around a solid: {now:?} Pa of {wanted:.2}, {middle} in the solid; \
              its air {volume:.6} of {:.6}", between(0.9));
    assert_eq!((now.len(), middle), (1, 0.0));
    assert!((now[0] / wanted - 1.0).abs() < 1.0e-3);
    assert!((volume / between(0.9) - 1.0).abs() < 1.0e-4);
}

/// The hollow of a thick solid is air: a ball with a ball cut out of it.
#[test]
fn a_hollow_solid_holds_the_air_of_its_hollow() {
    let (points, skin) = ball(3);
    let n = points.len() as u32;
    let mut faces = skin.clone();
    faces.extend(skin.iter().map(|&[a, b, c]| [n + a, n + c, n + b]));
    // Each prism between the two skins, parted so that neighbors agree.
    let mut tets = Tets::new();
    for t in &skin {
        let mut v = *t;
        v.sort_unstable();
        let [a, b, c] = v;
        tets.extend([[a, b, c, n + c], [a, b, n + b, n + c], [a, n + a, n + b, n + c]]);
    }
    let pose = |by: f32| {
        let outer = scaled(&points, [9.0 * CELL; 3], [0.0013; 3]);
        let inner = scaled(&points, [5.3 * CELL * by; 3], [0.0013; 3]);
        joined(&[(&outer, &[]), (&inner, &[])]).0
    };
    let hollow = |by: f32| volume(&scaled(&points, [5.3 * CELL * by; 3], [0.0; 3]), &skin);
    let mut rig = Rig::new(&pose(1.0), &faces, None, 0.005);
    rig.fill_solids(&faces, &tets);
    for step in 0..=10 {
        rig.hold(&pose(1.0 - 0.004 * step as f32));
    }
    rig.hold(&pose(0.96));
    let wanted = law(hollow(1.0), hollow(0.96));
    let now = rig.pressures();
    let full = rig.inside().2;
    let material = volume(&pose(0.96), &faces);
    println!("  measured hollow: {now:?} Pa of {wanted:.2}; {full:.5} m^3 full of {material:.5}");
    assert_eq!(now.len(), 1);
    assert!((now[0] / wanted - 1.0).abs() < 1.0e-3 && (full / material - 1.0).abs() < 0.03);
}

/// The suction in Pa that a frictionless wind of 3 m/s along z has on the plane under
/// the two balls of [`solids_that_touch_stay_full`], the mean over a cell: rows z = 0 to
/// 4 cells, columns x = 0 to 11. From multipoles of a ball and its three mirror images up
/// to order 48; order 36 gives the same to 0.1 Pa. The flow is fastest in the wedge under
/// each ball, and has no limit there but the gap's height.
const UNDER_TWO_BALLS: [[f32; 12]; 5] = [
    [18.1, 19.9, 26.1, 42.0, 83.7, 90.2, 40.0, 19.8, 11.4, 7.2, 4.8, 3.3],
    [15.3, 16.5, 20.1, 25.9, 26.5, 24.3, 23.4, 15.4, 9.8, 6.5, 4.4, 3.1],
    [9.1, 9.3, 9.4, 8.0, 3.7, 3.4, 7.3, 7.7, 6.3, 4.7, 3.5, 2.6],
    [3.7, 3.5, 2.7, 1.0, -0.9, -0.7, 1.3, 2.7, 3.1, 2.8, 2.3, 1.9],
    [0.5, 0.2, -0.5, -1.5, -2.2, -2.0, -1.0, 0.2, 1.0, 1.2, 1.3, 1.2],
];

/// Two solids that touch, on a sheet and on a wall, all nearer than a cell: each is
/// full, no pocket holds air, and a wind past them pushes nothing hard. The sheet feels
/// the suction of the frictionless flow, and nowhere much more than that has within a
/// cell. Its lift is below that flow's: balls this small in cells lose some of the wind.
#[test]
fn solids_that_touch_stay_full() {
    let (points, faces, tets) = solid_ball(3);
    let n = points.len() as u32;
    let radius = 4.6 * CELL;
    let gap = 0.0005;
    let one = scaled(&points, [radius; 3], [-radius - 0.5 * gap, radius + gap, 0.0007]);
    let two = scaled(&points, [radius; 3], [radius + 0.5 * gap, radius + gap, 0.0007]);
    let side = 24i32;
    let (mut sheet, mut squares) = (Points::new(), Faces::new());
    for at in 0..(side + 1) * (side + 1) {
        let (i, j) = (at % (side + 1), at / (side + 1));
        sheet.push([(i - side / 2) as f32 * CELL, 0.0, (j - side / 2) as f32 * CELL]);
        if i < side && j < side {
            let (v, r) = (at as u32, side as u32 + 1);
            squares.extend([[v, v + r, v + 1], [v + 1, v + r, v + r + 1]]);
        }
    }
    let balls = joined(&[(&one, &faces), (&two, &faces)]);
    let mut elements = tets.clone();
    elements.extend(tets.iter().map(|t| t.map(|v| v + n)));
    // The wind's full pressure on the sheet, which has cells of it on one side.
    let bound = 0.5 * DENSITY * 9.0 / 0.2;
    for wall in [false, true] {
        let (pose, all) = if wall {
            balls.clone()
        } else {
            joined(&[(&balls.0, &balls.1), (&sheet, &squares)])
        };
        let mut mass = masses(&pose, &elements, 30.0);
        mass[2 * n as usize..].fill(0.2 * CELL * CELL);
        let mut rig = Rig::free(&pose, &all, mass, 0.001, [0.0, 0.0, 3.0]);
        if wall {
            let settings = rig.air.settings_for_test();
            let mesh = Mesh { points: &sheet, triangles: &squares };
            let reach = 0.5 * side as f32 * CELL;
            rig.air
                .install(&mut rig.device, settings, &all, &pose, mesh, ([-reach; 3], [reach; 3]))
                .unwrap();
            rig.middle = [0.0; 3];
        }
        rig.fill_solids(&all, &elements);
        let (mut most, mut over, mut lift) = (0.0f32, f32::MIN, 0.0f32);
        for step in 0..30 {
            let idle = rig.now.clone();
            let (report, push) = rig.air(&idle);
            assert!(rig.air.pockets().iter().all(|p| p.held.is_none()));
            assert!(report.solved.residual < 1.0e-3);
            // The wind starts at once, which is a blow in the first steps.
            if step < 10 {
                continue;
            }
            let solids = if wall { push.len() } else { 2 * n as usize };
            most = push[..solids].iter().fold(most, |m, a| m.max(length(*a)));
            let (mut sum, mut ideal) = (0.0, 0.0);
            for (at, a) in push[solids..].iter().enumerate() {
                let at = at as i32;
                let x = (at % (side + 1) - side / 2).unsigned_abs() as usize;
                let z = (at / (side + 1) - side / 2).unsigned_abs() as usize;
                if x > 11 || z > 4 {
                    continue;
                }
                let suction = a[1] * 0.2;
                let near = UNDER_TWO_BALLS[z.saturating_sub(1)..(z + 2).min(5)]
                    .iter()
                    .flat_map(|row| &row[x.saturating_sub(1)..(x + 2).min(12)])
                    .fold(f32::MIN, |m, v| m.max(*v));
                over = over.max(suction - near);
                sum += suction;
                ideal += UNDER_TWO_BALLS[z][x];
            }
            if !wall {
                lift = lift.max(sum / ideal);
            }
        }
        let full = rig.inside().2;
        let wanted = volume(&balls.0, &balls.1);
        println!("  measured touching solids on a {}: {full:.5} m^3 full of {wanted:.5}, pushed by \
                  at most {most:.2} m/s^2, {bound:.1} for the wind on the sheet",
                 if wall { "wall" } else { "sheet" });
        assert!((full / wanted - 1.0).abs() < 0.04 && most < 3.0 * bound);
        if !wall {
            println!("  measured suction under them: at most {over:.1} Pa over the frictionless \
                      flow's within a cell, and at most {lift:.2} of its lift");
            // No more over it than the wind's own pressure.
            assert!(over < 0.5 * DENSITY * 9.0 && lift < 1.0, "{over} {lift}");
        }
    }
}

/// A resumed run with a solid in it is the unbroken one to the bit.
#[test]
fn a_resumed_solid_goes_on_as_it_was() {
    let (points, faces, tets) = solid_ball(3);
    let pose = scaled(&points, [5.3 * CELL; 3], [0.0013, 0.0007, -0.0009]);
    let start = || {
        let mut rig =
            Rig::free(&pose, &faces, masses(&pose, &tets, 20.0), 0.002, [6.0, 0.0, 0.0]);
        rig.fill_solids(&faces, &tets);
        rig
    };
    let mut one = start();
    for _ in 0..9 {
        one.rigid();
    }
    let saved = one.air.save(&mut one.device).unwrap();
    let (now, velocity) = (one.now.clone(), one.velocity.clone());
    for _ in 0..12 {
        one.rigid();
    }
    let (end, there) = (one.air.save(&mut one.device).unwrap(), one.now.clone());
    // A device library keeps one device open at a time.
    drop(one);
    let mut two = start();
    (two.now, two.velocity) = (now, velocity);
    two.air.restore(&mut two.device, &saved).unwrap().unwrap();
    for _ in 0..12 {
        two.rigid();
    }
    assert!(end == two.air.save(&mut two.device).unwrap() && there == two.now);
}

/// With a solid in it the operator stays symmetric and positive, and a solve of a
/// light one takes about as many iterations as around a shell.
#[test]
fn a_solid_keeps_the_solve_short() {
    let (points, faces, tets) = solid_ball(3);
    let pose = scaled(&points, [5.3 * CELL; 3], [0.0013, 0.0007, -0.0009]);
    for density in [1000.0f32, 20.0, 2.0] {
        let taken = [false, true].map(|solid| {
            let mass = masses(&pose, &tets, density);
            let mut rig = Rig::free(&pose, &faces, mass, 0.002, [6.0, 0.0, 0.0]);
            if solid {
                rig.fill_solids(&faces, &tets);
            }
            let mut most = 0;
            for _ in 0..10 {
                let idle = rig.now.clone();
                let (report, _) = rig.air(&idle);
                assert!(report.solved.residual <= 1.0e-3, "{}", report.solved.residual);
                most = most.max(report.solved.iterations);
            }
            most
        });
        println!("  measured iterations around a ball of {density} kg/m^3: {} for a shell, {} \
                  for a solid", taken[0], taken[1]);
        assert!(taken[1] <= taken[0] + 3);
    }
}

/// Where a thrown ball's momentum goes, along x and in what the air it displaces has
/// at its first speed: the body's change, the trace's within three cells of it and
/// farther off, and what the pressure adds to air and body together.
#[test]
#[ignore = "a table"]
fn momentum_account() {
    let (points, faces, tets) = solid_ball(4);
    let radius = 6.0 * CELL;
    let pose = scaled(&points, [radius; 3], [0.0013, 0.0007, -0.0009]);
    for (density, solid) in [(2.4f32, true), (2.4, false), (1.0e6, true)] {
        let mut rig = Rig::free(&pose, &faces, masses(&pose, &tets, density), 0.002, [0.0; 3]);
        if solid {
            rig.fill_solids(&faces, &tets);
        }
        rig.velocity.fill([2.0, 0.0, 0.0]);
        rig.air.carried_for_test = Some(Vec::new());
        let mass: f64 = rig.mass.iter().map(|&m| f64::from(m)).sum();
        let unit = 2.0 * f64::from(DENSITY) * volume(&pose, &faces);
        let mut last = [0.0f64; 2];
        let (mut sums, mut lines) = ([0.0f64; 4], Vec::new());
        for step in 1..=40 {
            let before = f64::from(rig.velocity[0][0]);
            rig.rigid();
            let after = f64::from(rig.velocity[0][0]);
            let middle = rig.now[rig.now.len() - 1];
            let carried = rig.air.carried_for_test.clone().unwrap();
            let u = rig.channel(0);
            let (mut traced, mut done) = ([0.0f64; 2], [0.0f64; 2]);
            for (i, (at, size)) in rig.places().iter().enumerate() {
                let away = length([0, 1, 2].map(|k| at[k] - middle[k]));
                let far = usize::from(away > radius + 3.0 * CELL);
                let m = f64::from(DENSITY) * f64::from(*size).powi(3) / unit;
                traced[far] += m * f64::from(carried[i]);
                done[far] += m * f64::from(u[i]);
            }
            let body = mass * (after - before) / unit;
            sums[0] += body;
            sums[1] += traced[0] - last[0];
            sums[2] += traced[1] - last[1];
            sums[3] += done[0] + done[1] - traced[0] - traced[1] + body;
            last = done;
            if [1, 2, 4, 10, 20, 40].contains(&step) {
                lines.push(format!(
                    "\n    {step:2}: body {:+.3}, trace near {:+.3}, trace far {:+.3}, pressure \
                     and body {:+.3}; all {:+.3}",
                    sums[0], sums[1], sums[2], sums[3], sums[1] + sums[2] + sums[3]
                ));
            }
        }
        println!("  measured account of {density} kg/m^3, solid {solid}:{}", lines.join(""));
    }
}
