// File: fluid_sim/cycle_tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The pressure solve's preconditioner, over shapes, meshes, sizes and weights.

use ppf_cts_compute::{AllocLabel, Buffer};

use super::blocks::Blocks;
use super::meter::Meter;
use super::pressure::{Medium, Pressure};
use super::surface::{Frame, Surface};
use super::tests::{ball, dot, noise, read};
use super::CELLS;

type Mesh = (Vec<[f32; 3]>, Vec<[u32; 3]>);

const MEDIUM: Medium = Medium { store: 3.0e-5, scale: 1.0 };
/// The weight of the ball in `the_coupled_solve_converges_whatever_the_surface_weighs`:
/// the area of one of its vertices, in cells.
const PATCH: f32 = 0.627;

/// An open sheet of `side` cells with edges of `edge`, turned by `tilt` about two
/// axes, folded in waves of height `fold`, and `off` along its normal.
fn sheet(middle: f32, side: f32, edge: f32, tilt: f32, fold: f32, off: f32) -> Mesh {
    let many = (side / edge).round() as u32;
    let ((s, c), (s2, c2)) = (tilt.sin_cos(), (0.6 * tilt).sin_cos());
    let mut points = Vec::new();
    for i in 0..=many {
        for j in 0..=many {
            let (u, v) = (i as f32 * edge - 0.5 * side, j as f32 * edge - 0.5 * side);
            let w = fold * (u * std::f32::consts::TAU / 12.0).sin() + off;
            let (x, y) = (c * u - s * w, s * u + c * w);
            let (y, z) = (c2 * y - s2 * v, s2 * y + c2 * v);
            points.push([middle + 0.21 + x, middle + 0.13 + y, middle + 0.43 + z]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..many {
        for j in 0..many {
            let a = i * (many + 1) + j;
            let b = a + many + 1;
            faces.extend(if (i + j) % 2 == 1 {
                [[a, b, a + 1], [b, b + 1, a + 1]]
            } else {
                [[a, b, b + 1], [a, b + 1, a + 1]]
            });
        }
    }
    (points, faces)
}

fn join(a: Mesh, b: Mesh) -> Mesh {
    let first = a.0.len() as u32;
    let faces = b.1.iter().map(|t| t.map(|v| v + first));
    (a.0.iter().chain(&b.0).copied().collect(), a.1.iter().copied().chain(faces).collect())
}

struct Case {
    device: Meter,
    blocks: Blocks,
    surface: Surface,
    pressure: Pressure,
    area: Vec<f32>,
}

impl Case {
    /// The mesh in a domain of 2^`top` blocks a side, finest within two cells of it.
    fn new((points, faces): Mesh, top: u32) -> Case {
        let mut device = Meter::new();
        let mut wanted = std::collections::BTreeSet::new();
        for t in &faces {
            let [low, high] = [f32::min, f32::max].map(|pick| {
                [0, 1, 2].map(|k| {
                    t.iter().map(|&v| points[v as usize][k]).reduce(pick).unwrap()
                })
            });
            let [low, high] =
                [low.map(|v| ((v - 2.0) / 8.0) as u32), high.map(|v| ((v + 2.0) / 8.0) as u32)];
            for x in low[0]..=high[0] {
                for y in low[1]..=high[1] {
                    for z in low[2]..=high[2] {
                        wanted.insert([x, y, z]);
                    }
                }
            }
        }
        let words: Vec<u32> = wanted
            .iter()
            .flat_map(|at| {
                [0, (0..3 * top as usize).map(|b| (at[b % 3] >> (b / 3) & 1) << b).sum::<u32>()]
            })
            .collect();
        let mut area = vec![0.0; points.len()];
        for t in &faces {
            let [a, b, c] = t.map(|v| points[v as usize]);
            let (p, q) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
            let n = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
            for &v in t {
                area[v as usize] += n.iter().map(|x| x * x).sum::<f32>().sqrt() / 6.0;
            }
        }
        let mut request = Buffer::<u32>::default();
        request.size(&mut device, words.len(), AllocLabel("test")).unwrap();
        request.write(&mut device, 0, &words).unwrap();
        let (mut blocks, mut surface) = (Blocks::default(), Surface::default());
        let mut pressure = Pressure::default();
        // Safety: the request holds two words a block, and the tree is built first.
        unsafe {
            let asked = words.len() as u32 / 2;
            assert!(blocks.build(&mut device, top, request.handle(), asked, 0, 1 << 15).unwrap());
            surface.install(&mut device, &faces, faces.len(), points.len(), &[]).unwrap();
            surface.average_over(&mut device, &faces, &points, 1.0).unwrap();
            surface.pose.write(&mut device, 0, points.as_flattened()).unwrap();
            surface.cut(&mut device, &blocks, Frame { origin: [0.0; 3], cell: 1.0 }).unwrap();
        }
        pressure.size(&mut device, &blocks).unwrap();
        Case { device, blocks, surface, pressure, area }
    }

    fn cells(&self) -> usize {
        (CELLS * self.blocks.leaves) as usize
    }

    /// Weigh the surface: `give` for a vertex of [`PATCH`]'s area, by area for others.
    fn weigh(&mut self, give: f32) {
        let gives: Vec<f32> = self.area.iter().map(|a| give * PATCH / a).collect();
        self.surface.give_for_test(&mut self.device, &gives);
    }

    fn prepare(&mut self) {
        let Case { device, blocks, surface, pressure, .. } = self;
        // Safety: the surface was cut on these blocks and the arrays are sized.
        unsafe { pressure.prepare(device, blocks, surface, MEDIUM).unwrap() };
    }

    /// Solve for noise: the iterations, the true residual and the seconds.
    fn solve(&mut self) -> (u32, f64, f64) {
        let cells = self.cells();
        let b = noise(3, cells);
        let start = std::time::Instant::now();
        self.prepare();
        let Case { device, blocks, surface, pressure, .. } = self;
        pressure.effort.most = 400;
        pressure.b.write(device, 0, &b).unwrap();
        pressure.x.write(device, 0, &vec![0.0; cells]).unwrap();
        // Safety: as above.
        let solved =
            unsafe { pressure.solve(device, blocks, surface, MEDIUM).unwrap() };
        let seconds = start.elapsed().as_secs_f64();
        // Safety: as above.
        unsafe { pressure.apply_for_test(device, blocks, surface, MEDIUM) };
        let product = read(device, pressure.product(), cells);
        let rest: Vec<f32> = b.iter().zip(&product).map(|(b, y)| b - y).collect();
        (solved.iterations, (dot(&rest, &rest) / dot(&b, &b)).sqrt(), seconds)
    }
}

fn shapes() -> Vec<(&'static str, Mesh, u32)> {
    let at = [32.21, 31.87, 32.43];
    vec![
        ("ball, edges of 4", ball(at, 11.3, 2), 3),
        ("ball, edges of 2", ball(at, 11.3, 3), 3),
        ("ball, edges of 1", ball(at, 11.3, 4), 3),
        ("ball, edges of 1/2", ball(at, 11.3, 5), 3),
        ("ball, edges of 1/3", ball(at, 7.5, 5), 3),
        ("flat sheet", sheet(32.0, 24.0, 1.0, 0.0, 0.0, 0.0), 3),
        ("tilted sheet", sheet(32.0, 24.0, 1.0, 0.6, 0.0, 0.0), 3),
        ("folded sheet", sheet(32.0, 24.0, 0.5, 0.3, 2.5, 0.0), 3),
        (
            "two flat sheets",
            join(sheet(32., 24., 1., 0., 0., 0.), sheet(32., 24., 1., 0., 0., 1.)),
            3,
        ),
        (
            "two tilted sheets",
            join(sheet(32., 24., 1., 0.5, 0., 0.), sheet(32., 24., 1., 0.5, 0., 1.)),
            3,
        ),
        ("ball of 22 in 128", ball([64.21, 63.87, 64.43], 22.6, 5), 4),
        ("ball of 45 in 128", ball([64.21, 63.87, 64.43], 45.2, 6), 4),
    ]
}

/// Diagnosis: iterations and seconds by shape and weight.
#[test]
#[ignore = "a table to read, not a check"]
fn pressure_table() {
    for (name, mesh, top) in shapes() {
        let mut case = Case::new(mesh, top);
        let mut line = format!("  measured {name}, {} cells, {} faces:", case.cells(), case.surface.faces);
        for give in [0.0, 0.1, 1.0, 10.0, 100.0, 1000.0] {
            case.weigh(give);
            let (iterations, residual, seconds) = case.solve();
            line += &format!(" {give}: {iterations}");
            if residual > 2e-4 {
                line += &format!(" (residual {residual:.1e})");
            }
            line += &format!(" {:.0}ms;", 1e3 * seconds);
        }
        println!("{line}");
    }
}

/// Few iterations for every shape, mesh, size of the grid and weight.
#[test]
fn the_iterations_stay_few() {
    for (name, mesh, top) in shapes() {
        let mut case = Case::new(mesh, top);
        for (give, most) in [(0.0, 8), (0.1, 8), (1.0, 8), (10.0, 10), (100.0, 16), (1000.0, 28)] {
            case.weigh(give);
            let (iterations, residual, _) = case.solve();
            assert!(residual < 2e-4, "{name}, give {give}: the true residual is {residual}");
            assert!(iterations <= most, "{name}, give {give}: {iterations} iterations");
        }
    }
}

/// A sheet of which a third is held, the rest a hundred times lighter in one place
/// than in another.
#[test]
fn the_iterations_stay_few_on_an_uneven_sheet() {
    for (name, mesh, top) in shapes().into_iter().filter(|s| s.2 == 3) {
        let mut case = Case::new(mesh, top);
        let gives: Vec<f32> = noise(11, case.area.len())
            .iter()
            .zip(&case.area)
            .map(|(&p, a)| {
                let light = 10f32.powf(1.5 * p + 0.5);
                if p < -1.0 / 3.0 { 0.0 } else { light * PATCH / a }
            })
            .collect();
        case.surface.give_for_test(&mut case.device, &gives);
        let (iterations, residual, _) = case.solve();
        println!("  measured uneven {name}: {iterations} iterations, residual {residual:.1e}");
        assert!(residual < 2e-4, "{name}: the true residual is {residual}");
        assert!(iterations <= 12, "{name}: {iterations} iterations");
    }
}

/// The cycle and the band around it are one symmetric, positive operator, whatever
/// the surface weighs.
#[test]
fn the_preconditioner_is_symmetric_and_positive() {
    for (name, mesh, top) in shapes().into_iter().filter(|s| s.2 == 3) {
        let mut case = Case::new(mesh, top);
        let cells = case.cells();
        for give in [0.0, 1.0, 100.0, 1000.0] {
            case.weigh(give);
            case.prepare();
            let mut cycle = |b: &[f32]| {
                let Case { device, blocks, surface, pressure, .. } = &mut case;
                pressure.b.write(device, 0, b).unwrap();
                // Safety: prepared for this surface just above.
                unsafe { pressure.cycle_for_test(device, blocks, surface, MEDIUM) };
                read(device, pressure.cycled(), cells)
            };
            for seed in 0..3 {
                let (u, v) = (noise(2 * seed + 5, cells), noise(2 * seed + 6, cells));
                let (mu, mv) = (cycle(&u), cycle(&v));
                let (one, other) = (dot(&v, &mu), dot(&u, &mv));
                let size = (dot(&u, &mu) * dot(&v, &mv)).sqrt();
                assert!(dot(&u, &mu) > 0.0 && dot(&v, &mv) > 0.0, "{name}, give {give}");
                assert!((one - other).abs() < 1e-5 * size, "{name}, give {give}: {one}, {other}");
            }
        }
    }
}
