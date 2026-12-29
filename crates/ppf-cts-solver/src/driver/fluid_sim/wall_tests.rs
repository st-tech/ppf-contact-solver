// File: fluid_sim/wall_tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Checks on colliders, at rest and moving, and on vorticity confinement.

use ppf_cts_compute::{AllocLabel, Buffer, Device};

use super::meter::Meter;
use super::air::{Air, Coupling, Report, Settings};
use super::emit_tests::cuboid;
use super::tests::{ball, length, read};
use super::vorticity::Vorticity;
use super::walls::Mesh;
use crate::data::{FixPair, VertexProp};
use crate::fluid_sim::Emitter;

const CELL: f32 = 0.01;
const DT: f32 = 0.005;

/// A simulator with walls, and with a mesh each vertex of which is either held on
/// a path or free with a mass and no stiffness.
struct Stage {
    air: Air,
    now: Vec<[f32; 3]>,
    before: Vec<[f32; 3]>,
    held: Vec<bool>,
    /// The points, the last points, the push.
    buffers: [Buffer<f32>; 3],
    prop: Buffer<VertexProp>,
    fix: Buffer<FixPair>,
    gravity: [f32; 3],
    time: f64,
    device: Meter,
}

type MeshOwned = (Vec<[f32; 3]>, Vec<[u32; 3]>);

impl Stage {
    /// `free` is the mesh, and the mass per vertex, or None for a held one.
    fn new(
        free: &[(&MeshOwned, Option<f32>)], walls: &MeshOwned, emitters: &[Emitter], reach: f32,
    ) -> Stage {
        Self::spun(free, walls, emitters, reach, CELL, 0.0)
    }

    /// The same with a cell size and a confinement.
    fn spun(
        free: &[(&MeshOwned, Option<f32>)], walls: &MeshOwned, emitters: &[Emitter], reach: f32,
        cell: f32, vorticity: f32,
    ) -> Stage {
        let (mut now, mut faces, mut prop) = (Vec::new(), Vec::new(), Vec::new());
        for ((points, triangles), mass) in free {
            let first = now.len() as u32;
            now.extend_from_slice(points);
            faces.extend(triangles.iter().map(|t| t.map(|v| first + v)));
            prop.extend((first..now.len() as u32).map(|v| VertexProp {
                area: 1.0e-4,
                mass: match mass {
                    Some(mass) => *mass,
                    None => 1.0,
                },
                fix_index: if mass.is_none() { v + 1 } else { 0 },
                ..Default::default()
            }));
        }
        let label = AllocLabel("test");
        let count = now.len();
        let mut stage = Stage {
            air: Air::default(),
            before: now.clone(),
            held: prop.iter().map(|p| p.fix_index > 0).collect(),
            buffers: Default::default(),
            prop: Buffer::default(),
            fix: Buffer::default(),
            gravity: [0.0; 3],
            time: 0.0,
            device: { let mut device = Meter::new(); device.wait().unwrap(); device },
            now,
        };
        let device = &mut stage.device;
        for buffer in &mut stage.buffers {
            buffer.size(device, 3 * count + 1, label).unwrap();
        }
        stage.prop.size(device, count + 1, label).unwrap();
        stage.prop.write(device, 0, &prop).unwrap();
        stage.fix.size(device, count + 1, label).unwrap();
        let settings = Settings {
            cell, max_cells: 4_000_000, density: 1.2, wind: [0.0; 3], vorticity,
            ..Settings::default()
        };
        let mesh = Mesh { points: &walls.0, triangles: &walls.1 };
        let bounds = ([-reach; 3], [reach; 3]);
        stage.air.install(device, settings, &faces, &stage.now, mesh, bounds).unwrap();
        stage.air.emission.install(device, emitters, 1.0).unwrap();
        stage
    }

    /// One step. A held vertex goes where `path` says.
    fn step(&mut self, path: impl Fn(usize, [f32; 3]) -> [f32; 3]) -> Report {
        let count = self.now.len();
        let target: Vec<[f32; 3]> =
            self.now.iter().enumerate().map(|(v, p)| path(v, *p)).collect();
        let device = &mut self.device;
        self.buffers[0].write(device, 0, self.now.as_flattened()).unwrap();
        self.buffers[1].write(device, 0, self.before.as_flattened()).unwrap();
        self.buffers[2].write(device, 0, &vec![0.0; 3 * count]).unwrap();
        let fix: Vec<FixPair> = target
            .iter()
            .map(|p| {
                let mut pair = FixPair::default();
                for k in 0..3 {
                    pair.position[k] = p[k];
                }
                pair
            })
            .collect();
        self.fix.write(device, 0, &fix).unwrap();
        let coupling = Coupling {
            current: self.buffers[0].handle(),
            previous: self.buffers[1].handle(),
            prop: self.prop.handle(),
            fix: self.fix.handle(),
            acceleration: self.buffers[2].handle(),
            time: self.time,
            until: self.time + f64::from(DT),
            previous_dt: DT,
            dt: DT,
            gravity: self.gravity,
        };
        // Safety: every handle is one of this stage's own buffers.
        let report = unsafe { self.air.step(device, coupling) }.unwrap().unwrap();
        self.time += f64::from(DT);
        let push = read(device, &self.buffers[2], 3 * count);
        for v in 0..count {
            let p = self.now[v];
            self.now[v] = if self.held[v] {
                target[v]
            } else {
                [0, 1, 2].map(|k| {
                    2.0 * p[k] - self.before[v][k] + DT * DT * (self.gravity[k] + push[3 * v + k])
                })
            };
            self.before[v] = p;
        }
        report
    }

    /// Set a component of the velocity, or past them a marker, from each leaf cell's
    /// center and value.
    fn fill(&mut self, channel: usize, what: impl Fn([f32; 3], f32) -> f32) {
        let value: Vec<f32> = self.cells().iter().map(|(x, _, v)| what(*x, v[channel])).collect();
        let nodes = self.air.blocks().nodes as usize;
        if channel < 3 {
            self.air.fill_for_test(&mut self.device, channel * 512 * nodes, &value);
        } else {
            self.air.mark(&mut self.device, channel - 3, &value);
        }
    }

    /// Which cells open faces join to the one at `start`, all of the finest size.
    fn joined(&mut self, start: [f32; 3]) -> Vec<bool> {
        let cells = self.cells();
        let word = read(&mut self.device, &self.air.surface.word, cells.len());
        let place = |x: [f32; 3]| x.map(|v| (v / CELL).floor() as i32);
        let home: std::collections::HashMap<[i32; 3], usize> = cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.1 < 1.01 * CELL)
            .map(|(i, c)| (place(c.0), i))
            .collect();
        let mut inside = vec![false; cells.len()];
        let mut open = vec![place(start)];
        inside[home[&open[0]]] = true;
        while let Some(at) = open.pop() {
            for dir in (0..6).filter(|dir| word[home[&at]] >> dir & 1 == 0) {
                let mut next = at;
                next[dir / 2] += if dir % 2 == 1 { 1 } else { -1 };
                if !std::mem::replace(&mut inside[home[&next]], true) {
                    open.push(next);
                }
            }
        }
        inside
    }

    /// Each leaf cell's center, size and fields.
    fn cells(&mut self) -> Vec<([f32; 3], f32, [f32; 5])> {
        let blocks = self.air.blocks();
        let (leaves, nodes) = (blocks.leaves as usize, blocks.nodes as usize);
        let level = read(&mut self.device, &blocks.level, leaves);
        let coord = read(&mut self.device, &blocks.coord, 3 * leaves);
        let value = read(&mut self.device, self.air.value(), 3 * 512 * nodes);
        let mark = self.air.marked(&mut self.device);
        let origin = self.air.frame().origin;
        (0..512 * leaves)
            .map(|cell| {
                let (node, local) = (cell / 512, cell % 512);
                let size = self.air.frame().cell * (1u32 << level[node]) as f32;
                let center = [0, 1, 2].map(|k| {
                    let at = 8 * coord[3 * node + k] as usize + (local >> (3 * k) & 7);
                    origin[k] + (at as f32 + 0.5) * size
                });
                (center, size, [0, 1, 2, 3, 4].map(|c| if c < 3 { value[512 * nodes * c + cell] } else { mark[512 * nodes * (c - 3) + cell] }))
            })
            .collect()
    }
}

fn emitter(mesh: MeshOwned, velocity: [f32; 3], transform: Vec<[f32; 12]>, dt: f64) -> Emitter {
    Emitter {
        name: "e".into(), vert: mesh.0, face: mesh.1, velocity, follow: false, start: 0.0, end: -1.0,
        transform, t0: 0.0, dt,
    }
}

fn at_rest(x: [f32; 3]) -> [f32; 12] {
    [1.0, 0.0, 0.0, x[0], 0.0, 1.0, 0.0, x[1], 0.0, 0.0, 1.0, x[2]]
}

/// A square of half side `reach` through `middle` with normal `n`, as `parts` by
/// `parts` squares.
fn plate(middle: [f32; 3], n: [f32; 3], reach: f32, parts: u32) -> MeshOwned {
    let n = n.map(|v| v / length(n));
    let aside = if n[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [0, 1, 2].map(|k| a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3])
    };
    let u = cross(n, aside);
    let u = u.map(|x| x / length(u));
    let v = cross(n, u);
    let at = |i: u32| reach * (2.0 * i as f32 / parts as f32 - 1.0);
    let points = (0..(parts + 1).pow(2))
        .map(|i| {
            let (a, b) = (at(i % (parts + 1)), at(i / (parts + 1)));
            [0, 1, 2].map(|k| middle[k] + a * u[k] + b * v[k])
        })
        .collect();
    let faces = (0..parts.pow(2))
        .flat_map(|i| {
            let a = i / parts * (parts + 1) + i % parts;
            let (b, c, d) = (a + 1, a + parts + 1, a + parts + 2);
            [[a, b, d], [a, d, c]]
        })
        .collect();
    (points, faces)
}

fn none() -> MeshOwned {
    (Vec::new(), Vec::new())
}

/// All the air on one side of a wide wall at rest is marked and is blown at it at
/// four cells a step, while an emitter runs along it. None passes: on the emitter's
/// fine cells, on the coarse ones further off, where the two meet, and where the
/// grid changes from one to the other. Behind it is exactly none, up to where some
/// may have come around the wall's edge.
#[test]
fn no_air_passes_a_wall_at_rest() {
    let turns = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.13, 1.0, 0.07], [1.0, 0.8, -0.6]];
    for n in turns {
        let m = n.map(|v: f32| v / length(n));
        let away = |x: [f32; 3]| (0..3).map(|k| m[k] * (x[k] - 0.0013)).sum::<f32>();
        let wall = plate([0.0013; 3], n, 40.0, 1);
        let along = plate([0.0; 3], n, 1.0, 1).0;
        let along = [0, 1, 2].map(|k| 0.5 * (along[1][k] - along[0][k]));
        let source = ball([0.0; 3], 3.3 * CELL, 2);
        let path = [-0.3f32, 0.3]
            .map(|x| at_rest([0, 1, 2].map(|k| x * along[k] + 5.0 * CELL * m[k])))
            .to_vec();
        let e = emitter(source, [0.0; 3], path, 0.15);
        let mut stage = Stage::new(&[], &wall, &[e], 0.3);
        stage.step(|_, p| p);
        stage.fill(3, |x, _| (away(x) > 0.0) as u32 as f32);
        let (mut sizes, mut leaks) = (std::collections::BTreeSet::new(), Vec::new());
        for step in 0..30 {
            for k in 0..3 {
                stage.fill(k, |x, v| if away(x) > 0.0 { -8.0 * m[k] } else { v });
            }
            stage.step(|_, p| p);
            for (x, size, v) in stage.cells() {
                if away(x) < 0.0 && v[3] != 0.0 && length(x) < 8.0 {
                    leaks.push((step, x, size / CELL, away(x) / size, v[3]));
                } else if away(x) > 0.0 && away(x) < size && v[3] > 0.99 {
                    sizes.insert((size / CELL).round() as u32);
                }
            }
        }
        println!("  measured wall {n:?}: {} leaks {:?}, marker at it on cells of {sizes:?}", leaks.len(), &leaks[..leaks.len().min(4)]);
        assert!(sizes.len() > 2, "the marker was not at the wall on every size");
        assert!(leaks.is_empty(), "air passed the wall {n:?}");
    }
}

/// A wall alone takes few blocks, coarse ones, and moves nothing.
#[test]
fn a_wall_at_rest_adds_no_motion() {
    let wall = plate([0.0, -0.1, 0.0], [0.05, 1.0, 0.0], 20.0, 1);
    let mut stage = Stage::new(&[], &wall, &[], 0.3);
    stage.gravity = [0.0, -9.8, 0.0];
    for _ in 0..6 {
        stage.step(|_, p| p);
    }
    let cells = stage.cells();
    let finest = cells.iter().map(|c| c.1).fold(1.0e9, f32::min);
    println!("  measured wall alone: {} blocks, finest cell {} of {CELL}", cells.len() / 512, finest);
    assert!(finest > 3.9 * CELL);
    assert!(cells.iter().all(|c| c.2 == [0.0; 5]), "a wall at rest moved the air");
}

/// A ball that starts at speed U sets the air to the flow of theory: on the axis
/// U (R / r)^3 ahead and behind, and -U/2 (R / r)^3 beside it. It is alone in the
/// simulator, and the air does not turn it.
#[test]
fn a_moving_collider_pushes_the_air_as_theory_says() {
    let radius = 10.0 * CELL;
    let mesh = ball([0.003, -0.002, 0.001], radius, 4);
    let mut stage = Stage::new(&[(&mesh, None)], &none(), &[], 0.3);
    let speed = 1.0;
    stage.step(|_, p| [p[0] + DT * speed, p[1], p[2]]);
    let (mut worst, mut seen) = (0.0f32, 0);
    for (x, size, v) in stage.cells() {
        let y = [x[0] - 0.003, x[1] + 0.002, x[2] - 0.001];
        let r = length(y);
        if size > 1.01 * CELL || !(1.3 * radius..1.6 * radius).contains(&r) {
            continue;
        }
        let c = y[0] / r;
        // u = U R^3 / (2 r^3) (3 cos n - e)
        let scale = 0.5 * speed * (radius / r).powi(3);
        let theory = [0, 1, 2].map(|k| scale * (3.0 * c * y[k] / r - if k == 0 { 1.0 } else { 0.0 }));
        worst = worst.max(length([0, 1, 2].map(|k| v[k] - theory[k])));
        seen += 1;
    }
    println!("  measured moving ball: {seen} cells, off the theory by at most {worst} of {speed}");
    assert!(seen > 1000 && worst < 0.05 * speed, "{worst}");
    let moved: Vec<[f32; 3]> = mesh.0.iter().map(|p| [p[0] + DT * speed, p[1], p[2]]).collect();
    assert!(stage.now == moved, "the air moved a held collider");
}

/// A paddle that turns stirs the air with it, tip speed 3 cells a step, and its own
/// vertices stay on their path to the bit.
#[test]
fn a_turning_paddle_stirs_the_air() {
    let mesh = plate([0.0; 3], [1.0, 0.0, 0.0], 0.15, 20);
    let mut stage = Stage::new(&[(&mesh, None)], &none(), &[], 0.3);
    let rate = 3.0 * CELL / DT / 0.15;
    for step in 1..=30 {
        let angle = rate * DT * step as f32;
        let (c, s) = (angle.cos(), angle.sin());
        let turned = |p: [f32; 3]| [c * p[0] + s * p[2], p[1], c * p[2] - s * p[0]];
        let report = stage.step(|v, _| turned(mesh.0[v]));
        assert!(report.solved.residual < 1.0e-3, "{report:?}");
        assert!(stage.now.iter().zip(&mesh.0).all(|(x, p)| *x == turned(*p)));
    }
    let (mut turning, mut within, mut fastest) = (0.0f64, 0.0f64, 0.0f32);
    for (x, size, v) in stage.cells() {
        let r = x[0].hypot(x[2]);
        fastest = fastest.max(length([v[0], v[1], v[2]]));
        if r < 0.15 && x[1].abs() < 0.1 {
            // The speed around the axis over the paddle's own there.
            let volume = f64::from(size.powi(3) * r * r);
            turning += volume * f64::from((v[0] * x[2] - v[2] * x[0]) / (r * r).max(1e-9) / rate);
            within += volume;
        }
    }
    let share = turning / within;
    println!("  measured paddle: the air in its sweep turns {share} as fast, fastest {fastest} m/s, tip {}", rate * 0.15);
    assert!(share > 0.2 && share < 1.2, "{share}");
    assert!(fastest < 4.0 * rate * 0.15, "{fastest}");
}

/// A ball passes a light free sheet without touching it. The sheet is moved, by the
/// air alone. With the ball at rest it is not.
#[test]
fn a_passing_collider_moves_a_light_sheet() {
    let sheet = plate([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.1, 16);
    let run = |speed: f32| {
        let mesh = ball([-0.25, 0.1, 0.0], 0.06, 3);
        // 50 g/m^2
        let mass = 0.05 * 0.04 / sheet.0.len() as f32;
        let mut stage = Stage::new(&[(&mesh, None), (&sheet, Some(mass))], &none(), &[], 0.35);
        for step in 1..=20 {
            let x = speed * DT * step as f32;
            stage.step(|v, p| if v < mesh.0.len() { [mesh.0[v][0] + x, mesh.0[v][1], mesh.0[v][2]] } else { p });
        }
        let first = mesh.0.len();
        assert!(stage.now[..first].iter().zip(&mesh.0).all(|(a, b)| *a == [b[0] + speed * DT * 20.0, b[1], b[2]]));
        stage.now[first..].iter().zip(&sheet.0)
            .map(|(a, b)| length([0, 1, 2].map(|k| a[k] - b[k])))
            .fold(0.0, f32::max)
    };
    let (moved, still) = (run(5.0), run(0.0));
    println!("  measured sheet beside a passing ball: moved {moved} m, beside one at rest {still} m");
    assert!(moved > 0.002 && still == 0.0);
}

/// A closed box of marked air whose wide sides sweep through the air, above a floor:
/// at a fraction of a cell a step and at several. None gets out.
#[test]
fn no_air_leaves_a_sweeping_box() {
    let half = [0.0803, 0.1204, 0.1202];
    let mesh = cuboid(half);
    let floor = plate([0.0, -0.1601, 0.0], [0.0, 1.0, 0.0], 4.0, 1);
    let outside = |x: [f32; 3], at: f32| {
        (0..3).any(|k| (x[k] - if k == 0 { at } else { 0.0 }).abs() > half[k])
    };
    for pace in [0.3f32, 0.5, 1.0, 3.4] {
        let mut stage = Stage::new(&[(&mesh, None)], &floor, &[], 0.3);
        stage.step(|v, _| mesh.0[v]);
        stage.fill(3, |x, _| !outside(x, 0.0) as u32 as f32);
        let mut leaks = Vec::new();
        for step in 1..=(12.0 / pace) as usize {
            let at = |step: usize| pace * CELL * step as f32;
            stage.step(|v, _| [mesh.0[v][0] + at(step), mesh.0[v][1], mesh.0[v][2]]);
            for (x, size, v) in stage.cells() {
                if outside(x, at(step - 1)) && v[3] != 0.0 {
                    leaks.push((step, [x[0] - at(step - 1), x[1], x[2]].map(|v| v / CELL), size / CELL, v[3]));
                }
            }
        }
        println!("  measured sweep at {pace} cells a step: {} leaks {:?}", leaks.len(), &leaks[..leaks.len().min(4)]);
        assert!(leaks.is_empty(), "air left the box");
    }
}

/// The same for a box with cut edges, whose facets lie at every angle to the grid and
/// leave notches narrower than a cell.
#[test]
fn no_air_leaves_a_sweeping_faceted_box() {
    let (points, faces) = ball([0.0; 3], 1.0, 4);
    let half = [0.0803, 0.1204, 0.1202];
    let shape = |p: [f32; 3]| {
        let most = p.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        [0, 1, 2].map(|k| p[k] / most * half[k])
    };
    let mesh: MeshOwned = (points.into_iter().map(shape).collect(), faces);
    let floor = plate([0.0, -0.1601, 0.0], [0.0, 1.0, 0.0], 4.0, 1);
    for pace in [0.3f32, 1.0, 3.4] {
        let mut stage = Stage::new(&[(&mesh, None)], &floor, &[], 0.3);
        stage.step(|v, _| mesh.0[v]);
        stage.fill(3, |x, _| within(&mesh, x) as u32 as f32);
        let (mut leaks, mut short) = (Vec::new(), Vec::new());
        for step in 1..=(12.0 / pace) as usize {
            let at = |step: usize| pace * CELL * step as f32;
            stage.step(|v, _| [mesh.0[v][0] + at(step), mesh.0[v][1], mesh.0[v][2]]);
            // What open faces join to the middle, and what may be sealed off.
            let joined = stage.joined([at(step - 1) + 0.0001, 0.0001, 0.0001]);
            for (joined, (x, _, v)) in joined.into_iter().zip(stage.cells()) {
                let y = [x[0] - at(step - 1), x[1], x[2]];
                if joined && v[3] < 0.999 {
                    short.push((step, y.map(|v| v / CELL), v[3]));
                } else if !joined && v[3] != 0.0 && !within(&mesh, y) {
                    leaks.push((step, y.map(|v| v / CELL), v[3]));
                }
            }
        }
        println!("  measured faceted sweep at {pace}: {} short {:?}, {} leaks {:?}", short.len(),
                 &short[..short.len().min(5)], leaks.len(), &leaks[..leaks.len().min(5)]);
        assert!(leaks.is_empty() && short.is_empty(), "air left the box");
    }
}

/// Whether a point is in a closed mesh, by the directions it is seen in from there.
fn within(mesh: &MeshOwned, x: [f32; 3]) -> bool {
    if (0..3).any(|k| x[k].abs() > 0.13) {
        return false;
    }
    let mut sum = 0.0;
    for t in &mesh.1 {
        let [a, b, c] = t.map(|v| [0, 1, 2].map(|k| f64::from(mesh.0[v as usize][k]) - f64::from(x[k])));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let far = |a: [f64; 3]| dot(a, a).sqrt();
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        let low = far(a) * far(b) * far(c) + dot(a, b) * far(c) + dot(b, c) * far(a) + dot(c, a) * far(b);
        sum += 2.0 * det.atan2(low);
    }
    sum.abs() > 2.0 * std::f64::consts::PI
}

/// A hash of a cell, from -1 to 1.
fn noise(i: usize) -> f32 {
    let h = (i as u32).wrapping_mul(2_654_435_761) ^ 0x9e37_79b9;
    let h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    ((h ^ (h >> 13)) >> 8) as f32 / 8_388_608.0 - 1.0
}

/// Confinement on a rough flow over fine and coarse cells, around a closed box:
/// what it gives to the air in the box, and to that around it, sums to nothing, and
/// at 0 it does nothing at all.
#[test]
fn confinement_pushes_the_air_as_a_whole_nowhere() {
    let mesh = cuboid([0.0803, 0.1204, 0.1202]);
    for strength in [0.0f32, 1.0] {
        let mut stage = Stage::new(&[(&mesh, None)], &none(), &[], 0.3);
        stage.step(|v, _| mesh.0[v]);
        let nodes = stage.air.blocks().nodes as usize;
        let cells = stage.cells();
        // Still at the domain's end, past which a push is lost.
        for c in 0..3 {
            let rough: Vec<f32> = cells.iter().enumerate()
                .map(|(i, (x, ..))| if length(*x) < 0.6 { noise(3 * i + c) } else { 0.0 })
                .collect();
            stage.air.fill_for_test(&mut stage.device, c * 512 * nodes, &rough);
        }
        let before = stage.cells();
        let mut confinement = Vorticity::default();
        let (value, stride) = (stage.air.value().handle(), 512 * nodes as u32);
        let (blocks, surface) = (stage.air.blocks(), &stage.air.surface);
        // Safety: every handle is the stage's own.
        unsafe { confinement.push(&mut stage.device, blocks, surface, value, stride, CELL, strength, DT) }.unwrap();
        let after = stage.cells();
        if strength == 0.0 {
            assert!(before == after, "a strength of 0 did something");
            continue;
        }
        let (mut sum, mut size) = ([[0.0f64; 3]; 2], [0.0f64; 2]);
        for ((x, h, a), (_, _, b)) in before.iter().zip(&after) {
            let inside = x[0].abs() < 0.0803 && x[1].abs() < 0.1204 && x[2].abs() < 0.1202;
            for k in 0..3 {
                let push = f64::from(b[k] - a[k]) * f64::from(*h).powi(3);
                sum[inside as usize][k] += push;
                size[inside as usize] += push.abs();
            }
        }
        println!("  measured push: sum {sum:?} of {size:?} (around, in the box)");
        for i in 0..2 {
            assert!(size[i] > 0.0 && sum[i].iter().all(|v| v.abs() < 1.0e-5 * size[i]));
        }
    }
}

/// A stage of still air with a vortex ring in it, a step after its start.
fn ring(cell: f32, strength: f32) -> Stage {
    let mut seed = emitter(ball([0.0; 3], 0.12, 3), [0.0; 3], vec![at_rest([0.0; 3])], 1.0);
    seed.end = 0.5 * f64::from(DT);
    let mut stage = Stage::spun(&[], &none(), &[seed], 0.15, cell, strength);
    stage.step(|_, p| p);
    // Spin around a circle of radius 0.05 in the plane of x and z.
    for k in 0..3 {
        stage.fill(k, |x, _| {
            let r = x[0].hypot(x[2]).max(1.0e-6);
            let (a, b) = (r - 0.05, x[1]);
            let s = 60.0 * (-(a * a + b * b) / 0.02f32.powi(2)).exp();
            [s * -b * x[0] / r, s * a, s * -b * x[2] / r][k]
        });
    }
    stage.step(|_, p| p);
    stage
}

fn energy(stage: &mut Stage) -> f64 {
    let square = |v: [f32; 5]| f64::from(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    stage.cells().iter().map(|(_, h, v)| square(*v) * f64::from(h.powi(3))).sum()
}

/// Confinement at 1 gives an eddy back some of the energy a step took from it, and
/// never more than that, on two sizes of cells and as the eddy ages. It is a small
/// part: it counts what a smooth flow loses by interpolation, and not what the
/// limiter and the pressure take.
#[test]
fn confinement_gives_back_less_than_a_step_takes() {
    for cell in [0.01f32, 0.005] {
        let mut stage = ring(cell, 0.0);
        let mut shares = Vec::new();
        for step in 1..=20 {
            let before = energy(&mut stage);
            stage.step(|_, p| p);
            let after = energy(&mut stage);
            if step % 5 != 0 {
                continue;
            }
            // On a copy: what it gives is taken away again.
            let nodes = stage.air.blocks().nodes as usize;
            let flow = stage.cells();
            let value = stage.air.value().handle();
            let (blocks, surface) = (stage.air.blocks(), &stage.air.surface);
            // Safety: every handle is the stage's own.
            unsafe {
                Vorticity::default().push(
                    &mut stage.device, blocks, surface, value, 512 * nodes as u32, cell, 1.0, DT,
                )
            }
            .unwrap();
            shares.push((energy(&mut stage) - after) / (before - after));
            for k in 0..3 {
                let was: Vec<f32> = flow.iter().map(|c| c.2[k]).collect();
                stage.air.fill_for_test(&mut stage.device, k * 512 * nodes, &was);
            }
        }
        println!("  measured share given back on cells of {cell}: {shares:.3?}");
        assert!(shares.iter().all(|s| *s > 0.0 && *s < 1.0));
    }
}

/// So an eddy lives longer, the more the stronger.
#[test]
fn confinement_keeps_an_eddy() {
    let kept = [0.0f32, 0.5, 1.0].map(|strength| {
        let mut stage = ring(0.01, strength);
        let first = energy(&mut stage);
        for _ in 0..40 {
            stage.step(|_, p| p);
        }
        energy(&mut stage) / first
    });
    println!("  measured energy left after 0.2 s at 0, 0.5, 1: {kept:.3?}");
    assert!(kept[0] < kept[1] && kept[1] < kept[2] && kept[2] < 1.0);
}

/// Confinement in the whole step: the air in a closed box in the wind of a passing
/// ball stays as still as without.
#[test]
fn confinement_passes_no_sheet() {
    let (shell, mover) = (cuboid([0.0803, 0.1204, 0.1202]), ball([0.0, 0.24, 0.0], 0.06, 3));
    let mut stage = Stage::spun(&[(&shell, None), (&mover, None)], &none(), &[], 0.4, CELL, 1.0);
    let fixed = shell.0.len();
    for step in 1..=20 {
        let x = 0.03 * step as f32 - 0.3;
        stage.step(|v, _| if v < fixed { shell.0[v] } else {
            let p = mover.0[v - fixed];
            [p[0] + x, p[1], p[2]]
        });
    }
    let (mut inside, mut outside) = (0.0f32, 0.0f32);
    for (x, _, v) in stage.cells() {
        let speed = length([v[0], v[1], v[2]]);
        if x[0].abs() < 0.0803 && x[1].abs() < 0.1204 && x[2].abs() < 0.1202 {
            inside = inside.max(speed);
        } else {
            outside = outside.max(speed);
        }
    }
    println!("  measured confinement beside a box: {inside} in it, {outside} around it");
    assert!(outside > 1.0 && inside < 1.0e-3 * outside);
}

/// Diagnosis: what a floor and confinement add to a step's time on this machine.
#[test]
#[ignore = "a table to read, not a check"]
fn the_time_of_walls_and_confinement() {
    let mesh = ball([0.0; 3], 0.12, 5);
    let (floor, no_floor) = (plate([0.0, -0.2, 0.0], [0.0, 1.0, 0.0], 8.0, 1), none());
    for (name, walls, strength) in
        [("ball alone", &no_floor, 0.0), ("with a floor", &floor, 0.0), ("with confinement", &no_floor, 1.0)]
    {
        let mut stage = Stage::spun(&[(&mesh, None)], walls, &[], 0.3, CELL, strength);
        let mut times = Vec::new();
        for step in 1..=20 {
            let x = 0.3 * CELL * step as f32;
            let start = std::time::Instant::now();
            stage.step(|v, _| [mesh.0[v][0] + x, mesh.0[v][1], mesh.0[v][2]]);
            times.push(start.elapsed().as_secs_f64() * 1.0e3);
        }
        times.sort_by(f64::total_cmp);
        println!("  measured time {name}: {} blocks, median step {:.1} ms", stage.air.blocks().leaves, times[10]);
    }
}
