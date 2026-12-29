// File: fluid_sim/tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The surface cut, the transfers and the pressure solve, on the build's device.

use ppf_cts_compute::{AllocLabel, Buffer, Device};

use super::air::{Air, Coupling, Report, Settings};
use super::blocks::Blocks;
use super::meter::{Meter, Tally};
use super::pressure::{Medium, Pressure};
use super::surface::{Frame, Surface};
use super::walls::Mesh;
use super::CELLS;
use crate::data::{FixPair, VertexProp};

mod adapt;
mod closed;
mod run;

const TOP: u32 = 3;
const RADIUS: f32 = 11.3;

/// A closed ball, in finest cells: an octahedron split `depth` times.
pub(super) fn ball(center: [f32; 3], radius: f32, depth: u32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut points: Vec<[f32; 3]> = vec![
        [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.], [0., 0., -1.],
    ];
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ];
    for _ in 0..depth {
        let mut middle = std::collections::HashMap::new();
        let mut split = |a: u32, b: u32, points: &mut Vec<[f32; 3]>| {
            *middle.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (p, q) = (points[a as usize], points[b as usize]);
                let sum = [p[0] + q[0], p[1] + q[1], p[2] + q[2]];
                let len = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
                points.push(sum.map(|v| v / len));
                points.len() as u32 - 1
            })
        };
        faces = faces
            .iter()
            .flat_map(|&[a, b, c]| {
                let (d, e, f) =
                    (split(a, b, &mut points), split(b, c, &mut points), split(c, a, &mut points));
                [[a, d, f], [d, b, e], [f, e, c], [d, e, f]]
            })
            .collect();
    }
    let placed = points.iter().map(|p| [0, 1, 2].map(|k| center[k] + radius * p[k])).collect();
    (placed, faces)
}

struct Scene {
    device: Meter,
    blocks: Blocks,
    surface: Surface,
}

/// A ball in the middle of the domain, on blocks that are finest around it.
fn scene() -> Scene {
    let mut device = Meter::new();
    let center = [32.21, 31.87, 32.43];
    let (points, faces) = ball(center, RADIUS, 4);
    let mut words = Vec::new();
    for block in 0..512u32 {
        let at = [block & 7, block >> 3 & 7, block >> 6];
        let away: f32 = (0..3)
            .map(|k| ((at[k] as f32 * 8.0 + 4.0 - center[k]).abs() - 4.0).max(0.0).powi(2))
            .sum::<f32>()
            .sqrt();
        if away < RADIUS + 2.0 {
            words.extend([0, (0..9).map(|b| (at[b % 3] >> (b / 3) & 1) << b).sum::<u32>()]);
        }
    }
    let mut request = Buffer::<u32>::default();
    request.size(&mut device, words.len(), AllocLabel("test")).unwrap();
    request.write(&mut device, 0, &words).unwrap();
    let mut blocks = Blocks::default();
    let mut surface = Surface::default();
    // Safety: the request holds two words a block, and the tree is built first.
    unsafe {
        assert!(blocks
            .build(&mut device, TOP, request.handle(), words.len() as u32 / 2, 0, 1 << 12)
            .unwrap());
        surface.install(&mut device, &faces, faces.len(), points.len(), &[]).unwrap();
        surface.average_over(&mut device, &faces, &points, 1.0).unwrap();
        surface.pose.write(&mut device, 0, points.as_flattened()).unwrap();
        surface.cut(&mut device, &blocks, Frame { origin: [0.0; 3], cell: 1.0 }).unwrap();
    }
    Scene { device, blocks, surface }
}

pub(super) fn noise(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608.0 - 1.0
        })
        .collect()
}

pub(super) fn read<T: ppf_cts_compute::Pod + Default + Clone>(
    device: &mut Meter, buffer: &Buffer<T>, count: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); count];
    buffer.read(device, 0, &mut out).unwrap();
    out
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| a as f64 * b as f64).sum()
}

/// The cells that open faces join to the ball's center are its volume, and none
/// of them is outside it.
#[test]
fn a_closed_surface_seals_its_inside() {
    let Scene { mut device, blocks, surface } = scene();
    let cells = (CELLS * blocks.leaves) as usize;
    let word = read(&mut device, &surface.word, cells);
    let level = read(&mut device, &blocks.level, blocks.leaves as usize);
    let coord = read(&mut device, &blocks.coord, 3 * blocks.leaves as usize);
    let mut at = std::collections::HashMap::new();
    for cell in 0..cells {
        let (node, local) = (cell / 512, cell % 512);
        if level[node] == 0 {
            let place = [0, 1, 2]
                .map(|k| 8 * coord[3 * node + k] as i32 + (local >> (3 * k) & 7) as i32);
            at.insert(place, cell);
        }
    }
    let mut open = vec![[32, 32, 32]];
    let mut inside = std::collections::HashSet::from([[32, 32, 32]]);
    while let Some(place) = open.pop() {
        let away: f32 = [32.21f32, 31.87, 32.43]
            .iter()
            .zip(place)
            .map(|(c, p)| (p as f32 + 0.5 - c).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(away < RADIUS + 0.01, "the inside leaks to {place:?}, {away} from the center");
        for dir in 0..6 {
            let mut next = place;
            next[dir / 2] += if dir % 2 == 1 { 1 } else { -1 };
            if word[at[&place]] >> dir & 1 == 0 && inside.insert(next) {
                assert_eq!(word[at[&next]] >> (dir ^ 1) & 1, 0, "a face is open on one side only");
                open.push(next);
            }
        }
    }
    let volume = 4.0 / 3.0 * std::f32::consts::PI * RADIUS.powi(3);
    let ratio = inside.len() as f32 / volume;
    assert!((ratio - 1.0).abs() < 0.02, "the inside holds {ratio} of the ball's volume");
}

/// The push on the vertices is the transpose of the vertices' speed at the faces.
#[test]
fn the_push_is_the_transpose_of_the_speed() {
    let Scene { mut device, blocks, mut surface } = scene();
    let vertices = surface.vertices as usize;
    let cells = (CELLS * blocks.leaves) as usize;
    let (velocity, pressure) = (noise(1, 3 * vertices), noise(2, cells));
    let label = AllocLabel("test");
    let (mut speed, mut x) = (Buffer::<f32>::default(), Buffer::<f32>::default());
    speed.size(&mut device, surface.faces as usize, label).unwrap();
    x.size(&mut device, cells, label).unwrap();
    x.write(&mut device, 0, &pressure).unwrap();
    surface.velocity.write(&mut device, 0, &velocity).unwrap();
    surface.give_for_test(&mut device, &vec![1.0; vertices]);
    device
        .run("test", |e| unsafe {
            surface.encode_gather(e, surface.velocity.handle(), speed.handle())?;
            surface.encode_push(e, &blocks, x.handle(), false, 1.0)
        })
        .unwrap();
    let faces = surface.faces as usize;
    assert!(faces > 1000, "{faces} faces are too few to test");
    let speeds = read(&mut device, &speed, faces);
    let pushes = read(&mut device, surface.push_buffer(), faces);
    let change = read(&mut device, &surface.change, 3 * vertices);
    let (at_faces, at_vertices) = (dot(&speeds, &pushes), dot(&velocity, &change));
    let size = dot(&speeds, &speeds).sqrt() * dot(&pushes, &pushes).sqrt();
    assert!((at_faces - at_vertices).abs() < 1e-6 * size, "{at_faces} against {at_vertices}");
}

/// One pressure everywhere pushes a flat sheet evenly, on meshes finer and coarser
/// than the cells and however it lies: no vertex goes ahead of its neighbors.
#[test]
fn an_even_pressure_pushes_a_flat_sheet_evenly() {
    for (edge, most) in [(0.3f32, 0.05), (0.625, 0.07), (1.0, 0.1)] {
        for turn in [[0.0f32, 0.0], [0.2, 0.0], [0.8, 0.0], [0.35, 0.26], [0.6, 0.5]] {
            let Scene { mut device, blocks, .. } = scene();
            let side = (16.0 / edge) as u32;
            let at = |i: u32, j: u32| {
                let (u, v) = ((i as f32 - 0.5 * side as f32) * edge, (j as f32 - 0.5 * side as f32) * edge);
                let (y, z) = (v * turn[1].cos(), v * turn[1].sin());
                [32.13 + u * turn[0].cos() + z * turn[0].sin(), 31.87 + y,
                 32.41 - u * turn[0].sin() + z * turn[0].cos()]
            };
            let points: Vec<[f32; 3]> =
                (0..=side).flat_map(|j| (0..=side).map(move |i| (i, j))).map(|(i, j)| at(i, j)).collect();
            let faces: Vec<[u32; 3]> = (0..side * side)
                .flat_map(|k| {
                    let (i, j) = (k % side, k / side);
                    let a = j * (side + 1) + i;
                    let (b, c, d) = (a + 1, a + side + 2, a + side + 1);
                    if (i + j) % 2 == 1 { [[a, d, c], [a, c, b]] } else { [[a, d, b], [b, d, c]] }
                })
                .collect();
            // A vertex weighs its share of the area, as in cloth.
            let mut area = vec![0.0f32; points.len()];
            for v in faces.iter().flatten() {
                area[*v as usize] += edge * edge / 6.0;
            }
            let give: Vec<f32> = area.iter().map(|a| a.recip()).collect();
            let mut surface = Surface::default();
            // Safety: the scene's blocks are built, and every array is the surface's own.
            unsafe {
                surface.install(&mut device, &faces, faces.len(), points.len(), &[]).unwrap();
                surface.average_over(&mut device, &faces, &points, 1.0).unwrap();
                surface.pose.write(&mut device, 0, points.as_flattened()).unwrap();
                surface.give_for_test(&mut device, &give);
                surface.cut(&mut device, &blocks, Frame { origin: [0.0; 3], cell: 1.0 }).unwrap();
                // Every face pushes by one; the pressure itself is not read.
                let x = surface.pose.handle();
                device.run("test", |e| surface.encode_push(e, &blocks, x, true, 1.0)).unwrap();
            }
            let change = read(&mut device, &surface.change, 3 * points.len());
            let inside = (3.5 / edge) as u32;
            // Each vertex's push per area, and its area.
            let push: Vec<(f64, f64)> = (inside..=side - inside)
                .flat_map(|j| (inside..=side - inside).map(move |i| (j * (side + 1) + i) as usize))
                .map(|v| (dot(&change[3 * v..3 * v + 3], &change[3 * v..3 * v + 3]).sqrt(), area[v] as f64))
                .collect();
            let mean = push.iter().map(|(p, a)| p * a).sum::<f64>() / push.iter().map(|p| p.1).sum::<f64>();
            let uneven = (push.iter().map(|p| (p.0 - mean).powi(2)).sum::<f64>() / push.len() as f64).sqrt();
            println!("  measured edge {edge}, turned {turn:?}: push {mean:.3} +- {uneven:.3}");
            assert!((mean - 1.0).abs() < 0.02, "edge {edge}, turned {turn:?}: the mean push is {mean}");
            assert!(uneven < most, "edge {edge}, turned {turn:?}: neighbors differ by {uneven}");
        }
    }
}

/// The coupled solve, from a surface that does not give to one a thousand times
/// lighter than the air of one cell layer: the operator is symmetric and the
/// iterations stay few. A hundred times lighter is past any cloth or film at a
/// usual cell.
#[test]
fn the_coupled_solve_converges_whatever_the_surface_weighs() {
    let Scene { mut device, blocks, mut surface } = scene();
    let vertices = surface.vertices as usize;
    let cells = (CELLS * blocks.leaves) as usize;
    let mut pressure = Pressure::default();
    pressure.size(&mut device, &blocks).unwrap();
    let (u, v) = (noise(3, cells), noise(4, cells));
    for (give, most) in [(0.0, 4), (0.1, 8), (1.0, 8), (10.0, 12), (100.0, 16), (1000.0, 24)] {
        surface.give_for_test(&mut device, &vec![give; vertices]);
        let medium = Medium { store: 3.0e-5, scale: 1.0 };
        // Safety: the surface was cut on these blocks and the arrays are sized.
        unsafe {
            pressure.prepare(&mut device, &blocks, &surface, medium).unwrap();
            let mut apply = |input: &[f32]| {
                pressure.x.write(&mut device, 0, input).unwrap();
                pressure.apply_for_test(&mut device, &blocks, &surface, medium);
                read(&mut device, pressure.product(), cells)
            };
            let (au, av) = (apply(&u), apply(&v));
            let (one, other) = (dot(&v, &au), dot(&u, &av));
            let size = dot(&u, &au);
            assert!(size > 0.0);
            assert!((one - other).abs() < 1e-5 * size, "give {give}: {one} against {other}");

            pressure.b.write(&mut device, 0, &u).unwrap();
            pressure.x.write(&mut device, 0, &vec![0.0; cells]).unwrap();
            let solved = pressure
                .solve(&mut device, &blocks, &surface, medium)
                .unwrap();
            pressure.apply_for_test(&mut device, &blocks, &surface, medium);
            let product = read(&mut device, pressure.product(), cells);
            let rest: Vec<f32> = u.iter().zip(&product).map(|(b, y)| b - y).collect();
            let residual = (dot(&rest, &rest) / dot(&u, &u)).sqrt();
            println!("give {give}: {} iterations, residual {residual:.2e}", solved.iterations);
            assert!(residual < 2e-4, "give {give}: the true residual is {residual}");
            assert!(solved.iterations <= most, "give {give}: {} iterations", solved.iterations);
        }
    }
}

// ---------------------------------------------------------------------------
// The whole step, with a solver that has no forces but gravity.

const CELL: f32 = 0.02;
const DENSITY: f32 = 1.2;

/// Each vertex's third of its triangles' area, and the volume they enclose.
fn shares(points: &[[f32; 3]], faces: &[[u32; 3]]) -> (Vec<f32>, f32) {
    let (mut area, mut volume) = (vec![0.0; points.len()], 0.0);
    for t in faces {
        let [a, b, c] = t.map(|v| points[v as usize]);
        let (p, q) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
        let n = [0, 1, 2].map(|k| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            p[i] * q[j] - p[j] * q[i]
        });
        volume += (0..3).map(|k| a[k] * n[k]).sum::<f32>() / 6.0;
        for &v in t {
            area[v as usize] += length(n) / 6.0;
        }
    }
    (area, volume)
}

struct World {
    device: Meter,
    air: Air,
    now: Vec<[f32; 3]>,
    velocity: Vec<[f32; 3]>,
    buffers: [Buffer<f32>; 3],
    prop: Buffer<VertexProp>,
    fix: Buffer<FixPair>,
    gravity: [f32; 3],
    dt: f32,
    /// Whether a ball that is not held goes along the path all the same.
    led: bool,
    /// The last step of the air alone: its seconds, what it asked of the device,
    /// and the seconds of all steps by region where the meter keeps them.
    took: f64,
    last: Tally,
    spent: std::collections::BTreeMap<&'static str, f64>,
    time: f64,
}

impl World {
    /// A ball of `cells` cells in radius whose shell weighs `mass` times the air
    /// in it, held on a path when `held`.
    fn ball(cells: f32, mass: f32, held: bool, wind: [f32; 3], gravity: [f32; 3]) -> World {
        Self::ball_of(4, cells, mass, held, wind, gravity)
    }

    fn ball_of(
        depth: u32, cells: f32, mass: f32, held: bool, wind: [f32; 3], gravity: [f32; 3],
    ) -> World {
        let mut device = Meter::new();
        let (now, faces) = ball([0.003, -0.002, 0.001], cells * CELL, depth);
        // An even shell: each vertex weighs its share of the area.
        let (area, volume) = shares(&now, &faces);
        let whole: f32 = area.iter().sum();
        let label = AllocLabel("test");
        let count = now.len();
        let mut world = World {
            air: Air::default(),
            velocity: vec![[0.0; 3]; count],
            buffers: Default::default(),
            prop: Buffer::default(),
            fix: Buffer::default(),
            gravity,
            dt: 0.005,
            led: false,
            took: 0.0,
            last: Tally::default(),
            spent: Default::default(),
            time: 0.0,
            device: { device.wait().unwrap(); device },
            now,
        };
        let device = &mut world.device;
        for buffer in &mut world.buffers {
            buffer.size(device, 3 * count, label).unwrap();
        }
        let prop: Vec<VertexProp> = (0..count)
            .map(|v| VertexProp {
                area: area[v],
                mass: mass * DENSITY * volume * area[v] / whole,
                fix_index: if held { v as u32 + 1 } else { 0 },
                ..Default::default()
            })
            .collect();
        world.prop.size(device, count, label).unwrap();
        world.prop.write(device, 0, &prop).unwrap();
        world.fix.size(device, count, label).unwrap();
        let settings = Settings {
            cell: CELL, max_cells: 4_000_000, density: DENSITY, wind,
            ..Settings::default()
        };
        let reach = cells * CELL;
        world
            .air
            .install(device, settings, &faces, &world.now, Mesh::default(), ([-reach; 3], [reach; 3]))
            .unwrap();
        world
    }

    /// One step; a held ball moves with `path`.
    fn step(&mut self, path: [f32; 3]) -> Report {
        self.step_with(&|_| path)
    }

    /// One step; what is held moves with the velocity `path` gives for its place.
    fn step_with(&mut self, path: &dyn Fn([f32; 3]) -> [f32; 3]) -> Report {
        let (dt, count) = (self.dt, self.now.len());
        let before: Vec<[f32; 3]> = (0..count)
            .map(|v| [0, 1, 2].map(|k| self.now[v][k] - dt * self.velocity[v][k]))
            .collect();
        let device = &mut self.device;
        self.buffers[0].write(device, 0, self.now.as_flattened()).unwrap();
        self.buffers[1].write(device, 0, before.as_flattened()).unwrap();
        self.buffers[2].write(device, 0, &vec![0.0; 3 * count]).unwrap();
        let fix: Vec<FixPair> = self
            .now
            .iter()
            .map(|&p| {
                let (mut pair, path) = (FixPair::default(), path(p));
                for k in 0..3 {
                    pair.position[k] = p[k] + dt * path[k];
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
            until: self.time + f64::from(dt),
            previous_dt: dt,
            dt,
            gravity: self.gravity,
        };
        // The solver's side is written and waited for outside the air's account.
        device.wait().unwrap();
        device.tally = Tally::default();
        if let Some(seconds) = &mut device.seconds {
            seconds.clear();
        }
        let start = std::time::Instant::now();
        // Safety: every handle is one of this world's own buffers.
        let report = unsafe { self.air.step(device, coupling) }.unwrap().unwrap();
        device.wait().unwrap();
        self.took = start.elapsed().as_secs_f64();
        self.last = device.tally;
        for (region, seconds) in device.seconds.iter().flatten() {
            *self.spent.entry(region).or_default() += seconds;
        }
        self.time += f64::from(dt);
        let push = read(device, &self.buffers[2], 3 * count);
        let held = self.led || read(device, &self.prop, 1)[0].fix_index > 0;
        for v in 0..count {
            let path = path(self.now[v]);
            for k in 0..3 {
                self.velocity[v][k] = if held {
                    path[k]
                } else {
                    self.velocity[v][k] + dt * (self.gravity[k] + push[3 * v + k])
                };
                self.now[v][k] += dt * self.velocity[v][k];
            }
        }
        report
    }

    /// Each leaf cell's center and size, with its velocity and its two markers.
    fn cells(&mut self) -> Vec<([f32; 3], f32, [f32; 5])> {
        let blocks = self.air.blocks();
        let (leaves, nodes, top) = (blocks.leaves as usize, blocks.nodes as usize, blocks.top);
        let level = read(&mut self.device, &blocks.level, leaves);
        let coord = read(&mut self.device, &blocks.coord, 3 * leaves);
        let value = read(&mut self.device, self.air.value(), 3 * 512 * nodes);
        let mark = self.air.marked(&mut self.device);
        let half = 0.5 * 8.0 * CELL * (1u32 << top) as f32;
        (0..512 * leaves)
            .map(|cell| {
                let (node, local) = (cell / 512, cell % 512);
                let size = CELL * (1u32 << level[node]) as f32;
                let center = [0, 1, 2].map(|k| {
                    let at = 8 * coord[3 * node + k] as usize + (local >> (3 * k) & 7);
                    (at as f32 + 0.5) * size - half
                });
                (center, size, [0, 1, 2, 3, 4].map(|c| if c < 3 { value[512 * nodes * c + cell] } else { mark[512 * nodes * (c - 3) + cell] }))
            })
            .collect()
    }

    /// Which cells open faces join to the ball's center.
    fn enclosed(&mut self) -> Vec<bool> {
        let center = self.center();
        let cells = self.cells();
        let word = read(&mut self.device, &self.air.surface.word, cells.len());
        // The lower corner of a cell, in finest cells, and the cell of each finest
        // place around the ball.
        let corner = |at: [f32; 3], size: f32| at.map(|x| ((x - 0.5 * size) / CELL).round() as i32);
        let mut home = std::collections::HashMap::new();
        for (cell, &(at, size, _)) in cells.iter().enumerate() {
            if length([0, 1, 2].map(|k| at[k] - center[k])) > 16.0 * CELL {
                continue;
            }
            let (low, side) = (corner(at, size), (size / CELL).round() as i32);
            for i in 0..side.pow(3) {
                let place = [low[0] + i % side, low[1] + i / side % side, low[2] + i / side / side];
                home.insert(place, cell);
            }
        }
        let mut inside = vec![false; cells.len()];
        let mut open = vec![home[&center.map(|x| (x / CELL).floor() as i32)]];
        inside[open[0]] = true;
        while let Some(cell) = open.pop() {
            let (at, size, _) = cells[cell];
            assert!(length([0, 1, 2].map(|k| at[k] - center[k])) < 12.0 * CELL, "the ball is open");
            let (low, side) = (corner(at, size), (size / CELL).round() as i32);
            for dir in (0..6).filter(|dir| word[cell] >> dir & 1 == 0) {
                for i in 0..side.pow(2) {
                    let mut place = low;
                    place[dir / 2] += if dir % 2 == 1 { side } else { -1 };
                    place[(dir / 2 + 1) % 3] += i % side;
                    place[(dir / 2 + 2) % 3] += i / side;
                    let next = home[&place];
                    if !std::mem::replace(&mut inside[next], true) {
                        open.push(next);
                    }
                }
            }
        }
        inside
    }

    /// The middle of the ball where the air last saw it, a step behind `now`.
    fn center(&mut self) -> [f32; 3] {
        let count = self.now.len();
        let pose = read(&mut self.device, &self.air.surface.pose, 3 * count);
        [0, 1, 2].map(|k| (0..count).map(|v| pose[3 * v + k]).sum::<f32>() / count as f32)
    }
}

pub(super) fn length(v: [f32; 3]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// A shell as heavy as the air in it, with no stiffness, falling from rest.
///
/// The air pushes along the normal only, so along itself the shell falls freely.
/// Its normal speed is U cos(theta): the pressure over the shell's mass per area,
/// density R / 3, answers with density R U' of the air inside and half that of
/// the air outside, so U' (1/3 + 3/2) = g / 3 and U' = 2 g / 11. The mean fall is
/// 2/3 g of the sliding and U' / 3 of the normal motion.
fn falling_shell(depth: u32, cells: f32) -> (f32, f32) {
    let mut world = World::ball_of(depth, cells, 1.0, false, [0.0; 3], [0.0, -9.8, 0.0]);
    let normal: Vec<[f32; 3]> = world.now.iter().map(|p| p.map(|v| v / length(*p))).collect();
    let steps = 4;
    for _ in 0..steps {
        let report = world.step([0.0; 3]);
        assert!(report.solved.iterations <= 12, "{report:?}");
    }
    let free = -9.8 * steps as f32 * world.dt;
    let area: Vec<f32> =
        read(&mut world.device, &world.prop, world.now.len()).iter().map(|p| p.area).collect();
    let whole: f32 = area.iter().sum();
    let mean = world.velocity.iter().zip(&area).map(|(v, a)| a * v[1]).sum::<f32>() / whole / free;
    let (mut with, mut square) = (0.0, 0.0);
    for ((v, n), a) in world.velocity.iter().zip(&normal).zip(&area) {
        with += a * (0..3).map(|k| v[k] * n[k]).sum::<f32>() * n[1];
        square += a * n[1] * n[1];
    }
    println!("  measured fall at depth {depth}, {cells} cells: normal {} of 0.1818, mean {mean} of 0.7273",
             with / square / free);
    (with / square / free, mean)
}

/// Whatever the mesh's fineness, from edges of a cell and a half to a third of one.
/// A coarser ball is no sphere to the theory: its facets meet at 18 degrees and
/// more, so a vertex cannot slide along one without pushing on the next.
#[test]
fn a_falling_shell_carries_the_air_it_must() {
    let fell: Vec<(f32, f32)> = (3..=5).map(|depth| falling_shell(depth, 10.0)).collect();
    for (along, mean) in fell {
        assert!((along - 0.1818).abs() < 0.03, "the normal motion is {along} g");
        assert!((mean - 0.7273).abs() < 0.03, "the mean fall is {mean} g");
    }
}

/// Diagnosis: the normal fall by mesh and by cell, each on its own thread.
#[test]
#[ignore = "a table to read, not a check"]
fn falling_shell_table() {
    let cases = [(3, 5.0), (4, 5.0), (3, 10.0), (4, 10.0), (5, 10.0), (3, 20.0), (4, 20.0), (5, 20.0)];
    let runs: Vec<_> = cases
        .map(|(depth, cells)| std::thread::spawn(move || (depth, cells, falling_shell(depth, cells))))
        .into_iter()
        .collect();
    for run in runs {
        let (depth, cells, (normal, mean)) = run.join().unwrap();
        println!("  measured table: depth {depth} cells {cells}: normal {normal:.4} mean {mean:.4}");
    }
}

/// The grid takes a curved sheet as steps of a cell, an error that halves with the
/// cell. The mesh is refined with it.
#[test]
fn the_falling_shell_converges_with_the_cell() {
    let errors: Vec<f32> = [(2, 5.0), (3, 10.0), (4, 20.0)]
        .map(|(depth, cells)| (falling_shell(depth, cells).0 - 0.1818).abs())
        .to_vec();
    println!("  measured errors by cell: {errors:?}");
    assert!(errors[2] < 0.65 * errors[1] && errors[1] < 0.65 * errors[0], "{errors:?}");
}

/// Wind around a held ball leaves the air in it still.
#[test]
fn no_velocity_crosses_a_sheet() {
    let mut world = World::ball(10.0, 1.0, true, [5.0, 0.0, 0.0], [0.0; 3]);
    for _ in 0..8 {
        world.step([0.0; 3]);
    }
    let (mut inside, mut outside) = (0.0f32, 0.0f32);
    for (at, _, value) in world.cells() {
        let speed = length([value[0], value[1], value[2]]);
        if length(at) < 9.0 * CELL {
            inside = inside.max(speed);
        } else {
            outside = outside.max(speed);
        }
    }
    println!("  measured speed: {inside:.2e} inside, {outside} outside");
    assert!(outside > 5.0);
    assert!(inside < 5.0e-3 * 5.0, "{inside} m/s crossed the sheet");
}

/// A ball moves eight cells, `pace` a step, full of one marker and with a soft blob of
/// another in its middle. Every cell it encloses stays full, every other stays empty,
/// and the blob keeps its amount.
fn a_marker_stays_in_a_ball_moving(pace: f32) {
    let mut world = World::ball(10.0, 1.0, true, [0.0; 3], [0.0; 3]);
    world.step([0.0; 3]);
    let center = world.center();
    let full: Vec<f32> =
        world.enclosed().iter().map(|&inside| if inside { 1.0 } else { 0.0 }).collect();
    let soft: Vec<f32> = world
        .cells()
        .iter()
        .map(|(at, _, _)| {
            let away = length([0, 1, 2].map(|k| at[k] - center[k])) / (7.0 * CELL);
            // Smooth to its edge, where the cubic would else cut its values and add to it.
            (1.0 - away * away).max(0.0).powi(4)
        })
        .collect();
    world.air.mark(&mut world.device, 0, &full);
    world.air.mark(&mut world.device, 1, &soft);
    let blob = |world: &mut World| -> f64 {
        world.cells().iter().map(|(_, size, value)| (value[4] * size.powi(3)) as f64).sum()
    };
    let before = blob(&mut world);
    for _ in 0..(8.0 / pace) as u32 {
        world.step([pace * CELL / world.dt, 0.0, 0.0]);
    }
    let kept = blob(&mut world) / before;
    let (mut least, mut most, mut lost, mut leaked) = (1.0f32, 0.0f32, 0, 0);
    for (inside, (_, _, value)) in world.enclosed().into_iter().zip(world.cells()) {
        if inside {
            least = least.min(value[3]);
            lost += (value[3] < 0.999) as u32;
        } else {
            most = most.max(value[3]);
            leaked += (value[3] > 1.0e-3) as u32;
        }
    }
    println!("  measured marker at {pace}: least inside {least} ({lost} cells short), most outside {most} ({leaked} cells), blob {kept}");
    assert_eq!((lost, leaked), (0, 0), "air crossed the sheet");
    assert!((kept - 1.0).abs() < 0.03, "{kept} of the blob is left");
}

#[test]
fn no_air_crosses_a_slow_sheet() {
    a_marker_stays_in_a_ball_moving(0.5);
}

#[test]
fn no_air_crosses_a_creeping_sheet() {
    a_marker_stays_in_a_ball_moving(0.11);
}

#[test]
fn no_air_crosses_a_sheet_that_passes_cells_whole() {
    a_marker_stays_in_a_ball_moving(2.7);
}

/// A step with no new tree tells the host a few sizes, norms and sums a pocket, not
/// fields. So sixty times the vertices and ten times the cells add only what a deeper
/// tree does, two words a level of the cycle, and eight words for every look more at
/// the residual.
#[test]
fn a_step_reads_back_no_more_from_a_larger_scene() {
    const LOOKS: u64 = 3;
    let runs = [(2, 5.0), (5, 30.0)].map(|(depth, cells)| {
        let mut world = crossing(cells, depth);
        // The first steps write what a buffer holds from then on.
        for _ in 0..4 {
            world.step(ACROSS);
        }
        let steps: Vec<(Report, Tally)> =
            (0..12).map(|_| (world.step(ACROSS), world.last)).filter(|s| !s.0.rebuilt).collect();
        for (report, tally) in &steps {
            println!(
                "  measured {} cells, {} vertices, {} iterations, {tally:?}",
                report.cells, world.now.len(), report.solved.iterations
            );
        }
        let read = steps.iter().map(|s| s.1.bytes_read);
        let written = steps.iter().map(|s| s.1.bytes_written).max().unwrap();
        let least = steps.iter().map(|s| s.0.cells).min().unwrap();
        (least, world.now.len(), world.air.blocks().top, read.clone().min().unwrap(),
         read.max().unwrap(), written)
    });
    let [small, large] = runs;
    assert!(large.0 > 8 * small.0 && large.1 > 60 * small.1, "{runs:?}");
    let deeper = u64::from(large.2 - small.2);
    assert!(large.4 <= small.3 + 8 * deeper + 32 * LOOKS, "bytes read back: {runs:?}");
    assert!(large.5 == small.5, "bytes written: {runs:?}");
}

/// A ball of `cells` cells in radius going across a wind, for the timings.
fn crossing(cells: f32, depth: u32) -> World {
    World::ball_of(depth, cells, 1.0, true, [5.0, 0.0, 0.0], [0.0; 3])
}

const ACROSS: [f32; 3] = [0.0, 1.5, 0.0];

/// Milliseconds a step by region, once as a solve runs and once with every
/// submission waited for, which is what tells the regions apart.
fn timing(mut world: World) {
    const STEPS: u32 = 24;
    for _ in 0..12 {
        world.step(ACROSS);
    }
    for round in 0..3 {
        let (mut seconds, mut iterations, mut rebuilt, mut held) = (0.0, 0, 0, 0);
        for _ in 0..STEPS {
            let report = world.step(ACROSS);
            seconds += world.took;
            iterations += report.solved.iterations;
            rebuilt += report.rebuilt as u32;
            held = report.cells;
        }
        let per = STEPS as f64;
        println!(
            "  measured round {round}: {held} cells, {} faces, {:.2} ms a step, {:.1} iterations, \
             {rebuilt} rebuilds of {STEPS}, {} band steps, a step {:?}",
            world.air.surface.faces, 1e3 * seconds / per, iterations as f64 / per,
            world.air.band_steps(), world.last
        );
    }
    // The state itself, to tell whether a change of the code changed the air.
    let nodes = world.air.blocks().nodes as usize;
    let cells = 512 * world.air.blocks().leaves as usize;
    let value = read(&mut world.device, world.air.value(), 4 * 512 * nodes);
    let mut hash = 0xcbf29ce484222325u64;
    let mut size = [0.0f64; 4];
    for channel in 0..4 {
        for v in &value[512 * nodes * channel..][..cells] {
            hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
            size[channel] += *v as f64 * *v as f64;
        }
    }
    println!("  measured state {hash:016x}, lengths {:?}", size.map(f64::sqrt));
    world.device.seconds = Some(Default::default());
    for _ in 0..STEPS {
        world.step(ACROSS);
    }
    let regions = world.spent.clone();
    for (region, seconds) in &regions {
        println!("  measured {region:16} {:8.3} ms", 1e3 * seconds / STEPS as f64);
    }
    println!("  measured {:16} {:8.3} ms", "all", 1e3 * regions.values().sum::<f64>() / STEPS as f64);
}

/// The same ball weighing so much for its area, in kg/m2, led along the way: with no
/// stiffness of its own it would crumple. Paper weighs 0.08.
fn light(weight: f32, cells: f32, depth: u32) -> World {
    let mass = weight / (DENSITY * cells * CELL / 3.0);
    let mut world = World::ball_of(depth, cells, mass, false, [5.0, 0.0, 0.0], [0.0; 3]);
    world.led = true;
    world
}

#[test]
#[ignore = "a timing to read, not a check"]
fn timing_paper_small() {
    timing(light(0.08, 5.0, 4));
}

#[test]
#[ignore = "a timing to read, not a check"]
fn timing_paper_middle() {
    timing(light(0.08, 12.0, 5));
}

#[test]
#[ignore = "a timing to read, not a check"]
fn timing_paper_large() {
    timing(light(0.08, 62.0, 7));
}

/// Light enough for the cut cells' own solve.
#[test]
#[ignore = "a timing to read, not a check"]
fn timing_film_small() {
    timing(light(0.002, 5.0, 4));
}

/// Light enough for the cut cells' own solve.
#[test]
#[ignore = "a timing to read, not a check"]
fn timing_film_middle() {
    timing(light(0.002, 12.0, 5));
}

/// Light enough for the cut cells' own solve.
#[test]
#[ignore = "a timing to read, not a check"]
fn timing_film_large() {
    timing(light(0.002, 62.0, 7));
}

#[test]
#[ignore = "a timing to read, not a check"]
fn timing_small() {
    timing(crossing(5.0, 4));
}

#[test]
#[ignore = "a timing to read, not a check"]
fn timing_middle() {
    timing(crossing(12.0, 5));
}

#[test]
#[ignore = "a timing to read, not a check"]
fn timing_large() {
    timing(crossing(62.0, 7));
}

/// Diagnosis: what a step does to a blob's amount, by the ball's size and pace.
#[test]
#[ignore = "a table to read, not a check"]
fn blob_table() {
    let cases = [(10.0, 0.0), (10.0, 0.11), (10.0, 0.5), (24.0, 0.0), (24.0, 0.11), (24.0, 0.5)];
    let runs: Vec<_> = cases.map(|(cells, pace)| std::thread::spawn(move || {
        let mut world = World::ball(cells, 1.0, true, [0.0; 3], [0.0; 3]);
        world.step([0.0; 3]);
        world.step([pace * CELL / world.dt, 0.0, 0.0]);
        let center = world.center();
        let soft: Vec<f32> = world.cells().iter().map(|(at, _, _)| {
            let away = length([0, 1, 2].map(|k| at[k] - center[k])) / (7.0 * CELL);
            (1.0 - away * away).max(0.0).powi(2)
        }).collect();
        world.air.mark(&mut world.device, 1, &soft);
        let mut line = Vec::new();
        for step in 0..=16 {
            if step > 0 { world.step([pace * CELL / world.dt, 0.0, 0.0]); }
            if step % 4 == 0 {
                let (mut sum, mut most) = (0.0f64, 0.0f32);
                for (_, size, v) in world.cells() { sum += (v[4] * size.powi(3)) as f64; most = most.max(v[4]); }
                line.push((sum / (CELL as f64).powi(3), most));
            }
        }
        let levels = world.cells().iter().filter(|c| length([0, 1, 2].map(|k| c.0[k])) < 7.0 * CELL).map(|c| (c.1 / CELL) as u32).max();
        (cells, pace, levels, line)
    })).into_iter().collect();
    for run in runs { println!("  measured blob {:?}", run.join().unwrap()); }
}
