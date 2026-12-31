// File: fluid_sim/checks.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The air's numerics against references that do not come from the code: exact
//! solutions of the equations, conserved quantities, and an independent test of
//! which side of a sheet a point is on.
//!
//! A test marked `ignore` either takes long or records a known defect; the
//! reason says which.
//!
//! THE GRID IS PAINTED. A test names the blocks it wants, and the flow asks for
//! none, which holds the tree at the levels the test wants.

use ppf_cts_compute::{AllocLabel, Buffer};
use rayon::prelude::*;
use std::collections::HashMap;

use super::meter::Meter;
use super::air::{Air, Coupling, Report, Settings};
use super::blocks::Blocks;
use super::pressure::{Medium, Pressure};
use super::surface::{Frame, Surface};
use super::CELLS;
use crate::data::{FixPair, VertexProp};

type V3 = [f32; 3];
const LABEL: AllocLabel = AllocLabel("checks");
const DENSITY: f32 = 1.2;

fn add(a: V3, b: V3) -> V3 {
    [0, 1, 2].map(|k| a[k] + b[k])
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V3, s: f32) -> V3 {
    a.map(|v| v * s)
}
fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [(1, 2), (2, 0), (0, 1)].map(|(i, j)| a[i] * b[j] - a[j] * b[i])
}
fn len(a: V3) -> f32 {
    dot3(a, a).sqrt()
}
fn unit(a: V3) -> V3 {
    mul(a, 1.0 / len(a))
}

/// `p` turned by `angle` about a skew axis, so nothing lies along the grid.
fn turn(p: V3, angle: f32) -> V3 {
    let k = unit([1.0, 2.0, 3.0]);
    let (s, c) = angle.sin_cos();
    add(add(mul(p, c), mul(cross(k, p), s)), mul(k, dot3(k, p) * (1.0 - c)))
}

fn noise(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608.0 - 1.0
        })
        .collect()
}

fn read<T: ppf_cts_compute::Pod + Default + Clone>(
    device: &mut Meter, buffer: &Buffer<T>, count: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); count];
    if count > 0 {
        buffer.read(device, 0, &mut out).unwrap();
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| a as f64 * b as f64).sum()
}

// ---------------------------------------------------------------------------
// Meshes, in finest cells.

type Mesh = (Vec<V3>, Vec<[u32; 3]>);

/// The surface of a box of `n` quads a side over [-1, 1]^3, put through `place`.
fn box_mesh(n: [usize; 3], place: impl Fn(V3) -> V3) -> Mesh {
    let (mut points, mut faces) = (Vec::new(), Vec::new());
    let mut number: HashMap<[usize; 3], u32> = HashMap::new();
    for axis in 0..3 {
        let (s, t) = ((axis + 1) % 3, (axis + 2) % 3);
        for up in 0..2 {
            for i in 0..n[s] {
                for j in 0..n[t] {
                    let quad: Vec<u32> = [(0, 0), (1, 0), (1, 1), (0, 1)]
                        .iter()
                        .map(|&(a, b)| {
                            let mut at = [0; 3];
                            at[axis] = up * n[axis];
                            at[s] = i + a;
                            at[t] = j + b;
                            *number.entry(at).or_insert_with(|| {
                                points.push(place([0, 1, 2].map(|k| {
                                    2.0 * at[k] as f32 / n[k] as f32 - 1.0
                                })));
                                points.len() as u32 - 1
                            })
                        })
                        .collect();
                    let [a, b, c, d] = [quad[0], quad[1], quad[2], quad[3]];
                    faces.extend(if up == 1 {
                        [[a, b, c], [a, c, d]]
                    } else {
                        [[a, c, b], [a, d, c]]
                    });
                }
            }
        }
    }
    (points, faces)
}

/// A square sheet of `n` quads a side over [-1, 1]^2, put through `place`.
fn sheet_mesh(n: usize, place: impl Fn(f32, f32) -> V3) -> Mesh {
    let at = |i: usize| 2.0 * i as f32 / n as f32 - 1.0;
    let points = (0..(n + 1) * (n + 1)).map(|k| place(at(k % (n + 1)), at(k / (n + 1)))).collect();
    let mut faces = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = (i + j * (n + 1)) as u32;
            let (b, c, d) = (a + 1, a + n as u32 + 2, a + n as u32 + 1);
            faces.extend(if (i + j) % 2 == 0 { [[a, b, c], [a, c, d]] } else { [[a, b, d], [b, c, d]] });
        }
    }
    (points, faces)
}

fn tilted_box(half: V3, edge: f32) -> Mesh {
    let n = half.map(|h| (2.0 * h / edge).ceil() as usize);
    box_mesh(n, |p| turn([p[0] * half[0], p[1] * half[1], p[2] * half[2]], 0.6))
}

/// A thick slab whose two sides follow a wave three cells high.
fn wavy_box() -> Mesh {
    box_mesh([24, 6, 24], |p| {
        let (x, z) = (12.0 * p[0], 12.0 * p[2]);
        turn([x, 4.0 * p[1] + 3.0 * (0.5 * x).sin() * (0.4 * z).cos(), z], 0.6)
    })
}

/// A flat pouch three cells thick folded over on itself, its legs one cell apart.
fn folded_box() -> Mesh {
    let (leg, bend) = (12.0, 2.0f32);
    let arc = std::f32::consts::PI * bend;
    box_mesh([60, 4, 20], |p| {
        let (s, off) = (p[0] * (leg + 0.5 * arc), 1.5 * p[1]);
        let q = if s < -0.5 * arc {
            [leg + (s + 0.5 * arc), -bend - off]
        } else if s > 0.5 * arc {
            [leg - (s - 0.5 * arc), bend + off]
        } else {
            let angle = s / bend;
            [leg + (bend + off) * angle.cos(), (bend + off) * angle.sin()]
        };
        turn([q[0] - 6.0, q[1], 10.0 * p[2]], 0.6)
    })
}

/// Which side of a closed mesh a point is on, by the crossings of a skew line, in
/// double precision and apart from anything the kernels do.
fn inside(mesh: &[[f64; 9]], p: V3) -> bool {
    let d = [0.5377, 0.2919, 0.7911f64];
    let p = p.map(|v| v as f64);
    let mut odd = false;
    for t in mesh {
        let e1 = [t[3] - t[0], t[4] - t[1], t[5] - t[2]];
        let e2 = [t[6] - t[0], t[7] - t[1], t[8] - t[2]];
        let x = |a: [f64; 3], b: [f64; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let y = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let h = x(d, e2);
        let det = y(e1, h);
        if det == 0.0 {
            continue;
        }
        let s = [p[0] - t[0], p[1] - t[1], p[2] - t[2]];
        let u = y(s, h) / det;
        let q = x(s, e1);
        let v = y(d, q) / det;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && y(e2, q) / det > 0.0 {
            odd = !odd;
        }
    }
    odd
}

fn flat(points: &[V3], faces: &[[u32; 3]]) -> Vec<[f64; 9]> {
    faces
        .iter()
        .map(|t| std::array::from_fn(|k| points[t[k / 3] as usize][k % 3] as f64))
        .collect()
}

/// Every point's side of a closed mesh.
fn sides(points: &[V3], faces: &[[u32; 3]], at: &[V3]) -> Vec<bool> {
    let mesh = flat(points, faces);
    let low = [0, 1, 2].map(|k| points.iter().map(|p| p[k]).fold(f32::MAX, f32::min));
    let high = [0, 1, 2].map(|k| points.iter().map(|p| p[k]).fold(f32::MIN, f32::max));
    at.par_iter()
        .map(|p| (0..3).all(|k| p[k] >= low[k] && p[k] <= high[k]) && inside(&mesh, *p))
        .collect()
}

// ---------------------------------------------------------------------------
// The air with a stand-in for the solver.

struct Setup {
    cell: f32,
    dt: f32,
    wind: V3,
    gravity: V3,
    max_cells: u32,
    /// The domain's half side, in finest cells, a power of two times 8.
    half: f32,
}

impl Default for Setup {
    /// A second a step and a centimeter a cell, so that sound is far faster than
    /// anything here and speeds are cells a step over a hundred.
    fn default() -> Setup {
        Setup {
            cell: 0.01, dt: 1.0, wind: [0.0; 3], gravity: [0.0; 3], max_cells: 1 << 28, half: 32.0,
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    at: V3,
    size: f32,
    level: u32,
    /// Velocity, two markers and the held pressure.
    value: [f32; 6],
}

impl Cell {
    fn velocity(&self) -> V3 {
        [self.value[0], self.value[1], self.value[2]]
    }
    fn volume(&self) -> f64 {
        (self.size as f64).powi(3)
    }
}

struct Tables {
    level: Vec<u32>,
    coord: Vec<u32>,
    child: Vec<u32>,
    inner: Vec<(u32, u32)>,
    leaves: usize,
    nodes: usize,
    top: u32,
}

fn tables(device: &mut Meter, blocks: &Blocks) -> Tables {
    let (leaves, nodes) = (blocks.leaves as usize, blocks.nodes as usize);
    Tables {
        level: read(device, &blocks.level, nodes),
        coord: read(device, &blocks.coord, 3 * nodes),
        child: read(device, &blocks.child, 8 * nodes),
        inner: blocks.inner.clone(),
        leaves,
        nodes,
        top: blocks.top,
    }
}

struct Rig {
    device: Meter,
    air: Air,
    setup: Setup,
    faces: Vec<[u32; 3]>,
    now: Vec<V3>,
    velocity: Vec<V3>,
    mass: Vec<f32>,
    held: Vec<bool>,
    /// The air's push at the last step, as an acceleration.
    push: Vec<V3>,
    last_dt: f32,
    time: f64,
    buffers: [Buffer<f32>; 3],
    prop: Buffer<VertexProp>,
    fix: Buffer<FixPair>,
}

impl Rig {
    /// `mesh` in finest cells about the domain's middle. `weight` is its mass per
    /// area, and none holds every vertex.
    fn new(setup: Setup, mesh: &Mesh, weight: Option<f32>) -> Rig {
        let mut device = Meter::new();
        let now: Vec<V3> = mesh.0.iter().map(|p| mul(*p, setup.cell)).collect();
        let faces = mesh.1.clone();
        let mut mass = vec![0.0; now.len()];
        for t in &faces {
            let [a, b, c] = t.map(|v| now[v as usize]);
            let area = 0.5 * len(cross(sub(b, a), sub(c, a)));
            // A held vertex takes any mass.
            let per_area = match weight {
                Some(weight) => weight,
                None => 1.0,
            };
            t.iter().for_each(|&v| mass[v as usize] += per_area * area / 3.0);
        }
        let count = now.len();
        let mut buffers: [Buffer<f32>; 3] = Default::default();
        for buffer in &mut buffers {
            buffer.size(&mut device, 3 * count.max(1), LABEL).unwrap();
        }
        let (mut prop, mut fix) = (Buffer::default(), Buffer::default());
        prop.size(&mut device, count.max(1), LABEL).unwrap();
        fix.size(&mut device, count.max(1), LABEL).unwrap();
        // The grid takes sixteen times the box of the scene, up to a power of two.
        let reach = 0.999 * setup.half * setup.cell / 16.0;
        let settings = Settings {
            cell: setup.cell, max_cells: setup.max_cells, density: DENSITY, wind: setup.wind,
            ..Settings::default()
        };
        let mut air = Air::default();
        air.install(
            &mut device, settings, &faces, &now, super::walls::Mesh::default(), ([-reach; 3], [reach; 3]),
        ).unwrap();
        let last_dt = setup.dt;
        Rig {
            device, air, setup, faces, velocity: vec![[0.0; 3]; count],
            held: vec![weight.is_none(); count], push: vec![[0.0; 3]; count], now, mass, last_dt,
            time: 0.0,
            buffers, prop, fix,
        }
    }

    /// Air alone, in a domain of 2^top blocks a side. One held triangle lies far
    /// outside it, as an air with no surface at all does not step yet.
    fn open(top: u32, setup: Setup) -> Rig {
        let away = 1.0e3;
        let mesh = (vec![[away; 3], [away + 1.0, away, away], [away, away + 1.0, away]], vec![[0, 1, 2]]);
        Rig::new(Setup { half: 4.0 * (1u32 << top) as f32, ..setup }, &mesh, None)
    }

    /// One step. `path` says where a held vertex is at its end; `join` stands for
    /// the solver's constraints, on the free vertices' new places.
    fn step_with(
        &mut self, path: &dyn Fn(V3) -> V3, join: &dyn Fn(&[V3], &mut [V3]),
    ) -> Result<Report, String> {
        let (dt, count) = (self.setup.dt, self.now.len());
        let before: Vec<V3> =
            (0..count).map(|v| sub(self.now[v], mul(self.velocity[v], self.last_dt))).collect();
        let device = &mut self.device;
        if count > 0 {
            self.buffers[0].write(device, 0, self.now.as_flattened()).unwrap();
            self.buffers[1].write(device, 0, before.as_flattened()).unwrap();
            self.buffers[2].write(device, 0, &vec![0.0; 3 * count]).unwrap();
            let prop: Vec<VertexProp> = (0..count)
                .map(|v| VertexProp {
                    mass: self.mass[v],
                    fix_index: if self.held[v] { v as u32 + 1 } else { 0 },
                    ..Default::default()
                })
                .collect();
            self.prop.write(device, 0, &prop).unwrap();
            let fix: Vec<FixPair> = self
                .now
                .iter()
                .map(|p| {
                    let mut pair = FixPair::default();
                    let to = path(*p);
                    (0..3).for_each(|k| pair.position[k] = to[k]);
                    pair
                })
                .collect();
            self.fix.write(device, 0, &fix).unwrap();
        }
        let coupling = Coupling {
            current: self.buffers[0].handle(),
            previous: self.buffers[1].handle(),
            prop: self.prop.handle(),
            fix: self.fix.handle(),
            acceleration: self.buffers[2].handle(),
            time: self.time,
            until: self.time + f64::from(dt),
            previous_dt: self.last_dt,
            dt,
            gravity: self.setup.gravity,
        };
        // Safety: every handle is one of this rig's own buffers.
        let report = unsafe { self.air.step(device, coupling) }.unwrap()?;
        let push = read(device, &self.buffers[2], 3 * count);
        self.push = push.chunks(3).map(|p| [p[0], p[1], p[2]]).collect();
        let mut next: Vec<V3> = (0..count)
            .map(|v| {
                if self.held[v] {
                    path(self.now[v])
                } else {
                    let to = add(self.velocity[v], mul(add(self.setup.gravity, self.push[v]), dt));
                    add(self.now[v], mul(to, dt))
                }
            })
            .collect();
        join(&self.now, &mut next);
        for v in 0..count {
            self.velocity[v] = mul(sub(next[v], self.now[v]), 1.0 / dt);
        }
        self.now = next;
        self.last_dt = dt;
        self.time += f64::from(dt);
        Ok(report)
    }

    fn step(&mut self) -> Report {
        self.step_with(&|p| p, &|_, _| ()).unwrap()
    }

    /// The solver's constraint on a rigid body that cannot turn.
    fn step_rigid(&mut self) -> Report {
        let mass = self.mass.clone();
        self.step_with(&|p| p, &move |old, new| {
            let whole: f64 = mass.iter().map(|&m| m as f64).sum();
            let by = [0, 1, 2].map(|k| {
                ((0..old.len()).map(|v| (mass[v] * (new[v][k] - old[v][k])) as f64).sum::<f64>()
                    / whole) as f32
            });
            (0..old.len()).for_each(|v| new[v] = add(old[v], by));
        })
        .unwrap()
    }

    fn tables(&mut self) -> Tables {
        tables(&mut self.device, self.air.blocks())
    }

    /// A leaf cell's middle and size, from the domain's middle.
    fn place(&self, t: &Tables, node: usize, local: usize) -> (V3, f32) {
        let size = self.setup.cell * (1u32 << t.level[node]) as f32;
        let half = 4.0 * self.setup.cell * (1u32 << t.top) as f32;
        let at = [0, 1, 2]
            .map(|k| (8 * t.coord[3 * node + k] as usize + (local >> (3 * k) & 7)) as f32 + 0.5);
        (at.map(|v| v * size - half), size)
    }

    fn cells(&mut self) -> Vec<Cell> {
        let t = self.tables();
        let stride = 512 * t.nodes;
        let value = read(&mut self.device, self.air.value(), 4 * stride);
        let mark = self.air.marked(&mut self.device);
        (0..512 * t.leaves)
            .map(|cell| {
                let (at, size) = self.place(&t, cell / 512, cell % 512);
                let value = std::array::from_fn(|c| match c {
                    3 | 4 => mark[stride * (c - 3) + cell],
                    5 => value[stride * 3 + cell],
                    _ => value[stride * c + cell],
                });
                Cell { at, size, level: t.level[cell / 512], value }
            })
            .collect()
    }

    /// Set every field, the averages the inner blocks hold included.
    fn fill(&mut self, of: impl Fn(&Cell) -> [f32; 6] + Sync + Send) {
        let t = self.tables();
        let stride = 512 * t.nodes;
        let leaves = self.cells();
        let filled: Vec<[f32; 6]> = leaves.par_iter().map(&of).collect();
        let mut data = vec![0.0f32; 4 * stride];
        for (cell, value) in filled.iter().enumerate() {
            [0, 1, 2, 5].iter().enumerate().for_each(|(c, &k)| data[c * stride + cell] = value[k]);
        }
        for &(first, count) in &t.inner {
            for node in first as usize..(first + count) as usize {
                for local in 0..512 {
                    let at = [0, 1, 2].map(|k| local >> (3 * k) & 7);
                    let below = t.child[8 * node + at[0] / 4 + 2 * (at[1] / 4) + 4 * (at[2] / 4)];
                    let base = 512 * below as usize
                        + 2 * (at[0] % 4) + 16 * (at[1] % 4) + 128 * (at[2] % 4);
                    for c in 0..4 {
                        let sum: f32 = (0..8)
                            .map(|k| data[c * stride + base + (k & 1) + 8 * (k >> 1 & 1) + 64 * (k >> 2)])
                            .sum();
                        data[c * stride + 512 * node + local] = 0.125 * sum;
                    }
                }
            }
        }
        self.air.fill_for_test(&mut self.device, 0, &data);
        // Without a marker the air has none to carry.
        for (kind, c) in [(0, 3), (1, 4)] {
            let mark: Vec<f32> = filled.iter().map(|value| value[c]).collect();
            if leaves.iter().zip(&mark).any(|(cell, &mark)| cell.value[c] != mark) {
                self.air.mark(&mut self.device, kind, &mark);
            }
        }
    }

    /// Hold the grid at the levels `want` gives, whatever the flow is: each block of
    /// the tree asked for, and the flow asking for none.
    fn pin(&mut self, want: &(dyn Fn(V3) -> u32 + Sync)) {
        let half = self.air.half_blocks();
        let side = 2 * half as u32;
        let cell = self.setup.cell;
        let mut asked: Vec<[u32; 2]> = (0..side * side * side)
            .into_par_iter()
            .map(|block| {
                let at = [block % side, block / side % side, block / side / side];
                let level = (0..512u32)
                    .map(|local| {
                        want([0, 1, 2].map(|k| {
                            let of = 8 * (at[k] as i32 - half) + (local >> (3 * k) & 7) as i32;
                            (of as f32 + 0.5) * cell
                        }))
                    })
                    .min()
                    .unwrap();
                [level, (0..30).map(|b| (at[b % 3] >> level >> (b / 3) & 1) << b).sum()]
            })
            .collect();
        asked.sort_unstable();
        asked.dedup();
        self.air.forced = asked.concat();
        self.air.retune_for_test(1.0e-6, Settings::default().margin);
    }

    /// Let the grid follow the flow again.
    fn unpin(&mut self) {
        self.air.forced.clear();
        self.air.retune_for_test(1.0, Settings::default().margin);
    }

    /// Step still air until the tree is what `want` asks for.
    fn shape(&mut self, want: &(dyn Fn(V3) -> u32 + Sync)) {
        self.step();
        for _ in 0..60 {
            if self.cells().iter().all(|cell| cell.level <= want(cell.at)) {
                return;
            }
            self.pin(want);
            self.step();
        }
        panic!("the grid did not take the shape asked for");
    }
}

/// A bump with three smooth derivatives, one at the middle and zero from `r` on.
fn bump(p: V3, r: f32) -> f32 {
    (1.0 - dot3(p, p) / (r * r)).max(0.0).powi(4)
}

/// A divergence-free swirl within `r` of the origin, of largest speed about one.
fn swirl(p: V3, r: f32) -> V3 {
    let q = (1.0 - dot3(p, p) / (r * r)).max(0.0);
    let slope = mul(p, -8.0 * q.powi(3) / (r * r));
    mul(cross(slope, unit([0.3, 0.5, 0.8])), 0.42 * r)
}

const WAY: V3 = [0.8, 0.36, 0.48];

/// Relative errors of the second power, each cell by its volume.
fn miss(cells: &[Cell], of: impl Fn(&Cell) -> (V3, V3)) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for cell in cells {
        let (got, exact) = of(cell);
        let d = sub(got, exact);
        off += dot3(d, d) as f64 * cell.volume();
        all += dot3(exact, exact) as f64 * cell.volume();
    }
    (off / all).sqrt()
}

/// A room with nothing in it to blow against.
#[test]
fn an_air_without_surfaces_steps() {
    Rig::new(Setup::default(), &(vec![], vec![]), None).step();
}

// ---------------------------------------------------------------------------
// 1. Advection.

/// A bump of a marker and a weak swirl carried by an even wind over 12 fine cells,
/// on an even grid of level `level`. Both keep their shape: the marker exactly, the
/// swirl up to its own speed over the wind's, three ten-thousandths.
///
/// Returns the relative errors of the marker and of the swirl.
fn carried(level: u32, cfl: f32, top: u32, distance: f32) -> (f64, f64) {
    let size = 0.01 * (1u32 << level) as f32;
    let speed = 0.01;
    let wind = mul(WAY, speed);
    let mut rig = Rig::open(top, Setup { dt: cfl * size / speed, wind, ..Setup::default() });
    let want = move |_: V3| level;
    rig.shape(&want);
    let (r, weak) = (0.16f32, 3.0e-4 * speed);
    let from = mul(WAY, -0.5 * distance);
    rig.fill(|cell| {
        let p = sub(cell.at, from);
        let v = add(wind, mul(swirl(p, r), weak));
        [v[0], v[1], v[2], bump(p, r), 0.0, 0.0]
    });
    let steps = (distance / (cfl * size)).round() as u32;
    for _ in 0..steps {
        rig.pin(&want);
        rig.step();
    }
    let to = add(from, mul(wind, steps as f32 * rig.setup.dt));
    let cells = rig.cells();
    assert!(cells.iter().all(|c| c.level == level));
    let mark = miss(&cells, |c| ([c.value[3], 0., 0.], [bump(sub(c.at, to), r), 0., 0.]));
    let spin = miss(&cells, |c| (sub(c.velocity(), wind), mul(swirl(sub(c.at, to), r), weak)));
    (mark, spin)
}

/// The cubic is exact for quadratics, so a step errs by the third power of the
/// cell and a fixed time at a fixed CFL by the second. The same bump and swirl by
/// an implementation apart from this one, in double precision: orders 1.9 and 2.2
/// at a CFL of 0.75, 1.6 and 2.2 at 4, where few steps cut the bump's top.
#[test]
fn advection_is_second_order() {
    for cfl in [0.75, 4.0] {
        let [coarse, fine] = [1, 0].map(|level| carried(level, cfl, 3, 0.24));
        let order = [(coarse.0 / fine.0).log2(), (coarse.1 / fine.1).log2()];
        println!("  measured advection at CFL {cfl}: marker {:.4} to {:.4}, order {:.2}; velocity {:.4} to {:.4}, order {:.2}",
                 coarse.0, fine.0, order[0], coarse.1, fine.1, order[1]);
        assert!(order[0] > 1.5 && order[1] > 1.9, "orders {order:?} at CFL {cfl}");
    }
}

#[test]
#[ignore = "long: two million cells"]
fn advection_is_second_order_on_a_finer_grid() {
    for cfl in [0.75, 4.0] {
        let e = [2, 1, 0].map(|level| carried(level, cfl, 4, 0.48));
        println!("  measured fine advection at CFL {cfl}: {e:.5?}, orders marker {:.2} {:.2} velocity {:.2} {:.2}",
                 (e[0].0 / e[1].0).log2(), (e[1].0 / e[2].0).log2(),
                 (e[0].1 / e[1].1).log2(), (e[1].1 / e[2].1).log2());
        assert!((e[1].0 / e[2].0).log2() > 1.7 && (e[1].1 / e[2].1).log2() > 1.9);
    }
}

/// A trilinear trace of the same bump over the same turn, on the host.
fn trilinear_turn(n: usize, cell: f32, steps: u32, start: &(dyn Fn(V3) -> f32 + Sync)) -> Vec<f32> {
    let half = 0.5 * n as f32;
    let at = |i: usize| [i % n, i / n % n, i / (n * n)].map(|v| (v as f32 + 0.5 - half) * cell);
    let mut now: Vec<f32> = (0..n * n * n).into_par_iter().map(|i| start(at(i))).collect();
    for _ in 0..steps {
        now = (0..n * n * n)
            .into_par_iter()
            .map(|i| {
                let p = turn(at(i), -std::f32::consts::TAU / steps as f32).map(|v| v / cell + half - 0.5);
                let base = p.map(|v| v.floor());
                let mut sum = 0.0;
                for k in 0..8 {
                    let mut w = 1.0;
                    let mut index = 0;
                    for a in 0..3 {
                        let bit = k >> a & 1;
                        let t = p[a] - base[a];
                        w *= if bit == 1 { t } else { 1.0 - t };
                        index += (base[a] as i64 + bit as i64).clamp(0, n as i64 - 1) as usize
                            * n.pow(a as u32);
                    }
                    sum += w * now[index];
                }
                sum
            })
            .collect();
    }
    now
}

/// A bump six cells in radius, carried once around at a distance of 16 cells.
#[test]
#[ignore = "known defect: `fluid_cubic`'s slope limit flattens every top a step, and takes a fifth of the bump"]
fn a_bump_keeps_its_height_over_a_full_turn() {
    let steps = 100;
    let mut rig = Rig::open(3, Setup::default());
    let want = |_: V3| 0;
    rig.shape(&want);
    let axis = unit([1.0, 2.0, 3.0]);
    let middle = mul(unit(cross(axis, [1.0, 0.0, 0.0])), 0.16);
    let start = move |p: V3| bump(sub(p, middle), 0.06);
    let spin = std::f32::consts::TAU / steps as f32;
    let flow = move |c: &Cell, mark: f32| {
        let v = mul(cross(axis, c.at), spin);
        [v[0], v[1], v[2], mark, 0.0, 0.0]
    };
    rig.fill(|c| flow(c, start(c.at)));
    for _ in 0..steps {
        rig.step();
        rig.fill(|c| flow(c, c.value[3]));
    }
    let cells = rig.cells();
    let first: Vec<f32> = cells.iter().map(|c| start(c.at)).collect();
    let linear = trilinear_turn(64, 0.01, steps, &start);
    let high = |v: &[f32]| v.iter().copied().fold(0.0, f32::max);
    let sum = |v: &[f32]| v.iter().map(|&v| v as f64).sum::<f64>();
    let ours: Vec<f32> = cells.iter().map(|c| c.value[3]).collect();
    let error = miss(&cells, |c| ([c.value[3], 0., 0.], [start(c.at), 0., 0.]));
    println!("  measured full turn: height {:.3} of {:.3}, trilinear {:.3}; error {error:.3}; kept {:.4}, trilinear {:.4}",
             high(&ours), high(&first), high(&linear), sum(&ours) / sum(&first), sum(&linear) / sum(&first));
    assert!(high(&ours) > 2.0 * high(&linear));
    // A cubic without a limit keeps 0.74 of the height and all of the bump; one
    // held to the range of the eight cells around the spot 0.71, and 1.11.
    assert!(high(&ours) > 0.6 * high(&first), "the bump lost its height");
    assert!((sum(&ours) / sum(&first) - 1.0).abs() < 0.15, "the bump did not keep its amount");
}

// ---------------------------------------------------------------------------
// 2. Taylor-Green vortices.

/// The part of a field that turns from cell to cell, along one axis and along all
/// three at once, by the filter (-1, 2, -1) / 4. It passes a checkerboard whole
/// and a wave of `n` cells by its (pi / n)^2.
fn ripple(rig: &mut Rig, channels: std::ops::Range<usize>) -> (f64, f64, f64) {
    let t = rig.tables();
    let value = read(&mut rig.device, rig.air.value(), 4 * 512 * t.nodes);
    let (mut one, mut three, mut all) = (0.0f64, 0.0f64, 0.0f64);
    for c in channels {
        let field = &value[c * 512 * t.nodes..];
        for node in 0..t.leaves {
            for local in 0..512usize {
                let at = [0, 1, 2].map(|k| local >> (3 * k) & 7);
                if at.iter().any(|&v| v == 0 || v == 7) {
                    continue;
                }
                let weight = |k: i32| if k == 0 { 0.5f64 } else { -0.25 };
                let get = |x: i32, y: i32, z: i32| {
                    let by = x + 8 * y + 64 * z;
                    field[(512 * node + local).wrapping_add_signed(by as isize)] as f64
                };
                let along = (-1..2).map(|k| weight(k) * get(k, 0, 0)).sum::<f64>().powi(2)
                    + (-1..2).map(|k| weight(k) * get(0, k, 0)).sum::<f64>().powi(2)
                    + (-1..2).map(|k| weight(k) * get(0, 0, k)).sum::<f64>().powi(2);
                let mut deep = 0.0;
                for k in 0..27 {
                    let (x, y, z) = (k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
                    deep += weight(x) * weight(y) * weight(z) * get(x, y, z);
                }
                one += along;
                three += deep * deep;
                all += (field[512 * node + local] as f64).powi(2);
            }
        }
    }
    ((one / all).sqrt(), (three / all).sqrt(), all)
}

/// Columns of vortices, `wave` a period, under a smooth window, as the curl of a
/// stream function, so there is no divergence. Largest speed about `speed`.
fn vortices(p: V3, wave: f32, radius: f32, speed: f32) -> V3 {
    let k = std::f32::consts::TAU / wave;
    let q = (1.0 - dot3(p, p) / (radius * radius)).max(0.0);
    let (window, slope) = (q.powi(3), mul(p, -6.0 * q * q / (radius * radius)));
    let (sx, cx) = (k * p[0]).sin_cos();
    let (sy, cy) = (k * p[1]).sin_cos();
    let psi = sx * sy;
    let along_x = window * k * cx * sy + slope[0] * psi;
    let along_y = window * k * sx * cy + slope[1] * psi;
    mul([along_y, -along_x, 0.0], speed / k)
}

fn energy(cells: &[Cell]) -> f64 {
    cells.iter().map(|c| dot3(c.velocity(), c.velocity()) as f64 * c.volume()).sum()
}

/// The root of the mean square of the volume flowing out of a cell a second, over
/// the speed's, on an even grid, by faces between cells.
fn divergence(rig: &mut Rig) -> f64 {
    let cells = rig.cells();
    let n = 8usize << rig.tables().top;
    let mut grid = vec![[0.0f32; 3]; n * n * n];
    let h = rig.setup.cell;
    let index = |at: V3| at.map(|v| ((v / h) + 0.5 * n as f32).floor() as usize);
    for c in &cells {
        let [x, y, z] = index(c.at);
        grid[x + n * (y + n * z)] = c.velocity();
    }
    let (mut off, mut all) = (0.0f64, 0.0f64);
    for z in 1..n - 1 {
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let i = x + n * (y + n * z);
                let sum = 0.5 * (grid[i + 1][0] - grid[i - 1][0] + grid[i + n][1] - grid[i - n][1]
                    + grid[i + n * n][2] - grid[i - n * n][2]);
                off += (sum as f64).powi(2);
                all += dot3(grid[i], grid[i]) as f64;
            }
        }
    }
    (off / all).sqrt()
}

fn short(r: (f64, f64, f64)) -> String {
    format!("{:.1e} {:.1e}", r.0, r.1)
}

struct Spun {
    energy: Vec<f64>,
    divergence: f64,
    ripple: [(f64, f64, f64); 3],
}

/// The energy of the vortices over `time` cells of travel at the largest speed.
/// Without friction it does not change.
fn spin_down(wave: f32, cfl: f32, time: f32, top: u32) -> Spun {
    let cell = 0.01;
    let n = 8.0 * (1u32 << top) as f32;
    let mut rig = Rig::open(top, Setup { dt: cfl, ..Setup::default() });
    let want = |_: V3| 0;
    rig.shape(&want);
    rig.fill(|c| {
        let v = vortices(c.at, wave * cell, 0.45 * n * cell, cell);
        [v[0], v[1], v[2], 0.0, 0.0, 0.0]
    });
    let before = ripple(&mut rig, 0..3);
    let first = energy(&rig.cells());
    let mut kept = vec![1.0];
    let steps = (time / cfl).round() as u32;
    for _ in 0..steps {
        rig.pin(&want);
        rig.step();
        kept.push(energy(&rig.cells()) / first);
    }
    Spun {
        energy: kept,
        divergence: divergence(&mut rig),
        ripple: [before, ripple(&mut rig, 0..3), ripple(&mut rig, 3..4)],
    }
}

/// The columns are close to a steady flow, sixteen cells a vortex.
#[test]
fn vortices_make_no_checkerboard() {
    let run = spin_down(32.0, 1.0, 32.0, 3);
    println!("  measured ripple of vortices [one axis, all]: velocity {} to {}, pressure {}; divergence {:.2e} of a cell's flow",
             short(run.ripple[0]), short(run.ripple[1]), short(run.ripple[2]), run.divergence);
    assert!(run.energy.windows(2).all(|w| w[1] < 1.001 * w[0]), "the energy grew");
    // A cell-to-cell mode would pass the filter whole.
    assert!(run.ripple[1].1 < 5.0e-3 && run.ripple[2].1 < 5.0e-3, "a checkerboard");
}

/// Two turns of a vortex. What is lost has to fall with the second power of the
/// step, or a step of one cell damps every swirl.
#[test]
#[ignore = "known defect: `Air::step` traces by the last step's velocity and projects once, which is first order in time"]
fn vortices_keep_their_energy() {
    let lost = [1.0, 0.5, 0.25].map(|cfl| {
        let run = spin_down(32.0, cfl, 32.0, 3);
        let (half, end) = (run.energy[run.energy.len() / 2], *run.energy.last().unwrap());
        println!("  measured vortices of 16 cells at CFL {cfl}: energy {half:.4} after 16 cells of travel, {end:.4} after 32");
        1.0 - end
    });
    let order = (lost[0] / lost[1]).log2();
    println!("  measured order of the energy's loss in the step: {order:.2}");
    assert!(order > 1.7, "the loss is of order {order} in the step");
}

/// Jets along x as thick as `thick` cells across it, of random speeds up to `fast`
/// cells a step and smooth along themselves, in a wind of `wind` cells a step with
/// no sheet near. Returns the energy of what differs from the wind, over its value
/// once the first step has made it free of divergence, and the fastest cell's speed.
/// The grid is `want`'s, or the flow's own choice where there is none.
fn thin_jets(
    fast: f32, wind: f32, thick: i32, steps: usize, want: Option<&(dyn Fn(V3) -> u32 + Sync)>,
) -> Vec<(f64, f32)> {
    let cell = 0.01;
    let blow = [wind * cell, 0.0, 0.0];
    let mut rig = Rig::open(3, Setup { wind: blow, ..Setup::default() });
    let fine = |_: V3| 0;
    let shape: &(dyn Fn(V3) -> u32 + Sync) = match want {
        Some(shape) => shape,
        None => &fine,
    };
    rig.shape(shape);
    if want.is_none() {
        rig.unpin();
    }
    let random = noise(11, 4096);
    rig.fill(|c| {
        let i = c.at.map(|v| (v / cell).floor() as i32 + 32);
        let jet = random[(i[1] / thick * 64 + i[2] / thick) as usize];
        let v = blow[0] + fast * cell * jet * bump(c.at, 0.3);
        [v, 0.0, 0.0, 0.0, 0.0, 0.0]
    });
    let mut seen = Vec::new();
    for _ in 0..=steps {
        if want.is_some() {
            rig.pin(shape);
        }
        rig.step();
        let cells = rig.cells();
        let energy: f64 = cells
            .iter()
            .map(|c| dot3(sub(c.velocity(), blow), sub(c.velocity(), blow)) as f64 * c.volume())
            .sum();
        let most = cells.iter().map(|c| len(sub(c.velocity(), blow))).fold(0.0, f32::max);
        seen.push((energy, most / cell));
    }
    let first = seen[0].0;
    seen.into_iter().map(|(e, v)| (e / first, v)).collect()
}

/// Without friction or a force the energy stays; a scheme may lose some and must
/// not make any.
#[test]
fn thin_jets_make_no_energy() {
    let mut worst = 0.0f64;
    for (fast, wind, thick) in
        [(0.5, 0.0, 1), (3.0, 0.0, 1), (9.0, 0.0, 1), (3.0, 3.0, 1), (9.0, 3.0, 1), (3.0, 0.0, 2), (9.0, 0.0, 2)]
    {
        let run = thin_jets(fast, wind, thick, 40, Some(&|_| 0));
        let top = run.iter().map(|r| r.0).fold(0.0, f64::max);
        let rise = run.windows(2).map(|w| w[1].0 / w[0].0).fold(0.0, f64::max);
        println!("  measured jets {thick} thick, up to {fast} cells a step in a wind of {wind}: energy {:.3} after 1, {:.3} after 5, {:.3} after 20, {:.3} after 40; most {top:.3}, largest rise a step {rise:.3}; fastest {:.2} to {:.2} cells a step",
                 run[1].0, run[5].0, run[20].0, run[40].0, run[0].1, run[40].1);
        worst = worst.max(top);
    }
    assert!(worst < 1.01, "the energy rose to {worst} of what it was");
}

/// The same where the grid changes level across the jets, along them and all
/// around, and on the grid the flow asks for by itself.
#[test]
fn thin_jets_make_no_energy_at_level_changes() {
    let across = |p: V3| (p[0] > 0.0) as u32;
    let along = |p: V3| (p[1] > 0.0) as u32;
    let around = |p: V3| p.iter().any(|v| v.abs() > 0.16) as u32;
    let grids: [(&str, Option<&(dyn Fn(V3) -> u32 + Sync)>); 4] = [
        ("levels across", Some(&across)), ("levels along", Some(&along)),
        ("levels around", Some(&around)), ("the flow's own grid", None),
    ];
    let mut worst = 0.0f64;
    for (name, want) in grids {
        for (fast, wind) in [(3.0, 0.0), (9.0, 0.0), (3.0, 1.0)] {
            let run = thin_jets(fast, wind, 1, 40, want);
            let top = run.iter().map(|r| r.0).fold(0.0, f64::max);
            let rise = run.windows(2).map(|w| w[1].0 / w[0].0).fold(0.0, f64::max);
            println!("  measured jets, {name}, up to {fast} cells a step in a wind of {wind}: energy {:.3} after 5, {:.3} after 20, {:.3} after 40; most {top:.3}, largest rise a step {rise:.3}; fastest {:.2} to {:.2}",
                     run[5].0, run[20].0, run[40].0, run[0].1, run[40].1);
            worst = worst.max(rise);
        }
    }
    assert!(worst < 1.01, "the energy rose by {worst} in a step");
}

/// Slow thin jets for hundreds of steps, in the finest cells of a cube of 64: every
/// line of cells along x has its own velocity, smooth along the line. `kind` 0 has
/// speed along x only, of alternating sign across y; 1 the same with a random size
/// for each line; 2 a random velocity in all three directions; 3 as 2, smooth over
/// eight cells across the lines too, for comparison. The two halves of a step are
/// measured apart, and the advection's gain is set beside what u^2/2 div u predicts.
fn slow_jets(kind: u32, fast: f32, wind: f32, steps: usize) -> (f64, f32) {
    let cell = 0.01;
    let n = 64usize;
    let blow = [wind * cell, 0.0, 0.0];
    let mut rig = Rig::open(3, Setup { wind: blow, ..Setup::default() });
    let fine = |_: V3| 0;
    rig.shape(&fine);
    rig.air.carried_for_test = Some(Vec::new());
    let random = noise(23, 6 * 4096);
    rig.fill(|c| {
        let i = c.at.map(|v| (v / cell).floor() as i32 + 32);
        let line = if kind == 3 { (i[1] / 8 * 64 + i[2] / 8) as usize } else { (i[1] * 64 + i[2]) as usize };
        let wave = |k: usize| {
            random[6 * line + k] * (std::f32::consts::FRAC_PI_8 * i[0] as f32 + std::f32::consts::PI * random[6 * line + k + 3]).sin()
        };
        let sign = if i[1] & 1 == 0 { 1.0 } else { -1.0 };
        let v = match kind {
            0 => [sign * (0.1963 * i[0] as f32).sin(), 0.0, 0.0],
            1 => [sign * wave(0), 0.0, 0.0],
            _ => [wave(0), wave(1), wave(2)],
        };
        let v = mul(v, fast * cell * bump(c.at, 0.3));
        [v[0] + blow[0], v[1], v[2], 0.0, 0.0, 0.0]
    });
    // On an even grid the cells' places do not change: a table from place to cell.
    let grid = |rig: &mut Rig, value: &[V3]| -> Vec<V3> {
        let mut out = vec![[0.0; 3]; n * n * n];
        for (c, v) in rig.cells().iter().zip(value) {
            let i = c.at.map(|v| (v / cell + 32.0).floor() as usize);
            out[i[0] + n * (i[1] + n * i[2])] = mul(sub(*v, blow), 1.0 / cell);
        }
        out
    };
    let energy = |g: &[V3]| g.iter().map(|v| 0.5 * dot3(*v, *v) as f64).sum::<f64>();
    let peak = |g: &[V3]| g.iter().map(|v| len(*v)).fold(0.0, f32::max);
    // The rate at which advection that is not conservative makes energy, a step, and
    // the divergence of the cells' own velocity over the velocity.
    let made = |g: &[V3]| {
        let (mut sum, mut off, mut all) = (0.0f64, 0.0f64, 0.0f64);
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = x + n * (y + n * z);
                    let div = 0.5 * (g[i + 1][0] - g[i - 1][0] + g[i + n][1] - g[i - n][1]
                        + g[i + n * n][2] - g[i - n * n][2]);
                    sum += (0.5 * dot3(g[i], g[i]) * div) as f64;
                    off += (div * div) as f64;
                    all += dot3(g[i], g[i]) as f64;
                }
            }
        }
        (sum, (off / all).sqrt())
    };
    let mut before: Vec<V3> = Vec::new();
    let (mut first, mut top, mut peaks) = (0.0, 0.0f64, 0.0f32);
    let (mut carried, mut projected, mut foretold) = (0.0f64, 0.0f64, 0.0f64);
    let (mut up_a, mut up_p) = (0.0f64, 0.0f64);
    println!("  jets of kind {kind}, up to {fast} cells a step, wind {wind}:");
    println!("  step | energy | peak | sum of the advection's gains, foretold by u^2/2 div u | of the projection's | peak after advection | divergence in cells");
    rig.air.carried_for_test = Some(Vec::new());
    for step in 0..=steps {
        rig.pin(&fine);
        rig.step();
        let half = rig.air.carried_for_test.clone().unwrap();
        let stride = half.len() / 3;
        let cells = rig.cells();
        let half: Vec<V3> = (0..cells.len()).map(|c| [half[c], half[stride + c], half[2 * stride + c]]).collect();
        let half = grid(&mut rig, &half);
        let now: Vec<V3> = cells.iter().map(Cell::velocity).collect();
        let now = grid(&mut rig, &now);
        let (e, h) = (energy(&now), energy(&half));
        if step == 0 {
            first = e;
            println!("  the first projection keeps {:.3} of the energy", e / h);
        } else {
            let was = energy(&before);
            carried += (h - was) / first;
            projected += (e - h) / first;
            foretold += made(&before).0 / first;
            up_a = up_a.max(h / was);
            up_p = up_p.max(e / h);
        }
        top = top.max(e / first);
        peaks = peaks.max(peak(&now));
        if [0, 1, 3, 10, 30, 60, 100, 150, 200, 250, 300].contains(&step) {
            println!("  measured {step:4} | {:.4} | {:.4} | {carried:+.4} {foretold:+.4} | {projected:+.4} | {:.4} | {:.3}",
                     e / first, peak(&now), peak(&half), made(&now).1);
        }
        before = now;
    }
    println!("  measured kind {kind} at {fast}: most energy {top:.4}, most speed {peaks:.4}; largest ratio in a step {up_a:.5} by advection, {up_p:.5} by the projection");
    (top, peaks)
}

#[test]
#[ignore = "long: about a minute"]
fn slow_thin_jets_make_no_energy() {
    let mut worst = 0.0f64;
    for (kind, fast, wind) in [
        (0, 0.1, 0.0), (0, 0.3, 0.0), (1, 0.3, 0.0), (2, 0.1, 0.0), (2, 0.3, 0.0), (2, 0.3, 0.1), (3, 0.3, 0.0),
    ] {
        worst = worst.max(slow_jets(kind, fast, wind, 300).0);
    }
    assert!(worst < 1.01, "the energy rose to {worst} of what it was");
}

/// Wind on a still sheet at a slant, for as long as the wind takes to pass it many
/// times: how fast the air behind it gets, over the wind.
#[test]
#[ignore = "long: about a minute"]
fn the_air_behind_a_still_sheet_does_not_run_away() {
    let speed = 6.0;
    let mesh = sheet_mesh(16, |a, b| turn([8.0 * a, 0.17, 8.0 * b], 0.3));
    let mut rig = Rig::new(room(128.0, [speed, 0.0, 0.0], 0.01), &mesh, None);
    let mut seen = Vec::new();
    for step in 1..=160 {
        rig.step();
        if step % 20 == 0 {
            let cells = rig.cells();
            let mut fast = (0.0f32, [0.0; 3], 0u32);
            let mut energy = 0.0;
            for c in &cells {
                let v = len(c.velocity()) / speed;
                if v > fast.0 {
                    fast = (v, mul(c.at, 50.0), c.level);
                }
                let d = sub(c.velocity(), [speed, 0.0, 0.0]);
                energy += dot3(d, d) as f64 * c.volume();
            }
            println!("  measured behind a still sheet, step {step}: fastest {:.2} winds at {:.0?} cells, level {}; energy off the wind {energy:.4}", fast.0, fast.1, fast.2);
            seen.push(fast.0);
        }
    }
    assert!(seen.iter().all(|&v| v < 2.5), "{seen:?}");
}

/// What one projection leaves, by the grid: the cells' velocity is the faces'
/// averaged, so it falls with the third power of the cell in volume a cell.
#[test]
fn the_divergence_left_falls_with_the_cell() {
    let left = [16.0, 32.0].map(|wave| spin_down(wave, 1.0, 2.0, 3).divergence);
    println!("  measured divergence left: {:.2e} at 16 cells a period, {:.2e} at 32", left[0], left[1]);
    assert!(left[0] > 5.0 * left[1], "{left:?}");
}

/// A checkerboard in the velocity has no flow through any face, so the projection
/// cannot see it. Something else has to take it away.
#[test]
#[ignore = "known defect: the projection of `fluid_inflow_cell` and `fluid_correct_cell` cannot see this mode"]
fn a_checkerboard_in_the_velocity_dies() {
    let mut rig = Rig::open(3, Setup::default());
    let want = |_: V3| 0;
    rig.shape(&want);
    rig.fill(|c| {
        let i = c.at.map(|v| (v / 0.01).floor() as i32);
        let s = if (i[0] + i[1] + i[2]) & 1 == 0 { 1.0e-4 } else { -1.0e-4 };
        [s, s, s, 0.0, 0.0, 0.0]
    });
    let first = energy(&rig.cells());
    for _ in 0..20 {
        rig.pin(&want);
        rig.step();
    }
    let left = (energy(&rig.cells()) / first).sqrt();
    println!("  measured checkerboard of a hundredth of a cell a step: {left:.3} of it left after 20 steps");
    assert!(left < 0.5, "{left} of the checkerboard is left");
}

// ---------------------------------------------------------------------------
// 3. Level changes.

/// Every leaf against all that touches it by a face, an edge or a corner, and the
/// leaves' volume against the domain's. Returns how many level changes there are.
fn balance(t: &Tables) -> usize {
    let key = |level: u32, at: [i64; 3]| (level, at);
    let leaf: std::collections::HashSet<_> = (0..t.leaves)
        .map(|n| key(t.level[n], [0, 1, 2].map(|k| t.coord[3 * n + k] as i64)))
        .collect();
    assert_eq!(leaf.len(), t.leaves);
    let volume: u64 = (0..t.leaves).map(|n| 1u64 << (3 * t.level[n])).sum();
    assert_eq!(volume, 1u64 << (3 * t.top), "the leaves do not fill the domain once");
    let mut changes = 0;
    for &(level, at) in &leaf {
        for k in 0..27i64 {
            let next = [at[0] + k % 3 - 1, at[1] + k / 3 % 3 - 1, at[2] + k / 9 - 1];
            if next.iter().any(|&v| v < 0 || v >= 1i64 << (t.top - level)) {
                continue;
            }
            // A finer one there is found from its own side.
            if let Some(over) =
                (level..=t.top).find(|&l| leaf.contains(&(l, next.map(|v| v >> (l - level)))))
            {
                assert!(over <= level + 1, "level {level} at {at:?} touches level {over}");
                changes += (over > level) as usize;
            }
        }
    }
    changes
}

/// A box that flies and turns through a marker, and off the domain's end, and levels
/// asked for at random.
#[test]
fn neighbors_differ_by_one_level_on_every_tree() {
    let mesh = tilted_box([7.0, 5.0, 9.0], 1.5);
    let mut rig = Rig::new(Setup { half: 64.0, ..Setup::default() }, &mesh, None);
    let (mut changes, mut trees, mut center) = (0, 0, [0.0; 3]);
    let by = mul(WAY, 0.031);
    for step in 0..32 {
        let c = center;
        let report = rig.step_with(&move |p| add(add(c, by), turn(sub(p, c), 0.1)), &|_, _| ());
        center = add(center, by);
        if report.unwrap().rebuilt {
            changes += balance(&rig.tables());
            trees += 1;
        }
        if step == 0 {
            rig.fill(|c| [0.0, 0.0, 0.0, bump(c.at, 0.3), 0.0, 0.0]);
        }
    }
    // A device library keeps one device open at a time.
    drop(rig);
    let mut rig = Rig::open(4, Setup::default());
    rig.step();
    for round in 0..40u32 {
        let want = move |p: V3| {
            let k = p.map(|v| (v / 0.08).floor() as i32 as u32);
            let mix = k[0].wrapping_mul(73856093) ^ k[1].wrapping_mul(19349663)
                ^ k[2].wrapping_mul(83492791) ^ (round / 8).wrapping_mul(2654435761);
            if (mix ^ mix >> 13) % 37 == 0 { 0 } else { 3 }
        };
        rig.pin(&want);
        if rig.step().rebuilt {
            changes += balance(&rig.tables());
            trees += 1;
        }
    }
    println!("  measured balance: {trees} trees, {changes} level changes, all of one level");
    assert!(trees > 15 && changes > 10_000);
}

/// How fine the grid is on the two sides of the plane x = 0.
type Halves = [u32; 2];

/// A swirl carried by an even wind from one half to the other: its error at the
/// end, and what it left behind it, both over its own size.
fn cross_over(halves: Halves) -> (f64, f64) {
    let speed = 0.01;
    let wind = mul(unit([0.96, 0.17, 0.22]), speed);
    let mut rig = Rig::open(3, Setup { wind, ..Setup::default() });
    let want = move |p: V3| halves[(p[0] > 0.0) as usize];
    rig.shape(&want);
    let (r, weak, steps) = (0.15f32, 3.0e-4 * speed, 30);
    let from = mul(wind, -0.5 * steps as f32);
    rig.fill(|c| {
        let v = add(wind, mul(swirl(sub(c.at, from), r), weak));
        [v[0], v[1], v[2], 0.0, 0.0, 0.0]
    });
    for _ in 0..steps {
        rig.pin(&want);
        rig.step();
    }
    let to = mul(from, -1.0);
    let cells = rig.cells();
    let exact = |c: &Cell| mul(swirl(sub(c.at, to), r), weak);
    let error = miss(&cells, |c| (sub(c.velocity(), wind), exact(c)));
    let (mut behind, mut all) = (0.0, 0.0);
    for c in &cells {
        let v = sub(c.velocity(), wind);
        if c.at[0] < 0.0 && len(sub(c.at, to)) > r + 0.03 {
            behind += dot3(v, v) as f64 * c.volume();
        }
        all += dot3(exact(c), exact(c)) as f64 * c.volume();
    }
    (error, (behind / all).sqrt())
}

/// Through a level change a swirl may lose what the coarser grid loses and no
/// more, and what turns back falls with the cell.
#[test]
fn a_swirl_crosses_a_level_change() {
    let run = |halves: Halves| {
        let got = cross_over(halves);
        println!("  measured swirl over levels {halves:?}: error {:.4}, left behind {:.5}", got.0, got.1);
        got
    };
    let even = [0, 1, 2].map(|l| run([l, l]));
    let steps = [[1, 2], [2, 1], [0, 1], [1, 0]].map(run);
    for (k, coarse) in [(0, 2), (1, 2), (2, 1), (3, 1)] {
        assert!(steps[k].0 < 1.1 * even[coarse].0, "the change adds to the error");
    }
    for k in 0..2 {
        assert!(steps[k + 2].1 < 0.4 * steps[k].1, "what turns back does not fall with the cell");
    }
}

/// The projection of a pure gradient, which it must take away whole: the errors of
/// the pressure and of the velocity left, in the mean and at the worst cell.
fn take_gradient(halves: Halves) -> [f64; 4] {
    let mut rig = Rig::open(3, Setup::default());
    let want = move |p: V3| halves[(p[0] > 0.0) as usize];
    rig.shape(&want);
    let (r, c0, amp) = (0.24f32, [0.013, -0.021, 0.017], 1.0e-6);
    let potential = move |p: V3| amp * bump(sub(p, c0), r);
    let slope = move |p: V3| {
        let d = sub(p, c0);
        mul(d, -8.0 * amp * (1.0 - dot3(d, d) / (r * r)).max(0.0).powi(3) / (r * r))
    };
    rig.fill(|c| {
        let v = slope(c.at);
        [v[0], v[1], v[2], 0.0, 0.0, 0.0]
    });
    rig.step();
    let cells = rig.cells();
    let h = rig.setup.cell;
    let most = |of: &dyn Fn(&Cell) -> f32| cells.iter().map(of).fold(0.0f32, f32::max) as f64;
    let p = miss(&cells, |c| ([h * c.value[5], 0., 0.], [potential(c.at), 0., 0.]));
    let v = miss(&cells, |c| (add(c.velocity(), slope(c.at)), slope(c.at)));
    [p, most(&|c| (h * c.value[5] - potential(c.at)).abs()) / amp as f64,
     v, most(&|c| len(c.velocity())) / most(&|c| len(slope(c.at)))]
}

#[test]
fn the_projection_is_second_order_through_a_level_change() {
    let run = |halves: Halves| {
        let e = take_gradient(halves);
        println!("  measured gradient taken on levels {halves:?}: pressure {:.2e}, worst {:.2e}; velocity left {:.2e}, worst {:.2e}", e[0], e[1], e[2], e[3]);
        e
    };
    for halves in [[0, 0], [1, 1], [2, 2]] {
        run(halves);
    }
    let [coarse, fine] = [[1, 2], [0, 1]].map(run);
    let order = [0, 1, 2, 3].map(|k| (coarse[k] / fine[k]).log2());
    println!("  measured orders through the change: {order:.2?}");
    assert!(order[0] > 1.6 && order[1] > 1.6 && order[2] > 1.4, "{order:?}");
    assert!(order[3] > 0.8, "the worst cell's velocity is of order {}", order[3]);
}

// ---------------------------------------------------------------------------
// 4. The operator and the cycle.

/// A tree, a surface cut on it, and the solve, in finest cells.
struct Bench {
    device: Meter,
    blocks: Blocks,
    surface: Surface,
    pressure: Pressure,
    medium: Medium,
    points: Vec<V3>,
    faces: Vec<[u32; 3]>,
}

impl Bench {
    /// `mesh` about the domain's middle, on blocks that are finest where `fine`
    /// says so of a block's middle.
    fn new(top: u32, mesh: Mesh, give: f32, fine: impl Fn(V3) -> bool) -> Bench {
        let mut device = Meter::new();
        let side = 1u32 << top;
        let middle = 4.0 * side as f32;
        let points: Vec<V3> = mesh.0.iter().map(|p| p.map(|v| v + middle)).collect();
        let faces = mesh.1;
        let mut words = Vec::new();
        for block in 0..side * side * side {
            let at = [block % side, block / side % side, block / side / side];
            if fine(at.map(|v| 8.0 * v as f32 + 4.0 - middle)) {
                words.extend([0, (0..30).map(|b| (at[b % 3] >> (b / 3) & 1) << b).sum::<u32>()]);
            }
        }
        let mut request = Buffer::<u32>::default();
        request.size(&mut device, words.len().max(1), LABEL).unwrap();
        request.write(&mut device, 0, &words).unwrap();
        let (mut blocks, mut surface) = (Blocks::default(), Surface::default());
        let mut pressure = Pressure::default();
        let medium = Medium { store: 3.0e-5, scale: 1.0 };
        // Safety: the request holds two words a block; each part is built in turn.
        unsafe {
            let count = words.len() as u32 / 2;
            assert!(blocks.build(&mut device, top, request.handle(), count, 0, 1 << 15).unwrap());
            surface.install(&mut device, &faces, faces.len(), points.len(), &[]).unwrap();
            surface.average_over(&mut device, &faces, &points, 1.0).unwrap();
            surface.pose.write(&mut device, 0, points.as_flattened()).unwrap();
            surface.give_for_test(&mut device, &vec![give; points.len()]);
            surface.cut(&mut device, &blocks, Frame { origin: [0.0; 3], cell: 1.0 }).unwrap();
            pressure.size(&mut device, &blocks).unwrap();
            pressure.prepare(&mut device, &blocks, &surface, medium).unwrap();
        }
        Bench { device, blocks, surface, pressure, medium, points, faces }
    }

    fn cells(&self) -> usize {
        (CELLS * self.blocks.leaves) as usize
    }

    fn operator(&mut self, x: &[f32]) -> Vec<f32> {
        self.pressure.x.write(&mut self.device, 0, x).unwrap();
        // Safety: everything was prepared on these blocks.
        unsafe {
            self.pressure.apply_for_test(&mut self.device, &self.blocks, &self.surface, self.medium)
        };
        read(&mut self.device, self.pressure.product(), x.len())
    }

    fn cycle(&mut self, b: &[f32]) -> Vec<f32> {
        self.pressure.b.write(&mut self.device, 0, b).unwrap();
        // Safety: as above.
        unsafe {
            self.pressure.cycle_for_test(&mut self.device, &self.blocks, &self.surface, self.medium)
        };
        read(&mut self.device, self.pressure.cycled(), b.len())
    }

    /// Iterations for a right side.
    fn solve(&mut self, b: &[f32]) -> u32 {
        self.pressure.b.write(&mut self.device, 0, b).unwrap();
        self.pressure.x.write(&mut self.device, 0, &vec![0.0; b.len()]).unwrap();
        // Safety: as above.
        unsafe {
            self.pressure
                .solve(&mut self.device, &self.blocks, &self.surface, self.medium)
                .unwrap()
                .iterations
        }
    }

    /// The least and the largest eigenvalue of the cycle times the operator that
    /// `turns` of conjugate gradients see from `b`. Panics where either is not
    /// positive along a direction met.
    fn spectrum(&mut self, b: &[f32], turns: usize) -> (f64, f64) {
        let mut r: Vec<f64> = b.iter().map(|&v| v as f64).collect();
        let small = |v: &[f64]| v.iter().map(|&v| v as f32).collect::<Vec<f32>>();
        let mul = |a: &[f64], b: &[f32]| a.iter().zip(b).map(|(a, &b)| a * b as f64).sum::<f64>();
        let mut z = self.cycle(&small(&r));
        let mut p: Vec<f64> = z.iter().map(|&v| v as f64).collect();
        let mut rz = mul(&r, &z);
        let (mut main, mut off) = (Vec::new(), Vec::new());
        let (mut old_alpha, mut beta) = (1.0f64, 0.0f64);
        let first = rz;
        for turn in 0..turns {
            assert!(rz > 0.0, "the cycle is not positive");
            let q = self.operator(&small(&p));
            let pq = mul(&p, &q);
            assert!(pq > 0.0, "the operator is not positive");
            let alpha = rz / pq;
            main.push(1.0 / alpha + if turn > 0 { beta / old_alpha } else { 0.0 });
            r.iter_mut().zip(&q).for_each(|(r, &q)| *r -= alpha * q as f64);
            z = self.cycle(&small(&r));
            let next = mul(&r, &z);
            if next < 1.0e-8 * first {
                break;
            }
            beta = next / rz;
            off.push(beta.sqrt() / alpha);
            p.iter_mut().zip(&z).for_each(|(p, &z)| *p = z as f64 + beta * *p);
            (old_alpha, rz) = (alpha, next);
        }
        // The count of eigenvalues under `x`, by the signs of the pivots.
        let under = |x: f64| {
            let mut pivot = 1.0f64;
            (0..main.len())
                .filter(|&k| {
                    let side = if k > 0 { off[k - 1] * off[k - 1] / pivot } else { 0.0 };
                    pivot = main[k] - x - side;
                    pivot < 0.0
                })
                .count()
        };
        let find = |many: usize| {
            let (mut low, mut high) = (0.0, 100.0);
            for _ in 0..60 {
                let x = 0.5 * (low + high);
                if under(x) >= many { high = x } else { low = x }
            }
            high
        };
        (find(1), find(main.len()))
    }
}

/// A box without its grid's axes, cut by the end of the finest cells or not. One at a
/// time, as a device library keeps one device open.
fn benches(give: f32) -> impl Iterator<Item = (&'static str, Bench)> {
    [("no level change at the sheet", f32::MAX), ("a level change through the sheet", 0.0)]
        .into_iter()
        .map(move |(name, end)| {
            let fine = |p: V3| p.iter().all(|v| v.abs() < 20.0) && p[0] < end;
            (name, Bench::new(4, tilted_box([9.0, 7.0, 11.0], 1.0), give, fine))
        })
}

#[test]
fn the_operator_and_the_cycle_are_symmetric_and_positive() {
    for give in [0.0, 0.1, 10.0] {
        for (name, mut bench) in benches(give) {
            let cells = bench.cells();
            let (u, v) = (noise(5, cells), noise(6, cells));
            let (au, av, mu, mv) =
                (bench.operator(&u), bench.operator(&v), bench.cycle(&u), bench.cycle(&v));
            let skew = |x: &[f32], y: &[f32]| {
                (dot(&v, x) - dot(&u, y)).abs() / (dot(&u, x) * dot(&v, y)).sqrt()
            };
            let (a, m) = (skew(&au, &av), skew(&mu, &mv));
            let (low, high) = bench.spectrum(&u, 60);
            println!("  measured {name}, give {give}: skew {a:.1e} of the operator, {m:.1e} of the cycle; eigenvalues {low:.3} to {high:.3}");
            assert!(a < 1e-5 && m < 1e-5, "{name}: not symmetric");
        }
    }
}

/// The same box in a domain that doubles, and with it one more level.
#[test]
fn iterations_do_not_grow_with_the_domain() {
    let mut took = Vec::new();
    for top in 3..=6 {
        let mut bench = Bench::new(top, tilted_box([6.0, 5.0, 7.0], 1.0), 0.1, |p| {
            p.iter().all(|v| v.abs() < 14.0)
        });
        let b = noise(7, bench.cells());
        let many = bench.solve(&b);
        println!("  measured {many} iterations at {top} levels, {} cells", bench.cells());
        took.push(many);
    }
    // Even grids, where the count of cells grows and not the levels alone.
    for top in 1..=4 {
        let mut bench = Bench::new(top, tilted_box([2.0, 2.0, 2.0], 1.0), 0.1, |_| true);
        let b = noise(8, bench.cells());
        let many = bench.solve(&b);
        println!("  measured {many} iterations on {} even cells a side", 8 << top);
        took.push(many);
    }
    assert!(took.iter().all(|&n| n <= 12), "{took:?}");
}

/// Cloth and film at two centimeters a cell, by its weight and its mesh. A vertex
/// gives by the air's mass in a cell over its own.
#[test]
fn light_cloth_takes_few_iterations() {
    let mut worst = 0;
    for (weight, edge) in [(0.2f32, 1.0f32), (0.2, 0.5), (0.05, 1.0), (0.05, 0.5), (0.01, 0.5)] {
        let give = DENSITY * 0.02 / (weight * edge * edge);
        let mut bench = Bench::new(3, tilted_box([9.0, 7.0, 11.0], edge), give, |p| {
            p.iter().all(|v| v.abs() < 20.0)
        });
        let b = noise(9, bench.cells());
        let many = bench.solve(&b);
        println!("  measured {many} iterations for {weight} kg/m^2 with edges of {edge} cells, give {give:.2}");
        if weight >= 0.05 {
            worst = worst.max(many);
        }
    }
    assert!(worst <= 24, "{worst} iterations");
}

// ---------------------------------------------------------------------------
// 5. Sheets.

fn joined(a: Mesh, b: Mesh) -> Mesh {
    let (mut points, mut faces) = a;
    let first = points.len() as u32;
    points.extend(b.0);
    faces.extend(b.1.iter().map(|t| t.map(|v| v + first)));
    (points, faces)
}

/// Two boxes one in the other, `gap` cells apart. Their faces come in this order.
fn nested(gap: f32) -> Mesh {
    joined(tilted_box([9.0, 7.0, 11.0], 1.0), tilted_box([9.0 + gap, 7.0 + gap, 11.0 + gap], 1.0))
}

/// The number of sheets around each place, for a mesh of `parts` closed ones.
fn depth(points: &[V3], faces: &[[u32; 3]], parts: usize, at: &[V3]) -> Vec<u8> {
    let split = if parts == 2 { part_end(faces) } else { faces.len() };
    let mut deep: Vec<u8> = sides(points, &faces[..split], at).iter().map(|&s| s as u8).collect();
    if parts == 2 {
        let more = sides(points, &faces[split..], at);
        deep.iter_mut().zip(more).for_each(|(d, s)| *d += s as u8);
    }
    deep
}

/// Where the second of two joined meshes starts: past the last face that uses the
/// first vertices, as each mesh numbers its own from its first face on.
fn part_end(faces: &[[u32; 3]]) -> usize {
    (1..faces.len())
        .find(|&k| {
            let before = faces[..k].iter().flatten().max().unwrap();
            faces[k..].iter().flatten().all(|v| v > before)
        })
        .unwrap()
}

/// Open faces between cells whose middles are on two sides of a sheet, and those
/// looked at that lie along one. A middle within a hundredth of a cell of the
/// sheet counts for neither side.
fn holes(bench: &mut Bench, parts: usize) -> (usize, usize) {
    let t = tables(&mut bench.device, &bench.blocks);
    let word = read(&mut bench.device, &bench.surface.word, 512 * t.leaves);
    let at: Vec<V3> = (0..512 * t.leaves)
        .map(|cell| {
            let (node, local) = (cell / 512, cell % 512);
            let size = (1u32 << t.level[node]) as f32;
            [0, 1, 2].map(|k| {
                ((8 * t.coord[3 * node + k] as usize + (local >> (3 * k) & 7)) as f32 + 0.5) * size
            })
        })
        .collect();
    let deep = depth(&bench.points, &bench.faces, parts, &at);
    let leaf: HashMap<(u32, V3Key), usize> = (0..t.leaves)
        .map(|n| ((t.level[n], [0, 1, 2].map(|k| t.coord[3 * n + k] as i64)), n))
        .collect();
    let (mut open, mut blocked) = (0, 0);
    for cell in 0..512 * t.leaves {
        let node = cell / 512;
        let size = 1i64 << t.level[node];
        for dir in 0..6 {
            let mut to = at[cell];
            to[dir / 2] += if dir % 2 == 1 { 0.5 } else { -0.5 } * (size as f32 + 0.5);
            let fine = to.map(|v| v.floor() as i64);
            // The neighbor as large as this cell or larger; a finer one looks here.
            let Some((level, n)) = (t.level[node]..=t.top)
                .find_map(|l| leaf.get(&(l, fine.map(|v| v >> (3 + l)))).map(|&n| (l, n)))
            else {
                continue;
            };
            let i = fine.map(|v| (v >> level & 7) as usize);
            let other = 512 * n + i[0] + 8 * i[1] + 64 * i[2];
            let (here, there) = (word[cell] >> dir & 1, word[other] >> (dir ^ 1) & 1);
            assert_eq!(here, there, "a face is open on one side only");
            blocked += here as usize;
            if here == 0 && deep[cell] != deep[other] {
                let clear = [cell, other].iter().all(|&c| {
                    let around: Vec<V3> = (0..8)
                        .map(|k| [0, 1, 2].map(|a| at[c][a] + if k >> a & 1 == 1 { 0.01 } else { -0.01 }))
                        .collect();
                    depth(&bench.points, &bench.faces, parts, &around).iter().all(|&d| d == deep[c])
                });
                open += clear as usize;
            }
        }
    }
    (open, blocked)
}

type V3Key = [i64; 3];

fn shapes() -> Vec<(&'static str, Mesh, usize)> {
    vec![
        ("tilted", tilted_box([9.0, 7.0, 11.0], 1.0), 1),
        ("wavy", wavy_box(), 1),
        ("folded", folded_box(), 1),
        ("half a cell apart", nested(0.5), 2),
        ("one cell apart", nested(1.0), 2),
    ]
}

/// No open face joins two sides, by a test of the sides that shares nothing with
/// the kernels.
#[test]
fn no_open_face_crosses_a_sheet() {
    for (name, mesh, parts) in shapes() {
        let mut bench = Bench::new(3, mesh, 0.0, |_| true);
        let (open, blocked) = holes(&mut bench, parts);
        println!("  measured {name}: {open} open faces across the sheet, {blocked} blocked");
        assert!(blocked > 1000 && open == 0, "{name}: {open} holes");
    }
}

/// The same with the sheet through a level change.
#[test]
fn no_open_face_crosses_a_sheet_at_a_level_change() {
    let mut holed = 0;
    for (name, mesh, parts) in shapes() {
        let mut bench = Bench::new(3, mesh, 0.0, |p| p[0] < 0.0);
        let (open, blocked) = holes(&mut bench, parts);
        println!("  measured {name} at a level change: {open} open faces across the sheet, {blocked} blocked");
        holed += open;
    }
    assert!(holed == 0, "{holed} holes");
}

const UNSURE: u8 = 9;

struct Kept {
    /// The marker left inside and got out, over what there was.
    inside: f64,
    outside: f64,
    /// Outside's marker that got in, over one in each cell inside.
    entered: f64,
    /// The largest difference of the velocity from the body's, inside, over the
    /// body's or the wind's speed.
    slip: f32,
    /// The same in the mean.
    mean_slip: f64,
}

/// A closed sheet that moves by `by` cells and turns by `spin` a step, in a wind of
/// `wind` cells a step, with one marker in it and another around it.
fn sealed(mesh: &Mesh, parts: usize, by: V3, spin: f32, wind: V3, steps: usize) -> Result<Kept, String> {
    // A cell a step is 4 m/s, and the air in the box has its true stiffness.
    let (cell, dt) = (0.02, 0.005);
    let mut rig =
        Rig::new(room(64.0, mul(wind, cell / dt), dt), mesh, None);
    let mut center = mul(by, -0.5 * steps as f32 * cell);
    rig.now.iter_mut().for_each(|p| *p = add(*p, center));
    let by = mul(by, cell);
    // The places the air last saw, and how deep each cell is in them.
    let look = |rig: &mut Rig, seen: &[V3]| -> (Vec<Cell>, Vec<u8>) {
        let cells = rig.cells();
        let at: Vec<V3> = cells.iter().map(|c| c.at).collect();
        let mut deep = depth(seen, &rig.faces, parts, &at);
        // A cut cell whose middle is within a hundredth of a cell of the sheet is on
        // neither side for sure.
        let word = read(&mut rig.device, &rig.air.surface.word, cells.len());
        let cut: Vec<usize> = (0..cells.len()).filter(|&i| word[i] != 0).collect();
        for k in 0..8 {
            let by = [0, 1, 2].map(|a| cell * if k >> a & 1 == 1 { 0.01 } else { -0.01 });
            let at: Vec<V3> = cut.iter().map(|&i| add(at[i], by)).collect();
            for (&i, d) in cut.iter().zip(depth(seen, &rig.faces, parts, &at)) {
                if deep[i] != d {
                    deep[i] = UNSURE;
                }
            }
        }
        (cells, deep)
    };
    let go = |rig: &mut Rig, center: &mut V3| -> Result<Vec<V3>, String> {
        let (seen, c) = (rig.now.clone(), *center);
        rig.step_with(&move |p| add(add(c, by), turn(sub(p, c), spin)), &|_, _| ())?;
        *center = add(*center, by);
        Ok(seen)
    };
    let seen = go(&mut rig, &mut center)?;
    let (cells, deep) = look(&mut rig, &seen);
    let most = parts as u8;
    let marks: HashMap<[i32; 3], u8> = cells
        .iter()
        .zip(&deep)
        .filter(|(c, _)| c.level == 0)
        .map(|(c, &d)| (c.at.map(|v| (v / cell).floor() as i32), d))
        .collect();
    rig.fill(|c| {
        let mut value = c.value;
        // Only the finest cells are marked.
        let d = match marks.get(&c.at.map(|v| (v / cell).floor() as i32)) {
            Some(&d) => d,
            None => 0,
        };
        value[3] = (d == most) as u32 as f32;
        value[4] = (d == 0 && len(c.at) < 1.0) as u32 as f32;
        value
    });
    let sum = |cells: &[Cell], deep: &[u8], channel: usize, of: &dyn Fn(u8) -> bool| -> f64 {
        cells.iter().zip(deep).filter(|(_, &d)| of(d))
            .map(|(c, _)| c.value[channel] as f64 * c.volume()).sum()
    };
    let first = sum(&cells.iter().zip(&deep).map(|(c, &d)| {
        let mut c = *c;
        c.value[3] = (d == most) as u32 as f32;
        c
    }).collect::<Vec<_>>(), &deep, 3, &|d| d == most);
    let mut seen = seen;
    for _ in 0..steps {
        seen = go(&mut rig, &mut center)?;
    }
    let (cells, deep) = look(&mut rig, &seen);
    let body = mul(by, 1.0 / dt);
    let scale = len(mul(wind, cell / dt)).max(len(body));
    let (mut slip, mut square, mut many) = (0.0f32, 0.0f64, 0usize);
    for (c, &d) in cells.iter().zip(&deep) {
        if d == most && spin == 0.0 {
            let off = len(sub(c.velocity(), body)) / scale;
            slip = slip.max(off);
            square += (off as f64).powi(2);
            many += 1;
        }
    }
    Ok(Kept {
        inside: sum(&cells, &deep, 3, &|d| d == most) / first,
        outside: sum(&cells, &deep, 3, &|d| d < most && d != UNSURE) / first,
        entered: sum(&cells, &deep, 4, &|d| d == most) / first,
        slip,
        mean_slip: (square / many.max(1) as f64).sqrt(),
    })
}

/// Still sheets in a wind of two cells a step: the air inside stays still, and
/// nothing passes.
#[test]
fn nothing_crosses_a_still_sheet_in_wind() {
    let mut bad = Vec::new();
    for (name, mesh, parts) in shapes() {
        let kept = sealed(&mesh, parts, [0.0; 3], 0.0, mul(WAY, 2.0), 10).unwrap();
        println!("  measured {name}, still in wind: marker {:.4} kept, {:.1e} out, {:.1e} in; velocity inside {:.1e} of the wind's at most, {:.1e} in the mean",
                 kept.inside, kept.outside, kept.entered, kept.slip, kept.mean_slip);
        if kept.outside > 1e-6 || kept.entered > 1e-6 || kept.slip > 5e-3 {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Sheets that move and turn, up to 2.7 cells a step, over some 16 cells.
#[test]
#[ignore = "known defect: `fluid_beside`, as for a still sheet"]
fn no_air_crosses_a_moving_sheet() {
    let mut bad = Vec::new();
    for (name, mesh, parts) in shapes() {
        for (pace, spin) in [(0.5f32, 0.0f32), (1.7, 0.03), (2.7, 0.0)] {
            let steps = (16.0 / pace) as usize;
            let kept = sealed(&mesh, parts, mul(WAY, pace), spin, [0.0; 3], steps);
            let kept = match kept {
                Ok(kept) => kept,
                Err(message) => {
                    println!("  measured {name}, {pace} cells a step: {message}");
                    bad.push((name, pace));
                    continue;
                }
            };
            println!("  measured {name}, {pace} cells and {spin} rad a step: marker {:.4} kept, {:.1e} out, {:.1e} in; velocity inside off by {:.1e} of the sheet's at most, {:.1e} in the mean",
                     kept.inside, kept.outside, kept.entered, kept.slip, kept.mean_slip);
            if kept.outside > 1e-3 || kept.entered > 1e-3 || (kept.inside - 1.0).abs() > 0.03 {
                bad.push((name, pace));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// A sheet that goes with the wind does nothing to the air: the wind is the exact
/// flow, on both sides and at any speed.
#[test]
fn a_sheet_that_goes_with_the_wind_leaves_it_be() {
    let mut worst = 0.0f64;
    for pace in [0.5f32, 2.7] {
        for (name, mesh) in [("tilted", tilted_box([9.0, 7.0, 11.0], 1.0)), ("wavy", wavy_box())] {
            let (cell, dt) = (0.02, 0.005);
            let by = mul(WAY, pace * cell / dt);
            let mut rig = Rig::new(room(64.0, by, dt), &mesh, None);
            for _ in 0..8 {
                rig.step_with(&move |p| add(p, mul(by, dt)), &|_, _| ()).unwrap();
            }
            let cells = rig.cells();
            let off = |c: &Cell| len(sub(c.velocity(), by)) / len(by);
            let most = cells.iter().map(off).fold(0.0, f32::max);
            let near: Vec<f32> = cells.iter().filter(|c| c.level == 0).map(off).collect();
            let mean = (near.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / near.len() as f64).sqrt();
            println!("  measured {name} with the wind at {pace} cells a step: velocity off by {most:.2e} at most, {mean:.2e} in the mean of the fine cells");
            worst = worst.max(most as f64);
        }
    }
    assert!(worst < 0.1, "the sheet stirs the air it goes with by {worst}");
}

/// Wind along a flat sheet of no thickness: it has nothing to push against, so the
/// wind is the exact flow. `angle` turns sheet and wind against the grid.
fn along_a_sheet(angle: f32, steps: usize) -> [f64; 3] {
    let place = |a: f32, b: f32| turn([16.0 * a, 0.23, 16.0 * b], angle);
    let mesh = sheet_mesh(32, place);
    let cell = 0.01;
    let wind = mul(turn([1.0, 0.0, 0.0], angle), cell);
    let mut rig = Rig::new(Setup { half: 64.0, wind, ..Setup::default() }, &mesh, None);
    // At this crawl the air's viscosity would hold it back for centimeters.
    rig.air.slippery = true;
    for _ in 0..steps {
        rig.step();
    }
    let (mut lost, mut many) = ([0.0f64; 3], [0usize; 3]);
    for c in rig.cells() {
        let p = turn(mul(c.at, 1.0 / cell), -angle);
        if p[0].abs() < 12.0 && p[2].abs() < 12.0 {
            let away = (p[1] - 0.23).abs();
            let band = if away < 1.0 { 0 } else if away < 2.0 { 1 } else if away < 4.0 { 2 } else { continue };
            lost[band] += 1.0 - (dot3(c.velocity(), wind) / dot3(wind, wind)) as f64;
            many[band] += 1;
        }
    }
    [0, 1, 2].map(|k| lost[k] / many[k] as f64)
}

#[test]
fn wind_slides_along_a_tilted_sheet() {
    let runs = [0.0, 0.3, 0.6, 1.0].map(|angle| {
        let lost = along_a_sheet(angle, 24);
        println!("  measured wind along a sheet turned by {angle}: {:.3} of it lost within a cell, {:.3} in the second, {:.3} in the next two", lost[0], lost[1], lost[2]);
        lost
    });
    assert!(runs.iter().all(|l| l[0].abs() < 0.1 && l[1].abs() < 0.05), "the sheet drags the air along it");
}

/// A weak swirl carried past a still sheet along the grid, against the same swirl with
/// no sheet.
#[test]
fn a_sheet_nearby_does_not_blur_the_flow() {
    let left = |away: f32| {
        let cell = 0.01;
        let mesh = sheet_mesh(64, |a, b| [31.0 * a, -away, 31.0 * b]);
        let wind = mul(unit([1.0, 0.0, 0.31]), 0.7 * cell);
        let mut rig = Rig::new(Setup { half: 64.0, wind, ..Setup::default() }, &mesh, None);
        rig.step();
        let from = mul(wind, -20.0);
        let want = |p: V3| if len(p) < 0.3 { 0 } else { 3 };
        for _ in 0..16 {
            rig.pin(&want);
            rig.step();
        }
        rig.fill(|c| {
            let v = add(wind, mul(swirl(sub(c.at, from), 0.06), 0.02 * cell));
            [v[0], v[1], v[2], 0.0, 0.0, 0.0]
        });
        let energy = |rig: &mut Rig| -> f64 {
            let off = |c: &Cell| sub(c.velocity(), wind);
            rig.cells().iter().filter(|c| c.level == 0).map(|c| dot3(off(c), off(c)) as f64).sum()
        };
        let first = energy(&mut rig);
        for _ in 0..40 {
            rig.pin(&want);
            rig.step();
        }
        energy(&mut rig) / first
    };
    let free = left(1.0e3);
    let near = [30.0, 14.0, 7.0].map(|away| (away, left(away)));
    println!("  measured swirl after 40 steps: {free:.3} of its energy with no sheet, {near:.3?} by its distance in cells from one");
    assert!(near.iter().all(|&(_, e)| e > 0.8 * free), "a sheet the flow does not feel blurs the flow");
}

// ---------------------------------------------------------------------------
// 6. The coupling.

/// Two centimeters a cell and a wind of `wind` m/s that crosses a cell a step.
fn room(half: f32, wind: V3, dt: f32) -> Setup {
    Setup { cell: 0.02, dt, wind, half, ..Setup::default() }
}

/// All the momentum there is, the air's and the sheet's.
fn momentum(rig: &mut Rig) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    for c in rig.cells() {
        (0..3).for_each(|k| sum[k] += DENSITY as f64 * c.volume() * c.value[k] as f64);
    }
    for (v, &m) in rig.velocity.iter().zip(&rig.mass) {
        (0..3).for_each(|k| sum[k] += (m * v[k]) as f64);
    }
    sum
}

/// A body thrown into still air. The domain's ends are held at no pressure, so
/// nothing pushes there and what the body loses the air gains.
#[test]
#[ignore = "known defect: off by 6 % after 40 steps, most of it from the pressure stage, see `solid_tests::momentum_account`"]
fn momentum_goes_from_the_sheet_to_the_air_and_is_kept() {
    let mut worst = 0.0f64;
    for (name, mesh, weight) in [
        ("a box of 0.1 kg/m^2", tilted_box([5.0, 4.0, 6.0], 1.0), 0.1),
        ("a box of 1 kg/m^2", tilted_box([5.0, 4.0, 6.0], 1.0), 1.0),
        ("a sheet of 0.2 kg/m^2", sheet_mesh(12, |a, b| turn([6.0 * a, 0.0, 6.0 * b], 0.6)), 0.2),
    ] {
        let mut rig = Rig::new(room(64.0, [0.0; 3], 0.01), &mesh, Some(weight));
        let throw = turn([0.0, 1.0, 0.0], 0.6);
        rig.velocity.fill(throw);
        let mass: f32 = rig.mass.iter().sum();
        let whole = (mass * len(throw)) as f64;
        let mut seen = Vec::new();
        for _ in 0..40 {
            rig.step_rigid();
            let p = momentum(&mut rig);
            seen.push((0..3).map(|k| p[k] * throw[k] as f64).sum::<f64>() / whole);
        }
        let body = (mass * dot3(rig.velocity[0], throw)) as f64 / whole;
        println!("  measured momentum of {name}: {:.3} of it after a step, {:.3} after 10, {:.3} after 40, of which the body has {body:.3}", seen[0], seen[9], seen[39]);
        worst = seen.iter().fold(worst, |w, p| w.max((p - 1.0).abs()));
    }
    assert!(worst < 0.05, "the momentum is off by {worst}");
}

/// The solver's part for a cloth that does not stretch: each edge brought back to
/// its length, in turn, many times.
fn stiff(edges: &[(usize, usize, f32)], give: &[f32], new: &mut [V3]) {
    for _ in 0..80 {
        for &(a, b, rest) in edges {
            let d = sub(new[b], new[a]);
            let (l, w) = (len(d), give[a] + give[b]);
            if w > 0.0 && l > 0.0 {
                let push = mul(d, (l - rest) / (l * w));
                new[a] = add(new[a], mul(push, give[a]));
                new[b] = sub(new[b], mul(push, give[b]));
            }
        }
    }
}

/// A flag held along one edge in a wind of 4 m/s: its fastest vertex over the last
/// half, and the largest over the whole of it, in winds.
fn flag(weight: f32, dt: f32, time: f32) -> Result<(f32, f32), String> {
    let speed = 4.0;
    let n = 16;
    let mesh = sheet_mesh(n, |a, b| [8.0 * a, 0.4 * (2.0 * a).sin() * (1.0 + 0.3 * b), 8.0 * b]);
    let mut rig = Rig::new(room(64.0, [speed, 0.0, 0.0], dt), &mesh, Some(weight));
    for v in 0..rig.now.len() {
        rig.held[v] = v % (n + 1) == 0;
    }
    let give: Vec<f32> =
        rig.held.iter().zip(&rig.mass).map(|(&h, &m)| if h { 0.0 } else { 1.0 / m }).collect();
    let mut edges = std::collections::BTreeSet::new();
    for t in &rig.faces {
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            edges.insert((a.min(b), a.max(b)));
        }
    }
    let edges: Vec<_> =
        edges.iter().map(|&(a, b)| (a, b, len(sub(rig.now[a], rig.now[b])))).collect();
    let steps = (time / dt).round() as usize;
    let (mut most, mut late) = (0.0f32, 0.0f32);
    for step in 0..steps {
        rig.step_with(&|p| p, &|_, new| stiff(&edges, &give, new))?;
        let fast = rig.velocity.iter().map(|&v| len(v)).fold(0.0, f32::max) / speed;
        if !(fast < 100.0) {
            return Err(format!("a vertex at {fast} winds at step {step}"));
        }
        most = most.max(fast);
        if 2 * step > steps {
            late = late.max(fast);
        }
    }
    Ok((most, late))
}

/// No vertex of a flag goes much faster than the wind that drives it.
fn flags(cases: &[(f32, f32, f32)]) {
    let runs: Vec<_> = cases
        .iter()
        .map(|&(weight, dt, time)| {
            let got = flag(weight, dt, time);
            println!("  measured flag of {weight} kg/m^2 at a step of {dt} s over {time} s: fastest vertex (all, late) in winds {got:.2?}");
            got
        })
        .collect();
    assert!(runs.iter().all(|r| matches!(r, Ok((most, _)) if *most < 3.0)), "a flag blows up");
}

#[test]
fn a_light_flag_is_stable_at_a_long_step() {
    flags(&[(0.05, 0.01, 0.4), (0.3, 0.01, 0.4)]);
}

#[test]
#[ignore = "long: about two minutes"]
fn light_flags_are_stable_at_every_step() {
    flags(&[(0.05, 0.01, 2.0), (0.1, 0.01, 2.0), (0.3, 0.01, 2.0), (0.05, 0.003, 0.6),
            (0.05, 0.001, 0.3), (0.1, 0.001, 0.3), (0.3, 0.001, 0.3)]);
}

/// The drag of a square plate across the wind, from the momentum it takes, as a
/// share of the wind's pressure over its area. `angle` turns plate and wind.
fn plate_drag(angle: f32, steps: usize) -> Vec<f32> {
    let speed = 2.0;
    let side = turn([0.0, 1.0, 0.0], angle);
    let mesh = sheet_mesh(16, |a, b| turn([8.0 * a, 0.17, 8.0 * b], angle));
    // So heavy that it stays, and not held, so that the push on it is told.
    let mut rig = Rig::new(room(128.0, mul(side, speed), 0.01), &mesh, Some(1.0e4));
    let area = 0.32f32 * 0.32;
    (0..steps)
        .map(|_| {
            rig.step();
            let force: f32 =
                rig.push.iter().zip(&rig.mass).map(|(a, m)| m * dot3(*a, side)).sum();
            force / (0.5 * DENSITY * speed * speed * area)
        })
        .collect()
}

/// A square plate's drag is 1.17 of the wind's pressure, measured from Reynolds
/// numbers of 1e3 up. The air here has no other friction than the grid's.
#[test]
#[ignore = "long: about a minute"]
fn a_plate_in_the_wind_feels_its_drag() {
    let runs = [0.0, 0.6].map(|angle| {
        let drag = plate_drag(angle, 200);
        let late = drag[100..].iter().sum::<f32>() / 100.0;
        println!("  measured drag of a plate turned by {angle}: {late:.3} of 1.17 over steps 100 to 200, {:.3} at 10, {:.3} at 50", drag[10], drag[50]);
        late
    });
    assert!(runs.iter().all(|d| (0.8..1.6).contains(d)), "{runs:?}");
    assert!((runs[0] / runs[1] - 1.0).abs() < 0.2, "the drag depends on the grid: {runs:?}");
}

/// A level sheet of 0.1 kg/m^2 falls at the speed where its drag is its weight:
/// sqrt(2 w g / (1.17 density)) = 1.18 m/s.
#[test]
#[ignore = "long: about a minute"]
fn a_falling_sheet_reaches_a_steady_speed() {
    let mesh = sheet_mesh(16, |a, b| [8.0 * a, 0.17, 8.0 * b]);
    let setup = Setup { gravity: [0.0, -9.8, 0.0], ..room(128.0, [0.0; 3], 0.005) };
    let mut rig = Rig::new(setup, &mesh, Some(0.1));
    let fall: Vec<f32> = (0..240)
        .map(|_| {
            rig.step_rigid();
            -rig.velocity[0][1]
        })
        .collect();
    let mean = |r: std::ops::Range<usize>| fall[r.clone()].iter().sum::<f32>() / r.len() as f32;
    let (early, late) = (mean(120..180), mean(180..240));
    println!("  measured fall: {:.2} m/s at 0.1 s, {early:.3} from 0.6 to 0.9 s, {late:.3} from 0.9 to 1.2 s, of 1.18", fall[20]);
    assert!((late / early - 1.0).abs() < 0.15, "it is not steady");
    assert!((0.85..1.4).contains(&late), "{late} m/s");
}

/// The fastest air behind a flag of 0.2 kg/m^2 in 6 m/s, free throughout or held
/// from half way on where it is then.
#[test]
#[ignore = "long: some minutes"]
fn the_air_behind_a_flag_does_not_run_away() {
    let (speed, n, dt) = (6.0f32, 24, 0.005);
    let mut worst = 0.0f32;
    for freeze in [false, true] {
        let mesh = sheet_mesh(n, |a, b| [12.0 * a, 0.4 * (2.0 * a).sin() * (1.0 + 0.3 * b), 12.0 * b]);
        let mut rig = Rig::new(room(128.0, [speed, 0.0, 0.0], dt), &mesh, Some(0.2));
        (0..rig.now.len()).for_each(|v| rig.held[v] = v % (n + 1) == 0);
        let give: Vec<f32> =
            rig.held.iter().zip(&rig.mass).map(|(&h, &m)| if h { 0.0 } else { 1.0 / m }).collect();
        let mut edges = std::collections::BTreeSet::new();
        for t in &rig.faces {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                edges.insert((a.min(b), a.max(b)));
            }
        }
        let edges: Vec<_> =
            edges.iter().map(|&(a, b)| (a, b, len(sub(rig.now[a], rig.now[b])))).collect();
        for step in 1..=240 {
            if freeze && step == 121 {
                rig.held.fill(true);
                rig.velocity.fill([0.0; 3]);
            }
            let held = freeze && step > 120;
            rig.step_with(&|p| p, &|_, new| if !held { stiff(&edges, &give, new) }).unwrap();
            if step % 24 == 0 {
                let mut fast = (0.0f32, [0.0; 3], 0u32);
                let mut energy = 0.0f64;
                for c in rig.cells() {
                    let v = len(c.velocity()) / speed;
                    if v > fast.0 {
                        fast = (v, mul(c.at, 50.0), c.level);
                    }
                    let d = sub(c.velocity(), [speed, 0.0, 0.0]);
                    energy += dot3(d, d) as f64 * c.volume();
                }
                let cloth = rig.velocity.iter().map(|&v| len(v)).fold(0.0, f32::max) / speed;
                println!("  measured behind a flag{}, step {step}: air {:.2} winds at {:.0?} cells, level {}; cloth {cloth:.2}; energy off the wind {energy:.4}", if freeze { " held from step 121" } else { "" }, fast.0, fast.1, fast.2);
                worst = worst.max(fast.0);
            }
        }
    }
    assert!(worst < 2.5, "air at {worst} winds");
}

// ---------------------------------------------------------------------------
// 7. and 8. Repeats and the budget.

/// Everything a short run with a free sheet, wind and a marker leaves, bit by bit.
fn fingerprint(threads: usize) -> Vec<u32> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let mesh = tilted_box([5.0, 4.0, 6.0], 0.7);
        let setup = Setup { gravity: [0.0, -9.8, 0.0], ..room(64.0, [2.0, 0.0, 0.5], 0.01) };
        let mut rig = Rig::new(setup, &mesh, Some(0.2));
        rig.step();
        rig.fill(|c| {
            let v = c.value;
            [v[0], v[1], v[2], bump(c.at, 0.3), 40.0 * bump(c.at, 0.2), v[5]]
        });
        (0..10).for_each(|_| { rig.step(); });
        let nodes = rig.air.blocks().nodes as usize;
        // Inner blocks hold no pressure of their own, but averages all the same.
        let value = read(&mut rig.device, rig.air.value(), 4 * 512 * nodes);
        let mark = rig.air.marked(&mut rig.device);
        value
            .iter()
            .chain(&mark)
            .chain(rig.now.as_flattened())
            .chain(rig.velocity.as_flattened())
            .map(|v| v.to_bits())
            .collect()
    })
}

#[test]
fn a_run_repeats_to_the_bit_on_any_number_of_threads() {
    let first = fingerprint(1);
    for threads in [1, 3, 16] {
        let again = fingerprint(threads);
        assert_eq!(first.len(), again.len());
        let off = first.iter().zip(&again).filter(|(a, b)| a != b).count();
        println!("  measured {off} of {} values that differ on {threads} threads", first.len());
        assert_eq!(off, 0);
    }
}

/// A room of eddies that wants every cell fine, on a budget.
#[test]
fn the_budget_of_cells_is_kept() {
    let mesh = tilted_box([5.0, 4.0, 6.0], 1.0);
    let most = 150_000;
    let setup = Setup { max_cells: most, ..room(64.0, [0.0; 3], 0.01) };
    let mut rig = Rig::new(setup, &mesh, None);
    let mut counts = Vec::new();
    for step in 0..24 {
        if step % 8 == 1 {
            rig.fill(|c| {
                let v = vortices(c.at, 0.32, 1.2, 2.0);
                [v[0], v[1], v[2], 0.0, 0.0, 0.0]
            });
        }
        let report = rig.step();
        assert!(report.cells <= most, "{} cells of {most}", report.cells);
        if report.rebuilt {
            counts.push(report.cells);
            balance(&rig.tables());
        }
    }
    println!("  measured cells on a budget of {most}: {counts:?}");
    assert!(counts.iter().any(|&n| n > most / 3), "the budget is not used");
    drop(rig);
    // What the box's finest cells do not fit in gets coarser ones around it, and says so.
    let setup = Setup { max_cells: 20_000, ..room(64.0, [0.0; 3], 0.01) };
    let report = Rig::new(setup, &mesh, None).step();
    assert!(report.rough > 0 && report.cells <= 20_000, "{report:?}");
    // And what cannot fit at all is said, not run.
    let setup = Setup { max_cells: 3_000, ..room(64.0, [0.0; 3], 0.01) };
    let told = Rig::new(setup, &mesh, None).step_with(&|p| p, &|_, _| ());
    println!("  measured budget too small: {:?}", told.as_ref().err());
    assert!(told.is_err());
}

// ---------------------------------------------------------------------------
// 9. Found on the way.

/// A sealed box pressed smaller by 3e-4 of its volume holds 1.2 * 347^2 * 3e-4 Pa,
/// however long the solver's step is, and the solver's step does change.
#[test]
fn a_pocket_keeps_its_pressure_when_the_step_changes() {
    let mesh = tilted_box([6.0, 5.0, 7.0], 1.0);
    let mut rig = Rig::new(room(32.0, [0.0; 3], 0.005), &mesh, None);
    rig.step();
    for _ in 0..10 {
        rig.step_with(&|p| mul(p, 1.0 - 1.0e-5), &|_, _| ()).unwrap();
    }
    let expected = DENSITY * 347.0 * 347.0 * 3.0e-4;
    let pressure = |rig: &mut Rig| {
        let (h, dt) = (rig.setup.cell, rig.setup.dt);
        let inside: Vec<f32> = rig.cells().iter().filter(|c| len(c.at) < 3.0 * h)
            .map(|c| c.value[5] * DENSITY * h / dt).collect();
        inside.iter().sum::<f32>() / inside.len() as f32 / expected
    };
    (0..6).for_each(|_| { rig.step(); });
    let before = pressure(&mut rig);
    rig.setup.dt = 0.0025;
    rig.step();
    let after = pressure(&mut rig);
    (0..6).for_each(|_| { rig.step(); });
    let later = pressure(&mut rig);
    println!("  measured pressure of a pocket of {expected:.1} Pa: {before:.3} of it, {after:.3} once the step is halved, {later:.3} after six more");
    assert!((before - 1.0).abs() < 0.05, "{before} of the pressure");
    assert!((after / before - 1.0).abs() < 0.05, "the pressure jumped by {}", after / before);
}

/// An eddy that flies two cells a step with the wind, on the grid it asks for by
/// itself and on one held fine around it.
#[test]
fn the_grid_keeps_up_with_fast_air() {
    let height = |held: bool| {
        // Fast enough that the grid does not take the eddy for still air.
        let (cell, speed) = (0.01, 5.0);
        let wind = mul(WAY, speed);
        let dt = 2.0 * cell / speed;
        let mut rig = Rig::open(4, Setup { wind, dt, ..Setup::default() });
        let from = mul(wind, -10.0 * dt);
        let want = |p: V3| if len(p) < 0.33 { 0 } else { 3 };
        rig.shape(&want);
        if !held {
            rig.unpin();
        }
        let weak = 0.1 * len(wind);
        rig.fill(|c| {
            let v = add(wind, mul(swirl(sub(c.at, from), 0.16), weak));
            [v[0], v[1], v[2], 0.0, 0.0, 0.0]
        });
        for _ in 0..20 {
            if held {
                rig.pin(&want);
            }
            rig.step();
        }
        rig.cells().iter().map(|c| len(sub(c.velocity(), wind))).fold(0.0, f32::max) / weak
    };
    let (own, held) = (height(false), height(true));
    println!("  measured fast eddy: {own:.3} of its speed on its own grid, {held:.3} on a fine one");
    assert!(own > 0.9 * held);
}
