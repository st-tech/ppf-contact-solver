// File: fluid_sim/hair_tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Hair and air against the drag law, porous media, and what both keep.

use ppf_cts_compute::{AllocLabel, Buffer};

use super::air::{Air, Coupling, Report, Settings};
use super::hair::{strands_of, Segment};
use super::meter::Meter;
use super::solids::Rigid;
use super::walls::Mesh;
use crate::data::{FixPair, VertexProp};

type V3 = [f32; 3];
const LABEL: AllocLabel = AllocLabel("hair_tests");
const DENSITY: f32 = 1.2;
const VISCOSITY: f64 = 1.81e-5;
const HAIR: f32 = 8.0e-5;
/// A hair's mass a meter.
const LINE: f32 = 6.5e-6;

fn add(a: V3, b: V3) -> V3 {
    [0, 1, 2].map(|k| a[k] + b[k])
}
fn mul(a: V3, s: f32) -> V3 {
    a.map(|v| v * s)
}
fn len(a: V3) -> f32 {
    a.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// The law written again, in double: the push on a meter of strand at the speeds
/// across and along it.
fn law(across: f64, along: f64, thick: f64) -> [f64; 2] {
    let rho = f64::from(DENSITY);
    let speed = across.hypot(along);
    let re = rho * speed * thick / VISCOSITY;
    let viscous = 0.5 * rho * thick * speed * (6.8 / re.powf(0.89) + 1.96 / re.sqrt());
    let shape = 1.18 - 4.0e-4 * re / (1.0 + 3.64e-7 * re * re);
    [(viscous + 0.5 * rho * thick * across * shape) * across, 0.5 * viscous * along]
}

/// Strands and an optional held sheet in the air, with a stand-in for the solver
/// that knows no force between the vertices.
struct Room {
    device: Meter,
    air: Air,
    settings: Settings,
    gravity: V3,
    now: Vec<V3>,
    velocity: Vec<V3>,
    mass: Vec<f32>,
    held: Vec<bool>,
    push: Vec<V3>,
    last_dt: f32,
    buffers: [Buffer<f32>; 3],
    prop: Buffer<VertexProp>,
    fix: Buffer<FixPair>,
}

struct Scene {
    cell: f32,
    wind: V3,
    gravity: V3,
    /// The domain's half side, in meters, up to a power of two of blocks.
    half: f32,
    thick: f32,
    /// Mass a meter of rod.
    line: f32,
    held: bool,
    max_cells: u32,
    /// Finest cells around the strands, however few.
    finest: bool,
    /// The sheet closes a solid.
    solid: bool,
    /// Whether the air pushes the strands.
    pushes: bool,
}

impl Default for Scene {
    fn default() -> Scene {
        Scene {
            cell: 0.01, wind: [0.0; 3], gravity: [0.0; 3], half: 0.32, thick: HAIR, line: LINE,
            held: false, max_cells: 1 << 28, finest: false, solid: false,
            pushes: true,
        }
    }
}

/// A strand of `n` segments from `a` to `b`.
type Strand = (V3, V3, usize);

impl Room {
    fn new(scene: Scene, strands: &[Strand], sheet: (Vec<V3>, Vec<[u32; 3]>)) -> Room {
        let mut device = Meter::new();
        let (mut now, triangles) = sheet;
        let mut held = vec![true; now.len()];
        let mut mass = vec![1.0; now.len()];
        let mut segments = Vec::new();
        let many = strands_of(f64::from(scene.line), f64::from(scene.thick)) as f32;
        for &(a, b, n) in strands {
            let first = now.len() as u32;
            let length = len(add(b, mul(a, -1.0))) / n as f32;
            for k in 0..=n {
                let t = k as f32 / n as f32;
                now.push(add(mul(a, 1.0 - t), mul(b, t)));
                held.push(scene.held);
                let part = if k == 0 || k == n { 0.5 } else { 1.0 };
                mass.push(part * length * scene.line);
            }
            segments.extend((0..n as u32).map(|k| Segment {
                ends: [first + k, first + k + 1], length, thick: scene.thick, strands: many,
            }));
        }
        let count = now.len();
        let mut buffers: [Buffer<f32>; 3] = Default::default();
        for buffer in &mut buffers {
            buffer.size(&mut device, 3 * count, LABEL).unwrap();
        }
        let (mut prop, mut fix) = (Buffer::default(), Buffer::default());
        prop.size(&mut device, count, LABEL).unwrap();
        fix.size(&mut device, count, LABEL).unwrap();
        let settings = Settings {
            cell: scene.cell, max_cells: scene.max_cells, density: DENSITY, wind: scene.wind,
            pushes: scene.pushes, ..Default::default()
        };
        let reach = 0.999 * scene.half / 16.0;
        let mut air = Air::default();
        air.install(
            &mut device, settings, &triangles, &now, Mesh::default(), ([-reach; 3], [reach; 3]),
        ).unwrap();
        air.install_hair(&mut device, &segments).unwrap();
        if scene.solid {
            let (_, sides) = Rigid::new(&[0, 1, 2, 3, 4, 5, 6, 7], &triangles, &now);
            air.fill_solids(&mut device, &sides, &[]).unwrap();
        }
        air.hair.finest = scene.finest;
        Room {
            device, air, settings, gravity: scene.gravity, velocity: vec![[0.0; 3]; count],
            push: vec![[0.0; 3]; count], now, mass, held, last_dt: 1.0e-3, buffers, prop, fix,
        }
    }

    /// One step of `dt`. A held vertex moves at `drive`.
    fn step_at(&mut self, dt: f32, drive: V3) -> Report {
        let count = self.now.len();
        let before: Vec<V3> =
            (0..count).map(|v| add(self.now[v], mul(self.velocity[v], -self.last_dt))).collect();
        let device = &mut self.device;
        self.buffers[0].write(device, 0, self.now.as_flattened()).unwrap();
        self.buffers[1].write(device, 0, before.as_flattened()).unwrap();
        self.buffers[2].write(device, 0, &vec![0.0; 3 * count]).unwrap();
        let prop: Vec<VertexProp> = (0..count)
            .map(|v| VertexProp {
                mass: self.mass[v], fix_index: if self.held[v] { v as u32 + 1 } else { 0 },
                ..Default::default()
            })
            .collect();
        self.prop.write(device, 0, &prop).unwrap();
        let fix: Vec<FixPair> = (0..count)
            .map(|v| {
                let mut pair = FixPair::default();
                let to = add(self.now[v], mul(drive, dt));
                (0..3).for_each(|k| pair.position[k] = to[k]);
                pair
            })
            .collect();
        self.fix.write(device, 0, &fix).unwrap();
        let coupling = Coupling {
            current: self.buffers[0].handle(), previous: self.buffers[1].handle(),
            prop: self.prop.handle(), fix: self.fix.handle(),
            acceleration: self.buffers[2].handle(), time: 0.0, until: f64::from(dt),
            previous_dt: self.last_dt, dt, gravity: self.gravity,
        };
        // Safety: every handle is one of this room's own buffers.
        let report = unsafe { self.air.step(device, coupling) }.unwrap().unwrap();
        let mut push = vec![0.0; 3 * count];
        self.buffers[2].read(device, 0, &mut push).unwrap();
        self.push = push.chunks(3).map(|p| [p[0], p[1], p[2]]).collect();
        for v in 0..count {
            self.velocity[v] = if self.held[v] {
                drive
            } else {
                add(self.velocity[v], mul(add(self.gravity, self.push[v]), dt))
            };
            self.now[v] = add(self.now[v], mul(self.velocity[v], dt));
        }
        self.last_dt = dt;
        report
    }

    fn step(&mut self, dt: f32) -> Report {
        self.step_at(dt, [0.0; 3])
    }

    /// Each cell's middle, size and velocity.
    fn cells(&mut self) -> Vec<(V3, f32, V3)> {
        let blocks = self.air.blocks();
        let (leaves, nodes, top) = (blocks.leaves as usize, blocks.nodes as usize, blocks.top);
        let mut level = vec![0u32; leaves];
        let mut coord = vec![0u32; 3 * leaves];
        blocks.level.read(&mut self.device, 0, &mut level).unwrap();
        blocks.coord.read(&mut self.device, 0, &mut coord).unwrap();
        let mut value = vec![0.0f32; 3 * 512 * nodes];
        self.air.value().read(&mut self.device, 0, &mut value).unwrap();
        let half = 4.0 * self.settings.cell * (1u32 << top) as f32;
        (0..512 * leaves)
            .map(|cell| {
                let node = cell / 512;
                let size = self.settings.cell * (1u32 << level[node]) as f32;
                let at = [0, 1, 2].map(|k| {
                    let index = 8 * coord[3 * node + k] as usize + (cell >> (3 * k) & 7);
                    (index as f32 + 0.5) * size - half
                });
                (at, size, [0, 1, 2].map(|k| value[512 * nodes * k + cell]))
            })
            .collect()
    }

    /// The pressure in the leaves' cells after a step of `dt`, in pascals.
    fn pressure(&mut self, dt: f32) -> Vec<f64> {
        let (leaves, nodes) = (self.air.blocks().leaves as usize, self.air.blocks().nodes as usize);
        let mut value = vec![0.0f32; 512 * leaves];
        self.air.value().read(&mut self.device, 3 * 512 * nodes, &mut value).unwrap();
        let scale = f64::from(DENSITY * self.settings.cell / dt);
        value.iter().map(|&v| scale * f64::from(v)).collect()
    }

    /// The momentum of the air, past that of its wind, and of the strands.
    fn momentum(&mut self) -> [[f64; 3]; 2] {
        let mut out = [[0.0; 3]; 2];
        let wind = self.settings.wind;
        for (_, size, u) in self.cells() {
            for k in 0..3 {
                out[0][k] += f64::from(DENSITY) * f64::from(size).powi(3) * f64::from(u[k] - wind[k]);
            }
        }
        for v in 0..self.now.len() {
            for k in 0..3 {
                out[1][k] += f64::from(self.mass[v]) * f64::from(self.velocity[v][k]);
            }
        }
        out
    }
}

const NONE: (Vec<V3>, Vec<[u32; 3]>) = (Vec::new(), Vec::new());

/// Held strands feel nothing that shows, so one of a great mass stands in: it
/// feels the same and hardly moves.
const HEAVY: f32 = 1.0e6;

/// A strand in the wind: the push a meter over the law's, across and along. It
/// slows the air that it reads, which is all that is left of an error.
fn felt(cell: f32, thick: f32, wind: f32, slant: f32) -> [f64; 2] {
    let half = 0.15;
    let way = [slant.cos(), slant.sin(), 0.0];
    let line = 1300.0 * std::f32::consts::FRAC_PI_4 * thick * thick;
    let scene = Scene {
        cell, wind: [wind, 0.0, 0.0], thick, line, half: 0.64, finest: true, ..Default::default()
    };
    let mut room = Room::new(scene, &[(mul(way, -half), mul(way, half), 60)], NONE);
    room.mass.iter_mut().for_each(|m| *m *= HEAVY);
    for _ in 0..40 {
        room.step(4.0e-3);
    }
    let middle = room.now.len() / 2;
    let a = room.push[middle].map(f64::from);
    let line = f64::from(line) * f64::from(HEAVY);
    let way = way.map(f64::from);
    let along = (0..3).map(|k| a[k] * way[k]).sum::<f64>();
    let across = ((0..3).map(|k| a[k] * a[k]).sum::<f64>() - along * along).max(0.0).sqrt();
    let wind = f64::from(wind);
    let [f_across, f_along] = law(wind * way[1].abs(), wind * way[0].abs(), f64::from(thick));
    let over = |got: f64, want: f64| if want > 1.0e-9 { line * got / want } else { 1.0 };
    [over(across, f_across), over(along.abs(), f_along)]
}

#[test]
fn a_lone_hair_feels_the_drag_law_at_any_cell_size() {
    for (thick, wind, slant, least) in [
        (HAIR, 0.3, std::f32::consts::FRAC_PI_2, 0.98),
        (HAIR, 3.0, 0.7, 0.98),
        (HAIR, 0.3, 0.0, 0.90),
        (5.0e-3, 1.0, std::f32::consts::FRAC_PI_2, 0.92),
    ] {
        for cell in [0.005, 0.01, 0.02] {
            let [across, along] = felt(cell, thick, wind, slant);
            println!("  measured {thick} m at {wind} m/s, slant {slant:.2}, cell {cell}: across {across:.4}, along {along:.4}");
            let (low, high) = (across.min(along), across.max(along));
            assert!(low > least && high < 1.02, "{low} to {high} of the law");
        }
    }
}

#[test]
fn a_falling_hair_reaches_the_speed_its_weight_and_drag_give() {
    // The law's own speed, where the drag holds the weight.
    let weight = f64::from(LINE) * 9.8;
    let (mut low, mut high) = (0.0f64, 10.0);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if law(middle, 0.0, f64::from(HAIR))[0] < weight { low = middle } else { high = middle }
    }
    for cell in [0.005, 0.01, 0.02] {
        let scene = Scene {
            cell, gravity: [0.0, -9.8, 0.0], half: 0.64, finest: true, ..Default::default()
        };
        let mut room = Room::new(scene, &[([-0.15, 0.25, 0.0], [0.15, 0.25, 0.0], 60)], NONE);
        for _ in 0..100 {
            room.step(5.0e-3);
        }
        let speed = -f64::from(room.velocity[30][1]);
        println!("  measured cell {cell}: falls at {speed:.4} m/s, the law {low:.4}");
        assert!((speed / low - 1.0).abs() < 0.03, "{speed} for {low}");
    }
}

#[test]
fn a_light_hair_takes_the_winds_speed_and_never_passes_it() {
    for line in [LINE, 1.0e-3 * LINE] {
        for dt in [0.5e-3, 2.0e-3, 5.0e-3] {
            let scene = Scene { wind: [2.0, 0.0, 0.0], line, finest: true, ..Default::default() };
            // Slanted, so its drag ties the axes together.
            let mut room = Room::new(scene, &[([-0.1, -0.1, 0.0], [0.05, 0.1, 0.05], 20)], NONE);
            let mut most = 0.0f32;
            for _ in 0..(0.1 / dt) as usize {
                room.step(dt);
                most = room.velocity.iter().map(|v| v[0]).fold(most, f32::max);
            }
            let least = room.velocity.iter().map(|v| v[0]).fold(9.0, f32::min);
            let aside = room.velocity.iter().map(|v| v[1].hypot(v[2])).fold(0.0, f32::max);
            println!("  measured {line} kg/m at {dt} s: {least} to {most} of 2 m/s, aside {aside}");
            assert!(most < 2.0 * 1.0001 && least > 2.0 * 0.6, "{least} to {most}");
            assert!(line == LINE || least > 2.0 * 0.99, "{least}");
        }
    }
}

/// Parallel strands along z, `apart` from each other, inside a ball.
fn ball(radius: f32, apart: f32) -> Vec<Strand> {
    let reach = (radius / apart) as i32 + 1;
    let mut out = Vec::new();
    for i in -reach..=reach {
        for j in -reach..=reach {
            let (x, y) = ((i as f32 + 0.5) * apart, (j as f32 + 0.5) * apart);
            let square = radius * radius - x * x - y * y;
            if square > 0.01 * radius * radius {
                let z = square.sqrt();
                out.push(([x, y, -z], [x, y, z], (2.0 * z / apart).ceil() as usize));
            }
        }
    }
    out
}

#[test]
fn a_tuft_lets_through_what_a_porous_ball_does() {
    // From a uniform wind the first step's flow has a potential, and a ball that
    // resists by C passes 3 / (3 + 2 C) of the wind evenly, as a ball of another
    // permittivity does a field.
    let (radius, apart) = (0.1, 0.005);
    for dt in [2.0e-3f32, 2.0e-2, 0.2] {
        let scene = Scene {
            wind: [1.0, 0.0, 0.0], half: 0.64, line: LINE * HEAVY, ..Default::default()
        };
        let mut room = Room::new(scene, &ball(radius, apart), NONE);
        // One strand's drag each, whatever the mass.
        room.air.hair.strands_for_test(&mut room.device, 1.0);
        room.step(dt);
        let cells = room.cells();
        let deep: Vec<_> = cells.iter().filter(|(at, ..)| len(*at) < 0.6 * radius).collect();
        assert!(deep.iter().all(|c| c.1 == 0.01), "a tuft needs the finest cells");
        let speed = deep.iter().map(|c| f64::from(c.2[0])).sum::<f64>() / deep.len() as f64;
        let spread = deep.iter().map(|c| (f64::from(c.2[0]) - speed).abs()).fold(0.0, f64::max);
        // The drag from the push itself, over the air's own mass.
        let (mut push, mut many) = (0.0, 0);
        for v in 0..room.now.len() {
            let at = room.now[v];
            if len(at) < 0.6 * radius {
                push += f64::from(room.push[v][0]) * f64::from(room.mass[v]);
                many += 1;
            }
        }
        let volume = many as f64 * f64::from(apart).powi(3);
        let c = push * f64::from(dt) / (volume * f64::from(DENSITY) * speed);
        let want = 3.0 / (3.0 + 2.0 * c);
        println!("  measured step {dt}: C {c:.3}, inside {speed:.4} (spread {spread:.4}), a porous ball {want:.4}");
        assert!((speed / want - 1.0).abs() < 0.08, "{speed} for {want}");
    }
}

#[test]
fn the_pressure_across_a_tuft_is_what_its_strands_resist() {
    // In a steady wind the pressure and the flow's own, half its density times the
    // speed squared, fall together along the ball's axis by the drag of the strands
    // passed, at the speed the air has there.
    let (radius, apart) = (0.1, 0.005);
    let scene = Scene { wind: [1.0, 0.0, 0.0], half: 0.64, line: LINE * HEAVY, ..Default::default() };
    let mut room = Room::new(scene, &ball(radius, apart), NONE);
    room.air.hair.strands_for_test(&mut room.device, 1.0);
    let dt = 5.0e-3;
    for _ in 0..120 {
        room.step(dt);
    }
    let cells = room.cells();
    let held = room.pressure(dt);
    let axis = |x: f32| {
        let near: Vec<_> = (0..cells.len())
            .filter(|&c| {
                let at = cells[c].0;
                (at[0] - x).abs() < 0.006 && at[1].abs() < 0.03 && at[2].abs() < 0.03
            })
            .collect();
        let many = near.len() as f64;
        (
            near.iter().map(|&c| held[c]).sum::<f64>() / many,
            near.iter().map(|&c| f64::from(cells[c].2[0])).sum::<f64>() / many,
        )
    };
    // The Sangani and Acrivos field where it is more than a strand alone.
    let fraction = std::f64::consts::FRAC_PI_4 * f64::from(HAIR * HAIR) / f64::from(apart * apart);
    let field = 4.0 * std::f64::consts::PI * VISCOSITY
        / (-0.5 * fraction.ln() - 0.738 + fraction - 0.887 * fraction.powi(2) + 2.038 * fraction.powi(3));
    let (mut want, step) = (0.0, 0.01);
    for k in -5..5 {
        let (_, u) = axis((k as f32 + 0.5) * step);
        let form = 0.5 * f64::from(DENSITY * HAIR) * u * 1.18;
        let one = (law(u, 0.0, f64::from(HAIR))[0] / u).max(field + form);
        want += one * u / f64::from(apart * apart) * f64::from(step);
    }
    let head = |x: f32| {
        let (p, u) = axis(x);
        p + 0.5 * f64::from(DENSITY) * u * u
    };
    let got = head(-0.05) - head(0.05);
    let inside = axis(0.005).1;
    println!("  measured pressure drop {got:.4} Pa, the strands' drag {want:.4}, speed inside {inside:.4}, behind {:.4}", axis(0.15).1);
    assert!((got / want - 1.0).abs() < 0.10, "{got} for {want}");
    assert!(inside < 0.7 && inside > 0.0, "{inside}");
}

#[test]
fn what_the_air_loses_the_hair_gets() {
    // The first step carries nothing yet, so all that moves is the exchange.
    for (line, dt) in [(LINE, 1.0e-3), (LINE, 5.0e-3), (100.0 * LINE, 5.0e-3)] {
        let scene = Scene { wind: [1.0, 0.5, 0.0], line, half: 0.64, ..Default::default() };
        let mut room = Room::new(scene, &ball(0.08, 0.008), NONE);
        room.step(dt);
        let [air, hair] = room.momentum();
        let off = (0..3).map(|k| (air[k] + hair[k]).abs()).fold(0.0, f64::max) / hair[0];
        println!("  measured {line} kg/m at {dt} s: air {:.4e}, hair {:.4e}, off by {off:.2e}", air[0], hair[0]);
        assert!(off < 0.02, "{off}");
    }
}

#[test]
fn hair_moved_through_still_air_takes_the_air_along() {
    let scene = Scene { held: true, line: 100.0 * LINE, half: 0.64, ..Default::default() };
    let mut room = Room::new(scene, &ball(0.08, 0.008), NONE);
    for _ in 0..40 {
        room.step_at(2.0e-3, [1.0, 0.0, 0.0]);
    }
    let cells = room.cells();
    let inside: Vec<f32> = cells
        .iter()
        .filter(|(at, ..)| len(add(*at, [-0.08, 0.0, 0.0])) < 0.04)
        .map(|c| c.2[0])
        .collect();
    let mean = inside.iter().sum::<f32>() / inside.len() as f32;
    let most = cells.iter().max_by(|a, b| len(a.2).total_cmp(&len(b.2))).unwrap();
    println!("  measured inside {mean}, at most {} at {:?}", len(most.2), most.0);
    assert!(mean > 0.8 && len(most.2) < 1.2, "{mean}, {most:?}");
}

/// A cube of `side`, turned so that its faces cut the cells at a slant.
fn cube(side: f32) -> (Vec<V3>, Vec<[u32; 3]>) {
    let points = (0..8)
        .map(|k| turn([0, 1, 2].map(|a| if k >> a & 1 == 1 { 0.5 * side } else { -0.5 * side })))
        .collect();
    let quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    (points, quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect())
}

fn turn(p: V3) -> V3 {
    let (s, c) = 0.4f32.sin_cos();
    let q = [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
    [q[0], c * q[1] - s * q[2], s * q[1] + c * q[2]]
}

#[test]
fn hair_behind_a_sheet_reads_and_pushes_only_its_own_side() {
    let (side, near) = (0.2, 0.0007);
    // Strands a fraction of a cell inside and outside of the faces, and into a corner.
    let wall = 0.5 * side - near;
    let out = 0.5 * side + near;
    let strands: Vec<Strand> = [
        ([wall, -wall, 0.0], [wall, wall, 0.0]), ([-wall, wall, -wall], [wall, wall, wall]),
        ([0.0, 0.0, -wall], [0.05, 0.02, wall]), ([out, -0.08, 0.02], [out, 0.08, 0.02]),
        ([-0.08, -out, 0.0], [0.08, -out, 0.0]),
    ]
    .map(|(a, b)| (turn(a), turn(b), 24))
    .to_vec();
    let scene = Scene { wind: [2.0, 0.0, 0.0], half: 0.64, ..Default::default() };
    let mut room = Room::new(scene, &strands, cube(side));
    let sheet = 8;
    room.held[..sheet].iter_mut().for_each(|h| *h = true);
    // Which side a place is on, in the cube's own turn.
    let inverse = |p: V3| {
        let (s, c) = 0.4f32.sin_cos();
        let q = [p[0], c * p[1] + s * p[2], -s * p[1] + c * p[2]];
        [c * q[0] + s * q[1], -s * q[0] + c * q[1], q[2]]
    };
    let inside = |p: V3| inverse(p).iter().all(|v| v.abs() < 0.5 * side);
    room.step(2.0e-3);
    let cells = room.cells();
    let mut wrong = 0;
    for (at, corners) in room.air.hair.reached_for_test(&mut room.device) {
        let sum: f32 = corners.iter().map(|c| c.1).sum();
        assert!((sum - 1.0).abs() < 1.0e-5, "{sum}");
        wrong += corners.iter().filter(|c| c.1 > 0.0 && inside(cells[c.0].0) != inside(at)).count();
    }
    assert_eq!(wrong, 0);
    for _ in 0..60 {
        room.step(2.0e-3);
        // Kept in place, or the strands outside leave with the wind.
        for v in sheet..room.now.len() {
            room.now[v] = add(room.now[v], mul(room.velocity[v], -room.last_dt));
            room.velocity[v] = [0.0; 3];
        }
    }
    let most = |range: std::ops::Range<usize>| room.push[range].iter().map(|p| len(*p)).fold(0.0, f32::max);
    let (within, outside) = (most(sheet..sheet + 75), most(sheet + 75..sheet + 125));
    println!("  measured push inside {within:.4} m/s^2, outside {outside:.4}");
    assert!(within < 0.01 * outside, "{within} of {outside}");
}

#[test]
fn no_mass_thickness_or_step_makes_hair_and_air_run_away() {
    for (line, thick) in [(1.0e-9, HAIR), (LINE, 1.0e-5), (1.0, HAIR), (10.0, 5.0e-3), (1.0e-3, 0.02)] {
        for dt in [0.5e-3, 5.0e-3, 0.02] {
            let scene = Scene {
                wind: [3.0, 0.0, 0.0], gravity: [0.0, -9.8, 0.0], line, thick, half: 0.64,
                ..Default::default()
            };
            let mut room = Room::new(scene, &ball(0.06, 0.01), NONE);
            let (mut fastest, mut steps) = (0.0f32, 0);
            for _ in 0..12 {
                let report = room.step(dt);
                fastest = fastest.max(report.speed);
                steps = steps.max(report.solved.iterations);
                assert!(report.solved.residual < 1.0e-3, "{:?}", report.solved);
            }
            let hair = room.velocity.iter().map(|v| len(*v)).fold(0.0, f32::max);
            println!("  measured {line} kg/m, {thick} m, {dt} s: air {fastest:.2}, hair {hair:.2}, {steps} iterations");
            assert!(fastest < 9.0 && hair < 3.1 + 9.8 * 12.0 * dt, "{fastest}, {hair}");
        }
    }
}

#[test]
fn a_tuft_gets_the_finest_cells_and_a_hair_alone_does_not() {
    let near = |strands: &[Strand], line: f32, max_cells: u32| {
        let scene = Scene { half: 1.28, max_cells, line, ..Default::default() };
        let mut room = Room::new(scene, strands, NONE);
        let report = room.step(1.0e-3);
        assert!(report.cells <= max_cells);
        let cells = room.cells();
        let size = cells.iter().filter(|c| len(c.0) < 3.0 * c.1).map(|c| c.1).fold(9.0, f32::min);
        (size, report.cells)
    };
    let (alone, few) = near(&[([-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], 40)], LINE, 1 << 28);
    let (tuft, many) = near(&ball(0.08, 0.006), LINE, 1 << 28);
    let (capped, some) = near(&ball(0.08, 0.006), LINE, 40 * 512);
    println!("  measured alone {alone} m in {few} cells, a tuft {tuft} in {many}, capped {capped} in {some}");
    assert!(alone == 0.08 && tuft == 0.01 && capped > tuft, "{alone}, {tuft}, {capped}");
}

#[test]
fn hair_goes_on_from_a_checkpoint_to_the_bit() {
    let make = || {
        let scene = Scene { wind: [1.0, 0.0, 0.0], gravity: [0.0, -9.8, 0.0], ..Default::default() };
        Room::new(scene, &ball(0.05, 0.01), NONE)
    };
    let go = |room: &mut Room| -> Vec<(Vec<V3>, Vec<V3>)> {
        (0..6).map(|_| { room.step(2.0e-3); (room.now.clone(), room.velocity.clone()) }).collect()
    };
    // One room at a time: a library backend opens once.
    let mut whole = make();
    go(&mut whole);
    let saved = whole.air.save(&mut whole.device).unwrap();
    let start = (whole.now.clone(), whole.velocity.clone(), whole.last_dt);
    let went = go(&mut whole);
    let end = whole.air.save(&mut whole.device).unwrap();
    drop(whole);
    let mut again = make();
    again.air.restore(&mut again.device, &saved).unwrap().unwrap();
    (again.now, again.velocity, again.last_dt) = start;
    assert!(go(&mut again) == went);
    assert!(again.air.save(&mut again.device).unwrap() == end);
    drop(again);
    // Another count of strands is another scene.
    let mut other = Room::new(Scene::default(), &ball(0.05, 0.02), NONE);
    assert!(other.air.restore(&mut other.device, &saved).unwrap().is_err());
}

#[test]
fn a_rods_mass_says_how_many_strands_it_stands_for() {
    // A hair, one of lighter stuff, and a 10 mm rope of hemp.
    assert!((strands_of(f64::from(LINE), 8.0e-5) - 1.0).abs() < 0.01);
    assert_eq!(strands_of(1.0e-7, 8.0e-5), 1.0);
    let rope = strands_of(0.1, 8.0e-5);
    assert!(rope > 1.5e4 && rope < 1.6e4, "{rope}");
}

/// What a head of 10,000 strands costs a step, by the part of it.
#[test]
#[ignore = "long: a measurement of time"]
fn the_time_of_ten_thousand_strands() {
    for many in [0, 10_000] {
        let strands: Vec<Strand> = (0..many)
            .map(|k| {
                let (turns, height) = (k as f32 * 2.399963, 1.0 - 1.4 * k as f32 / 10_000.0);
                let round = (1.0 - height * height).max(0.0).sqrt();
                let way = [round * turns.cos(), height, round * turns.sin()];
                (mul(way, 0.09), mul(way, 0.25), 50)
            })
            .collect();
        let scene = Scene { cell: 0.01, wind: [2.0, 0.0, 0.0], half: 1.28, ..Default::default() };
        // The same cells without hair: a sheet of no weight in it asks for them.
        let mut room = Room::new(scene, &strands, cube(0.05));
        room.held.iter_mut().take(8).for_each(|h| *h = true);
        (0..4).for_each(|_| { room.step(2.0e-3); });
        room.device.seconds = Some(Default::default());
        let start = std::time::Instant::now();
        let report = (0..8).map(|_| room.step(2.0e-3)).last().unwrap();
        println!(
            "  measured {many} strands, {} cells, {} iterations: {:.2} ms a step",
            report.cells, report.solved.iterations, start.elapsed().as_secs_f64() / 8.0 * 1000.0
        );
        for (region, seconds) in room.device.seconds.take().unwrap() {
            println!("  measured   {region}: {:.3} ms", seconds / 8.0 * 1000.0);
        }
    }
}

/// The part of a hair inside a solid, its root, is in no air, however fast it goes.
#[test]
fn hair_in_a_solid_feels_nothing_there() {
    let strands = [([-0.06, 0.0, 0.0], [0.04, 0.02, 0.0], 20), ([-0.05, 0.16, 0.0], [0.05, 0.16, 0.0], 20)];
    let scene = Scene {
        wind: [2.0, 0.0, 0.0], half: 0.64, held: false, solid: true, ..Default::default()
    };
    let mut room = Room::new(scene, &strands, cube(0.2));
    room.held[..8].iter_mut().for_each(|h| *h = true);
    for k in 0..12 {
        room.velocity[8..29].fill([0.0, 1.0e-3 * k as f32, 3.0]);
        room.now[8..29].copy_from_slice(&(0..21).map(|v| add(mul([0.1, 0.02, 0.0], v as f32 / 20.0), [-0.06, 0.0, 0.0])).collect::<Vec<_>>());
        room.step(1.0e-3);
        let most = |range: std::ops::Range<usize>| room.push[range].iter().map(|p| len(*p)).fold(0.0, f32::max);
        assert!(most(8..29) == 0.0, "{}", most(8..29));
        assert!(most(29..50) > 0.0);
    }
}

/// With the push off the strands slow the air as held ones do and feel nothing.
#[test]
fn strands_that_take_no_push_still_slow_the_air() {
    let strands: Vec<Strand> = (0..64)
        .map(|k| ([0.0, 0.01 * (k % 8) as f32, 0.01 * (k / 8) as f32], 4))
        .map(|(a, n)| (a, add(a, [0.04, 0.0, 0.0]), n))
        .collect();
    let run = |pushes: bool, held: bool| {
        let scene = Scene {
            wind: [2.0, 0.0, 0.0], line: 100.0 * LINE, pushes, held, ..Default::default()
        };
        let mut room = Room::new(scene, &strands, (vec![], vec![]));
        for _ in 0..5 {
            room.step(2.0e-3);
        }
        (room.push.clone(), room.cells())
    };
    let (push, air) = run(false, false);
    assert!(push.iter().all(|p| *p == [0.0; 3]));
    let (_, still) = run(true, true);
    assert_eq!(air, still);
    assert!(air.iter().any(|(_, _, u)| u[0] < 1.9));
}

/// Fur on a plate, with the wind along it, leaves the air about the same speed however
/// the plate lies to the grid, though a sloped one is steps there.
#[test]
fn fur_on_a_sloped_plate_drags_as_on_a_straight_one() {
    let run = |angle: f32, line: f32| {
        let (s, c) = angle.sin_cos();
        let turn = |p: V3| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
        let (n, half) = (12u32, 0.12f32);
        let points: Vec<V3> = (0..(n + 1) * (n + 1))
            .map(|k| {
                let at = |i: u32| 2.0 * half * i as f32 / n as f32 - half;
                turn([at(k % (n + 1)), 0.0033, at(k / (n + 1))])
            })
            .collect();
        let triangles = (0..n * n)
            .flat_map(|q| {
                let a = q / n * (n + 1) + q % n;
                [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
            })
            .collect();
        let strands: Vec<Strand> = (0..400)
            .map(|k| {
                let at = |i: i32| 0.0098 * (i as f32 - 9.5);
                let root = [at(k % 20), 0.004, at(k / 20)];
                (turn(root), turn(add(root, [0.0, 0.04, 0.0])), 6)
            })
            .collect();
        let scene = Scene {
            wind: turn([2.0, 0.0, 0.0]), half: 0.64, line, held: true, finest: true,
            ..Default::default()
        };
        let sheet = points.len();
        let mut room = Room::new(scene, &strands, (points, triangles));
        for _ in 0..60 {
            room.step(2.0e-3);
        }
        // Held strands take no push, so the drag is by the speed left in the fur.
        let wind = turn([1.0, 0.0, 0.0]);
        let up = turn([0.0, 1.0, 0.0]);
        let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let inside: Vec<[f32; 2]> = room
            .cells()
            .into_iter()
            .filter(|(at, _, _)| {
                let (x, y) = (dot(*at, wind), dot(*at, up));
                x.abs() < 0.08 && at[2].abs() < 0.08 && y > 0.01 && y < 0.04
            })
            .map(|(_, _, u)| [dot(u, wind), dot(u, up)])
            .collect();
        assert!(sheet > 0 && inside.len() > 200);
        [0, 1].map(|k| inside.iter().map(|u| u[k]).sum::<f32>() / inside.len() as f32)
    };
    for line in [LINE, 20.0 * LINE] {
        let straight = run(0.0, line);
        for angle in [0.2, 0.4636, std::f32::consts::FRAC_PI_4] {
            let sloped = run(angle, line);
            println!(
                "  measured fur of {} hairs at slope {angle}: {:.3} m/s along, {:.3} off the plate; straight {:.3}, {:.3}",
                line / LINE, sloped[0], sloped[1], straight[0], straight[1]
            );
            assert!((sloped[0] - straight[0]).abs() < 0.1, "{sloped:?} {straight:?}");
            assert!((sloped[1] - straight[1]).abs() < 0.1, "{sloped:?} {straight:?}");
        }
    }
}

/// Hair around a box of loose panels, whose inside no mesh closes, feels what it feels
/// around a closed one. The panels' cells follow another rule and have a table of faces
/// of their own, which must hold the hair's part too.
#[test]
fn hair_by_a_box_of_loose_panels_feels_the_same() {
    let run = |loose: bool| {
        let (mut points, mut triangles) = cube(0.1);
        if loose {
            points = triangles.iter().flatten().map(|&v| points[v as usize]).collect();
            triangles = (0..12).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
        }
        let sheet = points.len();
        let strands: Vec<Strand> = (0..225)
            .map(|k| {
                let at = |i: i32| 0.012 * (i as f32 - 7.0);
                ([at(k % 15), -0.12, at(k / 15)], [at(k % 15), 0.12, at(k / 15)], 24)
            })
            .collect();
        let scene = Scene {
            wind: [2.0, 0.0, 0.0], half: 0.64, line: 20.0 * LINE, finest: true, ..Default::default()
        };
        let mut room = Room::new(scene, &strands, (points, triangles));
        let start = room.now.clone();
        let mut iterations = 0;
        for _ in 0..20 {
            iterations = iterations.max(room.step(2.0e-3).solved.iterations);
            room.now[sheet..].copy_from_slice(&start[sheet..]);
            room.velocity.fill([0.0; 3]);
        }
        (room.air.surface.tight, iterations, room.push[sheet..].to_vec())
    };
    let ((closed, few, one), (tight, many, other)) = (run(false), run(true));
    assert!(!closed && tight);
    let size = |v: &[V3]| v.iter().map(|p| f64::from(len(*p)).powi(2)).sum::<f64>().sqrt();
    let apart: Vec<V3> = one.iter().zip(&other).map(|(a, b)| add(*a, mul(*b, -1.0))).collect();
    let part = size(&apart) / size(&one);
    println!("  measured by loose panels: push off by {part:.2e}, {many} iterations, closed {few}");
    assert!(part < 0.02 && many <= few + 2, "{part}, {many} and {few}");
}

/// A loose sheet across the wind with hair on it, right behind it or before it: the
/// first step moves the air's momentum to the two and keeps the sum as well as with no
/// hair. The half cells beside the sheet go with it, and the hair in them weighs on it.
#[test]
fn a_sheet_and_the_hair_on_it_get_what_the_air_loses() {
    let run = |angle: f32, line: Option<f32>, side: f32, dt: f32| {
        let (s, c) = angle.sin_cos();
        let turn = |p: V3| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
        let (n, half) = (12u32, 0.08f32);
        let points: Vec<V3> = (0..(n + 1) * (n + 1))
            .map(|k| {
                let at = |i: u32| 2.0 * half * i as f32 / n as f32 - half;
                turn([0.0033, at(k % (n + 1)), at(k / (n + 1))])
            })
            .collect();
        let triangles = (0..n * n)
            .flat_map(|q| {
                let a = q / n * (n + 1) + q % n;
                [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
            })
            .collect();
        let strands: Vec<Strand> = (0..if line.is_some() { 225 } else { 0 })
            .map(|k| {
                let at = |i: i32| 0.0098 * (i as f32 - 7.0);
                let root = [0.0033 + 0.001 * side, at(k % 15), at(k / 15)];
                (turn(root), turn(add(root, [0.05 * side, 0.0, 0.0])), 8)
            })
            .collect();
        let sheet = points.len();
        let mut scene = Scene { wind: [2.0, 0.0, 0.0], half: 0.64, finest: true, ..Default::default() };
        if let Some(line) = line {
            scene.line = line;
        }
        let mut room = Room::new(scene, &strands, (points, triangles));
        room.held.fill(false);
        room.mass[..sheet].fill(0.2 * 4.0 * half * half / sheet as f32);
        room.step(dt);
        let [air, all] = room.momentum();
        let of = |r: std::ops::Range<usize>| {
            r.map(|v| f64::from(room.mass[v]) * f64::from(room.velocity[v][0])).sum::<f64>()
        };
        let parts = [of(0..sheet), of(sheet..room.mass.len())];
        let off = [0, 1, 2].map(|k| air[k] + all[k]);
        (off.iter().map(|v| v * v).sum::<f64>().sqrt() / all[0].abs(), parts)
    };
    for angle in [0.0, 0.4636] {
        for dt in [1.0e-3, 5.0e-3] {
            let (bare, [alone, _]) = run(angle, None, 1.0, dt);
            for hairs in [20.0, 200.0] {
                for side in [1.0, -1.0] {
                    let (off, [cloth, hair]) = run(angle, Some(hairs * LINE), side, dt);
                    println!(
                        "  measured sheet at {angle}, {dt} s, {hairs} hairs on side {side}: off by {off:.2e} of it, bare {bare:.2e}; \
                         sheet {cloth:.3e}, hair {hair:.3e}, sheet alone {alone:.3e}"
                    );
                    assert!(off < bare + 2.0e-4, "{off} and {bare}");
                }
            }
        }
    }
}
