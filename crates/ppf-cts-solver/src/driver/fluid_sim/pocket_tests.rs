// File: fluid_sim/pocket_tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Sealed pockets of air against the gas law: pressed, held, released, moved,
//! parted and joined.

use ppf_cts_compute::{AllocLabel, Buffer};

use super::air::{Air, Coupling, Report, Settings};
use super::blocks::Blocks;
use super::meter::Meter;
use super::pressure::{Medium, Pressure};
use super::surface::{Frame, Surface};
use super::tests::length;
use super::walls::Mesh;
use super::CELLS;
use crate::data::{FixPair, VertexProp};

pub(super) const CELL: f32 = 0.02;
pub(super) const DENSITY: f32 = 1.2;
/// density c^2, in pascals.
const BULK: f64 = 1.2 * 347.0 * 347.0;

pub(super) type Points = Vec<[f32; 3]>;
pub(super) type Faces = Vec<[u32; 3]>;

/// What the gas law gives for air that had `from` and now has `to`.
pub(super) fn law(from: f64, to: f64) -> f64 {
    BULK / 1.4 * ((from / to).powf(1.4) - 1.0)
}

/// A closed ball of radius one, an octahedron split `depth` times.
pub(super) fn ball(depth: u32) -> (Points, Faces) {
    let mut points: Points = vec![
        [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.], [0., 0., -1.],
    ];
    let mut faces: Faces = vec![
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ];
    for _ in 0..depth {
        let mut middle = std::collections::HashMap::new();
        let mut split = |a: u32, b: u32| {
            *middle.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (p, q) = (points[a as usize], points[b as usize]);
                let sum = [0, 1, 2].map(|k| p[k] + q[k]);
                let len = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
                points.push(sum.map(|v| v / len));
                points.len() as u32 - 1
            })
        };
        faces = faces
            .iter()
            .flat_map(|&[a, b, c]| {
                let (d, e, f) = (split(a, b), split(b, c), split(c, a));
                [[a, d, f], [d, b, e], [f, e, c], [d, e, f]]
            })
            .collect();
    }
    (points, faces)
}

pub(super) fn volume(points: &[[f32; 3]], faces: &[[u32; 3]]) -> f64 {
    faces
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| points[v as usize].map(f64::from));
            (a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0
        })
        .sum()
}

/// A mesh in the air, held on the positions a test gives or free with a mass.
pub(super) struct Rig {
    pub(super) device: Meter,
    pub(super) air: Air,
    pub(super) now: Points,
    pub(super) velocity: Points,
    pub(super) mass: Vec<f32>,
    held: bool,
    buffers: [Buffer<f32>; 3],
    prop: Buffer<VertexProp>,
    fix: Buffer<FixPair>,
    /// The domain's middle.
    pub(super) middle: [f32; 3],
    pub(super) dt: f32,
    pub(super) gravity: [f32; 3],
}

impl Rig {
    /// `weight` is the sheet's mass a square meter, or `None` for a held one.
    pub(super) fn new(
        points: &[[f32; 3]], faces: &[[u32; 3]], weight: Option<f32>, dt: f32,
    ) -> Rig {
        Rig::in_wind(points, faces, weight, dt, [0.0; 3])
    }

    pub(super) fn in_wind(
        points: &[[f32; 3]], faces: &[[u32; 3]], weight: Option<f32>, dt: f32, wind: [f32; 3],
    ) -> Rig {
        let mut device = Meter::new();
        let count = points.len();
        let mut mass = vec![1.0f32; count];
        if let Some(weight) = weight {
            mass.fill(0.0);
            for t in faces {
                let [a, b, c] = t.map(|v| points[v as usize]);
                let (p, q) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
                let n = [0, 1, 2].map(|k| {
                    p[(k + 1) % 3] * q[(k + 2) % 3] - p[(k + 2) % 3] * q[(k + 1) % 3]
                });
                let area = 0.5 * n.iter().map(|v| v * v).sum::<f32>().sqrt();
                for &v in t {
                    mass[v as usize] += weight * area / 3.0;
                }
            }
        }
        let label = AllocLabel("test");
        let mut buffers: [Buffer<f32>; 3] = Default::default();
        for buffer in &mut buffers {
            buffer.size(&mut device, 3 * count, label).unwrap();
        }
        let prop: Vec<VertexProp> = (0..count)
            .map(|v| VertexProp {
                mass: mass[v],
                fix_index: if weight.is_none() { v as u32 + 1 } else { 0 },
                ..Default::default()
            })
            .collect();
        let (mut props, mut fix) = (Buffer::default(), Buffer::default());
        props.size(&mut device, count, label).unwrap();
        props.write(&mut device, 0, &prop).unwrap();
        fix.size(&mut device, count, label).unwrap();
        let settings = Settings {
            cell: CELL, max_cells: 4_000_000, density: DENSITY, wind,
            ..Settings::default()
        };
        let low = [0, 1, 2].map(|k| points.iter().map(|p| p[k]).fold(f32::MAX, f32::min));
        let high = [0, 1, 2].map(|k| points.iter().map(|p| p[k]).fold(f32::MIN, f32::max));
        let mut air = Air::default();
        air.install(&mut device, settings, faces, points, Mesh::default(), (low, high)).unwrap();
        Rig {
            device, air, now: points.to_vec(), velocity: vec![[0.0; 3]; count], mass,
            held: weight.is_none(), buffers, prop: props, fix,
            middle: [0, 1, 2].map(|k| 0.5 * (low[k] + high[k])), dt,
            gravity: [0.0; 3],
        }
    }

    /// One step of the air toward `next`, which a free sheet does not know of. The
    /// air's push comes back as accelerations.
    pub(super) fn air(&mut self, next: &[[f32; 3]]) -> (Report, Points) {
        self.try_air(next).unwrap()
    }

    pub(super) fn try_air(&mut self, next: &[[f32; 3]]) -> Result<(Report, Points), String> {
        let (dt, count) = (self.dt, self.now.len());
        let before: Points = (0..count)
            .map(|v| [0, 1, 2].map(|k| self.now[v][k] - dt * self.velocity[v][k]))
            .collect();
        let device = &mut self.device;
        self.buffers[0].write(device, 0, self.now.as_flattened()).unwrap();
        self.buffers[1].write(device, 0, before.as_flattened()).unwrap();
        self.buffers[2].write(device, 0, &vec![0.0; 3 * count]).unwrap();
        let fix: Vec<FixPair> = next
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
                time: 0.0,
                until: 0.0,
            current: self.buffers[0].handle(), previous: self.buffers[1].handle(),
            prop: self.prop.handle(), fix: self.fix.handle(),
            acceleration: self.buffers[2].handle(), previous_dt: dt, dt, gravity: self.gravity,
        };
        // Safety: every handle is one of this rig's own buffers.
        let report = unsafe { self.air.step(device, coupling) }.unwrap()?;
        let mut push = vec![0.0f32; 3 * count];
        self.buffers[2].read(device, 0, &mut push).unwrap();
        Ok((report, push.chunks_exact(3).map(|a| [a[0], a[1], a[2]]).collect()))
    }

    /// Give a free mesh these masses.
    pub(super) fn weigh(&mut self, mass: Vec<f32>) {
        let prop: Vec<VertexProp> =
            mass.iter().map(|&mass| VertexProp { mass, ..Default::default() }).collect();
        self.prop.write(&mut self.device, 0, &prop).unwrap();
        self.mass = mass;
    }

    /// One step of a held sheet to `next`.
    pub(super) fn hold(&mut self, next: &[[f32; 3]]) -> Report {
        assert!(self.held);
        let (report, _) = self.air(next);
        for v in 0..self.now.len() {
            self.velocity[v] = [0, 1, 2].map(|k| (next[v][k] - self.now[v][k]) / self.dt);
        }
        self.now = next.to_vec();
        report
    }

    /// Each pocket's pressure in pascals, in the order of their numbers.
    pub(super) fn pressures(&self) -> Vec<f64> {
        self.air.pockets().iter().map(|p| self.air.pocket_pressure(p)).collect()
    }

    fn amount(&self) -> f64 {
        self.air.pockets().iter().map(|p| p.amount).sum()
    }

    /// The grid's pressure in the finest cell at `at`, in pascals.
    pub(super) fn field(&mut self, at: [f32; 3]) -> f64 {
        let blocks = self.air.blocks();
        let (leaves, nodes) = (blocks.leaves as usize, blocks.nodes as usize);
        let half = 4.0 * CELL * (1u32 << blocks.top) as f32;
        let (mut level, mut coord) = (vec![0u32; leaves], vec![0u32; 3 * leaves]);
        blocks.level.read(&mut self.device, 0, &mut level).unwrap();
        blocks.coord.read(&mut self.device, 0, &mut coord).unwrap();
        let middle = self.middle;
        for node in 0..leaves {
            let size = CELL * (1u32 << level[node]) as f32;
            let place = [0, 1, 2]
                .map(|k| (at[k] - middle[k] + half) / size - 8.0 * coord[3 * node + k] as f32);
            if place.iter().all(|p| (0.0..8.0).contains(p)) {
                let local = place[0] as usize + 8 * place[1] as usize + 64 * place[2] as usize;
                let cells = CELLS as usize;
                let x = self
                    .air
                    .value()
                    .read_one(&mut self.device, cells * nodes * 3 + cells * node + local)
                    .unwrap();
                return f64::from(x * DENSITY * CELL / self.dt);
            }
        }
        panic!("{at:?} is outside the grid");
    }
}

pub(super) fn scaled(points: &[[f32; 3]], by: [f32; 3], to: [f32; 3]) -> Points {
    points.iter().map(|p| [0, 1, 2].map(|k| by[k] * p[k] + to[k])).collect()
}

/// A ball held on a path is pressed flat by a tenth, held for 500 steps and let go.
#[test]
fn a_pressed_ball_keeps_its_pressure() {
    let (points, faces) = ball(3);
    let (radius, place) = (5.3 * CELL, [0.0031, -0.0022, 0.0013]);
    let pose = |height: f32| scaled(&points, [radius, radius * height, radius], place);
    let mut rig = Rig::new(&pose(1.0), &faces, None, 0.005);
    let whole = volume(&pose(1.0), &faces);
    let mut most = 0;
    for step in 0..=20 {
        most = most.max(rig.hold(&pose(1.0 - 0.005 * step as f32)).solved.iterations);
        let (now, wanted) = (rig.pressures(), law(whole, volume(&pose(1.0 - 0.005 * step.max(1) as f32 + 0.005), &faces)));
        assert_eq!(now.len(), 1);
        assert!((now[0] - wanted).abs() < 2.0, "step {step}: {} Pa of {wanted}", now[0]);
    }
    let wanted = law(whole, volume(&pose(0.9), &faces));
    let (mut low, mut high) = (f64::MAX, f64::MIN);
    for step in 0..500 {
        rig.hold(&pose(0.9));
        if step > 0 && step % 50 == 0 {
            let field = rig.field(place);
            (low, high) = (low.min(field), high.max(field));
        }
    }
    let held = rig.pressures()[0];
    println!("  measured hold: {held:.2} Pa of {wanted:.2}, the grid from {low:.2} to {high:.2}, \
              at most {most} iterations");
    assert!((held - wanted).abs() < 2.0);
    assert!((low - wanted).abs() < 5.0 && (high - wanted).abs() < 5.0);
    for step in 0..=20 {
        rig.hold(&pose(0.9 + 0.005 * step as f32));
    }
    rig.hold(&pose(1.0));
    let (left, field) = (rig.pressures()[0], rig.field(place));
    println!("  measured release: {left:.4} Pa, the grid {field:.4}");
    assert!(left.abs() < 2.0 && field.abs() < 5.0);
}

/// The same ball with an opening of three cells at its side does not hold.
#[test]
fn a_ball_with_a_hole_does_not_hold() {
    let (points, faces) = ball(3);
    let radius = 5.3 * CELL;
    let open: Faces = faces
        .iter()
        .copied()
        .filter(|t| t.iter().any(|&v| points[v as usize][0] < 0.95))
        .collect();
    assert!(open.len() < faces.len());
    let pose = |height: f32| scaled(&points, [radius, radius * height, radius], [0.0031; 3]);
    let mut rig = Rig::new(&pose(1.0), &open, None, 0.005);
    for step in 0..=20 {
        rig.hold(&pose(1.0 - 0.005 * step as f32));
        assert!(rig.pressures().is_empty(), "an open ball counts as a pocket");
    }
    for _ in 0..40 {
        rig.hold(&pose(0.9));
    }
    let field = rig.field([0.0031; 3]);
    println!("  measured in the open ball: {field:.4} Pa");
    assert!(field.abs() < 1.0);
}

/// Moving a ball, at rest inside or pressed first, makes no pressure in it.
#[test]
fn a_moving_ball_makes_no_false_pressure() {
    let (points, faces) = ball(3);
    let radius = 5.3 * CELL;
    for (press, pace) in [(1.0f32, 0.37f32), (0.95, 0.37), (0.95, 1.7)] {
        let mut rig = Rig::new(&scaled(&points, [radius; 3], [0.0; 3]), &faces, None, 0.005);
        let whole = volume(&scaled(&points, [radius; 3], [0.0; 3]), &faces);
        for step in 0..=5 {
            let by = 1.0 - 0.2 * step as f32 * (1.0 - press);
            rig.hold(&scaled(&points, [radius, radius * by, radius], [0.0; 3]));
        }
        let (mut worst, mut grid) = (0.0f64, 0.0f64);
        let wanted = law(whole, volume(&rig.now, &faces));
        let steps = (8.0 / pace) as usize;
        for step in 1..=steps {
            let to = [pace * CELL * step as f32, 0.4 * pace * CELL * step as f32, 0.0];
            rig.hold(&scaled(&points, [radius, radius * press, radius], to));
            worst = worst.max((rig.pressures()[0] - wanted).abs());
            grid = grid.max((rig.field(to) - wanted).abs());
        }
        println!("  measured moving at {pace} cells a step: {wanted:.1} Pa, off by {worst:.3}, \
                  the grid at the middle by {grid:.3}");
        assert!(worst < 1.0, "{worst} Pa of false pressure");
    }
}

/// Two boxes with one wall between them, welded: `n` squares a side, the wall at
/// zero and the ends at -1 and 1 along x.
fn two_rooms(n: usize) -> (Points, Faces) {
    let mut points = Points::new();
    let mut faces = Faces::new();
    let mut number = std::collections::HashMap::new();
    let mut quad = |corners: [[i32; 3]; 4]| {
        let id = corners.map(|c| {
            *number.entry(c).or_insert_with(|| {
                let at = c.map(|v| v as f32 / n as f32);
                points.push([2.0 * at[0] - 1.0, at[1] - 0.5, at[2] - 0.5]);
                points.len() as u32 - 1
            })
        });
        faces.push([id[0], id[1], id[2]]);
        faces.push([id[0], id[2], id[3]]);
    };
    let size = n as i32;
    let n2 = size / 2;
    for i in 0..size {
        for j in 0..size {
            for x in [0, n2, size] {
                quad([[x, i, j], [x, i + 1, j], [x, i + 1, j + 1], [x, i, j + 1]]);
            }
            for s in [0, size] {
                quad([[i, s, j], [i + 1, s, j], [i + 1, s, j + 1], [i, s, j + 1]]);
                quad([[i, j, s], [i + 1, j, s], [i + 1, j + 1, s], [i, j + 1, s]]);
            }
        }
    }
    (points, faces)
}

/// Pressing one of two rooms raises its pressure alone, and it stays while the
/// other's stays at zero. Then the wall moves over and trades volume.
#[test]
fn a_wall_keeps_two_pressures_apart() {
    let (points, faces) = two_rooms(8);
    let size = [0.12, 0.13, 0.13];
    // The end at -1 pushed in, and the wall's place.
    let pose = |end: f32, wall: f32| -> Points {
        points
            .iter()
            .map(|p| {
                let x = if p[0] < 0.0 { wall + p[0] * (wall - end) } else { wall + p[0] * (1.0 - wall) };
                [size[0] * x + 0.0013, size[1] * p[1] + 0.0021, size[2] * p[2] - 0.0017]
            })
            .collect()
    };
    let mut rig = Rig::new(&pose(-1.0, 0.0), &faces, None, 0.005);
    let sorted = |rig: &Rig| {
        let mut list = rig.pressures();
        list.sort_by(f64::total_cmp);
        list
    };
    for step in 0..=10 {
        rig.hold(&pose(-1.0 + 0.005 * step as f32, 0.0));
    }
    for _ in 0..100 {
        rig.hold(&pose(-0.95, 0.0));
    }
    let now = sorted(&rig);
    println!("  measured rooms: {now:?} Pa, theory 0 and {:.2}; closed {:?}", law(1.0, 0.95),
             rig.air.pockets().iter().map(|p| p.held.is_some()).collect::<Vec<_>>());
    assert_eq!(now.len(), 2);
    assert!(now[0].abs() < 2.0 && (now[1] - law(1.0, 0.95)).abs() < 5.0);
    for step in 0..=10 {
        rig.hold(&pose(-0.95, 0.01 * step as f32));
    }
    rig.hold(&pose(-0.95, 0.1));
    let now = sorted(&rig);
    let wanted = [law(1.0, 1.05), law(1.0, 0.9)];
    println!("  measured rooms after the wall moved: {now:?} Pa, theory {wanted:?}");
    assert!((now[0] - wanted[0]).abs() < 5.0 && (now[1] - wanted[1]).abs() < 5.0);
}

/// A long balloon pinched shut in its middle becomes two pockets and one again.
/// The halves have one pressure, as a fold is no seal, and it is the whole mesh's:
/// pressing one half raises both to what the gas law says for all of the volume.
#[test]
fn parting_and_joining_keep_the_air() {
    let (points, faces) = ball(4);
    let radius = 4.6 * CELL;
    let pose = |pinch: f32, press: f32| -> Points {
        points
            .iter()
            .map(|p| {
                let x = p[0];
                let around = (1.0 - x * x).max(0.0).sqrt();
                // A capsule three times as long as wide, and a waist in its middle.
                let waist = 1.0 - pinch * (-(x / 0.25).powi(2)).exp();
                let by = if around > 0.0 { waist * around.sqrt() / around } else { 0.0 };
                let x = if x > 0.0 { x * press } else { x };
                [3.0 * radius * x + 0.0011, radius * by * p[1] - 0.0017, radius * by * p[2] + 0.0007]
            })
            .collect()
    };
    let mut rig = Rig::new(&pose(0.0, 1.0), &faces, None, 0.005);
    rig.hold(&pose(0.0, 1.0));
    let amount = rig.amount();
    let mut counts = Vec::new();
    let mut run = |rig: &mut Rig, from: (f32, f32), to: (f32, f32), steps: usize| {
        let mut worst = 0.0f64;
        for step in 1..=steps {
            let s = step as f32 / steps as f32;
            rig.hold(&pose(from.0 + s * (to.0 - from.0), from.1 + s * (to.1 - from.1)));
            worst = worst.max((rig.amount() / amount - 1.0).abs());
            counts.push(rig.air.pockets().len());
        }
        rig.hold(&pose(to.0, to.1));
        worst
    };
    let mut worst = run(&mut rig, (0.0, 1.0), (0.97, 1.0), 40);
    let parted = rig.pressures();
    println!("  measured parted: {parted:?} Pa in {:?}", rig.air.pockets());
    assert_eq!(parted.len(), 2);
    assert!((parted[0] / parted[1] - 1.0).abs() < 0.1, "both halves rose alike: {parted:?}");
    worst = worst.max(run(&mut rig, (0.97, 1.0), (0.97, 0.95), 10));
    let pressed = rig.pressures();
    println!("  measured one half pressed: {pressed:?} Pa");
    let whole = volume(&pose(0.0, 1.0), &faces);
    for (now, at) in [(&parted, (0.97, 1.0)), (&pressed, (0.97, 0.95))] {
        let wanted = law(whole, volume(&pose(at.0, at.1), &faces));
        assert!(now.iter().all(|p| (p / wanted - 1.0).abs() < 1.0e-3), "{now:?} of {wanted}");
    }
    worst = worst.max(run(&mut rig, (0.97, 0.95), (0.0, 0.95), 40));
    let joined = rig.pressures();
    let wanted = law(volume(&pose(0.0, 1.0), &faces), volume(&pose(0.0, 0.95), &faces));
    println!("  measured joined: {joined:?} Pa of {wanted:.2}, the air's sum off by {worst:.2e}; \
              pockets {counts:?}");
    assert_eq!(joined.len(), 1);
    assert!(worst < 1.0e-9, "{worst} of the air came or went");
    assert!((joined[0] - wanted).abs() < 5.0);
}

/// Two half shells of a unit ball that overlap, with a slit of a tenth of a cell
/// between them. The upper one's vertices come first; their number is last.
fn half_shells(radius: f32) -> (Points, Faces, usize) {
    let (points, faces) = ball(3);
    // The halves: each its own vertices, the lower a tenth of a cell wider.
    let (mut verts, mut tris) = (Points::new(), Faces::new());
    for upper in [true, false] {
        let mut number = std::collections::HashMap::new();
        for t in &faces {
            let height = t.iter().map(|&v| points[v as usize][1]).sum::<f32>() / 3.0;
            if (height > -0.15) != upper && (height < 0.15) == upper {
                continue;
            }
            if upper && height <= -0.15 || !upper && height >= 0.15 {
                continue;
            }
            tris.push(t.map(|v| {
                *number.entry(v).or_insert_with(|| {
                    let by = if upper { 1.0 } else { 1.0 + 0.1 * CELL / radius };
                    verts.push(points[v as usize].map(|x| by * x));
                    verts.len() as u32 - 1
                })
            }));
        }
    }
    let first = tris.iter().filter(|t| {
        t.iter().map(|&v| verts[v as usize][1]).sum::<f32>() > 0.0
    });
    let upper = first.flatten().max().map_or(0, |&v| v as usize + 1);
    (verts, tris, upper)
}

/// The pocket that two half shells close by touching holds no pressure from step to
/// step: pressed it resists, and standing still, turned and carried over many cells
/// it is at the outside's pressure.
#[test]
fn sheets_that_touch_hold_no_pressure() {
    let radius = 5.3 * CELL;
    let (verts, tris, _) = half_shells(radius);
    let pose = |height: f32, turn: f32, to: f32| -> Points {
        let (sin, cos) = turn.sin_cos();
        verts
            .iter()
            .map(|p| {
                let q = [radius * p[0], radius * height * p[1], radius * p[2]];
                [cos * q[0] - sin * q[1] + to, sin * q[0] + cos * q[1] - 0.3 * to, q[2] + 0.001]
            })
            .collect()
    };
    let mut rig = Rig::new(&pose(1.0, 0.0, 0.0), &tris, None, 0.005);
    let none_held = |rig: &Rig| {
        let list = rig.air.pockets();
        assert!(list.iter().any(|p| p.cells > 500.0), "the pocket opened: {list:?}");
        assert!(list.iter().all(|p| p.held.is_none() && p.strain == 0.0), "{list:?}");
    };
    for step in 0..=10 {
        assert_eq!(rig.hold(&pose(1.0 - 0.005 * step as f32, 0.0, 0.0)).pocket_pressure, 0.0);
        none_held(&rig);
    }
    let pressed = rig.field([0.0; 3]);
    rig.hold(&pose(0.95, 0.0, 0.0));
    rig.hold(&pose(0.95, 0.0, 0.0));
    let still = rig.field([0.0; 3]);
    println!("  measured touching: {pressed:.1} Pa while pressed by a half percent a step, \
              {still:.3} Pa a step after");
    assert!(pressed > 0.5 * law(1.0, 0.995) && still.abs() < 1.0);
    let mut most = 0.0f64;
    for step in 1..=100 {
        let s = step as f32 / 100.0;
        rig.hold(&pose(0.95, 1.5 * s, 12.0 * CELL * s));
        none_held(&rig);
        let to = 12.0 * CELL * s;
        most = most.max(rig.field([to, -0.3 * to, 0.0]).abs());
    }
    println!("  measured touching while turned and moved: at most {most:.1} Pa");
}

/// Two light half shells thrown at each other are stopped by the air between them and
/// do not bounce: the pocket gives nothing back, and does not chatter.
#[test]
fn a_touching_pocket_stops_sheets_without_a_rebound() {
    let radius = 5.3 * CELL;
    let (verts, tris, upper) = half_shells(radius);
    let pose = scaled(&verts, [radius; 3], [0.0013, 0.0007, -0.0009]);
    let mut rig = Rig::new(&pose, &tris, Some(0.06), 0.0007);
    for (v, velocity) in rig.velocity.iter_mut().enumerate() {
        velocity[1] = if v < upper { -0.5 } else { 0.5 };
    }
    let mut closing = Vec::new();
    for _ in 0..60 {
        let idle = rig.now.clone();
        let (_, push) = rig.air(&idle);
        for v in 0..rig.now.len() {
            for k in 0..3 {
                rig.velocity[v][k] += rig.dt * push[v][k];
                rig.now[v][k] += rig.dt * rig.velocity[v][k];
            }
        }
        // How fast the shells close the volume between them: their speed inward. A
        // loose vertex keeps its speed along the shell, which closes nothing.
        let (mut sum, mut mass) = (0.0f32, 0.0f32);
        for v in 0..rig.now.len() {
            let inward: f32 = (0..3).map(|k| -verts[v][k] * rig.velocity[v][k]).sum();
            sum += rig.mass[v] * inward;
            mass += rig.mass[v];
        }
        closing.push(sum / mass);
        assert!(rig.air.pockets().iter().any(|p| p.cells > 100.0 && p.held.is_none()));
    }
    let back = closing.iter().copied().fold(f32::MAX, f32::min);
    let turns = closing.windows(2).filter(|w| w[0] * w[1] < 0.0).count();
    println!("  measured thrown shells: closing at {:.4}, {:.4}, {:.4}, {:.4} and at the end {:.4} \
              m/s of 0.25; {back:.4} at the least, {turns} turns",
             closing[0], closing[1], closing[4], closing[19], closing[59]);
    assert!(closing[59].abs() < 0.025 && back > -0.0125);
}

/// Papers one on another with bumps of air that run between them. The volume of each
/// bump stays, and so no pocket has any pressure to keep: not when they part, join
/// and shrink to a cell.
#[test]
fn a_stack_of_papers_holds_no_pressure() {
    const SHEETS: usize = 6;
    const SIDE: usize = 24;
    let row = SIDE as u32 + 1;
    let mut faces = Faces::new();
    for s in 0..SHEETS as u32 {
        for at in 0..(SIDE * SIDE) as u32 {
            let v = s * row * row + at / SIDE as u32 * row + at % SIDE as u32;
            faces.extend([[v, v + row, v + 1], [v + 1, v + row, v + row + 1]]);
        }
    }
    let pose = |time: f32| -> Points {
        let mut out = Points::new();
        for s in 0..SHEETS {
            for at in 0..(row * row) as usize {
                let (i, j) = (at % row as usize, at / row as usize);
                let mut y = 0.05 * s as f32;
                for below in 1..=s {
                    let b = below as f32;
                    let x = i as f32 / SIDE as f32 - 0.5 - 0.25 * (6.3 * time + 1.7 * b).sin();
                    let z = j as f32 / SIDE as f32 - 0.5 - 0.25 * (4.1 * time + 2.9 * b).cos();
                    y += 2.5 * (1.0 - (x * x + z * z) / 0.04).max(0.0).powi(2);
                }
                out.push([CELL * i as f32 + 0.0013, CELL * y + 0.0007, CELL * j as f32 - 0.0009]);
            }
        }
        out
    };
    let mut rig = Rig::new(&pose(0.0), &faces, None, 0.002);
    let (mut most, mut all) = (0, 0);
    for step in 0..60 {
        let report = rig.hold(&pose(step as f32 / 200.0));
        assert_eq!(report.pocket_pressure, 0.0, "step {step}: {:?}", rig.air.pockets());
        most = most.max(rig.air.pockets().len());
        all += rig.air.pockets().len();
    }
    println!("  measured papers: {most} pockets at most, {} a step, none holds air", all / 60);
    assert!(most > 10);
}

/// Air pressed past what any mesh holds stops the run, and says where.
#[test]
fn a_crushed_ball_is_an_error() {
    let (points, faces) = ball(3);
    let radius = 5.3 * CELL;
    let pose = |height: f32| scaled(&points, [radius, radius * height, radius], [0.0013, 0.0, 0.001]);
    let mut rig = Rig::new(&pose(1.0), &faces, None, 0.005);
    rig.hold(&pose(1.0));
    let mut said = None;
    for step in 1..=95 {
        rig.now = pose(1.0 - 0.01 * step as f32);
        let idle = rig.now.clone();
        if let Err(why) = rig.try_air(&idle) {
            said = Some((step, why));
            break;
        }
    }
    let (step, why) = said.expect("a crushed ball goes unnoticed");
    println!("  measured crushed at {}: {why}", 1.0 - 0.01 * step as f32);
    assert!(step >= 90 && why.contains("vertex 0") && why.contains("crushed"));
}

/// Many balls at once, each pressed by its own amount.
#[test]
fn many_pockets_each_keep_their_own() {
    let (points, faces) = ball(2);
    let radius = 3.3 * CELL;
    let many = 27usize;
    let press = |ball: usize| 0.003 * ball as f32;
    let pose = |s: f32| -> Points {
        (0..many)
            .flat_map(|ball| {
                let to = [ball % 3, ball / 3 % 3, ball / 9].map(|k| 8.13 * CELL * k as f32);
                scaled(&points, [radius, radius * (1.0 - s * press(ball)), radius], to)
            })
            .collect()
    };
    let all: Faces = (0..many)
        .flat_map(|ball| {
            let first = (ball * points.len()) as u32;
            faces.iter().map(move |t| t.map(|v| v + first))
        })
        .collect();
    let mut rig = Rig::new(&pose(0.0), &all, None, 0.005);
    let mut most = 0;
    for step in 0..=5 {
        most = most.max(rig.hold(&pose(0.2 * step as f32)).solved.iterations);
    }
    for _ in 0..20 {
        most = most.max(rig.hold(&pose(1.0)).solved.iterations);
    }
    let mut now = rig.pressures();
    now.sort_by(f64::total_cmp);
    assert_eq!(now.len(), many);
    let worst = (0..many)
        .map(|ball| (now[ball] - law(1.0, 1.0 - f64::from(press(ball)))).abs())
        .fold(0.0, f64::max);
    println!("  measured {many} balls: up to {:.1} Pa, off by at most {worst:.3}, {most} iterations, \
              {} rounds", now[many - 1], rig.air.rounds());
    assert!(worst < 5.0);
}

/// The rounds of labelling on balls four times as wide.
#[test]
fn labelling_does_not_grow_with_the_region() {
    let rounds: Vec<u32> = [5.0f32, 10.0, 20.0]
        .iter()
        .map(|cells| {
            let (points, faces) = ball(4);
            let pose = scaled(&points, [cells * CELL; 3], [0.0; 3]);
            let mut rig = Rig::new(&pose, &faces, None, 0.005);
            rig.hold(&pose);
            assert_eq!(rig.air.pockets().len(), 1);
            rig.air.rounds()
        })
        .collect();
    println!("  measured rounds at radius 5, 10 and 20 cells: {rounds:?}");
    assert!(rounds[2] <= rounds[0] + 8);
}

/// A free shell of springs, solved implicitly, between two plates.
struct Shell {
    rig: Rig,
    edges: Vec<(usize, usize, f64)>,
    stiff: f64,
}

impl Shell {
    fn new(cells: f32, dt: f32) -> (Shell, Faces) {
        let (points, faces) = ball(3);
        let pose = scaled(&points, [cells * CELL; 3], [0.0013, 0.0, -0.0008]);
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        for t in &faces {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                if a < b {
                    let long: f64 = (0..3)
                        .map(|c| f64::from(pose[a][c] - pose[b][c]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    edges.push((a, b, long));
                }
            }
        }
        (Shell { rig: Rig::new(&pose, &faces, Some(0.3), dt), edges, stiff: 2.0e4 }, faces)
    }

    /// One step with plates at +-`plate`. The force the upper one takes.
    fn step(&mut self, plate: f64) -> (Report, f64) {
        const WALL: f64 = 1.0e5;
        let dt = f64::from(self.rig.dt);
        let idle = self.rig.now.clone();
        let (report, push) = self.rig.air(&idle);
        let count = idle.len();
        let at: Vec<[f64; 3]> = idle.iter().map(|p| p.map(f64::from)).collect();
        let mass = &self.rig.mass;
        let mut right = vec![[0.0f64; 3]; count];
        let mut wall = vec![0.0f64; count];
        for v in 0..count {
            for k in 0..3 {
                right[v][k] = f64::from(mass[v])
                    * (f64::from(self.rig.velocity[v][k]) + dt * f64::from(push[v][k]));
            }
            let next = at[v][1] + dt * f64::from(self.rig.velocity[v][1]);
            if at[v][1].abs() > plate || next.abs() > plate {
                wall[v] = WALL;
                right[v][1] += dt * WALL * (plate.copysign(at[v][1]) - at[v][1]);
            }
        }
        let mut springs = Vec::new();
        for &(a, b, rest) in &self.edges {
            let d = [0, 1, 2].map(|k| at[b][k] - at[a][k]);
            let long = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            let n = d.map(|v| v / long);
            // The part across the spring only where it is drawn, which keeps the
            // matrix positive.
            let across = self.stiff * (1.0 - rest / long).max(0.0);
            for k in 0..3 {
                right[a][k] += dt * self.stiff * (long - rest) * n[k];
                right[b][k] -= dt * self.stiff * (long - rest) * n[k];
            }
            springs.push((a, b, n, across));
        }
        // A little of the springs' friction, for the shell to come to rest.
        let factor = dt * (dt + 2.0e-4);
        let apply = |v: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let mut out: Vec<[f64; 3]> = (0..count)
                .map(|i| {
                    let m = f64::from(mass[i]) * (1.0 + 5.0 * dt);
                    [m * v[i][0], (m + dt * dt * wall[i]) * v[i][1], m * v[i][2]]
                })
                .collect();
            for &(a, b, n, across) in &springs {
                let d = [0, 1, 2].map(|k| v[b][k] - v[a][k]);
                let along: f64 = (0..3).map(|k| n[k] * d[k]).sum();
                for k in 0..3 {
                    let f = factor * (across * d[k] + (self.stiff - across) * along * n[k]);
                    out[a][k] -= f;
                    out[b][k] += f;
                }
            }
            out
        };
        let dot = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
            a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| x * y).sum()
        };
        let mut v = vec![[0.0f64; 3]; count];
        let mut r = right;
        let mut p = r.clone();
        let mut rr = dot(&r, &r);
        let target = 1.0e-20 * rr;
        for _ in 0..3000 {
            if rr <= target || rr == 0.0 {
                break;
            }
            let q = apply(&p);
            let alpha = rr / dot(&p, &q);
            for i in 0..count {
                for k in 0..3 {
                    v[i][k] += alpha * p[i][k];
                    r[i][k] -= alpha * q[i][k];
                }
            }
            let next = dot(&r, &r);
            for i in 0..count {
                for k in 0..3 {
                    p[i][k] = r[i][k] + next / rr * p[i][k];
                }
            }
            rr = next;
        }
        let mut force = 0.0;
        for i in 0..count {
            for k in 0..3 {
                self.rig.now[i][k] = (at[i][k] + dt * v[i][k]) as f32;
                // What the next step reads back from the positions.
                self.rig.velocity[i][k] = v[i][k] as f32;
            }
            if at[i][1] > 0.0 {
                force += wall[i] * (at[i][1] + dt * v[i][1] - plate).max(0.0);
            }
        }
        (report, force)
    }
}

/// A free balloon pressed between two plates: the pressure rises to what its
/// volume says, carries the plate, and holds.
#[test]
fn a_balloon_between_plates_holds() {
    let cells = 5.3f32;
    let (mut shell, faces) = Shell::new(cells, 0.001);
    let radius = f64::from(cells * CELL);
    let whole = volume(&shell.rig.now, &faces);
    let mut most = 0;
    let press = 100;
    for step in 0..press {
        let plate = radius * (1.02 - 0.17 * (step + 1) as f64 / press as f64);
        most = most.max(shell.step(plate).0.solved.iterations);
    }
    let plate = 0.85 * radius;
    let mut held = Vec::new();
    for step in 0..500 {
        let (report, force) = shell.step(plate);
        most = most.max(report.solved.iterations);
        if step % 50 == 49 {
            let wanted = law(whole, volume(&shell.rig.now, &faces));
            held.push((shell.rig.pressures()[0], wanted, force));
        }
    }
    for (pressure, wanted, force) in &held {
        println!("  measured balloon: {pressure:.1} Pa of {wanted:.1}, the plate takes {force:.3} N");
    }
    println!("  measured balloon: at most {most} iterations");
    let last = held[held.len() - 1];
    assert!(last.0 > 500.0, "the pressure rose to {} Pa only", last.0);
    for &(pressure, wanted, _) in &held {
        assert!((pressure / wanted - 1.0).abs() < 0.01, "{pressure} Pa of {wanted}");
    }
    for &(pressure, _, _) in &held[4..] {
        assert!((pressure / last.0 - 1.0).abs() < 0.01, "{pressure} Pa, at the end {}", last.0);
    }
    for _ in 0..300 {
        shell.step(2.0 * radius);
    }
    let left = shell.rig.pressures()[0];
    println!("  measured balloon let go: {left:.2} Pa");
    assert!(left.abs() < 0.02 * last.0);
}

/// The pocket's own pressure does not push the balloon as a whole.
#[test]
fn pressure_does_not_move_its_own_ball() {
    let (points, faces) = ball(3);
    let radius = 5.3 * CELL;
    let pose = |by: f32| scaled(&points, [radius * by; 3], [0.0043, 0.0021, -0.0032]);
    let mut rig = Rig::new(&pose(1.0), &faces, Some(0.3), 0.001);
    rig.air(&pose(1.0));
    // The shell is put to a smaller size at once.
    rig.now = pose(0.97);
    let (_, push) = rig.air(&pose(0.97));
    let pressure = rig.pressures()[0];
    let whole = [0, 1, 2]
        .map(|k| push.iter().zip(&rig.mass).map(|(a, m)| f64::from(a[k] * m)).sum::<f64>());
    let size = whole.iter().map(|f| f * f).sum::<f64>().sqrt();
    let cross = std::f64::consts::PI * f64::from(radius * 0.97).powi(2);
    println!("  measured push on the whole ball: {size:.2e} N at {pressure:.0} Pa, {:.2e} of what \
              acts on half of it", size / (pressure * cross));
    assert!(size < 1.0e-3 * pressure * cross);
}

/// The solve with the pockets' own balance and without it, from held balls to films
/// a hundred times lighter than a cell of air a vertex: symmetric, and nearly as many
/// iterations, in a large pocket, in a small and so a stiff one, and in eight.
#[test]
fn the_balance_keeps_the_solve_symmetric_and_short() {
    solve_with_and_without("a large pocket", 4, 11.3, &[[32.21, 31.87, 32.43]]);
    solve_with_and_without("a small pocket", 2, 2.6, &[[32.21, 31.87, 32.43]]);
    let eight: Vec<[f32; 3]> = (0..8)
        .map(|k| [0, 1, 2].map(|a| 27.13 + 0.19 * a as f32 + 9.7 * (k >> a & 1) as f32))
        .collect();
    solve_with_and_without("eight small pockets", 2, 2.6, &eight);
    let many: Vec<[f32; 3]> = (0..64)
        .map(|k| [0, 1, 2].map(|a| 20.13 + 0.19 * a as f32 + 7.3 * (k >> (2 * a) & 3) as f32))
        .collect();
    solve_with_and_without("64 small pockets", 2, 2.6, &many);
}

fn solve_with_and_without(name: &str, fine: u32, radius: f32, middles: &[[f32; 3]]) {
    let mut device = Meter::new();
    let (points, one) = ball(fine);
    let (mut pose, mut faces) = (Points::new(), Vec::new());
    for middle in middles {
        let from = pose.len() as u32;
        faces.extend(one.iter().map(|f| f.map(|v| v + from)));
        pose.extend(scaled(&points, [radius; 3], *middle));
    }
    let mut words = Vec::new();
    for block in 0..512u32 {
        let at = [block & 7, block >> 3 & 7, block >> 6];
        if at.iter().all(|&a| (2..6).contains(&a)) {
            words.extend([0, (0..9).map(|b| (at[b % 3] >> (b / 3) & 1) << b).sum::<u32>()]);
        }
    }
    let label = AllocLabel("test");
    let mut request = Buffer::<u32>::default();
    request.size(&mut device, words.len(), label).unwrap();
    request.write(&mut device, 0, &words).unwrap();
    let (mut blocks, mut surface, mut pressure) =
        (Blocks::default(), Surface::default(), Pressure::default());
    let frame = Frame { origin: [0.0; 3], cell: 1.0 };
    let medium = Medium { store: 3.0e-5, scale: 1.0 };
    let mut state = 7u32;
    let mut noise = |count: usize| -> Vec<f32> {
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / 8388608.0 - 1.0
            })
            .collect()
    };
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum()
    };
    // Safety: the tree is built first, the surface cut on it, and all sized for it.
    unsafe {
        assert!(blocks
            .build(
                &mut device, 3, request.handle(), words.len() as u32 / 2,
                words.len() as u32 / 2, 1 << 12,
            )
            .unwrap());
        surface.install(&mut device, &faces, faces.len(), pose.len(), &[]).unwrap();
        surface.average_over(&mut device, &faces, &pose, 1.0).unwrap();
        surface.pose.write(&mut device, 0, pose.as_flattened()).unwrap();
        surface.past.write(&mut device, 0, pose.as_flattened()).unwrap();
        surface.cut(&mut device, &blocks, frame).unwrap();
        pressure.size(&mut device, &blocks).unwrap();
        pressure.pockets.install(&mut device, &faces, &pose).unwrap();
        let cells = (CELLS * blocks.leaves) as usize;
        let (u, v) = (noise(cells), noise(cells));
        for give in [0.0f32, 0.1, 1.0, 10.0, 30.0, 100.0] {
            surface.give_for_test(&mut device, &vec![give; pose.len()]);
            let mut taken = Vec::new();
            for with in [false, true] {
                pressure.pockets.list.clear();
                if with {
                    pressure
                        .pockets
                        .find(&mut device, &blocks, &surface, frame, medium, 1.0)
                        .unwrap()
                        .unwrap();
                    assert_eq!(pressure.pockets.list.len(), middles.len());
                }
                pressure.prepare(&mut device, &blocks, &surface, medium).unwrap();
                let mut apply = |input: &[f32]| {
                    pressure.x.write(&mut device, 0, input).unwrap();
                    pressure.apply_for_test(&mut device, &blocks, &surface, medium);
                    let mut out = vec![0.0f32; cells];
                    pressure.product().read(&mut device, 0, &mut out).unwrap();
                    out
                };
                let (au, av) = (apply(&u), apply(&v));
                let (one, other, size) = (dot(&v, &au), dot(&u, &av), dot(&u, &au));
                assert!(size > 0.0 && (one - other).abs() < 1e-5 * size, "{one} and {other}");
                pressure.b.write(&mut device, 0, &u).unwrap();
                pressure.x.write(&mut device, 0, &vec![0.0; cells]).unwrap();
                let solved = pressure
                    .solve(&mut device, &blocks, &surface, medium)
                    .unwrap();
                pressure.apply_for_test(&mut device, &blocks, &surface, medium);
                let mut product = vec![0.0f32; cells];
                pressure.product().read(&mut device, 0, &mut product).unwrap();
                let rest: Vec<f32> = u.iter().zip(&product).map(|(b, y)| b - y).collect();
                let residual = (dot(&rest, &rest) / dot(&u, &u)).sqrt();
                // What one rounding of each pressure does to the product, which no
                // solve in 32 bits gets under. It tells only in held balls, whose
                // pressures are a hundred times larger.
                let mut found = vec![0.0f32; cells];
                pressure.x.read(&mut device, 0, &mut found).unwrap();
                let nudged: Vec<f32> = found
                    .iter()
                    .zip(&v)
                    .map(|(x, n)| x * (1.0 + f32::EPSILON * n.signum()))
                    .collect();
                pressure.x.write(&mut device, 0, &nudged).unwrap();
                pressure.apply_for_test(&mut device, &blocks, &surface, medium);
                let mut other = vec![0.0f32; cells];
                pressure.product().read(&mut device, 0, &mut other).unwrap();
                let moved: Vec<f32> = other.iter().zip(&product).map(|(a, b)| a - b).collect();
                let rounding = (dot(&moved, &moved) / dot(&u, &u)).sqrt();
                println!("  measured residual, {name}, give {give}, pocket {with}: {residual:.2e}, \
                          one rounding {rounding:.2e}");
                assert!(residual < 2e-4 + rounding, "give {give}: {residual}, {rounding}");
                taken.push(solved.iterations);
            }
            println!("  measured iterations, {name}, give {give}: {} without, {} with", taken[0], taken[1]);
            // A pocket changes the rows by two vectors, so it can put two of the
            // solve's eigenvalues out of the range the cycle leaves, an iteration each.
            assert!(taken[1] <= taken[0] + 2 + 2 * middles.len() as u32);
        }
    }
}

impl Rig {
    /// The leaf cells' centers and sizes, in the order of the fields.
    pub(super) fn places(&mut self) -> Vec<([f32; 3], f32)> {
        let blocks = self.air.blocks();
        let leaves = blocks.leaves as usize;
        let half = 4.0 * CELL * (1u32 << blocks.top) as f32;
        let (mut level, mut coord) = (vec![0u32; leaves], vec![0u32; 3 * leaves]);
        blocks.level.read(&mut self.device, 0, &mut level).unwrap();
        blocks.coord.read(&mut self.device, 0, &mut coord).unwrap();
        (0..512 * leaves)
            .map(|cell| {
                let size = CELL * (1u32 << level[cell / 512]) as f32;
                let at = [0, 1, 2].map(|k| {
                    let along = 8 * coord[3 * (cell / 512) + k] as usize + (cell >> (3 * k) & 7);
                    self.middle[k] - half + size * (along as f32 + 0.5)
                });
                (at, size)
            })
            .collect()
    }

    /// One component of the velocity, or the held pressure past them, over the leaf
    /// cells.
    pub(super) fn channel(&mut self, channel: usize) -> Vec<f32> {
        let blocks = self.air.blocks();
        let (leaves, nodes) = (blocks.leaves as usize, blocks.nodes as usize);
        let mut out = vec![0.0; 512 * leaves];
        self.air.value().read(&mut self.device, channel * 512 * nodes, &mut out).unwrap();
        out
    }
}

/// A run that goes on from a checkpoint is the run that never stopped, bit by bit.
#[test]
fn a_restored_pocket_goes_on_as_it_was() {
    let (points, faces) = ball(3);
    let radius = 5.3 * CELL;
    let pose = |step: usize| {
        let s = step as f32;
        scaled(&points, [radius, radius * (1.0 - 0.004 * s), radius], [0.31 * CELL * s, 0.0, 0.0])
    };
    let mut one = Rig::new(&pose(0), &faces, None, 0.005);
    for step in 0..6 {
        one.hold(&pose(step));
    }
    let across: Vec<f32> = one.places().iter().map(|(at, _)| at[1].abs()).collect();
    let nodes = one.air.blocks().nodes as usize;
    one.air.fill_for_test(&mut one.device, 2 * 512 * nodes, &across);
    one.hold(&pose(6));
    let saved = one.air.save(&mut one.device).unwrap();
    let (now, velocity) = (one.now.clone(), one.velocity.clone());
    for step in 7..14 {
        one.hold(&pose(step));
    }
    let (pockets, end) = (one.air.pockets().to_vec(), one.air.save(&mut one.device).unwrap());
    // A device library keeps one device open at a time.
    drop(one);
    let mut two = Rig::new(&pose(0), &faces, None, 0.005);
    two.now = now;
    two.velocity = velocity;
    two.air.restore(&mut two.device, &saved).unwrap().unwrap();
    for step in 7..14 {
        two.hold(&pose(step));
    }
    assert_eq!(pockets, two.air.pockets());
    assert!(end == two.air.save(&mut two.device).unwrap());
}

/// The air in a ball that moves at one speed moves with it, for as long as it goes.
#[test]
fn the_air_in_a_moving_ball_moves_with_it() {
    let (points, faces) = ball(3);
    let radius = 8.0 * CELL;
    let dt = 1.0 / 1440.0;
    let pose = |at: f32| scaled(&points, [radius; 3], [at + 0.0013, 0.0007, 0.0021]);
    for pace in [0.37f32, 1.21] {
        let go = pace * CELL / dt;
        let mut rig = Rig::new(&pose(0.0), &faces, None, dt);
        for velocity in &mut rig.velocity {
            velocity[0] = go;
        }
        let (mut worst, mut fastest) = ([0.0f32; 2], 0.0f32);
        for step in 1..=100 {
            let at = pace * CELL * step as f32;
            let speed = rig.hold(&pose(at)).speed;
            // The pressure reaches the middle in a step or two, and the start's
            // eddies wear off.
            if step <= 20 {
                continue;
            }
            fastest = fastest.max(speed / go);
            let places = rig.places();
            let u = [rig.channel(0), rig.channel(1), rig.channel(2)];
            for (i, (p, _)) in places.iter().enumerate() {
                if length([p[0] - at - 0.0013, p[1], p[2]]) < 5.5 * CELL {
                    let off = length([u[0][i] - go, u[1][i], u[2][i]]) / go;
                    let half = usize::from(step > 60);
                    worst[half] = worst[half].max(off);
                }
            }
        }
        println!("  measured air in a ball at {pace} cells a step: off its speed by at most \
                  {:.4} of it, then {:.4}; the fastest air has {fastest:.3} of it", worst[0], worst[1]);
        assert!(worst[1] < 0.03 && worst[1] < 1.5 * worst[0], "{worst:?}");
        // Air that goes around the ball is slower than it.
        assert!(fastest < 1.1, "air at {fastest} of the ball's speed");
    }
}
