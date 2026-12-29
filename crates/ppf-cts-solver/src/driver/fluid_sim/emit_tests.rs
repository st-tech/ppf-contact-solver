// File: fluid_sim/emit_tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Emitters, on the host device: which cells one fills, and what the air then does.

use std::time::Instant;

use ppf_cts_compute::{AllocLabel, Buffer, Device};

use super::air::{Air, Coupling, Settings};
use super::blocks::Blocks;
use super::emission::Emission;
use super::meter::Meter;
use super::surface::{Frame, Surface};
use super::walls::Mesh;
use super::tests::{ball, length, read};
use super::CELLS;
use crate::data::{FixPair, VertexProp};
use crate::fluid_sim::Emitter;

const STILL: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

fn emitter(vert: Vec<[f32; 3]>, face: Vec<[u32; 3]>) -> Emitter {
    Emitter {
        name: "e".into(),
        vert,
        face,
        transform: vec![STILL],
        t0: 0.0,
        dt: 0.1,
        velocity: [0.0, 0.5, 0.0],
        follow: false,
        start: 0.0,
        end: -1.0,
    }
}

/// A box of the given half sizes, faces outward.
pub(super) fn cuboid(half: [f32; 3]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let vert = (0..8u32)
        .map(|c| [0, 1, 2].map(|k| if c >> k & 1 == 0 { -half[k] } else { half[k] }))
        .collect();
    let quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    let face = quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
    (vert, face)
}

/// A flat square with a front and a back, in the plane of x and z.
fn card(half: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let vert = vec![[-half, 0., -half], [half, 0., -half], [half, 0., half], [-half, 0., half]];
    (vert, vec![[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])
}

/// Rotation about an axis through the origin, then a move.
fn turned(axis: [f32; 3], angle: f32, to: [f32; 3]) -> [f32; 12] {
    let n = axis.map(|v| v / length(axis));
    let (s, c) = angle.sin_cos();
    let mut m = [0.0; 12];
    for i in 0..3 {
        for j in 0..3 {
            let same = if i == j { c } else { 0.0 };
            m[4 * i + j] = same + (1.0 - c) * n[i] * n[j];
        }
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        m[4 * i + j] -= s * n[k];
        m[4 * i + k] += s * n[j];
        m[4 * i + 3] = to[i];
    }
    m
}

/// A tree of finest cells of size 1 around the emitters, still air in it, and what
/// they release in the step of `dt` from `time`: each cell's center, size, values.
fn release(
    emitters: &[Emitter], sheet: Option<(&[[f32; 3]], &[[u32; 3]])>, time: f64, dt: f64,
) -> Vec<([f32; 3], f32, [f32; 3])> {
    const TOP: u32 = 4;
    let mut device = Meter::new();
    let frame = Frame { origin: [-64.0; 3], cell: 1.0 };
    let (mut blocks, mut surface) = (Blocks::default(), Surface::default());
    let mut emission = Emission::default();
    let (mut request, mut value) = (Buffer::<u32>::default(), Buffer::<f32>::default());
    let label = AllocLabel("test");
    // Safety: every buffer is sized for what the calls are told of.
    unsafe {
        emission.install(&mut device, emitters, 1.0).unwrap();
        emission.place(&mut device, [time, time + dt], dt).unwrap();
        let asked = emission.ask(&mut device, frame, TOP, 6.0, 0).unwrap();
        request.size(&mut device, 2 * asked as usize + 2, label).unwrap();
        emission.fill_asks(&mut device, frame, TOP, 6.0, 0, request.handle(), 0).unwrap();
        assert!(blocks.build(&mut device, TOP, request.handle(), asked, 0, 1 << 14).unwrap());
        let (points, faces): (&[[f32; 3]], &[[u32; 3]]) = match sheet {
            Some(sheet) => sheet,
            None => (&[], &[]),
        };
        surface.install(&mut device, faces, faces.len(), points.len(), &[]).unwrap();
        surface.pose.write(&mut device, 0, points.as_flattened()).unwrap();
        surface.cut(&mut device, &blocks, frame).unwrap();
        let stride = CELLS * blocks.nodes;
        value.size(&mut device, 3 * stride as usize, label).unwrap();
        value.write(&mut device, 0, &vec![0.0; 3 * stride as usize]).unwrap();
        emission.release(&mut device, &blocks, &surface, frame, value.handle(), stride).unwrap();
    }
    cells(&mut device, &blocks, &value, frame)
}

fn cells(
    device: &mut Meter, blocks: &Blocks, value: &Buffer<f32>, frame: Frame,
) -> Vec<([f32; 3], f32, [f32; 3])> {
    let (leaves, nodes) = (blocks.leaves as usize, blocks.nodes as usize);
    let level = read(device, &blocks.level, leaves);
    let coord = read(device, &blocks.coord, 3 * leaves);
    let value = read(device, value, 3 * 512 * nodes);
    (0..512 * leaves)
        .map(|cell| {
            let (node, local) = (cell / 512, cell % 512);
            let size = frame.cell * (1u32 << level[node]) as f32;
            let center = [0, 1, 2].map(|k| {
                let at = 8 * coord[3 * node + k] as usize + (local >> (3 * k) & 7);
                frame.origin[k] + (at as f32 + 0.5) * size
            });
            (center, size, [0, 1, 2].map(|c| value[512 * nodes * c + cell]))
        })
        .collect()
}

fn filled(cells: &[([f32; 3], f32, [f32; 3])]) -> (f32, usize) {
    let full: Vec<_> = cells.iter().filter(|(_, _, v)| *v != [0.0; 3]).collect();
    (full.iter().map(|(_, size, _)| size.powi(3)).sum(), full.len())
}

/// The cells an emitter fills are its volume, whichever way its faces point: as
/// made, mirrored, turned inside out, and two of them in one mesh.
#[test]
fn an_emitter_fills_its_own_volume() {
    let middle = [0.21, -0.13, 0.43];
    let mut mirrored = turned([1.0, 2.0, 0.5], 0.7, middle);
    for i in 0..3 {
        mirrored[4 * i] = -mirrored[4 * i];
    }
    let (ball_vert, ball_face) = ball([0.0; 3], 10.3, 4);
    let ball_volume = 4.0 / 3.0 * std::f32::consts::PI * 10.3f32.powi(3);
    let (box_vert, box_face) = cuboid([9.3, 14.2, 6.6]);
    let box_volume = 8.0 * 9.3 * 14.2 * 6.6;
    for (name, vert, face, volume, most) in [
        ("ball", ball_vert, ball_face, ball_volume, 0.01),
        ("box", box_vert, box_face, box_volume, 0.02),
    ] {
        let mut seen = Vec::new();
        for transform in [turned([1.0, 2.0, 0.5], 0.7, middle), mirrored] {
            for inward in [false, true] {
                let mut e = emitter(vert.clone(), face.clone());
                e.transform = vec![transform];
                if inward {
                    e.face.iter_mut().for_each(|f| f.swap(0, 1));
                }
                let (got, count) = filled(&release(&[e], None, 0.0, 0.01));
                println!("  measured {name}: {} of its volume in {count} cells", got / volume);
                assert!((got / volume - 1.0).abs() < most, "{name}: {} of it", got / volume);
                seen.push(got);
            }
        }
        assert_eq!((seen[0], seen[2]), (seen[1], seen[3]), "{name} inside out is another shape");
    }
}

/// A mesh with no volume fills the cells it crosses, one deep.
#[test]
fn a_flat_card_fills_the_cells_it_crosses() {
    let (vert, face) = card(10.0);
    let mut e = emitter(vert, face);
    e.transform = vec![turned([0.0, 1.0, 0.0], 0.0, [0.0, 0.3, 0.0])];
    let straight = release(&[e.clone()], None, 0.0, 0.01);
    assert_eq!(filled(&straight).1, 400, "a card of 20 by 20 cells");
    assert!(straight.iter().all(|(at, _, v)| *v == [0.0; 3] || at[1] == 0.5));

    let (axis, angle) = ([0.3, 0.2, 1.0], 0.6);
    let matrix = turned(axis, angle, [0.1, 0.3, -0.2]);
    e.transform = vec![matrix];
    let slanted = release(&[e], None, 0.0, 0.01);
    let normal = [matrix[1], matrix[5], matrix[9]];
    let widest = normal.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    let (_, count) = filled(&slanted);
    println!("  measured slanted card: {count} cells for {} lines", 400.0 * widest);
    assert!(count as f32 > 0.97 * 400.0 * widest, "{count} cells leave holes in the card");
    for (at, _, v) in slanted.iter().filter(|c| c.2 != [0.0; 3]) {
        let away: f32 = (0..3).map(|k| (at[k] - matrix[4 * k + 3]) * normal[k]).sum();
        assert!(away.abs() < 0.87, "a cell {away} away from the card is marked: {at:?} {v:?}");
    }
}

/// A card a hair from a sheet fills cells on its own side of the sheet only.
#[test]
fn a_card_beside_a_sheet_stays_on_its_side() {
    let (points, faces) = card(40.0);
    // The sheet and the card in one cell, with its center above both, between
    // them, and below both.
    for (sheet, card_at) in [(0.35, 0.2), (0.35, 0.45), (0.45, 0.55), (0.55, 0.45), (0.6, 0.7), (0.7, 0.6)] {
        let sheet_corners: Vec<[f32; 3]> =
            points.iter().map(|p| [p[0], sheet as f32, p[2]]).collect();
        let (vert, face) = card(10.0);
        let mut e = emitter(vert, face);
        e.transform = vec![turned([0.0, 1.0, 0.0], 0.0, [0.0, card_at, 0.0])];
        let out = release(&[e], Some((&sheet_corners, &faces[..2])), 0.0, 0.01);
        assert_eq!(filled(&out).1, 400, "sheet at {sheet}, card at {card_at}");
        for (at, _, _) in out.iter().filter(|c| c.2 != [0.0; 3]) {
            assert_eq!(at[1] > sheet, card_at > sheet, "sheet {sheet}, card {card_at}: {at:?}");
        }
    }
}

/// The velocity is the emitter's own plus that of its motion there: here a turn about an axis and a move. Air that is already
/// faster along it is left alone, and so is all air by an emitter with none.
#[test]
fn an_emitter_gives_its_motion_to_the_air() {
    let (vert, face) = ball([0.0; 3], 8.0, 3);
    let mut e = emitter(vert, face);
    e.velocity = [0.0, 3.0, 0.0];
    // A small turn, or the chord is not the arc.
    let (dt, spin) = (0.01f64, 0.5f32);
    e.dt = dt;
    e.transform = [0.0, 1.0]
        .map(|k| turned([0.0, 0.0, 1.0], k * spin * dt as f32, [k * 0.02, 0.0, 0.0]))
        .to_vec();
    let mut seen = 0;
    for (at, _, v) in release(&[e.clone()], None, 0.0, dt).iter().filter(|c| c.2 != [0.0; 3]) {
        let expect = [2.0 - spin * at[1], 3.0 + spin * at[0], 0.0];
        for k in 0..3 {
            assert!((v[k] - expect[k]).abs() < 2e-2, "{v:?} is not {expect:?} at {at:?}");
        }
        seen += 1;
    }
    assert!(seen > 1000);
    e.velocity = [0.0; 3];
    e.transform.truncate(1);
    for (_, _, v) in release(&[e], None, 0.0, dt) {
        assert_eq!([v[0], v[1], v[2]], [0.0; 3]);
    }
}

/// With `follow` the velocity is in the emitter's own axes: it turns with the object, at
/// its own speed whatever the scale, and without `follow` it stays in the world's.
#[test]
fn a_following_velocity_turns_with_the_emitter() {
    let (vert, face) = ball([0.0; 3], 8.0, 3);
    let mut e = emitter(vert, face);
    e.velocity = [3.0, 0.0, 0.0];
    // A quarter turn about z, the two axes scaled unevenly.
    let mut still = turned([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2, [0.0; 3]);
    for row in 0..3 {
        still[4 * row] *= 1.5;
        still[4 * row + 1] *= 0.75;
    }
    e.transform = vec![still];
    for (follow, expect) in [(true, [0.0, 3.0, 0.0]), (false, [3.0, 0.0, 0.0])] {
        e.follow = follow;
        let mut seen = 0;
        for (_, _, v) in release(&[e.clone()], None, 0.0, 0.01).iter().filter(|c| c.2 != [0.0; 3]) {
            for k in 0..3 {
                assert!((v[k] - expect[k]).abs() < 1e-3, "follow {follow}: {v:?}");
            }
            seen += 1;
        }
        assert!(seen > 500);
    }
}

/// An emitter is on in every step that overlaps its time, and in no other.
#[test]
fn an_emitter_keeps_its_time() {
    let (vert, face) = cuboid([4.3; 3]);
    let mut e = emitter(vert, face);
    (e.start, e.end) = (0.5, 1.0);
    for (time, on) in [(0.0, false), (0.4, false), (0.45, true), (0.5, true), (0.95, true), (1.0, false)] {
        assert_eq!(filled(&release(&[e.clone()], None, time, 0.1)).1 > 0, on, "at {time}");
    }
    e.end = -1.0;
    assert!(filled(&release(&[e], None, 1.0e4, 0.1)).1 > 0, "a negative end never comes");
}

// ---------------------------------------------------------------------------
// The whole step.

const CELL: f32 = 0.02;

/// A sim with emitters, and at most a held sheet.
struct Room {
    device: Meter,
    air: Air,
    points: Buffer<f32>,
    push: Buffer<f32>,
    prop: Buffer<VertexProp>,
    fix: Buffer<FixPair>,
    vertices: usize,
    frame: Frame,
    time: f64,
    dt: f32,
}

impl Room {
    fn new(emitters: &[Emitter], sheet: (&[[f32; 3]], &[[u32; 3]]), reach: f32) -> Room {
        let mut device = Meter::new();
        let (points, faces) = sheet;
        let label = AllocLabel("test");
        let mut room = Room {
            air: Air::default(),
            points: Buffer::default(),
            push: Buffer::default(),
            prop: Buffer::default(),
            fix: Buffer::default(),
            vertices: points.len(),
            frame: Frame { origin: [0.0; 3], cell: CELL },
            time: 0.0,
            dt: 0.005,
            device: { device.wait().unwrap(); device },
        };
        let device = &mut room.device;
        let count = points.len();
        room.points.size(device, 3 * count + 1, label).unwrap();
        room.points.write(device, 0, points.as_flattened()).unwrap();
        room.push.size(device, 3 * count + 1, label).unwrap();
        let prop: Vec<VertexProp> = (0..count)
            .map(|v| VertexProp { mass: 1.0, fix_index: v as u32 + 1, ..Default::default() })
            .collect();
        room.prop.size(device, count + 1, label).unwrap();
        room.prop.write(device, 0, &prop).unwrap();
        let fix: Vec<FixPair> = points
            .iter()
            .map(|p| {
                let mut pair = FixPair::default();
                for k in 0..3 {
                    pair.position[k] = p[k];
                }
                pair
            })
            .collect();
        room.fix.size(device, count + 1, label).unwrap();
        room.fix.write(device, 0, &fix).unwrap();
        let settings = Settings {
            cell: CELL, max_cells: 4_000_000, density: 1.2, wind: [0.0; 3],
            ..Settings::default()
        };
        room.air.install(device, settings, faces, points, Mesh::default(), ([-reach; 3], [reach; 3])).unwrap();
        room.air.emission.install(device, emitters, 1.0).unwrap();
        room
    }

    fn step(&mut self) {
        let coupling = Coupling {
            current: self.points.handle(),
            previous: self.points.handle(),
            prop: self.prop.handle(),
            fix: self.fix.handle(),
            acceleration: self.push.handle(),
            time: self.time,
            until: self.time + f64::from(self.dt),
            previous_dt: self.dt,
            dt: self.dt,
            gravity: [0.0, -9.8, 0.0],
        };
        // Safety: every handle is one of this room's own buffers.
        let report = unsafe { self.air.step(&mut self.device, coupling) }.unwrap().unwrap();
        assert!(report.solved.residual < 1.0e-3, "{report:?}");
        self.time += f64::from(self.dt);
        let half = 4.0 * CELL * (1u32 << self.air.blocks().top) as f32;
        self.frame.origin = [-half; 3];
    }

    fn cells(&mut self) -> Vec<([f32; 3], f32, [f32; 3])> {
        cells(&mut self.device, self.air.blocks(), self.air.value(), self.frame)
    }

    /// The upward momentum over the density, its middle and the fastest rise.
    fn jet(&mut self) -> (f64, [f64; 3], f32) {
        let (mut amount, mut middle, mut fastest) = (0.0, [0.0; 3], 0.0f32);
        for (at, size, v) in self.cells() {
            let here = f64::from(v[1] * size.powi(3));
            amount += here;
            for k in 0..3 {
                middle[k] += here * f64::from(at[k]);
            }
            fastest = fastest.max(v[1]);
        }
        (amount, middle.map(|m| m / amount), fastest)
    }
}

/// A ball of air set moving in still air keeps two thirds of its speed: the part of a
/// push that is even over a ball and zero outside which makes no divergence. The
/// air around takes the rest. The error is the ball's, made of whole cells.
#[test]
fn a_blown_ball_starts_at_two_thirds_of_its_speed() {
    let starts = [4.3, 8.6].map(|radius| {
        let (vert, face) = ball([0.0; 3], radius * CELL, 4);
        let mut e = emitter(vert, face);
        e.end = 0.002;
        let blown = e.velocity[1];
        let mut room = Room::new(&[e], (&[], &[]), 0.2);
        room.step();
        let (mut sum, mut count) = (0.0, 0);
        for (at, _, v) in room.cells() {
            if at.iter().map(|x| x * x).sum::<f32>().sqrt() < 0.5 * radius * CELL {
                (sum, count) = (sum + v[1], count + 1);
            }
        }
        sum / count as f32 / blown
    });
    println!("  measured start: {starts:?} of 0.6667");
    assert!((starts[0] - 2.0 / 3.0).abs() < 0.05, "{starts:?}");
    assert!((starts[1] - 2.0 / 3.0).abs() < 0.025, "{starts:?}");
}

/// Air blown upward goes straight up. The ring at its front runs faster than the air is
/// blown, as a starting ring does, and by less than twice. With no velocity the emitter
/// does nothing. Two runs agree to the bit.
#[test]
fn a_jet_rises() {
    let (vert, face) = ball([0.0; 3], 4.3 * CELL, 3);
    let run = |speed: f32| {
        let mut e = emitter(vert.clone(), face.clone());
        e.velocity = [0.0, speed, 0.0];
        let mut room = Room::new(&[e], (&[], &[]), 0.2);
        for _ in 0..60 {
            room.step();
        }
        (room.jet(), room.cells())
    };
    let speed = 2.0;
    let ((_, middle, rise), first) = run(speed);
    let (_, second) = run(speed);
    assert!(first == second, "two runs differ");
    println!("  measured jet: middle {middle:?}, rise {rise} of {speed} m/s");
    assert!(middle[1] > 0.03 && middle[0].abs() < 1e-3 && middle[2].abs() < 1e-3);
    assert!(rise > 0.5 * speed && rise < 2.0 * speed);
    assert!(run(0.0).1.iter().all(|c| c.2 == [0.0; 3]), "still air moved");
}

/// A vortex ring in still air, thin against the cells, only loses energy. Air
/// carried by the cells' own velocities gained it from nothing here, 900 times over
/// in 600 steps, as jets a cell thick; without the limit at new extremes it still
/// gained some from the 180th step on.
#[test]
fn a_vortex_ring_gains_no_energy() {
    let (vert, face) = ball([0.0; 3], 0.12, 3);
    let mut e = emitter(vert, face);
    e.velocity = [0.0; 3];
    e.end = 0.002;
    let mut room = Room::new(&[e], (&[], &[]), 0.15);
    room.step();
    let cells = room.cells();
    let nodes = room.air.blocks().nodes as usize;
    for k in 0..3 {
        let v: Vec<f32> = cells
            .iter()
            .map(|(x, ..)| {
                let r = x[0].hypot(x[2]).max(1.0e-6);
                let (a, b) = (r - 0.05, x[1]);
                let s = 60.0 * (-(a * a + b * b) / 0.02f32.powi(2)).exp();
                [s * -b * x[0] / r, s * a, s * -b * x[2] / r][k]
            })
            .collect();
        room.air.fill_for_test(&mut room.device, k * 512 * nodes, &v);
    }
    let mut energy = Vec::new();
    for step in 0..=360 {
        room.step();
        if step % 60 == 0 {
            energy.push(
                room.cells()
                    .iter()
                    .map(|(_, h, v)| f64::from((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) * h.powi(3)))
                    .sum::<f64>(),
            );
        }
    }
    println!("  measured ring: {:?}", energy.iter().map(|e| e / energy[0]).collect::<Vec<_>>());
    assert!(energy.windows(2).all(|e| e[1] < e[0]), "{energy:?}");
}

/// An emitter that moves several cells a step keeps the finest cells with it and
/// takes the air in it along.
#[test]
fn the_tree_follows_a_moving_emitter() {
    let (vert, face) = ball([0.0; 3], 4.3 * CELL, 3);
    let mut e = emitter(vert, face);
    e.velocity = [0.0; 3];
    e.dt = 0.1;
    let speed = 6.0;
    e.transform = [0.0, 1.0]
        .map(|k| turned([0.0, 1.0, 0.0], 0.0, [-0.3 + k * 0.1 * speed, 0.0, 0.0]))
        .to_vec();
    let mut room = Room::new(&[e], (&[], &[]), 0.5);
    for step in 0..20 {
        room.step();
        let x = -0.3 + speed * 0.005 * step as f32;
        let mut inside = 0;
        for (at, size, v) in room.cells() {
            if length([at[0] - x, at[1], at[2]]) < 4.0 * CELL {
                assert!(size < 1.01 * CELL && v[0] > 0.5 * speed, "step {step}: {size} {v:?} at {at:?}");
                inside += 1;
            }
        }
        assert!(inside > 200, "{inside} cells in the emitter");
    }
}

/// Diagnosis: the time the emitters take on this machine.
#[test]
fn the_time_of_emitters() {
    let (vert, face) = ball([0.0; 3], 10.0, 5);
    let e = emitter(vert, face);
    let mut device = Meter::new();
    let frame = Frame { origin: [-64.0; 3], cell: 1.0 };
    let (mut blocks, mut surface) = (Blocks::default(), Surface::default());
    let mut emission = Emission::default();
    let (mut request, mut value) = (Buffer::<u32>::default(), Buffer::<f32>::default());
    let label = AllocLabel("test");
    // Safety: as in `release`.
    unsafe {
        emission.install(&mut device, std::slice::from_ref(&e), 1.0).unwrap();
        for turn in 0..3 {
            let start = Instant::now();
            emission.place(&mut device, [0.0, 0.01], 0.01).unwrap();
            let placed = start.elapsed();
            let asked = emission.ask(&mut device, frame, 4, 6.0, 0).unwrap();
            request.size(&mut device, 2 * asked as usize + 2, label).unwrap();
            emission.fill_asks(&mut device, frame, 4, 6.0, 0, request.handle(), 0).unwrap();
            let ask = start.elapsed() - placed;
            assert!(blocks.build(&mut device, 4, request.handle(), asked, 0, 1 << 14).unwrap());
            surface.install(&mut device, &[], 0, 0, &[]).unwrap();
            surface.cut(&mut device, &blocks, frame).unwrap();
            let stride = CELLS * blocks.nodes;
            value.size(&mut device, 3 * stride as usize, label).unwrap();
            let start = Instant::now();
            emission.release(&mut device, &blocks, &surface, frame, value.handle(), stride).unwrap();
            println!(
                "  measured turn {turn}: {} triangles, {} leaves: place {placed:?}, ask {ask:?}, release {:?}",
                e.face.len(), blocks.leaves, start.elapsed()
            );
        }
    }
}
