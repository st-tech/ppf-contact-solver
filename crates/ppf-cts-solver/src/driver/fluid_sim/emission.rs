// File: fluid_sim/emission.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The emitters of one sim. `fluid_emit.kernel.cpp` says which cells one fills.
//!
//! The host moves an emitter's transform and nothing else: its vertices are placed
//! and its cells found on the device.

use ppf_cts_compute::{AllocLabel, Buffer, Device, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::super::scan::ScanScratch;
use super::blocks::Blocks;
use super::surface::{Frame, Surface};
use crate::fluid_sim::Emitter;

/// Row-major 3x4.
type Affine = [f64; 12];

const REGION: &str = "fluid.emit";

#[derive(Debug)]
struct Source {
    emitter: Emitter,
    /// The corners of the mesh's own box.
    corners: [[f64; 3]; 8],
    local: Buffer<f32>,
    triangle: Buffer<u32>,
    placed: Buffer<f32>,
    transform: Buffer<f32>,
    state: Buffer<f32>,
    asks: Buffer<u32>,
    /// Where the box's corners are now, and where they were when the tree was last
    /// built, for an emitter that is on.
    now: Option<[[f64; 3]; 8]>,
    built: Option<[[f64; 3]; 8]>,
    asked: u32,
}

#[derive(Debug, Default)]
pub struct Emission {
    /// Solver units to a scene unit.
    scale: f64,
    source: Vec<Source>,
    scan: ScanScratch,
}

fn apply(m: &Affine, p: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| m[4 * k] * p[0] + m[4 * k + 1] * p[1] + m[4 * k + 2] * p[2] + m[4 * k + 3])
}

/// The corners of the mesh's own box.
fn corners(emitter: &Emitter) -> [[f64; 3]; 8] {
    let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for v in &emitter.vert {
        for k in 0..3 {
            low[k] = low[k].min(f64::from(v[k]));
            high[k] = high[k].max(f64::from(v[k]));
        }
    }
    std::array::from_fn(|c| [0, 1, 2].map(|k| if c >> k & 1 == 0 { low[k] } else { high[k] }))
}

/// Where the emitter is at `time`: straight between its samples, and still before
/// the first and after the last.
fn transform_at(emitter: &Emitter, time: f64) -> Affine {
    let last = emitter.transform.len() - 1;
    let at = ((time - emitter.t0) / emitter.dt).clamp(0.0, last as f64);
    let low = (at.floor() as usize).min(last);
    let (a, b) = (&emitter.transform[low], &emitter.transform[(low + 1).min(last)]);
    let part = at - low as f64;
    std::array::from_fn(|k| f64::from(a[k]) + part * (f64::from(b[k]) - f64::from(a[k])))
}

/// `v` turned as `at` turns the emitter's own axes, at the length it had: the
/// object's scale sizes the opening and does not change the speed.
fn along(at: &Affine, v: [f64; 3]) -> [f64; 3] {
    let length = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let w: [f64; 3] = std::array::from_fn(|k| (0..3).map(|j| at[4 * k + j] * v[j]).sum());
    let n = length(w);
    if n == 0.0 {
        return [0.0; 3];
    }
    w.map(|x| x * length(v) / n)
}

/// The velocity at a place in the world of what goes from `from` to `to` in `dt`,
/// as a linear map and an offset. A flat transform has no inverse. Its smallest
/// answer is taken, which is exact on the plane it maps to.
fn motion(from: &Affine, to: &Affine, dt: f64) -> Affine {
    let m = |i: usize, j: usize| from[4 * i + j];
    let rate: Affine = std::array::from_fn(|k| (to[k] - from[k]) / dt);
    // (M^T M + tiny)^-1 M^T.
    let mut s = [[0.0f64; 3]; 3];
    for (i, row) in s.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| m(k, i) * m(k, j)).sum();
        }
    }
    let size = s[0][0] + s[1][1] + s[2][2];
    if size == 0.0 {
        let mut out = [0.0; 12];
        for k in 0..3 {
            out[4 * k + 3] = rate[4 * k + 3];
        }
        return out;
    }
    for (k, row) in s.iter_mut().enumerate() {
        row[k] += 1.0e-10 * size;
    }
    let minor = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        s[a][c] * s[b][d] - s[a][d] * s[b][c]
    };
    let det: f64 = (0..3).map(|j| s[0][j] * minor(0, j)).sum();
    let inverse = |i: usize, j: usize| -> f64 {
        (0..3).map(|k| minor(k, i) / det * m(j, k)).sum()
    };
    let mut out = [0.0; 12];
    for i in 0..3 {
        for j in 0..3 {
            out[4 * i + j] = (0..3).map(|k| rate[4 * i + k] * inverse(k, j)).sum();
        }
        out[4 * i + 3] =
            rate[4 * i + 3] - (0..3).map(|j| out[4 * i + j] * from[4 * j + 3]).sum::<f64>();
    }
    out
}

impl Emission {
    /// Take the sim's emitters, which are in scene units. `scale` is World Scaling.
    pub fn install(
        &mut self,
        device: &mut impl Device,
        emitters: &[Emitter],
        scale: f64,
    ) -> Result<(), Fault> {
        let label = AllocLabel("fluid.emit");
        self.scale = scale;
        self.source.clear();
        for emitter in emitters {
            let mut source = Source {
                emitter: emitter.clone(),
                corners: corners(emitter),
                local: Buffer::default(),
                triangle: Buffer::default(),
                placed: Buffer::default(),
                transform: Buffer::default(),
                state: Buffer::default(),
                asks: Buffer::default(),
                now: None,
                built: None,
                asked: 0,
            };
            source.local.size(device, 3 * emitter.vert.len(), label)?;
            source.local.write(device, 0, emitter.vert.as_flattened())?;
            source.triangle.size(device, 3 * emitter.face.len(), label)?;
            source.triangle.write(device, 0, emitter.face.as_flattened())?;
            source.placed.size(device, 3 * emitter.vert.len(), label)?;
            source.asks.size(device, emitter.face.len() + 1, label)?;
            source.transform.size(device, 12, label)?;
            source.state.size(device, 18, label)?;
            self.source.push(source);
        }
        Ok(())
    }

    /// Put each emitter that is on between the scene's times `clock` where it is at
    /// the first of them. The solver takes `dt` from one to the other.
    ///
    /// # Safety
    /// The device must be the one [`Self::install`] was given.
    pub unsafe fn place<D: Device>(
        &mut self, device: &mut D, clock: [f64; 2], dt: f64,
    ) -> Result<(), Fault> {
        let [time, until] = clock;
        for source in &mut self.source {
            let e = &source.emitter;
            if until <= e.start || (e.end >= 0.0 && time >= e.end) {
                (source.now, source.built) = (None, None);
                continue;
            }
            let scaled = |time: f64| transform_at(e, time).map(|v| v * self.scale);
            let from = scaled(time);
            let corners = source.corners.map(|p| apply(&from, p));
            let mut state = [0.0f32; 18];
            for k in 0..3 {
                let along = corners.map(|p| p[k]);
                state[k] = along.into_iter().fold(f64::INFINITY, f64::min) as f32;
                state[3 + k] = along.into_iter().fold(f64::NEG_INFINITY, f64::max) as f32;
            }
            let mut moves = motion(&from, &scaled(until), dt);
            let mut own = e.velocity.map(f64::from);
            if e.follow {
                own = along(&from, own);
            }
            for k in 0..3 {
                moves[4 * k + 3] += own[k] * self.scale;
            }
            for (to, from) in state[6..18].iter_mut().zip(moves) {
                *to = from as f32;
            }
            source.state.write(device, 0, &state)?;
            source.transform.write(device, 0, &from.map(|v| v as f32))?;
            launch!(device, REGION, e.vert.len() as u32, FluidEmitPlaceArgs {
                local: source.local.handle(), transform: source.transform.handle(),
                placed: source.placed.handle(),
            });
            source.now = Some(corners);
        }
        Ok(())
    }

    /// The box of everywhere the emitters go, in the solver's units.
    pub fn reach(emitters: &[Emitter], scale: f64) -> Option<([f32; 3], [f32; 3])> {
        let mut bounds: Option<([f32; 3], [f32; 3])> = None;
        for e in emitters {
            let corners = corners(e);
            for m in &e.transform {
                let m = m.map(|v| f64::from(v) * scale);
                for p in corners {
                    let x = apply(&m, p).map(|v| v as f32);
                    let (low, high) = match bounds {
                        Some(bounds) => bounds,
                        None => (x, x),
                    };
                    bounds = Some((
                        [0, 1, 2].map(|k| low[k].min(x[k])),
                        [0, 1, 2].map(|k| high[k].max(x[k])),
                    ));
                }
            }
        }
        bounds
    }

    /// Where each emitter was when the tree was built, for a checkpoint: a run that
    /// goes on must build its next tree in the same step.
    pub fn built(&self) -> Vec<Option<[[f64; 3]; 8]>> {
        self.source.iter().map(|source| source.built).collect()
    }

    /// Take back what [`Self::built`] gave. False when it is of other emitters.
    pub fn restore(&mut self, built: &[Option<[[f64; 3]; 8]>]) -> bool {
        for (source, built) in self.source.iter_mut().zip(built) {
            source.built = *built;
        }
        built.len() == self.source.len()
    }

    /// Whether an emitter was turned on since the tree was built, or went further
    /// than `drift` from where it was then.
    pub fn left_the_tree(&self, drift: f32) -> bool {
        self.source.iter().any(|source| match (&source.now, &source.built) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(now), Some(built)) => now
                .as_flattened()
                .iter()
                .zip(built.as_flattened())
                .any(|(a, b)| (a - b).abs() >= f64::from(drift)),
        })
    }

    /// Count the blocks of level `scale` the emitters need, `margin` finest cells
    /// around their faces, for a tree about to be built.
    ///
    /// # Safety
    /// As [`Self::place`], which must have run for this step.
    pub unsafe fn ask<D: Device>(
        &mut self, device: &mut D, frame: Frame, top: u32, margin: f32,
        scale: u32,
    ) -> Result<u32, Fault> {
        let [origin_x, origin_y, origin_z] = frame.origin;
        let mut total = 0;
        for source in &mut self.source {
            source.asked = 0;
            source.built = source.now;
            if source.now.is_none() {
                continue;
            }
            let triangles = source.emitter.face.len() as u32;
            launch!(device, REGION, triangles, FluidWideAskCountArgs {
                triangle: source.triangle.handle(), pose: source.placed.handle(),
                asks: source.asks.handle(), origin_x, origin_y, origin_z, cell: frame.cell,
                margin, top, scale,
            });
            self.scan.exclusive(device, REGION, source.asks.handle(), triangles)?;
            source.asked = source.asks.read_one(device, triangles as usize)?;
            total += source.asked;
        }
        Ok(total)
    }

    /// Write what [`Self::ask`] counted from slot `first` of the requests on.
    ///
    /// # Safety
    /// As [`Self::ask`]. `request` must have room for the counted blocks.
    pub unsafe fn fill_asks<D: Device>(
        &self, device: &mut D, frame: Frame, top: u32, margin: f32,
        scale: u32, request: Handle, mut first: u32,
    ) -> Result<(), Fault> {
        let [origin_x, origin_y, origin_z] = frame.origin;
        for source in self.source.iter().filter(|source| source.asked > 0) {
            let triangles = source.emitter.face.len() as u32;
            launch!(device, REGION, triangles, FluidWideAskFillArgs {
                triangle: source.triangle.handle(), pose: source.placed.handle(),
                asks: source.asks.handle(), request, first, origin_x, origin_y, origin_z,
                cell: frame.cell, margin, top, scale,
            });
            first += source.asked;
        }
        Ok(())
    }

    /// Blow the air in the cells the emitters are in.
    ///
    /// # Safety
    /// `surface` must have been cut on `blocks`, and `value` hold the velocity of
    /// `stride` cells for them.
    pub unsafe fn release<D: Device>(
        &self, device: &mut D, blocks: &Blocks, surface: &Surface, frame: Frame, value: Handle,
        stride: u32,
    ) -> Result<(), Fault> {
        let [origin_x, origin_y, origin_z] = frame.origin;
        for source in self.source.iter().filter(|source| source.now.is_some()) {
            launch!(device, REGION, blocks.leaves, FluidEmitNodeArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), word: surface.word.handle(),
                cut: surface.cut.handle(), cut_face: surface.cut_face.handle(),
                face_record: surface.face_record.handle(), run: surface.run.handle(),
                hit_place: surface.hit_place.handle(), triangle: source.triangle.handle(),
                placed: source.placed.handle(), state: source.state.handle(), value,
                triangles: source.emitter.face.len() as u32, stride,
                origin_x, origin_y, origin_z, size: frame.cell,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_motion_of_a_transform_is_its_points_velocity() {
        // Mirrored, sheared and flat, each going to somewhere else.
        let to: Affine = [0.9, -0.4, 0.1, 1.0, 0.4, 1.1, 0.0, 2.0, 0.2, 0.0, 0.8, -1.0];
        for from in [
            [-1.0, 0.2, 0.0, 0.5, 0.0, 1.0, 0.3, 1.5, 0.0, 0.0, 1.2, -1.0],
            [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 1.5, 0.0, 0.5, 0.0, -1.0],
        ] {
            let field = motion(&from, &to, 0.1);
            for p in [[0.0; 3], [1.0, 0.0, 0.0], [0.3, -0.7, 0.0]] {
                let (a, b) = (apply(&from, p), apply(&to, p));
                let v = apply(&field, a);
                for k in 0..3 {
                    assert!((v[k] - (b[k] - a[k]) / 0.1).abs() < 1e-6, "{v:?} at {p:?}");
                }
            }
        }
    }

    #[test]
    fn a_transform_is_straight_between_samples_and_still_outside() {
        let at = |x: f32| [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let emitter = Emitter {
            name: "e".into(), vert: vec![], face: vec![], transform: vec![at(0.0), at(1.0), at(4.0)],
            t0: 0.5, dt: 0.25, velocity: [0.0; 3], follow: false, start: 0.0,
            end: -1.0,
        };
        for (time, x) in [(0.0, 0.0), (0.5, 0.0), (0.625, 0.5), (0.75, 1.0), (0.875, 2.5), (9.0, 4.0)] {
            assert!((transform_at(&emitter, time)[3] - x).abs() < 1e-12, "at {time}");
        }
    }
}
