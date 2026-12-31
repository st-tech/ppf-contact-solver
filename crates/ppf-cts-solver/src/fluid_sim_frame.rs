// File: crates/ppf-cts-solver/src/fluid_sim_frame.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! `fluid_<frame>.bin`: the air of every fluid sim at one output frame.
//!
//! Little endian, no padding. A 16-byte file header (magic, version, number of
//! sims), a 112-byte header per sim, then per sim its blocks, velocity and
//! pressure. Values are half floats, each times the scale of its
//! channel. The readers are here, in the frontend's `_fluid_sim_.py` and in the
//! add-on.

use half::f16;
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"PPFFLUID";
pub const VERSION: u32 = 2;
/// Cells in a block of 8 x 8 x 8, indexed `x + 8 * (y + 8 * z)`.
pub const BLOCK_CELLS: usize = 512;
/// The levels a block may have: below this, so a shift by one stays defined.
pub const MAX_LEVELS: i32 = 31;
/// The largest magnitude written: rounding one closer to the end of single
/// precision to a half could read back as infinite.
const LARGEST: f32 = 1.7e38;
const FILE_HEADER: usize = 16;
const SIM_HEADER: usize = 112;
/// The coordinates of a block and its four half floats per cell.
const BLOCK_BYTES: usize = 16 + 4 * 2 * BLOCK_CELLS;

/// What the sim's steps since the frame before took, in the header's last words.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Work {
    /// The pressure solve's iterations and relative residual, in the last step and
    /// the largest of any.
    pub last_iterations: u32,
    pub most_iterations: u32,
    pub last_residual: f32,
    pub most_residual: f32,
    /// Steps whose solve ran out of iterations.
    pub cut_short: u32,
    /// Blocks of the whole grid. The file leaves out those of still air.
    pub blocks: u32,
    /// Wall-clock seconds a step, in the mean.
    pub seconds: f32,
}

/// One sim's air at one output frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SimFrame {
    /// The sim's position in the session's list.
    pub sim_index: u32,
    pub origin: [f64; 3],
    /// Edge of the finest cells.
    pub cell: f64,
    pub time: f64,
    /// The air's velocity outside every block.
    pub wind: [f32; 3],
    /// `x, y, z, level`; the lower corner is `origin + xyz * 8 * cell * 2^level`.
    pub blocks: Vec<[i32; 4]>,
    /// Three runs of [`BLOCK_CELLS`] a block, at cell centers: x, then y, then z, in m/s.
    pub velocity: Vec<f32>,
    /// [`BLOCK_CELLS`] values a block, at cell centers, in pascals above the air around.
    pub pressure: Vec<f32>,
    pub work: Work,
}

impl SimFrame {
    /// The channels in file order: name, values, values per cell.
    fn channels(&self) -> [(&'static str, &[f32], usize); 2] {
        [
            ("velocity", &self.velocity, 3),
            ("pressure", &self.pressure, 1),
        ]
    }
}

/// Write `sims` to `path`, through a temporary renamed over it. The blocks may
/// come in any order and are written in the file's, by level, z, y and x.
pub fn write(path: &Path, sims: &[SimFrame]) -> Result<(), String> {
    let refuse = |e: String| format!("{}: {e}", path.display());
    let bytes = encode(sims).map_err(refuse)?;
    ppf_cts_disk::write_atomic(path, bytes).map_err(|e| refuse(e.to_string()))
}

/// Read the file at `path`, refusing anything [`write`] would not have made.
#[cfg(test)]
pub fn read(path: &Path) -> Result<Vec<SimFrame>, String> {
    let bytes = ppf_cts_disk::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Check that the blocks are leaves of one octree: none is there twice, none
/// lies inside another, and two that touch, even at a corner, differ by at most
/// one level.
pub fn check_leaves(blocks: &[[i32; 4]]) -> Result<(), String> {
    if let Some(b) = blocks.iter().find(|b| !(0..MAX_LEVELS).contains(&b[3])) {
        return Err(format!("block {b:?} has a level that is not from 0 to {}", MAX_LEVELS - 1));
    }
    let set: HashSet<[i64; 4]> = blocks.iter().map(|b| b.map(i64::from)).collect();
    if set.len() != blocks.len() {
        return Err("a block is there twice".into());
    }
    let Some(top) = blocks.iter().map(|b| b[3]).max() else {
        return Ok(());
    };
    // The block of level `up` over the place `at` of level `level`, if there.
    let over = |at: [i64; 3], level: i32, up: i32| {
        let s = up - level;
        let b = [at[0] >> s, at[1] >> s, at[2] >> s, i64::from(up)];
        set.contains(&b).then_some(b)
    };
    let wrong = blocks.par_iter().find_map_any(|b| {
        let at = [i64::from(b[0]), i64::from(b[1]), i64::from(b[2])];
        if let Some(o) = (b[3] + 1..=top).find_map(|up| over(at, b[3], up)) {
            return Some(format!("block {b:?} lies inside block {o:?}"));
        }
        (0..27).find_map(|k| {
            let near = [at[0] + k % 3 - 1, at[1] + k / 3 % 3 - 1, at[2] + k / 9 - 1];
            let o = (b[3] + 2..=top).find_map(|up| over(near, b[3], up))?;
            Some(format!("block {b:?} touches block {o:?}, more than one level apart"))
        })
    });
    wrong.map_or(Ok(()), Err)
}

/// The power of two that puts `largest` in `[2^14, 2^15)`, near the top of what
/// a half float holds. Being a power of two, it costs no rounding of its own.
fn scale_for(largest: f32) -> f32 {
    if largest == 0.0 {
        return 1.0;
    }
    let exponent = f64::from(largest).log2().floor() as i32;
    // Kept a normal number; a channel this small then uses less of the range.
    2.0f32.powi((exponent - 14).max(-126))
}

fn encode(sims: &[SimFrame]) -> Result<Vec<u8>, String> {
    let blocks: usize = sims.iter().map(|s| s.blocks.len()).sum();
    let headers = FILE_HEADER + sims.len() * SIM_HEADER;
    let mut out = Vec::with_capacity(headers + blocks * BLOCK_BYTES);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(sims.len() as u32).to_le_bytes());
    let mut offset = headers;
    let mut seen = HashSet::new();
    for sim in sims {
        let what = format!("sim {}", sim.sim_index);
        if !seen.insert(sim.sim_index) {
            return Err(format!("{what} is there twice"));
        }
        header(sim, offset, &mut out).map_err(|e| format!("{what}: {e}"))?;
        offset += sim.blocks.len() * BLOCK_BYTES;
    }
    debug_assert_eq!(out.len(), headers);
    for sim in sims {
        let mut order: Vec<usize> = (0..sim.blocks.len()).collect();
        order.sort_unstable_by_key(|&i| file_order(&sim.blocks[i]));
        for &i in &order {
            for v in sim.blocks[i] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for (_, values, parts) in sim.channels() {
            // Exact, as the scale is a power of two; only the rounding to a
            // half loses anything.
            let scale = scale_for(largest(values));
            let row = parts * BLOCK_CELLS;
            let at = out.len();
            out.resize(at + 2 * values.len(), 0);
            out[at..].par_chunks_exact_mut(2 * row).zip(&order).for_each(|(bytes, &i)| {
                for (b, v) in bytes.chunks_exact_mut(2).zip(&values[i * row..(i + 1) * row]) {
                    b.copy_from_slice(&f16::from_f32(v / scale).to_le_bytes());
                }
            });
        }
    }
    Ok(out)
}

/// The key the file's blocks are sorted by: level, z, y, x.
fn file_order(b: &[i32; 4]) -> [i32; 4] {
    [b[3], b[2], b[1], b[0]]
}

/// The largest magnitude, or a value that is not finite if there is one.
fn largest(values: &[f32]) -> f32 {
    values
        .par_iter()
        .map(|v| if v.is_nan() { f32::INFINITY } else { v.abs() })
        .reduce(|| 0.0, f32::max)
}

fn header(sim: &SimFrame, offset: usize, out: &mut Vec<u8>) -> Result<(), String> {
    let n = sim.blocks.len();
    let numbers = [sim.origin[0], sim.origin[1], sim.origin[2], sim.cell, sim.time];
    if numbers.iter().any(|v| !v.is_finite()) || sim.wind.iter().any(|v| !v.is_finite()) {
        return Err("its origin, cell, time or wind is not finite".into());
    }
    if sim.cell <= 0.0 {
        return Err(format!("its cell is {}", sim.cell));
    }
    check_leaves(&sim.blocks)?;
    let mut scales = [0.0; 2];
    for (scale, (name, values, parts)) in scales.iter_mut().zip(sim.channels()) {
        if values.len() != n * parts * BLOCK_CELLS {
            return Err(format!("{} {name} values for {n} blocks", values.len()));
        }
        let largest = largest(values);
        if !largest.is_finite() {
            return Err(format!("its {name} holds a value that is not finite"));
        }
        if largest > LARGEST {
            return Err(format!("its {name} reaches {largest}, past what the file holds"));
        }
        *scale = scale_for(largest);
    }
    let max_speed = sim
        .velocity
        .par_chunks_exact(3 * BLOCK_CELLS)
        .map(|v| {
            (0..BLOCK_CELLS).fold(0.0f32, |top, i| {
                top.max(v[i].hypot(v[BLOCK_CELLS + i]).hypot(v[2 * BLOCK_CELLS + i]))
            })
        })
        .reduce(|| 0.0, f32::max);
    if !max_speed.is_finite() {
        return Err("its speed is not finite".into());
    }
    let start = out.len();
    out.extend_from_slice(&sim.sim_index.to_le_bytes());
    let count = u32::try_from(n).map_err(|_| format!("{n} blocks are too many"))?;
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&(offset as u64).to_le_bytes());
    for v in numbers {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let maxima = [max_speed, largest(&sim.pressure)];
    for v in sim.wind.into_iter().chain(maxima).chain(scales) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let work = &sim.work;
    if [work.last_residual, work.most_residual, work.seconds].iter().any(|v| !v.is_finite()) {
        return Err("its residual or time is not finite".into());
    }
    out.extend_from_slice(&work.last_iterations.to_le_bytes());
    out.extend_from_slice(&work.most_iterations.to_le_bytes());
    out.extend_from_slice(&work.last_residual.to_le_bytes());
    out.extend_from_slice(&work.most_residual.to_le_bytes());
    out.extend_from_slice(&work.cut_short.to_le_bytes());
    out.extend_from_slice(&work.blocks.to_le_bytes());
    out.extend_from_slice(&work.seconds.to_le_bytes());
    debug_assert_eq!(out.len(), start + SIM_HEADER);
    Ok(())
}

/// The next `N` bytes of `at`, which its caller has checked to hold them.
#[cfg(test)]
fn take<const N: usize>(at: &mut &[u8]) -> [u8; N] {
    let (head, tail) = at.split_at(N);
    *at = tail;
    head.try_into().unwrap()
}

#[cfg(test)]
fn decode(bytes: &[u8]) -> Result<Vec<SimFrame>, String> {
    if bytes.len() < FILE_HEADER {
        return Err(format!("{} bytes is too short for a fluid frame", bytes.len()));
    }
    let mut at = bytes;
    if &take::<8>(&mut at) != MAGIC {
        return Err("this is not a fluid frame".into());
    }
    let version = u32::from_le_bytes(take(&mut at));
    if version != VERSION {
        return Err(format!(
            "version {version} of the fluid frame, but this reads {VERSION}: run the scene again"
        ));
    }
    let n_sims = u32::from_le_bytes(take(&mut at)) as usize;
    if at.len() / SIM_HEADER < n_sims {
        return Err(format!("cut short in the headers of its {n_sims} sims"));
    }
    let (mut headers, mut payload) = at.split_at(n_sims * SIM_HEADER);
    let mut out: Vec<SimFrame> = Vec::with_capacity(n_sims);
    for _ in 0..n_sims {
        let sim_index = u32::from_le_bytes(take(&mut headers));
        let what = format!("sim {sim_index}");
        if out.iter().any(|s| s.sim_index == sim_index) {
            return Err(format!("{what} is there twice"));
        }
        let n = u32::from_le_bytes(take(&mut headers)) as usize;
        let offset = u64::from_le_bytes(take(&mut headers));
        let expected = (bytes.len() - payload.len()) as u64;
        if offset != expected {
            return Err(format!("{what}: its data starts at {offset}, not {expected}"));
        }
        let origin = [(); 3].map(|()| f64::from_le_bytes(take(&mut headers)));
        let cell = f64::from_le_bytes(take(&mut headers));
        let time = f64::from_le_bytes(take(&mut headers));
        let wind = [(); 3].map(|()| f32::from_le_bytes(take(&mut headers)));
        let maxima = [(); 2].map(|()| f32::from_le_bytes(take(&mut headers)));
        let scales = [(); 2].map(|()| f32::from_le_bytes(take(&mut headers)));
        let work = Work {
            last_iterations: u32::from_le_bytes(take(&mut headers)),
            most_iterations: u32::from_le_bytes(take(&mut headers)),
            last_residual: f32::from_le_bytes(take(&mut headers)),
            most_residual: f32::from_le_bytes(take(&mut headers)),
            cut_short: u32::from_le_bytes(take(&mut headers)),
            blocks: u32::from_le_bytes(take(&mut headers)),
            seconds: f32::from_le_bytes(take(&mut headers)),
        };
        let finite = origin.iter().chain([&cell, &time]).all(|v| v.is_finite())
            && wind.iter().chain(&maxima).chain(&scales).all(|v| v.is_finite())
            && [work.last_residual, work.most_residual, work.seconds].iter().all(|v| v.is_finite());
        if !finite || cell <= 0.0 || scales.iter().any(|&s| s <= 0.0) {
            return Err(format!("{what}: its header holds a value that cannot be"));
        }
        if payload.len() / BLOCK_BYTES < n {
            return Err(format!("{what}: its data is cut short"));
        }
        let blocks: Vec<[i32; 4]> = (0..n)
            .map(|_| [(); 4].map(|()| i32::from_le_bytes(take(&mut payload))))
            .collect();
        check_leaves(&blocks).map_err(|e| format!("{what}: {e}"))?;
        if !blocks.is_sorted_by_key(file_order) {
            return Err(format!("{what}: its blocks are not in order"));
        }
        let mut channel = |parts: usize, scale: f32| -> Vec<f32> {
            let (head, tail) = payload.split_at(2 * n * parts * BLOCK_CELLS);
            payload = tail;
            head.par_chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32() * scale)
                .collect()
        };
        let velocity = channel(3, scales[0]);
        let pressure = channel(1, scales[1]);
        let sim = SimFrame {
            sim_index, origin, cell, time, wind, blocks, velocity, pressure, work,
        };
        if let Some(c) = sim.channels().iter().find(|c| !largest(c.1).is_finite()) {
            return Err(format!("{what}: its {} holds a value that is not finite", c.0));
        }
        out.push(sim);
    }
    if !payload.is_empty() {
        return Err(format!("{} bytes past the end of its last sim", payload.len()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/fluid_sim/fluid_frame.bin")
    }

    /// Channels that are linear in space and exact in a half float, over the
    /// given blocks. `frontend/tests/_fluid_sim_.py` knows the same formulas.
    fn linear(sim_index: u32, blocks: &[[i32; 4]]) -> SimFrame {
        let mut out = SimFrame {
            sim_index,
            origin: [-1.0, 0.5, 2.0],
            cell: 0.25,
            time: 1.5,
            wind: [0.5, 0.0, -0.25],
            blocks: blocks.to_vec(),
            ..SimFrame::default()
        };
        for b in blocks {
            let h = 0.25 * f64::from(1 << b[3]);
            let mut velocity = [const { Vec::new() }; 3];
            for i in 0..BLOCK_CELLS {
                let c = [i % 8, i / 8 % 8, i / 64];
                let p: [f64; 3] = std::array::from_fn(|a| {
                    out.origin[a] + (f64::from(b[a]) * 8.0 + c[a] as f64 + 0.5) * h
                });
                out.pressure.push((-p[0] - 4.0 * p[2]) as f32);
                for (v, x) in velocity.iter_mut().zip([p[1], -p[0], 0.5 * p[2]]) {
                    v.push(x as f32);
                }
            }
            out.velocity.extend(velocity.concat());
        }
        out
    }

    /// A coarse block beside fine ones, in the file's order, and an empty sim.
    fn sample() -> Vec<SimFrame> {
        let blocks = [[2, 0, 0, 0], [2, 1, 0, 0], [2, 0, 1, 0], [2, 1, 1, 0], [0, 0, 0, 1]];
        let work = Work {
            last_iterations: 5, most_iterations: 200, last_residual: 0.5, most_residual: 0.75,
            cut_short: 3, blocks: 64, seconds: 0.125,
        };
        vec![SimFrame { work, ..linear(0, &blocks) }, linear(2, &[])]
    }

    #[test]
    fn the_checked_in_frame_is_what_this_writes() {
        let bytes = ppf_cts_disk::read(fixture()).unwrap();
        assert!(encode(&sample()).unwrap() == bytes, "run write_the_checked_in_frame");
        assert_eq!(read(&fixture()).unwrap(), sample());
    }

    /// Makes the file the frontend's test reads, after a change of the format.
    #[test]
    #[ignore = "writes into the source tree"]
    fn write_the_checked_in_frame() {
        write(&fixture(), &sample()).unwrap();
    }

    #[test]
    fn the_layout_is_the_documented_one() {
        let bytes = encode(&sample()).unwrap();
        assert_eq!(bytes.len(), 16 + 2 * 112 + 5 * (16 + 4 * 1024));
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let float = |at: usize| f32::from_bits(word(at));
        assert_eq!([word(8), word(12)], [2, 2]);
        assert_eq!([word(16), word(20), word(24), word(28)], [0, 5, 240, 0]);
        assert_eq!(f64::from_le_bytes(bytes[56..64].try_into().unwrap()), 0.25);
        assert_eq!([float(72), float(76), float(80)], [0.5, 0.0, -0.25]);
        // Pressure is -x - 4 z, largest at the last cell of the fine blocks.
        assert_eq!(float(88), 28.375);
        assert_eq!(float(96), 2.0f32.powi(4 - 14));
        assert_eq!([word(100), word(104), word(116), word(120)], [5, 200, 3, 64]);
        assert_eq!([float(108), float(112), float(124)], [0.5, 0.75, 0.125]);
        // The second sim's data starts where the first's ends.
        assert_eq!(word(128 + 8) as usize, bytes.len());
    }

    #[test]
    fn a_frame_keeps_eleven_bits_whatever_its_range() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fluid_3.bin");
        let mut sim = linear(1, &[[0, 0, 0, 0], [-1, -4, 9, 0]]);
        let mut x = 1u32;
        let mut noise = |size: f32| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x as f32 / u32::MAX as f32 - 0.5) * size
        };
        sim.velocity.iter_mut().for_each(|v| *v = noise(1e-12));
        sim.pressure.iter_mut().for_each(|v| *v = noise(1e9));
        write(&path, std::slice::from_ref(&sim)).unwrap();
        let back = read(&path).unwrap().remove(0);
        // The writer orders by level, z, y, x: here as given.
        assert_eq!(back.blocks, sim.blocks);
        for (a, b) in sim.channels().into_iter().zip(back.channels()) {
            let floor = largest(a.1) * 2.0f32.powi(-29);
            for (v, w) in a.1.iter().zip(b.1) {
                assert!((v - w).abs() <= v.abs() * 2.0f32.powi(-11) + floor, "{}: {v} {w}", a.0);
            }
        }
        let left = ppf_cts_disk::read_dir(dir.path()).unwrap().count();
        assert_eq!(left, 1, "a temporary was left behind");
    }

    #[test]
    fn blocks_in_any_order_are_written_in_the_files() {
        let sorted = sample().remove(0);
        let mut shuffled = linear(0, &[4, 2, 0, 3, 1].map(|i| sorted.blocks[i]));
        shuffled.work = sorted.work;
        assert!(encode(&[shuffled]).unwrap() == encode(&[sorted]).unwrap());
    }

    #[test]
    fn no_sims_and_channels_of_zeros_and_tiny_values_round_trip() {
        assert_eq!(decode(&encode(&[]).unwrap()).unwrap(), []);
        let mut sim = linear(0, &[[0, 0, 0, 0]]);
        sim.velocity.fill(0.0);
        sim.pressure.fill(-LARGEST);
        let back = decode(&encode(std::slice::from_ref(&sim)).unwrap()).unwrap().remove(0);
        assert_eq!(back.velocity[0], 0.0);
        assert!((back.pressure[0] / LARGEST + 1.0).abs() < 1e-3);
        sim.pressure.fill(f32::MIN_POSITIVE);
        let back = decode(&encode(std::slice::from_ref(&sim)).unwrap()).unwrap().remove(0);
        assert_eq!(back.pressure[0], f32::MIN_POSITIVE);
    }

    #[test]
    fn a_frame_that_cannot_be_is_not_written() {
        let refused = |change: &dyn Fn(&mut SimFrame), part: &str| {
            let mut sim = sample().remove(0);
            change(&mut sim);
            let error = encode(&[sim]).unwrap_err();
            assert!(error.contains(part) && error.contains("sim 0"), "{part:?}: {error}");
        };
        refused(&|s| s.velocity[7] = f32::INFINITY, "velocity");
        refused(&|s| s.pressure[7] = f32::NAN, "pressure");
        refused(&|s| s.pressure[7] = f32::MIN, "pressure");
        refused(&|s| s.velocity.truncate(5), "velocity");
        refused(&|s| s.wind[1] = f32::NAN, "wind");
        refused(&|s| s.cell = 0.0, "cell");
        refused(&|s| s.blocks[1] = s.blocks[0], "twice");
        refused(&|s| s.blocks[0] = [1, 1, 1, 0], "inside");
        refused(&|s| s.blocks[0][3] = -1, "level");
        let twice = [linear(4, &[]), linear(4, &[])];
        assert!(encode(&twice).unwrap_err().contains("sim 4 is there twice"));
    }

    #[test]
    fn blocks_that_touch_differ_by_one_level_at_most() {
        // A level-2 block covers 0..4 of the finest; its neighbor at 4 must not
        // be of level 0, by a face, an edge or a corner.
        for near in [[4, 0, 0, 0], [4, 4, 1, 0], [-1, -1, -1, 0]] {
            let error = check_leaves(&[[0, 0, 0, 2], near]).unwrap_err();
            assert!(error.contains("more than one level apart"), "{error}");
        }
        let graded = [[0, 0, 0, 2], [6, 0, 0, 0], [2, 0, 0, 1], [-1, -1, -1, 1]];
        assert_eq!(check_leaves(&graded), Ok(()));
    }

    #[test]
    fn a_damaged_file_is_refused() {
        let good = encode(&sample()).unwrap();
        let refused = |at: usize, with: &[u8], part: &str| {
            let mut bytes = good.clone();
            bytes[at..at + with.len()].copy_from_slice(with);
            let error = decode(&bytes).unwrap_err();
            assert!(error.contains(part), "{part:?}: {error}");
        };
        refused(0, b"X", "not a fluid frame");
        refused(8, &[1], "version 1");
        refused(12, &[255; 4], "cut short in the headers");
        refused(20, &[6], "cut short");
        refused(24, &[0], "starts at");
        refused(56, &0.0f64.to_le_bytes(), "header");
        refused(92, &0.0f32.to_le_bytes(), "header");
        refused(128, &[0], "sim 0 is there twice");
        refused(240 + 8, &[2], "not in order");
        refused(240 + 5 * 16, &[0, 0x7c], "velocity");
        for n in [0, 15, 100, 300, good.len() - 1] {
            assert!(decode(&good[..n]).is_err(), "{n} bytes were taken");
        }
        let mut long = good.clone();
        long.push(0);
        assert!(decode(&long).unwrap_err().contains("past the end"));
    }
}
