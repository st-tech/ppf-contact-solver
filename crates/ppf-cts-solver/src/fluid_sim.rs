// File: crates/ppf-cts-solver/src/fluid_sim.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The Fluid Simulator's session inputs, read from `<session>/bin/fluid_sim/`:
//! the settings of each sim, its emitters, and the sim every vertex takes part
//! in. The frontend's `_fluid_sim_.py` writes them.
//!
//! Everything is checked here, so a malformed file stops the run at load with
//! the file and the entry named. Lengths are scene units, before World Scaling.

use ppf_cts_disk::PathExt as _;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// The directory under the session holding the files.
pub const SIM_DIR: &str = "bin/fluid_sim";
/// The manifest inside it.
pub const MANIFEST: &str = "fluid_sim.toml";
/// The manifest format this solver reads.
pub const MANIFEST_VERSION: u32 = 2;
/// The sim index of a vertex that takes part in no sim.
pub const NO_SIM: u32 = u32::MAX;
/// `max_cells` is held between one block of 8^3 and what a 32-bit index counts.
pub const MIN_MAX_CELLS: u32 = 512;
pub const MAX_MAX_CELLS: u32 = 2_000_000_000;
/// Fewer would not cover what a trace beside a surface reads, and the way the
/// surface goes between two grids.
pub const MIN_SURFACE_CELLS: u32 = 3;
pub const MAX_SURFACE_CELLS: u32 = 64;
/// As many cell sizes as a tree can hold.
pub const MAX_LEVELS: u32 = 11;
pub const MAX_REBUILD_EVERY: u32 = 100;
pub const MAX_ITERATIONS: u32 = 10_000;
/// A residual under this is lost in single precision's rounding.
pub const MIN_RESIDUAL: f64 = 1.0e-6;
pub const MAX_RESIDUAL: f64 = 0.1;
pub const MAX_SWEEPS: u32 = 16;

/// A closed mesh that blows the air inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct Emitter {
    pub name: String,
    /// Vertices in the emitter's own coordinates.
    pub vert: Vec<[f32; 3]>,
    /// Closed: every edge is walked as often one way as the other.
    pub face: Vec<[u32; 3]>,
    /// Object to world, row-major 3x4, one per sample, at `t0 + k * dt`.
    pub transform: Vec<[f32; 12]>,
    pub t0: f64,
    pub dt: f64,
    pub velocity: [f32; 3],
    /// The velocity is in the emitter's own axes and turns with it.
    pub follow: bool,
    pub start: f64,
    /// Negative when it never stops.
    pub end: f64,
}

/// One sim.
#[derive(Debug, Clone, PartialEq)]
pub struct SimSettings {
    pub name: String,
    /// Edge of the finest cells.
    pub cell_size: f64,
    pub max_cells: u32,
    pub air_density: f32,
    pub wind: [f32; 3],
    pub vorticity: f32,
    /// How readily the flow gets finer cells: 4 is about one size finer.
    pub detail: f32,
    /// Finest cells kept on each side of a surface.
    pub surface_cells: u32,
    /// Cell sizes the grid may use, each twice the one before.
    pub levels: u32,
    /// Steps between two looks at where the flow needs cells.
    pub rebuild_every: u32,
    /// The pressure solve ends after this many iterations,
    pub max_iterations: u32,
    /// or when its residual is this part of the right side,
    pub residual: f32,
    /// or this many meters a second still flow into a cell in the mean, 0 for never.
    pub residual_speed: f32,
    /// Smoothing sweeps on each level of its cycle.
    pub sweeps: u32,
    /// Whether running out of iterations ends the run.
    pub stop_unsolved: bool,
    /// Whether the air pushes the objects, which move the air either way.
    pub two_way: bool,
    pub emitters: Vec<Emitter>,
}

/// Everything the Fluid Simulator needs of the session, checked.
#[derive(Debug, Clone, PartialEq)]
pub struct FluidSimData {
    /// Per solver vertex, the index of its sim or [`NO_SIM`].
    pub vertex_sim: Vec<u32>,
    /// The same per vertex of the static collision mesh.
    pub collision_vertex_sim: Vec<u32>,
    /// Per solver vertex, how thick one strand of its rod is, 0 off the rods. In
    /// meters like a material's settings, not in scene units.
    pub strand_diameter: Vec<f32>,
    pub sims: Vec<SimSettings>,
}

impl FluidSimData {
    /// One line for the log.
    pub fn describe(&self) -> String {
        let sims: Vec<String> = self
            .sims
            .iter()
            .enumerate()
            .map(|(i, sim)| {
                let of = |v: &[u32]| v.iter().filter(|&&s| s as usize == i).count();
                format!(
                    "{:?} with cells of {} m, {} emitter(s), {} solved and {} static vertices",
                    sim.name,
                    sim.cell_size,
                    sim.emitters.len(),
                    of(&self.vertex_sim),
                    of(&self.collision_vertex_sim)
                )
            })
            .collect();
        format!("fluid simulator: {}", sims.join("; "))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    vertex_sim: String,
    collision_vertex_sim: String,
    strand_diameter: String,
    #[serde(default)]
    sim: Vec<ManifestSim>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestSim {
    name: String,
    cell_size: f64,
    max_cells: u32,
    air_density: f64,
    wind: [f64; 3],
    vorticity: f64,
    detail: f64,
    surface_cells: u32,
    levels: u32,
    rebuild_every: u32,
    max_iterations: u32,
    residual: f64,
    residual_speed: f64,
    sweeps: u32,
    stop_unsolved: bool,
    two_way: bool,
    #[serde(default)]
    emitter: Vec<ManifestEmitter>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestEmitter {
    name: String,
    vert: String,
    face: String,
    transform: String,
    samples: usize,
    t0: f64,
    dt: f64,
    velocity: [f64; 3],
    #[serde(default)]
    follow: bool,
    start: f64,
    end: f64,
}

/// Read and check the fluid sims of the session at `session`, for a scene of
/// `n_vert` solver vertices and `n_collision_vert` static collision-mesh
/// vertices. `Ok(None)` when the session has no fluid sim.
pub fn load(
    session: &str,
    n_vert: usize,
    n_collision_vert: usize,
) -> Result<Option<FluidSimData>, String> {
    load_dir(&Path::new(session).join(SIM_DIR), n_vert, n_collision_vert)
}

/// [`load`], from the directory itself.
pub fn load_dir(
    dir: &Path,
    n_vert: usize,
    n_collision_vert: usize,
) -> Result<Option<FluidSimData>, String> {
    if !dir.disk_exists() {
        return Ok(None);
    }
    let path = dir.join(MANIFEST);
    let text =
        ppf_cts_disk::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let manifest: Manifest =
        toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let refuse = |e: String| format!("{}: {e}", path.display());
    if manifest.version != MANIFEST_VERSION {
        return Err(refuse(format!(
            "version {} but this solver reads version {MANIFEST_VERSION}; rebuild the scene \
             with the frontend that ships with this solver",
            manifest.version
        )));
    }
    if manifest.sim.is_empty() {
        return Err(refuse("it names no sim".into()));
    }
    let mut sims = Vec::with_capacity(manifest.sim.len());
    let mut names = HashSet::new();
    for (index, entry) in manifest.sim.iter().enumerate() {
        if entry.name.trim().is_empty() {
            return Err(refuse(format!("sim {index} has an empty name")));
        }
        if !names.insert(entry.name.as_str()) {
            return Err(refuse(format!("two sims are named {:?}", entry.name)));
        }
        sims.push(read_sim(dir, entry).map_err(|e| refuse(format!("sim {:?}: {e}", entry.name)))?);
    }
    let vertex_sim = read_vertex_sim(dir, &manifest.vertex_sim, n_vert, sims.len(), "solver")
        .map_err(|e| refuse(format!("vertex_sim: {e}")))?;
    let collision_vertex_sim = read_vertex_sim(
        dir,
        &manifest.collision_vertex_sim,
        n_collision_vert,
        sims.len(),
        "collision-mesh",
    )
    .map_err(|e| refuse(format!("collision_vertex_sim: {e}")))?;
    let strand_diameter = read_strand_diameter(dir, &manifest.strand_diameter, n_vert)
        .map_err(|e| refuse(format!("strand_diameter: {e}")))?;
    Ok(Some(FluidSimData { vertex_sim, collision_vertex_sim, strand_diameter, sims }))
}

fn read_sim(dir: &Path, entry: &ManifestSim) -> Result<SimSettings, String> {
    if !(MIN_MAX_CELLS..=MAX_MAX_CELLS).contains(&entry.max_cells) {
        return Err(format!(
            "max_cells is {}, not from {MIN_MAX_CELLS} to {MAX_MAX_CELLS}",
            entry.max_cells
        ));
    }
    for (what, value, range) in [
        ("surface_cells", entry.surface_cells, MIN_SURFACE_CELLS..=MAX_SURFACE_CELLS),
        ("levels", entry.levels, 1..=MAX_LEVELS),
        ("rebuild_every", entry.rebuild_every, 1..=MAX_REBUILD_EVERY),
        ("max_iterations", entry.max_iterations, 1..=MAX_ITERATIONS),
        ("sweeps", entry.sweeps, 1..=MAX_SWEEPS),
    ] {
        if !range.contains(&value) {
            return Err(format!("{what} is {value}, not from {} to {}", range.start(), range.end()));
        }
    }
    // The cell is kept in double, but it must survive single precision.
    positive("cell_size", entry.cell_size)?;
    let vorticity = at_least_zero("vorticity", entry.vorticity)?;
    if vorticity > 1.0 {
        return Err(format!("vorticity is {vorticity}, more than 1"));
    }
    let mut emitters = Vec::with_capacity(entry.emitter.len());
    let mut names = HashSet::new();
    for (index, e) in entry.emitter.iter().enumerate() {
        if e.name.trim().is_empty() {
            return Err(format!("emitter {index} has an empty name"));
        }
        if !names.insert(e.name.as_str()) {
            return Err(format!("two emitters are named {:?}", e.name));
        }
        emitters.push(read_emitter(dir, e).map_err(|m| format!("emitter {:?}: {m}", e.name))?);
    }
    Ok(SimSettings {
        name: entry.name.clone(),
        cell_size: entry.cell_size,
        max_cells: entry.max_cells,
        air_density: positive("air_density", entry.air_density)?,
        wind: vector("wind", entry.wind)?,
        vorticity,
        detail: within("detail", entry.detail, 0.1, 10.0)?,
        surface_cells: entry.surface_cells,
        levels: entry.levels,
        rebuild_every: entry.rebuild_every,
        max_iterations: entry.max_iterations,
        residual: within("residual", entry.residual, MIN_RESIDUAL, MAX_RESIDUAL)?,
        residual_speed: at_least_zero("residual_speed", entry.residual_speed)?,
        sweeps: entry.sweeps,
        stop_unsolved: entry.stop_unsolved,
        two_way: entry.two_way,
        emitters,
    })
}

fn read_emitter(dir: &Path, entry: &ManifestEmitter) -> Result<Emitter, String> {
    let vert: Vec<[f32; 3]> = read_rows(dir, "vert", &entry.vert)?;
    let face: Vec<[u32; 3]> = read_rows(dir, "face", &entry.face)?;
    let transform: Vec<[f32; 12]> = read_rows(dir, "transform", &entry.transform)?;
    if transform.len() != entry.samples {
        return Err(format!(
            "{} holds {} samples, not the {} named",
            entry.transform,
            transform.len(),
            entry.samples
        ));
    }
    if transform.is_empty() {
        return Err("samples is 0; an emitter needs one or more".into());
    }
    if let Some(i) = vert.iter().position(|v| v.iter().any(|x| !x.is_finite())) {
        return Err(format!("vert {i} is not finite"));
    }
    if let Some(i) = transform.iter().position(|m| m.iter().any(|x| !x.is_finite())) {
        return Err(format!("transform {i} is not finite"));
    }
    check_closed(&face, vert.len())?;
    single("t0", entry.t0)?;
    positive("dt", entry.dt)?;
    at_least_zero("start", entry.start)?;
    single("end", entry.end)?;
    if entry.end >= 0.0 && entry.end <= entry.start {
        return Err(format!("end is {}, not after its start {}", entry.end, entry.start));
    }
    Ok(Emitter {
        name: entry.name.clone(),
        vert,
        face,
        transform,
        t0: entry.t0,
        dt: entry.dt,
        velocity: vector("velocity", entry.velocity)?,
        follow: entry.follow,
        start: entry.start,
        end: entry.end,
    })
}

/// Refuse a mesh that has no inside: one with an open edge, or with faces
/// turned against each other.
fn check_closed(face: &[[u32; 3]], n_vert: usize) -> Result<(), String> {
    if face.is_empty() {
        return Err("it has no faces".into());
    }
    // Per edge, how often it is used, and how much more one way than the other.
    let mut edges: HashMap<(u32, u32), (u32, i64)> = HashMap::with_capacity(face.len() * 2);
    for (i, f) in face.iter().enumerate() {
        if f.iter().any(|&v| v as usize >= n_vert) {
            return Err(format!("face {i} names a vertex outside its {n_vert} vertices"));
        }
        if f[0] == f[1] || f[1] == f[2] || f[2] == f[0] {
            return Err(format!("face {i} names one vertex twice"));
        }
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            let entry = edges.entry((a.min(b), a.max(b))).or_default();
            entry.0 += 1;
            entry.1 += if a < b { 1 } else { -1 };
        }
    }
    let open = edges.values().filter(|e| e.0 % 2 == 1).count();
    if open > 0 {
        return Err(format!("the mesh is not closed: {open} edges border an open side"));
    }
    let flipped = edges.values().filter(|e| e.1 != 0).count();
    if flipped > 0 {
        return Err(format!("the mesh has faces turned against each other at {flipped} edges"));
    }
    Ok(())
}

fn read_vertex_sim(
    dir: &Path,
    name: &str,
    n_vert: usize,
    n_sims: usize,
    what: &str,
) -> Result<Vec<u32>, String> {
    let sim: Vec<u32> = read_rows(dir, "", name)?;
    if sim.len() != n_vert {
        return Err(format!("{name} holds {} entries for {n_vert} {what} vertices", sim.len()));
    }
    if let Some(i) = sim.iter().position(|&s| s != NO_SIM && s as usize >= n_sims) {
        return Err(format!("vertex {i} names sim {}, but there are {n_sims}", sim[i]));
    }
    Ok(sim)
}

fn read_strand_diameter(dir: &Path, name: &str, n_vert: usize) -> Result<Vec<f32>, String> {
    let thick: Vec<f32> = read_rows(dir, "", name)?;
    if thick.len() != n_vert {
        return Err(format!("{name} holds {} entries for {n_vert} solver vertices", thick.len()));
    }
    match thick.iter().position(|d| !(d.is_finite() && *d >= 0.0)) {
        Some(i) => Err(format!("vertex {i} has a strand diameter of {}", thick[i])),
        None => Ok(thick),
    }
}

/// The rows of little-endian four-byte words in the file `name` of `dir`.
fn read_rows<T: bytemuck::Pod>(dir: &Path, field: &str, name: &str) -> Result<Vec<T>, String> {
    let field = if field.is_empty() { String::new() } else { format!("{field}: ") };
    // A plain file name: the manifest never reaches outside its directory.
    if Path::new(name).file_name() != Some(name.as_ref()) {
        return Err(format!("{field}{name:?} is not a plain file name"));
    }
    let path: PathBuf = dir.join(name);
    let bytes = ppf_cts_disk::read(&path).map_err(|e| format!("{field}{}: {e}", path.display()))?;
    let row = std::mem::size_of::<T>();
    if bytes.len() % row != 0 {
        return Err(format!(
            "{field}{name} is {} bytes, not a whole number of {row}-byte rows",
            bytes.len()
        ));
    }
    let mut out = vec![T::zeroed(); bytes.len() / row];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes);
    for word in bytemuck::cast_slice_mut::<T, u32>(&mut out) {
        *word = u32::from_le(*word);
    }
    Ok(out)
}

/// `value` in single precision, refused when it is not finite there.
fn single(what: &str, value: f64) -> Result<f32, String> {
    let out = value as f32;
    if out.is_finite() {
        Ok(out)
    } else {
        Err(format!("{what} is {value}, which is not finite in single precision"))
    }
}

fn positive(what: &str, value: f64) -> Result<f32, String> {
    let out = single(what, value)?;
    if out >= f32::MIN_POSITIVE {
        Ok(out)
    } else {
        Err(format!("{what} is {value}; it must be greater than 0"))
    }
}

fn within(what: &str, value: f64, low: f64, high: f64) -> Result<f32, String> {
    if !(low..=high).contains(&value) {
        return Err(format!("{what} is {value}, not from {low} to {high}"));
    }
    Ok(value as f32)
}

fn at_least_zero(what: &str, value: f64) -> Result<f32, String> {
    let out = single(what, value)?;
    if value >= 0.0 {
        Ok(out)
    } else {
        Err(format!("{what} is {value}, below 0"))
    }
}

fn vector(what: &str, value: [f64; 3]) -> Result<[f32; 3], String> {
    Ok([single(what, value[0])?, single(what, value[1])?, single(what, value[2])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The session the frontend's tests write, byte for byte
    /// (`frontend/tests/_fluid_sim_.py`).
    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/fluid_sim/session")
    }

    const N_VERT: usize = 5;
    const N_COLLISION: usize = 3;

    /// A copy of the fixture, for a test to damage.
    fn copy() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for entry in ppf_cts_disk::read_dir(fixture()).unwrap() {
            let entry = entry.unwrap();
            ppf_cts_disk::copy(entry.path(), dir.path().join(entry.file_name())).unwrap();
        }
        dir
    }

    /// The refusal of the fixture with `from` replaced by `to` in its manifest.
    fn refusal(from: &str, to: &str) -> String {
        let dir = copy();
        let path = dir.path().join(MANIFEST);
        let text = ppf_cts_disk::read_to_string(&path).unwrap();
        assert!(text.contains(from), "the fixture has no {from:?}");
        ppf_cts_disk::write(&path, text.replacen(from, to, 1)).unwrap();
        load_dir(dir.path(), N_VERT, N_COLLISION).unwrap_err()
    }

    /// The refusal of the fixture with one of its files holding `words`.
    fn refusal_of_file(name: &str, words: &[u32]) -> String {
        let dir = copy();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ppf_cts_disk::write(dir.path().join(name), bytes).unwrap();
        load_dir(dir.path(), N_VERT, N_COLLISION).unwrap_err()
    }

    fn assert_names(error: &str, parts: &[&str]) {
        for part in parts {
            assert!(error.contains(part), "{part:?} is not in: {error}");
        }
    }

    #[test]
    fn a_session_the_frontend_wrote_loads() {
        let data = load_dir(&fixture(), N_VERT, N_COLLISION).unwrap().unwrap();
        assert_eq!(data.vertex_sim, [0, 0, 0, 0, NO_SIM]);
        assert_eq!(data.collision_vertex_sim, [1, 1, 1]);
        assert_eq!(data.strand_diameter, [0.0; 5]);
        assert_eq!(data.sims.len(), 2);
        let sim = &data.sims[0];
        assert_eq!(sim.name, "wind \"1\"");
        assert_eq!(sim.cell_size, 0.05);
        assert_eq!(sim.max_cells, 1_000_000);
        assert_eq!(sim.air_density, 1.25);
        assert_eq!(sim.wind, [1.0, 0.0, -0.5]);
        assert_eq!(sim.vorticity, 0.25);
        assert_eq!((sim.detail, sim.surface_cells), (2.0, 5));
        assert_eq!((sim.levels, sim.rebuild_every), (6, 2));
        assert_eq!((sim.max_iterations, sim.sweeps), (300, 3));
        assert_eq!((sim.residual, sim.residual_speed), (1.0e-5, 0.001));
        assert_eq!((sim.stop_unsolved, sim.two_way), (true, false));
        assert_eq!(sim.emitters.len(), 1);
        let e = &sim.emitters[0];
        assert_eq!(e.name, "source");
        assert_eq!(e.vert, [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        assert_eq!(e.face, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
        assert_eq!(e.transform.len(), 2);
        assert_eq!(
            e.transform[1],
            [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );
        assert_eq!((e.t0, e.dt, e.start, e.end), (0.5, 0.25, 0.5, 2.0));
        assert_eq!(e.velocity, [0.0, 1.0, 0.0]);
        assert!(data.sims[1].emitters.is_empty());
        assert!(data.describe().contains("4 solved and 0 static"));
    }

    #[test]
    fn a_session_without_the_directory_has_no_sim() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(load(dir.path().to_str().unwrap(), 3, 0), Ok(None));
    }

    #[test]
    fn a_directory_without_its_manifest_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        assert_names(&load_dir(dir.path(), 3, 0).unwrap_err(), &[MANIFEST]);
    }

    #[test]
    fn a_malformed_manifest_is_refused_by_name() {
        for (from, to, parts) in [
            ("version = 2", "version = 1", &["version 1"][..]),
            ("version = 2", "version = 2\ncolour = 3", &["colour"]),
            ("vorticity = 0.25\n", "", &["vorticity"]),
            ("max_cells = 1000000", "max_cells = 1.5", &["max_cells"]),
            ("wind = [1.0, 0.0, -0.5]", "wind = [1.0, 0.0]", &["wind"]),
            ("name = \"still\"", "name = \" \"", &["sim 1", "empty name"]),
            ("name = \"still\"", "name = \"wind \\\"1\\\"\"", &["two sims", "wind"]),
            ("name = \"source\"", "name = \"\"", &["emitter 0", "empty name"]),
        ] {
            assert_names(&refusal(from, to), parts);
        }
        let dir = copy();
        let text = ppf_cts_disk::read_to_string(dir.path().join(MANIFEST)).unwrap();
        let head = &text[..text.find("[[sim]]").unwrap()];
        ppf_cts_disk::write(dir.path().join(MANIFEST), head).unwrap();
        assert_names(&load_dir(dir.path(), N_VERT, N_COLLISION).unwrap_err(), &["no sim"]);
    }

    #[test]
    fn two_emitters_of_one_name_are_refused() {
        let dir = copy();
        let path = dir.path().join(MANIFEST);
        let text = ppf_cts_disk::read_to_string(&path).unwrap();
        let from = text.find("[[sim.emitter]]").unwrap();
        let to = from + 2 + text[from + 2..].find("[[sim]]").unwrap();
        let doubled = format!("{}{}{}", &text[..to], &text[from..to], &text[to..]);
        ppf_cts_disk::write(&path, doubled).unwrap();
        let error = load_dir(dir.path(), N_VERT, N_COLLISION).unwrap_err();
        assert_names(&error, &["two emitters", "source"]);
    }

    #[test]
    fn a_setting_out_of_range_is_refused_by_name() {
        for (from, key, bad) in [
            ("cell_size = 0.05", "cell_size", &["0.0", "-1.0", "nan", "inf", "1e-60"][..]),
            ("max_cells = 1000000", "max_cells", &["511", "2000000001"]),
            ("air_density = 1.25", "air_density", &["0.0", "-1.0", "nan", "1e60"]),
            ("vorticity = 0.25", "vorticity", &["-0.1", "1.5", "nan"]),
            ("detail = 2.0", "detail", &["0.05", "11.0", "nan"]),
            ("surface_cells = 5", "surface_cells", &["2", "65"]),
            ("levels = 6", "levels", &["0", "12"]),
            ("rebuild_every = 2", "rebuild_every", &["0", "101"]),
            ("max_iterations = 300", "max_iterations", &["0", "10001"]),
            ("residual = 1e-05", "residual", &["0.0", "1e-7", "0.2", "nan"]),
            ("residual_speed = 0.001", "residual_speed", &["-1.0", "inf"]),
            ("t0 = 0.5", "t0", &["nan", "inf"]),
            ("dt = 0.25", "dt", &["0.0", "-1.0", "nan"]),
            ("start = 0.5", "start", &["-0.1", "nan"]),
            ("end = 2.0", "end", &["0.5", "0.0", "nan"]),
            ("samples = 2", "samples", &["3"]),
        ] {
            for value in bad {
                assert_names(&refusal(from, &format!("{key} = {value}")), &["sim \"wind", key]);
            }
        }
        for value in ["nan", "-inf", "1e60"] {
            let wind = format!("wind = [1.0, 0.0, {value}]");
            assert_names(&refusal("wind = [1.0, 0.0, -0.5]", &wind), &["wind"]);
            let velocity = format!("velocity = [0.0, {value}, 0.0]");
            assert_names(&refusal("velocity = [0.0, 1.0, 0.0]", &velocity), &["velocity"]);
        }
    }

    #[test]
    fn a_vertex_table_that_does_not_fit_the_scene_is_refused() {
        let of = |n, c| load_dir(&fixture(), n, c).unwrap_err();
        assert_names(&of(6, 3), &["vertex_sim.bin", "5 entries for 6 solver"]);
        assert_names(&of(5, 0), &["collision_vertex_sim", "3 entries for 0 collision-mesh"]);
        assert_names(
            &refusal_of_file("vertex_sim.bin", &[0, 1, 2, 0, 0]),
            &["vertex_sim", "vertex 2 names sim 2"],
        );
        assert_names(
            &refusal_of_file("collision_vertex_sim.bin", &[0, 1, 7]),
            &["collision_vertex_sim", "vertex 2 names sim 7"],
        );
        for (words, parts) in [
            (&[0; 4][..], &["strand_diameter", "4 entries for 5 solver"][..]),
            (&[0, 0, 0, 0, (-1.0f32).to_bits()], &["strand_diameter", "vertex 4", "-1"]),
            (&[0, f32::NAN.to_bits(), 0, 0, 0], &["strand_diameter", "vertex 1", "NaN"]),
        ] {
            assert_names(&refusal_of_file("strand_diameter.bin", words), parts);
        }
    }

    #[test]
    fn an_emitter_file_that_cannot_be_is_refused() {
        let nan = f32::NAN.to_bits();
        let bad_vert: Vec<u32> = (0..12).map(|i| if i == 4 { nan } else { 0 }).collect();
        let bad_transform: Vec<u32> = (0..24).map(|i| if i == 13 { nan } else { 0 }).collect();
        for (file, words, parts) in [
            ("vert", &bad_vert[..], &["vert 1", "not finite"][..]),
            ("vert", &[0, 0, 0, 0], &["vert", "whole number"]),
            ("transform", &bad_transform, &["transform 1", "not finite"]),
            ("transform", &[0; 13], &["transform", "whole number"]),
            ("transform", &[], &["0 samples"]),
            ("face", &[], &["no faces"]),
            ("face", &[0, 1, 4], &["face 0", "outside its 4"]),
            ("face", &[0, 1, 1], &["face 0", "twice"]),
            ("face", &[0, 2, 1, 0, 1, 3, 0, 3, 2], &["not closed: 3 edges"]),
            ("face", &[0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 3, 2], &["turned against", "3 edges"]),
        ] {
            let error = refusal_of_file(&format!("sim-0-emitter-0-{file}.bin"), words);
            assert_names(&error, &["emitter \"source\""]);
            assert_names(&error, parts);
        }
    }

    #[test]
    fn an_emitter_without_samples_is_refused() {
        let dir = copy();
        let path = dir.path().join(MANIFEST);
        let text = ppf_cts_disk::read_to_string(&path).unwrap();
        ppf_cts_disk::write(&path, text.replace("samples = 2", "samples = 0")).unwrap();
        ppf_cts_disk::write(dir.path().join("sim-0-emitter-0-transform.bin"), []).unwrap();
        let error = load_dir(dir.path(), N_VERT, N_COLLISION).unwrap_err();
        assert_names(&error, &["samples is 0"]);
    }

    #[test]
    fn a_missing_file_or_one_outside_the_directory_is_refused() {
        let quoted = "\"sim-0-emitter-0-vert.bin\"";
        assert_names(&refusal(quoted, "\"gone.bin\""), &["vert", "gone.bin"]);
        for name in ["../vertex_sim.bin", "a/b.bin", "..", ""] {
            assert_names(&refusal(quoted, &format!("{name:?}")), &["not a plain file name"]);
        }
    }

    #[test]
    fn meshes_that_touch_along_an_edge_are_closed() {
        // Two tetrahedra sharing the edge 0-1: it is used four times, evenly.
        let tet = |a: u32, b: u32, c: u32, d: u32| [[a, c, b], [a, b, d], [a, d, c], [b, c, d]];
        let mut face = tet(0, 1, 2, 3).to_vec();
        face.extend(tet(0, 1, 4, 5));
        assert_eq!(check_closed(&face, 6), Ok(()));
    }
}
