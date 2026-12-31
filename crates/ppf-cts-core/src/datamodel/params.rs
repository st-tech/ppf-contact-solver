// File: crates/ppf-cts-core/src/datamodel/params.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Direct port of frontend/_param_.py:
//
//   * `ParamHolder` is the in-memory key→value store with a chained
//     `.set(key, value)` API and per-key (display_name, description)
//     metadata. Keys are dynamic (rooted in the Python `dict` used
//     today); values are heterogeneous so we model them with a
//     `ParamValue` enum (the union of types the addon and notebook
//     callers actually emit).
//   * `app_param()` and `object_param(kind)` are factory functions
//     producing a populated `ParamHolder` with the same defaults the
//     Python source specifies (frontend/_param_.py:9-315).
//
// The `Display Name` and `Description` strings are kept verbatim so
// addon UI bindings still produce identical labels when wiring this
// type up via PyO3 in a later phase. The defaults exactly match
// frontend/_param_.py: one BUILDER per default so the wire-format
// compute_param_hash byte-pattern stays stable across this port.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectKind {
    Tri,
    Tet,
    Rod,
    /// Cosserat rod: a Rod-asset strand whose nodes carry positions and whose
    /// edges additionally carry a full SO(3) orientation, coupled by stretch,
    /// shear, bending and twist energies (Romanya-Serrasolsas, Casafranca and
    /// Otaduy, "Painless Differentiable Rotation Dynamics", ACM TOG 44(4),
    /// 2025, Section 6.2, on the Spillmann and Teschner CoRdE discretization).
    /// Unlike the position-only `Rod`, it represents twist. Stretch stiffness
    /// is `young-mod` (density normalized); the rotational stiffness keys are
    /// `cosserat-shear`, `cosserat-bend` and `cosserat-twist`.
    Cosserat,
    /// Painless Differentiable Rotation Dynamics: a Tri-asset body whose vertices move
    /// exactly rigidly via a single best-fit rigid transform shared by
    /// the whole body. No per-element elastic energy, no bending; only
    /// `density` (volumetric kg/m^3) and the standard contact/friction
    /// params are user-tunable.
    Pdrd,
    /// Granular / sand body: a faceless cloud of free particles with no
    /// elements and no elastic energy. The solver advances the points
    /// directly through the granular kernel. Only `density` and the standard
    /// contact/friction params are meaningful.
    Points,
}

impl ObjectKind {
    pub fn from_str(s: &str) -> Result<Self, ParamError> {
        match s {
            "tri" => Ok(Self::Tri),
            "tet" => Ok(Self::Tet),
            "rod" => Ok(Self::Rod),
            "cosserat" => Ok(Self::Cosserat),
            "pdrd" => Ok(Self::Pdrd),
            "points" => Ok(Self::Points),
            _ => Err(ParamError::UnknownObjectKind(s.to_string())),
        }
    }
}

/// Heterogeneous value type for a single param entry. Captures every
/// shape the Python source assigns (booleans, integer counts, floats,
/// vec3 [gravity, wind], and string enums [model, barrier,
/// friction-mode]).
#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Vec3([f64; 3]),
    String(String),
}

impl ParamValue {
    /// What a parameter of this kind takes, as an error names it.
    fn kind(&self) -> &'static str {
        match self {
            ParamValue::Bool(_) => "True or False",
            ParamValue::Int(_) => "a whole number",
            ParamValue::Float(_) => "a number",
            ParamValue::Vec3(_) => "a list of three numbers",
            ParamValue::String(_) => "a string",
        }
    }

    /// This value as one of the same kind as `default`, `None` when it is not
    /// one. A whole number and a number stand for each other where nothing is
    /// lost. Accepted as is, a value of the wrong kind reached `param.toml` and
    /// stopped the solver at its parser, long after the call that set it.
    fn into_kind_of(self, default: &ParamValue) -> Option<ParamValue> {
        match (default, self) {
            (ParamValue::Float(_), ParamValue::Int(i)) => Some(ParamValue::Float(i as f64)),
            (ParamValue::Int(_), ParamValue::Float(f))
                if f.fract() == 0.0 && f.abs() < i64::MAX as f64 =>
            {
                Some(ParamValue::Int(f as i64))
            }
            (d, v) if std::mem::discriminant(d) == std::mem::discriminant(&v) => Some(v),
            _ => None,
        }
    }
}

impl From<bool> for ParamValue {
    fn from(b: bool) -> Self {
        ParamValue::Bool(b)
    }
}
impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        ParamValue::Int(v)
    }
}
impl From<f32> for ParamValue {
    fn from(v: f32) -> Self {
        ParamValue::Float(v as f64)
    }
}
impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        ParamValue::Float(v)
    }
}
impl From<[f64; 3]> for ParamValue {
    fn from(v: [f64; 3]) -> Self {
        ParamValue::Vec3(v)
    }
}
impl From<&str> for ParamValue {
    fn from(s: &str) -> Self {
        ParamValue::String(s.to_string())
    }
}
impl From<String> for ParamValue {
    fn from(s: String) -> Self {
        ParamValue::String(s)
    }
}

#[derive(Debug, Clone)]
pub struct ParamEntry {
    pub default: ParamValue,
    pub value: ParamValue,
    pub display_name: String,
    pub description: String,
}

#[derive(Debug, Clone, Default)]
pub struct ParamHolder {
    /// BTreeMap keeps key iteration sorted; `compute_param_hash`
    /// re-canonicalizes anyway, but stable order makes test diffs
    /// readable and downstream consumers happy.
    entries: BTreeMap<String, ParamEntry>,
}

#[derive(Debug, thiserror::Error)]
pub enum ParamError {
    #[error("Parameter '{0}' not found.")]
    NotFound(String),
    #[error("Parameter '{key}' takes {expected}.")]
    WrongType {
        key: String,
        expected: &'static str,
    },
    #[error("Unknown object type: {0}")]
    UnknownObjectKind(String),
    #[error("Step size {0} is outside (0, {max}] seconds: the solver takes no step larger than {max} s, because the solve a larger one needs is not known to converge", max = MAX_STEP_SIZE)]
    StepSize(f64),
}

/// THE LARGEST STEP SIZE (`dt`, seconds) THE SOLVER ACCEPTS, the one home of the
/// number: the solver checks a scene and every animated value against it at
/// load, the frontend at `param.set` and at a `dyn` change, and the Blender
/// add-on's Step Size field is capped at it (`blender_addon/core/limits.py`
/// carries the add-on's copy, which `addon_host_tests` hold equal to this).
///
/// A LIMIT FOR SAFETY, NOT AN ACCURACY TARGET. Measured on a bias strip of
/// Cosserat yarns, the first solve of a dt 0.1 run meets the linear solver's
/// iteration cap on the rigid motions of yarns no clamp reaches, while dt 0.04
/// and below converge with room to spare, and a frictional contact past its
/// cone releases over a number of STEPS, so a large step also takes longer to
/// reach the same slide. The project owner set the limit at 0.02 to keep a
/// margin below what was measured to work.
pub const MAX_STEP_SIZE: f64 = 0.02;

/// Refuse a step size outside `(0, MAX_STEP_SIZE]`. A NaN fails both tests.
pub fn check_step_size(dt: f64) -> Result<(), ParamError> {
    if dt > 0.0 && dt <= MAX_STEP_SIZE {
        Ok(())
    } else {
        Err(ParamError::StepSize(dt))
    }
}

impl ParamHolder {
    pub fn new(entries: BTreeMap<String, ParamEntry>) -> Self {
        Self { entries }
    }

    /// Reset every key back to its default.
    pub fn clear_all(&mut self) -> &mut Self {
        for entry in self.entries.values_mut() {
            entry.value = entry.default.clone();
        }
        self
    }

    /// Set an existing key. Returns the holder for chaining.
    pub fn set(&mut self, key: &str, value: impl Into<ParamValue>) -> Result<&mut Self, ParamError> {
        let value = value.into();
        if key == "dt" {
            match value {
                ParamValue::Float(dt) => check_step_size(dt)?,
                ParamValue::Int(dt) => check_step_size(dt as f64)?,
                _ => {}
            }
        }
        match self.entries.get_mut(key) {
            Some(e) => {
                e.value = value.into_kind_of(&e.default).ok_or_else(|| {
                    ParamError::WrongType {
                        key: key.to_string(),
                        expected: e.default.kind(),
                    }
                })?;
                Ok(self)
            }
            None => Err(ParamError::NotFound(key.to_string())),
        }
    }

    pub fn get(&self, key: &str) -> Result<&ParamValue, ParamError> {
        self.entries
            .get(key)
            .map(|e| &e.value)
            .ok_or_else(|| ParamError::NotFound(key.to_string()))
    }

    pub fn get_desc(&self, key: &str) -> Result<(&str, &str), ParamError> {
        self.entries
            .get(key)
            .map(|e| (e.display_name.as_str(), e.description.as_str()))
            .ok_or_else(|| ParamError::NotFound(key.to_string()))
    }

    pub fn key_list(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    pub fn items(&self) -> Vec<(&str, &ParamValue)> {
        self.entries
            .iter()
            .map(|(k, v)| (k.as_str(), &v.value))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Factory helpers: mirror frontend/_param_.py:app_param and
// object_param. Defaults must match byte-for-byte; verified by the
// `defaults_match_python_source` test below (which spot-checks a
// representative slice).

fn entry(default: impl Into<ParamValue>, name: &str, desc: &str) -> ParamEntry {
    let v: ParamValue = default.into();
    ParamEntry {
        default: v.clone(),
        value: v,
        display_name: name.to_string(),
        description: desc.to_string(),
    }
}

/// Default app-level parameters. Keep keys, defaults, display names,
/// and descriptions verbatim; the addon and the notebook UI both
/// render these strings.
pub fn app_param() -> ParamHolder {
    let mut m: BTreeMap<String, ParamEntry> = BTreeMap::new();
    m.insert("disable-contact".into(), entry(false, "Disable Contact",
        "When enabled, the simulation will not perform any contact detection."));
    m.insert("keep-states".into(), entry(10i64, "Keep States",
        "Number of simulation states to keep in the output directory."));
    m.insert("keep-verts".into(), entry(0i64, "Keep Vertices",
        "Number of vertex data files to keep in the output directory. 0 means no limit (unlimited). Minimum is 1 to ensure visualization."));
    m.insert("dt".into(), entry(1e-3f64, "Step Size",
        "Step size for the simulation. Small step size increases accuracy, large step size increases speed but may cause solver divergence."));
    m.insert("inactive-momentum".into(), entry(false, "Inactive Momentum",
        "Enable inactive momentum mode for the simulation. Adjusts step size and disables inertia."));
    m.insert("playback".into(), entry(1.0f64, "Playback Speed",
        "Playback speed. 1.0 is normal, >1.0 is faster, <1.0 is slower."));
    m.insert("min-newton-steps".into(), entry(0i64, "Lower Bound of Newton Steps",
        "Minimal Newton's steps to advance a step. Raise it (16 or more) when a scene needs \
         accurate friction: friction is held at the step's start within a step, and a \
         contact loaded past its friction limit needs that many steps to slide as it should. A step \
         whose pose has settled may end sooner."));
    m.insert("max-newton-steps".into(), entry(2048i64, "Upper Bound of Newton Steps",
        "Maximum Newton's steps per substep. An over-constrained configuration (a pinned vertex \
         driven into geometry that cannot yield) otherwise loops forever; this bound turns that \
         into a reported failure. 0 removes the bound."));
    m.insert("repeatable".into(), entry(false, "Repeatable Runs",
        "Gives exactly the same numbers on every run of the same scene on the same machine, \
         driver and release. Without it the GPU adds the forces on a vertex in whatever order its \
         threads arrive, and rounding makes two runs drift apart. Slower, and it takes more GPU \
         memory. The CPU backend is always repeatable; Metal and ROCm refuse this setting."));
    m.insert("target-toi".into(), entry(0.25f64, "Target Accumulated Time of Impact (TOI)",
        "Accumulated TOI threshold for Newton's loop termination."));
    m.insert("air-friction".into(), entry(0.2f64, "Air Tangental Friction",
        "Ratio of tangential friction to normal friction for air drag/lift."));
    m.insert("line-search-max-t".into(), entry(1.25f64, "Extended Line Search Maximum Time",
        "Factor to extend TOI for CCD to avoid possible solver divergence."));
    m.insert("constraint-ghat".into(), entry(1e-3f64, "Gap Distance for Boundary Conditions",
        "Gap distance to activate boundary condition barriers."));
    m.insert("constraint-tol".into(), entry(0.01f64, "Moving Constraint Minimum Gap Tolerance",
        "This factor is multiplied to the constraint gap to determine the CCD tolerance for moving constraints."));
    m.insert("fps".into(), entry(60.0f64, "Frame Per Second for Video Frames",
        "Frame rate for output video."));
    m.insert("cg-max-iter".into(), entry(10000i64, "Maximum Number of PCG Iterations",
        "PCG solver is regarded as diverged if this is exceeded."));
    m.insert("cg-tol".into(), entry(1e-3f64, "Relative Tolerance for PCG",
        "Relative tolerance for PCG solver termination."));
    m.insert("ccd-eps".into(), entry(1e-7f64, "ACCD Epsilon",
        "Small thickness tolerance for ACCD gap distance checks."));
    m.insert("max-dx".into(), entry(1.0f64, "Maximum Search Direction",
        "Maximum allowable search direction magnitude during optimization."));
    m.insert("eiganalysis-eps".into(), entry(1e-2f64, "Epsilon for Eigenvalue Analysis",
        "Epsilon for stable eigenvalue analysis when singular values are close."));
    m.insert("friction-eps".into(), entry(1e-5f64, "Epsilon for Friction",
        "Small value to avoid division by zero in quadratic friction model."));
    m.insert("csrmat-max-nnz".into(), entry(10_000_000i64,
        "Maximal Matrix Entries for Contact Matrix Entries on the GPU",
        "Pre-allocated contact matrix entries for GPU. Too large may cause OOM, too small may cause failure."));
    m.insert("frames".into(), entry(300i64, "Maximal Frame Count to Simulate",
        "Maximal number of frames to simulate."));
    m.insert("auto-save".into(), entry(0i64, "Auto Save Interval",
        "Interval (in frames) for auto-saving simulation state. 0 disables auto-save."));
    m.insert("save-state-on-finish".into(), entry(false, "Save State on Finish",
        "Save the simulation state on the final frame before the solver exits, even when auto-save is off."));
    m.insert("checkpoints".into(), entry("", "Save Checkpoints",
        "Comma-separated frame indices at which to save a resumable state, independent of the auto-save interval. Empty disables explicit checkpoints."));
    m.insert("barrier".into(), entry("cubic", "Barrier Model for Contact",
        "Contact barrier potential model. Choices: cubic, quad, log."));
    m.insert("friction-mode".into(), entry("min", "Friction Combination Mode",
        "How to combine the friction coefficients of two contacting elements. Choices: min, max, mean. Default min preserves the prior behavior (the more slippery side wins)."));
    m.insert("precond".into(), entry("block-jacobi", "Linear Solver Preconditioner",
        "Preconditioner for the PCG linear solve. Choices: block-jacobi (3x3 per-vertex diagonal, default; fast with the device-resident PCG loop and does not run out of memory on heavy-contact scenes), schwarz (additive aggregate-Schwarz; fewer iterations on mixed stiff/soft systems but heavier per iteration and can OOM on large contact counts; its level count is set by schwarz-levels), multigrid (geometric multigrid over grids laid on each piece of mesh; far fewer iterations on fine or stiff meshes and on solids, at several times the cost per iteration and a setup per solve, so it pays where block-jacobi needs hundreds of iterations; not available in a scene with rigid bodies or Cosserat rods)."));
    m.insert("schwarz-levels".into(), entry(2i64, "Schwarz Levels",
        "Number of additive levels for the Schwarz preconditioner (only used when precond is schwarz). 1 = single-level smoother; 2 = two-level coarse correction over the connectivity partition (default), which reduces the worst-case PCG iteration count on stiff multibody contact. Values above the solver's internal cap are clamped."));
    m.insert("stitch-closing".into(), entry(0.0f64, "Stitch Closing",
        "How much of its first gap every stitch still keeps, from 1 (as placed) to 0 (closed, the default). Give it over time with session.param.dyn('stitch-closing') to sew seams that start apart at a chosen pace: a stitch holds its points no farther apart than this, and is slack while they are nearer. 'stitch-gap' in the log tells the widest gap left in each frame."));
    m.insert("stitch-join-time".into(), entry(0.0f64, "Stitch Join Time",
        "The time in seconds from which every stitch marked to join makes its two vertices one as soon as it has closed, as a weld does: the seam then stretches and bends like the cloth beside it, and the run goes on. Set it to when 'stitch-closing' reaches 0. A stitch that is still open, or whose join would not leave one sheet or would pass through other cloth, stays a stitch; 'stitch_join.json' in the output names those. 0.0 (default) joins nothing. Must be non-negative."));
    m.insert("stitch-length-factor".into(), entry(10.0f64, "Stitch Length Factor",
        "Multiplier on the stitch rest length when capping the stitch separation in the strain force. Cap = stitch_length_factor * l0 + offset_src + max(offset_target). Larger values let stitches stretch farther before the cap saturates the force."));
    m.insert("air-density".into(), entry(1e-3f64, "Air Density",
        "Air density for drag and lift. The drag on a surface facing the flow is 100 x density x relative speed (m/s), in N per square meter, whatever the step size. With 'air-drag-coefficient' above 0 it is the air's real density in kg per cubic meter, about 1.2."));
    m.insert("air-drag-coefficient".into(), entry(0.0f64, "Air Drag Coefficient",
        "Above 0, the air drags as real air does, with 'air-density' in kg per cubic meter: a surface facing the flow feels 1/2 x density x this x speed squared (m/s), in N per square meter. Air is about 1.2 kg/m3, and a flat sheet facing the flow has a coefficient of about 1.1 to 1.3. 'air-friction' is then the share of that along the surface. 0.0, the default, keeps the drag linear in the speed as 'air-density' states it. The scene's size is taken in meters after 'world-scaling'. Must be non-negative."));
    m.insert("air-drag-low-speed".into(), entry(0.0f64, "Air Drag at Low Speed",
        "A drag that grows with the speed itself, added to that of 'air-density' and 'air-drag-coefficient': a surface facing the flow feels this x relative speed (m/s), in N per square meter. The drag of 'air-drag-coefficient' grows with the square of the speed, so it hardly brakes a slow flutter; this lets one die out. A small swing of a cloth of w kg per square meter loses its size at a rate of this / (2 w) per second. 'air-friction' is the share of it along the surface. 0.0 (default) adds nothing. Must be non-negative."));
    m.insert("isotropic-air-friction".into(), entry(0.0f64, "Air Dragging Coefficient",
        "Air drag on every vertex: 100 x coefficient x speed (m/s), in N, whatever the step size."));
    m.insert("gravity".into(), entry([0.0f64, -9.8, 0.0], "Gravity Vector",
        "Gravity acceleration vector (solver Y-up)."));
    m.insert("wind".into(), entry([0.0f64, 0.0, 0.0], "Wind Force",
        "Wind velocity vector (XYZ), in m/s. It acts through the air drag."));
    m.insert("include-face-mass".into(), entry(false, "Flag to Include Shell Mass for Volume Solids",
        "Include shell mass for surface elements of volume solids."));
    m.insert("fix-xz".into(), entry(0.0f64, "Height Above Which Horizontal Motion Is Held",
        "Height (y) above which a force holds a vertex's horizontal (x and z) motion back, ramping in over the first unit of height. 0.0 disables; use an extremely small value for a height of nearly zero."));
    m.insert("fake-crash-frame".into(), entry(-1i64, "Fake Crash Frame",
        "Frame number to intentionally crash simulation for testing. -1 disables."));
    m.insert("world-scaling".into(), entry(1.0f64, "World Scaling Factor",
        "Uniform spatial scale applied to all input geometry before the simulation runs; output positions are divided back by it. Values below 1 shrink (e.g. 0.1 simulates a 15 m mesh at 1.5 m under the same gravity and writes results back at 15 m). The Blender add-on scales its scene-unit lengths (contact gaps, velocities, the constraint gap) by it at encode; a force field is authored in scene units, and the solver scales its positions and a Fluid Flow's domain and velocity by it; gravity, wind and material parameters are physical and do not scale."));

    ParamHolder::new(m)
}

/// Default per-object parameters. Defaults vary per element kind; the
/// conditional fields (plasticity, the `cosserat-*` keys, the `sand-*`
/// keys) are added based on `kind`.
pub fn object_param(kind: ObjectKind) -> ParamHolder {
    // For PDRD bodies the solver advances an exact per-body rigid motion.
    // The face-level keys (model, young-mod, bend, ...) are still emitted
    // so the existing per-face param expansion continues to work unchanged;
    // elastic dispatch trips on `Model::Pdrd` and is a no-op. Density on
    // PDRD is volumetric (kg/m^3); the builder computes enclosed volume and
    // writes a uniform `mass_per_vertex` scaled to match rotational inertia.
    let (model, young_mod, density, offset, bend) = match kind {
        ObjectKind::Tri => ("baraff-witkin", 1000.0f64, 1.0f64, 0.0f64, 10.0f64),
        ObjectKind::Tet => ("arap", 500.0, 100.0, 0.0, 1.0),
        ObjectKind::Rod => ("arap", 1e4, 1.0, 1e-3, 0.0),
        // A Cosserat rod is edge based like `Rod`, so `model` names the same
        // one-dimensional stretch law and `young-mod` carries its stretch
        // stiffness. `bend` stays 0.0, which leaves the position hinge of the
        // rod inert: a Cosserat rod bends and twists through its orientation
        // energies, whose stiffnesses are the `cosserat-*` keys below.
        ObjectKind::Cosserat => ("arap", 1e4, 1.0, 1e-3, 0.0),
        ObjectKind::Pdrd => ("pdrd", 0.0, 100.0, 0.0, 0.0),
        // Faceless particle cloud: no elements, so the per-element elastic
        // expansion produces nothing and the model string is never applied.
        // ARAP + zero young keeps it inert; density is the only live knob.
        ObjectKind::Points => ("arap", 0.0, 100.0, 0.0, 0.0),
    };

    let mut m: BTreeMap<String, ParamEntry> = BTreeMap::new();
    m.insert("model".into(), entry(model, "Deformation Model",
        "Elastic constitutive model used to evaluate stretch energy. Valid choices are 'arap', 'stvk', 'baraff-witkin' (shells only), and 'snhk' (stable neo-Hookean). Rods are always solved with ARAP internally."));
    m.insert("density".into(), entry(density, "Density",
        "Rest-state mass density. Units depend on element type: kg/m^3 for 'tet' (volumetric), kg/m^2 for 'tri' (areal), and kg/m for 'rod' (linear). Must be positive."));
    m.insert("young-mod".into(), entry(young_mod, "Young's Modulus",
        "Stiffness coefficient fed into the constitutive model, pre-normalized by density (units of Pa/rho). This decouples mass from stiffness, so doubling density alone leaves the motion unchanged. Must be positive."));
    m.insert("poiss-rat".into(), entry(0.35f64, "Poisson's Ratio",
        "Poisson's ratio used together with Young's modulus to derive the Lame parameters. Valid range is (0, 0.5); values near 0.5 produce near-incompressible behavior. Used by 'tri' and 'tet' elements only."));
    m.insert("bend".into(), entry(bend, "Bending Stiffness",
        "Dimensionless bending stiffness for shell hinges (between adjacent 'tri' faces) and for rod-joint bending at interior rod vertices. Must be non-negative. Not used by 'tet' elements. For 'tri' shells this is the ISOTROPIC part, applied at every hinge whatever its orientation; 'bend-warp' and 'bend-weft' add directional stiffness on top of it."));
    // Directional shell bending, measured in the UV material frame that
    // `shrink-x` / `shrink-y` already use for the membrane. These ADD to the
    // isotropic `bend` at a weight set by each hinge edge's orientation, so
    // `bend` keeps its calibrated meaning and both default to 0.0, where every
    // hinge is exactly `bend`. Registered for every object kind for the same
    // reason as the bend-plasticity keys below: a solid's surface triangles
    // join concat_tri_param and the key sets must match. The frontend drops
    // them again for rod / tet / static before export.
    m.insert("bend-warp".into(), entry(0.0f64, "Bending Stiffness (Warp)",
        "Extra bending stiffness for the warp (UV X) fibers of 'tri' shells, added on top of 'bend' in proportion to how much a hinge bends those fibers. Same units as 'bend'. 0.0 leaves bending isotropic. Must be non-negative. Requires a UV map when non-zero. Ignored by 'tet' and 'rod' elements."));
    m.insert("bend-weft".into(), entry(0.0f64, "Bending Stiffness (Weft)",
        "Extra bending stiffness for the weft (UV Y) fibers of 'tri' shells, added on top of 'bend' in proportion to how much a hinge bends those fibers. Same units as 'bend'. 0.0 leaves bending isotropic. Must be non-negative. Requires a UV map when non-zero. Ignored by 'tet' and 'rod' elements."));
    // Woven cloth. Factors on the membrane, in the same UV frame. Registered
    // for every kind for the reason above.
    m.insert("warp-scale".into(), entry(1.0f64, "Stretch Stiffness Scale (Warp)",
        "Factor on the stretch stiffness along the warp (UV X) fibers. Must be positive. 1.0 leaves the material as it is. A 'tri' shell with the 'baraff-witkin' model and a UV map only; any other value is refused elsewhere."));
    m.insert("weft-scale".into(), entry(1.0f64, "Stretch Stiffness Scale (Weft)",
        "Factor on the stretch stiffness along the weft (UV Y) fibers. Must be positive. 1.0 leaves the material as it is. A 'tri' shell with the 'baraff-witkin' model and a UV map only; any other value is refused elsewhere."));
    m.insert("shear-scale".into(), entry(1.0f64, "Shear Stiffness Scale",
        "Factor on the stiffness against shearing warp and weft toward each other, which is what gives on the bias. Must be non-negative. 'strain-limit' limits the shear too unless 'shear-limit' is set. 1.0 leaves the material as it is. A 'tri' shell with the 'baraff-witkin' model and a UV map only; any other value is refused elsewhere."));
    m.insert("shear-limit".into(), entry(0.0f64, "Shear Limit",
        "The most the angle between warp (UV X) and weft (UV Y) of a 'tri' shell may close, in degrees, from 0 to below 90. Above 0, 'strain-limit' holds along warp and along weft alone and this between them, each acting only over its last quarter, so cloth gives on the bias as softly as 'shear-scale' makes it and then locks. 0.0 holds 'strain-limit' in every direction, which allows only a few degrees of shear. Needs a 'strain-limit' and a UV map. May be mapped, not keyframed."));
    // Registered for every kind for the reason `bend-warp` is.
    m.insert("bend-friction".into(), entry(0.0f64, "Bending Friction",
        "The internal friction of a 'tri' shell's bending: the most curvature the cloth keeps once let go, in 1/m, which is HB/B of a KES-B bending test (half its 2HB over its B). It resists bending by a moment of this times the bending stiffness, whichever way and at whatever speed the cloth bends, so soft wrinkles stay and sharp ones open up to it. Starts at the starting pose. 0.0 disables it. Must be non-negative. May be keyframed and mapped. Shells only."));
    m.insert("bend-friction-range".into(), entry(10.0f64, "Bending Friction Range",
        "The change of curvature, in 1/m, over which 'bend-friction' builds up to its full moment; a smaller change springs back. Where the bending turns round, the friction goes from full one way to full the other over twice this. Must be positive. Used while 'bend-friction' is above 0. May be mapped, not keyframed. Shells only."));
    m.insert("deformation-damping".into(), entry(0.0f64, "Deformation Damping",
        "Stiffness-proportional Rayleigh damping coefficient (beta) for stretch/membrane/solid deformation, in seconds. Damps high-frequency deformation by reusing the element tangent stiffness: it adds (beta/dt)*K to the system matrix. 0.0 disables it. Must be non-negative."));
    m.insert("bending-damping".into(), entry(0.0f64, "Bending Damping",
        "Stiffness-proportional Rayleigh damping coefficient (beta) for shell and rod bending, in seconds, applied to the bending tangent stiffness. Usually smaller than deformation damping. 0.0 disables it. Must be non-negative. Not used by 'tet' elements."));
    m.insert("stitch-stiffness".into(), entry(1.0f64, "Stitch Stiffness",
        "Direct stiffness factor for the stitch force on this object's stitches (loose-edge / intra-object stitches). Scales the stitch gradient and Hessian directly, with no mass or dt normalization. Must be non-negative. Resolved per object at scene build and applied per stitch row in the solver."));
    m.insert("stitch-weld".into(), entry(0.0f64, "Weld Stitches",
        "Joins the vertices of this 'tri' object's own stitches into one simulated vertex each, so the seam stretches and bends as if the mesh had none, and 'stitch-stiffness' has no effect. 1.0 enables, 0.0 (default) keeps the soft stitch. The joined vertices must start together. Resolved per object at scene build."));
    m.insert("stitch-join".into(), entry(0.0f64, "Join Stitches",
        "Marks the stitches of this 'tri' object to become shared vertices at the scene's 'stitch-join-time', once they have closed. Unlike 'stitch-weld' the seam may start open. 1.0 enables, 0.0 (default) does not. Resolved per object at scene build."));
    // Per OBJECT and read only when the scene is built, like `stitch-weld`.
    m.insert("ease-rest-shape".into(), entry(0.0f64, "Ease onto Rest Shape",
        "Lets a 'tri' object with a rest shape of its own (a flat pattern) start stretched past its strain limit. Each such triangle starts on a rest shape enlarged just enough to be inside the limit, which goes back to the given one over at least 0.2 s, only as fast as the cloth follows; the others keep their rest shape. 1.0 enables, 0.0 (default) refuses such a start. Cannot be combined with plasticity, an animated rest shape or a keyframed shrink anywhere in the scene. Resolved per object at scene build."));
    m.insert("shrink-x".into(), entry(1.0f64, "Shrink X",
        "Anisotropic rest-shape scale along the UV X (warp) direction for 'tri' shells. Values below 1.0 pre-shrink the cloth, above 1.0 pre-stretch it. Must be positive. Cannot be combined with a non-zero strain limit on the same face."));
    m.insert("shrink-y".into(), entry(1.0f64, "Shrink Y",
        "Anisotropic rest-shape scale along the UV Y (weft) direction for 'tri' shells. Values below 1.0 pre-shrink the cloth, above 1.0 pre-stretch it. Must be positive. Cannot be combined with a non-zero strain limit on the same face."));
    // A solid's SKIN: its surface triangles take a membrane of their own,
    // separate from the interior the tetrahedra carry. Registered for every
    // kind for the same reason as `bend-warp`: a solid's surface triangles
    // join concat_tri_param and the key sets must match. The frontend drops
    // them for rod / tet / static and refuses a non-zero skin on anything but
    // a solid.
    m.insert("skin-young-mod".into(), entry(0.0f64, "Skin Young's Modulus",
        "Stretch stiffness of a 'tet' solid's surface, a membrane separate from its interior: the surface resists stretching as a 'tri' shell with this Young's modulus would. NOT normalized by density, unlike 'young-mod': a shell of density rho and young-mod E has the skin skin-young-mod = rho * E. 0.0 (the default) gives the solid no skin. Must be non-negative. Solids only."));
    m.insert("skin-poiss-rat".into(), entry(0.35f64, "Skin Poisson's Ratio",
        "Poisson's ratio of a 'tet' solid's skin (see 'skin-young-mod'), in (0, 0.5). Used only while 'skin-young-mod' is positive. Solids only."));
    m.insert("skin-strain-limit".into(), entry(0.0f64, "Skin Strain Limit",
        "Upper bound on the tensile strain of a 'tet' solid's skin (dimensionless, e.g. 0.05 = 5% stretch), the 'strain-limit' of the surface. It works without a skin stiffness: 'skin-young-mod' may be 0. 0.0 (the default) sets no limit. Must be non-negative. Solids only, and incompatible with a 'shrink' other than 1.0 on the same solid. The frontend moves it onto the skin faces' 'strain-limit' and drops it, so the solver never reads it."));
    m.insert("shrink".into(), entry(1.0f64, "Shrink",
        "Isotropic rest-shape scale for 'tet' solids. Values below 1.0 pre-contract the solid so it pulls toward a smaller target, above 1.0 pre-inflate it. Must be positive. Ignored by 'tri' and 'rod' elements."));
    m.insert("contact-gap".into(), entry(1e-3f64, "Contact Gap",
        "Barrier activation distance for contact detection, in scene units. At each pair the solver uses the mean of the two participants' gaps as the threshold. Must be positive."));
    m.insert("contact-offset".into(), entry(offset, "Contact Offset",
        "Extra per-element padding added on top of the contact gap (scene units). At each pair the two participants' offsets are summed, acting like a skin thickness that guarantees minimum clearance. Must be non-negative."));
    // Per OBJECT, like the intersection allowances below: the frontend
    // resolves it into the per-element `contact-gap` values and drops it from
    // every element's parameters (`frontend/_contact_gap_limit_.py`). What it
    // prevents is the contact locking of Gomez-Nogales, Chen, Martin, Garces
    // and Kaufman, "Unlocking Thickness Modeling for Codimensional Contact
    // Simulation", arXiv:2510.10256 (2025).
    m.insert("contact-gap-limit".into(), entry(0.0f64, "Contact Gap Limit",
        "Upper bound on the contact gap, as a fraction of the room this object's own mesh leaves between neighbors. The room at an element is the smallest altitude among a triangle and the triangles sharing a vertex with it, or the shortest length among a rod segment and the segments sharing a vertex with it, less twice the object's contact offset: the gap at which that element would start in contact with its own mesh neighbors. Each element's gap becomes the smaller of 'contact-gap' and this fraction of its room, so a mesh finer than its gap does not press its own neighbors apart. Must be 0.0, which sets no limit, or lie between 0.01 and 0.5. Applies only to an object that can be in contact with itself: a static collider, a PDRD body and an object with 'allow-self-intersection' are left as authored. A gap past the room is the contact locking described by Gomez-Nogales et al., 'Unlocking Thickness Modeling for Codimensional Contact Simulation' (arXiv:2510.10256)."));
    m.insert("strain-limit".into(), entry(0.0f64, "Strain Limit",
        "Upper bound on per-element tensile strain (dimensionless, e.g. 0.05 = 5% stretch). 0.0 disables strain limiting. Supported on 'tri' and 'rod' elements only, and incompatible with non-unit shrink-x/shrink-y on the same face."));
    m.insert("friction".into(), entry(0.0f64, "Friction Coefficient",
        "Coulomb friction coefficient at contacts (dimensionless). When two elements touch, the solver uses the minimum of the two participants' coefficients, so the more slippery side wins. Must be non-negative."));
    // Per OBJECT, like the allowances below: the frontend writes a PDRD body's
    // value into its body record and drops it from every element's
    // parameters. Registered for every kind so the key sets match; any other
    // kind is refused a non-zero value.
    m.insert("restitution".into(), entry(0.0f64, "Restitution",
        "Coefficient of restitution of a PDRD rigid body, in [0, 1]: the fraction of its approach speed the body keeps when it bounces off an invisible wall or another PDRD body. 0.0 is the solver's ordinary implicit step, which stops the body dead on impact; 1.0 asks for a perfectly elastic bounce. Approximate: a bounce off another body may differ from one off an invisible wall. A bounce never returns more energy than the body brought in: whenever the body touches nothing its energy is held to what it had before its last impact (bodies that struck each other are held together), except after an impact with something that can push it, such as a moving wall, a collision mesh, an object without a restitution, a pin or a force field. PDRD bodies only."));
    m.insert("length-factor".into(), entry(1.0f64, "Rod Rest-Length Factor",
        "Multiplier applied to each rod edge's rest length (dimensionless). Values below 1.0 pre-tension the rod, above 1.0 pre-compress it. Must be positive. Used by 'rod' elements only."));
    m.insert("pressure".into(), entry(0.0f64, "Inflation Pressure",
        "Per-face inflation pressure pushing 'tri' shells outward along the face normal. Must be non-negative; 0.0 disables inflation. Ignored by 'tet' and 'rod' elements."));
    // Intersection allowances. The pairs they name are out of every pass: no
    // contact force, no CCD filter in the line search, and no report at the
    // scene-build check or at any solver intersection scan, so those elements
    // pass through each other freely. Both are float-encoded booleans, following
    // `bend-rest-from-geometry`. Registered for every object kind so a solid's
    // surface triangles can join concat_tri_param without a key-set mismatch;
    // the frontend drops them for 'tet', where an intersection is only ever
    // tested through those surface triangles.
    m.insert("allow-self-intersection".into(), entry(0.0f64, "Allow Self-Intersections",
        "If non-zero, two elements of THIS SAME object may pass through each other: the pair gets no contact force, is not held apart by the line search, and is not reported as an intersection. Treated as a boolean flag. Intersections with other objects are unaffected; use 'allow-inter-object-intersection' for those."));
    m.insert("allow-inter-object-intersection".into(), entry(0.0f64, "Allow Inter-Object Intersections",
        "If non-zero, this object and any DIFFERENT object may pass through each other: the pair gets no contact force, is not held apart by the line search, and is not reported as an intersection. That includes static collider meshes, but not the invisible walls and spheres. Treated as a boolean flag. Only one of the two objects has to set it, so flagging a garment also lets it pass through the character it is fitted to. Intersections within this object are unaffected; use 'allow-self-intersection' for those."));
    m.insert("allow-inter-group-intersection".into(), entry(0.0f64, "Allow Inter-Group Intersections",
        "If non-zero, this object and any object in a DIFFERENT group may pass through each other: the pair gets no contact force, is not held apart by the line search, and is not reported as an intersection. Objects of the same group still collide; use 'allow-inter-object-intersection' for those. A static collider mesh counts as another group; the invisible walls and spheres are not affected. Treated as a boolean flag. Only one of the two objects has to set it. A group is what the Blender add-on assigns, or what Object.group names in a Python scene; objects given none share one default group."));
    // Allow Existing Intersections. Unlike the three above it names no pair by
    // identity: it covers the pairs the scene STARTS intersecting with (or
    // closer than their contact offsets), found once by the scene-build check
    // and linked vertex by vertex for the whole run. Same float-encoded
    // boolean, same every-kind registration.
    m.insert("allow-existing-intersection".into(), entry(0.0f64, "Allow Existing Intersections",
        "If non-zero, the pairs of elements this object starts the simulation intersecting with, or closer than their contact offsets, are exempted from contact for the whole run instead of refusing the scene: the pair gets no contact force, is not held apart by the line search, and is not reported as an intersection, and neither is a pair of elements sharing a vertex with such a pair. Every other pair keeps full contact, and a new intersection anywhere else still stops the run. It tolerates a tangle and does not untangle it. Only one of the two objects has to set it; it covers self, inter-object and static collider pairs alike, but not the invisible walls and spheres. Treated as a boolean flag. Not supported on sand."));
    // Allow Rest Proximity. A DISTANCE, not a flag: the pairs the scene starts
    // closer than it are linked by the scene-build check exactly as Allow
    // Existing Intersections links a tangled pair, so the solver reads the same
    // link table. Same every-kind registration.
    m.insert("allow-rest-proximity".into(), entry(0.0f64, "Allow Rest Proximity",
        "A distance in the scene's length unit. Two elements that share no vertex and are closer than this in the starting pose are exempted from contact for the whole run, as Allow Existing Intersections exempts a tangled pair: the pair gets no contact force, is not held apart by the line search, and is not reported as an intersection, and neither is a pair of elements sharing a vertex with such a pair. Every other pair keeps full contact. For two objects with different values the mean of the two is the distance, so one side alone covers a pair within half its value. Pairs that start intersecting or closer than their contact offsets are exempted too. 0.0 disables it. Covers self, inter-object and static collider pairs, but not the invisible walls and spheres. Not supported on sand."));
    // The external force field's per-object scale. Per OBJECT like the
    // allowances above: the frontend resolves it into one weight per vertex
    // and drops it from every element's parameters.
    m.insert("force-field-weight".into(), entry(1.0f64, "Force Field Weight",
        "Scale on the scene's external force field (scene.force_field) for this object's vertices. 1.0 applies the field as authored, 0.0 opts the object out, and any other finite value scales it. A negative weight reverses the field, the damping of Drag, Harmonic, Vortex and Fluid Flow included; an implicit term adds to the linear solve's matrix only where the weight times its coefficient is positive, and otherwise acts through its force alone. Fix-pinned vertices ignore the field whatever the weight."));

    if matches!(kind, ObjectKind::Tri | ObjectKind::Tet | ObjectKind::Pdrd) {
        m.insert("plasticity".into(), entry(0.0f64, "Plasticity Rate",
            "Rate constant (per second) for stretch plasticity, driving the rest shape toward the current deformation via alpha = 1 - exp(-rate * dt). 0.0 disables plasticity; higher values creep faster. Must be non-negative."));
        m.insert("plasticity-threshold".into(), entry(0.0f64, "Plasticity Threshold",
            "Dead zone (dimensionless) around unit principal stretch S=1. Plasticity only activates on a singular value k when |S_k - 1| exceeds this threshold. 0.0 means any deviation triggers creep."));
    }

    // All three types receive the bend-plasticity placeholders. The
    // Python source notes (line 292): tet keeps them at 0.0 even
    // though tetrahedra ignore them; needed so a solid's surface
    // triangles can join concat_tri_param without a key-set
    // mismatch. Mirror that.
    m.insert("bend-plasticity".into(), entry(0.0f64, "Bend Plasticity Rate",
        "Rate constant (per second) for bending plasticity that drifts the rest angle of shell hinges and interior rod joints toward the current angle. 0.0 disables. A bend that starts away from its rest angle, such as a pressed fold on cloth that starts flat, has its dead zone begin at the nearest it has come, so it can still take the rest angle it was given. Applies to 'tri' and 'rod'; kept on 'tet' only as a placeholder and ignored by the solver."));
    m.insert("bend-plasticity-threshold".into(), entry(0.0f64, "Bend Plasticity Threshold",
        "Angular dead zone (radians) around the rest angle. Bend plasticity only activates when |theta - theta_rest| exceeds this threshold. 0.0 means any angular deviation triggers creep."));
    m.insert("bend-plasticity-curvature".into(), entry(0.0f64, "Bend Plasticity Curvature",
        "The dead zone of a 'tri' shell's bend plasticity as a curvature, in 1/m: the most the cloth bends and still springs back, so what stays has a radius of at least about 1 over this, whatever the mesh. Added to 'bend-plasticity-threshold', which is an angle at each edge. A deep fold that is still opening can stop short where this is small: at 25 (a radius of 40 mm) a pleat of 150 degrees ended up to 14 degrees short, at 67 (15 mm) it did not. 0.0 adds nothing. Must be non-negative. May be keyframed and mapped. Shells only."));
    m.insert("bend-plasticity-share".into(), entry(1.0f64, "Bend Plasticity Share",
        "The share of what a 'tri' shell bends past the dead zone of its bend plasticity that stays, from 0 to 1. The cloth resists the remainder and springs back by it once let go. 1.0 keeps all of it, and the cloth then resists no more past the dead zone than at its edge. It is measured from the rest angle the bend was given, so holding a fold longer keeps no more of it, and a bend the other way replaces the fold. May be mapped, not keyframed. Shells only."));
    m.insert("bend-recovery".into(), entry(0.0f64, "Bend Recovery Rate",
        "Rate constant (per second) at which the rest angle of shell hinges and interior rod joints returns to its built value: flat, or the one given by the initial geometry or a reference shape. Acts together with bend plasticity: d(rest)/dt = plasticity * (angle - rest) + recovery * (built - rest), so a crease held long enough keeps the fraction plasticity / (plasticity + recovery) of its bend and one let go fades with time constant 1 / recovery. 0.0 disables. Must be non-negative. Applies to 'tri' and 'rod'; kept on 'tet' only as a placeholder and ignored by the solver."));
    m.insert("bend-creep-max-speed".into(), entry(0.0f64, "Bend Creep Max Speed",
        "Bending speed (radians per second) above which bend plasticity and bend recovery fade out, so that cloth takes a set only where it is at rest. Both rates are multiplied by 1 / (1 + (speed / max-speed)^2), where speed is the hinge's or rod joint's own angle rate averaged over 0.2 s; cloth carried along without changing shape counts as at rest. 0.0 means no limit. Must be non-negative. Applies to 'tri' and 'rod'; kept on 'tet' only as a placeholder and ignored by the solver."));
    m.insert("bend-rest-from-geometry".into(), entry(0.0f64, "Bend Rest From Initial Geometry",
        "If non-zero, initialize each hinge or rod-joint rest angle from the initial pose instead of the default (flat for shells, straight for rods). Treated as a boolean flag."));

    // Cosserat rod knobs. Defined only for the Cosserat kind, so a plain rod
    // carries none of them and the frontend fills them with 0.0 where a plain
    // rod's segments share a table with a Cosserat rod's. The stretch
    // stiffness is `young-mod` above; these add the shear, bending and twist
    // stiffness of the per-edge orientation energies, density normalized like
    // every other stiffness, plus the rest state and the end-frame boundary
    // condition. The two flags are float-encoded booleans, following
    // `bend-rest-from-geometry`.
    if matches!(kind, ObjectKind::Cosserat) {
        m.insert("cosserat-shear".into(), entry(1e3f64, "Cosserat Shear Stiffness",
            "Stiffness of the shear energy that aligns each segment with the third axis of its orientation frame, pre-normalized by density. Raise it for a nearly unshearable rod. Must be non-negative. Cosserat rods only."));
        m.insert("cosserat-bend".into(), entry(1e4f64, "Cosserat Bending Stiffness",
            "Isotropic bending stiffness between neighboring segment frames, in the units of the rod-joint 'bend': the flexural rigidity is this value times the linear density times (1 cm)^2, so one value describes one rod at any segment length. Must be non-negative. Cosserat rods only; the rod-joint 'bend' key is a separate, position-only term and defaults to 0.0 on a Cosserat rod."));
        m.insert("cosserat-twist".into(), entry(1e4f64, "Cosserat Twist Stiffness",
            "Torsional stiffness between neighboring segment frames, in the units of 'cosserat-bend': the torsional rigidity is this value times the linear density times (1 cm)^2, at any segment length. Must be non-negative. Cosserat rods only."));
        m.insert("cosserat-rest-twist".into(), entry(0.0f64, "Cosserat Rest Twist",
            "Intrinsic rest twist rate, in radians per unit length, added to the rest state. A non-zero value makes a straight rod store twist energy in its straight pose, so with its end frames held it can buckle into a helix. The sign selects the handedness. Cosserat rods only."));
        m.insert("cosserat-fix-ends".into(), entry(0.0f64, "Cosserat Fixed Ends",
            "If non-zero, the orientation frames of the first and last segment are held fixed, a Dirichlet boundary condition on the end frames. With pinned end positions and a rest twist, the stored twist can then buckle the centerline instead of unwinding through the ends. Treated as a boolean flag. Cosserat rods only."));
        m.insert("cosserat-end-twist-rate".into(), entry(0.0f64, "Cosserat End Twist Rate",
            "Rate, in radians per second, at which the held end frames turn about their own segment, the two ends in opposite senses, so a cable held at both ends is twisted as if its clamps were turned against each other. Requires 'cosserat-fix-ends'. The sign selects the handedness. Cosserat rods only."));
        m.insert("cosserat-straight-rest".into(), entry(0.0f64, "Cosserat Straight Rest",
            "If non-zero, the rest state is straight and untwisted instead of the authored shape, so a curved or coiled rod springs toward straight rather than holding its modeled form. Any 'cosserat-rest-twist' still applies on top of it. Off by default, because a Cosserat rod's authored shape is normally its rest shape (a coil spring rests as a coil). Treated as a boolean flag. Cosserat rods only."));
    }

    // Granular (sand) material knobs. Defined only for the faceless particle
    // kind so the addon's `sand-*` params resolve at decode.
    if matches!(kind, ObjectKind::Points) {
        m.insert("sand-particle-mass".into(), entry(1e-3f64, "Sand Particle Mass",
            "Mass of a single sand particle, in kilograms (the addon authors it in grams and \
             converts). Must be positive."));
        m.insert("sand-friction".into(), entry(0.5f64, "Sand Friction",
            "Inter-grain Coulomb friction coefficient (dimensionless). Must be non-negative."));
        // The grain radius is sent via the standard `contact-offset` key (the
        // grain's physical contact skin), so there is no separate sand radius.
    }

    ParamHolder::new(m)
}

#[cfg(test)]
mod tests {
    /// The step-size limit holds at `param.set`, at both ends: the largest
    /// allowed step is accepted, anything larger and anything non-positive is
    /// refused by name, and the refused value is not stored.
    #[test]
    fn a_step_size_past_the_limit_is_refused_at_set() {
        let mut p = app_param();
        p.set("dt", super::MAX_STEP_SIZE).unwrap();
        assert!(matches!(p.get("dt").unwrap(), ParamValue::Float(v) if *v == super::MAX_STEP_SIZE));
        for bad in [super::MAX_STEP_SIZE * 1.5, 0.1, 0.0, -0.01, f64::NAN] {
            let refused = p.set("dt", bad);
            assert!(matches!(refused, Err(ParamError::StepSize(_))), "dt {bad} was accepted");
        }
        assert!(matches!(p.get("dt").unwrap(), ParamValue::Float(v) if *v == super::MAX_STEP_SIZE));
        assert!(matches!(p.set("dt", 1i64), Err(ParamError::StepSize(_))));
    }

    use super::*;

    #[test]
    fn set_refuses_a_value_of_another_kind() {
        let mut p = app_param();
        // A float for an on/off parameter used to reach the solver's parser.
        assert!(matches!(
            p.set("inactive-momentum", 0.05),
            Err(ParamError::WrongType { .. })
        ));
        assert!(matches!(p.set("frames", 1.5), Err(ParamError::WrongType { .. })));
        assert!(matches!(p.set("dt", true), Err(ParamError::WrongType { .. })));
        p.set("frames", 30.0).unwrap().set("fps", 30i64).unwrap();
        assert!(matches!(p.get("frames").unwrap(), ParamValue::Int(30)));
        assert!(matches!(p.get("fps").unwrap(), ParamValue::Float(v) if *v == 30.0));
    }

    #[test]
    fn app_param_holds_known_keys_with_correct_defaults() {
        let p = app_param();
        // Spot-check a representative spread.
        assert!(matches!(p.get("dt").unwrap(), ParamValue::Float(v) if (*v - 1e-3).abs() < 1e-15));
        assert!(matches!(p.get("frames").unwrap(), ParamValue::Int(300)));
        assert!(matches!(p.get("disable-contact").unwrap(), ParamValue::Bool(false)));
        assert_eq!(p.get("barrier").unwrap(), &ParamValue::String("cubic".into()));
        assert_eq!(p.get("gravity").unwrap(), &ParamValue::Vec3([0.0, -9.8, 0.0]));
    }

    #[test]
    fn set_chains_and_replaces_value() {
        let mut p = app_param();
        p.set("dt", 5e-4f64).unwrap().set("frames", 120i64).unwrap();
        assert_eq!(p.get("dt").unwrap(), &ParamValue::Float(5e-4));
        assert_eq!(p.get("frames").unwrap(), &ParamValue::Int(120));
    }

    #[test]
    fn set_unknown_key_errors() {
        let mut p = app_param();
        let err = p.set("not-a-param", 1.0f64).unwrap_err();
        match err {
            ParamError::NotFound(s) => assert_eq!(s, "not-a-param"),
            _ => panic!("expected NotFound"),
        }
    }

    #[test]
    fn clear_all_resets_values() {
        let mut p = app_param();
        p.set("dt", 5e-4f64).unwrap();
        assert_eq!(p.get("dt").unwrap(), &ParamValue::Float(5e-4));
        p.clear_all();
        assert_eq!(p.get("dt").unwrap(), &ParamValue::Float(1e-3));
    }

    #[test]
    fn get_desc_returns_metadata() {
        let p = app_param();
        let (name, desc) = p.get_desc("dt").unwrap();
        assert_eq!(name, "Step Size");
        assert!(desc.starts_with("Step size for the simulation."));
    }

    #[test]
    fn object_param_tri_has_baraff_witkin_default() {
        let p = object_param(ObjectKind::Tri);
        assert_eq!(p.get("model").unwrap(), &ParamValue::String("baraff-witkin".into()));
        assert_eq!(p.get("young-mod").unwrap(), &ParamValue::Float(1000.0));
        assert_eq!(p.get("density").unwrap(), &ParamValue::Float(1.0));
        assert_eq!(p.get("bend").unwrap(), &ParamValue::Float(10.0));
        // shrink-x/shrink-y exist on tri.
        assert!(p.get("shrink-x").is_ok());
    }

    #[test]
    fn object_param_tet_has_arap_default() {
        let p = object_param(ObjectKind::Tet);
        assert_eq!(p.get("model").unwrap(), &ParamValue::String("arap".into()));
        assert_eq!(p.get("density").unwrap(), &ParamValue::Float(100.0));
        // tet has plasticity but tet keeps bend-plasticity placeholders too.
        assert!(p.get("plasticity").is_ok());
        assert!(p.get("bend-plasticity").is_ok());
    }

    #[test]
    fn object_param_rod_lacks_plasticity() {
        let p = object_param(ObjectKind::Rod);
        assert_eq!(p.get("model").unwrap(), &ParamValue::String("arap".into()));
        // Rods don't have plasticity (Python source line 281 condition).
        assert!(p.get("plasticity").is_err());
        // But rods do have bend-plasticity (line 299).
        assert!(p.get("bend-plasticity").is_ok());
    }

    #[test]
    fn object_kind_from_str() {
        assert_eq!(ObjectKind::from_str("tri").unwrap(), ObjectKind::Tri);
        assert_eq!(ObjectKind::from_str("tet").unwrap(), ObjectKind::Tet);
        assert_eq!(ObjectKind::from_str("rod").unwrap(), ObjectKind::Rod);
        assert_eq!(ObjectKind::from_str("cosserat").unwrap(), ObjectKind::Cosserat);
        assert_eq!(ObjectKind::from_str("pdrd").unwrap(), ObjectKind::Pdrd);
        assert!(ObjectKind::from_str("blob").is_err());
    }

    /// The seven Cosserat keys with their defaults, in one place for the tests
    /// below.
    const COSSERAT_KEYS: [(&str, f64); 7] = [
        ("cosserat-shear", 1e3),
        ("cosserat-bend", 1e4),
        ("cosserat-twist", 1e4),
        ("cosserat-rest-twist", 0.0),
        ("cosserat-fix-ends", 0.0),
        ("cosserat-end-twist-rate", 0.0),
        ("cosserat-straight-rest", 0.0),
    ];

    #[test]
    fn object_param_cosserat_has_rotational_keys() {
        let p = object_param(ObjectKind::Cosserat);
        // Edge based like a rod: model stays arap, stretch rides young-mod,
        // and the position hinge is inert.
        assert_eq!(p.get("model").unwrap(), &ParamValue::String("arap".into()));
        assert_eq!(p.get("young-mod").unwrap(), &ParamValue::Float(1e4));
        assert_eq!(p.get("density").unwrap(), &ParamValue::Float(1.0));
        assert_eq!(p.get("bend").unwrap(), &ParamValue::Float(0.0));
        for (key, default) in COSSERAT_KEYS {
            assert_eq!(p.get(key).unwrap(), &ParamValue::Float(default), "{key}");
        }
        // Like a rod, no stretch plasticity; the sand knobs are absent.
        assert!(p.get("plasticity").is_err());
        assert!(p.get("sand-friction").is_err());
    }

    #[test]
    fn cosserat_keys_extend_the_rod_key_set_and_nothing_else_has_them() {
        // The frontend concatenates a plain rod's and a Cosserat rod's segment
        // params into one table by taking the union of their keys, which is
        // only sound when the Cosserat set is the rod set plus the seven keys.
        let rod = object_param(ObjectKind::Rod);
        let cosserat = object_param(ObjectKind::Cosserat);
        let mut expected: Vec<&str> = rod.key_list();
        expected.extend(COSSERAT_KEYS.iter().map(|(k, _)| *k));
        expected.sort_unstable();
        assert_eq!(cosserat.key_list(), expected);
        for kind in [
            ObjectKind::Tri,
            ObjectKind::Tet,
            ObjectKind::Rod,
            ObjectKind::Pdrd,
            ObjectKind::Points,
        ] {
            let p = object_param(kind);
            for (key, _) in COSSERAT_KEYS {
                assert!(p.get(key).is_err(), "{kind:?} must not carry {key}");
            }
        }
    }

    #[test]
    fn object_param_pdrd_zero_elastic() {
        let p = object_param(ObjectKind::Pdrd);
        assert_eq!(p.get("model").unwrap(), &ParamValue::String("pdrd".into()));
        assert_eq!(p.get("young-mod").unwrap(), &ParamValue::Float(0.0));
        assert_eq!(p.get("bend").unwrap(), &ParamValue::Float(0.0));
        assert_eq!(p.get("density").unwrap(), &ParamValue::Float(100.0));
        // Key-set parity with Tri/Tet for concat_tri_param: PDRD also
        // carries plasticity/plasticity-threshold and bend-plasticity*
        // placeholders even though they're ignored at runtime.
        assert!(p.get("plasticity").is_ok());
        assert!(p.get("plasticity-threshold").is_ok());
        assert!(p.get("bend-plasticity").is_ok());
    }

    #[test]
    fn tri_tet_pdrd_share_param_key_set_for_concat() {
        let tri = object_param(ObjectKind::Tri);
        let tet = object_param(ObjectKind::Tet);
        let pdrd = object_param(ObjectKind::Pdrd);
        let tri_keys = tri.key_list();
        let tet_keys = tet.key_list();
        let pdrd_keys = pdrd.key_list();
        assert_eq!(tri_keys, tet_keys, "Tri and Tet must share param keys for concat_tri_param parity");
        assert_eq!(tri_keys, pdrd_keys, "PDRD must share Tri's key set so concat_tri_param can mix shells and PDRD bodies");
    }

    #[test]
    fn key_list_and_items_round_trip() {
        let p = app_param();
        let keys = p.key_list();
        let items = p.items();
        assert_eq!(keys.len(), items.len());
        // Insertion-via-BTreeMap means alphabetical; that's stable.
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
    }
}
