// File: crates/ppf-cts-solver/src/driver/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! The CPU backend: a Rust implementation of the 19-symbol backend surface.
//!
//! This module is selected by the `cpu` cargo feature, which makes `build.rs`
//! compile no C++ library at all. It supplies the same `extern "C"` symbols the
//! CUDA library exports, with `#[no_mangle]`, so the unconditional `extern "C"`
//! blocks in `backend.rs`, `main.rs` and `status_writer.rs` resolve here instead
//! and not one of their call sites moves. That property is the reason the
//! backend seam is worth keeping exactly where it is.
//!
//! # What this backend currently does
//!
//! It steps solids (tets), the SHELL MEMBRANE and SHELL BENDING, the ROD
//! STRETCH and ROD BENDING, STRAIN LIMITING on both shell faces and rods, and
//! SELF-CONTACT between meshes, under implicit Euler with projected Newton and
//! a block-Jacobi PCG, with exact Dirichlet pins, soft pull pins, the air
//! damper and the isotropic drag. All four shell material models are
//! assembled; the shell hinge carries its directional stiffness and both
//! bending terms carry their lagged Rayleigh damping; both strain limiters
//! carry their barrier AND the time of impact that truncates a step, which is
//! what makes an authored limit a bound rather than a discouragement. Every
//! other scene class is refused BY NAME AND BY COUNT at `initialize()`, and an
//! element class is several capabilities rather than one: a shell face's
//! inflate pressure keeps an entry of its own.
//!
//! The refusal is not a placeholder that will be forgotten: plan Decision 3
//! makes a named refusal the second of the two conditions that define
//! completeness, and the reason it is written first is that a backend which
//! quietly ran a scene it cannot solve would write a full run of plausible
//! frames with nothing in the output to say so. Each subsystem deletes exactly
//! the refusal it implements, in the commit that implements it.
//!
//! CONTACT IS LIVE, AND IT LANDED AS THREE PIECES AT ONCE. Non-penetration is
//! enforced structurally by the ACCD CCD-filtered line search plus
//! `check_intersection`, NOT by the barrier, which is a cubic energy finite at
//! the surface. A build carrying the barrier and only one of the other two
//! would COMPLETE and exit 0 while surfaces passed through each other, which is
//! the one outcome worse than a blanket refusal, so the refusal came off only
//! when all three were live together. `super::contact` holds them.
//!
//! Geometry that is not part of the solved namespace has the same shape and the
//! same rule. `super::collider` holds the analytic sphere and floor, which need
//! no hierarchy and so are assembled outside the `disable-contact` gate;
//! `super::contact` holds the rest-pose static collision mesh, whose three pair
//! types are assembled, swept and scanned beside the self-contact ones.
//!
//! `super::assemble::stitch` holds the cross-stitch, whose six-slot
//! barycentric spring lands in the fixed matrix between the elastic layers and
//! the `tmp_fixed` snapshot.
//!
//! What contact still refuses is refused BY ITS OWN NAME rather than by one
//! blanket entry: the SAND grain angular degree of freedom keeps a refusal.
//!
//! # Two gates, one function
//!
//! `refusal::scene_refusals` is called at `initialize()` AND again at the top of
//! every `advance()`. The second call is not redundancy for its own sake: the
//! host rebuilds the pin constraint from the schedule every step, so a scene can
//! gain a torque group at t = 2 that a gate running only at t = 0 never saw.
//! Sharing one function is what makes it impossible for the gate and the driver
//! to disagree about which scenes are steppable.
//!
//! `refusal::material_defects` is a THIRD gate and runs only at `initialize()`,
//! which is not an oversight: it reads the scene's material table, and a
//! material is fixed when the scene is built, so a second call would ask a
//! question whose answer cannot have changed. It is reported apart from the
//! refusals because it names a defect in the scene rather than a capability
//! this backend lacks.
//!
//! # The surface is honest even where the solver is absent
//!
//! A refusal covers the SOLVE. It does not cover the entry points the host
//! calls around a solve, and those are the dangerous ones, because an empty
//! body there returns success: a pin that never moves, a keyframe that is
//! dropped, a position gather that hands back zeros, a collision window that
//! never closes. Each of those produces a full run of plausible frames with
//! nothing in the output to say so, which is the one failure mode this backend
//! exists to make impossible. They are therefore implemented here whether or
//! not the driver that would consume them exists yet.
//!
//! # The fatal vocabulary this backend uses
//!
//! `crates/ppf-cts-formats/src/status/mod.rs` defines the codes; a run that
//! stamps the same one for everything tells a reader nothing. What each means
//! here, and where it can come from:
//!
//! | code | meaning here | live today |
//! |---|---|---|
//! | 1 `INIT_INTERSECTION` | an intersection found at `initialize()` | yes: the scan over the previous and the current positions, and no other path may borrow this code |
//! | 2 `OOM` | an allocation this backend could not make | yes: the collision-window table, and every driver buffer, which is sized at `initialize()` through `try_reserve` so a scene too large for the machine is a named refusal rather than a process abort |
//! | 3 `CUDA_DRIVER` | never applies: there is no driver | no, and never |
//! | 4 `SOLVER_INVARIANT` | a host-side contract violated before any kernel ran | yes |
//! | 5 `DEVICE_ASSERT` | an index a kernel range was about to dereference | yes: a constraint's vertex index, a tet's vertex or material index, and the vertex-face adjacency, all checked before the range that would read them |
//! | 6 `WATCHDOG_TIMEOUT`, 7 `ARCH_UNSUPPORTED` | GPU-only conditions | no |
//!
//! Code 1 having no site is stated rather than filled: taking it for a nearby
//! failure would make the one code that means "this scene starts already
//! penetrating" mean something else, and that is the code the penetration gate
//! reports through.

use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Mutex;

use crate::data::{
    Constraint, DataSet, IntersectionRecord, MaterialParamUpdate, ParamSet, RestShapeUpdate,
    StepResult,
};

mod assemble;
// EVERY `rust` ENTRY RENDERING, COMPILED. `kernels` includes the ones this
// driver dispatches; this module includes all of them, so a rendering nothing
// dispatches is still read by rustc. Nothing here is dispatchable and nothing
// constructs a record; read its own comment for what that buys and what it
// deliberately does not.
mod generated_entries;
mod collider;
mod collision_window;
pub(crate) mod fluid_sim;
pub(crate) mod force_field;
pub mod contact;
pub(crate) mod bend_friction;
pub(crate) mod carried;
mod constraint;
mod cosserat;
pub(crate) mod cut_solve;
mod dirichlet;
mod dump_linsys;
pub(crate) mod friction_memory;
/// The aggregate lock's projector: the dispatches that build the feasible
/// correction for a locked group and remove the constraint-space component from
/// a search direction.
mod lock;
/// The aggregate lock's host arithmetic: the per-group 3x3 and 4x4 reductions,
/// computed on the host in double precision.
mod lock_math;
pub(crate) mod plasticity;
mod refusal;
/// The rotational run state a checkpoint carries beside the positions.
pub(crate) mod run_state;
/// The PDRD reduced six-DOF solve's host orchestration.
mod pdrd;
pub(crate) mod limiting;
pub(crate) mod pinch;
pub(crate) mod unresolved;
mod rest_shape;
mod restitution;
/// The PDRD reduction's topology: which vertices a rigid body carries, and
/// where every free vertex sits in the reduced vector.
mod rigid_map;
mod devsort;
mod scan;
mod schwarz;
mod multigrid;
mod multigrid_grid;
mod scene;
mod seed;
mod state;
mod step;
pub mod stitch_line;
pub mod tie;
#[cfg(test)]
mod test_scene;
pub mod bvh;
// Reached from its own tests and from nowhere else; see its module docs.
#[cfg(test)]
pub mod csr;
// The launch table: one compiled entry point per kernel id. The device that
// consumes it is the compute crate's.
pub(crate) mod launch;
pub mod kernels;
pub mod fixedcsr;
pub mod log;
pub mod ccd;
pub mod dyncsr;
pub mod intersection;
pub mod lbvh;
pub mod operator;
pub mod pcg;
pub mod reduce;
// `par_stable_sort_by_key` is called from `bvh.rs`'s test oracle
// `primitive_order`, and `stable_sort_by_key` is the serial reference the
// module's own tests hold it to; no production path calls either.
#[cfg(test)]
pub mod sort;
pub mod spmv;

pub use refusal::scene_refusals;

/// Borrow the collision-window table for one step.
///
/// The driver holds this for the whole step rather than asking per pass: the
/// masks are read by every broad-phase query and by the intersection scan, and
/// a table installed between two of those reads would give one step two
/// different answers about which geometry collides.
pub(crate) fn lock_collision_windows(
) -> Option<std::sync::MutexGuard<'static, CollisionWindows>> {
    COLLISION_WINDOWS.lock().ok()
}

use collision_window::CollisionWindows;
use scene::{Fatal, FatalResult, SceneView};

/// Fatal reason for the current process, mirroring `g_ppf_fatal_code` in
/// `src/kernels/main/fatal.hpp`. Read through `fatal_code()` by
/// `status_writer::atexit_fatal_hook`.
static FATAL_CODE: AtomicU8 = AtomicU8::new(0);

/// First-writer-wins latch for the fatal detail.
///
/// Several rayon workers can trip the same invariant in the same step, and the
/// first one to arrive is the one that describes the failure; a later writer
/// would overwrite a precise report with a consequence of it. The C++ backend
/// gets this property from being single-threaded on the host side, so it is one
/// of the few places the Rust backend needs a mechanism where CUDA needed none.
static FATAL_LATCHED: AtomicBool = AtomicBool::new(false);

/// Process-lived storage for the detail string.
///
/// `fatal_detail()` hands out a `*const c_char` that the caller reads after
/// the run, so the buffer must outlive every borrow of it; a `String` returned
/// by value could not satisfy that through a C signature.
static FATAL_DETAIL: Mutex<Option<std::ffi::CString>> = Mutex::new(None);

/// The live scene, set by `initialize()`.
///
/// The pointers inside `DataSet` are owned by the Rust caller in `backend.rs`
/// and outlive the run, so this stores the pointer rather than the struct.
static SCENE: Mutex<Option<Scene>> = Mutex::new(None);

/// The scene's collision-window table, installed once at `initialize()`.
static COLLISION_WINDOWS: Mutex<CollisionWindows> = Mutex::new(CollisionWindows::new());

/// The Newton driver's buffers and this step's pin copy.
///
/// One per process, as the scene is: `initialize()` sizes it and every step
/// reuses it, so a Newton iteration allocates nothing. See `state::SolverState`
/// for why the pins are COPIED here rather than borrowed.
static SOLVER: Mutex<Option<state::SolverState>> = Mutex::new(None);

/// The backend, and the only way the driver reaches one.
///
/// Held beside the solver state rather than inside it, because the two are the
/// two halves this seam separates: the state is the DRIVER's (the Newton
/// iterate, the matrices, the trees), and this is the BACKEND's (allocation, the
/// ranged launch, the diagnostic transport). A driver written against
/// `Device` is what the CUDA and Metal backends will be handed unchanged; see
/// `ppf_cts_compute`.
///
/// `Option` because `launch::host_device` is not a `const fn`, not because a run can
/// proceed without one.
static DEVICE: Mutex<Option<launch::Backend>> = Mutex::new(None);

/// Take the backend for the duration of one host entry point.
///
/// # Panics
/// Never: a poisoned lock is reported through the caller's own fatal path
/// rather than unwrapped here.
fn with_device<T>(
    body: impl FnOnce(&mut launch::Backend) -> FatalResult<T>,
) -> FatalResult<T> {
    use ppf_cts_compute::Device as _;
    let mut guard = DEVICE.lock().map_err(|_| {
        Fatal::invariant(
            "solver driver: the backend lock is poisoned, so an earlier failure went unreported",
        )
    })?;
    let device = guard.get_or_insert_with(launch::backend);
    // THE WORK OF ONE ENTRY POINT IS REPORTED BY IT. A check that failed in work
    // no read has waited for yet comes back here rather than from the next call.
    // A failing body waits too: work it queued before it failed may hold the
    // check that explains the failure, and the process is about to exit.
    let outcome = body(device);
    let settled = device.wait();
    // A read reports the checks of every kernel before it, and its caller wraps
    // what it gets in a message about the read, so the check itself is taken
    // from the device.
    match device.take_late_failure().map_or(settled, Err) {
        Err(fault) => Err(Fatal::from(fault)),
        Ok(()) => outcome,
    }
}

/// Open this build's device the way a run does and say what it is called.
///
/// For `ppf-contact-solver --probe`. The device is opened afresh and dropped at
/// the end of this call, never stored in [`DEVICE`], because a probe runs no
/// step and the process exits right after.
pub(crate) fn probe_device() -> Result<String, String> {
    use ppf_cts_compute::Device as _;
    launch::try_backend().map(|device| device.info().device_name.clone())
}

struct Scene {
    dataset: *const DataSet,
    /// MUTABLE, because the step writes back through it.
    ///
    /// `advance()` commits `prev_dt` and advances `time` on the host's own
    /// record, which is what the CUDA backend does through its `ParamSet *`
    /// and what the next step's velocity reconstruction and `backend.rs`'s
    /// checkpoint both read. `backend.rs` declares the entry point as
    /// `*const ParamSet` for every backend, so the write side of that contract
    /// is recovered here, once, rather than at each site.
    param: *mut ParamSet,
}

impl Scene {
    /// True when both records are still addressable.
    ///
    /// The check exists so `advance()` can tell "no scene was initialized" from
    /// "a scene was initialized and this backend cannot step it", which are
    /// different defects and would otherwise produce the same message.
    fn is_live(&self) -> bool {
        !self.dataset.is_null() && !self.param.is_null()
    }
}

// The scene record is reachable from the FFI entry points, which the host may
// call from any thread. Both pointers address memory owned by `backend.rs` for
// the whole run and neither is written through here.
unsafe impl Send for Scene {}

/// Stamp a fatal reason, first writer wins.
pub(crate) fn set_fatal(code: u8, detail: impl Into<String>) {
    if FATAL_LATCHED.swap(true, Ordering::SeqCst) {
        return;
    }
    FATAL_CODE.store(code, Ordering::SeqCst);
    let text = detail.into();
    // A NUL inside the message would truncate it at the C boundary, so it is
    // replaced rather than allowed to silently shorten the report.
    let text = text.replace('\0', "?");
    if let Ok(mut slot) = FATAL_DETAIL.lock() {
        *slot = std::ffi::CString::new(text).ok();
    }
}

/// Stop the run where the invariant broke, the way the C++ backends do.
///
/// `exit`, not `abort` or a panic: `abort()` skips the exit handlers and an
/// unwind out of an `extern "C"` function would not reach them either. Both
/// channels carry the message, because `initialize()` can fail before the
/// frontend has a logger attached and stderr is what a terminal sees.
///
/// THE TERMINAL RECORD IS STAMPED HERE, NOT LEFT TO THE `atexit` HOOK. Rust's
/// `process::exit` is `ExitProcess` on Windows, which never runs the C runtime's
/// `atexit` handlers, so a hook-only path leaves `status.cbor` with no outcome
/// and the server reads a named refusal as a crash by absence. The stamp is
/// first-writer-wins, so the hook running afterward on Unix changes nothing.
fn fatal_exit(fatal: Fatal) -> ! {
    // NO BACKEND NAME. This driver is shared by all three, so naming one here
    // is wrong on two of them: a CUDA run and a Metal run both reported
    // "### cpu: FATAL" until this was corrected, which sends whoever reads the
    // failure to the wrong backend. Every other `###` line in this driver names
    // the CONDITION and not the machine.
    ::log::error!("### FATAL: {}", fatal.detail);
    eprintln!("### FATAL: {}", fatal.detail);
    set_fatal(fatal.code, fatal.detail);
    crate::status_writer::stamp_fatal();
    std::process::exit(1);
}

/// The live scene, or a fatal naming the entry point that arrived too early.
///
/// The host's step loop calls `initialize()` first and stops the run when it
/// returns false, so reaching one of these entry points before that is a defect
/// in the caller rather than a mode this backend supports. Without the check it
/// would be a null dereference, or worse a quiet return that looks like a
/// keyframe with nothing in it.
fn require_scene(who: &str) -> SceneView {
    let live = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| (scene.is_live(), scene.dataset)));
    match live {
        Some((true, dataset)) => {
            // Safety: `backend.rs` owns the `DataSet` for the whole run and it
            // was non-null when `initialize()` stored it.
            unsafe { SceneView::new(dataset) }
        }
        _ => fatal_exit(Fatal::invariant(format!(
            "solver driver: {who} was called before initialize() succeeded"
        ))),
    }
}

// ---------------------------------------------------------------------------
// The 19-symbol surface.
//
// Every one is present from the first commit, including the three that are easy
// to miss because they are declared outside `backend.rs`: `set_log_path` lives
// in `main.rs`, and `fatal_code` / `fatal_detail` in `status_writer.rs`.
// A missing symbol is a link failure rather than a silent gap, which is why the
// stubs are written before any physics.
// ---------------------------------------------------------------------------

/// # Safety
/// `data_dir` must be a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn set_log_path(data_dir: *const c_char) {
    if data_dir.is_null() {
        return;
    }
    // KEEP THE PATH. Creating the directory and then dropping it would leave no
    // per-step indicator stream writable: `advance.iter.out`,
    // `advance.SL_toi.out` and `advance.max_sigma.out` are how a lost PCG
    // residual denominator is diagnosed, and their absence reads as a run that
    // produced no indicators rather than as a backend with no channel.
    //
    // THE LINE BELOW IS `debug!` AND NOT `info!`, because a default run already
    // announces the directory: `log::set_path` prints
    // `* data_directory_path path = ...` bare through `message`, in the same
    // mark-shaped vocabulary as the rest of the streamed transcript. A second
    // line saying the same thing in this driver's own words would put two
    // spellings of one fact in the default stream.
    match CStr::from_ptr(data_dir).to_str() {
        Ok(path) => {
            if log::set_path(std::path::Path::new(path)) {
                ::log::debug!("solver driver: log path {path}");
            }
        }
        Err(error) => {
            // Reported rather than swallowed: a path this backend cannot read
            // is a path whose streams silently go nowhere.
            ::log::warn!("solver driver: the log path is not valid UTF-8 ({error})");
        }
    }
}

#[no_mangle]
pub extern "C" fn fatal_code() -> u8 {
    FATAL_CODE.load(Ordering::SeqCst)
}

#[no_mangle]
pub extern "C" fn fatal_detail() -> *const c_char {
    // The guard keeps the pointer valid for the caller: the CString stays owned
    // by the static, and only its interior pointer is handed out.
    static EMPTY: &[u8] = b"\0";
    match FATAL_DETAIL.lock() {
        Ok(slot) => match slot.as_ref() {
            Some(text) => text.as_ptr(),
            None => EMPTY.as_ptr() as *const c_char,
        },
        Err(_) => EMPTY.as_ptr() as *const c_char,
    }
}

/// Refuse a CPU that cannot run the instructions the kernels were built for.
///
/// `build.rs` compiles the shared bodies at an ISA baseline carrying FMA
/// (`x86-64-v3` by default), because a contraction POLICY alone cannot fuse into
/// an instruction the target lacks and the resulting non-contracting oracle
/// disagrees with CUDA and Metal by a wrong tolerance rather than a wrong answer.
/// The cost of that baseline is that an older CPU meets an unknown opcode.
///
/// Without this check that arrives as `SIGILL` from inside a shared body, which
/// names neither the cause nor the fix. With it, the run stops at `initialize()`
/// saying which feature is missing and which environment variable rebuilds for
/// this machine.
///
/// The detection itself is safe to run here: `is_x86_feature_detected!` expands
/// to a CPUID query in the RUST crate, which is not built at the raised
/// baseline, so nothing in this function can be the illegal instruction it is
/// looking for.
fn check_host_baseline() -> Result<(), String> {
    let built = env!("PPF_HOST_BASELINE_BUILT");
    #[cfg(target_arch = "x86_64")]
    {
        // Only the default baseline is decomposed into features. A caller who
        // overrode PPF_HOST_BASELINE chose the target and owns the consequence.
        if built == "x86-64-v3" {
            let missing: Vec<&str> = [
                ("avx", is_x86_feature_detected!("avx")),
                ("avx2", is_x86_feature_detected!("avx2")),
                ("fma", is_x86_feature_detected!("fma")),
                ("bmi1", is_x86_feature_detected!("bmi1")),
                ("bmi2", is_x86_feature_detected!("bmi2")),
            ]
            .iter()
            .filter(|(_, present)| !present)
            .map(|(name, _)| *name)
            .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "solver driver: the shared kernel bodies were compiled for the \
                     {built} baseline, and this CPU is missing {}. Running them \
                     would trap on an unknown instruction inside a kernel. \
                     Rebuild with PPF_HOST_BASELINE set to a baseline this machine \
                     carries (for example x86-64-v2), accepting that a baseline \
                     without FMA makes this backend a non-contracting oracle that \
                     disagrees with CUDA and Metal.",
                    missing.join(", ")
                ));
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // THE AARCH64 BASELINE IS A TUNING MODEL, NOT A FEATURE SET, WHICH IS
        // WHY THIS BRANCH VERIFIES LESS THAN THE x86 ONE ABOVE AND SAYS SO.
        //
        // On macOS, `-mcpu=apple-m1` asks clang to SCHEDULE for that core. It
        // does not require an instruction a later Apple part lacks, because every
        // Apple Silicon Mac is an M1 or newer, so the floor cannot be missed by a
        // machine capable of running this binary at all. On every other aarch64
        // target no core is requested and the recorded baseline is "none": the
        // bodies are built for the ARMv8 baseline, which every such machine
        // carries and which already includes FMA. Either way there is no CPUID
        // decomposition to do and nothing that would trap.
        //
        // What WOULD trap is an override: a caller who set PPF_HOST_BASELINE to
        // a core newer than the running machine gets instructions it may not
        // have. `std::arch::is_aarch64_feature_detected!` cannot answer "is this
        // an M2", so that case is not detectable here and is the caller's own,
        // exactly as an x86 override is. Named rather than silently skipped.
        let _ = built;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        // No baseline is requested on any other architecture, so there is
        // nothing to verify. Named rather than silently skipped.
        let _ = built;
    }
    Ok(())
}

/// # Safety
/// `data` and `param` must point at live `DataSet` / `ParamSet` records that
/// outlive the run, as `backend.rs` guarantees.
#[no_mangle]
pub unsafe extern "C" fn initialize(data: *const DataSet, param: *const ParamSet) -> bool {
    // Name: Initialization Time
    // Format: list[(time, ms)]
    // Description:
    // Total wall-clock time in milliseconds spent inside the one-time
    // solver initialization (buffer allocation, contact setup, initial
    // LBVH build, initial intersection check). Only a single record is
    // expected, written when the initialize scope exits. The leading
    // time column is the simulation time at the moment of recording,
    // which is 0 for initialization.
    let _section = log::Section::new("initialize");
    // The block above DECLARES the channel, and it sits immediately above the
    // call because `parsers.rs` registers a channel only when a `Name:` field
    // precedes it and treats every comment line after `Description:` as the
    // text. A note of ours inside that run would become part of what the addon
    // shows, so this one is below.
    //
    // DECLARED FIRST SO IT DROPS LAST, which matters more here than in a step:
    // this function has a dozen early `return false` paths and every one of
    // them is a setup failure a reader wants the footer for.
    if data.is_null() || param.is_null() {
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            "solver driver: initialize() received a null DataSet or ParamSet",
        );
        return false;
    }

    if let Err(message) = check_host_baseline() {
        ::log::error!("{message}");
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            message,
        );
        return false;
    }

    if let Ok(mut slot) = SCENE.lock() {
        *slot = Some(Scene {
            dataset: data,
            param: param as *mut ParamSet,
        });
    }

    // THE MATERIAL GATE RUNS FIRST, and it is a different question from the
    // capability gate below. An element naming a model its own element kind has
    // no form of is a defect in the SCENE, which the CUDA backend answers with a
    // live device assert inside the assembly, so reporting it before the
    // refusals keeps a user from being sent to a host that fails the same way.
    // The elastic assembly's own dispatch returns the same verdict per element;
    // see `refusal::material_defects` for why the answer is knowable here and
    // what asking the device for it instead would cost.
    let defects = refusal::material_defects(&*data);
    if !defects.is_empty() {
        let mut message = String::from(
            "this scene names an elastic model on an element kind that has no form of it, which \
             no backend can assemble:",
        );
        for defect in &defects {
            message.push_str("\n  - ");
            message.push_str(&defect.describe());
        }
        message.push_str(
            "\nCorrect the material on those elements. A CUDA host answers the same scene with a \
             live device assert inside the elastic assembly.",
        );
        ::log::error!("{message}");
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            message,
        );
        return false;
    }

    // The capability gate. Every scene class this backend cannot solve is named
    // here with the count that was found, before a frame is written.
    let refusals = scene_refusals(&*data, &*param);
    if !refusals.is_empty() {
        let mut message = String::from(
            "the CPU backend cannot solve this scene yet, and refuses it rather \
             than writing frames computed for a different problem:",
        );
        for refusal in &refusals {
            message.push_str("\n  - ");
            message.push_str(&refusal.describe());
        }
        message.push_str(
            "\nRun this scene on a CUDA host. Each entry is removed in the change \
             that implements it.",
        );
        ::log::error!("{message}");
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            message,
        );
        return false;
    }

    // The scene is accepted, so size the driver's buffers now: an allocation
    // inside a Newton iteration has no good answer, while one here can be
    // reported before a frame is written.
    let mut allocated = state::SolverState::default();
    if let Err(fatal) = with_device(|device| allocated.allocate(device, &*data)) {
        ::log::error!("{}", fatal.detail);
        set_fatal(fatal.code, fatal.detail);
        return false;
    }
    // THE TRANSLATION-LOCK INVARIANT, ON THE SEEDED POSE. A scene whose
    // authored pose already violates its own lock is reported here rather than
    // after a step has moved it, so the verdict names the scene instead of the
    // solve.
    {
        let groups = (*data).translation_lock.size as usize;
        if groups > 0 {
            // Safety: the scene is live and holds `groups` lock records.
            let locks: &[crate::data::TranslationLock] =
                std::slice::from_raw_parts((*data).translation_lock.data, groups);
            let rows = lock::RowInputs {
                lock_index: allocated.translation_lock_index.handle(),
                locks: allocated.translation_lock.handle(),
                prop: allocated.prop_vertex.handle(),
                positions: allocated.positions.handle(),
                dof_mask: allocated.dof_mask.handle(),
                initial: allocated.translation_lock_initial.handle(),
            };
            let seeded = allocated.positions.handle();
            let vertices = allocated.sizes.vertices;
            let state::SolverState {
                lock_drift,
                lock_max_displacement,
                ..
            } = &mut allocated;
            if let Err(fatal) = with_device(|device| {
                lock::check_invariant(
                    device,
                    rows,
                    seeded,
                    locks,
                    lock_drift,
                    lock_max_displacement,
                    vertices,
                    "initial state",
                )
            }) {
                // A resumed pose was simulated: what it breaks is a lock the
                // scene did not hold while it was.
                let detail = if (*param).time > 0.0 {
                    format!(
                        "the saved state cannot be resumed under this scene's translation lock, \
                         which was added or tightened after its frames were simulated; resume \
                         with the lock as it was, or run from the start ({})",
                        fatal.detail
                    )
                } else {
                    fatal.detail
                };
                ::log::error!("{detail}");
                set_fatal(fatal.code, detail);
                return false;
            }
        }
    }

    // THE ANALYTIC COLLIDER LAYER, allocated on every scene: a sphere and a
    // floor are assembled outside the `disable-contact` gate, so a scene that
    // set it still needs this.
    match with_device(|device| collider::Analytic::allocate(device, &*data)) {
        Ok(analytic) => allocated.analytic = Some(analytic),
        Err(fatal) => {
            ::log::error!("{}", fatal.detail);
            set_fatal(fatal.code, fatal.detail);
            return false;
        }
    }
    // THE CONTACT SUBSYSTEM AND THE INITIAL PENETRATION CHECK. A scene that
    // starts already tangled cannot be fixed by any step, so it is reported
    // here, before a frame is written, under the one error code that means
    // exactly that.
    if !(*param).disable_contact {
        let mut live = match with_device(|device| contact::Contact::allocate(device, &*data)) {
            Ok(live) => live,
            Err(fatal) => {
                ::log::error!("{}", fatal.detail);
                set_fatal(fatal.code, fatal.detail);
                return false;
            }
        };
        // The masks are not applied here: the collision window table may not
        // have been installed yet, and a scene that starts intersecting is
        // intersecting whether or not the pair is scheduled to collide later.
        let windows = contact::Windows::default();
        // The seeded device copies, which `allocate` above filled from the
        // scene. The build-time pose is the same on both sides here.
        let prev = allocated.positions_prev.handle();
        let curr = allocated.positions.handle();
        let mesh_refs = allocated.refs();
        // THE TREES ARE BUILT ONCE, OVER `curr`, AND BOTH POSES ARE SCANNED
        // AGAINST THEM: `rebuild_trees` below fits every BVH to `vertex.curr`,
        // and the loop after it runs `check_intersection` on `prev` and then on
        // `curr` with no rebuild between them.
        //
        // REBUILDING PER POSE IS NOT THE SAFER READING OF THE SAME CHECK, it is
        // a different one. Boxes fitted to `prev` bound that pose tightly, so a
        // per-pose rebuild finds pairs the `curr`-fitted boxes do not, and this
        // gate REFUSES a scene: tightening it here declines scenes that are
        // legal, which costs a user a run rather than costing a guarantee. At
        // `initialize()` the two poses are the authored one on a fresh scene
        // and one step apart on a resume, so the boxes bound both.
        let initial_lbvh = std::time::Instant::now();
        if let Err(fatal) =
            with_device(|device| live.rebuild_trees(device,mesh_refs, curr, windows))
        {
            ::log::error!("{}", fatal.detail);
            set_fatal(fatal.code, fatal.detail);
            return false;
        }
        // Name: Initial LBVH Build Time
        // Format: list[(time, ms)]
        // Map: initial_lbvh_build
        // Description:
        // Wall-clock time in milliseconds to build the initial LBVH (Linear
        // Bounding Volume Hierarchy) over faces, edges, and vertices at the
        // start of the simulation, including the collision-mesh BVH. Only a
        // single record is expected.
        log::mark("initialize", "lbvh_build", initial_lbvh.elapsed());
        // THE SCAN'S OWN TIMER, one scope spanning BOTH poses. It is marked on
        // the failure path as well as the clean one (see the `log::mark` beside
        // the `return false` below), so a scene refused for starting tangled
        // still reports what the scan cost.
        let initial_scan = std::time::Instant::now();
        for (pose, which) in [(prev, "previous"), (curr, "current")] {
            let scan = with_device(|device| {
                live.check_intersection(device, mesh_refs, pose, windows)
            });
            let report = match scan {
                Ok(report) => report,
                Err(fatal) => {
                    ::log::error!("{}", fatal.detail);
                    set_fatal(fatal.code, fatal.detail);
                    return false;
                }
            };
            publish_intersection_records(&report);
            // THE CLEAN PATH SAYS SO, and that is not noise. This scan is the
            // gate that refuses a scene which starts already tangled, and a
            // gate nothing can observe is not a gate: a fixture asserting it
            // ran, and a reader asking whether it did, both have nothing to
            // read when it passes silently. The same work is timed as the
            // `check_intersection` channel below, published as
            // `initial_check_intersection`.
            //
            // INSIDE THE BRANCH, not before it. Logged unconditionally this
            // line asserts the scan found nothing and then the next one says
            // what it found, which is a log contradicting itself one line
            // later.
            if report.is_clean() {
                ::log::info!(
                    "check intersection: the scene's {which} positions carry \
                     no intersecting pair"
                );
            } else {
                let mut message = format!(
                    "### intersection detected: the scene's {which} positions carry {} \
                     intersecting pair(s). A run cannot start from a tangled state: no step \
                     can separate geometry that already crosses, so the solver would either \
                     stall or report the same pairs every frame. Separate the geometry, or \
                     mark the pairs with an intersection allowance if the tangle is authored",
                    report.found
                );
                // ALLOW EXISTING INTERSECTIONS DOES NOT REACH THIS PAIR, and
                // the solver will not extend it. The links are exactly what the
                // scene-build check found, and that check measures the start pose
                // in double precision on float positions while this scan measures
                // it in the solver's own arithmetic, so a pair at the edge of
                // crossing can read clean to one and crossing to the other. Adding the pair
                // here would give the allowance a second source the host gate
                // never saw, so the run stops and names it instead.
                if (*data).start_link.size > 0 {
                    let named: Vec<String> = report
                        .records
                        .iter()
                        .take(4)
                        .map(intersection::describe_record)
                        .collect();
                    message.push_str(&format!(
                        ". This scene uses Allow Existing Intersections, which exempts only \
                         the pairs the scene-build check found; these are not among them \
                         (first: {}). The build check and this scan measure the start pose \
                         at different precision, so a pair at the edge of crossing can pass \
                         one and fail the other. Move the pair clear of each other or further \
                         into each other, so both checks agree",
                        named.join(", ")
                    ));
                }
                ::log::error!("{message}");
                set_fatal(
                    ppf_cts_formats::status::error_code::INIT_INTERSECTION,
                    message,
                );
                log::mark("initialize", "check_intersection", initial_scan.elapsed());
                return false;
            }
        }
        // Name: Initial Intersection Check Time
        // Format: list[(time, ms)]
        // Map: initial_check_intersection
        // Description:
        // Wall-clock time in milliseconds spent scanning the previous and
        // current vertex positions for self-intersections at the start of
        // the simulation. Only a single record is expected. Useful for
        // diagnosing geometry that begins the simulation already tangled.
        log::mark("initialize", "check_intersection", initial_scan.elapsed());
        allocated.contact = Some(live);
    }

    if let Ok(mut slot) = SOLVER.lock() {
        *slot = Some(allocated);
    }

    true
}

/// # Safety
/// `result` must point at a writable `StepResult`.
#[no_mangle]
pub unsafe extern "C" fn advance(result: *mut StepResult) {
    if result.is_null() {
        return;
    }
    // Opened pessimistic: every field is overwritten by a successful step, and
    // a failure before the driver runs leaves a record that says no progress
    // was made rather than one that says a clean step was taken.
    (*result).time = 0.0;
    (*result).ccd_success = true;
    (*result).pcg_success = true;
    (*result).intersection_free = true;
    (*result).newton_progress = false;
    (*result).pin_feasible = true;
    (*result).contact_separated = true;

    let live = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| (scene.is_live(), scene.dataset, scene.param)));
    let Some((true, dataset, param)) = live else {
        fatal_exit(Fatal::invariant(
            "solver driver: advance() was called before initialize() succeeded",
        ));
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        fatal_exit(Fatal::invariant(
            "solver driver: initialize() accepted this scene without sizing the solver state",
        ));
    };
    // Safety: `backend.rs` owns both records for the whole run, and the host's
    // step loop calls one backend entry point at a time, so no other reference
    // to the scene's buffers is alive here.
    match with_device(|device| step::advance(device, &*dataset, param, state)) {
        Ok(outcome) => *result = outcome,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// Copy the committed positions into the arrays `backend.rs` reads.
///
/// `fetch()` copies `vertex.curr` and `vertex.prev` device-to-host. The solve
/// runs over device allocations (`SolverState::positions`), so the host `CVec`s
/// inside `DataSet` still hold the pose the step began from until this function
/// writes them.
///
/// AN EMPTY OR SILENTLY-FAILING `fetch()` IS THE FROZEN-ANIMATION DEFECT, and it
/// is a measured one: every frame writes the build-time pose, the run completes,
/// and nothing in the output says the solve was discarded. So every path out of
/// this function either copies or is fatal, and none returns quietly.
#[no_mangle]
pub extern "C" fn fetch() {
    let Some(dataset) = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| scene.dataset))
    else {
        fatal_exit(Fatal::invariant(
            "solver driver: fetch() was called with no live scene, so the frame would carry the \
             build-time pose with nothing in the output saying so",
        ));
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        fatal_exit(Fatal::invariant(
            "solver driver: fetch() was called before initialize() sized the solver state",
        ));
    };
    let vertices = state.sizes.vertices;
    if vertices == 0 {
        return;
    }
    let downloaded = with_device(|device| {
        state
            .positions
            .download(device)
            .and_then(|()| {
                if state.restitution_active {
                    state.positions_last.download(device)
                } else {
                    state.positions_prev.download(device)
                }
            })
            // THE STATISTICS COUNTER RIDES THE SAME READBACK: it is per-frame
            // telemetry, so it is read once at the frame boundary rather than
            // per Newton iteration, and it carries the count the LAST
            // iteration's assembly deposited.
            .and_then(|()| state.statistics_contact_count.download(device))
            .map_err(|fault| {
                Fatal::invariant(&format!(
                    "solver driver: the committed positions could not be read back ({fault:?}), \
                     so this frame would carry the previous pose with nothing in the output \
                     saying so"
                ))
            })
    });
    if let Err(fatal) = downloaded {
        drop(guard);
        fatal_exit(fatal);
    }
    // Safety: `backend.rs` owns the dataset for the whole run and calls one
    // backend entry point at a time, and both `CVec`s hold `vertices` position
    // triples, which is what `allocate` sized the device buffers to.
    unsafe {
        std::ptr::copy_nonoverlapping(
            state.positions.host().as_ptr(),
            (*dataset).vertex.curr.data as *mut f32,
            3 * vertices,
        );
        // THE POSE THE BODY WAS AT, which the frame writer interpolates from.
        // Under restitution `positions_prev` is a velocity carrier, not a pose
        // (`SolverState::positions_last`), so a resumed run restarts that
        // one step from the plain difference of the two poses.
        let previous = if state.restitution_active {
            &state.positions_last
        } else {
            &state.positions_prev
        };
        std::ptr::copy_nonoverlapping(
            previous.host().as_ptr(),
            (*dataset).vertex.prev.data as *mut f32,
            3 * vertices,
        );
        let objects = state.statistics_contact_count.len();
        if objects > 0 {
            std::ptr::copy_nonoverlapping(
                state.statistics_contact_count.host().as_ptr(),
                (*dataset).statistics_contact_count.data,
                objects,
            );
        }
    }
}

/// Copy the crept inverse rest matrices into the arrays `save_state` serializes.
///
/// NOT EMPTY ANY MORE, and its old comment is why: it read "`inv_rest2x2` and
/// `inv_rest3x3` are the host's own arrays, and the plasticity creep, when it
/// lands, writes them in place", which stopped being true when they became
/// staged buffers. That is the THIRD comment in this file to describe a live
/// defect the moment the model under it changed; see [`fetch`] and
/// [`fetch_rest_angles`].
///
/// A DOWNLOAD IS NEEDED, as in [`fetch`], and this is the FOURTH comment in
/// this file to have described a live defect the moment the model under it
/// changed. It read "NO DOWNLOAD IS NEEDED ... these are `StagedBuffer`s and
/// every writer is a host writer, so the mirror is the authority", which stopped
/// being true when the plastic commit became a kernel: the device is the
/// authority now and the mirror is stale from the commit until this reads it.
#[no_mangle]
pub extern "C" fn fetch_inv_rest() {
    let Some(dataset) = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| scene.dataset))
    else {
        return;
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        return;
    };
    // Safety: `backend.rs` owns the dataset for the whole run, and each staged
    // buffer was sized from its own array at `allocate`.
    let read = with_device(|device| {
        state
            .inv_rest2x2
            .download(device)
            .and_then(|()| state.inv_rest3x3.download(device))
            .map_err(|fault| {
                Fatal::invariant(&format!(
                    "solver driver: the crept rest matrices could not be read back \
                     ({fault:?}), so a checkpoint would carry the build-time rest shape \
                     with nothing in the output saying so"
                ))
            })
    });
    if let Err(fatal) = read {
        drop(guard);
        fatal_exit(fatal);
    }
    unsafe {
        let n2 = state.inv_rest2x2.len();
        if n2 > 0 {
            std::ptr::copy_nonoverlapping(
                state.inv_rest2x2.host().as_ptr(),
                (*dataset).inv_rest2x2.data as *mut f32,
                n2,
            );
        }
        let n3 = state.inv_rest3x3.len();
        if n3 > 0 {
            std::ptr::copy_nonoverlapping(
                state.inv_rest3x3.host().as_ptr(),
                (*dataset).inv_rest3x3.data as *mut f32,
                n3,
            );
        }
    }
}

/// Copy the crept vertex properties back into the array `save_state` serializes.
///
/// THIS IS NOT EMPTY, and residency is why. `VertexProp::rest_bend_angle`
/// creeps in `SolverState::prop_vertex`, which is device-resident, so without
/// this copy a checkpoint holds the BUILD-TIME rest angles and the run
/// completes with nothing saying so.
///
/// `HingeProp::rest_angle` is NOT here: hinge props are host-resident, so this
/// backend mutates them in place and a crept rest angle is already in the array
/// `save_state` serializes.
#[no_mangle]
pub extern "C" fn fetch_rest_angles() {
    let Some(dataset) = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| scene.dataset))
    else {
        return;
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        return;
    };
    let count = state.prop_vertex.len();
    if count == 0 {
        return;
    }
    // Safety: `backend.rs` owns the dataset for the whole run and calls one
    // backend entry point at a time, and the staged buffer was sized from this
    // very array at `allocate`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            state.prop_vertex.host().as_ptr(),
            (*dataset).prop.vertex.data,
            count.min((*dataset).prop.vertex.size as usize),
        );
    }
}

/// The empty dynamic-CSR contract: a backend with no assembled contact matrix
/// reports no values and no rows, which is what the checkpoint writer expects.
///
/// Rebuild the pin indices and the per-element `fixed` flags for this step.
///
/// See `constraint::rebuild` for what this owes and what it deliberately does
/// not do (it must not write a pin's position into `vertex.curr`).
///
/// # Safety
/// `constraint` must point at a live `Constraint`.
#[no_mangle]
pub unsafe extern "C" fn update_constraint(constraint: *const Constraint) {
    if constraint.is_null() {
        fatal_exit(Fatal::invariant(
            "solver driver: update_constraint received a null Constraint",
        ));
    }
    let view = require_scene("update_constraint");
    // A PIN SET THAT DID NOT CHANGE IS NOT REBUILT. What the rebuild writes is
    // a function of the two pin lists alone, so when they name the same
    // vertices in the same order as the last rebuild's, the arrays already
    // hold its output (`constraint::PinSet`).
    let same_pins = {
        let fix = scene::slice(&(*constraint).fix);
        let pull = scene::slice(&(*constraint).pull);
        SOLVER
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|state| state.pin_set.matches(fix, pull)))
            .unwrap_or(false)
    };
    if !same_pins {
        if let Err(fatal) = constraint::rebuild(&view, &*constraint) {
            fatal_exit(fatal);
        }
    }
    // COPY THE PINS, do not keep the handles. `backend.rs` drops the previous
    // `Constraint` and frees its buffers as it assigns the new one, so a
    // pointer kept from here to `advance()` would address freed memory. The
    // CUDA backend does not have the problem because its own `update_constraint`
    // uploads the arrays to the device, which is this copy.
    //
    // `DataSet::constraint` is NOT a substitute: `backend.rs` never assigns it,
    // so it holds whatever scene build left there, and a step reading it would
    // honor last week's pins with nothing in the output to say so.
    if let Ok(mut guard) = SOLVER.lock() {
        if let Some(state) = guard.as_mut() {
            let fix = scene::slice(&(*constraint).fix);
            let pull = scene::slice(&(*constraint).pull);
            if let Err(fatal) = with_device(|device| state.stash_pins(device, fix, pull)) {
                drop(guard);
                fatal_exit(fatal);
            }
            // THE PER-VERTEX PIN INDICES MUST REACH THE DEVICE TOO, and this is
            // the only place that does it. `constraint::rebuild` has just
            // rewritten `fix_index` and `pull_index` in the host `DataSet` from
            // the new pin set, and nothing else carries those two fields
            // across. Without the restage below the staged buffer keeps what
            // `allocate()` put there, so the momentum row's
            // `prop[i].fix_index > 0` gate and the Dirichlet `dof_mask` both
            // read the BUILD-TIME pin set: a pin reaching its `unpin_time` is
            // released on the host and still prescribed on the device, and the
            // vertex assembles no row at all while `compute_target` has already
            // stopped driving it. A scene with a static pin set is unaffected,
            // which is why this is invisible to the sweep.
            //
            // ONLY THE TWO INDICES ARE COPIED. A wholesale copy from the
            // `DataSet` would be wrong in this direction: the staged buffer is
            // the AUTHORITY for `rest_bend_angle`, which `plasticity.rs` creeps
            // through `at()` every step and pushes back to the `DataSet` only at
            // checkpoint time, so copying the whole record would reset every
            // crept rod rest angle to its build-time value. The mirror image of
            // that hazard, a host write clobbering the device's crept values, is
            // guarded in `plasticity.rs`, which downloads them before it writes
            // the host array.
            if let Err(fatal) = with_device(|device| {
                if same_pins {
                    // Nothing was rebuilt, so there is nothing to compare: only
                    // the uploads the two re-stages end with are kept.
                    return state.upload_pin_props(device);
                }
                state.restage_pin_indices(device, view.vertex_props_mut())?;
                // THE PER-ELEMENT `fixed` FLAGS TOO, which `constraint::rebuild`
                // has just recomputed as the AND over each element's vertices
                // and which the contact, rod, bending and solid kernels read
                // off the device records. Same defect, different consumer.
                state.restage_element_fixed(
                    device,
                    view.face_props_mut(),
                    view.edge_props_mut(),
                    view.hinge_props_mut(),
                    view.tet_props_mut(),
                )
            }) {
                drop(guard);
                fatal_exit(fatal);
            }
            if !same_pins {
                state.pin_set.remember(fix, pull);
            }
            let sphere = scene::slice(&(*constraint).sphere);
            let floor = scene::slice(&(*constraint).floor);
            if let Err(fatal) =
                with_device(|device| state.stash_colliders(device, sphere, floor))
            {
                drop(guard);
                fatal_exit(fatal);
            }
            let torque_groups = scene::slice(&(*constraint).torque_groups);
            let torque_vertices = scene::slice(&(*constraint).torque_vertices);
            if let Err(fatal) = with_device(|device| {
                state.stash_torque(device, torque_groups, torque_vertices)
            }) {
                drop(guard);
                fatal_exit(fatal);
            }
            let stitch = scene::slice(&(*constraint).stitch);
            // SOLVER THEN DEVICE, the order `advance` already takes, so the
            // added lock introduces no new pair to order.
            if let Err(fatal) = with_device(|device| state.stash_stitches(device, stitch)) {
                drop(guard);
                fatal_exit(fatal);
            }
        }
    }
    // NOTHING IN THIS RECORD IS REFUSED PER STEP ANY MORE. The torque groups
    // were the last entry on that list and are stashed and assembled above, as
    // the analytic colliders and the cross-stitches already were. The list
    // existed because a scene can gain a constraint between steps,
    // `make_constraint` being rebuilt from the schedule every step, so a
    // constraint that switches on at t = 2 is invisible to a gate that only ran
    // at t = 0. That hazard has not gone away: a constraint kind added here
    // that the assembly does not carry owes its check back.
}

/// Replace this frame's inverse rest matrices and per-element exclusion mask.
///
/// # Safety
/// `update` must point at a live `RestShapeUpdate`.
#[no_mangle]
pub unsafe extern "C" fn update_rest_shape(update: *const RestShapeUpdate) {
    if update.is_null() {
        fatal_exit(Fatal::invariant(
            "solver driver: update_rest_shape received a null RestShapeUpdate",
        ));
    }
    let view = require_scene("update_rest_shape");
    if let Err(fatal) = rest_shape::apply(&view, &*update) {
        fatal_exit(fatal);
    }
    // AND THE STREAMED MATRICES MUST REACH THE DEVICE. `rest_shape::apply` has
    // written the live `DataSet`, but every elastic and strain-limit dispatch
    // reads a STAGED device buffer, seeded once at `allocate()`. Without the
    // restage below a scene carrying rest-shape keyframes simulates against the
    // BUILD-TIME rest pose for the whole run, silently.
    //
    // SOLVER THEN DEVICE, the order `advance` and `update_constraint` already
    // take, so this adds no new pair to order.
    if let Ok(mut guard) = SOLVER.lock() {
        if let Some(state) = guard.as_mut() {
            if let Err(fatal) =
                with_device(|device| {
                    state.restage_rest_shape(
                        device,
                        view.inv_rest2x2_mut(),
                        view.inv_rest3x3_mut(),
                    )?;
                    // AND THE `rest_excluded` MASK THIS PATH JUST WROTE.
                    // `rest_shape::apply` sets it on the HOST face props and
                    // the membrane's gate reads it off the DEVICE record
                    // (`face_elastic_embed_from_records`), and the
                    // only other uploader of those props is
                    // `update_constraint`, which owns `fixed` and runs on its
                    // own schedule. Without this the mask reaches the device
                    // one frame late: on the frame a face is newly flagged
                    // near-singular the membrane assembles it anyway, against
                    // the freshly restaged near-singular `inv_rest2x2` above,
                    // which is exactly the pairing the exclusion exists to
                    // prevent.
                    //
                    // COPYING `face_prop` INSIDE THIS ENTRY POINT IS WHAT
                    // CLOSES THAT WINDOW: it leaves no stale device state and
                    // no ordering dependence on `update_constraint`, which
                    // touches only `fixed`.
                    //
                    // THE TET MASK TAKES THE SAME ROUTE. `rest_shape::apply`
                    // writes it too, and the solid's gate reads it off the
                    // device record (`energy/tet_force.kernel.cpp`).
                    state.restage_element_fixed(
                        device,
                        view.face_props_mut(),
                        view.edge_props_mut(),
                        view.hinge_props_mut(),
                        view.tet_props_mut(),
                    )
                })
            {
                drop(guard);
                fatal_exit(fatal);
            }
        }
    }
}

/// Write this step's animated bending rest angles: `angle[k]` becomes the rest
/// angle of hinge `index[k]`.
///
/// The animated bending rest shape (a shape-key mix the artist animates)
/// calls this once per step, right after the streamed rest shape and for the
/// same reason: the bending kernels read `HingeProp::rest_angle` off the
/// device every Newton iteration. It writes the live `DataSet` and then
/// re-stages the hinge records, exactly as bend plasticity commits its crept
/// rest angles (`plasticity.rs`), so the host copy and the staged copy cannot
/// disagree. The two never both own a hinge: a hinge driven here carries no
/// bend plasticity (`backend.rs` asserts it).
///
/// # Safety
/// `index` and `angle` must each address `count` live elements.
#[no_mangle]
pub unsafe extern "C" fn update_hinge_rest_angles(index: *const u32, angle: *const f32, count: u32) {
    if count == 0 {
        return;
    }
    if index.is_null() || angle.is_null() {
        fatal_exit(Fatal::invariant(
            "solver driver: update_hinge_rest_angles received a null array",
        ));
    }
    let view = require_scene("update_hinge_rest_angles");
    let index = std::slice::from_raw_parts(index, count as usize);
    let angle = std::slice::from_raw_parts(angle, count as usize);
    let props = view.hinge_props_mut();
    for (&i, &a) in index.iter().zip(angle.iter()) {
        let Some(prop) = props.get_mut(i as usize) else {
            fatal_exit(Fatal::invariant(
                "solver driver: update_hinge_rest_angles names a hinge past the hinge count",
            ));
        };
        prop.rest_angle = a;
    }
    // SOLVER THEN DEVICE, the order `update_rest_shape` takes.
    if let Ok(mut guard) = SOLVER.lock() {
        if let Some(state) = guard.as_mut() {
            let hinges = state.prop_hinge.len().min(props.len());
            if hinges > 0 {
                state.prop_hinge.at()[..hinges].copy_from_slice(&props[..hinges]);
                if let Err(fatal) = with_device(|device| Ok(state.prop_hinge.upload(device)?)) {
                    drop(guard);
                    fatal_exit(fatal);
                }
            }
        }
    }
}

/// Replace this frame's material tables with the streamed ones.
///
/// The animated-parameter path calls this once per step, right after the pin
/// constraint and the streamed rest shape and for the same reason: the energy
/// kernels re-read the material every Newton iteration, so overwriting the
/// tables here drives the material through the step.
///
/// UNLIKE `update_rest_shape` THIS TOUCHES NO HOST STATE. The rest shape has a
/// host reader (the strain limit reads `rest_excluded` off the live `DataSet`),
/// so that path writes the scene and then re-stages. Nothing here reads a
/// material on the host after `allocate()`: every consumer is a kernel reading
/// a staged buffer, and the collider's own tables are staged separately from a
/// different mesh. So the staged write IS the update, and adding a write to
/// the live `DataSet` beside it would create a second authority for the same
/// values with nothing keeping them in step.
///
/// # Safety
/// `update` must point at a live `MaterialParamUpdate` whose four `CVec`s
/// address their stated lengths.
#[no_mangle]
pub unsafe extern "C" fn update_material_params(update: *const MaterialParamUpdate) {
    if update.is_null() {
        fatal_exit(Fatal::invariant(
            "solver driver: update_material_params received a null MaterialParamUpdate",
        ));
    }
    let update = &*update;
    // The scene must be live for the same reason the other per-step entry
    // points require it: a table streamed before `initialize()` has no staged
    // buffer to land in and would be dropped without a word.
    let _ = require_scene("update_material_params");
    let faces = scene::slice(&update.face);
    let vertices = scene::slice(&update.vertex);
    let edges = scene::slice(&update.edge);
    let hinges = scene::slice(&update.hinge);
    if let Ok(mut guard) = SOLVER.lock() {
        if let Some(state) = guard.as_mut() {
            if let Err(fatal) = with_device(|device| {
                state.restage_material_params(device, faces, vertices, edges, hinges)
            }) {
                drop(guard);
                fatal_exit(fatal);
            }
        }
    }
}

/// Apply a keyframed PDRD restitution before the next step: `count` values,
/// one per PDRD body in the scene's table order.
///
/// # Safety
/// `values` must address `count` floats.
#[no_mangle]
pub unsafe extern "C" fn update_pdrd_restitution(values: *const f32, count: u32) {
    if values.is_null() {
        fatal_exit(Fatal::invariant(
            "solver driver: update_pdrd_restitution received a null table",
        ));
    }
    let view = require_scene("update_pdrd_restitution");
    let values = std::slice::from_raw_parts(values, count as usize);
    if let Ok(mut guard) = SOLVER.lock() {
        if let Some(state) = guard.as_mut() {
            if let Err(fatal) = with_device(|device| {
                state.set_pdrd_restitution(device, view.get(), values)
            }) {
                drop(guard);
                fatal_exit(fatal);
            }
        }
    }
}

/// Seed the implicit predictor with a commanded linear velocity.
///
/// # Safety
/// `indices` must address `count` elements.
#[no_mangle]
pub unsafe extern "C" fn override_velocity(
    indices: *const u32,
    count: u32,
    vx: f32,
    vy: f32,
    vz: f32,
    dt: f32,
) {
    let Some(indices) = borrow_indices("override_velocity", indices, count) else {
        return;
    };
    let view = require_scene("override_velocity");
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        fatal_exit(Fatal::invariant(
            "solver driver: override_velocity was called before initialize() sized the state",
        ));
    };
    let state::SolverState { positions, positions_prev, seed_indices, .. } = state;
    if let Err(fatal) = with_device(|device| {
        seed::override_velocity(
            device, &view, positions, positions_prev, seed_indices, indices, vx, vy, vz, dt,
        )
    }) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// Pack the live world position of each listed vertex into `out`.
///
/// # Safety
/// `indices` must address `count` elements and `out` `3 * count` floats.
#[no_mangle]
pub unsafe extern "C" fn gather_current_positions(indices: *const u32, count: u32, out: *mut f32) {
    if out.is_null() {
        return;
    }
    let Some(indices) = borrow_indices("gather_current_positions", indices, count) else {
        return;
    };
    let view = require_scene("gather_current_positions");
    let out = std::slice::from_raw_parts_mut(out, 3 * count as usize);
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        fatal_exit(Fatal::invariant(
            "solver driver: gather_current_positions was called before initialize() sized the state",
        ));
    };
    let state::SolverState { positions, seed_indices, seed_out, .. } = state;
    if let Err(fatal) = with_device(|device| {
        seed::gather_current_positions(
            device, &view, positions, seed_indices, seed_out, indices, out,
        )
    }) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// Add a rigid spin field on top of whatever the linear seed already wrote.
///
/// # Safety
/// `indices` must address `count` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn override_angular_velocity(
    indices: *const u32,
    count: u32,
    wx: f32,
    wy: f32,
    wz: f32,
    cx: f32,
    cy: f32,
    cz: f32,
    dt: f32,
) {
    let Some(indices) = borrow_indices("override_angular_velocity", indices, count) else {
        return;
    };
    let view = require_scene("override_angular_velocity");
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        fatal_exit(Fatal::invariant(
            "solver driver: override_angular_velocity was called before initialize() sized the state",
        ));
    };
    let state::SolverState { positions, positions_prev, seed_indices, .. } = state;
    if let Err(fatal) = with_device(|device| {
        seed::override_angular_velocity(
            device,
            &view,
            positions,
            positions_prev,
            seed_indices,
            indices,
            wx,
            wy,
            wz,
            cx,
            cy,
            cz,
            dt,
        )
    }) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// Install a verified external force field on the device.
///
/// Called once after `initialize()`, and again by a held run whose caller
/// updated the field between frames. SOLVER THEN DEVICE, the order `advance`
/// and `update_rest_shape` already take.
pub(crate) fn install_force_field(field: &crate::force_field::ForceFieldData, world_scaling: f32) {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_force_field was called before initialize()",
        ));
    };
    if let Err(fatal) = with_device(|device| state.field.install(device, field, world_scaling)) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// Run `body` on the allocated state and the device, for the fluid sims' calls.
fn with_solver<T>(
    call: &str,
    body: impl FnOnce(&mut state::SolverState, &mut launch::Backend) -> FatalResult<T>,
) -> T {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(format!(
            "solver driver: {call} was called before initialize()"
        )));
    };
    match with_device(|device| body(state, device)) {
        Ok(value) => value,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// Install the session's fluid sims, once, after `initialize()`: `rest` holds the
/// scene's vertices as it places them. A resumed run hands the air its checkpoint
/// kept, and goes on with it.
pub(crate) fn install_fluid_sims(
    scene: &crate::data::DataSet,
    rest: &nalgebra::Matrix3xX<f32>,
    data: &crate::fluid_sim::FluidSimData,
    world_scaling: f32,
    saved: Option<&fluid_sim::run::SavedSims>,
) {
    let rest: Vec<[f32; 3]> = rest.column_iter().map(|p| [p[0], p[1], p[2]]).collect();
    with_solver("install_fluid_sims", |state, device| {
        // Safety: the caller holds the scene for the whole run.
        unsafe { state.air.install(device, scene, &rest, data, world_scaling) }?;
        saved.map_or(Ok(()), |saved| state.air.restore(device, saved))
    })
}

/// The air of the scene's fluid sims for a frame's file, `None` without any.
pub(crate) fn fluid_sim_frames() -> Option<Vec<crate::fluid_sim_frame::SimFrame>> {
    with_solver("fluid_sim_frames", |state, device| {
        (!state.air.is_empty()).then(|| state.air.frames(device)).transpose()
    })
}

/// The air of the scene's fluid sims for a checkpoint, `None` without any.
pub(crate) fn fluid_sims_snapshot() -> Option<fluid_sim::run::SavedSims> {
    with_solver("fluid_sims_snapshot", |state, device| {
        (!state.air.is_empty()).then(|| state.air.save(device)).transpose()
    })
}

/// Whether any pair of the scene can carry friction, which is when a
/// checkpoint carries the friction's memory (`friction_<N>.bin.gz`).
pub(crate) fn scene_has_friction(data: &crate::data::DataSet) -> bool {
    step::scene_has_friction(data)
}

/// The friction's committed memory, read back for a checkpoint.
pub(crate) fn friction_memory_snapshot() -> friction_memory::FrictionMemoryState {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: the friction memory was asked for before initialize()",
        ));
    };
    match with_device(|device| state.friction_memory.snapshot(device)) {
        Ok(snapshot) => snapshot,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// Install a checkpoint's friction memory, once, straight after
/// `initialize()` accepts a resumed scene and before its first step.
pub(crate) fn install_friction_memory(memory: &friction_memory::FrictionMemoryState) {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_friction_memory was called before initialize()",
        ));
    };
    if let Err(fatal) = with_device(|device| state.friction_memory.restore(device, memory)) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// The run state parts this scene carries (`driver/run_state.rs`), read off
/// the allocated state, which is when a checkpoint writes
/// `runstate_<N>.bin.gz` and when a resume requires one.
pub(crate) fn run_state_kinds() -> run_state::RunStateKinds {
    let Ok(guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_ref() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: the run state's parts were asked for before initialize()",
        ));
    };
    run_state::RunStateKinds::of(state)
}

/// What the last steps' line searches and solves say about the next one
/// (`driver/cut_solve.rs`), for a checkpoint.
pub(crate) fn cut_expectation() -> cut_solve::Expectation {
    let Ok(guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    guard.as_ref().map(|state| state.cut_expectation.clone()).unwrap_or_default()
}

/// Install a checkpoint's expectation, once, straight after `initialize()`
/// accepts a resumed scene and before its first step.
pub(crate) fn install_cut_expectation(expectation: &cut_solve::Expectation) {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_cut_expectation was called before initialize()",
        ));
    };
    state.cut_expectation = expectation.clone();
}

/// Run `body` on the allocated state, for `what`.
fn with_state<T>(
    what: &str,
    body: impl FnOnce(&mut launch::Backend, &mut state::SolverState) -> FatalResult<T>,
) -> T {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(format!("solver driver: {what} was asked for before initialize()")));
    };
    match with_device(|device| body(device, state)) {
        Ok(value) => value,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// Hand over a welded scene's faces and stitches as they were before the weld,
/// once, straight after `initialize()` and before the first step.
pub(crate) fn install_unwelded(unwelded: crate::seam_bend::Unwelded) {
    with_state("the faces before the weld", |_, state| {
        state.seam_bend.unwelded = Some(unwelded);
        Ok(())
    })
}

/// The bending friction's sliders, read back for a checkpoint.
pub(crate) fn bend_friction_snapshot() -> bend_friction::Slider {
    with_state("the bending friction", |device, state| bend_friction::snapshot(device, state))
}

/// Install a checkpoint's bending friction, once, straight after
/// `initialize()` accepts a resumed scene and before its first step.
pub(crate) fn install_bend_friction(saved: &bend_friction::Slider) {
    with_state("the bending friction", |device, state| bend_friction::restore(device, state, saved))
}

/// How near each bend has come to its rest angle, read back for a checkpoint.
pub(crate) fn nearest_bend_snapshot() -> plasticity::Nearest {
    with_state("the nearest bends", |device, state| plasticity::snapshot(device, state))
}

/// Install a checkpoint's nearest bends, as [`install_bend_friction`].
pub(crate) fn install_nearest_bend(saved: &plasticity::Nearest) {
    with_state("the nearest bends", |device, state| plasticity::restore(device, state, saved))
}

/// What the steps carry beside the records of their own
/// (`driver/carried.rs`), for a checkpoint.
pub(crate) fn carried_snapshot(keyframes_until: f64) -> carried::Carried {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: the carried state was asked for before initialize()",
        ));
    };
    match with_device(|device| carried::Carried::snapshot(state, device, keyframes_until)) {
        Ok(snapshot) => snapshot,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// Install a checkpoint's carried state, once, straight after `initialize()`
/// accepts a resumed scene and before its first step.
pub(crate) fn install_carried(record: &carried::Carried) {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_carried was called before initialize()",
        ));
    };
    if let Err(fatal) = with_device(|device| record.install(state, device)) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// The committed run state, read back for a checkpoint.
pub(crate) fn run_state_snapshot() -> run_state::RunState {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: the run state was asked for before initialize()",
        ));
    };
    match with_device(|device| run_state::RunState::snapshot(state, device)) {
        Ok(snapshot) => snapshot,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// Install a checkpoint's run state, once, straight after `initialize()`
/// accepts a resumed scene and before its first step.
pub(crate) fn install_run_state(run: &run_state::RunState) {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_run_state was called before initialize()",
        ));
    };
    if let Err(fatal) = with_device(|device| run.install(state, device)) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// Lay the multigrid preconditioner's hierarchy over the scene's authored
/// positions, when the scene names that preconditioner.
///
/// ONCE A RUN, STRAIGHT AFTER `initialize()` ACCEPTS THE SCENE AND BEFORE THE
/// FIRST STEP, beside the collision windows and the force field. It is a host
/// pass over the whole mesh plus every allocation the preconditioner makes, so
/// it does not belong inside a Newton step: a solve only asks whether the
/// hierarchy is there and fails by name when it is not.
///
/// THE POSITIONS COME FROM THE HOST'S MESH, NOT FROM THE SCENE RECORD, which is
/// why this is a call of its own rather than part of `initialize()`. The
/// record's `vertex.curr` is the pose the run starts from: `fetch()` rewrites
/// it every frame and a resumed run is handed the saved pose in it. The mesh's
/// own positions are the authored ones on a fresh run and on a resumed one
/// alike, so a run and its continuation are preconditioned by the same
/// hierarchy. `multigrid::install` says what a hierarchy laid over a later
/// pose would cost.
pub(crate) fn install_multigrid(authored: &nalgebra::Matrix3xX<f32>) {
    let live = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| (scene.is_live(), scene.dataset, scene.param)));
    let Some((true, dataset, param)) = live else {
        fatal_exit(Fatal::invariant(
            "solver driver: install_multigrid was called before initialize() succeeded",
        ));
    };
    // Safety: `backend.rs` owns both records for the whole run and calls one
    // backend entry point at a time.
    if unsafe { (*param).precond } != crate::data::PrecondMode::Multigrid {
        return;
    }
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_multigrid was called before initialize()",
        ));
    };
    let laying = std::time::Instant::now();
    // The coordinates, three a vertex, in the matrix's own column order.
    let positions: Vec<f32> = authored.iter().copied().collect();
    let vertices = state.sizes.vertices;
    // Safety: the scene is the live one this state was sized for.
    if let Err(fatal) = with_device(|device| unsafe {
        multigrid::install(device, &mut state.multigrid, &*dataset, &positions, vertices)
    }) {
        drop(guard);
        fatal_exit(fatal);
    }
    // Name: Multigrid Hierarchy Build Time
    // Format: list[(time, ms)]
    // Description:
    // Wall-clock time in milliseconds to lay the geometric multigrid
    // preconditioner's hierarchy at the start of the simulation: the
    // grids over each connected piece of mesh, the interpolations, the
    // coarse operators' block patterns and their device buffers. Only a
    // single record is expected, and only when the preconditioner is
    // the multigrid.
    log::mark("initialize", "multigrid_build", laying.elapsed());
}

/// Install the scene's collision-window table.
///
/// # Safety
/// The window tables must address the counts they declare:
/// `vert_dmap` holds `vert_count` entries, `windows` holds
/// `n_groups * MAX_COLLISION_WINDOWS * 2` floats, and `window_counts` holds
/// `n_groups` entries.
#[no_mangle]
pub unsafe extern "C" fn init_collision_windows(
    vert_dmap: *const u32,
    vert_count: u32,
    windows: *const f32,
    window_counts: *const u32,
    n_groups: u32,
) {
    use ppf_cts_core::datamodel::object::MAX_COLLISION_WINDOWS;

    let view = require_scene("init_collision_windows");
    // The interval table and its counts are always required; the per-vertex
    // group list is required only when it has entries, which is Metal's rule and
    // is what lets a scene with no vertices through to the length check rather
    // than stopping on a pointer that has nothing to point at. The distinction
    // is load-bearing in Rust even though it is not in C++: `from_raw_parts` is
    // undefined on a null pointer at any length, zero included.
    if windows.is_null() || window_counts.is_null() || (vert_count > 0 && vert_dmap.is_null()) {
        fatal_exit(Fatal::invariant(
            "solver driver: init_collision_windows received a null table pointer",
        ));
    }
    let vertex_group = if vert_count == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(vert_dmap, vert_count as usize)
    };
    let interval_bounds =
        std::slice::from_raw_parts(windows, n_groups as usize * MAX_COLLISION_WINDOWS * 2);
    let counts = std::slice::from_raw_parts(window_counts, n_groups as usize);

    // DEVICE FIRST, THEN THE TABLE, which is the order `advance` already takes:
    // `step::advance` runs inside `with_device` and takes the window lock from
    // there, so acquiring them the other way round here would be an inversion
    // rather than a new pair to order.
    let outcome = with_device(|device| {
        let Ok(mut table) = COLLISION_WINDOWS.lock() else {
            return Err(Fatal::invariant(
                "solver driver: the collision-window table is poisoned, so an earlier \
                 failure went unreported",
            ));
        };
        table.initialize(device, &view, vertex_group, interval_bounds, counts, n_groups)
    });
    if let Err(fatal) = outcome {
        fatal_exit(fatal);
    }
}

/// Recompute which vertices, faces and edges are collidable at `time`.
///
/// Called every step whether or not the scene authored any window; with none
/// installed it does nothing, because there is nothing to evaluate and every
/// element is collidable.
#[no_mangle]
pub extern "C" fn refresh_collision_active(time: f32) {
    let installed = COLLISION_WINDOWS
        .lock()
        .map(|table| table.is_initialized())
        .unwrap_or(false);
    if !installed {
        return;
    }
    let view = require_scene("refresh_collision_active");
    // DEVICE FIRST, THEN THE TABLE, which is the order `advance` already takes:
    // `step::advance` runs inside `with_device` and takes the window lock from
    // there, so acquiring them the other way round here would be an inversion
    // rather than a new pair to order.
    let outcome = with_device(|device| {
        let Ok(mut table) = COLLISION_WINDOWS.lock() else {
            return Err(Fatal::invariant(
                "solver driver: the collision-window table is poisoned, so an earlier \
                 failure went unreported",
            ));
        };
        // Safety: `require_scene` returned a view onto the live `DataSet`, and
        // no other reference to its mesh arrays is alive here.
        unsafe { table.refresh(device, &view, time) }
    });
    if let Err(fatal) = outcome {
        fatal_exit(fatal);
    }
}

/// Borrow an FFI index list, or `None` when there is nothing to do.
///
/// A null pointer with a non-zero count is a caller defect and stops the run;
/// a zero count is an empty keyframe and is not.
///
/// # Safety
/// `indices` must address `count` elements when both are non-trivial.
unsafe fn borrow_indices<'a>(who: &str, indices: *const u32, count: u32) -> Option<&'a [u32]> {
    if count == 0 {
        return None;
    }
    if indices.is_null() {
        fatal_exit(Fatal::invariant(format!(
            "solver driver: {who} was given {count} vertices through a null index list"
        )));
    }
    Some(std::slice::from_raw_parts(indices, count as usize))
}

/// The records the last intersection scan produced.
///
/// The host reads them through `fetch_intersection_records` after a step that
/// reported `intersection_free = false`, so they outlive the scan that found
/// them and are replaced whole by the next.
static INTERSECTION_RECORDS: Mutex<Vec<IntersectionRecord>> = Mutex::new(Vec::new());

/// Hand one scan's records to the host-facing buffer.
///
/// Called on EVERY scan, including a clean one: leaving the previous scan's
/// records in place would let a later failure report an earlier pose's pairs.
pub(crate) fn publish_intersection_records(report: &intersection::Report) {
    if let Ok(mut slot) = INTERSECTION_RECORDS.lock() {
        slot.clear();
        slot.extend_from_slice(&report.records);
    }
}

/// # Safety
/// `out` must address `max_count` records.
#[no_mangle]
pub unsafe extern "C" fn fetch_intersection_records(
    out: *mut IntersectionRecord,
    max_count: u32,
) -> u32 {
    if out.is_null() || max_count == 0 {
        return 0;
    }
    let Ok(records) = INTERSECTION_RECORDS.lock() else {
        return 0;
    };
    let count = records.len().min(max_count as usize);
    std::ptr::copy_nonoverlapping(records.as_ptr(), out, count);
    count as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fatal_latch_keeps_the_first_writer() {
        // A fresh process would be cleaner, but the latch is process-global by
        // design, so the test asserts the property that matters: the second
        // writer does not overwrite the first.
        set_fatal(4, "first");
        set_fatal(5, "second");
        assert_eq!(fatal_code(), 4);
        let detail = unsafe { CStr::from_ptr(fatal_detail()) }
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(detail, "first");
    }

    /// The shared bodies must be compiled for an ISA that HAS an FMA instruction.
    ///
    /// This guards a defect that was live and invisible: `build.rs` set
    /// `-ffp-contract=fast` and no `-march`, and baseline `x86-64` carries no FMA,
    /// so the contraction policy was honored and fused nothing. The bodies
    /// compiled as a non-contracting oracle while nvcc (`--fmad=true`) and the
    /// Metal shader compiler both contract, which shows up as a wrong TOLERANCE
    /// rather than a wrong answer and so survives every correctness test.
    ///
    /// Asserting the recorded baseline is the cheap half. The expensive half, and
    /// the one that actually proves fusion happened, is reading the built archive:
    /// `objdump -d $(find target/release/build -name libppf_kernels.a) | grep -c vfmadd`
    /// which measures 0 without an FMA-carrying baseline and thousands with one.
    /// Read it as zero against non-zero: the count scales with the body set, so
    /// a fixed number would go stale the next time a body is wired.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn the_shared_bodies_are_built_for_an_fma_baseline() {
        let built = env!("PPF_HOST_BASELINE_BUILT");
        assert_ne!(
            built, "none",
            "no ISA baseline was passed to the shared bodies on x86_64, so \
             -ffp-contract=fast has no FMA instruction to fuse into and this \
             backend is silently a non-contracting oracle"
        );
        // x86-64-v3 and later carry FMA; v1 and v2 do not. An explicit override
        // may legitimately name something else, so only the DEFAULT is asserted
        // to be FMA-carrying, and an override is allowed through on the operator's
        // judgement (build.rs documents what it costs).
        if !crate::env_options::host_baseline_overridden() {
            assert_eq!(
                built, "x86-64-v3",
                "the default baseline moved; if that was deliberate, confirm the \
                 new one carries FMA before changing this test"
            );
        }
    }
}
