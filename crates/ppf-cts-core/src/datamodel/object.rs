// File: crates/ppf-cts-core/src/datamodel/object.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The per-object limits the solver and the PyO3 binding share. The Python
// frontend's `Object` keeps its own data layer.

/// Maximum number of collision-active windows the solver can store per
/// dynamics group. This is the single source of truth for the cap.
///
/// MUST stay equal to the GPU-side `#define MAX_COLLISION_WINDOWS` in
/// `crates/ppf-cts-solver/src/kernels/main/main.cu`: the Rust side writes a
/// flat window table with stride `MAX_COLLISION_WINDOWS * 2` floats per
/// group and the kernel reads back with the same stride, so a mismatch
/// silently corrupts the simulation. The solver's collision-window table
/// builder (`scene.rs`) and the PyO3 binding (`ppf-cts-py`) reference this
/// constant; the frontend imports it through the PyO3 module rather than
/// re-declaring the literal.
pub const MAX_COLLISION_WINDOWS: usize = 8;
