// File: data.hpp
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#ifndef DATA_HPP
#define DATA_HPP

// The backend seam, first, so every shared kernel body reached from this
// translation unit finds the SM_ spellings already defined and needs no
// preprocessor conditional of its own. This is the one place the CUDA and host
// prologues are pulled in; the Metal shader compiler reads neither of them and
// gets the same table from metal/shader_compiler.mm instead. Read
// seam/seam.hpp for the contract.
#include "seam/seam.hpp"

#include "linalg/smat.hpp"

// NO_OBJECT_INDEX and the INTERSECT_ALLOW_* bits are declared there, beside the
// rule that reads them, because the Metal shader compiler needs both and cannot
// read this file.
#include "contact/intersect_policy.hpp"

#include "linalg/type_aliases.hpp"

// The fixed-size records the kernels read: the enums, the per-element params
// and props, the constraint pairs, the bounding box, the locks. They are a
// separate file because the Metal shader compiler can read them and cannot read
// this one (`ParamSet` below holds a `double`, which MSL does not have), and the
// Metal entry compile includes that file directly. Read the argument at the top
// of it.
#include "data_records.hpp"

struct ParamSet {
    double time;
    // Device-visible float image of time. MSL has no double, so its ParamSet
    // mirror keeps the slot above as padding and reads this field.
    float time_f32;
    float air_friction;
    float air_density;
    float constraint_tol;
    float prev_dt;
    float dt;
    float playback;
    unsigned min_newton_steps;
    float target_toi;
    float stitch_length_factor;
    unsigned cg_max_iter;
    float cg_tol;
    float line_search_max_t;
    float ccd_eps;
    float max_dx;
    float eiganalysis_eps;
    float friction_eps;
    float isotropic_air_friction;
    Vec3f gravity;
    Vec3f wind;
    Barrier barrier;
    FrictionMode friction_mode;
    unsigned csrmat_max_nnz;
    float fix_xz;
    bool disable_contact;
    bool inactive_momentum;
    // Linear-solve preconditioner. Appended at the tail; field order and byte
    // layout MUST mirror the Rust ParamSet in data.rs (repr(C) ABI).
    PrecondMode precond;
    // Number of additive Schwarz levels (1 = single-level smoother, 2 =
    // two-level coarse correction). Only consulted when precond == Schwarz.
    // Appended at the tail; field order and byte layout MUST mirror the Rust
    // ParamSet in data.rs (repr(C) ABI).
    unsigned schwarz_levels;
    // Upper bound on Newton iterations per substep. The loop is otherwise
    // unbounded, so an over-constrained configuration (a prescribed pin driven
    // into geometry that cannot yield) spins forever: the line search clamps
    // the shared toi toward zero to prevent the penetration, that same clamp
    // throttles every other vertex, and the toi never falls below FLT_EPSILON,
    // so the CCD trap never fires. This bound turns that hang into a loud
    // CrashKind::NewtonStall. 0 disables the bound (research only).
    // Appended at the tail; field order and byte layout MUST mirror the Rust
    // ParamSet in data.rs (repr(C) ABI).
    unsigned max_newton_steps;
    // How much of its first gap a stitch still keeps, 1 to 0.
    float stitch_closing;
    // Above 0, the air drags with the square of the speed, `air_density` is in
    // kg/m3 and this is the drag coefficient of a surface facing the flow.
    float air_drag_coefficient;
    // A drag linear in the speed beside either law, N/m2 per m/s.
    float air_drag_low_speed;
};

#endif
