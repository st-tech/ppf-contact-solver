// File: air_damper.hpp
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#ifndef air_DAMP_HPP
#define air_DAMP_HPP

// Shared device source: compiled by nvcc as CUDA, by clang as host C++ and by
// the Metal shader compiler as MSL, from these exact bytes. MSL cannot read
// data.hpp, so the two includes stay behind the role marker.
#ifndef SM_MSL_CONCAT
#include "../../data.hpp"
#include "../../float_math.hpp"
#endif

// SM_INLINE, NOT A BARE `__device__`, AND THAT IS LINKAGE RATHER THAN A HINT.
// Under nvcc's device LTO a non-inline `__device__` function has EXTERNAL
// linkage, so two translation units of one device link that both include this
// header define the same symbol and nvlink refuses the link by mangled name.
// That is what a generated entry point makes: `main/momentum.kernel.cpp`
// declares one over a body that calls `wind_weight`, and the holding pen
// includes this header too, so the two objects meet at the device link. On the
// HOST the same defect is a duplicate symbol at the ordinary link. `hook.hpp`
// and `model/arap.hpp` carry the same guard for the same reason.
#ifndef SM_INLINE
#define SM_INLINE __device__ inline
#define AIR_DAMPER_UNDEF_INLINE
#endif
#ifndef SM_THREAD
#define SM_THREAD
#define AIR_DAMPER_UNDEF_THREAD
#endif
// Sine of an argument of any size. The wind ramp's argument grows with the
// simulation clock, so it leaves the range a special-function unit resolves and
// has to be reduced first; each backend meets that contract its own way, which
// is why the name is on the seam rather than a call to one library's sine.
#ifndef SM_SIN_PERIODIC
#define SM_SIN_PERIODIC(x) fmath::sin_periodic(x)
#define AIR_DAMPER_UNDEF_SIN_PERIODIC
#endif

namespace air_damper {

// The fixed time, in seconds, that turns a drag parameter into a drag rate:
// the force is the parameter times the velocity over this time. It once was
// the step itself, which made the drag twice as strong at half the step and
// let a cut step or a slowed playback change it within a run. 0.01 s is the
// step most scenes use, so they keep the drag they were set up with.
SM_INLINE float drag_time() { return 0.01f; }

// The drag parameter, in the unit of `drag_time`, whose linear drag is at this
// speed that of real air on a surface facing the flow, 1/2 density coefficient
// speed^2 per area. The speed is the one the step starts at, so within a step
// the drag stays linear in the velocity and its Hessian positive semidefinite.
SM_INLINE float quadratic_drag(float density, float coefficient, float speed) {
    return 0.5f * density * coefficient * speed * drag_time();
}

// The wind's strength over time: a quarter-amplitude gust riding on a constant
// three quarters, so the field never reverses and never stalls.
SM_INLINE float wind_weight(float time) {
    float angle = 30.0f * time;
    float t = 0.25f;
    return t * (0.5f * (1.0f + SM_SIN_PERIODIC(angle))) + (1.0f - t);
}

SM_INLINE Mat3x3f get_proj_op(SM_THREAD const Vec3f &normal) {
    return Mat3x3f::Identity() - normal * normal.transpose();
}

// THE ONE FIELD BOTH OF THESE READ IS `air_friction`, AND EACH IS SPELLED
// AGAINST THAT FLOAT BECAUSE THIS HEADER MAY NOT NAME `ParamSet` AT ALL.
// `ParamSet` opens with an `f64` that MSL has no type for, so a Metal entry
// compile has no declaration of it and a parameter of that type is
// `unknown type name 'ParamSet'` there. A caller holding one passes
// `param.air_friction`.
//
// The gradient, in x1 and with the normal held, of
//   (n.z^2 + air_friction |P z|^2) / (2 dt drag_time),   z = x1 - x0 - dt wind,
// which is the velocity relative to the wind over `drag_time`, whatever dt is.
// The caller scales it by the vertex's area and the air density.
SM_INLINE Vec3f face_gradient(float dt, SM_THREAD const Vec3f &x1,
                               SM_THREAD const Vec3f &x0,
                               SM_THREAD const Vec3f &normal,
                               SM_THREAD const Vec3f &wind,
                               float air_friction) {
    Vec3f z = (x1 - x0) - dt * wind;
    Mat3x3f P = get_proj_op(normal);
    const float denominator = dt * drag_time();
    return normal * normal.dot(z) / denominator +
           air_friction * P * z / denominator;
}

// PSD by construction at any air_friction >= 0: a positive multiple of the
// rank-1 n n^T plus a positive multiple of the complementary projection P,
// which share eigenvectors and have eigenvalues 1 / (dt drag_time)
// and air_friction / (dt drag_time).
SM_INLINE Mat3x3f face_hessian(float dt, SM_THREAD const Vec3f &normal,
                                float air_friction) {
    Mat3x3f P = get_proj_op(normal);
    const float denominator = dt * drag_time();
    return normal * normal.transpose() / denominator +
           air_friction * P / denominator;
}

} // namespace air_damper

#ifdef AIR_DAMPER_UNDEF_INLINE
#undef SM_INLINE
#undef AIR_DAMPER_UNDEF_INLINE
#endif
#ifdef AIR_DAMPER_UNDEF_SIN_PERIODIC
#undef SM_SIN_PERIODIC
#undef AIR_DAMPER_UNDEF_SIN_PERIODIC
#endif
#ifdef AIR_DAMPER_UNDEF_THREAD
#undef SM_THREAD
#undef AIR_DAMPER_UNDEF_THREAD
#endif

#endif
