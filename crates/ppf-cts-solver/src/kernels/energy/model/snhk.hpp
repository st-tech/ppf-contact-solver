// File: snhk.hpp
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Credit: ebgenius verified the elastic models against an independent
// double-precision FEM and found where they departed from the authored
// material (GitHub issue #171).

#ifndef SNHK_HPP
#define SNHK_HPP

#ifndef SM_MSL_CONCAT
#include "../../common.hpp"
#include "../../data.hpp"
#endif

// SM_INLINE, NOT A BARE `__device__`, AND THAT IS LINKAGE RATHER THAN A HINT.
// Under nvcc's device LTO a non-inline `__device__` function has EXTERNAL
// linkage, so two translation units of one device link that both include this
// header define the same symbol and nvlink refuses the link by mangled name.
// That is not hypothetical here: a generated entry point compiles the body it
// wraps, and the library's kernel table compiles every argument record, which
// pulls each body in a second time. `model/baraffwitkin.hpp` carries the same
// guard for the same reason.
#ifndef SM_INLINE
#define SM_INLINE __device__ inline
#define SNHK_UNDEF_INLINE
#endif
#ifndef SM_THREAD
#define SM_THREAD
#define SNHK_UNDEF_THREAD
#endif

namespace SNHk {

// THE SOLID LAW (Smith, de Goes and Kim, "Stable Neo-Hookean Flesh Simulation",
// 2018), in the Lame pair (mu, lambda), with I = a^2 + b^2 + c^2 and J = abc:
//
//   m/2 (I - 3) - m/2 log((I + 1) / 4) + k/2 (J - 1)^2 - mu (J - 1)
//   m = 4/3 mu,  k = lambda + 5/6 mu
//
// It is the paper's k/2 (J - alpha)^2 form less a constant: k (alpha - 1) is mu,
// and writing it that way keeps the rest force free of a cancellation. m and k
// are what makes it linearize to the authored pair; with mu and lambda passed
// through unshifted it is a softer solid (GitHub issue #171).
//
// THE LOGARITHM MUST STAY. Without it, m/2 I curves up at zero stretch, where
// every force vanishes, so a crushed solid rests there and never comes back.
// With it the quadratic part cancels at zero stretch, and the volume term, which
// falls as -(k + mu) J, pushes the element open.
SM_INLINE float solid_shear(float mu) { return (4.0f / 3.0f) * mu; }
SM_INLINE float solid_volume(float mu, float lmd) {
    return lmd + (5.0f / 6.0f) * mu;
}

SM_INLINE float energy(SM_THREAD const Vec3f &S, float mu, float lmd) {
    float I = S[0] * S[0] + S[1] * S[1] + S[2] * S[2];
    float dJ = S[0] * S[1] * S[2] - 1.0f;
    return 0.5f * solid_shear(mu) *
               (I - 3.0f - fmath::log(0.25f * (I + 1.0f))) +
           dJ * (0.5f * solid_volume(mu, lmd) * dJ - mu);
}

SM_INLINE DiffTable3 make_diff_table3(SM_THREAD const Vec3f &S, float mu,
                                      float lmd) {
    DiffTable3 table;
    float a = S[0];
    float b = S[1];
    float c = S[2];
    float I = a * a + b * b + c * c;
    float w = 1.0f / (I + 1.0f);
    float k = solid_volume(mu, lmd);
    // The shear term's slope over the stretch, and twice its derivative in I.
    float g = solid_shear(mu) * I * w;
    float h = 2.0f * solid_shear(mu) * w * w;
    // The volume term's derivative in J.
    float q = k * (a * b * c - 1.0f) - mu;
    table.deda[0] = g * a + q * b * c;
    table.deda[1] = g * b + q * a * c;
    table.deda[2] = g * c + q * a * b;
    table.d2ed2a(0, 0) = g + h * a * a + k * b * b * c * c;
    table.d2ed2a(1, 1) = g + h * b * b + k * a * a * c * c;
    table.d2ed2a(2, 2) = g + h * c * c + k * a * a * b * b;
    table.d2ed2a(0, 1) = h * a * b + k * a * b * c * c + q * c;
    table.d2ed2a(0, 2) = h * a * c + k * a * b * b * c + q * b;
    table.d2ed2a(1, 2) = h * b * c + k * a * a * b * c + q * a;
    table.d2ed2a(1, 0) = table.d2ed2a(0, 1);
    table.d2ed2a(2, 0) = table.d2ed2a(0, 2);
    table.d2ed2a(2, 1) = table.d2ed2a(1, 2);
    return table;
}

// THE MEMBRANE LAW is mu/2 (a - b)^2 + (lambda + mu)/2 (ab - 1)^2, whose volume
// coefficient carries the shift that makes it linearize to (mu, lambda). It needs
// no logarithm: along a = b its curvature at zero stretch is -(lambda + mu), so
// the collapsed point is not a minimum.
SM_INLINE DiffTable2 make_diff_table2(SM_THREAD const Vec2f &S, float mu,
                                      float lmd) {
    DiffTable2 table;
    float k = lmd + mu;
    float a = S[0];
    float b = S[1];
    table.deda[0] = k * b * (a * b - 1.0f) + mu * (a - b);
    table.deda[1] = k * a * (a * b - 1.0f) + mu * (b - a);
    table.d2ed2a(0, 0) = k * b * b + mu;
    table.d2ed2a(1, 1) = k * a * a + mu;
    table.d2ed2a(0, 1) = 2.0f * k * a * b - k - mu;
    table.d2ed2a(1, 0) = table.d2ed2a(0, 1);
    return table;
}

} // namespace SNHk

#ifdef SNHK_UNDEF_THREAD
#undef SM_THREAD
#undef SNHK_UNDEF_THREAD
#endif

#ifdef SNHK_UNDEF_INLINE
#undef SM_INLINE
#undef SNHK_UNDEF_INLINE
#endif

#endif