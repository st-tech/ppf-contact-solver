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

// THE VOLUME COEFFICIENT IS lambda + mu, NOT lambda (Smith, de Goes and Kim,
// "Stable Neo-Hookean Flesh Simulation", 2018). The `-mu * (J - 1)` term that
// holds the rest state also lowers the small-strain Lame lambda by mu, so with
// lambda passed through unshifted the material linearizes to (mu, lambda - mu):
// a softer solid than the one authored, auxetic below a Poisson's ratio of 0.25
// and with a negative bulk modulus below 0.125. All three functions here take
// the Lame lambda and apply the shift themselves, so no caller does.
SM_INLINE float volume_stiffness(float mu, float lmd) { return lmd + mu; }

SM_INLINE float energy(SM_THREAD const Vec3f &S, float mu, float lmd) {
    float a = S[0];
    float b = S[1];
    float c = S[2];
    float I2 = a * a + b * b + c * c;
    float I3 = a * b * c;
    float k = volume_stiffness(mu, lmd);
    return 0.5f * mu * (I2 - 3.0f) - mu * (I3 - 1.0f) +
           0.5f * k * (I3 - 1.0f) * (I3 - 1.0f);
}

SM_INLINE DiffTable3 make_diff_table3(SM_THREAD const Vec3f &S, float mu,
                                      float lmd) {
    DiffTable3 table;
    float k = volume_stiffness(mu, lmd);
    float a = S[0];
    float b = S[1];
    float c = S[2];
    float I3 = a * b * c;
    table.deda[0] = k * b * c * (I3 - 1.0f) + mu * (a - b * c);
    table.deda[1] = k * a * c * (I3 - 1.0f) + mu * (b - a * c);
    table.deda[2] = k * a * b * (I3 - 1.0f) + mu * (c - a * b);
    table.d2ed2a(0, 0) = k * b * b * c * c + mu;
    table.d2ed2a(1, 1) = k * a * a * c * c + mu;
    table.d2ed2a(2, 2) = k * a * a * b * b + mu;
    table.d2ed2a(0, 1) = k * I3 * c + k * c * (I3 - 1.0f) - mu * c;
    table.d2ed2a(0, 2) = k * I3 * b + k * b * (I3 - 1.0f) - mu * b;
    table.d2ed2a(1, 2) = k * I3 * a + k * a * (I3 - 1.0f) - mu * a;
    table.d2ed2a(1, 0) = table.d2ed2a(0, 1);
    table.d2ed2a(2, 0) = table.d2ed2a(0, 2);
    table.d2ed2a(2, 1) = table.d2ed2a(1, 2);
    return table;
}

SM_INLINE DiffTable2 make_diff_table2(SM_THREAD const Vec2f &S, float mu,
                                      float lmd) {
    DiffTable2 table;
    float k = volume_stiffness(mu, lmd);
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