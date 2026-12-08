// File: elastic_moduli.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// EVERY ISOTROPIC MODEL MUST BE THE MATERIAL IT IS GIVEN. Each takes a Lame pair
// (mu, lambda) and, to first order about the rest pose, has to linearize to that
// same pair, in three dimensions and for a membrane. A model can be perfectly
// self-consistent (force the gradient of its energy, Hessian the derivative of
// its force) and still be the wrong material: a stable neo-Hookean without its
// volume shift linearizes to (mu, lambda - mu), and a shear term written in the
// fourth power of (s - 1) linearizes to no shear stiffness at all. So both
// properties are asserted, the linearization first.
//
// For an isotropic energy of the principal stretches with a stress-free rest
// state, the linearized material reads off the rest Hessian: lambda is the
// off-diagonal entry and 2 mu is the diagonal minus the off-diagonal.

#include "data.hpp"
#include "energy/model/arap.hpp"
#include "energy/model/snhk.hpp"
#include "energy/model/stvk.hpp"

#include <cmath>
#include <cstdio>
#include <initializer_list>

static int failures = 0;

static void check(const char *name, float got, float want, float scale) {
    float error = std::fabs(got - want) / scale;
    if (!(error < 2e-3f)) {
        std::printf("  FAIL %-28s got %g want %g\n", name, got, want);
        ++failures;
    }
}

template <class Table>
static void linearization(const char *name, const Table &t, int dim, float mu,
                          float lambda) {
    float scale = mu + lambda;
    for (int i = 0; i < dim; ++i) {
        check(name, t.deda[i], 0.0f, scale);
        for (int j = 0; j < dim; ++j) {
            if (i != j) {
                check(name, t.d2ed2a(i, j), lambda, scale);
                check(name, t.d2ed2a(i, i) - t.d2ed2a(i, j), 2.0f * mu, scale);
            }
        }
    }
}

// The gradient against a central difference of the energy, and the Hessian
// against a central difference of the gradient, away from rest.
template <int N, class V, class Energy, class Table>
static void consistency(const char *name, V s, Energy energy, Table table,
                        float scale) {
    const float h = 1e-2f;
    auto at = table(s);
    for (int j = 0; j < N; ++j) {
        V p = s, m = s;
        p[j] += h;
        m[j] -= h;
        auto tp = table(p);
        auto tm = table(m);
        float g = (energy(p) - energy(m)) / (2.0f * h);
        check(name, at.deda[j], g, scale);
        for (int i = 0; i < N; ++i) {
            check(name, at.d2ed2a(i, j), (tp.deda[i] - tm.deda[i]) / (2.0f * h),
                  scale);
        }
    }
}

int main() {
    const float young = 1.0f;
    for (float nu : {0.1f, 0.2f, 0.3f, 0.45f}) {
        // The 3D pair, and the plane-stress lambda a membrane is handed.
        float mu = young / (2.0f * (1.0f + nu));
        float lambda = young * nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
        float plane = 2.0f * mu * lambda / (lambda + 2.0f * mu);
        Vec3f one3(1.0f, 1.0f, 1.0f);
        Vec2f one2(1.0f, 1.0f);
        std::printf("nu %.2f: mu %.4f lambda %.4f membrane lambda %.4f\n", nu,
                    mu, lambda, plane);
        linearization("solid ARAP", ARAP::make_diff_table3(one3, mu, lambda), 3,
                      mu, lambda);
        linearization("solid StVK", StVK::make_diff_table3(one3, mu, lambda), 3,
                      mu, lambda);
        linearization("solid SNHk", SNHk::make_diff_table3(one3, mu, lambda), 3,
                      mu, lambda);
        linearization("membrane ARAP", ARAP::make_diff_table2(one2, mu, plane),
                      2, mu, plane);
        linearization("membrane StVK", StVK::make_diff_table2(one2, mu, plane),
                      2, mu, plane);
        linearization("membrane SNHk", SNHk::make_diff_table2(one2, mu, plane),
                      2, mu, plane);

        // Near incompressibility lambda dominates and an fp32 difference of
        // the energy resolves less, so the scale is the pair's own.
        float scale = 10.0f * (mu + lambda);
        Vec3f s3(1.2f, 0.9f, 1.05f);
        Vec2f s2(1.2f, 0.85f);
        consistency<3>(
            "derivatives ARAP 3D", s3,
            [&](const Vec3f &s) { return ARAP::energy(s, mu, lambda); },
            [&](const Vec3f &s) {
                return ARAP::make_diff_table3(s, mu, lambda);
            },
            scale);
        consistency<3>(
            "derivatives StVK 3D", s3,
            [&](const Vec3f &s) { return StVK::energy(s, mu, lambda); },
            [&](const Vec3f &s) {
                return StVK::make_diff_table3(s, mu, lambda);
            },
            scale);
        consistency<3>(
            "derivatives SNHk 3D", s3,
            [&](const Vec3f &s) { return SNHk::energy(s, mu, lambda); },
            [&](const Vec3f &s) {
                return SNHk::make_diff_table3(s, mu, lambda);
            },
            scale);
        consistency<2>(
            "derivatives ARAP 2D", s2,
            [&](const Vec2f &s) { return ARAP::energy(s, mu, plane); },
            [&](const Vec2f &s) {
                return ARAP::make_diff_table2(s, mu, plane);
            },
            scale);
        consistency<2>(
            "derivatives StVK 2D", s2,
            [&](const Vec2f &s) { return StVK::energy(s, mu, plane); },
            [&](const Vec2f &s) {
                return StVK::make_diff_table2(s, mu, plane);
            },
            scale);
    }
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS: every isotropic model linearizes to the pair it is given\n");
    return 0;
}
