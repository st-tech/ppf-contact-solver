// File: crushed_tet.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// A HOST TEST, DRIVEN BY `tests/kernel_gates.rs`.
//
// A CRUSHED SOLID MUST COME BACK. An elastic energy may hold a second minimum
// at zero stretch: every force vanishes there, and if the energy also curves up
// the element stays collapsed once a contact has pressed it far enough. No
// derivative or rest-state check sees that. So one free tetrahedron starts
// near zero stretch and takes implicit Euler steps through the same
// factorization, table and projected Hessian the solver uses, and it has to
// reach its rest shape.
//
// The projected Hessian is checked on the way for stretches from 0 to 2 with
// either sign of the smallest: no eigenvalue below round-off.

#include "data.hpp"
#include "linalg/eigsolve.hpp"
#include "eigenanalysis/tet_eigenanalysis.kernel.cpp"
#include "utility/svd3x3.kernel.cpp"
#include "utility/tet_convert.kernel.cpp"
#include "energy/model/arap.hpp"
#include "energy/model/snhk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>

namespace {

typedef DiffTable3 (*Table)(const Vec3f &, float, float);
constexpr float EPS = 1e-3f;
int failures = 0;

// The unit tetrahedron, so its deformation gradient is its edge matrix.
void evaluate(Table model, const Mat3x3f &deformation, float mu, float lambda,
              Vec3f &sigma, Mat3x4f &gradient, Mat12x12f &hessian) {
    Mat3x3f u, vt;
    svd3x3_rv(deformation, u, sigma, vt);
    const Mat3x3f rest = Mat3x3f::Identity();
    const DiffTable3 table = model(sigma, mu, lambda);
    gradient = tet_convert_force(tet_spectral_force(table.deda, u, vt), rest, 1.0f);
    hessian = Mat12x12f::Zero();
    tet_spectral_hessian_fused(table.deda, table.d2ed2a, u, sigma, vt, EPS, rest,
                               1.0f, hessian);
}

// Gaussian elimination without pivoting: false when a pivot is not positive,
// which for a symmetric matrix means it is not positive definite.
bool solve(double a[12][12], double b[12]) {
    for (int k = 0; k < 12; ++k) {
        if (!(a[k][k] > 0.0)) return false;
        for (int i = k + 1; i < 12; ++i) {
            const double f = a[i][k] / a[k][k];
            for (int j = k; j < 12; ++j) a[i][j] -= f * a[k][j];
            b[i] -= f * b[k];
        }
    }
    for (int i = 11; i >= 0; --i) {
        for (int j = i + 1; j < 12; ++j) b[i] -= a[i][j] * b[j];
        b[i] /= a[i][i];
    }
    return true;
}

void recovers(const char *name, Table model, float nu, Vec3f start) {
    const float mu = 1.0f / (2.0f * (1.0f + nu));
    const float lambda = nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
    const double inertia = 0.25 / (0.5 * 0.5);
    double x[12] = {}, v[12] = {};
    for (int k = 0; k < 3; ++k) x[3 * (k + 1) + k] = start[k];
    // A small shear, so the start sits on no symmetry of the element.
    x[4] += 0.1 * start[2];
    Vec3f sigma;
    for (int step = 0; step < 3000; ++step) {
        Mat3x3f deformation;
        for (int d = 0; d < 3; ++d)
            for (int k = 0; k < 3; ++k)
                deformation(d, k) = static_cast<float>(x[3 * (k + 1) + d] - x[d]);
        Mat3x4f gradient;
        Mat12x12f hessian;
        evaluate(model, deformation, mu, lambda, sigma, gradient, hessian);
        double a[12][12], b[12], largest = 0.0;
        for (int i = 0; i < 12; ++i) largest = std::max(largest, double(hessian(i, i)));
        for (int i = 0; i < 12; ++i) {
            for (int j = 0; j < 12; ++j)
                a[i][j] = hessian(i, j) + (i == j ? inertia + 1e-5 * largest : 0.0);
            b[i] = inertia * v[i] - gradient(i % 3, i / 3);
        }
        if (!solve(a, b)) {
            std::printf("  FAIL %s nu %.3f: the matrix is indefinite at step %d\n", name, nu, step);
            ++failures;
            return;
        }
        // One Newton step per time step and no line search, so its length is capped.
        double length = 0.0;
        for (double entry : b) length = std::max(length, std::fabs(entry));
        const double scale = std::min(1.0, 0.1 / std::max(length, 1e-30));
        for (int i = 0; i < 12; ++i) {
            x[i] += scale * b[i];
            v[i] = scale * b[i];
        }
    }
    for (int k = 0; k < 3; ++k) {
        if (!(std::fabs(sigma[k] - 1.0f) < 0.01f)) {
            std::printf("  FAIL %s nu %.3f from (%g %g %g): stays at stretches %g %g %g\n", name, nu,
                        start[0], start[1], start[2], sigma[0], sigma[1], sigma[2]);
            ++failures;
            return;
        }
    }
}

void positive(const char *name, Table model, float nu) {
    const float mu = 1.0f / (2.0f * (1.0f + nu));
    const float lambda = nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
    for (int i = 0; i <= 8; ++i)
        for (int j = 0; j <= i; ++j)
            for (int k = -j; k <= j; ++k) {
                Mat3x3f deformation = Mat3x3f::Zero();
                deformation(0, 0) = 0.25f * i;
                deformation(1, 1) = 0.25f * j;
                deformation(2, 2) = 0.25f * k;
                Vec3f sigma;
                Mat3x4f gradient;
                Mat12x12f hessian;
                evaluate(model, deformation, mu, lambda, sigma, gradient, hessian);
                double a[12][12], b[12] = {}, largest = 0.0;
                for (int r = 0; r < 12; ++r) largest = std::max(largest, double(hessian(r, r)));
                for (int r = 0; r < 12; ++r)
                    for (int c = 0; c < 12; ++c)
                        a[r][c] = hessian(r, c) + (r == c ? 1e-5 * largest + 1e-9 : 0.0);
                if (!solve(a, b)) {
                    std::printf("  FAIL %s nu %.3f: indefinite at stretches %g %g %g\n", name, nu,
                                0.25 * i, 0.25 * j, 0.25 * k);
                    ++failures;
                }
            }
}

} // namespace

int main() {
    for (float nu : {0.0f, 0.1f, 0.3f, 0.45f, 0.499f}) {
        positive("ARAP", ARAP::make_diff_table3, nu);
        positive("SNHk", SNHk::make_diff_table3, nu);
        for (Vec3f start : {Vec3f(0.02f, 0.02f, 0.02f), Vec3f(0.06f, 0.04f, 0.016f),
                            Vec3f(0.3f, 0.3f, 0.02f), Vec3f(1.0f, 1.0f, 0.02f)}) {
            recovers("ARAP", ARAP::make_diff_table3, nu, start);
            recovers("SNHk", SNHk::make_diff_table3, nu, start);
        }
    }
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS: a crushed tetrahedron returns to its rest shape\n");
    return 0;
}
