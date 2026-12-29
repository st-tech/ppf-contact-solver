// File: woven_limit.cpp
// Code: Claude Code
// License: Apache v2.0
//
// The strain limiter of a face with a shear limit. Its force is the barrier's
// slope along the numeric gradient of each limited quantity, taken in double:
// the stretch along warp, along weft, and the sine of the shear angle. Its
// Hessian is the derivative of the force, less the shear's second derivative,
// which it leaves out. A line search over random sweeps ends inside all three
// limits, and at one of them where it was cut.

#include "data.hpp"
#include "linalg/eigsolve.hpp"
#include "strainlimiting/shell_strain.kernel.cpp"

#include <cmath>
#include <cstdio>

namespace {

constexpr float LIMIT = 0.05f, SHEAR = 0.5f;
constexpr float SCALE[2] = {3.0f, 7.0f};
int failures = 0, cut = 0, whole = 0, sheared = 0;

unsigned seed = 9176u;
float next_float(float lo, float hi) {
    seed = seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * static_cast<float>(seed >> 8) / 16777215.0f;
}

double quantity(int which, const double (&F)[6]) {
    const double u = std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);
    const double v = std::sqrt(F[3] * F[3] + F[4] * F[4] + F[5] * F[5]);
    if (which < 2) {
        return (which == 0 ? u : v) - 1.0;
    }
    return std::fabs(F[0] * F[3] + F[1] * F[4] + F[2] * F[5]) / (u * v);
}

void derivatives(int which, const Mat3x2f &at, double (&g)[6], double (&H)[6][6]) {
    double F[6];
    for (int i = 0; i < 6; ++i) {
        F[i] = at.m[i];
    }
    const double h = 1e-4;
    auto moved = [&](int i, double a, int j, double b) {
        double G[6];
        for (int k = 0; k < 6; ++k) {
            G[k] = F[k] + (k == i ? a : 0.0) + (k == j ? b : 0.0);
        }
        return quantity(which, G);
    };
    for (int i = 0; i < 6; ++i) {
        g[i] = (moved(i, h, i, 0.0) - moved(i, -h, i, 0.0)) / (2.0 * h);
        for (int j = 0; j < 6; ++j) {
            H[i][j] = (moved(i, h, j, h) - moved(i, h, j, -h) - moved(i, -h, j, h) +
                       moved(i, -h, j, -h)) / (4.0 * h * h);
        }
    }
}

void expect(double error, double bound, const char *what) {
    if (!(error <= bound)) {
        std::printf("%s is off by %g, over %g\n", what, error, bound);
        ++failures;
    }
}

Mat3x2f random_gradient(float amplitude) {
    // Columns of unit length at a random angle inside the limit, turned in space
    // by a little and stretched by a little.
    const float shear = next_float(-0.9f * SHEAR, 0.9f * SHEAR);
    Mat3x2f F;
    F << 1.0f, shear, 0.0f, std::sqrt(1.0f - shear * shear), 0.0f, 0.0f;
    const float s[2] = {1.0f + next_float(-amplitude, amplitude),
                        1.0f + next_float(-amplitude, amplitude)};
    const float turn = next_float(-3.0f, 3.0f);
    for (int j = 0; j < 2; ++j) {
        const float y = F(1, j);
        F(1, j) = std::cos(turn) * y;
        F(2, j) = std::sin(turn) * y;
        for (int i = 0; i < 3; ++i) {
            F(i, j) *= s[j];
        }
    }
    return F;
}

void check_force(Barrier barrier) {
    const Mat3x2f F = random_gradient(0.9f * LIMIT);
    Vec2f stretch;
    float shear;
    shell_woven_strain(F, stretch, shear);
    Mat3x2f force;
    Mat6x6f hessian;
    shell_woven_limit(F, stretch, shear, LIMIT, SHEAR, SCALE[0], SCALE[1], barrier,
                      force, hessian);
    double f[6] = {}, H[6][6] = {};
    for (int which = 0; which < 3; ++which) {
        const float gap = which < 2 ? LIMIT - stretch[which] : SHEAR - std::fabs(shear);
        const float reach = shell_woven_band(which < 2 ? LIMIT : SHEAR);
        if (!(gap < reach)) {
            continue;
        }
        sheared += which == 2;
        const double scale = which < 2 ? SCALE[0] : SCALE[1];
        const double slope = -barrier_gradient(gap, reach, 0.0f, barrier);
        const double curvature = barrier_curvature(gap, reach, 0.0f, barrier);
        if (!(slope >= 0.0 && curvature >= 0.0)) {
            std::printf("the barrier pushes toward the limit\n");
            ++failures;
        }
        double g[6], second[6][6];
        derivatives(which, F, g, second);
        for (int i = 0; i < 6; ++i) {
            f[i] += scale * slope * g[i];
            for (int j = 0; j < 6; ++j) {
                H[i][j] += scale * (curvature * g[i] * g[j] +
                                    (which < 2 ? slope * second[i][j] : 0.0));
            }
        }
    }
    double df = 0.0, nf = 0.0, dh = 0.0, nh = 0.0;
    for (int i = 0; i < 6; ++i) {
        df += (force.m[i] - f[i]) * (force.m[i] - f[i]);
        nf += f[i] * f[i];
        for (int j = 0; j < 6; ++j) {
            dh += (hessian(i, j) - H[i][j]) * (hessian(i, j) - H[i][j]);
            nh += H[i][j] * H[i][j];
        }
    }
    expect(std::sqrt(df), 1e-4 * std::sqrt(nf) + 1e-7, "the force");
    expect(std::sqrt(dh), 1e-4 * std::sqrt(nh) + 1e-6, "the Hessian");
    const Mat6x6f before = hessian;
    linalg::psd_project_symmetric<6>(hessian, 0.0f);
    expect((hessian - before).norm(), 1e-5 * before.norm(), "the positive part");
}

void check_sweep() {
    const Mat3x2f from = random_gradient(0.9f * LIMIT);
    Mat3x2f to = from;
    for (int i = 0; i < 6; ++i) {
        to.m[i] += next_float(-0.4f, 0.4f);
    }
    // The unit triangle, so the edges are the columns.
    const Vec3f origin(0.0f, 0.0f, 0.0f);
    const float t = shell_strain_toi(
        origin, Vec3f(from.col(0)), Vec3f(from.col(1)), origin, Vec3f(to.col(0)),
        Vec3f(to.col(1)), Mat2x2f::Identity(), LIMIT, SHEAR, 1.0f);
    const Mat3x2f df = to - from;
    const float excess = shell_limit_excess(from + t * df, LIMIT, SHEAR);
    if (!(t >= 0.0f && t <= 1.0f && excess < 0.0f)) {
        std::printf("a sweep to %g ends %g past the limit\n", t, excess);
        ++failures;
    }
    if (t < 1.0f) {
        ++cut;
        expect(-excess, 1e-4, "where a cut sweep ends");
    } else {
        ++whole;
    }
}

} // namespace

int main() {
    for (int i = 0; i < 300; ++i) {
        check_force(static_cast<Barrier>(i % 3));
        check_sweep();
    }
    if (sheared < 20) {
        std::printf("only %d poses reach the shear barrier\n", sheared);
        ++failures;
    }
    std::printf("%s: 300 poses, %d near the shear limit, %d sweeps cut, %d whole\n",
                failures ? "FAIL" : "PASS", sheared, cut, whole);
    return failures != 0;
}
