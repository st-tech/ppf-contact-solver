// File: baraffwitkin_projection.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

// The Hessian of `BaraffWitkin::material` is the derivative of its gradient
// with the negative eigenvalues of the stretch and of the shear term clamped
// to zero, each term on its own. The derivatives are taken here as central
// differences of the solver's own gradients and clamped by the general
// eigensolver, over sheared, stretched and turned deformations.

#include "data.hpp"
#include "linalg/eigsolve.hpp"
#include "energy/model/baraffwitkin.hpp"

#include <cmath>
#include <cstdio>

namespace {

unsigned seed = 12345u;
float next_float(float lo, float hi) {
    seed = seed * 1664525u + 1013904223u;
    const float unit = static_cast<float>((seed >> 8) & 0xFFFFFFu) / 16777215.0f;
    return lo + unit * (hi - lo);
}

using Gradient = Mat3x2f (*)(const Mat3x2f &, float);

constexpr float WEFT = 0.4f;
Mat3x2f stretch_gradient(const Mat3x2f &F, float mu) {
    return BaraffWitkin::stretch_gradient(F, mu, WEFT * mu);
}

Mat6x6f clamped_difference(Gradient gradient, const Mat3x2f &F, float weight) {
    const float h = 1.0f / 64.0f;
    Mat6x6f H = Mat6x6f::Zero();
    for (int j = 0; j < 6; ++j) {
        Mat3x2f ahead = F, behind = F;
        ahead.m[j] += h;
        behind.m[j] -= h;
        const Mat3x2f slope =
            (gradient(ahead, weight) - gradient(behind, weight)) / (2.0f * h);
        for (int i = 0; i < 6; ++i) {
            H(i, j) += 0.5f * slope.m[i];
            H(j, i) += 0.5f * slope.m[i];
        }
    }
    linalg::psd_project_symmetric<6>(H, 0.0f);
    return H;
}

} // namespace

int main() {
    const float mu = 1.0f, lmd = 5.0f;
    int cases = 0, failed = 0;
    float worst = 0.0f;
    const float amplitudes[3] = {0.01f, 0.1f, 0.3f};
    for (float amplitude : amplitudes) {
        for (int k = 0; k < 200; ++k) {
            Mat3x2f F;
            F << 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f;
            for (int i = 0; i < 6; ++i) {
                F.m[i] += next_float(-amplitude, amplitude);
            }
            Mat3x2f gradient;
            Mat6x6f hessian;
            BaraffWitkin::material(F, mu, WEFT * mu, lmd, gradient, hessian);
            const Mat6x6f expected =
                clamped_difference(stretch_gradient, F, mu) +
                clamped_difference(BaraffWitkin::shear_gradient, F, lmd);
            const float error = (hessian - expected).norm() / expected.norm();
            worst = std::fmax(worst, error);
            failed += !(error < 1.0e-3f);
            ++cases;
        }
    }
    std::printf("%s: %d cases, %d off, worst relative error %g\n",
                failed ? "FAIL" : "PASS", cases, failed, worst);
    return failed != 0;
}
