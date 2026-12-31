// File: pressure_translation.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

// The pressure on a face of an inflated shell does not depend on where the
// scene stands. A shell may be open (a single sheet, or panels held together
// by stitches), and a force read from absolute positions there grows with the
// distance from the world origin. So every face is evaluated at the origin and
// far from it, and its force is held to `p A n / 3` at each vertex.

#include "data.hpp"
#include "linalg/eigsolve.hpp"
#include <cmath>
#include <cstdio>

// After the eigen solver, which the kernel reads without including it.
#include "energy/face_force.kernel.cpp"

int main() {
    const float pressure = 30.0f;
    const Vec3f corner[3] = {Vec3f(0.0f, 0.0f, 0.0f), Vec3f(0.5f, 0.125f, 0.0f),
                             Vec3f(0.125f, 0.25f, 0.375f)};
    // Offsets and corners are sums of powers of two, so moving a face is exact.
    const Vec3f offset[4] = {Vec3f(0.0f, 0.0f, 0.0f), Vec3f(0.0f, 1.0f, 0.0f),
                             Vec3f(16.0f, 0.0f, 0.0f),
                             Vec3f(-64.0f, 32.0f, 128.0f)};
    const Vec3f normal =
        (corner[1] - corner[0]).cross(corner[2] - corner[0]);
    int failed = 0;
    Mat9x9f first_hessian;
    for (int k = 0; k < 4; ++k) {
        Mat3x3f gradient;
        Mat9x9f hessian;
        face_pressure_force_hessian(corner[0] + offset[k],
                                    corner[1] + offset[k],
                                    corner[2] + offset[k], pressure, gradient,
                                    hessian);
        float force_error = 0.0f, hessian_error = 0.0f;
        for (int i = 0; i < 3; ++i) {
            for (int d = 0; d < 3; ++d) {
                const float expected = pressure * normal[d] / 6.0f;
                force_error = std::fmax(
                    force_error, std::fabs(-gradient(d, i) - expected));
            }
        }
        if (k == 0) {
            first_hessian = hessian;
        }
        for (int e = 0; e < 81; ++e) {
            hessian_error = std::fmax(
                hessian_error,
                std::fabs(hessian.m[e] - first_hessian.m[e]));
        }
        printf("offset (%g, %g, %g): force error %g, Hessian change %g\n",
               offset[k][0], offset[k][1], offset[k][2], force_error,
               hessian_error);
        if (force_error > 1e-4f || hessian_error > 1e-4f) {
            ++failed;
        }
    }
    printf("%s: 4 offsets\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
