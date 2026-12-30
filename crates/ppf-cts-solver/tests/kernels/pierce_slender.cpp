// File: pierce_slender.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// A HOST TEST, DRIVEN BY `tests/kernel_gates.rs`.
//
// Regression gate for the inside test of the edge-triangle pierce predicate in
// contact/intersect_core.hpp, on SLENDER triangles: a side face of a long
// cylinder, about 53 mm by 1 mm. An edge that crosses the face's plane a few
// micrometers past its short side does not touch the face, and a predicate
// that says it does aborts a valid step.
//
// The barycentric weights from a 2x2 Gram solve get this wrong in fp32, because
// the solve squares the conditioning. The faces are turned to many directions,
// so that no bounding-box shortcut can pass this gate in place of the test.

#include "contact/intersect_core.hpp"

#include <cmath>
#include <cstdio>

// The pre-fix inside test, kept here and ONLY here so the gate can show what it
// is protecting against. Never reintroduce this into the solver.
static bool inside_gram(const float *p, const float *d1, const float *d2) {
    float a00 = isect::dot3(d1, d1), a01 = isect::dot3(d1, d2),
          a11 = isect::dot3(d2, d2), b0 = isect::dot3(d1, p),
          b1 = isect::dot3(d2, p);
    float det = a00 * a11 - a01 * a01;
    if (det == 0.0f) {
        return false;
    }
    float w0 = (a11 * b0 - a01 * b1) / det;
    float w1 = (a00 * b1 - a01 * b0) / det;
    return w0 >= 0.0f && w1 >= 0.0f && 1.0f - w0 - w1 >= 0.0f;
}

static void rotate(double yaw, double pitch, const double *in, float *out) {
    const double x = cos(yaw) * in[0] - sin(yaw) * in[1];
    const double y = sin(yaw) * in[0] + cos(yaw) * in[1];
    out[0] = (float)(cos(pitch) * x + sin(pitch) * in[2]);
    out[1] = (float)y;
    out[2] = (float)(-sin(pitch) * x + cos(pitch) * in[2]);
}

int main() {
    const double length = 0.053, width = 0.001;
    const int order[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1},
                             {0, 2, 1}, {2, 1, 0}, {1, 0, 2}};
    long checks = 0, false_hits = 0, misses = 0, gram_false_hits = 0;
    for (int i = 0; i < 40; ++i) {
        for (int j = 0; j < 20; ++j) {
            const double yaw = 0.157 * i, pitch = 0.151 * j;
            for (int k = 1; k < 10; ++k) {
                for (int inside = 0; inside < 2; ++inside) {
                    // The face lies in y = 0 with its short side at x = length.
                    // The edge crosses that plane 4 um to either side of it.
                    const double x = length + (inside ? -4e-6 : 4e-6);
                    const double z = width * k / 10.0;
                    const double pts[5][3] = {
                        {0.0, 0.0, 0.0},
                        {length, 0.0, 0.0},
                        {length, 0.0, width},
                        {x, -0.0005, z},
                        {x, 0.004, z},
                    };
                    float r[5][3];
                    for (int m = 0; m < 5; ++m) {
                        rotate(yaw, pitch, pts[m], r[m]);
                    }
                    for (int o = 0; o < 6; ++o) {
                        const float *v0 = r[order[o][0]];
                        const float *v1 = r[order[o][1]];
                        const float *v2 = r[order[o][2]];
                        const bool hit = isect::edge_triangle_intersect<float>(
                            r[3], r[4], v0, v1, v2);
                        ++checks;
                        misses += inside && !hit;
                        false_hits += !inside && hit;
                        if (!inside) {
                            float d1[3], d2[3], p[3];
                            const double t = 0.0005 / 0.0045;
                            for (int c = 0; c < 3; ++c) {
                                d1[c] = v1[c] - v0[c];
                                d2[c] = v2[c] - v0[c];
                                p[c] = (float)(r[3][c] - v0[c] +
                                               t * (r[4][c] - r[3][c]));
                            }
                            gram_false_hits += inside_gram(p, d1, d2);
                        }
                    }
                }
            }
        }
    }
    printf("slender face, edge 4 um inside or outside its short side\n");
    printf("  checks                               : %ld\n", checks);
    printf("  false crossings (outside, reported)  : %ld  <-- must be 0\n",
           false_hits);
    printf("  missed crossings (inside, unreported): %ld  <-- must be 0\n",
           misses);
    printf("  false crossings of the Gram solve    : %ld  <-- must be > 0\n",
           gram_false_hits);
    const bool ok = false_hits == 0 && misses == 0 && gram_false_hits > 0;
    printf("\n%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
