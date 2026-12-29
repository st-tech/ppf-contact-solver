// File: tet_damping.kernel.cpp
// Code: GitHub Copilot
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#pragma once

// A NEUTRAL KERNEL SOURCE. This file is plain C++ and belongs to no backend:
// no preprocessor conditional, no macro of its own, and no spelling that only
// nvcc or only the Metal shader compiler accepts. ppf-cts-compute/seam/kernelgen.py renders
// it into the three forms the three compilers read, and the build hands each
// compiler its own form. The two facts a backend cannot infer are written as
// C++ attributes: `[[seam::device_fn]]` is the execution space, and
// `[[seam::thread]]` is the address space of a pointer or reference parameter.
// MSL requires the second on every pointer and reference type; CUDA and the
// host have one address space and are handed the same declarations with it
// removed.
//
// No include of its own. `Vec3f`, `Mat3x4f` and `Mat12x12f` arrive from
// whatever declares them for the backend that is compiling, which is data.hpp
// under nvcc and on the host and the shader prologue's aliases under MSL.

[[seam::device_fn]] inline void tet_add_stiffness_damping(
    const Vec3f *x, const Vec3f *current,
    float beta, float dt, Mat3x4f &gradient,
    Mat12x12f &hessian) {
    if (beta <= 0.0f || dt <= 0.0f) {
        return;
    }
    const float scale = beta / dt;
    float displacement[12];
    for (unsigned vertex_index = 0; vertex_index < 4; ++vertex_index) {
        for (unsigned dimension = 0; dimension < 3; ++dimension) {
            displacement[3 * vertex_index + dimension] =
                static_cast<float>(x[vertex_index][dimension] -
                                   current[vertex_index][dimension]);
        }
    }
    for (unsigned vertex_index = 0; vertex_index < 4; ++vertex_index) {
        for (unsigned row_dimension = 0; row_dimension < 3; ++row_dimension) {
            float force = 0.0f;
            const unsigned row = 3 * vertex_index + row_dimension;
            for (unsigned column = 0; column < 12; ++column) {
                force += hessian(row, column) * displacement[column];
            }
            gradient(row_dimension, vertex_index) += scale * force;
        }
    }
    hessian *= 1.0f + scale;
}
