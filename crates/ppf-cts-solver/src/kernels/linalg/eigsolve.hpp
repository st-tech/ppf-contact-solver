// File: eigsolve.hpp
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// In-house symmetric eigensolvers in float32, replacing
// Eigen::SelfAdjointEigenSolver on the device: a closed form for 2x2 and cyclic
// Jacobi for 3x3. Every literal is float-ified (no double promotion on device),
// and eigenvalues come out sorted ASCENDING with eigenvectors permuted to
// match, which is Eigen's convention the eigenanalysis bodies rely on.

#ifndef LINALG_EIGSOLVE_HPP
#define LINALG_EIGSOLVE_HPP

// Unconditional, so a unit that names this header gets `linalg::SMat` without
// depending on having been handed it first. See the same split in smat.hpp.
#include "smat.hpp"

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif

#define LA_HD __host__ __device__

#ifndef SM_THREAD
#define SM_THREAD
#define EIG_UNDEF_SM_THREAD
#endif
#ifndef SM_SQRT
#define SM_SQRT sqrtf
#define EIG_UNDEF_SM_SQRT
#endif
#ifndef SM_ABS
#define SM_ABS fabsf
#define EIG_UNDEF_SM_ABS
#endif
#ifndef SM_MAX
#define SM_MAX fmaxf
#define EIG_UNDEF_SM_MAX
#endif

namespace linalg {
namespace eig {

using M2 = SMat<float, 2, 2>;
using V2 = SMat<float, 2, 1>;
using M3 = SMat<float, 3, 3>;
using V3 = SMat<float, 3, 1>;

// ============================== 2x2 =========================================
static LA_HD V2 eigvalues2(SM_THREAD const M2 &A) {
    float a00 = A(0, 0), a01 = A(0, 1), a11 = A(1, 1);
    float tmp = a00 - a11;
    float D = 0.5f * SM_SQRT(tmp * tmp + 4.0f * a01 * a01);
    float mid = 0.5f * (a00 + a11);
    return V2(mid - D, mid + D); // ascending
}
static LA_HD V2 rot90(SM_THREAD const V2 &x) { return V2(x[1], -x[0]); }
static LA_HD V2 find_ortho2(SM_THREAD const M2 &A,
                            SM_THREAD const V2 &x, float sqr_eps) {
    V2 u = rot90(A.col(0));
    V2 v = rot90(A.col(1));
    if (u.squaredNorm() > sqr_eps)
        return u.normalized();
    else if (v.squaredNorm() > sqr_eps)
        return v.normalized();
    else
        return rot90(x);
}
static LA_HD M2 eigvectors2(SM_THREAD const M2 &A,
                            SM_THREAD const V2 &lmd) {
    float eps = 1e-7f;
    float sqr_eps = eps * eps;
    V2 u = find_ortho2(A - lmd[0] * M2::Identity(), V2(0.0f, 1.0f), sqr_eps);
    // A symmetric 2x2 has EXACTLY orthogonal eigenvectors: the 2nd is the exact
    // orthogonal complement rot90(u). Solving (A - lmd[1] I) independently makes
    // u,v collapse toward parallel for clustered lmd -> ortho up to 0.29. rot90 is
    // a pure swap+negate (no division, |rot90(u)|=|u|), so it never NaNs.
    V2 v = rot90(u);
    M2 result;
    result << u, v;
    return result;
}

// Symmetric 2x2 eigensolve; eigenvalues ASCENDING, eigenvectors as columns.
static LA_HD void symm2x2(SM_THREAD const M2 &A, SM_THREAD V2 &val,
                          SM_THREAD M2 &vec) {
    // Infinity-norm (max-abs) scale, NOT Frobenius A.norm(): squaring an entry
    // ~1e20 gives ~1e40 > FLT_MAX (3.4e38) -> scale=inf -> B=0 -> val=inf*0=NaN.
    // fabsf/fmaxf never square, so no overflow on huge inputs (and no subnormal
    // underflow on tiny ones).
    float scale = 0.0f;
    scale = SM_MAX(scale, SM_ABS(A.m[0]));
    scale = SM_MAX(scale, SM_ABS(A.m[1]));
    scale = SM_MAX(scale, SM_ABS(A.m[2]));
    scale = SM_MAX(scale, SM_ABS(A.m[3]));
    if (scale <= 0.0f) {
        val = V2(0.0f, 0.0f);
        vec = M2::Identity();
        return;
    }
    M2 B = A / scale;
    V2 lmd = eigvalues2(B);       // ascending
    M2 evec = eigvectors2(B, lmd);
    val = scale * lmd;
    vec = evec;
}

// ============================== 3x3 =========================================
// Symmetric 3x3 eigensolve; eigenvalues ASCENDING, eigenvectors as columns.
static LA_HD void symm3x3(SM_THREAD const M3 &A, SM_THREAD V3 &val,
                          SM_THREAD M3 &vec) {
    // Infinity-norm (max-abs) scale (see symm2x2): Frobenius A.norm() squares
    // each entry and overflows float32 for large-magnitude matrices -> NaN.
    float scale = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i)
        scale = SM_MAX(scale, SM_ABS(A.m[i]));
    if (scale <= 0.0f) {
        val = V3(0.0f, 0.0f, 0.0f);
        vec = M3::Identity();
        return;
    }
    // A MATRIX BELOW 2^-126 IS LIFTED BY 2^100 BEFORE ITS SCALE IS INVERTED.
    // Below 2^-128 `1 / scale` overflows to infinity and every zero entry of D
    // becomes `0 * inf = NaN`. Lifting both factors by a power of two is exact
    // and leaves D = A / scale as it was meant, so the eigenvalues below are
    // still `scale * D(k, k)`. A matrix at 2^-126 or above keeps the old D, bit
    // for bit.
    M3 D = (1.0f / scale) * A;
    if (scale < 1.17549435e-38f) {
        D = (1.0f / (scale * 1.26765060e30f)) * (1.26765060e30f * A);
    }
    // Assembly promises symmetry, but averaging the mirrored entries makes the
    // promise structural at the eigensolver boundary and matches the proven
    // shared_math implementation.
    for (int p = 0; p < 3; ++p) {
        for (int q = p + 1; q < 3; ++q) {
            float s = 0.5f * (D(p, q) + D(q, p));
            D(p, q) = s;
            D(q, p) = s;
        }
    }
    M3 V = M3::Identity();
    for (int sweep = 0; sweep < 8; ++sweep) {
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                float apq = D(p, q);
                if (SM_ABS(apq) > 1.0e-20f) {
                    float app = D(p, p);
                    float aqq = D(q, q);
                    float theta = 0.5f * (aqq - app) / apq;
                    float sign = theta >= 0.0f ? 1.0f : -1.0f;
                    float t =
                        sign / (SM_ABS(theta) +
                                SM_SQRT(theta * theta + 1.0f));
                    float c = 1.0f / SM_SQRT(t * t + 1.0f);
                    float s = t * c;
                    for (int k = 0; k < 3; ++k) {
                        float dkp = D(k, p), dkq = D(k, q);
                        D(k, p) = c * dkp - s * dkq;
                        D(k, q) = s * dkp + c * dkq;
                    }
                    for (int k = 0; k < 3; ++k) {
                        float dpk = D(p, k), dqk = D(q, k);
                        D(p, k) = c * dpk - s * dqk;
                        D(q, k) = s * dpk + c * dqk;
                    }
                    for (int k = 0; k < 3; ++k) {
                        float vkp = V(k, p), vkq = V(k, q);
                        V(k, p) = c * vkp - s * vkq;
                        V(k, q) = s * vkp + c * vkq;
                    }
                }
            }
        }
    }
    V3 eigenvalues(scale * D(0, 0), scale * D(1, 1), scale * D(2, 2));
    // Sort ascending, carrying columns of V with their eigenvalues.
    for (int i = 0; i < 2; ++i) {
        int smallest = i;
        for (int j = i + 1; j < 3; ++j) {
            if (eigenvalues[j] < eigenvalues[smallest]) {
                smallest = j;
            }
        }
        if (smallest != i) {
            float l = eigenvalues[i];
            eigenvalues[i] = eigenvalues[smallest];
            eigenvalues[smallest] = l;
            V3 column = V.col(i);
            V.col(i) = V.col(smallest);
            V.col(smallest) = column;
        }
    }
    val = eigenvalues;
    vec = V;
}

} // namespace eig

// Project a symmetric NxN matrix (in place) onto its nearest positive-
// semidefinite matrix in the Frobenius sense: eigen-decompose and clamp every
// eigenvalue up to `floor` (pass 0 for the nearest PSD). Cyclic Jacobi in
// float32; meant for the small dense bending Hessians (rod bend N=9, shell bend
// N=12). The caller must pass a numerically symmetric matrix. This is the
// projected-Newton step: it keeps the exact Hessian's positive-curvature
// content and only removes the indefinite directions, so the assembled Newton
// system stays SPD (the true bending Hessian, g g^T plus (theta-theta0) d2theta,
// is otherwise indefinite and breaks the SPD PCG solve).
template <int N>
static LA_HD void
psd_project_symmetric(SM_THREAD SMat<float, N, N> &A, float floor) {
    SMat<float, N, N> V = SMat<float, N, N>::Identity();
    float scale = 0.0f;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            scale = SM_MAX(scale, SM_ABS(A(i, j)));
    if (scale == 0.0f) {
        if (floor > 0.0f)
            for (int i = 0; i < N; ++i)
                A(i, i) = floor;
        return;
    }
    const float tiny = 1e-7f * scale;
    for (int sweep = 0; sweep < 24; ++sweep) {
        float off = 0.0f;
        for (int p = 0; p < N; ++p)
            for (int q = p + 1; q < N; ++q)
                off = SM_MAX(off, SM_ABS(A(p, q)));
        if (off <= tiny)
            break;
        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                const float apq = A(p, q);
                if (SM_ABS(apq) <= tiny)
                    continue;
                const float app = A(p, p);
                const float aqq = A(q, q);
                // Jacobi rotation angle that zeroes A(p, q).
                const float tau = (aqq - app) / (2.0f * apq);
                const float t = (tau >= 0.0f ? 1.0f : -1.0f) /
                                (SM_ABS(tau) + SM_SQRT(1.0f + tau * tau));
                const float c = 1.0f / SM_SQRT(1.0f + t * t);
                const float s = t * c;
                A(p, p) = c * c * app - 2.0f * s * c * apq + s * s * aqq;
                A(q, q) = s * s * app + 2.0f * s * c * apq + c * c * aqq;
                A(p, q) = 0.0f;
                A(q, p) = 0.0f;
                for (int k = 0; k < N; ++k) {
                    if (k == p || k == q)
                        continue;
                    const float akp = A(k, p);
                    const float akq = A(k, q);
                    const float np = c * akp - s * akq;
                    const float nq = s * akp + c * akq;
                    A(k, p) = np;
                    A(p, k) = np;
                    A(k, q) = nq;
                    A(q, k) = nq;
                }
                for (int k = 0; k < N; ++k) {
                    const float vkp = V(k, p);
                    const float vkq = V(k, q);
                    V(k, p) = c * vkp - s * vkq;
                    V(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }
    // Eigenvalues are the converged diagonal; clamp and reconstruct
    // A = V diag(max(lambda, floor)) V^T.
    float lam[N];
    for (int i = 0; i < N; ++i)
        lam[i] = SM_MAX(A(i, i), floor);
    for (int i = 0; i < N; ++i) {
        for (int j = i; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k)
                sum += V(i, k) * lam[k] * V(j, k);
            A(i, j) = sum;
            A(j, i) = sum;
        }
    }
}

} // namespace linalg

#ifdef EIG_UNDEF_SM_MAX
#undef SM_MAX
#undef EIG_UNDEF_SM_MAX
#endif
#ifdef EIG_UNDEF_SM_ABS
#undef SM_ABS
#undef EIG_UNDEF_SM_ABS
#endif
#ifdef EIG_UNDEF_SM_SQRT
#undef SM_SQRT
#undef EIG_UNDEF_SM_SQRT
#endif
#ifdef EIG_UNDEF_SM_THREAD
#undef SM_THREAD
#undef EIG_UNDEF_SM_THREAD
#endif
#undef LA_HD
#endif
