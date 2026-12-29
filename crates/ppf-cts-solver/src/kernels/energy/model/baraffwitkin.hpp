// File: baraffwitkin.hpp
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#ifndef BARAFFWITKIN_HPP
#define BARAFFWITKIN_HPP

#ifndef SM_MSL_CONCAT
#include "../../common.hpp"
#include "../../data.hpp"
#endif

#ifndef SM_INLINE
#define SM_INLINE __device__ inline
#define BW_UNDEF_SM_INLINE
#endif
#ifndef SM_THREAD
#define SM_THREAD
#define BW_UNDEF_SM_THREAD
#endif
#ifndef SM_SQRT
#define SM_SQRT sqrtf
#define BW_UNDEF_SM_SQRT
#endif
#ifndef SM_MAX
#define SM_MAX fmaxf
#define BW_UNDEF_SM_MAX
#endif

namespace BaraffWitkin {

SM_INLINE Mat3x2f stretch_gradient(SM_THREAD const Mat3x2f &F, float mu_u,
                                   float mu_v) {
    const Vec3f fu = F.col(0);
    const Vec3f fv = F.col(1);
    float norm_u = fu.norm();
    float norm_v = fv.norm();
    Mat3x2f result;
    result << mu_u * (fu * (norm_u - 1.0f) / norm_u),
        mu_v * (fv * (norm_v - 1.0f) / norm_v);
    return result;
}

SM_INLINE Mat6x6f stretch_hessian(SM_THREAD const Mat3x2f &F, float mu_u,
                                  float mu_v) {
    float f1 = F(0, 0), f2 = F(1, 0), f3 = F(2, 0);
    float f4 = F(0, 1), f5 = F(1, 1), f6 = F(2, 1);
    float norm_1 = F.col(0).norm();
    float norm_2 = F.col(1).norm();

    Vec3f q1(f1, f2, f3);
    Vec3f q2, q2_1, q2_2, q2_3;
    q2_1 = Vec3f(f3, 0.0f, -f1).cross(q1);
    q2_2 = Vec3f(0.0f, f3, -f2).cross(q1);
    q2_3 = Vec3f(f2, -f1, 0.0f).cross(q1);
    float q2_sqr_norms[] = {q2_1.squaredNorm(), q2_2.squaredNorm(),
                            q2_3.squaredNorm()};
    if (q2_sqr_norms[0] > q2_sqr_norms[1] &&
        q2_sqr_norms[0] > q2_sqr_norms[2]) {
        q2 = q2_1;
    } else if (q2_sqr_norms[1] > q2_sqr_norms[0] &&
               q2_sqr_norms[1] > q2_sqr_norms[2]) {
        q2 = q2_2;
    } else {
        q2 = q2_3;
    }
    Vec3f q3 = q1.cross(q2);

    q1.normalize();
    q2.normalize();
    q3.normalize();

    float lmd1 = 1.0f;
    float lmd2 = 1.0f - 1.0f / norm_1;
    float lmd3 = 1.0f - 1.0f / norm_1;

    Vec3f q4(f4, f5, f6);
    Vec3f q5, q5_1, q5_2, q5_3;
    q5_1 = Vec3f(f6, 0.0f, -f4).cross(q4);
    q5_2 = Vec3f(0.0f, f6, -f5).cross(q4);
    q5_3 = Vec3f(f5, -f4, 0.0f).cross(q4);
    float sqr_norms[] = {q5_1.squaredNorm(), q5_2.squaredNorm(),
                         q5_3.squaredNorm()};
    if (sqr_norms[0] > sqr_norms[1] && sqr_norms[0] > sqr_norms[2]) {
        q5 = q5_1;
    } else if (sqr_norms[1] > sqr_norms[0] && sqr_norms[1] > sqr_norms[2]) {
        q5 = q5_2;
    } else {
        q5 = q5_3;
    }
    Vec3f q6 = q4.cross(q5);

    q4.normalize();
    q5.normalize();
    q6.normalize();

    float lmd4 = 1.0f;
    float lmd5 = 1.0f - 1.0f / norm_2;
    float lmd6 = 1.0f - 1.0f / norm_2;

    Mat3x3f H1 = Mat3x3f::Zero();
    Mat3x3f H2 = Mat3x3f::Zero();

    H1 += SM_MAX(0.0f, lmd1) * q1 * q1.transpose();
    H1 += SM_MAX(0.0f, lmd2) * q2 * q2.transpose();
    H1 += SM_MAX(0.0f, lmd3) * q3 * q3.transpose();

    H2 += SM_MAX(0.0f, lmd4) * q4 * q4.transpose();
    H2 += SM_MAX(0.0f, lmd5) * q5 * q5.transpose();
    H2 += SM_MAX(0.0f, lmd6) * q6 * q6.transpose();

    Mat6x6f H = Mat6x6f::Zero();
    H.block<3, 3>(0, 0) = mu_u * H1;
    H.block<3, 3>(3, 3) = mu_v * H2;

    return H;
}

SM_INLINE Mat3x2f shear_gradient(SM_THREAD const Mat3x2f &F, float lmd) {
    float w = F.col(0).dot(F.col(1));
    Mat3x2f result;
    result << w * F.col(1), w * F.col(0);
    return lmd * result;
}

// The projected Hessian of `lmd / 2 (fu . fv)^2`. The exact one is
// `lmd (g g^T + w S)`, `g = (fv, fu)`, `w = fu . fv` and `S` the exchange of
// the two columns. Its positive part has the pair in the span of `g` and
// `S g`, with the positive root of `x^2 - |F|^2 x - 3 w^2`, and the value |w|
// on the vectors that `S` multiplies by the sign of `w` and that are
// orthogonal to `g`. The second part is a projector, so no basis is formed.
SM_INLINE Mat6x6f shear_hessian(SM_THREAD const Mat3x2f &F, float lmd) {
    const Vec3f fu = F.col(0);
    const Vec3f fv = F.col(1);
    const float w = fu.dot(fv);
    const float I2 = F.squaredNorm();
    const float root = 0.5f * (I2 + SM_SQRT(I2 * I2 + 12.0f * w * w));
    Vec6f q;
    q.segment<3>(0) = w * fu + root * fv;
    q.segment<3>(3) = w * fv + root * fu;
    q.normalize();
    const float sign = w > 0.0f ? 1.0f : -1.0f;
    Vec3f p = fv + sign * fu;
    p.normalize();
    const Mat3x3f across =
        (0.5f * w) * (Mat3x3f::Identity() - p * p.transpose());

    Mat6x6f result = root * (q * q.transpose());
    result.block<3, 3>(0, 0) += sign * across;
    result.block<3, 3>(0, 3) += across;
    result.block<3, 3>(3, 0) += across;
    result.block<3, 3>(3, 3) += sign * across;
    return lmd * result;
}

// The whole material: the gradient and the Hessian of the stretch and shear
// terms together, in deformation-gradient space.
//
// ONE DEFINITION FOR TWO CALLERS, and that is why it is a function rather than
// four calls and two adds written out wherever they are needed. The fused
// membrane body assembles a face it already holds in registers; the staged
// pass computes the same pair over a whole range into device memory. Both
// compose the four terms above, so writing that composition twice is two
// implementations of one material, free to drift in association order the
// moment either is edited.
//
// THE TWO SUMS BELONG HERE AND NOT IN A CALLER. They are float adds over the
// stretch and shear terms, so a caller performing them would be arithmetic
// outside a shared body, in whatever association order that caller's language
// chose.
//
// The result is PSD by construction and this addition cannot lose it: each
// Hessian is assembled as `sum_k max(0, lambda_k) q_k q_k^T` over an analytic
// eigensystem, and a sum of PSD matrices is PSD.
//
// The outputs are references rather than a returned pair because a `Mat6x6f`
// is 144 bytes and this tree does not return matrices of that size by value;
// the caller owns the storage and states which address space it is in.
// The columns of F are the warp (UV X) and weft (UV Y) fibers wherever the
// face has a UV map, so each stretch term takes its own modulus and `lmd` is
// the shear between the two.
SM_INLINE void material(SM_THREAD const Mat3x2f &F, float mu_u, float mu_v,
                        float lmd,
                        SM_THREAD Mat3x2f &gradient,
                        SM_THREAD Mat6x6f &hessian) {
    Mat3x2f de0dF = stretch_gradient(F, mu_u, mu_v);
    Mat3x2f de1dF = shear_gradient(F, lmd);
    Mat6x6f d2e0dF2 = stretch_hessian(F, mu_u, mu_v);
    Mat6x6f d2e1dF2 = shear_hessian(F, lmd);
    gradient = de0dF + de1dF;
    hessian = d2e0dF2 + d2e1dF2;
}

} // namespace BaraffWitkin

#ifdef BW_UNDEF_SM_MAX
#undef SM_MAX
#undef BW_UNDEF_SM_MAX
#endif
#ifdef BW_UNDEF_SM_SQRT
#undef SM_SQRT
#undef BW_UNDEF_SM_SQRT
#endif
#ifdef BW_UNDEF_SM_THREAD
#undef SM_THREAD
#undef BW_UNDEF_SM_THREAD
#endif
#ifdef BW_UNDEF_SM_INLINE
#undef SM_INLINE
#undef BW_UNDEF_SM_INLINE
#endif
#endif
