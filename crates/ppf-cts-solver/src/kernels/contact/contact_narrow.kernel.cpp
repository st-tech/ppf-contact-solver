// File: contact_narrow.kernel.cpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#pragma once

// A NEUTRAL KERNEL SOURCE: the four narrow-phase contact visitors, one per pair
// kind, each turning a broad-phase candidate into an extended force and Hessian
// or into nothing.
//
// A COLLAPSED SEPARATION IS REPORTED, NOT ASSERTED. Every visitor reaches
// `embed_contact`, which requires the pair to be separated by more than the
// contact offset: at a non-positive gap the barrier is evaluated outside the
// domain it is defined on and the normal is a 0/0 normalize. Such a pair
// contributes nothing and writes a `CcdOverlapRecord` into its query's slot,
// the same record the CCD sweep writes, so the host ends the advance with a
// structured OverlappingStart naming the pair, which is the contract the rig
// pins. An assert would trap the CUDA device, be compiled out of the Windows
// build and not exist on Metal, so the outcome would differ by build; the
// record is the same on all three. The `DiagHandle` the bodies still take is
// for the checks that ARE invariants, the index bounds among them.
//
// THE ADJACENCY ARRAYS ARE GATED BY A RECORD SCALAR, NOT BY A NULL TEST. A
// scene either has a vertex-edge table or it does not, which is a property of
// the scene the driver knows before it dispatches, so it arrives as a flag and
// the body never asks whether a pointer is null. That keeps the branch a
// configuration the driver owns rather than a fact a body discovers, and it is
// what lets the same body compile for a target on which a buffer cannot be
// null at all.

// `distance.hpp` FIRST, and the order is load-bearing rather than tidy. A
// neutral kernel body includes no header of its own, so the type vocabulary
// (`Vec3f`, `Mat3x3f`, the property and parameter records) reaches it from
// whichever SHARED HEADER an includer pulls in first. Put a `.kernel.cpp` ahead of every shared header and
// the file compiles only for a translation unit that had already established
// the vocabulary, which the host build does and a bare `nvcc` on the rendering
// does not.
// THE TRAVERSAL, because the fused pass below IS its visitor. A kernel body
// brings no header of its own, so a rendering compiled ALONE, which is what
// `--features cuda-abi` hands nvcc, sees only what this file includes. The
// host build cannot show the omission: `entrypoints/entries.cpp` includes
// `data.hpp` first and every rendering it compiles inherits the vocabulary
// whatever its own order is.
#include "aabb_traversal.kernel.cpp"
#include "distance.hpp"
#include "pair_filter.kernel.cpp"
#include "friction_memory.kernel.cpp"

// The three barrier families `barrier_*` dispatches over, before the body
// that dispatches over them: it names them unqualified, so an includer supplies
// them, exactly as `strainlimiting/shell_strain.kernel.cpp` does.
#include "../barrier/cubic.hpp"
#include "../barrier/logarithm.hpp"
#include "../barrier/quadratic.hpp"

#include "../barrier/contact_barrier.kernel.cpp"
#include "../barrier/contact_stiffness.kernel.cpp"
// The SAND grain's contact-point slip and its share of the friction force. The
// bodies are inert for every pair that is not two grains, and this file names
// them, so it includes them.
#include "grain_pair.kernel.cpp"
#include "../energy/model/friction.kernel.cpp"
#include "analytic_contact.kernel.cpp"
#include "contact_assembly.kernel.cpp"
#include "contact_statistics.kernel.cpp"

// Two edges that meet at a vertex are adjacent rather than in contact: their
// closest points coincide at the shared vertex, so the separation is zero and
// no barrier is defined there.
[[seam::device_fn]] inline bool
edges_share_a_vertex(const Vec2u &a,
                         const Vec2u &b) {
    return a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1];
}

// `x[index] - x[anchor]`, summed against the proximity weights.
//
// THE SEPARATION IS A SUM OF DIFFERENCES, NEVER OF COORDINATES. The weights sum
// to zero, so the result is the separation between the two primitives and is
// invariant under translating the pair. Anchoring every term at `x[index[0]]`
// is what makes that invariance survive in fp32: no absolute coordinate enters
// the accumulation, so nothing large has to cancel at the end, and the result
// resolves to the float spacing at the separation rather than at the scene's
// own magnitude.
template <unsigned N>
[[seam::device_fn]] inline Vec3f
weighted_separation(const Vec3f *x,
                        const unsigned *index,
                        const SVecf<N> &weight) {
    Vec3f sum = Vec3f::Zero();
    const Vec3f anchor = x[index[0]];
    for (unsigned i = 0; i < N; ++i) {
        // THE ELEMENT IS COPIED INTO THREAD SPACE BEFORE IT IS DIFFERENCED. An
        // array reached through a `[[seam::device]]` base pointer yields a
        // DEVICE-space lvalue, and MSL applies `operator-` only to two
        // operands of one address space. The copy is what the generator emits
        // for a `[[seam::gather]]` parameter anyway, so it costs nothing, and
        // `x` stays a base pointer because `index` names its elements.
        const Vec3f xi = x[index[i]];
        sum += float(weight[i]) * (xi - anchor);
    }
    return sum;
}

// One contact's extended force and Hessian, spread over the N vertices its
// weights name and scaled by the contact multiplicity.
//
// The order of the four contributions is fixed, because `force` and `hessian`
// are fp32 running sums and reordering them is a different answer.
// Whether any vertex a pair names belongs to a body with a restitution. Such a
// pair is assembled with its start pose's own closest point as well as the
// iterate's (the visitors below), and pushes with the barrier's secant over the
// step (`embed_contact`).
template <unsigned N>
[[seam::device_fn]] inline bool pair_has_restitution(
    const VertexProp *vertex_prop, const unsigned *index) {
    for (unsigned i = 0; i < N; ++i) {
        if (vertex_prop[index[i]].restitution > 0.0f) {
            return true;
        }
    }
    return false;
}

template <unsigned N>
[[seam::device_fn]] inline bool embed_contact(
    const Vec3f *x0, const Vec3f *x,
    const VertexProp *vertex_prop,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value, unsigned row_count,
    unsigned barrier_id, float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    // The pair's key in the memory: its kind, `left`, and what `left` slides
    // against (`friction_memory.kernel.cpp` says which, per kind).
    unsigned friction_kind, unsigned memory_other,
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load, const float *friction_cone, float dt,
    const unsigned *index,
    const SVecf<N> &weight,
    // The weights of the pair's closest point at the START pose. A restitution
    // pair's secant sweeps from its true distance there, which is the distance
    // the previous step ended at, so no barrier energy is lost or made at the
    // step boundary when the closest point moves across the mesh. Every other
    // pair passes `weight` and never reads it.
    const SVecf<N> &start_weight, float ghat, float offset,
    float friction, unsigned multiplicity, bool include_friction, unsigned left,
    unsigned right,
    // THE SIDES' COSSERAT FRAMES and contact offsets, which the record keeps for
    // a framed pair's slip ("A SIDE WITH A FRAME SLIPS BY ITS SURFACE");
    // FRICTION_MEMORY_UNUSED where a side has no frame.
    unsigned frame_a, unsigned frame_b, float radius_a, float radius_b,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row, unsigned *dyn_column,
    float *dyn_block, unsigned dyn_capacity,
    // THE GRAIN PATH, inert for every pair that is not two SAND grains.
    // `spin_displacement` is `dt * (ra omega_a + rb omega_b) x n`, already
    // formed by the caller because only it knows which endpoints are grains;
    // `has_grain` is what turns the substitution on. The friction gradient and
    // its stiffness come back out because the torque is built from the force
    // that was actually deposited and the Schur block from the curvature that
    // was actually assembled.
    bool has_grain, const Vec3f &spin_displacement,
    Vec3f &out_friction_gradient,
    float &out_friction_stiffness,
    Vec3f &out_normal,
    // THE COLLAPSED-SEPARATION REPORT, written here and carried out by the
    // visitor into its query's slot. Same record the CCD sweep writes, so the
    // host reads both through one decoder; the assembly's kinds are 6 to 9
    // and its lengths are WORLD units where the sweep's are its rescaled ones.
    CcdOverlapRecord &out_overlap, DiagHandle diag) {
    SVecf<N> mass;
    SMatf<3 * N, 3 * N> local_hessian = SMatf<3 * N, 3 * N>::Zero();
    // A PAIR TOUCHING A BODY WITH A RESTITUTION forms its stiffness from the
    // mass that actually moves at each vertex, its body's for every side that
    // belongs to a body, and pushes
    // with the barrier's secant over the step (below). Every other pair is
    // exactly as before.
    bool restitution = false;
    for (unsigned i = 0; i < N; ++i) {
        restitution = restitution || vertex_prop[index[i]].restitution > 0.0f;
    }
    for (unsigned i = 0; i < N; ++i) {
        const VertexProp side = vertex_prop[index[i]];
        mass[i] = side.mass;
        if (restitution && side.body_vertex_count > 0u) {
            mass[i] *= static_cast<float>(side.body_vertex_count);
        }
        for (unsigned j = 0; j < N; ++j) {
            local_hessian.template block<3, 3>(3 * i, 3 * j) =
                fixed_csr_read(fixed_index, fixed_offset, fixed_value,
                                   row_count, index[i], index[j]);
        }
    }
    const Vec3f ex0 = weighted_separation<N>(x0, index, weight);
    const Vec3f ex = weighted_separation<N>(x, index, weight);
    const Vec3f separation = ex;
    // A PAIR THAT HAS ALREADY CLOSED TO THE CONTACT OFFSET, AT THE START POSE OR
    // AT THE ITERATE, IS REPORTED, NEVER ASSERTED. The barrier is singular there
    // and the pair carries no usable force: it contributes nothing and writes
    // the record the host reads, so the advance ends with a structured
    // OverlappingStart naming the pair, which is the contract
    // `rig_coincident_contact_pair` pins. An assert would trap the CUDA device,
    // be compiled out of the Windows build and not exist on Metal, so the
    // outcome would differ by build; a record is the same on all three. The
    // record is kind 6 and names the pair by its first and last VERTEX,
    // `index[0]` and `index[N - 1]`.
    //
    // THE TEST IS `!(d2 > offset^2)`, AND IT FIRES ON A PAIR EXACTLY TOUCHING. That boundary is load-bearing, not incidental: two
    // coincident sheets at the shell default offset of zero sit exactly on it,
    // and the frontend's proximity scan refuses any positive offset for such a
    // pair, so exact coincidence at offset zero is the only "inside" state a
    // scene can be built in, and `<` would make the contract unobservable. It
    // is also the same value the CCD sweep's entry check fires on in the same
    // step (`accd.hpp`, "d2 <= offset^2"), so a pair reported here would have
    // ended the step at the line search a moment later: a stricter test buys
    // nothing, which was measured on `metal_allow_intersection_fixture`, whose
    // crossing pairs have a true distance of zero and fail the sweep on
    // exactly the runs a `<` here let past. The skip below shares the test,
    // `separation` being the vector the normal is `normalized()` from.
    const float ex0_d2 = ex0.squaredNorm();
    const float ex_d2 = separation.squaredNorm();
    const float offset2 = offset * offset;
    if (!(ex0_d2 > offset2) || !(ex_d2 > offset2)) {
        out_overlap.flagged = 1u;
        out_overlap.kind = 6u;
        out_overlap.elem0 = index[0];
        out_overlap.elem1 = index[N - 1];
        out_overlap.d2 = fmath::min(ex0_d2, ex_d2);
        out_overlap.offset = offset;
        (void)left;
        (void)right;
        return false;
    }
    const Vec3f relative_step = ex - ex0;
    const Vec3f normal = separation.normalized();
    // A PAIR WHOSE SIDES HAVE A FRAME SLIPS BY ITS RELATIVE STEP LESS ITS TURN
    // (`friction_memory.kernel.cpp`, "A PAIR THAT TURNS AS ONE BODY DOES NOT
    // SLIP"): `rotation[k]` is the turn's part of the slip Jacobian, filled in
    // with the carried slip below and zero for a pair without a frame. A grain
    // pair has its own spin substitution and no frame.
    const unsigned frame =
        has_grain ? FRICTION_FRAME_NONE : friction_frame_of(friction_kind, N);
    Mat3x3f rotation[FRICTION_MEMORY_VERTICES];
    for (unsigned k = 0; k < FRICTION_MEMORY_VERTICES; ++k) {
        rotation[k] = Mat3x3f::Zero();
    }
    out_normal = normal;
    out_friction_gradient = Vec3f::Zero();
    out_friction_stiffness = 0.0f;
    const Barrier barrier = static_cast<Barrier>(barrier_id);
    const float stiffness = contact_stiffness<N>(local_hessian, weight, mass,
                                                     separation, offset, diag);
    Vec3f force =
        stiffness * barrier_edge_gradient(separation, ghat, offset, barrier);
    Mat3x3f hessian =
        stiffness * barrier_edge_hessian(separation, ghat, offset, barrier);
    // THE RESTITUTION PAIR'S PUSH: the barrier's secant over the step, along
    // the pair's normal. The cubic barrier pushes `2 (elastic + m / p^2)
    // (ghat - p)^2 / ghat` at gap `p`, twice the floor's shape, so its mean
    // over the swept gaps is the floor's closed form doubled. Its work over the
    // step is `s (n . de)` rather than the potential's drop `s (p1 - p0)`,
    // because the gap `|e| - offset` is not linear in the separation `e`; the
    // two differ by the step's turn of the normal, small over one step. A
    // `lambda de` term would make them equal exactly, but its derivative is not
    // in the Newton system and the iteration oscillates with it, so restitution
    // takes the small mismatch instead (approximate by design; see the docs).
    if (restitution && barrier == Barrier::Cubic) {
        float elastic;
        float inertial_mass;
        contact_stiffness_parts<N>(local_hessian, weight, mass, separation,
                                   elastic, inertial_mass);
        const float start =
            weighted_separation<N>(x0, index, start_weight).norm() - offset;
        const float end = fmath::sqrt(ex_d2) - offset;
        float curvature;
        const float mean = 2.0f * floor_secant_push(start, end, ghat,
                                                    inertial_mass, elastic,
                                                    curvature);
        curvature *= 2.0f;
        force = -mean * normal;
        hessian = curvature * normal * normal.transpose();
    }
    // A PAIR'S FRICTION IS APPLIED BY THE FROZEN PASS from the record the
    // step's first iteration writes (`friction_memory.kernel.cpp`, "THE RECORD
    // IS ALSO THE STEP'S FRICTION"), so this pass evaluates it only to record
    // it, and only then. A grain pair is the exception: its slip carries the
    // grains' spin, and it applies its own friction every iteration.
    Vec3f friction_gradient = Vec3f::Zero();
    Mat3x3f friction_hessian = Mat3x3f::Zero();
    if (include_friction && (has_grain || record_capacity > 0u)) {
        Vec3f tangent;
        Mat3x3f projection;
        float lambda;
        float friction_stiffness;
        float normal_force;
        // A VERTEX WITHOUT A DEGREE OF FREEDOM CARRIES WEIGHT ZERO IN THE
        // PREDICTION. An exact fix pin has its row eliminated and a massless
        // vertex belongs to a static solid; neither moves however hard it is
        // pushed, so neither takes part in the slip the anchor predicts. This
        // is a separate weight vector from the embed's, which still spreads the
        // force over every vertex the pair names.
        SVecf<N> free_weight;
        for (unsigned i = 0; i < N; ++i) {
            const bool owns_dof =
                vertex_prop[index[i]].fix_index == 0u && mass[i] > 0.0f;
            free_weight[i] = owns_dof ? weight[i] : 0.0f;
        }
        // EACH VERTEX'S SHARE, this pair's cone there over the cone of every
        // frictional pair at that vertex in the last iteration
        // (`friction_cone_fraction`). The cone is the normal force the barrier
        // just produced, the same `-normal . force` the friction law reads.
        const float pair_cone =
            friction * fmath::max(0.0f, -normal.dot(force));
        // AND EACH VERTEX'S LOAD, its residual plus the barrier forces of
        // every contact at it, formed once an iteration by
        // `friction_load_prepare` (`friction_memory.kernel.cpp`, "THE ANCHOR'S
        // RELEASE TEST IS PER VERTEX"). The pair's own deposit counts
        // `multiplicity` times, so its cone does too.
        SVecf<N> share;
        SVecf<3 * N> load;
        for (unsigned i = 0; i < N; ++i) {
            float sum, pairs;
            friction_cone_lagged(friction_cone, index[i], sum, pairs);
            share[i] = friction_cone_fraction(
                fmath::abs(weight[i]) * (float)multiplicity * pair_cone, sum,
                pairs);
            const unsigned row = 3u * index[i];
            for (unsigned d = 0; d < 3u; ++d) {
                load[3u * i + d] = friction_load[row + d];
            }
        }
        Vec3f drive = Vec3f::Zero();
        float drive_stiffness = 0.0f;
        if (!friction_slip_prediction<N>(free_weight, mass,
                                             local_hessian, load, share, normal,
                                             dt, drive, drive_stiffness)) {
            drive_stiffness = 0.0f;
        }
        // THE SLIP SINCE THE PAIR STUCK: what it carried out of the last
        // committed step, in this step's tangent plane, plus this step's own
        // (`friction_memory.kernel.cpp`).
        const Vec2u memory_key =
            friction_memory_key(friction_kind, left, memory_other);
        float slide;
        const Vec3f carried = friction_memory_tangential(
            friction_memory_lookup(memory_key, memory_word0, memory_word1,
                                   memory_slip, memory_count, slide),
            normal);
        // THE STEP'S OWN SLIP, its turn removed and the carried slip turned
        // with the pair (`friction_frame_jacobian`, the lever `d0 - carried`).
        Vec3f moved = relative_step;
        if (frame != FRICTION_FRAME_NONE) {
            unsigned frame_vertex[FRICTION_MEMORY_VERTICES];
            for (unsigned k = 0; k < FRICTION_MEMORY_VERTICES; ++k) {
                frame_vertex[k] = k < N ? index[k] : FRICTION_MEMORY_UNUSED;
            }
            friction_frame_jacobian(frame, x0, frame_vertex,
                                    ex0 - carried, rotation);
            for (unsigned k = 0; k < N; ++k) {
                const Vec3f xk = x[index[k]];
                const Vec3f x0k = x0[index[k]];
                moved += rotation[k] * (xk - x0k);
            }
        }
        // A GRAIN PAIR'S FRICTION SEES THE CONTACT-POINT SLIP, not the relative
        // center step: the two surfaces meet at a point that each grain's own spin
        // is already carrying, and `contact.cu:576` subtracts exactly that before
        // the friction term. The clamp inside keeps the pair from over-rolling and
        // letting friction propel them apart.
        const Vec3f slip =
            has_grain ? relative_step - grain_pair_clamp_spin(spin_displacement,
                                                                  relative_step,
                                                                  normal)
                      : moved;
        const Vec3f held_slip = slip + carried;
        friction_evaluate_anchored(force, held_slip, normal, friction, friction_eps,
                              drive, drive_stiffness, slide, friction_gradient,
                              friction_hessian, lambda, friction_stiffness,
                              tangent, projection, normal_force);
        if (friction * normal_force > 0.0f) {
            float memory_weight[N];
            for (unsigned i = 0; i < N; ++i) {
                memory_weight[i] = weight[i];
            }
            friction_memory_record_framed(memory_key, held_slip - moved, normal,
                                   normal_force, friction,
                                   (float)multiplicity, index, memory_weight, N,
                                   !has_grain, frame_a, frame_b, radius_a,
                                   radius_b, record_word0,
                                   record_word1, record_vertex, record_float,
                                   record_count, record_capacity);
        }
        if (has_grain) {
            force += friction_gradient;
            hessian += friction_hessian;
        }
        out_friction_gradient = friction_gradient;
        // THE SURROGATE'S STIFFNESS, NOT THE FORCE'S SECANT. The grain Schur
        // block pairs with the friction HESSIAN, so it must carry the curvature
        // that was assembled; `analytic_grain_schur` reads the Hessian itself
        // and is consistent for free.
        out_friction_stiffness = friction_stiffness;
    }
    SMatf<3, N> extended_force = SMatf<3, N>::Zero();
    SMatf<3 * N, 3 * N> extended_hessian = SMatf<3 * N, 3 * N>::Zero();
    extend_contact_force_hessian<N>(weight, force, hessian, extended_force,
                                        extended_hessian);
    // THE FRICTION'S TURN PART belongs to whoever applies the friction: a grain
    // pair here (which has no frame, so this never runs), every other pair in
    // the frozen pass (`friction_frozen_embed`), which carries `J_k^T g` and
    // `J_k^T H J_l` of `J_k = w_k I + R_k` itself.
    if (has_grain && frame != FRICTION_FRAME_NONE) {
        for (unsigned i = 0; i < N; ++i) {
            const Vec3f turn_force = rotation[i].transpose() * friction_gradient;
            for (unsigned d = 0; d < 3u; ++d) {
                extended_force.m[3 * i + d] += turn_force[d];
            }
        }
        for (unsigned i = 0; i < N; ++i) {
            for (unsigned j = 0; j < N; ++j) {
                const Mat3x3f block =
                    weight[i] * (friction_hessian * rotation[j]) +
                    weight[j] * (rotation[i].transpose() * friction_hessian) +
                    rotation[i].transpose() * friction_hessian * rotation[j];
                extended_hessian.template block<3, 3>(3 * i, 3 * j) += block;
            }
        }
    }
    // The multiplicity scale. A matrix times a scalar is that scalar applied
    // to each of its stored floats, and an `SMat`'s whole storage is one flat
    // `float[R * C]`, so the elementwise form is the same expression on the
    // same bytes.
    //
    // IT IS SPELLED HERE RATHER THAN TAKEN FROM `vec_add_scaled`, because the
    // source is a THREAD-space local while that body names a
    // `[[seam::device]]` source, and MSL has no conversion between the two.
    // The accumulate-into-zero shape is the one the shared body has, kept
    // rather than reduced to a plain store: the destination opens at zero and
    // a second contributor to the same element would need it.
    const float count = (float)multiplicity;
    // THE EMBED HAPPENS HERE, IN THIS THREAD: the force and the Hessian are
    // deposited out of the same registers that evaluated them. Nothing is
    // stored between evaluating a pair and depositing it, so this pair's 12
    // floats of force and 144 of Hessian never reach a buffer and never cross
    // the seam.
    //
    // THE READ AND THE WRITE NAME TWO DIFFERENT ALLOCATIONS. This body READS
    // the fixed matrix through `fixed_value` to build the elasticity-inclusive
    // stiffness above; it WRITES through `out_fixed_value`. Folding the two
    // into one would let a pair's own deposit change the stiffness a pair
    // evaluated later in the same pass reads.
    for (unsigned i = 0; i < N; ++i) {
        for (unsigned d = 0; d < 3; ++d) {
            const float term = count * extended_force.m[3 * i + d];
            if (term != 0.0f) {
                compute::atomic_add(out_vertex_force + 3 * index[i] + d, term);
            }
        }
    }
    // Only the upper triangle is offered: the matrix stores one of each pair
    // and reaches the other through its transpose index. A block the fixed
    // pattern has no slot for belongs to the dynamic matrix, and losing that
    // routing loses a Hessian coupling.
    for (unsigned ii = 0; ii < N; ++ii) {
        for (unsigned jj = 0; jj < N; ++jj) {
            const unsigned row = index[ii];
            const unsigned column = index[jj];
            if (row > column) {
                continue;
            }
            Mat3x3f block;
            for (unsigned c = 0; c < 3; ++c) {
                for (unsigned r = 0; r < 3; ++r) {
                    block.m[3 * c + r] =
                        count *
                        extended_hessian.m[(3 * N) * (3 * jj + c) + 3 * ii + r];
                }
            }
            if (fixed_csr_atomic_push(fixed_index, fixed_offset,
                                      out_fixed_value, row_count, row, column,
                                      block)) {
                continue;
            }
            const unsigned slot = compute::atomic_add(dyn_claim, 1u);
            if (slot >= dyn_capacity) {
                continue;
            }
            dyn_row[slot] = row;
            dyn_column[slot] = column;
            for (unsigned e = 0; e < 9; ++e) {
                dyn_block[9 * slot + e] = block.m[e];
            }
        }
    }
    return true;
}

// A vertex against a triangle. `pair` is (vertex, face).
//
// Every visitor writes `active` and `arity` for a REJECTED pair too, so a
// reader never has to guess a stride, and `arity` is the pair kind's own
// constant rather than a count of anything discovered here.
[[seam::device_fn]] inline bool contact_point_face_at(
    const Vec3f *x0, const Vec3f *x,
    const Vec3u *face,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const FaceProp *face_prop,
    const VertexParam *vertex_param,
    const FaceParam *face_param,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value, unsigned row_count,
    unsigned friction_mode, unsigned barrier_id, float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    const float *friction_load, const float *friction_cone, float dt,
    unsigned first_index, unsigned second_index,
    unsigned *out_slot,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row, unsigned *dyn_column,
    float *dyn_block, unsigned dyn_capacity,
    // THE PER-OBJECT STATISTICS CHANNEL. Its two index arrays are its OWN and
    // are NOT `VertexProp::object_index`: a DIFFERENT index space, so handing
    // one of them the other's ids reads an entry that looks valid and charges
    // the contact to an unrelated object. `contact_statistics.kernel.cpp`
    // checks every subscript against the size passed beside it for that
    // reason. Absent configuration leaves the counter
    // zero-length, `statistics_enabled` reads false, and every recorder call
    // below is a predictable early return rather than a branch on a null.
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    CcdOverlapRecord &out_overlap, DiagHandle diag) {
    for (unsigned i = 0; i < 4u; ++i) {
        out_slot[i] = 0u;
    }
    const unsigned vertex_index = first_index;
    const unsigned face_index = second_index;
    const Vec3u f = face[face_index];
    // Thread-space copies, which the MSL rendering needs before it can bind
    // them to the side constructors' references.
    const VertexProp vprop = vertex_prop[vertex_index];
    const VertexProp fanchor = vertex_prop[f[0]];
    const FaceProp fprop = face_prop[face_index];
    if (!contact_pair_admitted(pair_side_of_vertex(vprop, vertex_index),
                               pair_side_of_face(fanchor, fprop, f),
                               start_link_index, start_link_offset,
                               has_start_link)) {
        return false;
    }
    if (f[0] == vertex_index || f[1] == vertex_index || f[2] == vertex_index) {
        return false;
    }
    const Vec3f p = x[vertex_index];
    const Vec3f t0 = x[f[0]];
    const Vec3f t1 = x[f[1]];
    const Vec3f t2 = x[f[2]];
    Vec3f c =
        proximity::point_triangle_distance_coeff<float, float>(p, t0, t1,
                                                                   t2);
    // A RESTITUTION PAIR also takes its closest point at the start pose
    // (`embed_contact`'s `start_weight`), and is kept while it leaves the
    // band, so a projection that has slid off the triangle at the iterate
    // falls back to the start pose's.
    const unsigned pair_index[4] = {vertex_index, f[0], f[1], f[2]};
    const bool restitution = pair_has_restitution<4>(vertex_prop, pair_index);
    Vec3f c0 = c;
    if (restitution) {
        // Thread-space copies, for the reason `weighted_separation` states.
        const Vec3f p_start = x0[vertex_index];
        const Vec3f t0_start = x0[f[0]];
        const Vec3f t1_start = x0[f[1]];
        const Vec3f t2_start = x0[f[2]];
        c0 = proximity::point_triangle_distance_coeff<float, float>(
            p_start, t0_start, t1_start, t2_start);
    }
    if (!(c.maxCoeff() < 1.0f && c.minCoeff() > 0.0f)) {
        if (!(restitution && c0.maxCoeff() < 1.0f && c0.minCoeff() > 0.0f)) {
            return false;
        }
        c = c0;
    }
    const Vec3f e = c[0] * (p - t0) +
                    c[1] * (p - t1) +
                    c[2] * (p - t2);
    SVecf<4> start_weight;
    start_weight[0] = 1.0f;
    start_weight[1] = -c0[0];
    start_weight[2] = -c0[1];
    start_weight[3] = -c0[2];
    const VertexParam vparam =
        vertex_param[vertex_prop[vertex_index].param_index];
    const FaceParam fparam = face_param[face_prop[face_index].param_index];
    const float offset = vparam.offset + fparam.offset;
    const float ghat = 0.5f * (vparam.ghat + fparam.ghat);
    const float friction = combine_friction_values(
        vparam.friction, fparam.friction, friction_mode);
    const float reach = ghat + offset;
    if (!(e.squaredNorm() < reach * reach)) {
        if (!(restitution &&
              weighted_separation<4>(x0, pair_index, start_weight).squaredNorm() <
                  reach * reach)) {
            return false;
        }
    }
    unsigned index[4];
    index[0] = vertex_index;
    index[1] = f[0];
    index[2] = f[1];
    index[3] = f[2];
    SVecf<4> weight;
    weight[0] = 1.0f;
    weight[1] = -c[0];
    weight[2] = -c[1];
    weight[3] = -c[2];
    for (unsigned i = 0; i < 4; ++i) {
        out_slot[i] = index[i];
    }
    // The grain path's out-parameters need lvalues even where it is off. A
    // pair that is not two grains leaves all four untouched.
    const Vec3f no_spin = Vec3f::Zero();
    Vec3f unused_friction;
    float unused_lambda;
    Vec3f unused_normal;
    const bool accepted = embed_contact<4>(
                    x0, x, vertex_prop, fixed_index, fixed_offset, fixed_value,
                    row_count, barrier_id, friction_eps,
                    memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity,
                    // A vertex slides across a surface's faces and edges alike, so the
                    // memory names the surface's object and side, not the face.
                    friction_memory_surface_kind(
                        ((t1 - t0)).cross((t2 - t0)),
                        (p - t0)),
                    vertex_prop[index[1]].object_index,
                    friction_load, friction_cone, dt, index,
                    weight, start_weight, ghat,
                    offset, friction, 1u, true, vertex_index, face_index,
                    FRICTION_MEMORY_UNUSED, FRICTION_MEMORY_UNUSED, 0.0f, 0.0f,
                    out_vertex_force, out_fixed_value, dyn_claim, dyn_row,
                    dyn_column, dyn_block, dyn_capacity,
                    // INERT GRAIN ARGUMENTS: this pair is not two grains, so
                    // the slip substitution is off and the friction outputs are
                    // discarded. Only `contact_point_point` sets them live.
                    false, no_spin, unused_friction,
                    unused_lambda, unused_normal, out_overlap, diag)
                    ;
    // THE CONTACT IS COUNTED AT THE ACCEPTED EXIT, not at every candidate: the
    // embed returns false on a pair the proximity test rejects, and such a pair
    // is charged to nobody.
    if (accepted) {
        statistics_record_dynamic_contact(
            statistics_contact_count, statistics_contact_count_size,
            statistics_object_index, statistics_object_index_size, index[0],
            index[1], diag);
    }
    return accepted;
}

// A vertex against an edge. `pair` is (vertex, edge).
//
// THE MULTIPLICITY. A vertex sitting over an edge also sits over the faces that
// edge belongs to, and the same contact would otherwise be counted once per
// incident face. The edge carries the contact exactly where the face does not,
// counted by the faces whose own point-triangle region does NOT contain the
// vertex; a face that touches the vertex disables friction, because the face's
// own contact already carries it.
[[seam::device_fn]] inline bool contact_point_edge_at(
    const Vec3f *x0, const Vec3f *x,
    const Vec3u *face, const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const VertexParam *vertex_param,
    const EdgeParam *edge_param,
    // Per mesh edge, the Cosserat frame slot riding on it, or
    // FRICTION_MEMORY_UNUSED (`driver/cosserat.rs`, `edge_slot`).
    const unsigned *edge_slot,
    const unsigned *edge_face_index,
    const unsigned *edge_face_offset, unsigned has_edge_face,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value, unsigned row_count,
    unsigned friction_mode, unsigned barrier_id, float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    const float *friction_load, const float *friction_cone, float dt,
    unsigned first_index, unsigned second_index,
    unsigned *out_slot,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row, unsigned *dyn_column,
    float *dyn_block, unsigned dyn_capacity,
    // THE PER-OBJECT STATISTICS CHANNEL. Its two index arrays are its OWN and
    // are NOT `VertexProp::object_index`: a DIFFERENT index space, so handing
    // one of them the other's ids reads an entry that looks valid and charges
    // the contact to an unrelated object. `contact_statistics.kernel.cpp`
    // checks every subscript against the size passed beside it for that
    // reason. Absent configuration leaves the counter
    // zero-length, `statistics_enabled` reads false, and every recorder call
    // below is a predictable early return rather than a branch on a null.
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    CcdOverlapRecord &out_overlap, DiagHandle diag) {
    for (unsigned i = 0; i < 4u; ++i) {
        out_slot[i] = 0u;
    }
    const unsigned vertex_index = first_index;
    const unsigned edge_index = second_index;
    const Vec2u f = edge[edge_index];
    const VertexProp vprop = vertex_prop[vertex_index];
    const VertexProp eanchor = vertex_prop[f[0]];
    const EdgeProp eprop = edge_prop[edge_index];
    if (!contact_pair_admitted(pair_side_of_vertex(vprop, vertex_index),
                               pair_side_of_edge(eanchor, eprop, f),
                               start_link_index, start_link_offset,
                               has_start_link)) {
        return false;
    }
    if (f[0] == vertex_index || f[1] == vertex_index) {
        return false;
    }
    const Vec3f p = x[vertex_index];
    const Vec3f t0 = x[f[0]];
    const Vec3f t1 = x[f[1]];
    Vec2f c =
        proximity::point_edge_distance_coeff<float, float>(p, t0, t1);
    // A RESTITUTION PAIR also takes its start pose's closest point, as the
    // point-face visitor's does.
    const unsigned pair_index[3] = {vertex_index, f[0], f[1]};
    const bool restitution = pair_has_restitution<3>(vertex_prop, pair_index);
    Vec2f c0 = c;
    if (restitution) {
        const Vec3f p_start = x0[vertex_index];
        const Vec3f t0_start = x0[f[0]];
        const Vec3f t1_start = x0[f[1]];
        c0 = proximity::point_edge_distance_coeff<float, float>(
            p_start, t0_start, t1_start);
    }
    if (!(c.maxCoeff() < 1.0f && c.minCoeff() > 0.0f)) {
        if (!(restitution && c0.maxCoeff() < 1.0f && c0.minCoeff() > 0.0f)) {
            return false;
        }
        c = c0;
    }
    const Vec3f e =
        c[0] * (p - t0) + c[1] * (p - t1);
    SVecf<3> start_weight;
    start_weight[0] = 1.0f;
    start_weight[1] = -c0[0];
    start_weight[2] = -c0[1];
    const VertexParam vparam =
        vertex_param[vertex_prop[vertex_index].param_index];
    const EdgeParam eparam = edge_param[edge_prop[edge_index].param_index];
    const float offset = vparam.offset + eparam.offset;
    const float ghat = 0.5f * (vparam.ghat + eparam.ghat);
    const float friction = combine_friction_values(
        vparam.friction, eparam.friction, friction_mode);
    const float reach = ghat + offset;
    if (!(e.squaredNorm() < reach * reach)) {
        if (!(restitution &&
              weighted_separation<3>(x0, pair_index, start_weight).squaredNorm() <
                  reach * reach)) {
            return false;
        }
    }
    unsigned multiplicity = 0u;
    bool include_friction = true;
    if (has_edge_face != 0u &&
        edge_face_offset[edge_index + 1] > edge_face_offset[edge_index]) {
        for (unsigned j = edge_face_offset[edge_index];
             j < edge_face_offset[edge_index + 1]; ++j) {
            const Vec3u g = face[edge_face_index[j]];
            if (g[0] == vertex_index || g[1] == vertex_index ||
                g[2] == vertex_index) {
                ++multiplicity;
                include_friction = false;
                continue;
            }
            const Vec3f g0 = x[g[0]];
            const Vec3f g1 = x[g[1]];
            const Vec3f g2 = x[g[2]];
            const Vec3f gc =
                proximity::point_triangle_distance_coeff<float, float>(
                    p, g0, g1, g2);
            if (gc.maxCoeff() < 1.0f && gc.minCoeff() > 0.0f) {
                continue;
            }
            ++multiplicity;
        }
    } else {
        multiplicity = 1u;
    }
    if (multiplicity == 0u) {
        return false;
    }
    // THE SIDE, from a face the edge bounds, so the key agrees with the one
    // the vertex had on that face; an edge bounding no face (a rod) has one.
    unsigned surface_kind = FRICTION_KIND_POINT_SURFACE;
    if (has_edge_face != 0u &&
        edge_face_offset[edge_index + 1] > edge_face_offset[edge_index]) {
        const Vec3u g = face[edge_face_index[edge_face_offset[edge_index]]];
        const Vec3f g0 = x[g[0]];
        const Vec3f g1 = x[g[1]];
        const Vec3f g2 = x[g[2]];
        surface_kind = friction_memory_surface_kind(
            ((g1 - g0)).cross((g2 - g0)),
            (p - g0));
    }
    unsigned index[4];
    index[0] = vertex_index;
    index[1] = f[0];
    index[2] = f[1];
    index[3] = f[1];
    SVecf<3> weight;
    weight[0] = 1.0f;
    weight[1] = -c[0];
    weight[2] = -c[1];
    for (unsigned i = 0; i < 4; ++i) {
        out_slot[i] = index[i];
    }
    // The grain path's out-parameters need lvalues even where it is off. A
    // pair that is not two grains leaves all four untouched.
    const Vec3f no_spin = Vec3f::Zero();
    Vec3f unused_friction;
    float unused_lambda;
    Vec3f unused_normal;
    const bool accepted = embed_contact<3>(
                    x0, x, vertex_prop, fixed_index, fixed_offset, fixed_value,
                    row_count, barrier_id, friction_eps,
                    memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity,
                    surface_kind, vertex_prop[index[1]].object_index,
                    friction_load, friction_cone, dt, index,
                    weight, start_weight, ghat,
                    offset, friction, multiplicity, include_friction,
                    vertex_index, edge_index,
                    // The edge side reads its edge's Cosserat frame, as an
                    // edge-edge pair's sides do, or a yarn rolling past a
                    // vertex of the other reads its roll as slip. A vertex has
                    // no frame of its own.
                    FRICTION_MEMORY_UNUSED, edge_slot[edge_index], 0.0f, eparam.offset,
                    out_vertex_force, out_fixed_value, dyn_claim, dyn_row,
                    dyn_column, dyn_block, dyn_capacity,
                    // INERT GRAIN ARGUMENTS: see the point-face site.
                    false, no_spin, unused_friction,
                    unused_lambda, unused_normal, out_overlap, diag)
                    ;
    // THE CONTACT IS COUNTED AT THE ACCEPTED EXIT, not at every candidate: the
    // embed returns false on a pair the proximity test rejects, and such a pair
    // is charged to nobody.
    if (accepted) {
        statistics_record_dynamic_contact(
            statistics_contact_count, statistics_contact_count_size,
            statistics_object_index, statistics_object_index_size, index[0],
            index[1], diag);
    }
    return accepted;
}

// A vertex against a vertex. `pair` is (query vertex, found vertex), and only
// the strictly-lower found index is taken, so each unordered pair is offered
// once.
//
// THE MULTIPLICITY, as for point-edge: the pair carries the contact only where
// the incident edges and faces of the other vertex do not, and an incident
// element that touches this vertex disables friction because that element's own
// contact already carries it. A vertex with no incident edge at all is a free
// grain, which carries it alone.
[[seam::device_fn]] inline bool contact_point_point_at(
    const Vec3f *x0, const Vec3f *x,
    const Vec3u *face, const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const VertexParam *vertex_param,
    const unsigned *vertex_edge_index,
    const unsigned *vertex_edge_offset,
    unsigned has_vertex_edge,
    const unsigned *vertex_face_index,
    const unsigned *vertex_face_offset,
    unsigned has_vertex_face,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value, unsigned row_count,
    unsigned friction_mode, unsigned barrier_id, float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    // `dt` IS NOT REPEATED HERE. The grain block below already carries it, and
    // the friction anchor divides the pair's mass by the same substep.
    const float *friction_load, const float *friction_cone,
    unsigned first_index, unsigned second_index,
    // THE SAND GRAIN INPUTS. A non-zero inverse inertia is what makes a vertex
    // a grain, and `dt` turns its angular velocity into the surface
    // displacement the friction term sees.
    const float *grain_inv_inertia,
    const Vec3f *grain_omega, float dt,
    unsigned *out_slot,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row, unsigned *dyn_column,
    float *dyn_block, unsigned dyn_capacity,
    // PER PAIR SLOT, two endpoints each, which a scatter folds into the
    // per-vertex arrays the integrate reads. Written for every pair so the
    // scatter reads this iteration's values; a pair with no grain leaves zeros.
    float *out_grain_torque,
    float *out_grain_stiffness,
    float *out_grain_normal,
    // THE PER-OBJECT STATISTICS CHANNEL. Its two index arrays are its OWN and
    // are NOT `VertexProp::object_index`: a DIFFERENT index space, so handing
    // one of them the other's ids reads an entry that looks valid and charges
    // the contact to an unrelated object. `contact_statistics.kernel.cpp`
    // checks every subscript against the size passed beside it for that
    // reason. Absent configuration leaves the counter
    // zero-length, `statistics_enabled` reads false, and every recorder call
    // below is a predictable early return rather than a branch on a null.
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    CcdOverlapRecord &out_overlap, DiagHandle diag) {
    for (unsigned i = 0; i < 4u; ++i) {
        out_slot[i] = 0u;
    }
    const unsigned vertex_index = first_index;
    const unsigned other = second_index;
    if (!(other < vertex_index)) {
        return false;
    }
    const VertexProp vprop_a = vertex_prop[vertex_index];
    const VertexProp vprop_b = vertex_prop[other];
    if (!contact_pair_admitted(pair_side_of_vertex(vprop_a, vertex_index),
                               pair_side_of_vertex(vprop_b, other),
                               start_link_index, start_link_offset,
                               has_start_link)) {
        return false;
    }
    const Vec3f p = x[vertex_index];
    const Vec3f q = x[other];
    const Vec3f e = p - q;
    const VertexParam vparam_a =
        vertex_param[vertex_prop[vertex_index].param_index];
    const VertexParam vparam_b = vertex_param[vertex_prop[other].param_index];
    const float offset = vparam_a.offset + vparam_b.offset;
    const float ghat = 0.5f * (vparam_a.ghat + vparam_b.ghat);
    const float friction = combine_friction_values(
        vparam_a.friction, vparam_b.friction, friction_mode);
    const float reach = ghat + offset;
    // A point pair's weights do not depend on the pose, so its start weights
    // are its weights.
    const unsigned pair_index[2] = {vertex_index, other};
    SVecf<2> start_weight;
    start_weight[0] = 1.0f;
    start_weight[1] = -1.0f;
    if (!(e.squaredNorm() < reach * reach)) {
        if (!(pair_has_restitution<2>(vertex_prop, pair_index) &&
              weighted_separation<2>(x0, pair_index, start_weight).squaredNorm() <
                  reach * reach)) {
            return false;
        }
    }
    unsigned multiplicity = 0u;
    bool include_friction = true;
    const bool has_edges =
        has_vertex_edge != 0u &&
        vertex_edge_offset[other + 1] > vertex_edge_offset[other];
    if (has_edges) {
        for (unsigned j = vertex_edge_offset[other];
             j < vertex_edge_offset[other + 1]; ++j) {
            const Vec2u g = edge[vertex_edge_index[j]];
            if (g[0] == vertex_index || g[1] == vertex_index) {
                ++multiplicity;
                include_friction = false;
                continue;
            }
            const Vec3f g0 = x[g[0]];
            const Vec3f g1 = x[g[1]];
            const Vec2f gc =
                proximity::point_edge_distance_coeff<float, float>(
                    p, g0, g1);
            if (gc.maxCoeff() < 1.0f && gc.minCoeff() > 0.0f) {
                continue;
            }
            ++multiplicity;
        }
        if (has_vertex_face != 0u &&
            vertex_face_offset[other + 1] > vertex_face_offset[other]) {
            for (unsigned j = vertex_face_offset[other];
                 j < vertex_face_offset[other + 1]; ++j) {
                const Vec3u g = face[vertex_face_index[j]];
                if (g[0] == vertex_index || g[1] == vertex_index ||
                    g[2] == vertex_index) {
                    ++multiplicity;
                    include_friction = false;
                    continue;
                }
                const Vec3f g0 = x[g[0]];
                const Vec3f g1 = x[g[1]];
                const Vec3f g2 = x[g[2]];
                const Vec3f gc =
                    proximity::point_triangle_distance_coeff<float, float>(
                        p, g0, g1, g2);
                if (gc.maxCoeff() < 1.0f && gc.minCoeff() > 0.0f) {
                    continue;
                }
                ++multiplicity;
            }
        }
    } else {
        multiplicity = 1u;
    }
    if (multiplicity == 0u) {
        return false;
    }
    unsigned index[4];
    index[0] = vertex_index;
    index[1] = other;
    index[2] = other;
    index[3] = other;
    SVecf<2> weight;
    weight[0] = 1.0f;
    weight[1] = -1.0f;
    // THE ONLY PAIR TYPE A SAND GRAIN TAKES PART IN, because a grain is a
    // point. The slip substitution is gated on TWO things: at least one
    // endpoint being a grain, and the friction being included. A pass that
    // counted pairs before computing them would owe a third gate on being past
    // that counting pass; this narrow phase walks once and has none.
    const bool grain_left = grain_inv_inertia[vertex_index] > 0.0f;
    const bool grain_right = grain_inv_inertia[other] > 0.0f;
    const bool has_grain = (grain_left || grain_right) && include_friction;
    // THE MATERIAL TABLE IS INDEXED BY `param_index`, NEVER BY A VERTEX INDEX.
    // `vertex_param` is DEDUPLICATED across objects that share a material, so
    // it is shorter than the vertex array by however much sharing the scene
    // has, and subscripting it by a vertex id reads past its end on any scene
    // with more vertices than distinct materials. The two records were already
    // resolved through `param_index` above, so the radius is read off those.
    const float radius_left = vparam_a.offset;
    const float radius_right = vparam_b.offset;
    Vec3f spin_displacement = Vec3f::Zero();
    if (has_grain) {
        // The normal is formed the way the pair function forms it, from the
        // SAME difference of the same two positions, so the two cannot
        // disagree about which way the contact points.
        // COPIED INTO THREAD SPACE BEFORE THEY ARE DIFFERENCED. Under MSL
        // `x[i]` is a `const device` lvalue and there is no subtraction across
        // address spaces; the same applies to each grain's own omega below.
        const Vec3f left_position = x[vertex_index];
        const Vec3f right_position = x[other];
        const Vec3f pair_normal =
            (left_position - right_position).normalized();
        Vec3f spin = Vec3f::Zero();
        if (grain_left) {
            const Vec3f omega_left = grain_omega[vertex_index];
            spin += radius_left * omega_left.cross(pair_normal);
        }
        if (grain_right) {
            const Vec3f omega_right = grain_omega[other];
            spin += radius_right * omega_right.cross(pair_normal);
        }
        spin_displacement = dt * spin;
    }
    Vec3f grain_friction = Vec3f::Zero();
    // THE SURROGATE'S STIFFNESS, which is what the angular Schur block pairs
    // with: the block is built from the friction HESSIAN, so it carries the
    // curvature that was assembled rather than the force's secant.
    float grain_stiffness_pair = 0.0f;
    Vec3f grain_normal = Vec3f::Zero();
    for (unsigned i = 0; i < 4; ++i) {
        out_slot[i] = index[i];
    }
    const bool accepted = embed_contact<2>(
                    x0, x, vertex_prop, fixed_index, fixed_offset, fixed_value,
                    row_count, barrier_id, friction_eps,
                    memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity,
                    // A grain touches several grains of one object at once, so
                    // the memory names the other vertex.
                    FRICTION_KIND_POINT_POINT, other,
                    friction_load, friction_cone, dt, index,
                    weight, start_weight, ghat,
                    offset, friction, multiplicity, include_friction,
                    vertex_index, other,
                    FRICTION_MEMORY_UNUSED, FRICTION_MEMORY_UNUSED, 0.0f, 0.0f,
                    out_vertex_force, out_fixed_value,
                    dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity,
                    has_grain, spin_displacement,
                    grain_friction, grain_stiffness_pair, grain_normal, out_overlap, diag)
                    ;
    // THE CONTACT IS COUNTED AT THE ACCEPTED EXIT, not at every candidate: the
    // embed returns false on a pair the proximity test rejects, and such a pair
    // is charged to nobody.
    if (accepted) {
        statistics_record_dynamic_contact(
            statistics_contact_count, statistics_contact_count_size,
            statistics_object_index, statistics_object_index_size, index[0],
            index[1], diag);
    }

    // EACH GRAIN ENDPOINT'S SHARE OF THE FRICTION FORCE, turned back into the
    // torque, the angular stiffness and the contact normal the post-solve
    // integrate consumes. The multiplicity is the count the embed actually
    // deposited with, so the torque tracks the force that was applied rather
    // than the force of one nominal pair.
    //
    // THE SIGN THAT LOOKS WRONG AND IS NOT: both endpoints take `r (n x g)`
    // with the SAME normal and the SAME gradient, and `flip_normal` distinguishes
    // them, for the reason `grain_pair.kernel.cpp` states above the body.
    Vec3f torque_left = Vec3f::Zero();
    Vec3f torque_right = Vec3f::Zero();
    Vec3f normal_left = Vec3f::Zero();
    Vec3f normal_right = Vec3f::Zero();
    float stiffness_left = 0.0f;
    float stiffness_right = 0.0f;
    if (has_grain && accepted) {
        if (grain_left) {
            grain_pair_contribution(radius_left, false, grain_normal,
                                        grain_friction, grain_stiffness_pair,
                                        float(multiplicity), torque_left,
                                        stiffness_left, normal_left);
        }
        if (grain_right) {
            grain_pair_contribution(radius_right, true, grain_normal,
                                        grain_friction, grain_stiffness_pair,
                                        float(multiplicity), torque_right,
                                        stiffness_right, normal_right);
        }
    }
    for (unsigned c = 0; c < 3; ++c) {
        out_grain_torque[c] = torque_left[c];
        out_grain_torque[3 + c] = torque_right[c];
        out_grain_normal[c] = normal_left[c];
        out_grain_normal[3 + c] = normal_right[c];
    }
    out_grain_stiffness[0] = stiffness_left;
    out_grain_stiffness[1] = stiffness_right;
    return accepted;
}

// An edge against an edge, in TWO HALVES: which pairs are in reach and at what
// closest points (`contact_edge_edge_geometry`), and what an accepted pair
// deposits (`contact_edge_edge_write`). `pair` is (query edge, found edge), and
// only the strictly-greater found index is taken.
//
// THE GEOMETRY HALF READS ONLY INPUTS AND WRITES ONLY ITS TWO OUT-PARAMETERS,
// so it may run ahead of the deposits, on another thread, and its answer be
// handed to the writer later: `contact_edge_edge_collect` and
// `contact_edge_edge_replay` below do exactly that on a backend whose deposits
// run in one serial order. Everything the writer needs beyond the two weight
// vectors is a table lookup it repeats itself, so the cache stays small and the
// writer computes every float from the same expressions in the same order
// whichever path reached it.
[[seam::device_fn]] inline bool contact_edge_edge_geometry(
    const Vec3f *x0, const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    unsigned edge_index, unsigned other,
    SVecf<4> &out_weight, SVecf<4> &out_start_weight) {
    if (!(edge_index < other)) {
        return false;
    }
    const Vec2u e0 = edge[edge_index];
    const Vec2u e1 = edge[other];
    if (edges_share_a_vertex(e0, e1)) {
        return false;
    }
    const VertexProp anchor_a = vertex_prop[e0[0]];
    const VertexProp anchor_b = vertex_prop[e1[0]];
    const EdgeProp eprop_a = edge_prop[edge_index];
    const EdgeProp eprop_b = edge_prop[other];
    if (!contact_pair_admitted(pair_side_of_edge(anchor_a, eprop_a, e0),
                               pair_side_of_edge(anchor_b, eprop_b, e1),
                               start_link_index, start_link_offset,
                               has_start_link)) {
        return false;
    }
    const Vec3f p0 = x[e0[0]];
    const Vec3f p1 = x[e0[1]];
    const Vec3f q0 = x[e1[0]];
    const Vec3f q1 = x[e1[1]];
    Vec4f c =
        proximity::edge_edge_distance_coeff<float, float>(p0, p1, q0, q1);
    // A RESTITUTION PAIR also takes its start pose's closest points, as the
    // point-face visitor's does.
    const unsigned pair_index[4] = {e0[0], e0[1], e1[0], e1[1]};
    const bool restitution = pair_has_restitution<4>(vertex_prop, pair_index);
    Vec4f c0 = c;
    if (restitution) {
        const Vec3f p0_start = x0[e0[0]];
        const Vec3f p1_start = x0[e0[1]];
        const Vec3f q0_start = x0[e1[0]];
        const Vec3f q1_start = x0[e1[1]];
        c0 = proximity::edge_edge_distance_coeff<float, float>(
            p0_start, p1_start, q0_start, q1_start);
    }
    if (!(c.maxCoeff() < 1.0f && c.minCoeff() > 0.0f)) {
        if (!(restitution && c0.maxCoeff() < 1.0f && c0.minCoeff() > 0.0f)) {
            return false;
        }
        c = c0;
    }
    SVecf<4> start_weight;
    start_weight[0] = c0[0];
    start_weight[1] = c0[1];
    start_weight[2] = -c0[2];
    start_weight[3] = -c0[3];
    const Vec3f y0 = float(c[0]) * p0 + float(c[1]) * p1;
    const Vec3f y1 = float(c[2]) * q0 + float(c[3]) * q1;
    const Vec3f e = y0 - y1;
    const EdgeParam eparam_a = edge_param[edge_prop[edge_index].param_index];
    const EdgeParam eparam_b = edge_param[edge_prop[other].param_index];
    const float offset = eparam_a.offset + eparam_b.offset;
    const float ghat = 0.5f * (eparam_a.ghat + eparam_b.ghat);
    const float reach = ghat + offset;
    if (!(e.squaredNorm() < reach * reach)) {
        if (!(restitution &&
              weighted_separation<4>(x0, pair_index, start_weight).squaredNorm() <
                  reach * reach)) {
            return false;
        }
    }
    SVecf<4> weight;
    weight[0] = c[0];
    weight[1] = c[1];
    weight[2] = -c[2];
    weight[3] = -c[3];
    out_weight = weight;
    out_start_weight = start_weight;
    return true;
}

// The deposit half: a pair `contact_edge_edge_geometry` accepted, with the
// weights it returned.
[[seam::device_fn]] inline bool contact_edge_edge_write(
    const Vec3f *x0, const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    // Per mesh edge, the Cosserat frame slot riding on it, or
    // FRICTION_MEMORY_UNUSED (`driver/cosserat.rs`, `edge_slot`).
    const unsigned *edge_slot,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value, unsigned row_count,
    unsigned friction_mode, unsigned barrier_id, float friction_eps,
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    const float *friction_load, const float *friction_cone, float dt,
    unsigned edge_index, unsigned other,
    const SVecf<4> &weight, const SVecf<4> &start_weight,
    unsigned *out_slot,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row, unsigned *dyn_column,
    float *dyn_block, unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    CcdOverlapRecord &out_overlap, DiagHandle diag) {
    const Vec2u e0 = edge[edge_index];
    const Vec2u e1 = edge[other];
    const EdgeParam eparam_a = edge_param[edge_prop[edge_index].param_index];
    const EdgeParam eparam_b = edge_param[edge_prop[other].param_index];
    const float offset = eparam_a.offset + eparam_b.offset;
    const float ghat = 0.5f * (eparam_a.ghat + eparam_b.ghat);
    const float friction = combine_friction_values(
        eparam_a.friction, eparam_b.friction, friction_mode);
    unsigned index[4];
    index[0] = e0[0];
    index[1] = e0[1];
    index[2] = e1[0];
    index[3] = e1[1];
    for (unsigned i = 0; i < 4; ++i) {
        out_slot[i] = index[i];
    }
    // The grain path's out-parameters need lvalues even where it is off. A
    // pair that is not two grains leaves all four untouched.
    const Vec3f no_spin = Vec3f::Zero();
    Vec3f unused_friction;
    float unused_lambda;
    Vec3f unused_normal;
    const bool accepted = embed_contact<4>(
                    x0, x, vertex_prop, fixed_index, fixed_offset, fixed_value,
                    row_count, barrier_id, friction_eps,
                    memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity,
                    // An edge slides along the other yarn's segments, so the
                    // memory names the other edge's object.
                    FRICTION_KIND_EDGE_EDGE, vertex_prop[index[2]].object_index,
                    friction_load, friction_cone, dt, index,
                    weight, start_weight, ghat,
                    offset, friction, 1u, true, edge_index, other,
                    // Each side's Cosserat frame, if its edge carries one.
                    edge_slot[edge_index], edge_slot[other], eparam_a.offset,
                    eparam_b.offset,
                    out_vertex_force, out_fixed_value, dyn_claim, dyn_row,
                    dyn_column, dyn_block, dyn_capacity,
                    // INERT GRAIN ARGUMENTS: this pair is not two grains, so
                    // the slip substitution is off and the friction outputs are
                    // discarded. Only `contact_point_point` sets them live.
                    false, no_spin, unused_friction,
                    unused_lambda, unused_normal, out_overlap, diag)
                    ;
    // THE CONTACT IS COUNTED AT THE ACCEPTED EXIT, not at every candidate: the
    // embed returns false on a pair the proximity test rejects, and such a pair
    // is charged to nobody.
    if (accepted) {
        statistics_record_dynamic_contact(
            statistics_contact_count, statistics_contact_count_size,
            statistics_object_index, statistics_object_index_size, index[0],
            index[2], diag);
    }
    return accepted;
}

// Both halves in one call, which is what the fused traversal runs.
[[seam::device_fn]] inline bool contact_edge_edge_at(
    const Vec3f *x0, const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    // Per mesh edge, the Cosserat frame slot riding on it, or
    // FRICTION_MEMORY_UNUSED (`driver/cosserat.rs`, `edge_slot`).
    const unsigned *edge_slot,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value, unsigned row_count,
    unsigned friction_mode, unsigned barrier_id, float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    const float *friction_load, const float *friction_cone, float dt,
    unsigned first_index, unsigned second_index,
    unsigned *out_slot,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row, unsigned *dyn_column,
    float *dyn_block, unsigned dyn_capacity,
    // THE PER-OBJECT STATISTICS CHANNEL. Its two index arrays are its OWN and
    // are NOT `VertexProp::object_index`: a DIFFERENT index space, so handing
    // one of them the other's ids reads an entry that looks valid and charges
    // the contact to an unrelated object. `contact_statistics.kernel.cpp`
    // checks every subscript against the size passed beside it for that
    // reason. Absent configuration leaves the counter
    // zero-length, `statistics_enabled` reads false, and every recorder call
    // below is a predictable early return rather than a branch on a null.
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    CcdOverlapRecord &out_overlap, DiagHandle diag) {
    for (unsigned i = 0; i < 4u; ++i) {
        out_slot[i] = 0u;
    }
    const unsigned edge_index = first_index;
    const unsigned other = second_index;
    SVecf<4> weight;
    SVecf<4> start_weight;
    if (!contact_edge_edge_geometry(x0, x, edge, vertex_prop, start_link_index,
                                    start_link_offset, has_start_link,
                                    edge_prop, edge_param, edge_index, other,
                                    weight, start_weight)) {
        return false;
    }
    return contact_edge_edge_write(
        x0, x, edge, vertex_prop, edge_prop, edge_param, edge_slot,
        fixed_index, fixed_offset, fixed_value, row_count, friction_mode,
        barrier_id, friction_eps, memory_word0, memory_word1, memory_slip,
        memory_count, record_word0, record_word1, record_vertex, record_float,
        record_count, record_capacity, friction_load, friction_cone, dt,
        edge_index, other, weight, start_weight, out_slot, out_vertex_force,
        out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block,
        dyn_capacity, statistics_contact_count, statistics_contact_count_size,
        statistics_object_index, statistics_object_index_size, out_overlap,
        diag);
}

// The four entry points, one per pair kind.
//
// EVERY BUFFER IS A BASE POINTER. A visitor addresses `pair` at `2 * k` and
// `out_index` at `4 * k`, stages no force or Hessian at `144 * k`, and reaches
// the mesh, property and parameter arrays at indices the pair NAMES, so none of
// them is an element gather. What the record still
// carries per dispatch is the scene's own scalars: the CSR row count, the two
// `ParamSet` selectors and the friction floor, and the adjacency flags.
//
// THE `ParamSet` IS NOT IN THE RECORD, its three read fields are. A record
// holds 4-byte scalars, so passing the selectors directly costs three fields
// against one buffer and removes the record's dependency on that struct's
// layout entirely; nothing here needs the rest of it.
// The PAIR form, which is what the entry point dispatches: it reads this
// pair's two indices and hands them to the body above, so a caller that
// already HAS the two indices, such as a traversal visitor, reaches the
// same physics without a pair array existing at all.
//
// A NAME OF ITS OWN, because `check-shared-wiring.py` keys a neutral body
// on its name and cannot tell two rows apart. C++ would take both under
// one name by resolving on arity, and the gate would refuse it.
// ---------------------------------------------------------------------------
// The narrow phase AS THE TRAVERSAL'S VISITOR: the struct below is handed to
// `aabb_query`, so a hit is embedded where it is found and no pair list exists
// at any point.
// ---------------------------------------------------------------------------

struct ContactPointFaceEmbed {
    const Vec3f *x0;
    const Vec3f *x;
    const Vec3u *face;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const FaceProp *face_prop;
    const VertexParam *vertex_param;
    const FaceParam *face_param;
    const unsigned *fixed_index;
    const unsigned *fixed_offset;
    const float *fixed_value;
    unsigned row_count;
    unsigned friction_mode;
    unsigned barrier_id;
    float friction_eps;
    const unsigned *memory_word0;
    const unsigned *memory_word1;
    const float *memory_slip;
    unsigned memory_count;
    unsigned *record_word0;
    unsigned *record_word1;
    unsigned *record_vertex;
    float *record_float;
    compute::atomic_uint_t *record_count;
    unsigned record_capacity;
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load;
    const float *friction_cone;
    float dt;
    compute::atomic_float_t *out_vertex_force;
    compute::atomic_float_t *out_fixed_value;
    compute::atomic_uint_t *dyn_claim;
    unsigned *dyn_row;
    unsigned *dyn_column;
    float *dyn_block;
    unsigned dyn_capacity;
    compute::atomic_uint_t *statistics_contact_count;
    unsigned statistics_contact_count_size;
    const unsigned *statistics_object_index;
    unsigned statistics_object_index_size;
    // The per-query collapsed-separation slot, first writer wins per slot
    // and a slot belongs to exactly one thread, as the CCD sweep's does.
    CcdOverlapRecord *out_overlap;
    unsigned query_index;
    DiagHandle diag;
    unsigned count;

    // BOTH METHODS CARRY THE EXECUTION SPACE, for the reason `AabbPairCollect`
    // states: a member with no annotation is a HOST function to nvcc, and only
    // `--features cuda-abi` catches it.
    [[seam::device_fn]] bool test(const AABB &box,
                                  const AABB &q) const {
        return aabb_overlap(box, q);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        unsigned slot[4];
        CcdOverlapRecord overlap;
        overlap.flagged = 0u;
        overlap.kind = 0u;
        overlap.elem0 = 0u;
        overlap.elem1 = 0u;
        overlap.d2 = 0.0f;
        overlap.offset = 0.0f;
        if (contact_point_face_at(x0, x, face, vertex_prop, start_link_index, start_link_offset, has_start_link, face_prop, vertex_param, face_param, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, query_index, primitive, slot, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, overlap, diag)) {
            ++count;
        }
        if (overlap.flagged != 0u && out_overlap[query_index].flagged == 0u) {
            out_overlap[query_index] = overlap;
        }
        return true;
    }
};

// ONE THREAD PER QUERY VERTEX, traversing the face tree and embedding every hit
// where it finds it. NO PAIR ARRAY EXISTS IN THIS PATH: walking the tree into
// per-query slots, downloading them, compacting them on the host and uploading
// the compacted list back per chunk would move the whole query set across the
// bus twice per chunk, and none of it is needed to embed a hit at the point it
// is found.
//
// THE COUNT IS AN ATOMIC because there is no per-pair slot to sum over, and the
// assembly tally is all anything does with it.
[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_face_traverse(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec3u *face,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const FaceProp *face_prop,
    const VertexParam *vertex_param,
    const FaceParam *face_param,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load, const float *friction_cone, float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const AABB box = query[element];
    if (!box.active) {
        return;
    }
    ContactPointFaceEmbed embed{x0, x, face, vertex_prop, start_link_index, start_link_offset, has_start_link, face_prop, vertex_param, face_param, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, out_overlap, element, diag, 0u};
    aabb_query(node, node_count, tree_aabb, root, embed, box, diag);
    if (embed.count > 0u) {
        compute::atomic_add(assembled, embed.count);
    }
}

// The PAIR form, which is what the entry point dispatches: it reads this
// pair's two indices and hands them to the body above, so a caller that
// already HAS the two indices, such as a traversal visitor, reaches the
// same physics without a pair array existing at all.
//
// A NAME OF ITS OWN, because `check-shared-wiring.py` keys a neutral body
// on its name and cannot tell two rows apart. C++ would take both under
// one name by resolving on arity, and the gate would refuse it.
// The same fusion as point-face, for this kind. See `ContactPointFaceEmbed`.
struct ContactPointEdgeEmbed {
    const Vec3f *x0;
    const Vec3f *x;
    const Vec3u *face;
    const Vec2u *edge;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const EdgeProp *edge_prop;
    const VertexParam *vertex_param;
    const EdgeParam *edge_param;
    const unsigned *edge_slot;
    const unsigned *edge_face_index;
    const unsigned *edge_face_offset;
    unsigned has_edge_face;
    const unsigned *fixed_index;
    const unsigned *fixed_offset;
    const float *fixed_value;
    unsigned row_count;
    unsigned friction_mode;
    unsigned barrier_id;
    float friction_eps;
    const unsigned *memory_word0;
    const unsigned *memory_word1;
    const float *memory_slip;
    unsigned memory_count;
    unsigned *record_word0;
    unsigned *record_word1;
    unsigned *record_vertex;
    float *record_float;
    compute::atomic_uint_t *record_count;
    unsigned record_capacity;
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load;
    const float *friction_cone;
    float dt;
    compute::atomic_float_t *out_vertex_force;
    compute::atomic_float_t *out_fixed_value;
    compute::atomic_uint_t *dyn_claim;
    unsigned *dyn_row;
    unsigned *dyn_column;
    float *dyn_block;
    unsigned dyn_capacity;
    compute::atomic_uint_t *statistics_contact_count;
    unsigned statistics_contact_count_size;
    const unsigned *statistics_object_index;
    unsigned statistics_object_index_size;
    // The per-query collapsed-separation slot, first writer wins per slot
    // and a slot belongs to exactly one thread, as the CCD sweep's does.
    CcdOverlapRecord *out_overlap;
    unsigned query_index;
    DiagHandle diag;
    unsigned count;

    [[seam::device_fn]] bool test(const AABB &box,
                                  const AABB &q) const {
        return aabb_overlap(box, q);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        unsigned slot[4];
        CcdOverlapRecord overlap;
        overlap.flagged = 0u;
        overlap.kind = 0u;
        overlap.elem0 = 0u;
        overlap.elem1 = 0u;
        overlap.d2 = 0.0f;
        overlap.offset = 0.0f;
        if (contact_point_edge_at(x0, x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop, vertex_param, edge_param, edge_slot, edge_face_index, edge_face_offset, has_edge_face, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, query_index, primitive, slot, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, overlap, diag)) {
            ++count;
        }
        if (overlap.flagged != 0u && out_overlap[query_index].flagged == 0u) {
            out_overlap[query_index] = overlap;
        }
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_edge_traverse(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec3u *face,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const VertexParam *vertex_param,
    const EdgeParam *edge_param,
    // Per mesh edge, the Cosserat frame slot riding on it, or
    // FRICTION_MEMORY_UNUSED (`driver/cosserat.rs`, `edge_slot`).
    const unsigned *edge_slot,
    const unsigned *edge_face_index,
    const unsigned *edge_face_offset,
    unsigned has_edge_face,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load, const float *friction_cone, float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const AABB box = query[element];
    if (!box.active) {
        return;
    }
    ContactPointEdgeEmbed embed{x0, x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop, vertex_param, edge_param, edge_slot, edge_face_index, edge_face_offset, has_edge_face, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, out_overlap, element, diag, 0u};
    aabb_query(node, node_count, tree_aabb, root, embed, box, diag);
    if (embed.count > 0u) {
        compute::atomic_add(assembled, embed.count);
    }
}

// The PAIR form, which is what the entry point dispatches: it reads this
// pair's two indices and hands them to the body above, so a caller that
// already HAS the two indices, such as a traversal visitor, reaches the
// same physics without a pair array existing at all.
//
// A NAME OF ITS OWN, because `check-shared-wiring.py` keys a neutral body
// on its name and cannot tell two rows apart. C++ would take both under
// one name by resolving on arity, and the gate would refuse it.
// The same fusion as the other three, plus the SAND grain triple. See
// `ContactPointFaceEmbed`.
//
// THE GRAIN ARRAYS ARE PER-VERTEX AND ATOMIC: this visitor accumulates the
// three straight into the per-vertex arrays rather than writing per-pair slots
// a host pass then folds. Such a fold is what would need a pair list to exist.
struct ContactPointPointEmbed {
    const Vec3f *x0;
    const Vec3f *x;
    const Vec3u *face;
    const Vec2u *edge;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const VertexParam *vertex_param;
    const unsigned *vertex_edge_index;
    const unsigned *vertex_edge_offset;
    unsigned has_vertex_edge;
    const unsigned *vertex_face_index;
    const unsigned *vertex_face_offset;
    unsigned has_vertex_face;
    const unsigned *fixed_index;
    const unsigned *fixed_offset;
    const float *fixed_value;
    unsigned row_count;
    unsigned friction_mode;
    unsigned barrier_id;
    float friction_eps;
    const unsigned *memory_word0;
    const unsigned *memory_word1;
    const float *memory_slip;
    unsigned memory_count;
    unsigned *record_word0;
    unsigned *record_word1;
    unsigned *record_vertex;
    float *record_float;
    compute::atomic_uint_t *record_count;
    unsigned record_capacity;
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load;
    const float *friction_cone;
    float dt;
    const float *grain_inv_inertia;
    const Vec3f *grain_omega;
    compute::atomic_float_t *out_vertex_force;
    compute::atomic_float_t *out_fixed_value;
    compute::atomic_uint_t *dyn_claim;
    unsigned *dyn_row;
    unsigned *dyn_column;
    float *dyn_block;
    unsigned dyn_capacity;
    compute::atomic_uint_t *statistics_contact_count;
    unsigned statistics_contact_count_size;
    const unsigned *statistics_object_index;
    unsigned statistics_object_index_size;
    compute::atomic_float_t *grain_torque_vertex;
    compute::atomic_float_t *grain_stiffness_vertex;
    compute::atomic_float_t *grain_normal_vertex;
    unsigned grains_present;
    // The per-query collapsed-separation slot, first writer wins per slot
    // and a slot belongs to exactly one thread, as the CCD sweep's does.
    CcdOverlapRecord *out_overlap;
    unsigned query_index;
    DiagHandle diag;
    unsigned count;

    [[seam::device_fn]] bool test(const AABB &box,
                                  const AABB &q) const {
        return aabb_overlap(box, q);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        unsigned slot[4];
        float torque[6];
        float stiffness[2];
        float normal[6];
        CcdOverlapRecord overlap;
        overlap.flagged = 0u;
        overlap.kind = 0u;
        overlap.elem0 = 0u;
        overlap.elem1 = 0u;
        overlap.d2 = 0.0f;
        overlap.offset = 0.0f;
        if (!contact_point_point_at(x0, x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, vertex_param, vertex_edge_index, vertex_edge_offset, has_vertex_edge, vertex_face_index, vertex_face_offset, has_vertex_face, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, query_index, primitive, grain_inv_inertia, grain_omega, dt, slot, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, torque, stiffness, normal, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, overlap, diag)) {
            if (overlap.flagged != 0u && out_overlap[query_index].flagged == 0u) {
            out_overlap[query_index] = overlap;
        }
        return true;
        }
        ++count;
        if (grains_present == 0u) {
            return true;
        }
        // THE TWO ENDPOINTS, charged to their own vertices. The host fold this
        // replaces walked `index[4k + endpoint]` for endpoint 0 and 1, which is
        // point-point's arity, and added into the same three arrays.
        for (unsigned e = 0; e < 2u; ++e) {
            // `vert`, not `vertex`: MSL reserves that as a shader-stage
            // qualifier and the generator refuses it in a neutral body.
            const unsigned vert = slot[e];
            for (unsigned c = 0; c < 3u; ++c) {
                compute::atomic_add(grain_torque_vertex + 3u * vert + c,
                                    torque[3u * e + c]);
                compute::atomic_add(grain_normal_vertex + 3u * vert + c,
                                    normal[3u * e + c]);
            }
            compute::atomic_add(grain_stiffness_vertex + vert, stiffness[e]);
        }
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_point_traverse(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec3u *face,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const VertexParam *vertex_param,
    const unsigned *vertex_edge_index,
    const unsigned *vertex_edge_offset,
    unsigned has_vertex_edge,
    const unsigned *vertex_face_index,
    const unsigned *vertex_face_offset,
    unsigned has_vertex_face,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load, const float *friction_cone,
    const float *grain_inv_inertia,
    const Vec3f *grain_omega,
    float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    compute::atomic_float_t *grain_torque_vertex,
    compute::atomic_float_t *grain_stiffness_vertex,
    compute::atomic_float_t *grain_normal_vertex,
    unsigned grains_present,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const AABB box = query[element];
    if (!box.active) {
        return;
    }
    ContactPointPointEmbed embed{x0, x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, vertex_param, vertex_edge_index, vertex_edge_offset, has_vertex_edge, vertex_face_index, vertex_face_offset, has_vertex_face, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, grain_inv_inertia, grain_omega, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, grain_torque_vertex,
                                 grain_stiffness_vertex, grain_normal_vertex,
                                 grains_present, out_overlap, element, diag, 0u};
    aabb_query(node, node_count, tree_aabb, root, embed, box, diag);
    if (embed.count > 0u) {
        compute::atomic_add(assembled, embed.count);
    }
}

// The PAIR form, which is what the entry point dispatches: it reads this
// pair's two indices and hands them to the body above, so a caller that
// already HAS the two indices, such as a traversal visitor, reaches the
// same physics without a pair array existing at all.
//
// A NAME OF ITS OWN, because `check-shared-wiring.py` keys a neutral body
// on its name and cannot tell two rows apart. C++ would take both under
// one name by resolving on arity, and the gate would refuse it.
// The same fusion as point-face, for this kind. See `ContactPointFaceEmbed`.
struct ContactEdgeEdgeEmbed {
    const Vec3f *x0;
    const Vec3f *x;
    const Vec2u *edge;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const EdgeProp *edge_prop;
    const EdgeParam *edge_param;
    const unsigned *edge_slot;
    const unsigned *fixed_index;
    const unsigned *fixed_offset;
    const float *fixed_value;
    unsigned row_count;
    unsigned friction_mode;
    unsigned barrier_id;
    float friction_eps;
    const unsigned *memory_word0;
    const unsigned *memory_word1;
    const float *memory_slip;
    unsigned memory_count;
    unsigned *record_word0;
    unsigned *record_word1;
    unsigned *record_vertex;
    float *record_float;
    compute::atomic_uint_t *record_count;
    unsigned record_capacity;
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load;
    const float *friction_cone;
    float dt;
    compute::atomic_float_t *out_vertex_force;
    compute::atomic_float_t *out_fixed_value;
    compute::atomic_uint_t *dyn_claim;
    unsigned *dyn_row;
    unsigned *dyn_column;
    float *dyn_block;
    unsigned dyn_capacity;
    compute::atomic_uint_t *statistics_contact_count;
    unsigned statistics_contact_count_size;
    const unsigned *statistics_object_index;
    unsigned statistics_object_index_size;
    // The per-query collapsed-separation slot, first writer wins per slot
    // and a slot belongs to exactly one thread, as the CCD sweep's does.
    CcdOverlapRecord *out_overlap;
    unsigned query_index;
    DiagHandle diag;
    unsigned count;

    [[seam::device_fn]] bool test(const AABB &box,
                                  const AABB &q) const {
        return aabb_overlap(box, q);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        unsigned slot[4];
        CcdOverlapRecord overlap;
        overlap.flagged = 0u;
        overlap.kind = 0u;
        overlap.elem0 = 0u;
        overlap.elem1 = 0u;
        overlap.d2 = 0.0f;
        overlap.offset = 0.0f;
        if (contact_edge_edge_at(x0, x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop, edge_param, edge_slot, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, query_index, primitive, slot, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, overlap, diag)) {
            ++count;
        }
        if (overlap.flagged != 0u && out_overlap[query_index].flagged == 0u) {
            out_overlap[query_index] = overlap;
        }
        return true;
    }

    // A pair `contact_edge_edge_geometry` already accepted, deposited exactly
    // as the call above deposits it. A pair the geometry rejects reaches
    // neither the writer nor the overlap slot in the call above, so a replay
    // that never sees it changes nothing.
    [[seam::device_fn]] void replay(unsigned primitive,
                                    const SVecf<4> &weight,
                                    const SVecf<4> &start_weight) {
        unsigned slot[4];
        CcdOverlapRecord overlap;
        overlap.flagged = 0u;
        overlap.kind = 0u;
        overlap.elem0 = 0u;
        overlap.elem1 = 0u;
        overlap.d2 = 0.0f;
        overlap.offset = 0.0f;
        if (contact_edge_edge_write(x0, x, edge, vertex_prop, edge_prop, edge_param, edge_slot, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, query_index, primitive, weight, start_weight, slot, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, overlap, diag)) {
            ++count;
        }
        if (overlap.flagged != 0u && out_overlap[query_index].flagged == 0u) {
            out_overlap[query_index] = overlap;
        }
    }
};

// THE EDGE-EDGE PAIR CACHE's collecting visitor: the geometry half only, for
// every primitive the walk reaches, in the walk's order. A query owns
// `capacity` slots starting at `base` and writes no other query's.
//
// COUNTS PAST CAPACITY ON PURPOSE, as `AabbPairCollect` does: a count above
// capacity is the replay's signal to walk the tree itself for that query.
struct ContactEdgeEdgeCollect {
    const Vec3f *x0;
    const Vec3f *x;
    const Vec2u *edge;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const EdgeProp *edge_prop;
    const EdgeParam *edge_param;
    unsigned *cache_other;
    float *cache_weight;
    unsigned base;
    unsigned capacity;
    unsigned query_index;
    unsigned count;

    [[seam::device_fn]] bool test(const AABB &box,
                                  const AABB &q) const {
        return aabb_overlap(box, q);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        SVecf<4> weight;
        SVecf<4> start_weight;
        if (!contact_edge_edge_geometry(x0, x, edge, vertex_prop,
                                        start_link_index, start_link_offset,
                                        has_start_link, edge_prop, edge_param,
                                        query_index, primitive, weight,
                                        start_weight)) {
            return true;
        }
        if (count < capacity) {
            const unsigned at = base + count;
            cache_other[at] = primitive;
            for (unsigned i = 0u; i < 4u; ++i) {
                cache_weight[8u * at + i] = weight[i];
                cache_weight[8u * at + 4u + i] = start_weight[i];
            }
        }
        ++count;
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_edge_edge_traverse(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    const unsigned *edge_slot,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE FRICTION'S MEMORY (`friction_memory.kernel.cpp`): the last committed
    // step's pairs, sorted by key, and this iteration's record of every pair.
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    // THE LOAD THE FRICTION ANCHOR IS READ OFF, each vertex's residual before
    // any contact plus its lagged non-friction contact load, formed once an
    // iteration (`friction_load_prepare`), and the substep it is divided by.
    const float *friction_load, const float *friction_cone, float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const AABB box = query[element];
    if (!box.active) {
        return;
    }
    ContactEdgeEdgeEmbed embed{x0, x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop, edge_param, edge_slot, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, out_overlap, element, diag, 0u};
    aabb_query(node, node_count, tree_aabb, root, embed, box, diag);
    if (embed.count > 0u) {
        compute::atomic_add(assembled, embed.count);
    }
}

// THE EDGE-EDGE PAIR CACHE, first pass: every query of the range
// `[query_base, query_base + count)` walks the tree and records the pairs the
// geometry half accepts, and nothing else. It reads only inputs the deposits
// never write and writes only its own query's slots, so its elements are
// independent and it runs on every core.
//
// WHY IT EXISTS. The fused traversal above deposits through shared slots, so a
// backend that orders those deposits runs the queries that deposit one after
// another, and each of those repeats its whole walk and geometry inside that
// serial order. This pass moves the walk and the geometry out of it, and
// `contact_edge_edge_replay` hands the result to the same writer in the same
// order, so the deposits, and every float they carry, are the fused pass's.
[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_edge_edge_collect(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query, unsigned query_base,
    unsigned *cache_count, unsigned *cache_other, float *cache_weight,
    unsigned cache_capacity,
    DiagHandle diag,
    unsigned element) {
    const unsigned query_index = query_base + element;
    const AABB box = query[query_index];
    if (!box.active) {
        cache_count[element] = 0u;
        return;
    }
    ContactEdgeEdgeCollect collect{x0, x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop, edge_param, cache_other, cache_weight, element * cache_capacity, cache_capacity, query_index, 0u};
    aabb_query(node, node_count, tree_aabb, root, collect, box, diag);
    cache_count[element] = collect.count;
}

// THE EDGE-EDGE PAIR CACHE, second pass: the fused traversal's deposits, read
// from the first pass's record instead of found by walking. A query that found
// more pairs than its slots hold walks the tree exactly as the fused pass does.
[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_edge_edge_replay(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    const unsigned *edge_slot,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    const unsigned *memory_word0, const unsigned *memory_word1,
    const float *memory_slip, unsigned memory_count,
    unsigned *record_word0, unsigned *record_word1, unsigned *record_vertex, float *record_float,
    compute::atomic_uint_t *record_count, unsigned record_capacity,
    const float *friction_load, const float *friction_cone, float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query, unsigned query_base,
    const unsigned *cache_count, const unsigned *cache_other,
    const float *cache_weight, unsigned cache_capacity,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const unsigned query_index = query_base + element;
    const AABB box = query[query_index];
    if (!box.active) {
        return;
    }
    ContactEdgeEdgeEmbed embed{x0, x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop, edge_param, edge_slot, fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id, friction_eps, memory_word0, memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex, record_float, record_count, record_capacity, friction_load, friction_cone, dt, out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count, statistics_contact_count_size, statistics_object_index, statistics_object_index_size, out_overlap, query_index, diag, 0u};
    const unsigned found = cache_count[element];
    if (found <= cache_capacity) {
        const unsigned base = element * cache_capacity;
        for (unsigned k = 0u; k < found; ++k) {
            const unsigned at = base + k;
            SVecf<4> weight;
            SVecf<4> start_weight;
            for (unsigned i = 0u; i < 4u; ++i) {
                weight[i] = cache_weight[8u * at + i];
                start_weight[i] = cache_weight[8u * at + 4u + i];
            }
            embed.replay(cache_other[at], weight, start_weight);
        }
    } else {
        aabb_query(node, node_count, tree_aabb, root, embed, box, diag);
    }
    if (embed.count > 0u) {
        compute::atomic_add(assembled, embed.count);
    }
}

// THE STEP'S FRICTION, applied from its frozen record (`friction_memory.kernel.cpp`,
// "THE RECORD IS ALSO THE STEP'S FRICTION"), one thread per entry the step's
// first Newton iteration wrote. Each entry carries its pair's vertices and
// closest-point weights, its normal, its normal force and coefficient at the
// step's start pose x0, and the slip it carried out of the last committed step.
// The slip at the iterate x is that carried slip plus the pair's relative
// motion since x0 less its turn, the same rule the commit evaluates, and the
// friction law (`friction_evaluate`) turns it into a tangential force and its
// majorizer block, spread over the vertices through the slip's Jacobian. Nothing here reads
// the iterate's contacts, so every iteration of a step assembles the same
// friction potential. An entry whose pass applies its own friction (a grain
// pair, `held` zero) is skipped. The count is read on the device, so the
// dispatch covers the record's capacity.
[[seam::entry(entry)]]
[[seam::device_fn]] inline void friction_frozen_embed(
    const Vec3f *x0, const Vec3f *x, const unsigned *record_word0,
    const unsigned *record_vertex, const float *record_float,
    const unsigned *record_count, unsigned record_capacity, float friction_eps,
    const unsigned *fixed_index, const unsigned *fixed_offset,
    unsigned row_count,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_diagonal,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim, unsigned *dyn_row,
    unsigned *dyn_column, float *dyn_block, unsigned dyn_capacity,
    const float *quat, const float *quat_start,
    compute::atomic_float_t *frame_gradient,
    compute::atomic_float_t *frame_self_block, float *frozen_stiffness,
    unsigned entry) {
    if (entry >= record_count[0] || entry >= record_capacity) {
        return;
    }
    // The matrix-free frame coupling (`friction_frame_apply`) reads this
    // entry's tangential stiffness; zero is no coupling.
    frozen_stiffness[entry] = 0.0f;
    const float *in = record_float + FRICTION_MEMORY_FLOATS * entry;
    const float normal_force = in[10];
    const float friction = in[11];
    const float multiplicity = in[12];
    const bool held = in[13] != 0.0f;
    if (!held || !(friction * normal_force > 0.0f)) {
        return;
    }
    unsigned v[FRICTION_MEMORY_VERTICES];
    float w[FRICTION_MEMORY_VERTICES];
    for (unsigned k = 0; k < FRICTION_MEMORY_VERTICES; ++k) {
        v[k] = record_vertex[FRICTION_RECORD_WORDS * entry + k];
        w[k] = in[6u + k];
    }
    const Vec3f normal(in[3], in[4], in[5]);
    const unsigned slot[2] = {record_vertex[FRICTION_RECORD_WORDS * entry + 4u],
                              record_vertex[FRICTION_RECORD_WORDS * entry + 5u]};
    const float radius[2] = {in[14], in[15]};
    // THE SLIP IS THE RECORD'S RULE, the one the commit evaluates
    // (`friction_entry_step`): for a pair without a frame its relative step
    // less its turn read from the primitives at x0 ("A PAIR THAT TURNS AS ONE
    // BODY DOES NOT SLIP"), for a framed pair its surfaces' relative step ("A
    // SIDE WITH A FRAME SLIPS BY ITS SURFACE"). Linear in the step, with the
    // same Jacobian at every iteration of the step.
    const unsigned frame = friction_frame_of(
        record_word0[entry] >> FRICTION_KIND_SHIFT, friction_record_arity(v));
    const Vec3f carried(in[0], in[1], in[2]);
    Mat3x3f jacobian[FRICTION_MEMORY_VERTICES];
    Mat3x3f frame_jacobian[2];
    const Vec3f moved =
        friction_entry_step(frame, x0, x, v, w, slot, radius, normal, carried,
                            quat, quat_start, jacobian, frame_jacobian);
    const Vec3f slip = carried + moved;
    Vec3f gradient;
    Mat3x3f hessian;
    float lambda;
    float stiffness;
    Vec3f tangent;
    Mat3x3f projection;
    float contact;
    // No anchor: within a step the surrogate is tight at the current slip,
    // the lagged choice, whose Hessian is consistent with the frozen force.
    friction_evaluate(-normal_force * normal, slip, normal, friction,
                      friction_eps, Vec3f::Zero(), 0.0f, gradient, hessian,
                      lambda, stiffness, tangent, projection, contact);
    // THE FORCE REACHES EACH VERTEX THROUGH THE SLIP'S JACOBIAN, `J_k^T g`. A
    // vertex the weights skip can still carry the turn's part (an edge's far
    // end), so the test is on the whole Jacobian, not on the weight.
    for (unsigned k = 0; k < FRICTION_MEMORY_VERTICES; ++k) {
        if (v[k] == FRICTION_MEMORY_UNUSED) {
            continue;
        }
        const Vec3f force = jacobian[k].transpose() * gradient;
        for (unsigned d = 0; d < 3u; ++d) {
            const float term = multiplicity * force[d];
            if (term != 0.0f) {
                compute::atomic_add(out_vertex_force + 3u * v[k] + d, term);
            }
        }
    }
    // A FRAME'S SHARE: the torque `G_s^T g` on its gradient row, and its own
    // block `G_s^T H G_s` on its diagonal, which the augmented operator and its
    // Schwarz preconditioner both read. The couplings of a frame to the other
    // side and to the vertices are applied matrix free (`friction_frame_apply`)
    // from the stiffness kept here, the Hessian being `stiffness * P`.
    if (slot[0] != FRICTION_MEMORY_UNUSED || slot[1] != FRICTION_MEMORY_UNUSED) {
        frozen_stiffness[entry] = multiplicity * stiffness;
    }
    for (unsigned s = 0; s < 2u; ++s) {
        if (slot[s] == FRICTION_MEMORY_UNUSED) {
            continue;
        }
        const Vec3f torque = frame_jacobian[s].transpose() * gradient;
        const Mat3x3f block =
            frame_jacobian[s].transpose() * hessian * frame_jacobian[s];
        for (unsigned d = 0; d < 3u; ++d) {
            compute::atomic_add(frame_gradient + 3u * slot[s] + d,
                                multiplicity * torque[d]);
        }
        for (unsigned e = 0; e < 9u; ++e) {
            compute::atomic_add(frame_self_block + 9u * slot[s] + e,
                                multiplicity * block.m[e]);
        }
    }
    // A VERTEX'S OWN BLOCK GOES TO THE OPERATOR'S BLOCK DIAGONAL, where the
    // analytic colliders deposit theirs, so it has a slot whether or not the
    // vertex belongs to an element of the fixed pattern; a coupling between two
    // vertices goes to the fixed pattern, or to the dynamic matrix past it.
    // Only the upper triangle, as `embed_contact` offers it. Each block is
    // `J_a^T H J_b`, a congruence of the PSD friction Hessian, so the
    // assembled friction stays PSD.
    for (unsigned a = 0; a < FRICTION_MEMORY_VERTICES; ++a) {
        if (v[a] == FRICTION_MEMORY_UNUSED) {
            continue;
        }
        for (unsigned b = 0; b < FRICTION_MEMORY_VERTICES; ++b) {
            const unsigned row = v[a];
            const unsigned column = v[b];
            if (column == FRICTION_MEMORY_UNUSED || row > column) {
                continue;
            }
            const Mat3x3f product =
                jacobian[a].transpose() * hessian * jacobian[b];
            Mat3x3f block;
            bool any = false;
            for (unsigned e = 0; e < 9u; ++e) {
                block.m[e] = multiplicity * product.m[e];
                any = any || block.m[e] != 0.0f;
            }
            if (!any) {
                continue;
            }
            if (row == column) {
                for (unsigned e = 0; e < 9u; ++e) {
                    compute::atomic_add(out_diagonal + 9u * row + e, block.m[e]);
                }
                continue;
            }
            if (fixed_csr_atomic_push(fixed_index, fixed_offset,
                                      out_fixed_value, row_count, row, column,
                                      block)) {
                continue;
            }
            const unsigned slot = compute::atomic_add(dyn_claim, 1u);
            if (slot >= dyn_capacity) {
                continue;
            }
            dyn_row[slot] = row;
            dyn_column[slot] = column;
            for (unsigned e = 0; e < 9u; ++e) {
                dyn_block[9u * slot + e] = block.m[e];
            }
        }
    }
}
