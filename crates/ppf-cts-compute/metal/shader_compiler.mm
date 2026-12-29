// File: shader_compiler.mm
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The MSL half of the backend macro seam: the text every generated Metal entry
// point is compiled after. msl_prologue.py copies it out of this file into the
// prologue the offline `xcrun metal` compile includes, so this file is read as
// text and no compiler is handed it.

// ---------------------------------------------------------------------------
// Prologue part 2: the MSL half of the backend macro seam.
//
// Everything backend-specific about the dialect is confined to these macros.
// The shared device sources contain no backend conditional at all, and the
// count of macros here is the real measure of how thin the seam is. The CUDA
// half expands the same names to the nvcc spellings, and the host half to the
// std:: spellings.
//
// The inventory is the one the kernel-2 conformance suite proved on both
// backends (32 PASS, 0 FAIL with no backend-specific fixes), plus the three
// names the ACCD area added (SM_DIV and SM_NEXTAFTER among them). Names are not
// invented here: a rename would have to be carried through every kernel later.
// ---------------------------------------------------------------------------
const char *const kMslMacroSeam = R"MSL(
// Role marker: the Metal shader compiler is reading. The shared headers keep
// behind it the include blocks it cannot serve, an angle <cmath> among them.
#define SM_MSL_CONCAT 1

#define SM_INLINE inline

// The execution-space names, all of them plain `inline` here. MSL has no
// execution-space qualifiers at all: a shader source is device code and nothing
// else, so there is nothing for the distinction to select. It is nvcc that needs
// three names, because a body marked for both spaces is compiled for both, and
// widening a device-only body is one of the ways float64 reaches the GPU
// (cuda/seam_cuda.cuh states the rule with the reason). A kernel therefore
// names the spelling it wants and this backend maps all of them onto `inline`.
//
// SM_INLINE above is the name a header defines for itself when it carries its
// own fallback block; the one below is supplied centrally.
#define SM_INLINE_DEVICE_HOST inline

// Address spaces. MSL requires one on every pointer and reference; the host
// prologue expands this to nothing.
#define SM_THREAD thread

// Fixed arena ABI: arenas occupy slots 0..28, inline handles use 29, and
// diagnostics use 30.
#define ARENA_ARGS                                                        \
    device uchar *arena_0 [[buffer(0)]],                                  \
    device uchar *arena_1 [[buffer(1)]],                                  \
    device uchar *arena_2 [[buffer(2)]],                                  \
    device uchar *arena_3 [[buffer(3)]],                                  \
    device uchar *arena_4 [[buffer(4)]],                                  \
    device uchar *arena_5 [[buffer(5)]],                                  \
    device uchar *arena_6 [[buffer(6)]],                                  \
    device uchar *arena_7 [[buffer(7)]],                                  \
    device uchar *arena_8 [[buffer(8)]],                                  \
    device uchar *arena_9 [[buffer(9)]],                                  \
    device uchar *arena_10 [[buffer(10)]],                                \
    device uchar *arena_11 [[buffer(11)]],                                \
    device uchar *arena_12 [[buffer(12)]],                                \
    device uchar *arena_13 [[buffer(13)]],                                \
    device uchar *arena_14 [[buffer(14)]],                                \
    device uchar *arena_15 [[buffer(15)]],                                \
    device uchar *arena_16 [[buffer(16)]],                                \
    device uchar *arena_17 [[buffer(17)]],                                \
    device uchar *arena_18 [[buffer(18)]],                                \
    device uchar *arena_19 [[buffer(19)]],                                \
    device uchar *arena_20 [[buffer(20)]],                                \
    device uchar *arena_21 [[buffer(21)]],                                \
    device uchar *arena_22 [[buffer(22)]],                                \
    device uchar *arena_23 [[buffer(23)]],                                \
    device uchar *arena_24 [[buffer(24)]],                                \
    device uchar *arena_25 [[buffer(25)]],                                \
    device uchar *arena_26 [[buffer(26)]],                                \
    device uchar *arena_27 [[buffer(27)]],                                \
    device uchar *arena_28 [[buffer(28)]]

#define ARENA_PTR(id, offset)                                             \
    ((id) == 0u    ? arena_0 + (offset)                                   \
     : (id) == 1u  ? arena_1 + (offset)                                   \
     : (id) == 2u  ? arena_2 + (offset)                                   \
     : (id) == 3u  ? arena_3 + (offset)                                   \
     : (id) == 4u  ? arena_4 + (offset)                                   \
     : (id) == 5u  ? arena_5 + (offset)                                   \
     : (id) == 6u  ? arena_6 + (offset)                                   \
     : (id) == 7u  ? arena_7 + (offset)                                   \
     : (id) == 8u  ? arena_8 + (offset)                                   \
     : (id) == 9u  ? arena_9 + (offset)                                   \
     : (id) == 10u ? arena_10 + (offset)                                  \
     : (id) == 11u ? arena_11 + (offset)                                  \
     : (id) == 12u ? arena_12 + (offset)                                  \
     : (id) == 13u ? arena_13 + (offset)                                  \
     : (id) == 14u ? arena_14 + (offset)                                  \
     : (id) == 15u ? arena_15 + (offset)                                  \
     : (id) == 16u ? arena_16 + (offset)                                  \
     : (id) == 17u ? arena_17 + (offset)                                  \
     : (id) == 18u ? arena_18 + (offset)                                  \
     : (id) == 19u ? arena_19 + (offset)                                  \
     : (id) == 20u ? arena_20 + (offset)                                  \
     : (id) == 21u ? arena_21 + (offset)                                  \
     : (id) == 22u ? arena_22 + (offset)                                  \
     : (id) == 23u ? arena_23 + (offset)                                  \
     : (id) == 24u ? arena_24 + (offset)                                  \
     : (id) == 25u ? arena_25 + (offset)                                  \
     : (id) == 26u ? arena_26 + (offset)                                  \
     : (id) == 27u ? arena_27 + (offset)                                  \
                    : arena_28 + (offset))

// Math. MSL puts these in namespace metal (pulled in above), the host in std.
// The two namespaces do not overlap, so every call site in shared code goes
// through a macro.
#define SM_ABS fabs
#define SM_MAX fmax
#define SM_MIN fmin
#define SM_NEXTAFTER(a, b) nextafter((a), (b))
// The unbounded-argument sine, whose one caller is the wind ramp in
// air_damper.hpp: its argument is 30 times the simulation clock, so it leaves
// the range a special-function unit resolves within a fraction of a second.
// The CUDA seam meets the contract by reducing into one turn in float and then
// calling the special-function unit; MSL's library sine is accurate over the
// whole range, so it meets it directly. This backend evaluates the ramp on the
// HOST, once per dispatch, and hands the shader the finished wind vector, so
// the name is here to let the shared header compile rather than to be called.
#define SM_SIN_PERIODIC(x) sin(x)
#define SM_NUMERIC_MAX(T) T(3.402823466e38f)
#define SM_LOG(value) log(value)
#define SM_INFINITY as_type<float>(0x7f800000u)

// Square root and division are the correctly rounded forms, and that is a
// correctness setting rather than caution.
//
// Measured: mathMode = Safe does NOT buy a correctly rounded sqrt on this
// device. Plain `sqrt` returned the correctly rounded root on only 53283 of
// 65536 threads, worst deviation 1 ulp, where nvcc for sm_89 returned it on
// 65536 of 65536 with worst deviation 0. `precise::sqrt` and `precise::divide`
// are correctly rounded in ALL math modes, which is also why they survive a
// lost compile flag, and in the ACCD area `metal_precise` was the only one of
// six backends bit-identical to the host reference on all 47 configurations.
//
// They are the whole-unit spelling, not a per-site one, because every
// translation unit opens with this one prologue: there is no point at which a
// different definition could be swapped in for a subset of the sources. Since
// CUDA's `/` and `sqrtf` are already correctly rounded, choosing the precise
// forms here is what makes the two backends agree by construction. If a future
// measurement shows the cost matters somewhere it is not load-bearing, the
// answer is a second macro name, never a quietly reduced default.
#define SM_SQRT precise::sqrt
#define SM_DIV(a, b) precise::divide((a), (b))

// ---------------------------------------------------------------------------
// Atomics.
//
// memory_order_relaxed is not a shortcut, it is the only order this device
// accepts: memory_order_acquire / release / acq_rel are not declared, and
// atomic_fetch_add_explicit has no seq_cst overload (measured). Relaxed is also
// the right semantic here, where only the atomicity of the read-modify-write
// matters and never the ordering against other addresses; the host reads every
// buffer only after waitUntilCompleted.
//
// The helpers are FUNCTIONS, not macro bodies, because MSL makes the address
// space part of the pointer type and gives no way to template over it. Function
// overloading is the one mechanism that does work, so each operation has a
// `device` and a `threadgroup` overload and the `compute::` function that
// calls it dispatches by argument type.
//
// Every operation returns the PRE-IMAGE, which is CUDA's native convention and
// the one the shared contract adopts.
// ---------------------------------------------------------------------------

inline uint sm_atomic_load_uint(device atomic_uint *p) {
    return atomic_load_explicit(p, memory_order_relaxed);
}
inline uint sm_atomic_load_uint(threadgroup atomic_uint *p) {
    return atomic_load_explicit(p, memory_order_relaxed);
}

inline void sm_atomic_store_uint(device atomic_uint *p, uint v) {
    atomic_store_explicit(p, v, memory_order_relaxed);
}
inline void sm_atomic_store_uint(threadgroup atomic_uint *p, uint v) {
    atomic_store_explicit(p, v, memory_order_relaxed);
}

inline uint sm_atomic_add_uint(device atomic_uint *p, uint v) {
    return atomic_fetch_add_explicit(p, v, memory_order_relaxed);
}
inline uint sm_atomic_add_uint(threadgroup atomic_uint *p, uint v) {
    return atomic_fetch_add_explicit(p, v, memory_order_relaxed);
}

inline uint sm_atomic_max_uint(device atomic_uint *p, uint v) {
    return atomic_fetch_max_explicit(p, v, memory_order_relaxed);
}
inline uint sm_atomic_max_uint(threadgroup atomic_uint *p, uint v) {
    return atomic_fetch_max_explicit(p, v, memory_order_relaxed);
}

// DEVICE ONLY, and deliberately so. A threadgroup atomic_float DECLARES fine
// but has no usable operation on this device: atomic_load_explicit,
// atomic_store_explicit and atomic_fetch_add_explicit all fail to resolve for
// it (measured). There is therefore no threadgroup overload, and a kernel that
// tries to float-accumulate in threadgroup memory gets a compile error naming
// the missing overload instead of a silent wrong path.
inline float sm_atomic_add_float(device atomic_float *p, float v) {
    return atomic_fetch_add_explicit(p, v, memory_order_relaxed);
}


// Ballot, normalized to the low 32 bits as a uint. Metal's simd_vote::vote_t is
// 64 bits wide (measured) while CUDA's __ballot_sync returns 32, so the shared
// spelling names one width, and 32 is the one that matches the lane count.
// NOTE the measured Metal behavior: simd_ballot does NOT restrict the vote to
// ACTIVE lanes under most forms of divergence, so a ballot mask is not
// interchangeable across backends without folding the validity condition into
// an opaque predicate.
inline uint sm_simd_ballot(bool pred) {
    simd_vote v = simd_ballot(pred);
    return uint(static_cast<simd_vote::vote_t>(v) & 0xffffffffu);
}

// ===========================================================================
// The `fmath` namespace: the same table as ordinary C++ names.
//
// A neutral kernel source (`*.kernel.cpp`, rendered by ppf-cts-compute/seam/kernelgen.py)
// has no preprocessor at all, so it cannot name a macro. It calls these
// instead, and each backend prologue defines them with that backend's
// spelling. The replacement text is the same as the macro directly above it,
// name for name, and cuda/seam_cuda.cuh and the solver's kernels/seam/seam_host.h
// carry the other two columns.
//
// Every name below is QUALIFIED against `metal::`. The using-directive at the
// top of this unit puts the library names at global scope, so an unqualified
// `log` inside `namespace fmath` would find `fmath::log` first and recurse.
// ===========================================================================
namespace fmath {

// --- Arithmetic ------------------------------------------------------------

inline float abs(float x) { return metal::fabs(x); }
inline float max(float a, float b) { return metal::fmax(a, b); }
inline float min(float a, float b) { return metal::fmin(a, b); }
inline float fma(float a, float b, float c) { return metal::fma(a, b, c); }
inline float acos(float x) { return metal::acos(x); }
inline float atan2(float y, float x) { return metal::atan2(y, x); }
inline float pow(float x, float y) { return metal::pow(x, y); }
inline bool isnan(float x) { return metal::isnan(x); }
inline bool isinf(float x) { return metal::isinf(x); }
inline float nextafter(float a, float b) { return metal::nextafter(a, b); }

// Square root and division are the correctly rounded forms, and that is a
// correctness setting rather than caution: plain `sqrt` returned the correctly
// rounded root on only 53283 of 65536 threads on this device, where nvcc for
// sm_89 returned it on 65536 of 65536. The reasoning is written out beside
// SM_SQRT above; these two names must not be given the plain forms.
inline float sqrt(float x) { return metal::precise::sqrt(x); }
inline float div(float a, float b) { return metal::precise::divide(a, b); }

// The bounded-argument sine and cosine. The distinction exists for CUDA's
// sake, where the library forms emit FP64; MSL has no double at all, so the
// accurate library forms are both correct and cheap enough here. They are also
// slightly more accurate than CUDA's, which is why the two call sites that use
// them (the Rodrigues map and the polar fit, both in pdrd_rigid.kernel.cpp) are
// documented there as the places the backends are not bit-identical.
inline float cos_bounded(float x) { return metal::cos(x); }
inline float sin_bounded(float x) { return metal::sin(x); }
inline float sin_periodic(float x) { return metal::sin(x); }
inline float log(float x) { return metal::log(x); }
inline float exp(float x) { return metal::exp(x); }

inline float infinity() { return as_type<float>(0x7f800000u); }

}  // namespace fmath

// --- Bit intrinsics --------------------------------------------------------
//
// `bits::` rather than `compute::`: these are integer, so `fmath::` is the
// wrong side of the float line, and they compute the same value on every
// target, so `compute::` would overstate what varies.

namespace bits {

// Measured: MSL clz(0u) returns 32, matching CUDA __clz(0), so no zero special
// case is needed on either backend.
inline int clz(uint value) { return int(metal::clz(value)); }
inline uint popcount(uint value) { return uint(metal::popcount(value)); }
// Counts a 64-bit `compute::ballot_t`. Unreachable on this target, where that
// type is `uint`; it exists so a neutral body counting a ballot compiles here
// and on a target whose subgroup is 64 lanes.
inline uint popcount(ulong value) { return uint(metal::popcount(value)); }

}  // namespace bits

// --- SIMD geometry ---------------------------------------------------------
//
// `compute::`, because a lane is exactly what differs per backend: the width,
// the shuffle and the ballot are the hardware's, and a target with one thread
// per body has no meaning for any of them at all.

namespace compute {

// Measured 32 on Apple silicon (threadExecutionWidth and the
// threads_per_simdgroup attribute agree, including in a live 26-lane trailing
// simdgroup); entry points re-check it at run time and raise the diagnostic
// flag rather than trusting this constant. Namespace-scope constants must sit
// in the `constant` address space here.
constant constexpr uint simd_width = 32u;

// Generic over the shuffled type, matching cuda/seam_cuda.cuh: a lane
// shuffle moves a value between lanes and does not care what the value means,
// and warp_reduce (primitives/reduce.kernel.cpp) is a template over the
// reduced type. metal::simd_shuffle_down is itself templated.
template <class T>
inline T shuffle_down(T value, uint offset) {
    return simd_shuffle_down(value, ushort(offset));
}
// THE BALLOT'S TYPE IS NAMED, for the reason seam_cuda.cuh states at its own
// copy: a ballot is one bit per lane, so its width follows `simd_width` rather
// than the target's word size. A Metal SIMD group is 32 lanes, so this is
// `uint` and the emitted shader is unchanged.
using ballot_t = uint;

inline ballot_t simd_ballot(bool predicate) { return sm_simd_ballot(predicate); }

inline void threadgroup_barrier() {
    metal::threadgroup_barrier(mem_flags::mem_threadgroup);
}

// --- Atomics ---------------------------------------------------------------
//
// `compute::` for the same reason the lane names above are: what an atomic
// read-modify-write costs and how the address is typed is the backend's, and
// a target running one thread through a body reaches the same answer with a
// plain read, add and write back.
//
// The address space is part of the pointer type here and there is no way to
// template over it, so each operation has a `device` and a `threadgroup`
// overload. Overload resolution is what a neutral kernel body relies on: it
// writes compute::atomic_add(p, v) and the address space of `p` picks the body.
//
// Every operation returns the PRE-IMAGE, which is CUDA's native convention and
// the one the shared contract adopts.

using atomic_uint_t = atomic_uint;
using atomic_float_t = atomic_float;

inline uint atomic_load(device atomic_uint_t *p) {
    return sm_atomic_load_uint(p);
}
inline uint atomic_load(threadgroup atomic_uint_t *p) {
    return sm_atomic_load_uint(p);
}
inline void atomic_store(device atomic_uint_t *p, uint v) {
    sm_atomic_store_uint(p, v);
}
inline void atomic_store(threadgroup atomic_uint_t *p, uint v) {
    sm_atomic_store_uint(p, v);
}
inline uint atomic_add(device atomic_uint_t *p, uint v) {
    return sm_atomic_add_uint(p, v);
}
inline uint atomic_add(threadgroup atomic_uint_t *p, uint v) {
    return sm_atomic_add_uint(p, v);
}

// DEVICE ONLY, and deliberately so. A threadgroup atomic_float declares fine
// but has no usable operation on this device (measured), so a kernel that
// tries to float-accumulate in threadgroup memory gets a compile error naming
// the missing overload instead of a silent wrong path.
inline float atomic_add(device atomic_float_t *p, float v) {
    return sm_atomic_add_float(p, v);
}

// A LARGEST-WINS ACCUMULATOR OVER UINT-TYPED STORAGE, FOR NON-NEGATIVE VALUES.
//
// THE STORAGE IS `atomic_uint_t` BECAUSE THIS TARGET IS THE REASON IT HAS TO
// BE. There is no float atomic max in MSL; there is an integer one, and the
// IEEE-754 bit pattern of a NON-NEGATIVE float orders the same way as the
// float, so the integer maximum of the bits is the maximum of the values. A
// negative argument compares inverted, which is why the callers pass a
// magnitude and the other two prologues state the same precondition.
//
// It returns nothing so that no neutral body needs a bitcast: the pattern this
// serves converts the bits back to float on the HOST after the readback.
inline void atomic_max(device atomic_uint_t *p, float v) {
    sm_atomic_max_uint(p, as_type<uint>(v));
}
inline void atomic_max(threadgroup atomic_uint_t *p, float v) {
    sm_atomic_max_uint(p, as_type<uint>(v));
}

// ---------------------------------------------------------------------------
// THE BLOCK FOLD, the same operation the CUDA prologue and the host seam carry,
// with the total left on lane 0 and `is_block_writer` naming that lane.
//
// THE SHUFFLE FORM IS THE FULL-SIMDGROUP ONE, which is the case Metal's
// non-clamping `simd_shuffle_down` handles the same way CUDA's does: a sliding
// window over the whole simdgroup leaves the total on lane 0 for offsets
// 16 down to 1. The down form's failure to clamp at a segment boundary (see
// `lane_reduce_add` below) is a SEGMENT property and does not reach this.
//
// NOT `simd_sum`: its association order is unspecified, so it is not comparable
// against the CUDA arm run to run. The explicit tree fixes the order, and the
// cross-simdgroup step below is a deterministic ascending walk rather than an
// atomic for the same reason.
//
// `scratch` holds one element PER SIMDGROUP, stated by the entry's
// `[[seam::scratch(N)]]`, and is in the threadgroup address space because that
// is what a group-local array is here.
template <class T>
inline T block_sum(T value, threadgroup T *scratch, uint thread_index,
                   uint threads_per_group) {
    for (uint offset = simd_width / 2u; offset > 0u; offset >>= 1) {
        value += shuffle_down(value, offset);
    }
    const uint warps = (threads_per_group + simd_width - 1u) / simd_width;
    if (warps == 1u) {
        return value;
    }
    const uint lane = thread_index & (simd_width - 1u);
    const uint warp = thread_index / simd_width;
    if (lane == 0u) {
        scratch[warp] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T total = scratch[0];
    if (thread_index == 0u) {
        for (uint w = 1u; w < warps; ++w) {
            total += scratch[w];
        }
    }
    return total;
}

inline bool is_block_writer(uint thread_index, uint threads_per_group) {
    (void)threads_per_group;
    return thread_index == 0u;
}
// The bounded fold `seam_host.h` documents: `lanes` consecutive threads share
// one work item and this folds their values.
//
// THE XOR FORM, because an xor by `reach` only flips low lane bits, so it cannot
// cross a segment boundary. Metal's
// `simd_shuffle_down` does not clamp at a segment boundary the way CUDA's
// width-N `__shfl_down_sync` does, so a down ladder leaves the segment sum on
// lane%N==0 only. The xor butterfly leaves it on EVERY lane of the run and, at
// N = 8, produces `((v0+v4) + (v2+v6)) + ((v1+v5) + (v3+v7))`, which is
// bit-for-bit CUDA's width-8 tree. That exact order is what keeps the solver's
// curvature round-off bound calibrated across the two backends, so this arm
// must not be "simplified" to the down form.
template <class T>
inline T lane_reduce_add(T value, threadgroup T *scratch, uint lane,
                         uint lanes) {
    (void)scratch;
    (void)lane;
    for (uint reach = lanes / 2u; reach > 0u; reach >>= 1) {
        value += simd_shuffle_xor(value, (ushort)reach);
    }
    return value;
}
// Lane 0 of each run, matching CUDA. The xor fold leaves the total on every lane
// here, so this is a convention rather than a constraint on THIS arm; it is a
// name because the host arm's answer is the LAST lane.
inline bool is_lane_writer(uint lane, uint lanes) {
    return (lane % lanes) == 0u;
}

}  // namespace compute
)MSL";
