# The backend vocabulary

Every name a shared body may use whose correct spelling differs by environment,
listed once. This file is the contract; one prologue per target implements it,
and `seam/seam.hpp` holds the one `#if` that picks a prologue:

| target | prologue |
|---|---|
| host C++ (CPU backend, gates) | `src/kernels/seam/seam_host.h` |
| CUDA (nvcc) | `ppf-cts-compute/cuda/seam_cuda.cuh` |
| ROCm (hipcc) | `ppf-cts-compute/rocm/seam_hip.hiph` |
| Metal (MSL) | `kMslMacroSeam` in `ppf-cts-compute/metal/shader_compiler.mm` |

## The rules this file exists to enforce

1. **A shared source contains no environment conditional and no
   define-if-absent fallback.** A neutral kernel body (`*.kernel.cpp`) carries
   no preprocessor beyond `#pragma once` and quoted includes, and names the
   seam through the `fmath::`, `bits::` and `compute::` namespaces;
   `ppf-cts-compute/seam/kernelgen.py` rejects anything else. A shared header
   names it through the `SM_` macros below.
2. **A prologue defines every name here.** There is no fallback, so a name a
   prologue omits is a compile error naming the missing symbol at its first
   use. The host prologue's deliberate omissions (lane and threadgroup
   operations with no single-thread meaning) are listed in `seam_host.h`.
3. **Environment branching a target genuinely needs lives in its prologue**,
   or in `float_math.hpp`, whose `__CUDA_ARCH__` split between the host and
   device passes of one nvcc compilation is the known case.
4. **Adding a name here means adding it to every prologue**, in the same
   change. `check-shared-wiring.py` rules 4 and 6 compare the prologues'
   `SM_` macros and namespaces rather than waiting for a build to find a gap.

## Execution space and linkage

| name | meaning |
|---|---|
| `SM_INLINE_DEVICE_HOST` | inline function visible to host and device code |
| `SM_THREAD` | qualifier for a pointer or reference into thread-private memory |

On CUDA and on the host the address-space qualifier expands to nothing.
It is not decoration: Metal rejects an unqualified pointer in a device-visible
signature, and a shared header that omits it stops compiling there. A neutral
body spells both as `[[seam::...]]` attributes, which kernelgen rewrites per
target.

## Math

Every entry is float-throughout. GPU compute in this project is single
precision only, and that rule reaches whatever a prologue supplies here: `sinf`,
`cosf`, `expf` and `logf`
reduce or scale their argument in double, so a kernel that merely calls one
emits double-precision instructions with no `double` in the source. The CUDA
and host prologues therefore route the transcendentals through
`float_math.hpp`, and the release build's FP64 SASS guard fails on any that
slips.

| name | meaning |
|---|---|
| `SM_ABS(x)` | absolute value |
| `SM_MIN(a, b)` / `SM_MAX(a, b)` | minimum / maximum |
| `SM_SQRT(x)` | square root |
| `SM_DIV(a, b)` | division |
| `SM_SIN_PERIODIC(x)` | sine after argument reduction |
| `SM_LOG(x)` | logarithm |
| `SM_NEXTAFTER(a, b)` | next representable value |
| `SM_INFINITY` | positive infinity |
| `SM_NUMERIC_MAX(T)` | largest finite value of `T` |

**The backends compute different values at the transcendental entries**, at
roughly 2^-21 relative on CUDA's special-function units and roughly 2^-24 in a
host libm. That is a characterized-tolerance class declared in advance rather
than a finding to adjudicate later. Every other entry above
is bit-exact comparable when the operation order is fixed.

**The declared figure is the error AT the seam, and what a caller delivers can be
far larger.** This was measured rather than assumed, and it is the one thing the
class above does not tell a reader. `fmath::cos_bounded` is `__cosf` on CUDA and
`std::cos` in the host libm, about 3.05e-07 apart, comfortably inside the 2^-21
budget. `linalg::eig::symm3x3` calls it to build a symmetric eigendecomposition
in closed form, and the tet elastic path decomposes a table whose spectrum spans
five orders. The seam's 3.05e-07 arrives in the fused 12x12 Hessian as 3.02e-04:
a thousandfold amplification, entirely from the conditioning of the consumer.

Two consequences for anyone adding a seam or a body:

- **A body that reaches a transcendental seam cannot be gated bit-exact**, and
  its tolerance is a property of the body rather than of the seam. Measure it;
  do not derive it from the table above.
- **The gap is not closable in the prologue.** Pointing the CUDA side at the host
  libm's cosine does close it, from 3.02e-04 to 3.27e-07 in that Hessian, and it
  injects FP64 into the device binary: measured on an sm_89 build of a
  tet-stage parity test, 0 FP64 instructions with `__cosf` against 4 with
  `std::cos`. The release build's FP64 SASS guard rejects that, so the accurate
  cosine is unavailable on the device by a rule that outranks parity.

## Atomics, split by what the caller does with the result

An **accumulate** folds a contribution into a total and nothing reads the
previous value. A **claim** exists so the returned slot is unique. The
distinction is invisible on CUDA, where both are `atomicAdd`, and decisive on a
backend whose accumulate is a plain `+=`.

The names are `compute::atomic_add`, `compute::atomic_load`,
`compute::atomic_store` and `compute::atomic_max` over the slot types
`compute::atomic_uint_t` and `compute::atomic_float_t`, which each prologue
declares; a neutral body reaches them, not a macro. `atomic_max` takes a
non-negative `float` and folds its bits into a `uint` slot, because MSL has no
float atomic maximum.

On the host the unsigned operations are genuinely atomic, so a counter or a
claim is safe from any row. The float add is a plain `+=`: a float fold is
reproducible only in a fixed order, which an atomic does not give, so every
float accumulator sits on a `Scatter::Atomic` or `Scatter::Claim` row, which the
host runs as one serial ascending pass. `check-atomic-scatter.py` refuses a
`Scatter::Disjoint` row that reaches a float atomic.

No compare-and-swap, minimum or subtract is on the seam, and no neutral body
needs one. The device assert latch's compare-and-swap is spelled inside each
target's `DIAG_ASSERT4`, not in a shared body. Add a name here, to every prologue,
when a shared body first needs one.
