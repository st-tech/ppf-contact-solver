// File: repeatable.cuh
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#pragma once

// THE ORDER-FREE FLOAT SUM A REPEATABLE RUN ADDS WITH.
//
// Credit: Repeatable results on the GPU were requested by Aaron-Fine (GitHub
// issue #178).
//
// Many threads add into one float of a force or a matrix, and `atomicAdd` takes
// them in whatever order the scheduler produces. Float addition rounds, so the
// order decides the last bits of the sum, and a drape with contact turns those
// into a visibly different drape. Integer addition does not round. In a
// repeatable run (`BeBackendConfig::repeatable`) every float a dispatch
// accumulates into has a wide integer sum beside it, the adds go there, and
// after the dispatch one kernel rounds each sum to a float and adds it to its
// cell (`backend.cu`, `begin_exact` and `finish_exact`). The result is a function
// of what was added and not of the order.
//
// A SUM IS BINS OF kBinBits BITS, each a 64-bit integer, the lowest bit worth
// 2^kLowestExponent. A float's 24 bits span at most two bins. The 23 bits a bin
// has left hold the carries of eight million adds into one cell in one dispatch,
// past what any row of the matrix or vertex of a mesh receives.
//
// Bits below 2^-60 (8.7e-19) are cut off each term, which depends on the term
// alone. A term of 2^83 (9.7e24) or more, an infinity or a NaN is outside the
// bins and is added to the cell itself: a run holding one has already failed.
//
// WHERE THE BINS ARE is looked up by address, because the kernels name a cell by
// a plain pointer. The table lists the allocations the running dispatch
// accumulates into; the host writes it before the launch.

#include <cuda_runtime.h>

namespace compute::repeatable {

constexpr int kBins = 4;
constexpr int kBinBits = 40;
constexpr int kLowestExponent = -60;
constexpr unsigned kMaxRanges = 8;

struct Range {
    unsigned long long base;
    unsigned long long bytes;
    long long *bins;
};

struct Table {
    // Zero in an ordinary run, which is what an add tests.
    unsigned long long count;
    Range range[kMaxRanges];
};

// Device-only, as `compute::arena::g_bases` is: no host code may read it.
extern __constant__ Table g_table;

__device__ inline void add(float *cell, float value) {
    const unsigned long long address = reinterpret_cast<unsigned long long>(cell);
    long long *bins = nullptr;
    for (unsigned k = 0; k < g_table.count; ++k) {
        const unsigned long long at = address - g_table.range[k].base;
        if (at < g_table.range[k].bytes) {
            bins = g_table.range[k].bins + (at / sizeof(float)) * kBins;
            break;
        }
    }
    if (!bins) {
        // An accumulator the generated table does not list. A plain add here
        // would quietly give the run up as repeatable, so the launch faults.
        __trap();
    }
    const unsigned bits = __float_as_uint(value);
    const unsigned stored = (bits >> 23) & 0xffu;
    unsigned mantissa = bits & 0x7fffffu;
    if (stored != 0u) {
        mantissa |= 0x800000u;
    }
    // The value is `mantissa * 2^(exponent - 150)`.
    const int exponent = stored != 0u ? static_cast<int>(stored) : 1;
    int shift = exponent - 150 - kLowestExponent;
    if (shift < 0) {
        mantissa = shift > -24 ? mantissa >> -shift : 0u;
        shift = 0;
    }
    if (mantissa == 0u) {
        return;
    }
    const int bin = shift / kBinBits;
    if (bin >= kBins - 1) {
        atomicAdd(cell, value);
        return;
    }
    const unsigned long long wide = static_cast<unsigned long long>(mantissa)
                                    << (shift - bin * kBinBits);
    long long low = static_cast<long long>(wide & ((1ull << kBinBits) - 1ull));
    long long high = static_cast<long long>(wide >> kBinBits);
    if (bits >> 31) {
        low = -low;
        high = -high;
    }
    // The 64-bit add is declared for unsigned integers, whose wrapping add is the
    // signed one's bit for bit.
    auto *digit = reinterpret_cast<unsigned long long *>(bins) + bin;
    if (low != 0) {
        atomicAdd(digit, static_cast<unsigned long long>(low));
    }
    if (high != 0) {
        atomicAdd(digit + 1, static_cast<unsigned long long>(high));
    }
}

// One cell's sum, as a float, and its bins back to zero.
__device__ inline float take(long long *bins) {
    long long digit[kBins];
    long long any = 0;
    for (int k = 0; k < kBins; ++k) {
        digit[k] = bins[k];
        any |= digit[k];
    }
    if (any == 0) {
        return 0.0f;
    }
    for (int k = 0; k < kBins; ++k) {
        bins[k] = 0;
    }
    // Carried upward, so each digit is in [0, 2^kBinBits) and the top one holds
    // the sign. A negative sum is negated and carried again: summed as it
    // stands, its top digit would cancel against the ones below it.
    auto carry = [&digit]() {
        for (int k = 0; k + 1 < kBins; ++k) {
            const long long over = digit[k] >> kBinBits;
            digit[k] -= over << kBinBits;
            digit[k + 1] += over;
        }
    };
    carry();
    const bool negative = digit[kBins - 1] < 0;
    if (negative) {
        for (int k = 0; k < kBins; ++k) {
            digit[k] = -digit[k];
        }
        carry();
    }
    float sum = 0.0f;
    for (int k = 0; k < kBins; ++k) {
        sum += ldexpf(static_cast<float>(digit[k]), k * kBinBits + kLowestExponent);
    }
    return negative ? -sum : sum;
}

} // namespace compute::repeatable
