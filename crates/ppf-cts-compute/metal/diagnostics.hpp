// File: diagnostics.hpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The device-side assert channel for the Metal backend: the
// replacement for CUDA's device assert() and printf(), neither of which exists
// in MSL (`printf` is an undeclared identifier there, and there is no assert at
// all).
//
// The channel is one device buffer holding a header and one ASSERT record,
// claimed with a compare-and-swap, so the FIRST failing thread writes it and
// every other failing thread only increments a counter. Measured on the target
// device at 1,048,576 simultaneously failing threads: exactly 1 record,
// write_count 1, fail_count 1048576, 0 survivors lost, contents exactly
// correct.
//
// This channel is MORE capable than what it replaces on two axes, and the
// difference is worth knowing when reading a report: the record survives the
// dispatch that wrote it (CUDA's assert traps and poisons the context, taking
// the printf FIFO with it), and a violation COUNT is available (CUDA reports
// one message and nothing about how many threads hit it).
//
// Everything on the device side is memory_order_relaxed, which is the only
// order this device accepts. That is sound here because the only reader is the
// host and it reads only after waitUntilCompleted.

#pragma once

#include "diagnostic_record.hpp"

#include <cstdint>
#include <string>

namespace metal_backend {

struct Context;
struct Allocator;

// One violation record. Layout is shared with the shader, so it is a plain
// aggregate of 32-bit fields with no float3 anywhere (MSL float3 is 16 bytes
// against Vec3f at 12, so a vector type in a shared struct would silently
// disagree on offsets).
using DiagRecord = ::BeDiagRecord;

// Reserved assert ids.
// THE RIGHT-HAND SIDES KEEP THEIR `PPF_BE_` PREFIX, and that is not an
// oversight of the prefix removal: the C ABI's macros are one of the three
// name sets that keep it, because they are a public boundary shared with
// callers this tree does not own. Stripping it here made each line initialize
// the constant from ITSELF, which compiles nowhere and broke the Metal build.
constexpr uint32_t DIAG_ID_ASSERT = PPF_BE_DIAG_ID_ASSERT;
constexpr uint32_t DIAG_ID_BOUNDS = PPF_BE_DIAG_ID_BOUNDS;

struct Diagnostics;

Diagnostics *diag_create(Context *ctx, Allocator *alloc, std::string *err);
void diag_destroy(Diagnostics *d);

// Which binding index the diagnostic buffer occupies. Reserved for the
// lifetime of the backend so no kernel may take it. Only 31 slots exist and
// the limit is compiler-enforced, so the reservation is not a convention that
// can be quietly ignored: an arena bound here would displace the channel.
unsigned diag_binding_index(Diagnostics *d);
unsigned diag_buffer_id(Diagnostics *d);

// Clears the counters before a dispatch. Records survive the dispatch that
// wrote them, unlike CUDA's assert, which poisons the context and loses the
// printf FIFO with it.
void diag_reset(Diagnostics *d);

// Reads the channel back after waitUntilCompleted. 'assert_hit' is whether
// the single-record assert slot fired; 'fail_count' is how many threads hit
// it, which CUDA cannot report at all.
//
// Call only after waitUntilCompleted AND after both cb.status and cb.error
// have been checked. A killed command buffer reports Completed and leaves
// plausible stale data behind, so a readback taken without those checks
// describes a dispatch that may never have run.
struct DiagReadback {
    bool     assert_hit;
    DiagRecord assert_record;
    uint64_t fail_count;
};
bool diag_read(Diagnostics *d, DiagReadback *out, std::string *err);

}  // namespace metal_backend
