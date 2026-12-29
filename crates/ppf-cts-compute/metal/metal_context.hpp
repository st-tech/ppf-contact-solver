// File: metal_context.hpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Device, command queue, library loading and command-buffer lifecycle for
// the Metal backend. Every other module in the backend reaches Metal through
// this one, which is what keeps the single status-plus-error check from being
// duplicated and drifting.
//
// A Context is NOT thread safe. It is driven from the one thread that runs
// the solver's step loop, matching the CUDA backend, and its id tables are
// plain vectors with no lock. Every call that has no error out-parameter
// aborts the process on a violated precondition rather than returning,
// because the alternative on Metal is not an exception but a plausible wrong
// answer with status Completed.

#pragma once

#include <cstddef>
#include <string>

namespace metal_backend {

// Opaque handles so the header stays includable from plain C++ (.cpp) as
// well as Objective-C++ (.mm). Only the .mm files see MTL types.
struct Context;

// Creates the system default device and one command queue. Returns null and
// fills 'err' if no Metal device exists. There is no fallback: a host with
// no Metal device must fail loudly.
Context *context_create(std::string *err);
void context_destroy(Context *ctx);

const char *context_device_name(Context *ctx);
unsigned long long context_max_buffer_length(Context *ctx);
unsigned context_max_threadgroup_memory(Context *ctx);

// Loads a PRE-BUILT `.metallib` from a path and registers it, returning a
// library id (>0) or 0 with 'err' filled.
//
// NO SOURCE EXISTS HERE: the backend dispatches by kernel id and binds entry
// points by NAME out of a library the build produced. `xcrun metal` has a
// filesystem, each generated entry compiles offline as its own translation
// unit with live includes, `xcrun metallib` links the AIR, and the math mode
// is fixed by that compile (metal/Makefile).
unsigned context_load_library(Context *ctx, const char *path,
                              std::string *err);

// Builds a compute pipeline for 'fn_name' in the given library. Returns a
// pipeline id (>0) or 0 with 'err' filled.
//
// Creating a compute pipeline state is the AIR to ISA step and is the
// backend's dominant startup cost.
unsigned context_make_pipeline(Context *ctx, unsigned library,
                               const char *fn_name, std::string *err);

// The directory this backend's dylib was loaded from, which is where the build
// installs the entry library, or "(disabled)" when the loader cannot name it.
const char *context_prebuilt_library_dir(Context *ctx);

// Device memory. The arena allocator (arena.hpp) is the intended caller: it
// takes one buffer per arena here and hands out (buffer id, offset) handles,
// and the id it gets back is exactly what context_bind_buffer accepts. The
// allocation lives in this module because the device does, and because
// binding has to resolve an id to an MTLBuffer that no header outside a .mm
// is allowed to name.
//
// Storage mode is Shared, so context_buffer_contents is the host-visible
// mapping of the same memory and no blit is needed; the contents are valid
// to read on the host once context_commit_and_wait has returned.
// Freshly allocated bytes are NOT zeroed: initialize what you read.
//
// Returns a buffer id (>0) or 0 with 'err' filled. Note that a length beyond
// what an arena handle's 32-bit offset can address is the ALLOCATOR's bound
// to enforce, not this one; this call only rejects what the device rejects.
unsigned context_new_buffer(Context *ctx, unsigned long long length,
                            std::string *err);
void *context_buffer_contents(Context *ctx, unsigned buffer_id);

// Fills [offset, offset + length) of a buffer with a repeated byte, through a
// blit encoder, then commits and waits and checks both halves exactly as
// context_commit_and_wait does. A zero length fills nothing and succeeds.
//
// A blit rather than a memset through context_buffer_contents, for two reasons
// that outlive the current execution model. The fill is ORDERED against the
// dispatches that read and write the buffer by the queue, so it stays correct
// if this backend ever stops waiting after every command buffer, whereas a host
// memset is ordered only by that wait. And it costs no host bandwidth and no
// scratch allocation on a buffer that can be hundreds of megabytes; the arrays
// cleared per Newton step are the largest the backend owns.
//
// It takes its own command buffer because a slot from
// context_begin_command_buffer already carries an open COMPUTE encoder, and
// Metal permits one encoder at a time on a command buffer.
//
// 'offset' must be a multiple of 4, which every arena block satisfies by
// construction, and the range must lie inside the buffer. Both are checked
// here: Metal drops a fill that runs past the end and still reports Completed.
bool context_fill_buffer(Context *ctx, unsigned buffer_id,
                         unsigned long long offset, unsigned long long length,
                         unsigned char value, std::string *err);

// One command buffer's worth of work. Encoders are created by the caller
// through the dispatch helpers below.
unsigned context_begin_command_buffer(Context *ctx);

// Binds an arena buffer (see arena.hpp) at 'index'. Fails loudly if index
// is outside 0..30, because Metal accepts index 31 in release with no
// exception and the shader compiler rejects it, so the two halves disagree.
void context_bind_buffer(Context *ctx, unsigned cmd, unsigned index,
                         unsigned buffer_id, unsigned long long offset);

// setBytes with the size checked by US. Exceeding the device cap is a
// silent SIGABRT with no diagnostic of any kind, so this must refuse first.
bool context_set_bytes(Context *ctx, unsigned cmd, unsigned index,
                       const void *data, size_t length, std::string *err);

void context_dispatch(Context *ctx, unsigned cmd, unsigned pipeline,
                      unsigned grid_x, unsigned threadgroup_x);

// Dispatches an exact number of threadgroups, each with a run-time-sized block
// of threadgroup memory bound at index 0. Two things separate it from
// context_dispatch above, and a caller needs both or neither.
//
// The grid is threadgroupS, not threads, because a kernel that cooperates over
// one problem per group indexes with [[threadgroup_position_in_grid]] and a
// ceil-div over a thread count cannot express "one group per aggregate" when the
// group size is chosen for occupancy rather than for the problem.
//
// The threadgroup allocation is dynamic because the block is sized by a
// parameter the shader cannot see (the Schwarz dense-block cap), the same reason
// the CUDA side passes it as the launch's third argument. 'bytes' is rounded UP
// to the 16-byte granularity Metal requires and is REFUSED when it exceeds this
// device's per-threadgroup limit, rather than being clamped: a clamp would run
// the kernel against memory it would then index past, which this platform does
// not fault on.
bool context_dispatch_threadgroups(Context *ctx, unsigned cmd,
                                   unsigned pipeline, unsigned groups,
                                   unsigned threads_per_group,
                                   unsigned long long bytes, std::string *err);

// Commits, waits, then checks BOTH status and error. Returns false and
// fills 'err' on either. A killed command buffer reports Completed with
// plausible stale data, so status alone is not enough. The slot is retired on
// both outcomes, so a caller owes it back only on the paths that never reach
// here.
//
// THE WAIT IS PART OF THE CONTRACT A DIRECTLY ADDRESSED ALLOCATION RESTS ON.
// It is what leaves no device work in flight at any point a caller of the
// backend runs, which is the first of the two conditions backend_abi.h binds a
// backend to before it may return a host address. Removing the
// waitUntilCompleted, here or in context_fill_buffer, therefore requires
// setting kSynchronousExecution in backend/backend.mm to false, which makes
// be_host_ptr refuse and puts every caller back on the copy path.
bool context_commit_and_wait(Context *ctx, unsigned cmd, std::string *err);

// Ends the encoder and retires the slot WITHOUT committing, so nothing that
// was encoded runs. It is what a caller leaving a command buffer by an error
// path owes: a slot that is begun and never returned stays open for the life
// of the context, and context_live_commands counts it from then on.
void context_abandon_command(Context *ctx, unsigned cmd);

// How many command buffers have been created and not yet retired.
//
// It counts the slots context_begin_command_buffer hands out against those
// context_commit_and_wait and context_abandon_command return.
// context_fill_buffer takes a command buffer of its own outside that table and
// waits on it before returning, so it is never in flight at a point this could
// be asked.
//
// EVERY EXECUTOR IN THIS BACKEND COMMITS AND WAITS INSIDE THE CALL THAT
// CREATED THE COMMAND BUFFER, so this reads zero at every point a caller runs,
// and be_host_ptr uses it as a cheap sanity check when a host address is
// asked for. It is NOT the check that keeps such an address safe. An
// asynchronous executor would report the same zero here, because an address is
// asked for between seam calls, which is exactly when nothing is in flight;
// that condition is keyed to kSynchronousExecution in backend/backend.mm
// instead.
unsigned context_live_commands(Context *ctx);

}  // namespace metal_backend
