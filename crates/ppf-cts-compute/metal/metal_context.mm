// File: metal_context.mm
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Objective-C++ half of metal_context.hpp. Owns the MTLDevice, the single
// MTLCommandQueue, library loading and the command-buffer lifecycle.
//
// Two properties of this API are silent-failure paths on Metal, so each is
// converted here into a loud one at the earliest point:
//   * setBytes past 32752 B kills the process with SIGABRT and prints
//     nothing at all, so the length is checked before the call.
//   * A command buffer that was killed still reports status Completed and
//     leaves plausible stale data, so status and error are both checked.

#include "metal_context.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <libgen.h>
#include <vector>

#if !__has_feature(objc_arc)
#error "metal_context.mm must be compiled with -fobjc-arc"
#endif

namespace metal_backend {

namespace {

// Measured on this hardware: 32752 B of setBytes reads back bit-exact and
// 32756 B kills the process. The cap is per argument, not a pool shared
// across the encoder. The PORTABLE contract is 4 KB, so anything designed
// against the number below is relying on a device property rather than on
// the specification; keep inline payloads at or under 4096 B by design and
// treat this constant purely as the refusal threshold.
constexpr size_t kSetBytesCapBytes = 32752;
constexpr size_t kSetBytesPortableContractBytes = 4096;

// [[buffer(31)]] is a shader compile error while the runtime accepts index
// 31 in release with no exception, so the two halves of a 32-slot API
// disagree. The usable range is the one both halves accept.
constexpr unsigned kMaxBufferIndex = 30;

// A command-buffer id packs a 16-bit slot index (1-based, 0 reserved for
// "invalid") and a 16-bit generation. Slots are recycled, and the generation
// is what makes a retired id fail loudly instead of silently naming whatever
// command buffer moved into its slot afterwards.
constexpr unsigned kCmdIndexMask = 0xFFFFu;
constexpr unsigned kCmdIndexShift = 16u;
constexpr unsigned kMaxCommandSlots = kCmdIndexMask - 1u;

// Used where the failing call has no error channel and continuing would
// produce a silently wrong answer instead of a crash. This is not a printed
// and swallowed error: nothing continues past it.
[[noreturn]] void fatal(const std::string &msg) {
    std::fprintf(stderr, "ppf-cts metal backend: fatal: %s\n", msg.c_str());
    std::fflush(stderr);
    std::abort();
}

void set_err(std::string *err, const std::string &msg) {
    if (err) {
        *err = msg;
    }
}

std::string ns_error_text(NSError *error) {
    if (!error) {
        return std::string("(no NSError)");
    }
    NSString *text = [error localizedDescription];
    return std::string(text ? [text UTF8String] : "(no description)");
}

const char *status_name(MTLCommandBufferStatus status) {
    switch (status) {
    case MTLCommandBufferStatusNotEnqueued:
        return "NotEnqueued";
    case MTLCommandBufferStatusEnqueued:
        return "Enqueued";
    case MTLCommandBufferStatusCommitted:
        return "Committed";
    case MTLCommandBufferStatusScheduled:
        return "Scheduled";
    case MTLCommandBufferStatusCompleted:
        return "Completed";
    case MTLCommandBufferStatusError:
        return "Error";
    }
    return "Unknown";
}

// The one place a finished command buffer is judged, so the compute path and
// the blit path cannot come to judge it differently. Both halves, every time: a
// command buffer killed by the driver reports status Completed and leaves
// plausible stale data in its output buffers, so the status alone would pass;
// conversely a status that is not Completed can arrive with no NSError
// attached. 'what' names the caller in the message.
bool finished_ok(id<MTLCommandBuffer> cb, const char *what, std::string *err) {
    const MTLCommandBufferStatus status = [cb status];
    NSError *cb_error = [cb error];
    if (status == MTLCommandBufferStatusCompleted && cb_error == nil) {
        return true;
    }
    set_err(err, std::string(what) + " failed: status " + status_name(status) +
                     " (" + std::to_string(static_cast<long long>(status)) +
                     "), error " + ns_error_text(cb_error));
    return false;
}

struct CommandSlot {
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    unsigned generation = 0;
    bool open = false;
};

}  // namespace

struct Context {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::string device_name;

    // Element 0 of each table is the reserved invalid id, so a zeroed field
    // can never name a real object.
    std::vector<id<MTLLibrary>> libraries;
    std::vector<id<MTLComputePipelineState>> pipelines;
    std::vector<id<MTLBuffer>> buffers;

    std::vector<CommandSlot> commands;
    std::vector<unsigned> free_commands;
};

namespace {

Context *require_context(Context *ctx, const char *what) {
    if (!ctx) {
        fatal(std::string(what) + ": null context");
    }
    return ctx;
}

id<MTLLibrary> resolve_library(Context *ctx, unsigned library) {
    if (library == 0 || library >= ctx->libraries.size()) {
        fatal("library id " + std::to_string(library) + " is not valid");
    }
    return ctx->libraries[library];
}

id<MTLComputePipelineState> resolve_pipeline(Context *ctx, unsigned pipeline) {
    if (pipeline == 0 || pipeline >= ctx->pipelines.size()) {
        fatal("pipeline id " + std::to_string(pipeline) + " is not valid");
    }
    return ctx->pipelines[pipeline];
}

id<MTLBuffer> resolve_buffer(Context *ctx, unsigned buffer_id) {
    if (buffer_id == 0 || buffer_id >= ctx->buffers.size()) {
        fatal("buffer id " + std::to_string(buffer_id) + " is not valid");
    }
    return ctx->buffers[buffer_id];
}

unsigned pack_cmd_id(unsigned index, unsigned generation) {
    return ((generation & kCmdIndexMask) << kCmdIndexShift) | (index + 1u);
}

CommandSlot &resolve_command(Context *ctx, unsigned cmd) {
    const unsigned index = cmd & kCmdIndexMask;
    if (index == 0 || index > ctx->commands.size()) {
        fatal("command buffer id " + std::to_string(cmd) + " is not valid");
    }
    CommandSlot &slot = ctx->commands[index - 1u];
    const unsigned generation = (cmd >> kCmdIndexShift) & kCmdIndexMask;
    if (!slot.open || (slot.generation & kCmdIndexMask) != generation) {
        fatal("command buffer id " + std::to_string(cmd) +
              " has already been committed or was never begun");
    }
    return slot;
}

void retire_command(Context *ctx, unsigned index) {
    CommandSlot &slot = ctx->commands[index];
    slot.cb = nil;
    slot.enc = nil;
    slot.open = false;
    slot.generation += 1u;
    ctx->free_commands.push_back(index);
}

// The directory this dylib was loaded from, resolved once, and empty when the
// loader cannot name it. Taking it from the loader rather than from a
// build-time string is what makes a relocated bundle find its own entry
// library: the backend is loaded by @rpath, so several build directories can
// each hold a copy and only the one the loader actually resolved is the right
// neighbor to read.
const std::string &library_directory() {
    static const std::string dir = []() -> std::string {
        Dl_info info;
        std::memset(&info, 0, sizeof(info));
        if (dladdr(reinterpret_cast<const void *>(&library_directory),
                   &info) == 0 ||
            !info.dli_fname || info.dli_fname[0] == '\0') {
            return std::string();
        }
        std::string path(info.dli_fname);
        std::vector<char> mutable_path(path.begin(), path.end());
        mutable_path.push_back('\0');
        const char *parent = dirname(mutable_path.data());
        return parent ? std::string(parent) : std::string();
    }();
    return dir;
}

}  // namespace

Context *context_create(std::string *err) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            set_err(err, "no Metal device on this host");
            return nullptr;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            set_err(err, "MTLDevice::newCommandQueue returned nil");
            return nullptr;
        }

        Context *ctx = new Context();
        ctx->device = device;
        ctx->queue = queue;
        NSString *name = [device name];
        ctx->device_name = name ? [name UTF8String] : "(unnamed Metal device)";
        ctx->libraries.push_back(nil);
        ctx->pipelines.push_back(nil);
        ctx->buffers.push_back(nil);
        return ctx;
    }
}

void context_destroy(Context *ctx) {
    if (!ctx) {
        return;
    }
    @autoreleasepool {
        // An open command buffer at teardown holds encoded work that was
        // never committed, which is what an error return between begin and
        // commit leaves behind. Dropping it is the correct outcome (the work
        // never ran and never will), but it is reported rather than dropped
        // quietly, because an unbalanced begin outside that error path is a
        // defect in the caller.
        for (size_t i = 0; i < ctx->commands.size(); ++i) {
            CommandSlot &slot = ctx->commands[i];
            if (!slot.open) {
                continue;
            }
            std::fprintf(stderr,
                         "ppf-cts metal backend: discarding uncommitted "
                         "command buffer (slot %zu) at context teardown\n",
                         i);
            [slot.enc endEncoding];
            slot.enc = nil;
            slot.cb = nil;
            slot.open = false;
        }
        std::fflush(stderr);
        delete ctx;
    }
}

const char *context_device_name(Context *ctx) {
    require_context(ctx, "context_device_name");
    return ctx->device_name.c_str();
}

unsigned long long context_max_buffer_length(Context *ctx) {
    require_context(ctx, "context_max_buffer_length");
    return static_cast<unsigned long long>([ctx->device maxBufferLength]);
}

unsigned context_max_threadgroup_memory(Context *ctx) {
    require_context(ctx, "context_max_threadgroup_memory");
    return static_cast<unsigned>([ctx->device maxThreadgroupMemoryLength]);
}

unsigned context_load_library(Context *ctx, const char *path,
                              std::string *err) {
    require_context(ctx, "context_load_library");
    if (!path || !*path) {
        set_err(err, "context_load_library: null or empty path");
        return 0;
    }
    @autoreleasepool {
        NSString *ns = [NSString stringWithUTF8String:path];
        if (!ns) {
            set_err(err, "context_load_library: path is not valid UTF-8");
            return 0;
        }
        NSError *load_error = nil;
        id<MTLLibrary> library =
            [ctx->device newLibraryWithURL:[NSURL fileURLWithPath:ns]
                                     error:&load_error];
        if (!library) {
            set_err(err, std::string("newLibraryWithURL failed for ") + path +
                             ": " +
                             (load_error
                                  ? load_error.localizedDescription.UTF8String
                                  : "(no error reported)"));
            return 0;
        }
        if (ctx->libraries.size() > 0xFFFFFFFFull - 1ull) {
            set_err(err, "library id space exhausted");
            return 0;
        }
        ctx->libraries.push_back(library);
        return static_cast<unsigned>(ctx->libraries.size() - 1);
    }
}

unsigned context_make_pipeline(Context *ctx, unsigned library,
                               const char *fn_name, std::string *err) {
    require_context(ctx, "context_make_pipeline");
    if (!fn_name) {
        set_err(err, "context_make_pipeline: null function name");
        return 0;
    }
    @autoreleasepool {
        id<MTLLibrary> lib = resolve_library(ctx, library);
        NSString *name = [NSString stringWithUTF8String:fn_name];
        if (!name) {
            set_err(err, "function name is not valid UTF-8");
            return 0;
        }
        id<MTLFunction> function = [lib newFunctionWithName:name];
        if (!function) {
            set_err(err, std::string("kernel function '") + fn_name +
                             "' is not present in library " +
                             std::to_string(library));
            return 0;
        }
        MTLComputePipelineDescriptor *descriptor =
            [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = function;
        NSError *pipeline_error = nil;
        id<MTLComputePipelineState> pipeline =
            [ctx->device newComputePipelineStateWithDescriptor:descriptor
                                                       options:MTLPipelineOptionNone
                                                    reflection:NULL
                                                         error:&pipeline_error];
        if (!pipeline) {
            set_err(err, std::string("pipeline creation for '") + fn_name +
                             "' failed: " + ns_error_text(pipeline_error));
            return 0;
        }
        ctx->pipelines.push_back(pipeline);
        return static_cast<unsigned>(ctx->pipelines.size() - 1);
    }
}

const char *context_prebuilt_library_dir(Context *ctx) {
    require_context(ctx, "context_prebuilt_library_dir");
    const std::string &dir = library_directory();
    return dir.empty() ? "(disabled)" : dir.c_str();
}

unsigned context_new_buffer(Context *ctx, unsigned long long length,
                            std::string *err) {
    require_context(ctx, "context_new_buffer");
    if (length == 0) {
        set_err(err, "context_new_buffer: zero-length allocation");
        return 0;
    }
    const unsigned long long cap =
        static_cast<unsigned long long>([ctx->device maxBufferLength]);
    if (length > cap) {
        set_err(err, "context_new_buffer: requested " + std::to_string(length) +
                         " B exceeds this device's maxBufferLength of " +
                         std::to_string(cap) + " B");
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> buffer =
            [ctx->device newBufferWithLength:static_cast<NSUInteger>(length)
                                     options:MTLResourceStorageModeShared];
        if (!buffer) {
            set_err(err, "newBufferWithLength returned nil for " +
                             std::to_string(length) + " B");
            return 0;
        }
        ctx->buffers.push_back(buffer);
        return static_cast<unsigned>(ctx->buffers.size() - 1);
    }
}

void *context_buffer_contents(Context *ctx, unsigned buffer_id) {
    require_context(ctx, "context_buffer_contents");
    id<MTLBuffer> buffer = resolve_buffer(ctx, buffer_id);
    return [buffer contents];
}

bool context_fill_buffer(Context *ctx, unsigned buffer_id,
                         unsigned long long offset, unsigned long long length,
                         unsigned char value, std::string *err) {
    require_context(ctx, "context_fill_buffer");
    if (length == 0) {
        return true;
    }
    @autoreleasepool {
        id<MTLBuffer> buffer = resolve_buffer(ctx, buffer_id);
        const unsigned long long buffer_length =
            static_cast<unsigned long long>([buffer length]);
        // Metal checks neither bound. A fill that runs past the end is dropped
        // and the command buffer still reports Completed, so a range error here
        // would leave the caller believing memory it never wrote is zero, which
        // is the exact failure this call exists to prevent.
        if (offset > buffer_length || length > buffer_length - offset) {
            set_err(err, "context_fill_buffer: range [" +
                             std::to_string(offset) + ", " +
                             std::to_string(offset + length) +
                             ") lies outside buffer " +
                             std::to_string(buffer_id) + " of " +
                             std::to_string(buffer_length) + " B");
            return false;
        }
        // The same alignment contract context_bind_buffer enforces, for the
        // same reason: every arena block starts on at least a 4-byte boundary,
        // and an offset that does not is a caller error worth naming rather
        // than a range Metal is documented to accept.
        if ((offset & 3ull) != 0ull) {
            set_err(err, "context_fill_buffer: offset " +
                             std::to_string(offset) +
                             " is not a multiple of 4");
            return false;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) {
            fatal("MTLCommandQueue::commandBuffer returned nil for a fill");
        }
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            fatal("MTLCommandBuffer::blitCommandEncoder returned nil");
        }
        [blit fillBuffer:buffer
                   range:NSMakeRange(static_cast<NSUInteger>(offset),
                                     static_cast<NSUInteger>(length))
                   value:value];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return finished_ok(cb, "buffer fill", err);
    }
}

unsigned context_begin_command_buffer(Context *ctx) {
    require_context(ctx, "context_begin_command_buffer");
    @autoreleasepool {
        unsigned index;
        if (!ctx->free_commands.empty()) {
            index = ctx->free_commands.back();
            ctx->free_commands.pop_back();
        } else {
            if (ctx->commands.size() >= kMaxCommandSlots) {
                fatal("more than " + std::to_string(kMaxCommandSlots) +
                      " command buffers are open at once; a committed "
                      "command buffer returns its slot, so this means they "
                      "are being begun and never committed");
            }
            ctx->commands.push_back(CommandSlot());
            index = static_cast<unsigned>(ctx->commands.size() - 1);
        }
        CommandSlot &slot = ctx->commands[index];
        slot.cb = [ctx->queue commandBuffer];
        if (!slot.cb) {
            fatal("MTLCommandQueue::commandBuffer returned nil");
        }
        // One encoder per command buffer. Plan Section 7a: 128 dispatches
        // through one command buffer and one encoder cost 5.27 us each,
        // against 100.62 us with a command buffer and a wait per dispatch.
        slot.enc = [slot.cb computeCommandEncoder];
        if (!slot.enc) {
            fatal("MTLCommandBuffer::computeCommandEncoder returned nil");
        }
        slot.open = true;
        return pack_cmd_id(index, slot.generation);
    }
}

void context_bind_buffer(Context *ctx, unsigned cmd, unsigned index,
                         unsigned buffer_id, unsigned long long offset) {
    require_context(ctx, "context_bind_buffer");
    if (index > kMaxBufferIndex) {
        fatal("buffer binding index " + std::to_string(index) +
              " is out of range 0.." + std::to_string(kMaxBufferIndex) +
              "; the runtime accepts index 31 in release with no exception "
              "while the shader compiler rejects it, so a binding there is "
              "unreachable from the kernel");
    }
    @autoreleasepool {
        CommandSlot &slot = resolve_command(ctx, cmd);
        id<MTLBuffer> buffer = resolve_buffer(ctx, buffer_id);
        const unsigned long long length =
            static_cast<unsigned long long>([buffer length]);
        if (offset >= length) {
            fatal("buffer " + std::to_string(buffer_id) + " offset " +
                  std::to_string(offset) + " is past its length of " +
                  std::to_string(length) + " B");
        }
        // A misaligned setBuffer offset is silently FLOORED to a multiple of
        // 4: offsets 1, 2 and 3 all read the value at offset 0, with status
        // Completed and no diagnostic. The arena allocator asserts natural
        // alignment per element type at allocation time; this is the second
        // half of that check, at the point the offset actually reaches Metal.
        if ((offset & 3ull) != 0ull) {
            fatal("buffer " + std::to_string(buffer_id) + " offset " +
                  std::to_string(offset) +
                  " is not a multiple of 4; Metal floors a misaligned offset "
                  "silently and the kernel then reads the wrong element");
        }
        [slot.enc setBuffer:buffer
                     offset:static_cast<NSUInteger>(offset)
                    atIndex:index];
    }
}

bool context_set_bytes(Context *ctx, unsigned cmd, unsigned index,
                       const void *data, size_t length, std::string *err) {
    require_context(ctx, "context_set_bytes");
    if (index > kMaxBufferIndex) {
        set_err(err, "context_set_bytes: binding index " +
                         std::to_string(index) + " is out of range 0.." +
                         std::to_string(kMaxBufferIndex));
        return false;
    }
    if (!data || length == 0) {
        set_err(err, "context_set_bytes: null or zero-length payload");
        return false;
    }
    // This check is the whole reason the wrapper exists. Exceeding the cap
    // kills the process with SIGABRT (exit 134) and prints nothing on stdout
    // or stderr, no Metal assertion text of any kind, so there is no way to
    // diagnose it after the fact. The cap is per argument, not a pool shared
    // across the encoder.
    if (length > kSetBytesCapBytes) {
        set_err(err,
                "context_set_bytes: payload of " + std::to_string(length) +
                    " B exceeds this device's per-argument setBytes cap of " +
                    std::to_string(kSetBytesCapBytes) +
                    " B (the PORTABLE contract is only " +
                    std::to_string(kSetBytesPortableContractBytes) +
                    " B; anything this large belongs in a buffer)");
        return false;
    }
    @autoreleasepool {
        CommandSlot &slot = resolve_command(ctx, cmd);
        [slot.enc setBytes:data length:length atIndex:index];
    }
    return true;
}

void context_dispatch(Context *ctx, unsigned cmd, unsigned pipeline,
                      unsigned grid_x, unsigned threadgroup_x) {
    require_context(ctx, "context_dispatch");
    @autoreleasepool {
        CommandSlot &slot = resolve_command(ctx, cmd);
        id<MTLComputePipelineState> pso = resolve_pipeline(ctx, pipeline);
        if (threadgroup_x == 0) {
            fatal("context_dispatch: threadgroup size of 0");
        }
        const unsigned tg_max =
            static_cast<unsigned>([pso maxTotalThreadsPerThreadgroup]);
        if (threadgroup_x > tg_max) {
            fatal("context_dispatch: threadgroup size " +
                  std::to_string(threadgroup_x) +
                  " exceeds this pipeline's maxTotalThreadsPerThreadgroup of " +
                  std::to_string(tg_max));
        }
        if (grid_x == 0) {
            // No work. Encoding zero threadgroups is not a useful command,
            // and an empty element list is an ordinary scene, not an error.
            return;
        }
        // dispatchThreadgroups with a ceil-div grid, matching the CUDA launch
        // shape, with the in-kernel `if (gid >= n) return;` guard doing the
        // trimming. Verified bit-identical to native dispatchThreads (0 of
        // 1000192 elements differing at n = 1000003), and it keeps every
        // threadgroup full size. That is the point: under dispatchThreads the
        // tail threadgroup is genuinely short AND [[threads_per_simdgroup]]
        // reports 32 inside a live-26-lane group, so a reduction
        // transliterated from CUDA would read garbage lanes there.
        const unsigned groups = (grid_x + threadgroup_x - 1u) / threadgroup_x;
        [slot.enc setComputePipelineState:pso];
        [slot.enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threadgroup_x, 1, 1)];
    }
}

bool context_dispatch_threadgroups(Context *ctx, unsigned cmd,
                                   unsigned pipeline, unsigned groups,
                                   unsigned threads_per_group,
                                   unsigned long long bytes,
                                   std::string *err) {
    require_context(ctx, "context_dispatch_threadgroups");
    if (threads_per_group == 0) {
        fatal("context_dispatch_threadgroups: threadgroup size of 0");
    }
    if (groups == 0) {
        // No work. An empty aggregate list is an ordinary scene, not an error.
        return true;
    }
    // Metal requires the threadgroup allocation to be a multiple of 16 B. Round
    // UP: a kernel asking for 18688 B gets 18688 here, and one asking for a
    // ragged size gets the next multiple, which is strictly more than it reads.
    const unsigned long long granularity = 16ull;
    const unsigned long long rounded =
        ((bytes + granularity - 1ull) / granularity) * granularity;
    const unsigned long long limit =
        static_cast<unsigned long long>([ctx->device maxThreadgroupMemoryLength]);
    if (rounded > limit) {
        if (err) {
            *err = "context_dispatch_threadgroups: " + std::to_string(rounded) +
                   " B of threadgroup memory exceeds this device's limit of " +
                   std::to_string(limit) + " B";
        }
        return false;
    }
    @autoreleasepool {
        CommandSlot &slot = resolve_command(ctx, cmd);
        id<MTLComputePipelineState> pso = resolve_pipeline(ctx, pipeline);
        const unsigned tg_max =
            static_cast<unsigned>([pso maxTotalThreadsPerThreadgroup]);
        if (threads_per_group > tg_max) {
            if (err) {
                *err = "context_dispatch_threadgroups: threadgroup size " +
                       std::to_string(threads_per_group) +
                       " exceeds this pipeline's maxTotalThreadsPerThreadgroup "
                       "of " +
                       std::to_string(tg_max);
            }
            return false;
        }
        [slot.enc setComputePipelineState:pso];
        [slot.enc setThreadgroupMemoryLength:static_cast<NSUInteger>(rounded)
                                     atIndex:0];
        [slot.enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads_per_group, 1, 1)];
    }
    return true;
}

bool context_commit_and_wait(Context *ctx, unsigned cmd, std::string *err) {
    require_context(ctx, "context_commit_and_wait");
    @autoreleasepool {
        CommandSlot &slot = resolve_command(ctx, cmd);
        const unsigned index = (cmd & kCmdIndexMask) - 1u;

        [slot.enc endEncoding];
        [slot.cb commit];
        // THE WAIT IS LOAD-BEARING BEYOND THIS CALL: it is what leaves no
        // device work in flight while caller code runs, which is what lets
        // be_host_ptr hand out an address into an allocation a dispatch reads.
        // Removing it requires setting kSynchronousExecution in
        // backend/backend.mm to false in the same change.
        [slot.cb waitUntilCompleted];

        const bool ok = finished_ok(slot.cb, "command buffer", err);
        retire_command(ctx, index);
        return ok;
    }
}

void context_abandon_command(Context *ctx, unsigned cmd) {
    require_context(ctx, "context_abandon_command");
    @autoreleasepool {
        CommandSlot &slot = resolve_command(ctx, cmd);
        const unsigned index = (cmd & kCmdIndexMask) - 1u;
        // The encoder is ended even though nothing is committed, because
        // dropping a command buffer whose encoder is still open is a Metal
        // API violation rather than a no-op. Nothing is submitted, so whatever
        // was encoded into this buffer never runs.
        [slot.enc endEncoding];
        retire_command(ctx, index);
    }
}

unsigned context_live_commands(Context *ctx) {
    require_context(ctx, "context_live_commands");
    // A retired slot is pushed onto the free list exactly once and popped
    // exactly once when it is reused, so the free list is never longer than
    // the table and the difference is the number of slots still open.
    return static_cast<unsigned>(ctx->commands.size() -
                                 ctx->free_commands.size());
}

}  // namespace metal_backend
