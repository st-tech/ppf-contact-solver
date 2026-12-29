// File: diagnostics.cu
// Code: GitHub Copilot
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#include "diagnostics/diagnostics.hpp"

#include "../hip_utils.hpp"

#include <cstring>

namespace diagnostics {

Channel global_channel;

bool create(Channel *out, std::string *error) {
    if (!out) {
        if (error) {
            *error = "diagnostic channel needs an output";
        }
        return false;
    }
    const size_t bytes = sizeof(Header) + sizeof(BeDiagRecord);
    // MAPPED HOST MEMORY, so the per-boundary drain is a host read rather than
    // a device-to-host copy. See the Channel comment for why this costs nothing
    // on the hot path.
    void *host = nullptr;
    const hipError_t host_code =
        hipHostMalloc(&host, bytes, hipHostMallocMapped);
    if (host_code != hipSuccess) {
        if (error) {
            *error = std::string("the diagnostic channel could not be mapped: ") +
                     hipGetErrorString(host_code);
        }
        return false;
    }
    void *device = nullptr;
    const hipError_t map_code = hipHostGetDevicePointer(&device, host, 0);
    if (map_code != hipSuccess) {
        hipHostFree(host);
        if (error) {
            *error =
                std::string("the diagnostic channel has no device pointer: ") +
                hipGetErrorString(map_code);
        }
        return false;
    }
    out->host_base = static_cast<unsigned char *>(host);
    out->device_base = static_cast<unsigned char *>(device);
    out->bytes = bytes;
    // THE WHOLE ALLOCATION STARTS ZEROED, record included: `reset` clears only
    // the header, so the record is never cleared again and a reader must not be
    // handed whatever the allocator happened to return.
    std::memset(out->host_base, 0, bytes);
    reset(*out);
    return true;
}

void destroy(Channel *channel) {
    if (!channel || channel->host_base == nullptr) {
        return;
    }
    HIP_HANDLE_ERROR(hipHostFree(channel->host_base));
    channel->host_base = nullptr;
    channel->device_base = nullptr;
    channel->bytes = 0;
}

void reset(const Channel &channel) {
    if (channel.host_base == nullptr) {
        return;
    }
    // A PLAIN HOST STORE. These pages are mapped, so clearing the header is not
    // a memset the device has to be told about.
    std::memset(channel.host_base, 0, sizeof(Header));
}

bool read(const Channel &channel, Readback *out, std::string *error) {
    if (!out) {
        if (error) {
            *error = "diagnostic readback output is null";
        }
        return false;
    }
    // A HOST READ OF MAPPED PAGES, NOT A TRANSFER. This runs once per boundary
    // whether or not a kernel recorded anything; out of device memory it cost a
    // copy of the whole channel every time (measured on `drape` at 3 frames as
    // 8,277 copies, roughly 85 percent of every device-to-host memcpy the
    // process issued), and nothing is copied now.
    if (channel.host_base == nullptr) {
        if (error) {
            *error = "the diagnostic channel was not created";
        }
        return false;
    }
    Header header{};
    std::memcpy(&header, channel.host_base, sizeof(header));
    if ((header.assert_claim == 0) != (header.assert_ready == 0)) {
        if (error) {
            *error = "diagnostic assert claim/ready accounting is inconsistent";
        }
        return false;
    }
    out->assert_hit = header.assert_ready != 0;
    out->fail_count = header.fail_count;
    // THE RECORD IS READ IN PLACE. It is in mapped host memory, so there is
    // nothing to copy in.
    out->assert_record = *reinterpret_cast<const BeDiagRecord *>(
        channel.host_base + sizeof(Header));
    return true;
}

bool create_global(std::string *error) {
    if (global_channel.host_base != nullptr) {
        if (error) {
            *error = "global diagnostic channel was created twice";
        }
        return false;
    }
    if (!create(&global_channel, error)) {
        return false;
    }
    return true;
}

const Channel &global() { return global_channel; }

// THE FILE TABLE, which is what turns a device report's id back into a path.
//
// A device record cannot carry a string, so a `DIAG_ASSERT` site records
// `file_id(__FILE__)`. A hash is not reversible, so without this the host
// prints the number and the reader has to find the failing check by hand,
// which is most of what the report exists to give them.
//
// The rows are GENERATED, one per neutral source, by the same function that
// writes each rendering's `#line` directive, so the string hashed here and the
// string `__FILE__` expands to there cannot drift apart.
namespace {
struct DiagFile {
    // TWO IDS, because the two backends disagree about what `__FILE__` is. A
    // rendering's `#line` directive names the neutral source absolutely, which
    // is what nvcc sees; the ROCm recipe compiles with
    // `-fmacro-prefix-map=<kernel root>/=` and sees the path relative to that
    // root. The row carries the hash of each so it serves either.
    unsigned absolute_id;
    unsigned relative_id;
    const char *path;
};
const DiagFile kDiagFiles[] = {
#include "diag_files.inc"   // generated; $(KERNELGEN_DIR) is on the include path
};
}  // namespace

const char *file_path(unsigned id) {
    for (const DiagFile &row : kDiagFiles) {
        if (row.absolute_id == id || row.relative_id == id) {
            return row.path;
        }
    }
    // NOT A GUESS. An id this library did not compile in belongs to a file it
    // does not carry, and inventing a plausible path would put the wrong source
    // in a report that exists to name the right one.
    return nullptr;
}


// THE CHANNEL PROVES ITSELF, on the device, when asked to. The CUDA twin
// carries the reasoning in full; the short version is that every other check of
// this channel reads code, and neither defect it exists to catch was visible to
// any build or any gate. A private channel drained instead of the global one is
// green everywhere, and an unattached one is green until the first check fires
// and then is an illegal address naming no cause.
//
// Spelled the way every generated entry point is spelled: the channel crosses
// as a `Channel` through `DIAG_ARG` and is bound on the device with
// `DIAG_BIND`, so this exercises the path a kernel takes rather than one of its
// own.
namespace {
__global__ void selftest_kernel(DIAG_ARG) {
    DiagHandle diag = DIAG_BIND(0);
    DIAG_ASSERT4(diag, false, 1.0f, 2.0f, 3.0f, 4.0f);
}
}  // namespace

bool selftest_global(std::string *error) {
    if (global_channel.device_base == nullptr) {
        if (error) {
            *error = "no diagnostic channel is attached, so a failed device "
                     "check would be recorded nowhere";
        }
        return false;
    }
    reset(global_channel);
    selftest_kernel<<<1, 1>>>(global_channel);
    const hipError_t launched = hipDeviceSynchronize();
    if (launched != hipSuccess) {
        if (error) {
            *error = std::string("a deliberately failing device check was not "
                                 "survivable: ") +
                     hipGetErrorString(launched);
        }
        return false;
    }
    Readback seen;
    if (!read(global_channel, &seen, error)) {
        return false;
    }
    // Left clean for the run that follows, whichever way this went.
    reset(global_channel);
    if (!seen.assert_hit || seen.fail_count != 1) {
        if (error) {
            *error = "a deliberately failing device check did not reach the "
                     "host: the channel the kernels write is not the channel "
                     "the host reads";
        }
        return false;
    }
    return true;
}

} // namespace diagnostics
