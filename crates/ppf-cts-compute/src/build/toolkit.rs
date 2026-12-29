// File: crates/ppf-cts-compute/src/build/toolkit.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The CUDA toolkit probe shared by two build scripts. Included by
// `crates/ppf-cts-compute/build.rs` through `#[path]` and published to
// dependents as `ppf_cts_compute::build::toolkit`. Standard library only.

/// True when this machine can build the real CUDA backend, and therefore when a
/// default build on a non-macOS host will put `libppfbe_cuda` on the link line.
///
/// ONE COPY, used by this crate's build script (`#[path]` include) and by
/// `ppf-cts-solver/build.rs` (through the `build` module): the two scripts must
/// agree about whether that library exists, and a disagreement is an undefined
/// `be_open` at link. Windows exposes the toolkit via `CUDA_PATH`; a toolkit outside
/// `/usr/local/cuda` is named by `PPF_CUDA_ROOT`, the variable the CUDA recipe
/// compiles through; otherwise the recipe's own default root
/// `/usr/local/cuda/bin/nvcc` is asked, and `PATH` last. If one spelling
/// changes, the other has to change with it, and the symptom of a disagreement
/// is an undefined `be_open` at link.
///
/// ASKING `PATH` ALONE ANSWERS NO ON A MACHINE THAT BUILDS CUDA, which is why
/// the default root is consulted: `cuda/Makefile` compiles through
/// `$(PPF_CUDA_ROOT)/bin/nvcc` and never through `PATH`, and a provisioned
/// Linux host puts that toolkit's `bin` on the `PATH` of login shells only. The
/// solver's build script carries the measured case.
///
/// A set `PPF_CUDA_ROOT` answers yes without looking inside it. Naming a
/// toolkit root is a request for the CUDA backend, and the solver's build
/// script then fails by name when that root holds no `nvcc` of the pinned
/// release (`REQUIRED_CUDA_RELEASE` there), which says
/// more than quietly selecting another backend would.
pub fn cuda_toolkit_present() -> bool {
    if std::env::var("CUDA_PATH").map_or(false, |p| !p.trim().is_empty()) {
        return true;
    }
    if std::env::var("PPF_CUDA_ROOT").map_or(false, |p| !p.trim().is_empty()) {
        return true;
    }
    // The recipe's own default root. macOS is excluded because a default build
    // there is Metal: a CUDA toolkit under this path would take a Mac off its
    // own backend, and the automatic arm asks about CUDA first.
    if !cfg!(target_os = "macos") && std::path::Path::new("/usr/local/cuda/bin/nvcc").exists() {
        return true;
    }
    std::process::Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}
