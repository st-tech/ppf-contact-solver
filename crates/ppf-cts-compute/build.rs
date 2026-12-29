// File: crates/ppf-cts-compute/build.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Decides whether `src/abi.rs` compiles its extern block (`backend_abi`) and,
// on Windows, puts the backend's import library on the link line. It compiles
// nothing.

// A build script runs on the build machine and is never part of a distribution,
// so it reads the source tree directly (clippy.toml).
#![allow(clippy::disallowed_methods)]

#[path = "src/build/toolkit.rs"]
mod toolkit;
use toolkit::cuda_toolkit_present;

fn main() {
    // Nothing under `src` decides this script's output, so nothing is watched:
    // an unconditional rerun-if-changed on a path cargo would not otherwise
    // consult marks the crate dirty on every build for no reason.
    println!("cargo:rerun-if-changed=build.rs");

    // Whether a library implementing `kernels/seam/backend_abi.h` is on
    // this build's link line, which is what decides whether `src/abi.rs`
    // compiles its extern block. Without it the block is compiled only by this
    // crate's own test build, where its test double defines the symbols in
    // Rust.
    println!("cargo:rustc-check-cfg=cfg(backend_abi)");
    // A plain `cargo build --release` names no feature and still links such a
    // library: the CUDA and Metal backends are reached ONLY through this ABI.
    // A feature cannot say that, because cargo resolves the dependency graph
    // before any build script runs, and this script runs BEFORE the dependent's
    // own, so it cannot be told either. What it can do is ask the same question
    // the dependent's build script asks, which is the one below: is a CUDA
    // toolkit present, since that is what decides whether `libppfbe_cuda` gets
    // built and linked.
    //
    // `host-only` IS THE OPT-OUT AND IT IS REQUIRED, not a convenience. A CPU
    // build on a CUDA host links no `be_*` library at all, so the probe alone
    // would compile the block into a binary with nothing to resolve it, which
    // would fail the link on undefined `be_*` symbols. The CPU backend
    // turns `host-only` on, and features being additive is what makes that
    // reliable: nothing else can turn it off again.
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=PPF_CUDA_ROOT");
    let host_only = std::env::var_os("CARGO_FEATURE_HOST_ONLY").is_some();
    // BOTH REAL BACKENDS REACH THE DRIVER THROUGH THIS BLOCK NOW, so the probe
    // asks about both. macOS builds Metal, which links `libppfbe_metal`; a host
    // with a CUDA toolkit builds CUDA, which links `libppfbe_cuda`. The
    // question is the same one either way: will a library exporting `be_*` be
    // on this binary's link line.
    let macos = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    // A ROCm build links `libppfbe_rocm`, which exports the same `be_*` surface,
    // so the extern block in `src/abi.rs` must be compiled for it too. It is a
    // FEATURE rather than a host probe on purpose: the dev fleet carries a ROCm
    // SDK beside a CUDA toolkit, so probing would turn this on for every build
    // on those machines.
    let rocm = std::env::var_os("CARGO_FEATURE_ROCM").is_some();
    let backend_abi = rocm || (!host_only && (macos || cuda_toolkit_present()));
    if backend_abi {
        println!("cargo:rustc-cfg=backend_abi");
    }

    // WINDOWS ONLY, AND FOR THE BUILD-SCRIPT LINK RATHER THAN THE FINAL BINARY.
    //
    // When `backend_abi` is on, `src/abi.rs` compiles the extern block, so
    // `AbiDevice`'s methods reference `be_*`. A dependent that names this crate
    // in `[build-dependencies]` (ppf-cts-solver does, for the transcompiler)
    // links that code into its BUILD SCRIPT executable. On Unix the reference is
    // dropped as unreachable and the build-script link is clean with nothing on
    // the line; MSVC keeps it, so the build-script link fails on undefined
    // `be_*` before the build script ever runs to emit the flags the FINAL
    // binary needs.
    //
    // A dependency's `rustc-link-lib` DOES reach a build script that links it
    // (unlike `rustc-link-arg`, and unlike the final-binary case this crate
    // deliberately leaves to the dependent), so naming the library here resolves
    // those `be_*` at the build-script link. This is possible on Windows and not
    // on Unix for one reason: build-win-native/build.bat builds the backend DLL
    // (and its import lib) BEFORE it runs cargo, so the library already exists
    // when the build script links, whereas the Unix build builds it later inside
    // the dependent's own build script. The path matches where build.bat writes
    // it: <this crate>/cuda/build/lib. The final binary gets the same library
    // from the dependent's build script; a second mention here is harmless.
    //
    // AND WHICH LIBRARY IT IS DEPENDS ON THE BACKEND, which the paragraph above
    // was written before ROCm existed and so did not say. A `--features rocm`
    // build links `libppfbe_rocm` out of this crate's `rocm/build/lib`, and
    // naming the CUDA import library instead fails the BUILD-SCRIPT link with
    // `LNK1181: cannot open input file 'libsimbackend_cuda.lib'` on any machine
    // that has not also built the CUDA backend in the same tree. The message
    // names a CUDA artifact during a ROCm build, which reads as a stray CUDA
    // dependency rather than as this line.
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if backend_abi && windows {
        let manifest = std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR for every build script");
        let (backend_dir, import_lib) = if rocm {
            ("rocm", "libppfbe_rocm")
        } else {
            ("cuda", "libsimbackend_cuda")
        };
        let lib_dir = format!("{manifest}\\{backend_dir}\\build\\lib");
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=dylib={import_lib}");
    }
}
