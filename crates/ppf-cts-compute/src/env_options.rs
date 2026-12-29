// File: crates/ppf-cts-compute/src/env_options.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! Every environment variable this crate's Rust host reads at run time, in one
//! place.
//!
//! No other file of the library calls `std::env::var` or `var_os`
//! (`.github/workflows/scripts/check-env-reads.py` enforces it). A variable
//! that no script, workflow, test, tool or doc sets does not belong here:
//! delete the read and the branch behind it.
//!
//! It reads none at run time.
//!
//! The build-time variables are read by the build-script API, which is
//! another compilation (`build.rs` and the `build` feature), and nowhere else:
//!
//! | variable | meaning |
//! |---|---|
//! | `PPF_HOST_BASELINE` | the ISA baseline the host kernels compile for (`cpu/recipe.rs`) |
//! | `CUDA_PATH` | a CUDA toolkit root, as Windows names it (`src/build/toolkit.rs`) |
//! | `PPF_CUDA_ROOT` | a CUDA toolkit outside `/usr/local/cuda` (`src/build/toolkit.rs`) |
