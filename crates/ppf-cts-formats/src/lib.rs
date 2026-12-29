// File: crates/ppf-cts-formats/src/lib.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Wire and persistence formats shared across the ppf-contact-solver
//! ecosystem.
//!
//! The solver, the server, `ppf-cts-core` and the PyO3 frontend bindings
//! take from here the names of the files they exchange and the records in
//! them. A CBOR record is wrapped in an [`Envelope`] so a reader with a
//! mismatched version can refuse it explicitly rather than misinterpret it.
//!
//! # Public surface
//!
//! - [`envelope`]: the [`Envelope`] container, [`FormatError`], and
//!   [`SCHEMA_VERSION`].
//! - [`status`]: the structured solver run-status record ([`status::RunStatus`])
//!   and its liveness [`status::lock`], the single source of truth for
//!   solver lifecycle and outcome.
//! - [`hold`]: the caller's side of the frame-step hold files.

pub mod envelope;
pub mod files;
pub mod hold;
pub mod statistics;
pub mod status;

pub use envelope::{Envelope, FormatError, SCHEMA_VERSION};

/// A digest of the sources this crate's formats and the parameter registry are
/// built from, computed by `build.rs`.
///
/// Two binaries reporting the same stamp were built from the same
/// `ppf-cts-formats` and `ppf-cts-core` sources, so the session one writes is
/// the session the other reads. The frontend compares the loaded Python
/// extension's stamp with a solver's `--probe` answer before a run takes its
/// solver from another backend's directory. `build.rs` says what is digested
/// and why a version number cannot stand in for it.
pub const SOURCE_STAMP: &str = env!("PPF_SOURCE_STAMP");
