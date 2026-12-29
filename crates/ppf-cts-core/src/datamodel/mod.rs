// File: crates/ppf-cts-core/src/datamodel/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// In-memory data model for the migration. Mirrors the *user-facing*
// shape of the original `frontend/_param_.py`, what a notebook caller sees
// through `app.session.param.set(...)`.
//
// These types are the foundation the decoder, scene, and session
// modules build on. Wire-format types live in `ppf-cts-formats`;
// this module is in-memory only.

pub mod app;
pub mod decoder;
pub mod easing;
pub mod elastic_model;
pub mod interp_consts;
pub mod mesh;
pub mod object;
pub mod param_manager;
pub mod params;
pub mod pin_apply;
pub mod quat;
pub mod scene;
pub mod session;
pub mod validators;

pub use app::compose_data_dir;
pub use session::{list_saved_states, list_vertex_frames, project_resumable};
