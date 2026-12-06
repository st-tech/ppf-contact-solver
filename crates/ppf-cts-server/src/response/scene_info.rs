// File: crates/ppf-cts-server/src/response/scene_info.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Read `<root>/scene_info.json` (written by the build worker) and
// merge dynamic rows derived from `<root>/session/output/`.

use std::path::{Path, PathBuf};

use serde_json::Value;

use ppf_cts_core::datamodel::scene::fmt_thousands;
use ppf_cts_core::datamodel::{list_saved_states, list_vertex_frames};
use ppf_cts_formats::files::{session_output_dir, SCENE_INFO_JSON};

/// Read `<root>/scene_info.json` and merge two dynamic rows:
///   * "Simulated Frames" = count(<output>/vert_*.bin)
///   * "Last Saved"       = max index in state_<N>.bin.gz, "None" if absent
///
/// Returns `Ok(None)` when the file is missing (a project not built yet): the
/// caller omits the `scene_info` field and the addon panel hides the box. A
/// file that cannot be read, is not JSON, or is not an object is an error the
/// caller reports in the answer.
pub fn load_scene_info(root: &str) -> Result<Option<Value>, String> {
    let scene_info_path = PathBuf::from(root).join(SCENE_INFO_JSON);
    let text = match ppf_cts_disk::read_to_string(&scene_info_path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", scene_info_path.display())),
    };
    let mut v: Value = serde_json::from_str(&text)
        .map_err(|e| format!("malformed {}: {e}", scene_info_path.display()))?;
    {
        let obj = v
            .as_object_mut()
            .ok_or_else(|| format!("{} is not an object", scene_info_path.display()))?;
        let output_dir = session_output_dir(&PathBuf::from(root));
        let (simulated, last_saved) = scan_output_progress(&output_dir);
        obj.insert(
            "Simulated Frames".into(),
            Value::String(fmt_thousands(simulated)),
        );
        obj.insert(
            "Last Saved".into(),
            Value::String(match last_saved {
                // Comma-group like "Simulated Frames" and "Total Frames"
                // so all three count rows share one display convention.
                // The cast is safe for realistic frame counts.
                Some(n) => fmt_thousands(n as usize),
                None => "None".to_string(),
            }),
        );
    }
    Ok(Some(v))
}

/// Return `(simulated_frames, last_saved)` for an `<output>` dir.
///
/// `simulated_frames` is the count of `vert_<N>.bin` files;
/// `last_saved` is the max N across `state_<N>.bin.gz` checkpoints,
/// or `None` when no checkpoint exists yet. The solver writes
/// `state_<N>.bin.gz` (gzipped resume points) at every auto-save and
/// on save-and-quit, so that's what "Last Saved" must reflect.
pub fn scan_output_progress(output_dir: &Path) -> (usize, Option<u64>) {
    let verts = list_vertex_frames(output_dir).len();
    let last_saved = list_saved_states(output_dir).into_iter().max();
    (verts, last_saved)
}

/// Return the full ascending list of saved-checkpoint frames for `root`.
///
/// Each entry is the `N` of a `state_<N>.bin.gz` checkpoint under
/// `<root>/session/output/`. The Resume dialog uses this list to offer
/// every frame the solver can resume from. Returns an empty vec when no
/// checkpoint exists yet (or the output dir is missing).
pub fn list_saved_state_frames(root: &str) -> Vec<u64> {
    let output_dir = session_output_dir(&PathBuf::from(root));
    let mut frames = list_saved_states(&output_dir);
    frames.sort_unstable();
    frames
}
