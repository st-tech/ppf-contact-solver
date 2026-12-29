// File: crates/ppf-cts-core/src/datamodel/scene.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Helpers behind the Python frontend's `Scene` and `Object` builder
// methods. Each function takes raw data and returns a validated outcome,
// so the Python wrappers can replace their loop bodies with a single Rust
// call. The validators live in `datamodel::validators`.

/// Decode `"x"`/`"y"`/`"z"` (case-insensitive) into 0/1/2.
pub fn axis_letter_to_index(axis: &str) -> Result<usize, String> {
    match axis.to_ascii_lowercase().as_str() {
        "x" => Ok(0),
        "y" => Ok(1),
        "z" => Ok(2),
        other => Err(format!("invalid axis: {other}")),
    }
}

/// Reduce a per-object min/max stream into a scalar bound.
/// `kind = MinMax::Min` keeps the smaller of `(running, candidate)`;
/// `MinMax::Max` keeps the larger. Empty input returns the appropriate
/// infinity.
#[derive(Debug, Clone, Copy)]
pub enum MinMax {
    Min,
    Max,
}

pub fn reduce_axis_bound(stream: impl IntoIterator<Item = f64>, kind: MinMax) -> f64 {
    let init = match kind {
        MinMax::Min => f64::INFINITY,
        MinMax::Max => f64::NEG_INFINITY,
    };
    stream.into_iter().fold(init, |acc, v| match kind {
        MinMax::Min => acc.min(v),
        MinMax::Max => acc.max(v),
    })
}

/// Decide whether the dynamic-color string is supported (only `"area"`
/// is accepted today).
pub fn is_supported_dyn_color(name: &str) -> bool {
    matches!(name, "area")
}

/// Resolve a `move_by` keyframe arithmetic for a wall: take the
/// previous position, add the delta. Returns the new absolute position.
pub fn wall_move_by_position(prev_position: [f64; 3], delta: [f64; 3]) -> [f64; 3] {
    [
        prev_position[0] + delta[0],
        prev_position[1] + delta[1],
        prev_position[2] + delta[2],
    ]
}

/// Resolve a `move_by` keyframe for a sphere: position is `prev + delta`,
/// radius is reused from the previous entry.
pub fn sphere_move_by_entry(
    prev_position: [f64; 3],
    prev_radius: f64,
    delta: [f64; 3],
) -> ([f64; 3], f64) {
    (wall_move_by_position(prev_position, delta), prev_radius)
}

/// Format an integer with thousand separators (`12345 -> "12,345"`).
pub fn fmt_thousands(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(*b as char);
    }
    out
}

/// Build the structured count map that `FixedScene.report` displays.
/// Each entry is `(label, count)`; entries with `count == 0` are
/// omitted to match the Python behavior. Counts are returned as
/// thousand-separator strings (`"1,234"`).
///
/// Inputs are the various structural lengths the Python `report`
/// reads off of `FixedScene` instance state.
pub fn fixed_scene_report_entries(
    n_vert: usize,
    n_rod: usize,
    n_tri: usize,
    n_tet: usize,
    n_pin: usize,
    n_static_vert: usize,
    n_static_tri: usize,
    n_stitch_ind: usize,
    n_stitch_w: usize,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::with_capacity(7);
    // Always emit #vert (Python source emits unconditionally).
    out.push(("#vert".to_string(), fmt_thousands(n_vert)));
    if n_rod > 0 {
        out.push(("#rod".to_string(), fmt_thousands(n_rod)));
    }
    if n_tri > 0 {
        out.push(("#tri".to_string(), fmt_thousands(n_tri)));
    }
    if n_tet > 0 {
        out.push(("#tet".to_string(), fmt_thousands(n_tet)));
    }
    if n_pin > 0 {
        out.push(("#pin".to_string(), fmt_thousands(n_pin)));
    }
    if n_static_vert > 0 && n_static_tri > 0 {
        out.push(("#static_vert".to_string(), fmt_thousands(n_static_vert)));
        out.push(("#static_tri".to_string(), fmt_thousands(n_static_tri)));
    }
    if n_stitch_ind > 0 && n_stitch_w > 0 {
        out.push(("#stitch_ind".to_string(), fmt_thousands(n_stitch_ind)));
    }
    out
}

/// Velocity schedule arithmetic: choose between setting the
/// instantaneous initial velocity (when `t <= 0.0`) or appending a
/// timed override. Returns `(replace_initial, [u, v, w])` where the
/// caller updates `self._velocity` in-place when `replace_initial` is
/// true and otherwise appends `(t, [u, v, w])` to the schedule.
pub fn classify_velocity_entry(
    u: f64,
    v: f64,
    w: f64,
    t: f64,
) -> (bool, [f64; 3]) {
    let replace = t <= 0.0;
    (replace, [u, v, w])
}

#[cfg(test)]
mod helper_tests {
    use super::*;

    #[test]
    fn axis_letter_decode() {
        assert_eq!(axis_letter_to_index("x").unwrap(), 0);
        assert_eq!(axis_letter_to_index("Y").unwrap(), 1);
        assert_eq!(axis_letter_to_index("z").unwrap(), 2);
        assert!(axis_letter_to_index("w").is_err());
    }

    #[test]
    fn reduce_axis_bound_min_max() {
        let xs = [3.0, 1.5, 4.2, -2.0];
        assert_eq!(reduce_axis_bound(xs, MinMax::Min), -2.0);
        assert_eq!(reduce_axis_bound(xs, MinMax::Max), 4.2);
        let empty: [f64; 0] = [];
        assert!(reduce_axis_bound(empty, MinMax::Min).is_infinite());
    }

    #[test]
    fn dyn_color_supported_set() {
        assert!(is_supported_dyn_color("area"));
        assert!(!is_supported_dyn_color("strain"));
    }

    #[test]
    fn wall_move_by_arith() {
        let p = wall_move_by_position([1.0, 2.0, 3.0], [0.5, -0.5, 0.0]);
        assert_eq!(p, [1.5, 1.5, 3.0]);
    }

    #[test]
    fn sphere_move_by_keeps_radius() {
        let (pos, r) = sphere_move_by_entry([0.0, 0.0, 0.0], 0.5, [1.0, 0.0, 0.0]);
        assert_eq!(pos, [1.0, 0.0, 0.0]);
        assert_eq!(r, 0.5);
    }

    #[test]
    fn report_entries_omit_zero() {
        let r = fixed_scene_report_entries(1500, 0, 200, 0, 0, 0, 0, 0, 0);
        let map: std::collections::HashMap<_, _> = r.iter().cloned().collect();
        assert_eq!(map["#vert"], "1,500");
        assert_eq!(map["#tri"], "200");
        assert!(!map.contains_key("#rod"));
        assert!(!map.contains_key("#tet"));
        assert!(!map.contains_key("#pin"));
        assert!(!map.contains_key("#static_vert"));
        assert!(!map.contains_key("#stitch_ind"));
    }

    #[test]
    fn report_entries_with_static_and_stitch() {
        let r = fixed_scene_report_entries(10, 0, 0, 0, 0, 5, 4, 3, 3);
        let map: std::collections::HashMap<_, _> = r.iter().cloned().collect();
        assert_eq!(map["#vert"], "10");
        assert_eq!(map["#static_vert"], "5");
        assert_eq!(map["#static_tri"], "4");
        assert_eq!(map["#stitch_ind"], "3");
    }

    #[test]
    fn report_entries_thousands_format() {
        let r = fixed_scene_report_entries(1_234_567, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!(r[0].1, "1,234,567");
    }

    #[test]
    fn classify_velocity_entry_branches() {
        let (replace, vel) = classify_velocity_entry(0.0, -5.0, 0.0, 0.0);
        assert!(replace);
        assert_eq!(vel, [0.0, -5.0, 0.0]);

        let (replace, vel) = classify_velocity_entry(1.0, 2.0, 3.0, 0.5);
        assert!(!replace);
        assert_eq!(vel, [1.0, 2.0, 3.0]);
    }
}

