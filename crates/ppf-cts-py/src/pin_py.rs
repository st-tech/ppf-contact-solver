// File: crates/ppf-cts-py/src/pin_py.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The argument checks of the frontend's `PinHolder`
// (frontend/_scene_pin_.py), which calls them before it records an operation
// on its own Python `PinData`. The Python dataclass is the only copy of the
// pin and the sole source for the FixedScene export; this class holds just the
// pinned vertex count the `delta_pos` and `target_pos` shapes are checked
// against.

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};

/// Allowed transition strings. Mirrors Python's `interp` setter, which
/// silently accepts any string but only `"linear"`, `"smooth"`, and
/// `"bezier"` produce non-linear easing in `_eased_progress`.
fn validate_transition(transition: &str) -> PyResult<()> {
    match transition {
        "linear" | "smooth" | "bezier" => Ok(()),
        other => Err(PyValueError::new_err(format!(
            "transition must be one of 'linear', 'smooth', 'bezier' (got '{other}')"
        ))),
    }
}

/// Check a Python `bezier_handles` argument: `None`, or a 2-tuple of
/// 2-tuples of floats, `((p1x, p1y), (p2x, p2y))`.
fn check_bezier_handles(handles: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let Some(h) = handles else { return Ok(()) };
    if h.is_none() {
        return Ok(());
    }
    h.extract::<((f64, f64), (f64, f64))>().map_err(|_| {
        PyValueError::new_err(
            "bezier_handles must be ((p1x, p1y), (p2x, p2y)) or None",
        )
    })?;
    Ok(())
}

fn check_vec3(arr: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if let Ok(v) = arr.extract::<Vec<f64>>() {
        if v.len() == 3 {
            return Ok(());
        }
    }
    if let Ok(a) = arr.extract::<PyReadonlyArray1<f64>>() {
        let s = a.as_slice().map_err(|_| {
            PyValueError::new_err(format!("{name} must be a contiguous length-3 array"))
        })?;
        if s.len() == 3 {
            return Ok(());
        }
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a length-3 sequence",
    )))
}

/// Check a `delta_pos` argument: a single 3-vector, or `(N, 3)` rows where
/// `N` is 1 or the pin's vertex count.
fn check_move_by_delta(delta: &Bound<'_, PyAny>, n_pin_verts: usize) -> PyResult<()> {
    if check_vec3(delta, "delta_pos").is_ok() {
        return Ok(());
    }
    // Per-vertex (N, 3) array.
    if let Ok(arr2) = delta.extract::<PyReadonlyArray2<f64>>() {
        let shape = arr2.shape();
        if shape.len() != 2 || shape[1] != 3 {
            return Err(PyException::new_err(
                "delta_pos must reshape into (N, 3)",
            ));
        }
        let nrows = shape[0];
        if nrows != 1 && nrows != n_pin_verts {
            return Err(PyException::new_err(
                "delta_pos must have the same length as pin",
            ));
        }
        return Ok(());
    }
    // Fallback: a python list-of-lists.
    if let Ok(list) = delta.cast::<PyList>() {
        for item in list.iter() {
            let row: Vec<f64> = item.extract().map_err(|_| {
                PyException::new_err("delta_pos rows must be length-3 sequences")
            })?;
            if row.len() != 3 {
                return Err(PyException::new_err(
                    "delta_pos rows must be length-3 sequences",
                ));
            }
        }
        if list.is_empty() {
            return Err(PyException::new_err("delta_pos cannot be empty"));
        }
        if list.len() != 1 && list.len() != n_pin_verts {
            return Err(PyException::new_err(
                "delta_pos must have the same length as pin",
            ));
        }
        return Ok(());
    }
    Err(PyException::new_err(
        "delta_pos must be a length-3 sequence or an (N, 3) array",
    ))
}

/// Check a `target_pos` argument (already resolved by Python to
/// `(N_pin, 3)` because the singleton-target case needs `obj.position`).
fn check_move_to_target(target: &Bound<'_, PyAny>, n_pin_verts: usize) -> PyResult<()> {
    if let Ok(arr2) = target.extract::<PyReadonlyArray2<f64>>() {
        let shape = arr2.shape();
        if shape.len() != 2 || shape[1] != 3 {
            return Err(PyException::new_err(
                "target_pos must reshape into (N, 3)",
            ));
        }
        if shape[0] != n_pin_verts {
            return Err(PyException::new_err(
                "target_pos must have the same length as pin",
            ));
        }
        return Ok(());
    }
    if let Ok(list) = target.cast::<PyList>() {
        for item in list.iter() {
            let row: Vec<f64> = item.extract().map_err(|_| {
                PyException::new_err("target_pos rows must be length-3 sequences")
            })?;
            if row.len() != 3 {
                return Err(PyException::new_err(
                    "target_pos rows must be length-3 sequences",
                ));
            }
        }
        if list.len() != n_pin_verts {
            return Err(PyException::new_err(
                "target_pos must have the same length as pin",
            ));
        }
        return Ok(());
    }
    Err(PyException::new_err(
        "target_pos must be a list or numpy array of (N, 3)",
    ))
}

fn check_center_mode(s: &str) -> PyResult<()> {
    match s {
        "absolute" | "centroid" | "relative" => Ok(()),
        other => Err(PyValueError::new_err(format!(
            "center_mode must be 'absolute' or 'centroid' (got '{other}')"
        ))),
    }
}

/// The checking half of `frontend/_scene_pin_.py::PinHolder`.
#[pyclass(name = "PinHolder", module = "_ppf_cts_py")]
pub struct PinHolder {
    n_pin_verts: usize,
}

#[pymethods]
impl PinHolder {
    /// `indices` is the list of pinned local vertex indices.
    #[new]
    fn new(indices: Vec<i32>) -> Self {
        Self {
            n_pin_verts: indices.len(),
        }
    }

    /// Check a default transition.
    fn interp<'py>(
        slf: PyRefMut<'py, Self>,
        transition: &str,
    ) -> PyResult<PyRefMut<'py, Self>> {
        validate_transition(transition)?;
        Ok(slf)
    }

    /// Check an unpin time (must be non-negative).
    fn unpin<'py>(
        slf: PyRefMut<'py, Self>,
        time: f64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if time < 0.0 {
            return Err(PyException::new_err("unpin time must be non-negative"));
        }
        Ok(slf)
    }

    fn pull<'py>(
        slf: PyRefMut<'py, Self>,
        strength: f64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        // The extraction to `f64` is the whole check.
        let _ = strength;
        Ok(slf)
    }

    /// Check a pin group name. The solver gathers the vertices of every
    /// holder sharing an id into one torque group, and it reads an absent id
    /// as the empty string, so an empty id would put this holder in the same
    /// group as every other holder that has none.
    fn set_pin_group_id<'py>(
        slf: PyRefMut<'py, Self>,
        pin_group_id: String,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if pin_group_id.is_empty() {
            return Err(PyValueError::new_err("pin_group_id must not be empty"));
        }
        Ok(slf)
    }

    /// Check a `MoveBy` operation. `delta_pos` may be a length-3
    /// sequence or an (N, 3) array, where N matches the pin's vertex
    /// count.
    #[pyo3(signature = (delta_pos, t_start=0.0, t_end=1.0, transition=None, bezier_handles=None))]
    fn move_by<'py>(
        slf: PyRefMut<'py, Self>,
        delta_pos: &Bound<'_, PyAny>,
        t_start: f64,
        t_end: f64,
        transition: Option<&str>,
        bezier_handles: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if t_end <= t_start {
            return Err(PyException::new_err("t_end must be greater than t_start"));
        }
        check_move_by_delta(delta_pos, slf.n_pin_verts)?;
        if let Some(t) = transition {
            validate_transition(t)?;
        }
        check_bezier_handles(bezier_handles)?;
        Ok(slf)
    }

    /// Check a `MoveTo` operation. `target_pos` must already be
    /// resolved to `(N_pin, 3)` by the Python caller (the singleton
    /// case needs `obj.position`, which lives on the Python side).
    #[pyo3(signature = (target_pos, t_start=0.0, t_end=1.0, transition=None, bezier_handles=None))]
    fn move_to<'py>(
        slf: PyRefMut<'py, Self>,
        target_pos: &Bound<'_, PyAny>,
        t_start: f64,
        t_end: f64,
        transition: Option<&str>,
        bezier_handles: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if t_end <= t_start {
            return Err(PyException::new_err("t_end must be greater than t_start"));
        }
        check_move_to_target(target_pos, slf.n_pin_verts)?;
        if let Some(t) = transition {
            validate_transition(t)?;
        }
        check_bezier_handles(bezier_handles)?;
        Ok(slf)
    }

    /// Check a `Spin` operation.
    #[pyo3(signature = (
        center=None, axis=None, angular_velocity=360.0,
        t_start=0.0, t_end=f64::INFINITY, center_mode="absolute"
    ))]
    fn spin<'py>(
        slf: PyRefMut<'py, Self>,
        center: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
        angular_velocity: f64,
        t_start: f64,
        t_end: f64,
        center_mode: &str,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if let Some(c) = center {
            check_vec3(c, "center")?;
        }
        if let Some(a) = axis {
            check_vec3(a, "axis")?;
        }
        check_center_mode(center_mode)?;
        // Extraction is the whole check for these.
        let _ = (angular_velocity, t_start, t_end);
        Ok(slf)
    }

    /// Check a `Scale` operation.
    #[pyo3(signature = (
        scale, t_start=0.0, t_end=1.0,
        center=None, center_mode="absolute"
    ))]
    fn scale<'py>(
        slf: PyRefMut<'py, Self>,
        scale: f64,
        t_start: f64,
        t_end: f64,
        center: Option<&Bound<'_, PyAny>>,
        center_mode: &str,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if let Some(c) = center {
            check_vec3(c, "center")?;
        }
        check_center_mode(center_mode)?;
        // Extraction is the whole check for these.
        let _ = (scale, t_start, t_end);
        Ok(slf)
    }

    /// Check a `Torque` operation's argument types.
    #[pyo3(signature = (
        magnitude=1.0, axis_component=2, hint_vertex=-1,
        t_start=0.0, t_end=f64::INFINITY
    ))]
    fn torque<'py>(
        slf: PyRefMut<'py, Self>,
        magnitude: f64,
        axis_component: i32,
        hint_vertex: i32,
        t_start: f64,
        t_end: f64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let _ = (magnitude, axis_component, hint_vertex, t_start, t_end);
        Ok(slf)
    }

    /// Check a `TransformKeyframe` operation. Inputs match the Python
    /// signature; segments are dicts with `interpolation` ∈
    /// `{"LINEAR", "BEZIER", "CONSTANT"}` plus `handle_right` /
    /// `handle_left` for the bezier case.
    #[pyo3(signature = (
        local_vert, times, translations, quaternions, scales, segments, rest_translation
    ))]
    fn transform_keyframes<'py>(
        slf: PyRefMut<'py, Self>,
        local_vert: PyReadonlyArray2<'_, f64>,
        times: Vec<f64>,
        translations: &Bound<'_, PyList>,
        quaternions: &Bound<'_, PyList>,
        scales: &Bound<'_, PyList>,
        segments: &Bound<'_, PyList>,
        rest_translation: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let n = times.len();
        if translations.len() != n || quaternions.len() != n || scales.len() != n {
            return Err(PyValueError::new_err(
                "transform_keyframes: T/Q/S arrays must match times length",
            ));
        }
        if n > 0 && segments.len() != n - 1 {
            return Err(PyValueError::new_err(format!(
                "transform_keyframes: expected {} segments, got {}",
                n - 1,
                segments.len()
            )));
        }
        // `local_vert` is checked by its extraction.
        let _ = local_vert;
        for i in 0..n {
            check_vec3(&translations.get_item(i)?, "translations")?;
            check_vec3(&scales.get_item(i)?, "scales")?;
            let q: Vec<f64> = quaternions.get_item(i)?.extract().map_err(|_| {
                PyValueError::new_err("quaternions entries must be length-4 sequences")
            })?;
            if q.len() != 4 {
                return Err(PyValueError::new_err(
                    "quaternions entries must be length-4 sequences",
                ));
            }
        }
        let allowed = ["LINEAR", "BEZIER", "CONSTANT"];
        for i in 0..segments.len() {
            let item = segments.get_item(i)?;
            let dict = item.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err("transform_keyframes segment must be a dict")
            })?;
            let interp_str: String = match dict.get_item("interpolation")? {
                Some(v) => v.extract()?,
                None => "LINEAR".to_string(),
            };
            if !allowed.contains(&interp_str.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "transform_keyframes segment {i}: unsupported interpolation '{interp_str}'. \
                     Supported: [\"BEZIER\", \"CONSTANT\", \"LINEAR\"]"
                )));
            }
            match interp_str.as_str() {
                "LINEAR" | "CONSTANT" => {}
                "BEZIER" => {
                    let hr = dict.get_item("handle_right")?.ok_or_else(|| {
                        PyValueError::new_err(
                            "BEZIER segment missing 'handle_right'",
                        )
                    })?;
                    let hl = dict.get_item("handle_left")?.ok_or_else(|| {
                        PyValueError::new_err(
                            "BEZIER segment missing 'handle_left'",
                        )
                    })?;
                    let hr_v: Vec<f64> = hr.extract()?;
                    let hl_v: Vec<f64> = hl.extract()?;
                    if hr_v.len() != 2 || hl_v.len() != 2 {
                        return Err(PyValueError::new_err(
                            "handle_right / handle_left must be length-2 sequences",
                        ));
                    }
                }
                _ => unreachable!(),
            }
        }
        check_vec3(rest_translation, "rest_translation")?;
        Ok(slf)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PinHolder>()?;
    Ok(())
}
