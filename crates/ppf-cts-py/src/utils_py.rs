// File: crates/ppf-cts-py/src/utils_py.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// PyO3 bindings for `core::utils`. Exposes `check_gpu`, `solver_busy`,
// `terminate_solver`, `is_fast_check`, `set_fast_check`,
// `get_cache_dir`, `process_name` to the Blender addon and JupyterLab
// notebooks.

use std::path::PathBuf;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use ppf_cts_core::utils;

// ---------------------------------------------------------------------------
// Shared array-shape and index-decode helpers used by `decoder_py`,
// `kernels`, and `scene_py`. Centralizing keeps the dtype-acceptance
// rules and error-message format consistent across bindings.

/// Extract a length-3 `[f64; 3]` from a 1-D f64 ndarray. Emits a
/// `PyTypeError` if the array is not C-contiguous and a `PyValueError`
/// if its length is not 3.
pub(crate) fn vec3(arr: &numpy::PyReadonlyArray1<'_, f64>, name: &str) -> PyResult<[f64; 3]> {
    let s = arr
        .as_slice()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be C-contiguous")))?;
    if s.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have length 3, got {}",
            s.len()
        )));
    }
    Ok([s[0], s[1], s[2]])
}

/// Verify that `arr` is a 2-D ndarray of shape `(N, K)` and return `N`.
/// Emits `PyValueError` on shape mismatch.
/// The `(N, 3)` vertex buffer and its `N` pin flags, as the collider
/// violation checks take them.
pub(crate) fn pinned_vertices<'a>(
    vertices: &'a PyReadonlyArray2<'_, f64>,
    is_pinned: &'a PyReadonlyArray1<'_, bool>,
) -> PyResult<(&'a [f64], &'a [bool])> {
    let v_shape = vertices.shape();
    if v_shape.len() != 2 || v_shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "vertices must have shape (N, 3), got {v_shape:?}"
        )));
    }
    let n_verts = v_shape[0];
    let v_slice = vertices.as_slice().map_err(|_| {
        PyTypeError::new_err("vertices must be C-contiguous; pass np.ascontiguousarray(...)")
    })?;
    let p_slice = is_pinned
        .as_slice()
        .map_err(|_| PyTypeError::new_err("is_pinned must be C-contiguous"))?;
    if p_slice.len() != n_verts {
        return Err(PyValueError::new_err(format!(
            "is_pinned length {} doesn't match vertex count {}",
            p_slice.len(),
            n_verts
        )));
    }
    Ok((v_slice, p_slice))
}

pub(crate) fn require_n_by_k<T: numpy::Element, const K: usize>(
    arr: &PyReadonlyArray2<'_, T>,
    name: &str,
) -> PyResult<usize> {
    let s = arr.shape();
    if s.len() != 2 || s[1] != K {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, {K}), got {s:?}"
        )));
    }
    Ok(s[0])
}

/// Output integer type accepted by [`read_index_array`]. The input
/// dtype (u32/i32/i64/u64) is widened or narrowed via an `as`-cast at
/// each match arm. Implemented for `u32`, `i32`, and `i64`.
pub(crate) trait IndexOut: Copy {
    fn from_u32(v: u32) -> Self;
    fn from_i32(v: i32) -> Self;
    fn from_i64(v: i64) -> Self;
    fn from_u64(v: u64) -> Self;
}

impl IndexOut for u32 {
    #[inline]
    fn from_u32(v: u32) -> Self { v }
    #[inline]
    fn from_i32(v: i32) -> Self { v as u32 }
    #[inline]
    fn from_i64(v: i64) -> Self { v as u32 }
    #[inline]
    fn from_u64(v: u64) -> Self { v as u32 }
}

impl IndexOut for i32 {
    #[inline]
    fn from_u32(v: u32) -> Self { v as i32 }
    #[inline]
    fn from_i32(v: i32) -> Self { v }
    #[inline]
    fn from_i64(v: i64) -> Self { v as i32 }
    #[inline]
    fn from_u64(v: u64) -> Self { v as i32 }
}

impl IndexOut for i64 {
    #[inline]
    fn from_u32(v: u32) -> Self { v as i64 }
    #[inline]
    fn from_i32(v: i32) -> Self { v as i64 }
    #[inline]
    fn from_i64(v: i64) -> Self { v }
    #[inline]
    fn from_u64(v: u64) -> Self { v as i64 }
}

/// Read an index ndarray of shape `(N, COLS)` and return a flat
/// `Vec<T>` of length `N * COLS`. Accepts dtypes `u32`, `i32`, `i64`,
/// `u64`. `name` is the label used in error messages, e.g. `"faces"`,
/// and is also used in the trailing dtype hint. `COLS == 1` is
/// allowed (use `read_index_array_1d_u32` for true 1-D inputs).
pub(crate) fn read_index_array<T: IndexOut, const COLS: usize>(
    arr: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<T>> {
    read_index_array_impl::<T, COLS>(arr, name, false)
}

/// Like [`read_index_array`] but tolerates a zero-row input whose column
/// count does not match `COLS` (e.g. an empty `(0, 0)` buffer). A
/// non-empty input must still have exactly `COLS` columns. Used by
/// callers that accept empty tri/rod/static_tris arrays.
pub(crate) fn read_index_array_allow_empty<T: IndexOut, const COLS: usize>(
    arr: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<T>> {
    read_index_array_impl::<T, COLS>(arr, name, true)
}

fn read_index_array_impl<T: IndexOut, const COLS: usize>(
    arr: &Bound<'_, PyAny>,
    name: &str,
    allow_empty: bool,
) -> PyResult<Vec<T>> {
    fn shape_err<const COLS: usize>(name: &str, s: &[usize]) -> PyErr {
        PyValueError::new_err(format!("{name} must be (N, {COLS}), got {s:?}"))
    }
    fn cont_err(name: &str) -> PyErr {
        PyTypeError::new_err(format!("{name} must be C-contiguous"))
    }
    fn shape_bad<const COLS: usize>(s: &[usize], allow_empty: bool) -> bool {
        s.len() != 2 || (!(allow_empty && s[0] == 0) && s[1] != COLS)
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray2<'_, u32>>() {
        let s = view.shape();
        if shape_bad::<COLS>(s, allow_empty) {
            return Err(shape_err::<COLS>(name, s));
        }
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_u32(v)).collect());
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray2<'_, i32>>() {
        let s = view.shape();
        if shape_bad::<COLS>(s, allow_empty) {
            return Err(shape_err::<COLS>(name, s));
        }
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_i32(v)).collect());
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray2<'_, i64>>() {
        let s = view.shape();
        if shape_bad::<COLS>(s, allow_empty) {
            return Err(shape_err::<COLS>(name, s));
        }
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_i64(v)).collect());
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray2<'_, u64>>() {
        let s = view.shape();
        if shape_bad::<COLS>(s, allow_empty) {
            return Err(shape_err::<COLS>(name, s));
        }
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_u64(v)).collect());
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be (N, {COLS}) ndarray of int32/int64/uint32/uint64",
    )))
}

/// Read a `(N, COLS)` index ndarray (any int dtype) as a `Vec<[T;
/// COLS]>`. Thin chunked wrapper over [`read_index_array`] for kernels
/// that consume `&[[T; COLS]]` directly.
pub(crate) fn read_index_array_chunked<T: IndexOut + Default, const COLS: usize>(
    arr: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<[T; COLS]>> {
    let flat = read_index_array::<T, COLS>(arr, name)?;
    let n = flat.len() / COLS;
    let mut out: Vec<[T; COLS]> = Vec::with_capacity(n);
    for chunk in flat.chunks_exact(COLS) {
        let mut row: [T; COLS] = [T::default(); COLS];
        for (i, v) in chunk.iter().enumerate() {
            row[i] = *v;
        }
        out.push(row);
    }
    Ok(out)
}

/// Read a 1-D index ndarray and return a flat `Vec<T>`. Accepts dtypes
/// `u32`, `i32`, `i64`, `u64`. The 1-D analog of [`read_index_array`]:
/// same dtype order, same `IndexOut` casts, same C-contiguous handling.
/// Requires C-contiguous input.
pub(crate) fn read_index_array_1d<T: IndexOut>(
    arr: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<T>> {
    use numpy::PyReadonlyArray1;
    fn cont_err(name: &str) -> PyErr {
        PyTypeError::new_err(format!("{name} must be C-contiguous"))
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray1<'_, u32>>() {
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_u32(v)).collect());
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray1<'_, i32>>() {
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_i32(v)).collect());
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray1<'_, i64>>() {
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_i64(v)).collect());
    }
    if let Ok(view) = arr.extract::<PyReadonlyArray1<'_, u64>>() {
        let slice = view.as_slice().map_err(|_| cont_err(name))?;
        return Ok(slice.iter().map(|&v| T::from_u64(v)).collect());
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1-D ndarray of int32/int64/uint32/uint64",
    )))
}

/// Read a 1-D index ndarray of any int dtype (u32 / i32 / i64 / u64)
/// and return a `Vec<u32>`. Thin `u32` wrapper over
/// [`read_index_array_1d`]. Requires C-contiguous input.
pub(crate) fn read_index_array_1d_u32(
    arr: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<u32>> {
    read_index_array_1d::<u32>(arr, name)
}

#[pyfunction]
pub fn check_gpu() -> PyResult<()> {
    utils::check_gpu().map_err(crate::errors::into_py_err)
}

#[pyfunction]
pub fn solver_busy() -> bool {
    utils::solver_busy()
}

#[pyfunction]
pub fn solver_busy_descendants_only() -> bool {
    utils::solver_busy_descendants_only()
}

#[pyfunction]
pub fn terminate_solver() {
    utils::terminate_solver();
}

/// The live solvers that are not the run writing into `output_dir`, by pid:
/// a run an earlier session left going, another project's, or one started
/// elsewhere. The session's own solver is the one whose command line names
/// `output_dir`, and only that one.
#[pyfunction]
pub fn other_solver_pids(output_dir: &str) -> Vec<u32> {
    utils::other_solvers(std::path::Path::new(output_dir)).into_iter().map(|s| s.pid).collect()
}

/// The live solvers writing into `output_dir`, by pid: the session's own run,
/// whoever started it.
#[pyfunction]
pub fn project_solver_pids(output_dir: &str) -> Vec<u32> {
    utils::project_solvers(std::path::Path::new(output_dir))
}

/// Terminate the solvers [`project_solver_pids`] lists, and no other; their
/// pids.
#[pyfunction]
pub fn terminate_project_solvers(output_dir: &str) -> Vec<u32> {
    utils::terminate_project_solvers(std::path::Path::new(output_dir))
}

/// Why a build of the session whose output is `output_dir` is refused, or
/// None: a live process holds that output's liveness lock, either a run in
/// progress or one that has ended and is still exiting (the reason says which).
#[pyfunction]
pub fn build_refusal(output_dir: &str) -> Option<String> {
    ppf_cts_formats::status::build_refusal(std::path::Path::new(output_dir))
}

/// Terminate the solvers among `pids`; how many were signalled.
#[pyfunction]
pub fn terminate_solver_pids(pids: Vec<u32>) -> usize {
    utils::terminate_solver_pids(&pids)
}

#[pyfunction]
pub fn is_fast_check() -> bool {
    utils::is_fast_check()
}

#[pyfunction]
#[pyo3(signature = (enabled=true))]
pub fn set_fast_check(enabled: bool) {
    utils::set_fast_check(enabled);
}

/// The cache directory for the tree at `base_dir`.
///
/// `base_dir` is the tree root, which the caller resolves from
/// `frontend/__file__`. It is a parameter rather than something this side
/// works out, for the same reason `get_data_dirpath` takes one: a packaged
/// tree keeps its cache inside itself, and only the caller knows which tree it
/// is running out of.
#[pyfunction]
pub fn get_cache_dir(base_dir: &str) -> String {
    utils::get_cache_dir(std::path::Path::new(base_dir))
        .to_string_lossy()
        .into_owned()
}

#[pyfunction]
pub fn process_name() -> &'static str {
    utils::SOLVER_PROCESS_NAME
}

// ---------------------------------------------------------------------------
// Additional `_utils_` helpers.

/// Resolve the export base path, honoring fast-check mode.
#[pyfunction]
pub fn get_export_base_path(base_dir: &str) -> String {
    utils::get_export_base_path(std::path::Path::new(base_dir))
}

/// Render a column-oriented mapping to an HTML table. Mirrors
/// `_utils_.py:dict_to_html_table`. Cell values are passed pre-
/// stringified so the Rust side stays agnostic of Python types.
#[pyfunction]
#[pyo3(signature = (columns, classes = "table".to_string()))]
pub fn dict_to_html_table(columns: Vec<(String, Vec<String>)>, classes: String) -> String {
    utils::dict_to_html_table(&columns, &classes)
}

/// Read the `.CI` marker file under the given frontend directory.
/// Returns `None` if absent. Raises `ValueError` if present but empty.
#[pyfunction]
pub fn ci_name(frontend_dir: &str) -> PyResult<Option<String>> {
    utils::ci_name(std::path::Path::new(frontend_dir))
        .map_err(|msg| PyValueError::new_err(msg.to_string()))
}

/// Path to the CI root directory: `<cache_dir>/ci`.
#[pyfunction]
pub fn get_ci_root(base_dir: &str) -> String {
    utils::get_ci_root(std::path::Path::new(base_dir))
        .to_string_lossy()
        .into_owned()
}

/// Path to a specific CI's directory: `<cache_dir>/ci/<ci_name>`.
#[pyfunction]
pub fn get_ci_dir(base_dir: &str, ci: &str) -> String {
    utils::get_ci_dir(std::path::Path::new(base_dir), ci)
        .to_string_lossy()
        .into_owned()
}

/// True if `.CLI` or `.CI` marker file is present in the given
/// frontend directory.
#[pyfunction]
pub fn has_cli_or_ci_marker(frontend_dir: &str) -> bool {
    utils::has_cli_or_ci_marker(std::path::Path::new(frontend_dir))
}

/// Create the directory at `path` if it doesn't exist (parents
/// included). Mirrors `os.makedirs(..., exist_ok=True)`.
#[pyfunction]
pub fn make_dir(path: &str) -> PyResult<()> {
    ppf_cts_disk::create_dir_all(PathBuf::from(path))
        .map_err(|e| PyOSError::new_err(format!("create_dir_all({path}) failed: {e}")))
}

/// Register the additional helpers. The callers in `lib.rs` already
/// register the original `Utils.*` shims by name; this adds the
/// remaining `_utils_` helpers.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(get_export_base_path, m)?)?;
    m.add_function(wrap_pyfunction!(dict_to_html_table, m)?)?;
    m.add_function(wrap_pyfunction!(ci_name, m)?)?;
    m.add_function(wrap_pyfunction!(get_ci_root, m)?)?;
    m.add_function(wrap_pyfunction!(get_ci_dir, m)?)?;
    m.add_function(wrap_pyfunction!(has_cli_or_ci_marker, m)?)?;
    m.add_function(wrap_pyfunction!(make_dir, m)?)?;
    Ok(())
}
