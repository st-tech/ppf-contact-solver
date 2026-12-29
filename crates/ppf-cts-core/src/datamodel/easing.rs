// File: crates/ppf-cts-core/src/datamodel/easing.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Direct port of `_bezier_progress` from the frontend, used wherever a
// BEZIER segment eases its time window.
//
// Bezier easing: cubic Bezier control points (0,0), P1, P2, (1,1).
// Newton-Raphson on `B_x(u) = t` for 8 iterations matches the
// Python reference exactly; the `_bezier_progress` function in the
// production code uses the same iteration count and stop criterion.

use crate::datamodel::interp_consts::{BEZIER_NEWTON_DERIV_EPS, BEZIER_NEWTON_ITERS};

/// Bezier easing helper. Newton-iterated solve of `B_x(u) = t` on the
/// 4-point cubic Bezier `(0,0), P1, P2, (1,1)`.
pub fn bezier_progress(t: f64, right_handle: [f64; 2], left_handle: [f64; 2]) -> f64 {
    let (p1x, p1y) = (right_handle[0], right_handle[1]);
    let (p2x, p2y) = (left_handle[0], left_handle[1]);
    let mut u = t;
    for _ in 0..BEZIER_NEWTON_ITERS {
        let omu = 1.0 - u;
        let omu2 = omu * omu;
        let u2 = u * u;
        let u3 = u2 * u;
        let bx = 3.0 * omu2 * u * p1x + 3.0 * omu * u2 * p2x + u3;
        let dbx = 3.0 * omu2 * p1x + 6.0 * omu * u * (p2x - p1x) + 3.0 * u2 * (1.0 - p2x);
        if dbx.abs() < BEZIER_NEWTON_DERIV_EPS {
            break;
        }
        u -= (bx - t) / dbx;
        u = u.clamp(0.0, 1.0);
    }
    let omu = 1.0 - u;
    let omu2 = omu * omu;
    let u2 = u * u;
    let u3 = u2 * u;
    (3.0 * omu2 * u * p1y + 3.0 * omu * u2 * p2y + u3).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn bezier_endpoints_are_zero_one() {
        let (right, left) = ([0.42, 0.0], [0.58, 1.0]);
        assert!(approx(bezier_progress(0.0, right, left), 0.0, 1e-9));
        assert!(approx(bezier_progress(1.0, right, left), 1.0, 1e-9));
    }

    #[test]
    fn bezier_diagonal_handles_match_linear() {
        // Handles on the diagonal P1=(1/3, 1/3), P2=(2/3, 2/3) →
        // identity easing.
        let right = [1.0 / 3.0, 1.0 / 3.0];
        let left = [2.0 / 3.0, 2.0 / 3.0];
        for t in [0.1, 0.25, 0.5, 0.75, 0.9] {
            let p = bezier_progress(t, right, left);
            assert!(approx(p, t, 1e-6), "bezier({t}) = {p}");
        }
    }
}
