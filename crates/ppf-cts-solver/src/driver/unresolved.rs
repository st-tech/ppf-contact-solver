// File: crates/ppf-cts-solver/src/driver/unresolved.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! Whether a truncated linear solve lost an object's motion.
//!
//! A free piece moving nearly rigidly has only its inertia to resist the
//! motion, `mass / dt^2` a vertex, while its elastic entries cancel in
//! `p^T A p`. Where they are so stiff that the inertia falls below the
//! round-off of that sum, conjugate gradients stops on an unresolvable
//! curvature (`pcg.rs`). Its iterate has not met `cg-tol`, but the residual does
//! not say whether that matters: a stiff strip can stop with a residual above
//! one and be right, and a button hang in the air.
//!
//! What tells them apart is the rigid motion the solve left out. With `W` the
//! rigid motions of a connected piece of an object, `r = b - A x` and `x_p` the
//! piece's part of the step,
//!
//! ```text
//! left out = g^T E^-1 g,   g = W^T r,             E = W^T A W
//! asked    = a^T E^-1 a,   a = W^T (r + A x_p)
//! taken    = x_p^T A x_p
//! ```
//!
//! are energies of one quadratic. The solve fails when, for some piece,
//! `min(left out, asked)` exceeds `taken`: adding the rigid motion would lower
//! the energy by more than the whole computed motion of the piece is worth. The
//! minimum is there because a solve can also move a piece nothing pushes, which
//! is an error of another kind.
//!
//! `E` holds whatever resists the motion, so a pin, a stitch or a contact makes
//! a motion the piece is not free to do cost its true energy, and little of it
//! can be left out.
//!
//! Only the step's trailing solve is judged, since an earlier one is followed by
//! a solve that is asked for whatever it left out. Only a truncated one pays: the
//! matrix is read back once and the rest is host arithmetic in double precision.

use super::dump_linsys::Assembled;
use crate::data::VertexProp;
use nalgebra::{DMatrix, Matrix6, SymmetricEigen, Vector3, Vector6};

/// The solve that stopped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unresolved {
    /// The object whose motion was lost, or `None` without an object map.
    pub object: Option<u32>,
    pub iterations: u32,
    pub residual: f32,
    pub tolerance: f32,
}

/// One truncated solve, on the host. Vectors hold three floats a vertex.
pub struct System<'a> {
    pub matrix: &'a Assembled,
    pub force: &'a [f32],
    pub step: &'a [f32],
    pub position: &'a [f32],
    /// Where the inertia alone would take each vertex.
    pub target: &'a [f32],
    pub props: &'a [VertexProp],
    /// Vertices whose rows are not the whole of what holds them (a tie, a lock,
    /// a Cosserat frame). A piece with one is not judged.
    pub held: &'a [bool],
    pub dt: f32,
}

type Vec3 = Vector3<f64>;

fn at(values: &[f32], i: usize) -> Vec3 {
    Vec3::new(values[3 * i] as f64, values[3 * i + 1] as f64, values[3 * i + 2] as f64)
}

/// `(M x, |M| |x|)` for a stored column-major block, or for its transpose.
fn product(block: &[f32], transposed: bool, x: &Vec3) -> (Vec3, Vec3) {
    let (mut plain, mut absolute) = (Vec3::zeros(), Vec3::zeros());
    for row in 0..3 {
        for column in 0..3 {
            let k = if transposed { 3 * row + column } else { 3 * column + row };
            let term = block[k] as f64 * x[column];
            plain[row] += term;
            absolute[row] += term.abs();
        }
    }
    (plain, absolute)
}

/// Each vertex's connected piece: joined by the matrix's own couplings, contact
/// aside, within one object. The label is the piece's smallest vertex.
fn pieces(matrix: &Assembled, props: &[VertexProp]) -> Vec<usize> {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut parent: Vec<usize> = (0..props.len()).collect();
    for k in matrix.contact_records..matrix.rows.len() {
        let (i, j) = (matrix.rows[k] as usize, matrix.columns[k] as usize);
        if props[i].object_index == props[j].object_index {
            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
            parent[a.max(b)] = a.min(b);
        }
    }
    (0..props.len()).map(|i| root(&mut parent, i)).collect()
}

/// A rigid motion this many fp32 units of the piece's radius, or less, is
/// rounding. Measured on CUDA, free sheets that nothing pushes show up to 300.
const ROUNDING_MOTION: f64 = 1024.0;

/// What is known of one piece while the matrix is walked.
struct Piece {
    center: Vec3,
    radius: f64,
    energy: Matrix6<f64>,
    inertia: Matrix6<f64>,
    left: Vector6<f64>,
    asked: Vector6<f64>,
    floor: Vector6<f64>,
    taken: f64,
    taken_inertia: f64,
}

/// The six rigid motions at an arm from the center, one a column.
fn rigid(arm: Vec3) -> [Vec3; 6] {
    let axis = [Vec3::x(), Vec3::y(), Vec3::z()];
    std::array::from_fn(|a| if a < 3 { axis[a] } else { axis[a - 3].cross(&arm) })
}

/// The rigid motion a solve lost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lost {
    /// A vertex of the piece that lost the most, for its size.
    pub vertex: usize,
    /// That piece's `min(left out, asked)` over its `taken`: above one.
    pub ratio: f64,
}

/// The rigid motion the solve lost, or `None` when it lost none.
pub fn lost_motion(system: &System) -> Option<Lost> {
    let (matrix, props) = (system.matrix, system.props);
    let n = props.len();
    let label = pieces(matrix, props);
    let free = |i: usize| props[i].fix_index == 0;
    let mass = |i: usize| props[i].mass as f64 / (system.dt as f64 * system.dt as f64);

    // The pieces to judge: two free vertices or more, none of them held.
    let mut members = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for (i, &key) in label.iter().enumerate() {
        members.entry(key).or_default().push(i);
    }
    members.retain(|_, all| {
        all.iter().all(|&i| !system.held[i])
            && all.iter().filter(|&&i| free(i) && props[i].mass > 0.0).count() > 1
    });
    let mut judged = std::collections::BTreeMap::<usize, Piece>::new();
    for (&key, all) in &members {
        let center = all.iter().map(|&i| at(system.position, i)).sum::<Vec3>() / all.len() as f64;
        let radius = all.iter().map(|&i| (at(system.position, i) - center).norm()).fold(0.0, f64::max);
        if radius > 0.0 {
            judged.insert(key, Piece {
                center,
                radius,
                energy: Matrix6::zeros(),
                inertia: Matrix6::zeros(),
                left: Vector6::zeros(),
                asked: Vector6::zeros(),
                floor: Vector6::zeros(),
                taken: 0.0,
                taken_inertia: 0.0,
            });
        }
    }
    let motions = |piece: &Piece, i: usize| -> [Vec3; 6] {
        if free(i) {
            rigid((at(system.position, i) - piece.center) / piece.radius)
        } else {
            [Vec3::zeros(); 6]
        }
    };

    // One walk of the matrix: `A x`, `|A| |x|`, the part of `A x` that comes
    // from the vertex's own piece, `W^T A W`, and the couplings a vertex has.
    let step: Vec<Vec3> = (0..n).map(|i| at(system.step, i)).collect();
    let mut applied = vec![Vec3::zeros(); n];
    let mut absolute = vec![Vec3::zeros(); n];
    let mut own = vec![Vec3::zeros(); n];
    let mut couplings = vec![1.0f64; n];
    let mut entry = |block: &[f32], transposed: bool, i: usize, j: usize| {
        let (plain, size) = product(block, transposed, &step[j]);
        applied[i] += plain;
        absolute[i] += size;
        if label[i] == label[j] {
            own[i] += plain;
            if let Some(piece) = judged.get_mut(&label[i]) {
                let (left, right) = (motions(piece, i), motions(piece, j));
                for (b, motion) in right.iter().enumerate() {
                    let column = product(block, transposed, motion).0;
                    for (a, other) in left.iter().enumerate() {
                        piece.energy[(a, b)] += other.dot(&column);
                    }
                }
            }
        }
    };
    for i in 0..n {
        entry(&matrix.diagonal[9 * i..9 * i + 9], false, i, i);
    }
    for (k, block) in matrix.blocks.chunks_exact(9).enumerate() {
        let (i, j) = (matrix.rows[k] as usize, matrix.columns[k] as usize);
        entry(block, false, i, j);
        entry(block, true, j, i);
    }
    for (&i, &j) in matrix.rows.iter().zip(&matrix.columns) {
        couplings[i as usize] += 1.0;
        couplings[j as usize] += 1.0;
    }

    let mut worst: Option<Lost> = None;
    for (key, piece) in &mut judged {
        for &i in members[key].iter().filter(|&&i| free(i)) {
            let force = at(system.force, i);
            let residual = force - applied[i];
            let pull = mass(i) * (at(system.position, i) - at(system.target, i));
            // THE FLOOR. A force on a vertex is an fp32 sum over the elements
            // around it, and a vertex coupled to k others sits in at most 2k of
            // them. Summing m terms is off by at most m u times the sum of
            // their sizes, u = EPSILON / 2 being the unit round-off, so by
            // k EPSILON times it. The sizes known here are the inertia's force,
            // what balances it, and the stored matrix's product with the step.
            // Rigid forces below this are rounding: an object at rest is asked
            // for nothing and has left nothing out.
            let sizes = pull.abs() + (force - pull).abs().zip_map(&force.abs(), f64::max) + absolute[i];
            let rounding = couplings[i] * f32::EPSILON as f64 * sizes;
            for (a, motion) in motions(piece, i).iter().enumerate() {
                piece.left[a] += motion.dot(&residual);
                piece.asked[a] += motion.dot(&(residual + own[i]));
                piece.floor[a] += motion.abs().dot(&rounding);
                for (b, other) in motions(piece, i).iter().enumerate() {
                    piece.inertia[(a, b)] += mass(i) * motion.dot(other);
                }
            }
            piece.taken += step[i].dot(&own[i]);
            piece.taken_inertia += mass(i) * step[i].norm_squared();
        }
        let energy = rigid_energy(&piece.energy, &piece.inertia);
        let above = |force: &Vector6<f64>| {
            force.zip_map(&piece.floor, |f, floor| f.signum() * (f.abs() - floor).max(0.0))
        };
        let missing = energy(&above(&piece.left)).min(energy(&above(&piece.asked)));
        // The elastic part of either energy is never negative, so what falls
        // below the inertia's is the stored matrix's rounding.
        let taken = piece.taken.max(piece.taken_inertia);
        // THE FLOOR OF THE MOTION ITSELF. The per-vertex floor sizes only what
        // the sum of forces rounds by, not what each element's force rounds by
        // from positions held in fp32, and on a resting sheet that leaves a
        // net force. The motion it stands for is within `ROUNDING_MOTION`
        // units in the last place of the piece's size, which no scene shows.
        // `missing` is at most the piece's mass over dt^2 times that squared.
        let still = ROUNDING_MOTION * f32::EPSILON as f64 * piece.radius;
        if missing > taken.max(piece.inertia[(0, 0)] * still * still) {
            let ratio = missing / taken;
            if worst.is_none_or(|most| ratio > most.ratio) {
                worst = Some(Lost { vertex: *key, ratio });
            }
        }
    }
    worst
}

/// `v -> v^T E^-1 v` over the motions the inertia sees, `E` taken no smaller
/// than the inertia in any of them.
fn rigid_energy(energy: &Matrix6<f64>, inertia: &Matrix6<f64>) -> impl Fn(&Vector6<f64>) -> f64 {
    let spectrum = SymmetricEigen::new(*inertia);
    let largest = spectrum.eigenvalues.max();
    // Collinear vertices have no inertia about their line, and no motion.
    let seen: Vec<usize> = (0..6).filter(|&k| spectrum.eigenvalues[k] > 1e-9 * largest).collect();
    let basis = DMatrix::from_fn(6, seen.len(), |r, c| {
        spectrum.eigenvectors[(r, seen[c])] / spectrum.eigenvalues[seen[c]].sqrt()
    });
    let symmetric = 0.5 * (energy + energy.transpose());
    let reduced = SymmetricEigen::new(basis.transpose() * symmetric * &basis);
    let modes = basis * reduced.eigenvectors;
    move |force| {
        (0..modes.ncols())
            .map(|k| modes.column(k).dot(force).powi(2) / reduced.eigenvalues[k].max(1.0))
            .sum()
    }
}

/// The last failure, for the host to put in the crash detail.
static LAST: std::sync::Mutex<Option<Unresolved>> = std::sync::Mutex::new(None);

pub fn record(unresolved: Unresolved) {
    *LAST.lock().expect("the unresolved solve's record is poisoned") = Some(unresolved);
}

/// Take the recorded failure, if the last step failed this way.
pub fn take() -> Option<Unresolved> {
    LAST.lock().expect("the unresolved solve's record is poisoned").take()
}

/// The sentence the log and the crash detail carry. `name` turns an object
/// index into the user's name for it.
pub fn describe(unresolved: &Unresolved, name: &dyn Fn(Option<u32>) -> String) -> String {
    let object = name(unresolved.object);
    format!(
        "The motion of this step could not be computed: {object} is too stiff for its size at \
         this time step, so its weight and momentum are lost in rounding. Lower young-mod of \
         {object}, lower the time step (dt), or make {object} a rigid (PDRD) body (relative \
         residual {:.3e} after {} iterations, cg-tol {:.1e})",
        unresolved.residual, unresolved.iterations, unresolved.tolerance
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::NO_OBJECT_INDEX;

    const DT: f32 = 1e-2;

    /// Four vertices of unit mass / dt^2 on a unit square, joined by springs
    /// of stiffness `k` in every direction, all in object 0.
    struct Square {
        matrix: Assembled,
        props: Vec<VertexProp>,
        position: Vec<f32>,
    }

    fn square(k: f32) -> Square {
        let identity = |s: f32| [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s];
        let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let diagonal: Vec<f32> = (0..4).flat_map(|_| identity(1.0 + 3.0 * k)).collect();
        let prop = VertexProp { mass: DT * DT, object_index: 0, ..Default::default() };
        Square {
            matrix: Assembled {
                rows: pairs.iter().map(|p| p.0).collect(),
                columns: pairs.iter().map(|p| p.1).collect(),
                blocks: pairs.iter().flat_map(|_| identity(-k)).collect(),
                contact_records: 0,
                block_diagonal: diagonal.clone(),
                contact_diagonal: diagonal.clone(),
                diagonal,
            },
            props: vec![prop; 4],
            position: vec![0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.],
        }
    }

    fn judge(s: &Square, force: &[f32], step: &[f32], held: bool) -> Option<usize> {
        lost_motion(&System {
            matrix: &s.matrix,
            force,
            step,
            position: &s.position,
            target: &s.position,
            props: &s.props,
            held: &[held; 4],
            dt: DT,
        })
        .map(|lost| lost.vertex)
    }

    /// The force that moves every vertex by `y` on y.
    fn weight(y: f32) -> Vec<f32> {
        (0..12).map(|i| if i % 3 == 1 { y } else { 0.0 }).collect()
    }

    #[test]
    fn a_fall_missing_is_lost_and_one_taken_is_not() {
        let s = square(1e4);
        assert_eq!(judge(&s, &weight(-1.0), &[0.0; 12], false), Some(0));
        assert_eq!(judge(&s, &weight(-1.0), &weight(-1.0), false), None);
        // Most of it taken, whatever the residual says.
        assert_eq!(judge(&s, &weight(-1.0), &weight(-0.8), false), None);
        // Held by something the matrix does not show: not judged.
        assert_eq!(judge(&s, &weight(-1.0), &[0.0; 12], true), None);
    }

    #[test]
    fn a_stiff_deformation_missing_is_not_a_lost_motion() {
        let s = square(1e4);
        // Two opposite forces: no net force and no torque.
        let mut force = [0.0f32; 12];
        (force[0], force[3]) = (-1.0, 1.0);
        assert_eq!(judge(&s, &force, &[0.0; 12], false), None);
    }

    #[test]
    fn an_object_at_rest_with_rounding_forces_has_lost_nothing() {
        let s = square(1e4);
        // Forces of 100 that cancel to their last bits.
        let mut force = [0.0f32; 12];
        (force[1], force[4], force[7], force[10]) = (100.0, -100.0, 100.0, -100.0 + 2e-5);
        // The torques cancel over the square's two diagonals.
        assert_eq!(judge(&s, &force, &[0.0; 12], false), None);
    }

    #[test]
    fn a_fall_below_the_positions_rounding_is_not_a_lost_motion() {
        let s = square(1e4);
        // Unit mass over dt^2, so the force is the motion it stands for.
        assert_eq!(judge(&s, &weight(-1e-6), &[0.0; 12], false), None);
        assert_eq!(judge(&s, &weight(-1e-3), &[0.0; 12], false), Some(0));
    }

    #[test]
    fn a_motion_nothing_asked_for_is_not_a_lost_one() {
        let s = square(1e4);
        assert_eq!(judge(&s, &[0.0; 12], &weight(1e-3), false), None);
    }

    #[test]
    fn a_pin_leaves_only_the_motions_it_allows() {
        // Vertex 0 pinned: its rows and columns are gone, and the springs to
        // it hold the other three against any fall.
        let mut s = square(1e4);
        s.props[0].fix_index = 1;
        s.matrix.blocks[..27].fill(0.0);
        // A thousandth of the weight's motion on inertia alone is far more than
        // the springs allow, so the step counts as taken.
        let mut step = weight(-1e-4);
        step[..3].fill(0.0);
        let mut force = weight(-1.0);
        force[..3].fill(0.0);
        assert_eq!(judge(&s, &force, &step, false), None);
    }

    #[test]
    fn pieces_stop_at_an_object_and_at_a_contact() {
        let mut s = square(1.0);
        s.props[2].object_index = 1;
        s.props[3].object_index = 1;
        assert_eq!(pieces(&s.matrix, &s.props), vec![0, 0, 2, 2]);
        s.props.iter_mut().for_each(|prop| prop.object_index = NO_OBJECT_INDEX);
        assert_eq!(pieces(&s.matrix, &s.props), vec![0; 4]);
        s.matrix.contact_records = 6;
        assert_eq!(pieces(&s.matrix, &s.props), vec![0, 1, 2, 3]);
    }

    #[test]
    fn the_report_names_the_object_and_the_three_remedies() {
        let failed = Unresolved { object: Some(3), iterations: 12, residual: 31.9, tolerance: 1e-3 };
        let text = describe(&failed, &|_| "'Button'".to_string());
        for part in ["'Button' is too stiff for its size", "Lower young-mod of 'Button'",
                     "lower the time step (dt)", "make 'Button' a rigid (PDRD) body"] {
            assert!(text.contains(part), "{text}");
        }
    }
}
