// File: plastic_state.rs
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The rest shape plasticity has crept, saved beside each checkpoint.
//!
//! Nothing here is a new quantity. A `DataSet` always carries the rest shape,
//! because the elastic kernels read it every Newton iteration: `inv_rest2x2`
//! is the inverse rest matrix of each shell face, `inv_rest3x3` that of each
//! tet, and `HingeProp::rest_angle` / `VertexProp::rest_bend_angle` are the
//! rest bend angles. Plasticity adds no field. It CREEPS those four in place
//! on the device, so what would otherwise be a build-time constant becomes the
//! one thing in a `DataSet` whose value depends on how far the run has got.
//! One creep pass per array, named by its [`PlasticKinds`] field and driven by
//! `driver::plasticity` over the bodies in
//! `src/kernels/plasticity/plasticity.kernel.cpp`:
//!
//! | pass | runs when | creeps |
//! | ---- | --------- | ------ |
//! | `face` | `shell_face_count > 0`, `FaceParam::plasticity` | `inv_rest2x2` |
//! | `tet` | any tet, `TetParam::plasticity` | `inv_rest3x3` |
//! | `hinge` | any hinge, `HingeParam::plasticity` or `recovery` | `HingeProp::rest_angle` |
//! | `rod_bend` | `rod_count > 0`, `EdgeParam::plasticity` or `recovery` | `VertexProp::rest_bend_angle` |
//!
//! Both halves of each condition matter: a tet asset gives its surface faces
//! the object's `plasticity` parameter, so the parameter test alone reports
//! face plasticity on a scene that has no shell face for the pass to run over.
//!
//! Those four live inside `DataSet`, and nothing else of a `DataSet` is saved:
//! a resume builds it again from the scene, with the authored rest shape. So
//! the crept one is written on its own, per frame, next to the
//! `state_<N>.bin.gz` it belongs to, and overwrites those fields at load with
//! the shape as of that frame. It stores only the arrays whose
//! elements that differ from the authored shape, which is what has crept: the
//! rest of each array is NaN, meaning "as the scene authors it now", so an edit
//! made before a resume reaches every element plasticity never moved. An array
//! with nothing crept is empty.
//!
//! Every checkpoint writes the file, a scene with no plasticity included, so a
//! missing one means the checkpoint is incomplete or older than that rule, and
//! a material that only becomes plastic before a resume finds an empty one.
//!
//! Pairing the file with a frame, rather than overwriting a single one, is
//! what lets a resume from an older retained checkpoint restore the rest shape
//! of THAT frame. A single overwritten file would hand a resume from frame 40
//! the rest shape of frame 200.
//!
//! # Resume
//!
//! | `plastic_<N>` | scene creeps | resume |
//! | ------------- | ------------ | ------ |
//! | present | any | overwrite the crept elements of the rest shape with it |
//! | absent | yes | error: no frame's rest shape is on disk |
//! | absent | no | proceed with the authored shape |
//!
//! "Scene creeps" is `PlasticKinds::of(dataset).any()`, read from the built
//! dataset's parameter arrays.

use super::data::{
    CREEP_BEND, CREEP_RECOVERY, CREEP_SPEED_LIMIT, CREEP_STRETCH,
    DataSet, EdgeParam, FaceParam, HingeParam, HingeProp, Mat2x2f, Mat3x3f, TetParam, VertexProp,
};
use serde::{Deserialize, Serialize};

/// Which of the four plasticity kernels this scene actually runs: the element
/// count the pass dispatches over, and the same `plasticity > 0` test the
/// kernel itself applies to its per-element parameter. The parameter arrays
/// are deduplicated per unique material (`builder::dedup_param`), so this scan
/// is over a handful of entries, not per element.
///
/// A kernel counts as active when ANY material enables it. The kernels
/// additionally skip individual elements (a fixed hinge, a rod vertex that is
/// not an interior 2-edge vertex), which only narrows what changes; treating
/// the whole array as mutable is the conservative direction, and is what makes
/// this safe to decide once, host-side, without consulting the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlasticKinds {
    pub face: bool,
    pub tet: bool,
    pub hinge: bool,
    pub rod_bend: bool,
    /// The hinge pass also carries bend recovery or a creep speed limit, so it
    /// runs the kernels that take them and keeps each hinge's speed average.
    pub hinge_relax: bool,
    /// The same for the rod pass.
    pub rod_relax: bool,
}

/// How many elements each creep pass dispatches over.
#[derive(Debug, Clone, Copy, Default)]
pub struct ElementCounts {
    pub shell_face: u32,
    pub tet: u32,
    pub hinge: u32,
    pub rod: u32,
}

impl PlasticKinds {
    pub fn of(dataset: &DataSet) -> Self {
        let p = &dataset.param_arrays;
        Self::from_params_and_animation(
            ElementCounts {
                shell_face: dataset.shell_face_count,
                tet: dataset.mesh.mesh.tet.size,
                hinge: dataset.mesh.mesh.hinge.size,
                rod: dataset.rod_count,
            },
            p.face.as_slice(),
            p.tet.as_slice(),
            p.hinge.as_slice(),
            p.edge.as_slice(),
            dataset.creep_animated,
        )
    }

    /// The kinds of a scene whose materials do not change over time.
    #[cfg(test)]
    pub fn from_params(
        counts: ElementCounts,
        face: &[FaceParam],
        tet: &[TetParam],
        hinge: &[HingeParam],
        edge: &[EdgeParam],
    ) -> Self {
        Self::from_params_and_animation(counts, face, tet, hinge, edge, 0)
    }

    /// `animated` is `DataSet::creep_animated`: the parameters a keyframe turns
    /// on, which the build-time tables do not show. Only shell materials are
    /// animated, so it bears on the face and hinge passes.
    pub fn from_params_and_animation(
        counts: ElementCounts,
        face: &[FaceParam],
        tet: &[TetParam],
        hinge: &[HingeParam],
        edge: &[EdgeParam],
        animated: u32,
    ) -> Self {
        let keyed = |bits: u32| animated & bits != 0;
        let face = counts.shell_face > 0
            && (keyed(CREEP_STRETCH) || face.iter().any(|x| x.plasticity > 0.0));
        let tet = counts.tet > 0 && tet.iter().any(|x| x.plasticity > 0.0);
        let hinge_recovers = keyed(CREEP_RECOVERY) || hinge.iter().any(|x| x.recovery > 0.0);
        let hinge_limited =
            keyed(CREEP_SPEED_LIMIT) || hinge.iter().any(|x| x.creep_slowness > 0.0);
        let hinge = counts.hinge > 0
            && (keyed(CREEP_BEND)
                || hinge_recovers
                || hinge.iter().any(|x| x.plasticity > 0.0));
        let rod_recovers = edge.iter().any(|x| x.recovery > 0.0);
        let rod_limited = edge.iter().any(|x| x.creep_slowness > 0.0);
        let rod_bend =
            counts.rod > 0 && (rod_recovers || edge.iter().any(|x| x.plasticity > 0.0));
        Self {
            face,
            tet,
            hinge,
            rod_bend,
            hinge_relax: hinge && (hinge_recovers || hinge_limited),
            rod_relax: rod_bend && (rod_recovers || rod_limited),
        }
    }

    /// True when some kernel can creep the rest shape, i.e. when a per-frame
    /// rest-shape file has to be written at all.
    pub fn any(&self) -> bool {
        self.face || self.tet || self.hinge || self.rod_bend
    }

    /// True when `inv_rest2x2` / `inv_rest3x3` can change, so the device copy
    /// has to be pulled back before serializing.
    pub fn needs_inv_rest(&self) -> bool {
        self.face || self.tet
    }

    /// True when `HingeProp::rest_angle` / `VertexProp::rest_bend_angle` can
    /// change, so the device property arrays have to be pulled back.
    pub fn needs_rest_angles(&self) -> bool {
        self.hinge || self.rod_bend
    }
}

/// The evolving rest shape at one checkpoint. In a saved state each array is
/// empty when nothing in it has crept, and otherwise holds the crept elements
/// with NaN in every other place.
#[derive(Serialize, Deserialize, Default)]
pub struct PlasticState {
    /// Per shell face, from `update_face_plasticity`.
    pub inv_rest2x2: Vec<Mat2x2f>,
    /// Per tet, from `update_tet_plasticity`.
    pub inv_rest3x3: Vec<Mat3x3f>,
    /// Per hinge, from `update_hinge_plasticity`.
    pub hinge_rest_angle: Vec<f32>,
    /// Per vertex, from `update_rod_bend_plasticity`.
    pub vertex_rest_bend_angle: Vec<f32>,
}

impl PlasticState {
    /// The rest shape of a dataset as the scene authors it, taken before any
    /// checkpoint is laid over it and before the first step.
    pub fn authored(dataset: &DataSet) -> Self {
        Self::whole(
            dataset.inv_rest2x2.as_slice(),
            dataset.inv_rest3x3.as_slice(),
            dataset.prop.hinge.as_slice(),
            dataset.prop.vertex.as_slice(),
        )
    }

    pub fn whole(
        inv_rest2x2: &[Mat2x2f],
        inv_rest3x3: &[Mat3x3f],
        hinge: &[HingeProp],
        vertex: &[VertexProp],
    ) -> Self {
        Self {
            inv_rest2x2: inv_rest2x2.to_vec(),
            inv_rest3x3: inv_rest3x3.to_vec(),
            hinge_rest_angle: hinge.iter().map(|h| h.rest_angle).collect(),
            vertex_rest_bend_angle: vertex.iter().map(|v| v.rest_bend_angle).collect(),
        }
    }

    /// What of a dataset's host arrays, just refreshed from the device, differs
    /// from the `authored` shape. An element a resumed checkpoint brought in
    /// differs too, so it is carried on even once its plasticity is off.
    pub fn crept(&self, dataset: &DataSet) -> Self {
        self.crept_parts(&Self::authored(dataset))
    }

    /// Leave out what a schedule of the scene writes: every inverse rest
    /// matrix under a keyframed shrink or a streamed rest shape
    /// (`inv_rest`), and the rest angle of each hinge in `hinges`, an
    /// animated bending rest shape's. Plasticity is refused beside them, and
    /// their values are the schedule's, so saved they would be laid over a
    /// resumed scene whose schedule was edited away.
    pub fn leave_driven(&mut self, inv_rest: bool, hinges: &[u32]) {
        if inv_rest {
            self.inv_rest2x2.clear();
            self.inv_rest3x3.clear();
        }
        for &i in hinges {
            if let Some(angle) = self.hinge_rest_angle.get_mut(i as usize) {
                *angle = f32::NAN;
            }
        }
    }

    pub fn crept_parts(&self, current: &Self) -> Self {
        Self {
            inv_rest2x2: differing(
                &current.inv_rest2x2,
                &self.inv_rest2x2,
                Mat2x2f::from_element(f32::NAN),
            ),
            inv_rest3x3: differing(
                &current.inv_rest3x3,
                &self.inv_rest3x3,
                Mat3x3f::from_element(f32::NAN),
            ),
            hinge_rest_angle: differing(
                &current.hinge_rest_angle,
                &self.hinge_rest_angle,
                f32::NAN,
            ),
            vertex_rest_bend_angle: differing(
                &current.vertex_rest_bend_angle,
                &self.vertex_rest_bend_angle,
                f32::NAN,
            ),
        }
    }

    /// Overlay this rest state onto a freshly loaded dataset, before it is
    /// uploaded to the device.
    pub fn apply(&self, dataset: &mut DataSet) {
        self.apply_to_parts(
            dataset.inv_rest2x2.as_mut_slice(),
            dataset.inv_rest3x3.as_mut_slice(),
            dataset.prop.hinge.as_mut_slice(),
            dataset.prop.vertex.as_mut_slice(),
        );
    }

    /// A length mismatch means the checkpoint and the scene disagree about how
    /// many elements exist, so the overlay would write a rest shape onto the
    /// wrong elements and produce a plausible but wrong simulation. It panics
    /// instead, naming the array and both counts.
    pub fn apply_to_parts(
        &self,
        inv_rest2x2: &mut [Mat2x2f],
        inv_rest3x3: &mut [Mat3x3f],
        hinge: &mut [HingeProp],
        vertex: &mut [VertexProp],
    ) {
        overlay("inv_rest2x2", &self.inv_rest2x2, inv_rest2x2, |d, s| {
            if !s[(0, 0)].is_nan() {
                *d = *s
            }
        });
        overlay("inv_rest3x3", &self.inv_rest3x3, inv_rest3x3, |d, s| {
            if !s[(0, 0)].is_nan() {
                *d = *s
            }
        });
        overlay("hinge_rest_angle", &self.hinge_rest_angle, hinge, |d, s| {
            if !s.is_nan() {
                d.rest_angle = *s
            }
        });
        overlay(
            "vertex_rest_bend_angle",
            &self.vertex_rest_bend_angle,
            vertex,
            |d, s| {
                if !s.is_nan() {
                    d.rest_bend_angle = *s
                }
            },
        );
    }
}

/// `current` where it differs from `authored` and `keep` everywhere else, or
/// empty when nothing differs.
fn differing<T: Copy + PartialEq>(current: &[T], authored: &[T], keep: T) -> Vec<T> {
    assert_eq!(
        current.len(),
        authored.len(),
        "the rest shape changed size during the run"
    );
    if current == authored {
        return Vec::new();
    }
    current
        .iter()
        .zip(authored)
        .map(|(c, a)| if c == a { keep } else { *c })
        .collect()
}

/// Write a saved array over the matching dataset array. An empty saved array
/// is the "nothing crept" case, and leaves the destination as authored.
fn overlay<S, D>(name: &str, saved: &[S], dst: &mut [D], set: impl Fn(&mut D, &S)) {
    if saved.is_empty() {
        return;
    }
    assert_eq!(
        saved.len(),
        dst.len(),
        "saved rest shape {name} has {} entries but the dataset has {}; \
         the checkpoint does not belong to this scene",
        saved.len(),
        dst.len()
    );
    for (d, s) in dst.iter_mut().zip(saved) {
        set(d, s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel has elements to run over, so only the parameters decide.
    fn kinds(face: f32, tet: f32, hinge: f32, edge: f32) -> PlasticKinds {
        kinds_with(
            ElementCounts {
                shell_face: 1,
                tet: 1,
                hinge: 1,
                rod: 1,
            },
            face,
            tet,
            hinge,
            edge,
        )
    }

    fn kinds_with(
        counts: ElementCounts,
        face: f32,
        tet: f32,
        hinge: f32,
        edge: f32,
    ) -> PlasticKinds {
        PlasticKinds::from_params(
            counts,
            &[FaceParam {
                plasticity: face,
                ..Default::default()
            }],
            &[TetParam {
                plasticity: tet,
                ..Default::default()
            }],
            &[HingeParam {
                plasticity: hinge,
                ..Default::default()
            }],
            &[EdgeParam {
                plasticity: edge,
                ..Default::default()
            }],
        )
    }

    fn hinges(angles: &[f32]) -> Vec<HingeProp> {
        angles
            .iter()
            .map(|&rest_angle| HingeProp {
                rest_angle,
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn kinds_track_each_kernel_independently() {
        assert_eq!(kinds(0.0, 0.0, 0.0, 0.0), PlasticKinds::default());
        assert!(!kinds(0.0, 0.0, 0.0, 0.0).any());

        // Hinge creep touches no inverse rest matrix, so a hinge-only scene
        // must not pay for pulling or storing them.
        let only_hinge = kinds(0.0, 0.0, 1.0, 0.0);
        assert_eq!(
            only_hinge,
            PlasticKinds {
                hinge: true,
                ..Default::default()
            }
        );
        assert!(only_hinge.any());
        assert!(only_hinge.needs_rest_angles());
        assert!(!only_hinge.needs_inv_rest());

        let only_tet = kinds(0.0, 2.0, 0.0, 0.0);
        assert!(only_tet.needs_inv_rest());
        assert!(!only_tet.needs_rest_angles());

        // Rod bend is gated on the EDGE parameter, not the hinge one.
        let only_rod = kinds(0.0, 0.0, 0.0, 3.0);
        assert_eq!(
            only_rod,
            PlasticKinds {
                rod_bend: true,
                ..Default::default()
            }
        );
        assert!(only_rod.needs_rest_angles());
        assert!(!only_rod.needs_inv_rest());
    }

    #[test]
    fn recovery_and_a_speed_limit_select_the_relaxing_pass() {
        let hinge = |plasticity: f32, recovery: f32, creep_slowness: f32, animated: u32| {
            let k = PlasticKinds::from_params_and_animation(
                ElementCounts { hinge: 1, ..Default::default() },
                &[],
                &[],
                &[HingeParam { plasticity, recovery, creep_slowness, ..Default::default() }],
                &[],
                animated,
            );
            (k.hinge, k.hinge_relax)
        };
        assert_eq!(hinge(1.0, 0.0, 0.0, 0), (true, false));
        assert_eq!(hinge(0.0, 1.0, 0.0, 0), (true, true));
        assert_eq!(hinge(1.0, 0.0, 1.0, 0), (true, true));
        // A limit on a creep that is not there runs nothing.
        assert_eq!(hinge(0.0, 0.0, 1.0, 0), (false, false));
        // A rate animated up from 0 is not in the build-time table.
        assert_eq!(hinge(0.0, 0.0, 0.0, CREEP_BEND), (true, false));
        assert_eq!(hinge(0.0, 0.0, 0.0, CREEP_RECOVERY), (true, true));
        assert_eq!(hinge(1.0, 0.0, 0.0, CREEP_SPEED_LIMIT), (true, true));
    }

    #[test]
    fn a_kernel_with_no_elements_is_inactive_however_the_material_is_set() {
        // The shape a tet asset produces: its surface faces carry the object's
        // `plasticity`, but there is no shell face for the face kernel to run
        // over, so `inv_rest2x2` cannot change and must not be stored.
        let solid_only = kinds_with(
            ElementCounts {
                shell_face: 0,
                tet: 4,
                hinge: 0,
                rod: 0,
            },
            0.5,
            0.5,
            0.5,
            0.5,
        );
        assert_eq!(
            solid_only,
            PlasticKinds {
                tet: true,
                ..Default::default()
            }
        );
        assert!(solid_only.needs_inv_rest());
        assert!(!solid_only.needs_rest_angles());

        // A scene with the materials but no elements at all writes nothing.
        assert!(!kinds_with(ElementCounts::default(), 1.0, 1.0, 1.0, 1.0).any());
    }

    #[test]
    fn a_save_holds_only_what_crept_and_the_rest_takes_the_new_scene() {
        let vertex = [VertexProp::default(); 2];
        let inv2 = [Mat2x2f::identity(), Mat2x2f::identity()];
        let authored = PlasticState::whole(&inv2, &[], &hinges(&[0.25, -0.5]), &vertex);
        let crept = [Mat2x2f::identity(), Mat2x2f::identity() * 7.0];
        let saved = authored.crept_parts(&PlasticState::whole(
            &crept,
            &[],
            &hinges(&[0.25, -0.5]),
            &vertex,
        ));
        assert!(saved.hinge_rest_angle.is_empty());
        assert!(saved.vertex_rest_bend_angle.is_empty());
        assert!(saved.inv_rest3x3.is_empty());

        // The resumed scene authors another rest shape: the element that never
        // crept takes it, the crept one keeps what it crept to.
        let mut now = [Mat2x2f::identity() * 2.0, Mat2x2f::identity() * 2.0];
        let mut hinge = hinges(&[1.0, 1.0]);
        saved.apply_to_parts(&mut now, &mut [], &mut hinge, &mut []);
        assert_eq!(now[0], Mat2x2f::identity() * 2.0);
        assert_eq!(now[1], Mat2x2f::identity() * 7.0);
        assert_eq!(hinge[0].rest_angle, 1.0);
    }

    #[test]
    fn an_angle_that_crept_is_restored_beside_one_that_did_not() {
        let authored = PlasticState::whole(&[], &[], &hinges(&[0.25, -0.5]), &[]);
        let saved = authored.crept_parts(&PlasticState::whole(
            &[],
            &[],
            &hinges(&[0.75, -0.5]),
            &[],
        ));
        let mut hinge = hinges(&[0.25, 3.0]);
        saved.apply_to_parts(&mut [], &mut [], &mut hinge, &mut []);
        assert_eq!(hinge[0].rest_angle, 0.75);
        assert_eq!(hinge[1].rest_angle, 3.0);
    }

    #[test]
    fn what_a_schedule_drives_is_not_saved() {
        let mut saved = PlasticState {
            inv_rest2x2: vec![Mat2x2f::identity()],
            inv_rest3x3: vec![Mat3x3f::identity()],
            hinge_rest_angle: vec![0.25, -0.5],
            vertex_rest_bend_angle: vec![1.0],
        };
        saved.leave_driven(false, &[1]);
        assert_eq!(saved.inv_rest2x2.len(), 1);
        assert_eq!(saved.hinge_rest_angle[0], 0.25);
        assert!(saved.hinge_rest_angle[1].is_nan());
        saved.leave_driven(true, &[]);
        assert!(saved.inv_rest2x2.is_empty() && saved.inv_rest3x3.is_empty());
        assert_eq!(saved.vertex_rest_bend_angle, vec![1.0]);
    }

    #[test]
    fn round_trips_through_the_wire_format() {
        let saved = PlasticState::whole(
            &[],
            &[],
            &hinges(&[0.25, -0.5, 1.75]),
            &[],
        );
        let bytes = bincode::serialize(&saved).unwrap();
        let back: PlasticState = bincode::deserialize(&bytes).unwrap();

        let mut hinge = hinges(&[0.0, 0.0, 0.0]);
        back.apply_to_parts(&mut [], &mut [], &mut hinge, &mut []);
        assert_eq!(
            hinge.iter().map(|h| h.rest_angle).collect::<Vec<_>>(),
            vec![0.25, -0.5, 1.75]
        );
    }

    #[test]
    #[should_panic(expected = "does not belong to this scene")]
    fn apply_rejects_a_checkpoint_from_a_different_scene() {
        let saved = PlasticState::whole(
            &[],
            &[],
            &hinges(&[0.25, -0.5, 1.75]),
            &[],
        );
        let mut hinge = hinges(&[0.0, 0.0]);
        saved.apply_to_parts(&mut [], &mut [], &mut hinge, &mut []);
    }
}
