// File: crates/ppf-cts-core/src/kernels/scene_build/tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Pure-Rust tests for the scene_build kernels. Kept together (rather
// than per-sub-file) to avoid splitting risk; references items via the
// flattened re-exports in `scene_build::mod`.

use std::collections::BTreeMap;

use super::*;

fn make_obj<'a>(
    name: &'a str,
    n_verts: usize,
    edges: Option<&'a [[u32; 2]]>,
    faces: Option<&'a [[u32; 3]]>,
    tets: Option<&'a [[u32; 4]]>,
) -> IndexMapObject<'a> {
    IndexMapObject {
        name,
        n_verts,
        edges,
        faces,
        tets,
    }
}

#[test]
fn single_tri_assigns_sequential_globals() {
    let faces: [[u32; 3]; 1] = [[0, 1, 2]];
    let o = make_obj("sheet", 3, None, Some(&faces), None);
    let r = build_index_map(&[o], None).unwrap();
    assert_eq!(r.rod_vert_range, (0, 0));
    assert_eq!(r.shell_vert_range, (0, 3));
    assert_eq!(r.concat_count, 3);
    assert_eq!(r.map_by_name["sheet"], vec![0i64, 1, 2]);
}

#[test]
fn rod_verts_precede_shell_verts() {
    let edges: [[u32; 2]; 2] = [[0, 1], [1, 2]];
    let rod = make_obj("rope", 3, Some(&edges), None, None);
    let faces: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
    let shell = make_obj("sheet", 4, None, Some(&faces), None);
    let r = build_index_map(&[rod, shell], None).unwrap();
    assert_eq!(r.rod_vert_range, (0, 3));
    assert_eq!(r.shell_vert_range, (3, 7));
    assert_eq!(r.concat_count, 7);
}

#[test]
fn unused_vertex_finalized() {
    let f: [[u32; 3]; 1] = [[0, 1, 2]];
    let o = make_obj("sheet", 4, None, Some(&f), None);
    let r = build_index_map(&[o], None).unwrap();
    let m = &r.map_by_name["sheet"];
    assert_eq!(m[0], 0);
    assert_eq!(m[1], 1);
    assert_eq!(m[2], 2);
    assert_eq!(m[3], 3);
    assert_eq!(r.concat_count, 4);
}

/// An `n` by `n` grid of vertices, two triangles a cell, with vertex `v` of the
/// row-by-row numbering stored as `name(v)`.
fn grid(n: u32, name: impl Fn(u32) -> u32) -> Vec<[u32; 3]> {
    let mut faces = Vec::new();
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let v = y * n + x;
            faces.push([v, v + 1, v + n].map(&name));
            faces.push([v + 1, v + n + 1, v + n].map(&name));
        }
    }
    faces
}

fn mean_face_spread(faces: &[[u32; 3]], map: &[i64]) -> f64 {
    let spread = |f: &[u32; 3]| {
        let slots = f.map(|v| map[v as usize]);
        slots.iter().max().unwrap() - slots.iter().min().unwrap()
    };
    faces.iter().map(spread).sum::<i64>() as f64 / faces.len() as f64
}

#[test]
fn a_scattered_mesh_is_renumbered_for_locality() {
    // 1009 is prime to 40 * 40, so this names every vertex once, far from its
    // neighbors; the faces are visited in a scattered order as well.
    let n = 40;
    let named = grid(n, |v| v * 1009 % (n * n));
    let faces: Vec<_> = (0..named.len()).map(|i| named[i * 1511 % named.len()]).collect();
    let r = build_index_map(&[make_obj("sheet", (n * n) as usize, None, Some(&faces), None)], None).unwrap();
    let map = &r.map_by_name["sheet"];
    let mut slots = map.clone();
    slots.sort_unstable();
    assert_eq!(slots, (0..(n * n) as i64).collect::<Vec<_>>());
    assert!(mean_face_spread(&faces, map) < 2.5 * n as f64);
}

#[test]
fn a_mesh_that_is_already_local_keeps_its_order() {
    let faces = grid(40, |v| v);
    let r = build_index_map(&[make_obj("sheet", 1600, None, Some(&faces), None)], None).unwrap();
    // The order the faces first name the vertices in.
    let mut first = Vec::new();
    for &v in faces.iter().flatten() {
        if !first.contains(&v) {
            first.push(v);
        }
    }
    for (slot, &v) in first.iter().enumerate() {
        assert_eq!(r.map_by_name["sheet"][v as usize], slot as i64);
    }
}

#[test]
fn renumbering_keeps_the_vertices_of_every_range() {
    // Two solids: a scattered surface grid, each vertex tied by a tet to an
    // interior one. The surface of both must stay ahead of either interior.
    let n = 30;
    let m = (n * n) as usize;
    let faces: Vec<_> = {
        let named = grid(n, |v| v * 1009 % (n * n));
        (0..named.len()).map(|i| named[i * 1511 % named.len()]).collect()
    };
    let tets: Vec<[u32; 4]> = faces.iter().map(|f| [f[0], f[1], f[2], f[0] + m as u32]).collect();
    let inside: Vec<bool> = (0..m).map(|v| tets.iter().any(|t| t[3] as usize == v + m)).collect();
    let solid = |name| make_obj(name, 2 * m, None, Some(&faces), Some(&tets));
    let r = build_index_map(&[solid("a"), solid("b")], None).unwrap();
    let (a, b) = (&r.map_by_name["a"], &r.map_by_name["b"]);
    let mut slots: Vec<i64> = a.iter().chain(b).copied().collect();
    slots.sort_unstable();
    assert_eq!(slots, (0..4 * m as i64).collect::<Vec<_>>());
    assert!(a[..m].iter().all(|&s| s < m as i64));
    assert!(b[..m].iter().all(|&s| (m as i64..2 * m as i64).contains(&s)));
    assert!((0..m).filter(|&v| inside[v]).all(|v| a[v + m] >= 2 * m as i64));
    assert!(mean_face_spread(&faces, a) < 2.5 * n as f64);
}

#[test]
fn a_kept_order_is_returned_where_the_scene_allows_it() {
    let n = 40;
    let count = (n * n) as usize;
    let named = grid(n, |v| v * 1009 % (n * n));
    let faces: Vec<_> = (0..named.len()).map(|i| named[i * 1511 % named.len()]).collect();
    let build = |faces: &[[u32; 3]], n_verts, kept: Option<&BTreeMap<String, Vec<i64>>>| {
        build_index_map(&[make_obj("sheet", n_verts, None, Some(faces), None)], kept).unwrap().map_by_name
    };
    let own = build(&faces, count, None);
    let order = |slots: Vec<i64>| BTreeMap::from([("sheet".to_string(), slots)]);
    let kept = order((0..count as i64).collect());
    assert_ne!(kept, own);
    assert_eq!(build(&faces, count, Some(&kept)), kept);

    // Orders that are not one of this scene's: a slot named twice, one out of
    // range, another vertex count, another object.
    let mut twice = kept["sheet"].clone();
    twice[1] = 0;
    let mut outside = kept["sheet"].clone();
    outside[1] = count as i64;
    let short = kept["sheet"][1..].to_vec();
    for bad in [order(twice), order(outside), order(short), BTreeMap::from([("rod".to_string(), kept["sheet"].clone())])] {
        assert_eq!(build(&faces, count, Some(&bad)), own);
    }
    // A vertex no face names lies behind the surface; an order that has it
    // inside would move it into the surface range.
    let mut crossed: Vec<i64> = (0..=count as i64).collect();
    crossed.swap(0, count);
    let crossed = order(crossed);
    assert_ne!(build(&faces, count + 1, Some(&crossed)), crossed);
}

#[test]
fn apply_transform_translation_only() {
    let m = [
        [1.0, 0.0, 0.0, 10.0],
        [0.0, 1.0, 0.0, 20.0],
        [0.0, 0.0, 1.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    apply_transform_batch(&m, &mut v, true, None);
    assert_eq!(v, vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
}

#[test]
fn apply_transform_no_translate() {
    let m = [
        [2.0, 0.0, 0.0, 10.0],
        [0.0, 3.0, 0.0, 20.0],
        [0.0, 0.0, 4.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut v = vec![1.0, 2.0, 3.0];
    apply_transform_batch(&m, &mut v, false, None);
    assert_eq!(v, vec![2.0, 6.0, 12.0]);
}

#[test]
fn apply_transform_normalize_identity_centers_and_scales() {
    // Identity matrix + normalize pre-step: v' = (v - center) / bbox_max.
    let m = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    // Two vertices, axis-aligned bbox center (0.5, 0.5, 0.5),
    // bbox extent (1, 1, 1) so max = 1.
    let mut v = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let nrm = Normalize { bbox_max: 1.0, center: [0.5, 0.5, 0.5] };
    apply_transform_batch(&m, &mut v, false, Some(nrm));
    assert_eq!(v, vec![-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]);
}

#[test]
fn apply_transform_normalize_with_scale_and_translate() {
    // (v - c) / b -> 3x3 scale -> + translation (when translate=true).
    // Hand-computed expected:
    //   c = (1, 2, 3), b = 2,
    //   scale 3x3 = diag(2, 3, 4), translate = (10, 20, 30).
    // Vertex (3, 5, 7) -> (1, 1.5, 2) -> (2, 4.5, 8) -> (12, 24.5, 38).
    let m = [
        [2.0, 0.0, 0.0, 10.0],
        [0.0, 3.0, 0.0, 20.0],
        [0.0, 0.0, 4.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut v = vec![3.0, 5.0, 7.0];
    let nrm = Normalize { bbox_max: 2.0, center: [1.0, 2.0, 3.0] };
    apply_transform_batch(&m, &mut v, true, Some(nrm));
    assert!((v[0] - 12.0).abs() < 1e-12);
    assert!((v[1] - 24.5).abs() < 1e-12);
    assert!((v[2] - 38.0).abs() < 1e-12);
}

#[test]
fn area_weighted_center_unit_tri() {
    // Single right triangle in xy plane: (0,0,0) (1,0,0) (0,1,0).
    // Area = 0.5; centroid = (1/3, 1/3, 0).
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let t: [[u32; 3]; 1] = [[0, 1, 2]];
    let (c, total) = area_weighted_center(&v, &t);
    assert!((c[0] - 1.0 / 3.0).abs() < 1e-12);
    assert!((c[1] - 1.0 / 3.0).abs() < 1e-12);
    assert!(c[2].abs() < 1e-12);
    assert!((total - 0.5).abs() < 1e-12);
}

#[test]
fn area_weighted_center_two_tris() {
    // Two unit-area triangles, one centroid at (0.5, 0.5, 0),
    // one at (3.5, 0.5, 0). Equal weight → midpoint.
    let v = vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 4.0, 1.0, 0.0, 3.0, 1.0, 0.0,
    ];
    let t: [[u32; 3]; 4] =
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let (c, total) = area_weighted_center(&v, &t);
    assert!((total - 2.0).abs() < 1e-12);
    // Both squares have unit area → weighted midpoint is x = (0.5 + 3.5)/2 = 2.0.
    assert!((c[0] - 2.0).abs() < 1e-12);
    assert!((c[1] - 0.5).abs() < 1e-12);
}

#[test]
fn area_weighted_center_empty_returns_zero() {
    let v: Vec<f64> = vec![];
    let t: [[u32; 3]; 0] = [];
    let (c, total) = area_weighted_center(&v, &t);
    assert_eq!(total, 0.0);
    assert_eq!(c, [0.0, 0.0, 0.0]);
}

#[test]
fn dynamic_color_inactive_face_returns_base_color() {
    // dyn_face_color[0] = 0 (NONE) → color stays at base.
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let t: [[u32; 3]; 1] = [[0, 1, 2]];
    let init = vec![0.5];
    let weights = vec![1.0, 1.0, 1.0];
    let dfc = vec![0u8];
    let dfi = vec![1.0];
    let base = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let out = dynamic_color(
        &v, &t, &init, &weights, &dfc, &dfi, &base, 2.0,
    );
    // Inactive → vert_intensity=0 → out == base.
    for i in 0..9 {
        assert!((out[i] - base[i]).abs() < 1e-12);
    }
}

#[test]
fn dynamic_color_unstretched_face_is_blue() {
    // rat = 1 (no stretch) → val = 0 → hue = 240/360 (blue).
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let t: [[u32; 3]; 1] = [[0, 1, 2]];
    let init = vec![0.5];
    let weights = vec![1.0, 1.0, 1.0];
    let dfc = vec![1u8];
    let dfi = vec![1.0]; // intensity 1 → out is fully face color.
    let base = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let out = dynamic_color(
        &v, &t, &init, &weights, &dfc, &dfi, &base, 2.0,
    );
    // Each vert's blended color should equal the face's blue-ish
    // RGB. hue=240/360, s=0.75, v=1.0 → R=0.25, G=0.25, B=1.0.
    for vi in 0..3 {
        assert!((out[3 * vi] - 0.25).abs() < 1e-9);
        assert!((out[3 * vi + 1] - 0.25).abs() < 1e-9);
        assert!((out[3 * vi + 2] - 1.0).abs() < 1e-9);
    }
}

#[test]
fn dynamic_color_stretched_face_is_red() {
    // rat = 2 (max stretch) → val = 1 → hue = 0 (red).
    let v0 = [0.0, 0.0, 0.0];
    let v1 = [2.0, 0.0, 0.0]; // doubled in x
    let v2 = [0.0, 1.0, 0.0];
    let v: Vec<f64> = [v0, v1, v2].iter().flatten().copied().collect();
    let t: [[u32; 3]; 1] = [[0, 1, 2]];
    let init = vec![0.5]; // initial area 0.5; new area = 1.0; rat=2.
    let weights = vec![1.0, 1.0, 1.0];
    let dfc = vec![1u8];
    let dfi = vec![1.0];
    let base = vec![1.0; 9];
    let out = dynamic_color(
        &v, &t, &init, &weights, &dfc, &dfi, &base, 2.0,
    );
    // hue=0, s=0.75, v=1.0 → R=1, G=0.25, B=0.25.
    for vi in 0..3 {
        assert!((out[3 * vi] - 1.0).abs() < 1e-9);
        assert!((out[3 * vi + 1] - 0.25).abs() < 1e-9);
        assert!((out[3 * vi + 2] - 0.25).abs() < 1e-9);
    }
}

#[test]
fn bbox_world_simple() {
    let v = vec![1.0, 2.0, 3.0, -1.0, 4.0, 0.0, 5.0, -2.0, 6.0];
    let (hi, lo) = bbox(&v);
    assert_eq!(hi, [5.0, 4.0, 6.0]);
    assert_eq!(lo, [-1.0, -2.0, 0.0]);
}

#[test]
fn bbox_displaced_uses_offsets() {
    let local = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let idx = vec![0i64, 1, 1];
    let disp = vec![10.0, 0.0, 0.0,  0.0, 100.0, 0.0];
    let (hi, lo) = bbox_displaced(&local, &idx, &disp);
    assert_eq!(hi, [10.0, 101.0, 0.0]);
    assert_eq!(lo, [0.0, 0.0, 0.0]);
}

#[test]
fn axis_min_max_y() {
    let v = vec![0.0, 5.0, 0.0, 1.0, -3.0, 2.0, -1.0, 9.0, 4.0];
    let (lo, hi) = axis_min_max(&v, 1);
    assert_eq!(lo, -3.0);
    assert_eq!(hi, 9.0);
}

#[test]
fn object_bbox_no_translate_identity() {
    let v = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 6.0];
    let mut m = [[0.0f64; 4]; 4];
    m[0][0] = 1.0; m[1][1] = 1.0; m[2][2] = 1.0; m[3][3] = 1.0;
    m[0][3] = 100.0; // ignored
    let (size, center) = object_bbox_no_translate(&v, &m);
    assert_eq!(size, [2.0, 4.0, 6.0]);
    assert_eq!(center, [1.0, 2.0, 3.0]);
}

#[test]
fn grab_max_x_picks_rightmost() {
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    let r = grab_indices(&v, [1.0, 0.0, 0.0], 1e-3);
    assert_eq!(r, vec![1, 3]);
}

#[test]
fn mat4_apply_uniform_scale_doubles_linear_block() {
    let mut m = [[0.0f64; 4]; 4];
    m[0][0] = 1.0; m[1][1] = 1.0; m[2][2] = 1.0; m[3][3] = 1.0;
    m[0][3] = 5.0; m[1][3] = 6.0; m[2][3] = 7.0;
    let r = mat4_apply_uniform_scale(&m, 2.0);
    assert_eq!(r[0][0], 2.0);
    assert_eq!(r[1][1], 2.0);
    assert_eq!(r[2][2], 2.0);
    // diag(s,s,s,1) keeps translation column unchanged.
    assert_eq!(r[0][3], 5.0);
    assert_eq!(r[1][3], 6.0);
    assert_eq!(r[2][3], 7.0);
}

#[test]
fn violation_messages_order_and_filtering() {
    let m = violation_messages(true, false, true, false);
    assert_eq!(m.len(), 2);
    assert_eq!(m[0], "Scene has self-intersections");
    assert_eq!(m[1], "Scene has wall constraint violations");
    let none = violation_messages(false, false, false, false);
    assert!(none.is_empty());
    let all = violation_messages(true, true, true, true);
    assert_eq!(all.len(), 4);
}

#[test]
fn quat_multiply_identity() {
    let id = [1.0, 0.0, 0.0, 0.0];
    let q = [0.5_f64.sqrt(), 0.0, 0.5_f64.sqrt(), 0.0];
    let r = quat_multiply(id, q);
    for i in 0..4 {
        assert!((r[i] - q[i]).abs() < 1e-12);
    }
}

#[test]
fn quat_to_mat3_then_back_roundtrip() {
    let q = axis_angle_to_quat([0.0, 1.0, 0.0], 60.0);
    let m = quat_to_mat3(q);
    let qb = mat3_to_quat(m);
    // Sign of quaternion is ambiguous; compare with sign-fix.
    let dot = q[0] * qb[0] + q[1] * qb[1] + q[2] * qb[2] + q[3] * qb[3];
    let qb = if dot < 0.0 {
        [-qb[0], -qb[1], -qb[2], -qb[3]]
    } else {
        qb
    };
    for i in 0..4 {
        assert!((q[i] - qb[i]).abs() < 1e-9);
    }
}

#[test]
fn axis_angle_zero_returns_identity_quat() {
    let q = axis_angle_to_quat([0.0, 1.0, 0.0], 0.0);
    assert!((q[0] - 1.0).abs() < 1e-12);
    assert!(q[1].abs() < 1e-12);
    assert!(q[2].abs() < 1e-12);
    assert!(q[3].abs() < 1e-12);
}

#[test]
fn quat_slerp_endpoints() {
    let q0 = [1.0, 0.0, 0.0, 0.0];
    let q1 = axis_angle_to_quat([0.0, 0.0, 1.0], 90.0);
    let r0 = quat_slerp(q0, q1, 0.0);
    let r1 = quat_slerp(q0, q1, 1.0);
    for i in 0..4 {
        assert!((r0[i] - q0[i]).abs() < 1e-9);
    }
    // q1 may flip sign under shortest-arc; allow either.
    let dot1 = q1[0] * r1[0] + q1[1] * r1[1] + q1[2] * r1[2] + q1[3] * r1[3];
    let r1 = if dot1 < 0.0 {
        [-r1[0], -r1[1], -r1[2], -r1[3]]
    } else {
        r1
    };
    for i in 0..4 {
        assert!((r1[i] - q1[i]).abs() < 1e-9);
    }
}

#[test]
fn apply_trs_translates_and_scales() {
    let local = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let id = [1.0, 0.0, 0.0, 0.0];
    let out = apply_trs_to_verts(&local, [10.0, 20.0, 30.0], id, [2.0, 3.0, 4.0]);
    assert_eq!(out, vec![12.0, 20.0, 30.0, 10.0, 23.0, 30.0]);
}

#[test]
fn decompose_trs_recovers_translation_and_scale() {
    let mut m = [[0.0f64; 4]; 4];
    m[0][0] = 2.0;
    m[1][1] = 3.0;
    m[2][2] = 4.0;
    m[0][3] = 5.0;
    m[1][3] = 6.0;
    m[2][3] = 7.0;
    m[3][3] = 1.0;
    let (t, q, s) = decompose_trs(&m);
    assert_eq!(t, [5.0, 6.0, 7.0]);
    assert!((s[0] - 2.0).abs() < 1e-12);
    assert!((s[1] - 3.0).abs() < 1e-12);
    assert!((s[2] - 4.0).abs() < 1e-12);
    assert!((q[0] - 1.0).abs() < 1e-12);
}

#[test]
fn triangle_areas_unit_and_zero() {
    let v = vec![
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        // degenerate
        0.0, 0.0, 0.0,
    ];
    let tris = vec![[0u32, 1, 2], [0, 1, 3]];
    let a = triangle_areas(&v, &tris);
    assert!((a[0] - 0.5).abs() < 1e-12);
    assert!(a[1] < 1e-12);
}

#[test]
fn face_to_vert_weights_inverse_count() {
    let tris = vec![[0u32, 1, 2], [0, 1, 3]];
    let w = face_to_vert_weights(4, &tris, FACE_TO_VERT_WEIGHT_EPS);
    // verts 0,1 are in 2 faces -> 1/(2+eps); verts 2,3 in 1 -> 1/(1+eps).
    assert!((w[0] - 1.0 / (2.0 + FACE_TO_VERT_WEIGHT_EPS)).abs() < 1e-12);
    assert!((w[3] - 1.0 / (1.0 + FACE_TO_VERT_WEIGHT_EPS)).abs() < 1e-12);
}

#[test]
fn average_tri_area_skips_empty() {
    let empty: Vec<f64> = Vec::new();
    assert_eq!(average_tri_area(&empty), 0.0);
    let some = vec![1.0, 2.0, 3.0];
    assert!((average_tri_area(&some) - 2.0).abs() < 1e-12);
}

#[test]
fn direction_color_min_max_endpoints() {
    // Two verts: one at min projection, one at max.
    // dot with x-axis -> min=-1, max=2.
    let v = vec![-1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let c = direction_color(&v, [1.0, 0.0, 0.0]);
    // y=0 -> hue=240/360, y=1 -> hue=0 -> red.
    // Match Python: hsv(0,.75,1) = (1.0, 0.25, 0.25).
    assert!((c[3] - 1.0).abs() < 1e-9);
    assert!((c[4] - 0.25).abs() < 1e-9);
    assert!((c[5] - 0.25).abs() < 1e-9);
}

#[test]
fn cylinder_color_outputs_unit_rgb() {
    let v = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    // ey=up=(0,1,0); ex = direction × ey = x_dir × y = z_dir, etc.
    let c = cylinder_color(&v, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    // Each color should be in [0,1].
    for v in c {
        assert!((0.0..=1.0).contains(&v));
    }
}

#[test]
fn all_vertices_pinned_basic() {
    let a = [0i64, 1];
    let b = [2i64];
    let pinned = all_vertices_pinned(3, &[&a, &b]);
    assert!(pinned);
    let only = [0i64];
    let not_pinned = all_vertices_pinned(3, &[&only]);
    assert!(!not_pinned);
}

#[test]
fn uv_from_directions_orthogonal_axes() {
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let tris = vec![[0u32, 1, 2]];
    // ex=x, ey=z; normal of triangle (xz plane) is +/-y, orthogonal to both.
    let uv = uv_from_directions(
        &v, &tris, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1e-3,
    )
    .unwrap();
    // a=(0,0): u=0,v=0; b=(1,0,0): u=1,v=0; c=(0,0,1): u=0,v=1.
    assert!((uv[0] - 0.0).abs() < 1e-12);
    assert!((uv[1] - 0.0).abs() < 1e-12);
    assert!((uv[2] - 1.0).abs() < 1e-12);
    assert!((uv[3] - 0.0).abs() < 1e-12);
    assert!((uv[4] - 0.0).abs() < 1e-12);
    assert!((uv[5] - 1.0).abs() < 1e-12);
}

#[test]
fn compute_uv_rejects_non_orthogonal_inputs() {
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let tris = vec![[0u32, 1, 2]];
    let err = uv_from_directions(
        &v, &tris, [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], 1e-3,
    );
    assert!(matches!(err, Err(DirectionError::NotOrthogonal { .. })));
}

#[test]
fn mat4_apply_axis_rotation_keeps_translation() {
    let mut m = [[0.0f64; 4]; 4];
    m[0][0] = 1.0; m[1][1] = 1.0; m[2][2] = 1.0; m[3][3] = 1.0;
    m[0][3] = 5.0; m[1][3] = 6.0; m[2][3] = 7.0;
    let r = mat4_apply_axis_rotation_keep_translation(&m, 'z', 90.0).unwrap();
    // 90° z: x->y, y->-x.
    assert!((r[0][0] - 0.0).abs() < 1e-12);
    assert!((r[0][1] - (-1.0)).abs() < 1e-12);
    assert!((r[1][0] - 1.0).abs() < 1e-12);
    // Translation preserved.
    assert_eq!(r[0][3], 5.0);
    assert_eq!(r[1][3], 6.0);
    assert_eq!(r[2][3], 7.0);
}

#[test]
fn move_by_apply_progress_endpoints() {
    // Two vertices, delta (1, 0, 0) for vertex 0 only.
    let v = vec![0.0, 0.0, 0.0, 5.0, 5.0, 5.0];
    let d = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    // Before t_start: returns input.
    let r = move_by_apply(&v, &d, -1.0, 0.0, 1.0, "linear", None);
    assert_eq!(r, v);
    // After t_end: full delta.
    let r = move_by_apply(&v, &d, 2.0, 0.0, 1.0, "linear", None);
    assert_eq!(r, vec![1.0, 0.0, 0.0, 5.0, 5.0, 5.0]);
    // Mid: half delta with linear.
    let r = move_by_apply(&v, &d, 0.5, 0.0, 1.0, "linear", None);
    assert!((r[0] - 0.5).abs() < 1e-12);
    assert!((r[3] - 5.0).abs() < 1e-12);
}

#[test]
fn move_to_apply_lerp_then_target() {
    let v = vec![0.0, 0.0, 0.0];
    let t = vec![10.0, 0.0, 0.0];
    let r = move_to_apply(&v, &t, -1.0, 0.0, 1.0, "linear", None);
    assert_eq!(r, v);
    let r = move_to_apply(&v, &t, 2.0, 0.0, 1.0, "linear", None);
    assert_eq!(r, t);
    let r = move_to_apply(&v, &t, 0.5, 0.0, 1.0, "linear", None);
    assert!((r[0] - 5.0).abs() < 1e-12);
}

#[test]
fn spin_apply_no_op_before_start() {
    let v = vec![1.0, 0.0, 0.0];
    let r = spin_apply(&v, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 90.0, 1.0, 2.0, 0.5);
    assert_eq!(r, v);
}

#[test]
fn spin_apply_quarter_rotation_z() {
    // Rotate point (1,0,0) by 90° around z, t=1s, ω=90°/s.
    let v = vec![1.0, 0.0, 0.0];
    let r = spin_apply(&v, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 90.0, 0.0, 10.0, 1.0);
    assert!(r[0].abs() < 1e-9);
    assert!((r[1] - 1.0).abs() < 1e-9);
    assert!(r[2].abs() < 1e-9);
}

#[test]
fn spin_apply_negative_velocity_turns_the_other_way() {
    // -90 deg/s for one second about +z carries (1, 0, 0) to (0, -1, 0).
    let v = vec![1.0, 0.0, 0.0];
    let r = spin_apply(&v, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], -90.0, 0.0, 10.0, 1.0);
    assert!(r[0].abs() < 1e-9);
    assert!((r[1] + 1.0).abs() < 1e-9);
    assert!(r[2].abs() < 1e-9);
}

#[test]
fn scale_apply_endpoints() {
    let v = vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    // Before t_start
    let r = scale_apply(&v, [0.0, 0.0, 0.0], 2.0, 0.0, 1.0, "linear", -1.0);
    assert_eq!(r, v);
    // After t_end: full scale.
    let r = scale_apply(&v, [0.0, 0.0, 0.0], 2.0, 0.0, 1.0, "linear", 2.0);
    assert!((r[0] - 2.0).abs() < 1e-9);
    assert!((r[3] - 4.0).abs() < 1e-9);
    // Mid: factor = 1.5.
    let r = scale_apply(&v, [0.0, 0.0, 0.0], 2.0, 0.0, 1.0, "linear", 0.5);
    assert!((r[0] - 1.5).abs() < 1e-9);
}

#[test]
fn rod_tri_offset_clean_geometry_passes() {
    // Triangle in xy plane; rod high above.
    let v = vec![
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        // rod
        0.0, 0.0, 5.0,
        0.0, 0.0, 6.0,
    ];
    let tris = vec![[0u32, 1, 2]];
    let rods = vec![[3u32, 4]];
    let tri_off = vec![0.1];
    let rod_off = vec![0.1];
    rod_tri_contact_offset_check(&v, &rods, &tris, &tri_off, &rod_off, |_, _| false, |_, _| false).unwrap();
}

#[test]
fn rod_tri_offset_close_rod_violates() {
    let v = vec![
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        // rod sitting just above triangle (z=0.02), longer than offset
        0.1, 0.1, 0.02,
        0.5, 0.1, 0.02,
    ];
    let tris = vec![[0u32, 1, 2]];
    let rods = vec![[3u32, 4]];
    let tri_off = vec![0.05];
    let rod_off = vec![0.05];
    let r = rod_tri_contact_offset_check(&v, &rods, &tris, &tri_off, &rod_off, |_, _| false, |_, _| false);
    assert!(matches!(r, Err(RodTriOffsetViolation::VertexInsideOffset { .. })));
}

#[test]
fn rod_tri_offset_violation_an_exemption_takes_passes() {
    // The same close rod as above, with Allow Existing Intersections taking
    // the pair out of contact: the check asks `exempt` about the violating
    // pair, and nothing else.
    let v = vec![
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.1, 0.1, 0.02,
        0.5, 0.1, 0.02,
    ];
    let tris = vec![[0u32, 1, 2]];
    let rods = vec![[3u32, 4]];
    let mut asked = Vec::new();
    rod_tri_contact_offset_check(&v, &rods, &tris, &[0.05], &[0.05], |_, _| false, |r, t| {
        asked.push((r, t));
        true
    })
    .unwrap();
    assert!(!asked.is_empty());
    assert!(asked.iter().all(|&p| p == (0, 0)));
}

#[test]
fn rod_tri_offset_short_rod_flagged() {
    // edge length 0.05, offset 0.1 → EdgeShorterThanOffset.
    let v = vec![
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.1, 0.1, 5.0,
        0.15, 0.1, 5.0,
    ];
    let tris = vec![[0u32, 1, 2]];
    let rods = vec![[3u32, 4]];
    let r = rod_tri_contact_offset_check(&v, &rods, &tris, &[], &vec![0.1], |_, _| false, |_, _| false);
    assert!(matches!(r, Err(RodTriOffsetViolation::EdgeShorterThanOffset { .. })));
}

#[test]
fn rod_tri_offset_short_rod_flagged_no_tris() {
    // Rod-only scene (no triangles): the per-rod edge-length check is
    // triangle-independent, so an over-large offset must still flag.
    // edge length 0.05, offset 0.1 → EdgeShorterThanOffset.
    let v = vec![
        0.1, 0.1, 5.0,
        0.15, 0.1, 5.0,
    ];
    let rods = vec![[0u32, 1]];
    let tris: Vec<[u32; 3]> = vec![];
    let r = rod_tri_contact_offset_check(&v, &rods, &tris, &[], &vec![0.1], |_, _| false, |_, _| false);
    assert!(matches!(r, Err(RodTriOffsetViolation::EdgeShorterThanOffset { .. })));
}

#[test]
fn transform_animation_evaluate_endpoints() {
    let local = vec![1.0, 0.0, 0.0];
    let times = vec![0.0, 1.0];
    let trans = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let quats = vec![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
    let scales = vec![[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
    // Before/at start
    let r = transform_animation_evaluate(&local, &times, &trans, &quats, &scales, -1.0);
    assert!((r[0] - 1.0).abs() < 1e-9);
    // At/after end
    let r = transform_animation_evaluate(&local, &times, &trans, &quats, &scales, 2.0);
    assert!((r[0] - 11.0).abs() < 1e-9);
    // Mid linear
    let r = transform_animation_evaluate(&local, &times, &trans, &quats, &scales, 0.5);
    assert!((r[0] - 6.0).abs() < 1e-9);
}

// ----- assemble_dyn_scene -----

fn make_assemble_obj<'a>(
    name: &'a str,
    obj_type: &'a str,
    verts: &'a [f64],
    color: &'a [f64],
    faces: Option<&'a [[u32; 3]]>,
    edges: Option<&'a [[u32; 2]]>,
    tets: Option<&'a [[u32; 4]]>,
) -> AssembleObject<'a> {
    AssembleObject {
        name,
        obj_type,
        vertex: verts,
        color,
        velocity: [0.0, 0.0, 0.0],
        edges,
        faces,
        tets,
        uv: None,
        dynamic_color: 0,
        dynamic_intensity: 1.0,
        pinned_indices: &[],
        stitch_ind: None,
        stitch_ind_cols: 0,
        stitch_w: None,
        stitch_w_cols: 0,
        stitch_stiffness: 1.0,
        stitch_rest_length: None,
        stitch_rest_mode: None,
        position: [0.0, 0.0, 0.0],
    }
}

#[test]
fn assemble_empty_scene_returns_empty() {
    let map: std::collections::HashMap<String, Vec<i64>> = std::collections::HashMap::new();
    let r = assemble_dyn_scene(&[], &map, 0, &[], &[]).unwrap();
    assert_eq!(r.concat_count, 0);
    assert!(r.concat_vert.is_empty());
    assert!(r.concat_rod.is_empty());
    assert!(r.concat_tri.is_empty());
    assert_eq!(r.rod_count, 0);
    assert_eq!(r.shell_count, 0);
}

#[test]
fn a_stitch_index_past_the_object_is_named_not_a_panic() {
    let verts = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let color = vec![0.5; 9];
    let faces: [[u32; 3]; 1] = [[0, 1, 2]];
    let ind: Vec<i64> = vec![0, 1, 1, 7];
    let w: Vec<f64> = vec![1.0, 1.0, 0.0, 0.0];
    let mut obj = make_assemble_obj(
        "seam", "tri", &verts, &color, Some(&faces), None, None,
    );
    obj.stitch_ind = Some(&ind);
    obj.stitch_ind_cols = 4;
    obj.stitch_w = Some(&w);
    obj.stitch_w_cols = 4;
    let mut map = std::collections::HashMap::new();
    map.insert("seam".to_string(), vec![0i64, 1, 2]);
    let disp_idx = vec![("seam".to_string(), [0.0, 0.0, 0.0])];
    let err = assemble_dyn_scene(&[obj], &map, 3, &disp_idx, &[]).unwrap_err();
    let message = err.to_string();
    assert!(message.contains("\"seam\"") && message.contains("vertex 7"), "{message}");
}

#[test]
fn assemble_single_tri_object() {
    let verts = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let color = vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let faces: [[u32; 3]; 1] = [[0, 1, 2]];
    let mut obj = make_assemble_obj(
        "sheet", "tri", &verts, &color, Some(&faces), None, None,
    );
    obj.velocity = [1.0, 0.0, 0.0];
    let mut map = std::collections::HashMap::new();
    map.insert("sheet".to_string(), vec![0i64, 1, 2]);
    let disp_idx = vec![("sheet".to_string(), [10.0, 20.0, 30.0])];
    let r = assemble_dyn_scene(&[obj], &map, 3, &disp_idx, &[]).unwrap();
    assert_eq!(r.concat_count, 3);
    assert_eq!(r.concat_vert.len(), 9);
    assert_eq!(r.concat_tri, vec![0u32, 1, 2]);
    assert_eq!(r.shell_count, 1);
    assert_eq!(r.rod_count, 0);
    // Velocity scattered.
    assert_eq!(r.concat_vel[0], 1.0);
    assert_eq!(r.concat_vel[3], 1.0);
    assert_eq!(r.concat_vel[6], 1.0);
    // Displacement.
    assert_eq!(r.concat_displacement, vec![10.0, 20.0, 30.0]);
    // dmap: every vert points at object idx 0.
    assert_eq!(r.concat_vert_dmap, vec![0u32, 0, 0]);
}

#[test]
fn assemble_rod_object() {
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let c = vec![0.0; 9];
    let edges: [[u32; 2]; 2] = [[0, 1], [1, 2]];
    let obj = make_assemble_obj("rope", "rod", &v, &c, None, Some(&edges), None);
    let mut map = std::collections::HashMap::new();
    map.insert("rope".to_string(), vec![0i64, 1, 2]);
    let disp = vec![("rope".to_string(), [0.0, 0.0, 0.0])];
    let r = assemble_dyn_scene(&[obj], &map, 3, &disp, &[]).unwrap();
    assert_eq!(r.rod_count, 2);
    assert_eq!(r.concat_rod, vec![0u32, 1, 1, 2]);
}

#[test]
fn assemble_tet_object() {
    let v = vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let c = vec![0.0; 12];
    let faces: [[u32; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let tets: [[u32; 4]; 1] = [[0, 1, 2, 3]];
    let obj = make_assemble_obj(
        "block", "tet", &v, &c, Some(&faces), None, Some(&tets),
    );
    let mut map = std::collections::HashMap::new();
    map.insert("block".to_string(), vec![0i64, 1, 2, 3]);
    let disp = vec![("block".to_string(), [0.0, 0.0, 0.0])];
    let r = assemble_dyn_scene(&[obj], &map, 4, &disp, &[]).unwrap();
    // shell_count counts pure-shell triangles only; tet surfaces
    // come in phase 4 and are not part of shell_count.
    assert_eq!(r.shell_count, 0);
    assert_eq!(r.concat_tri.len() / 3, 4);
    assert_eq!(r.concat_tet, vec![0u32, 1, 2, 3]);
}

#[test]
fn assemble_collider_flag_when_pinned_endpoints() {
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let c = vec![0.0; 9];
    let faces: [[u32; 3]; 1] = [[0, 1, 2]];
    let pinned = vec![0i64, 1, 2];
    let mut obj =
        make_assemble_obj("sheet", "tri", &v, &c, Some(&faces), None, None);
    obj.pinned_indices = &pinned;
    let mut map = std::collections::HashMap::new();
    map.insert("sheet".to_string(), vec![0i64, 1, 2]);
    let disp = vec![("sheet".to_string(), [0.0, 0.0, 0.0])];
    let r = assemble_dyn_scene(&[obj], &map, 3, &disp, &[]).unwrap();
    assert_eq!(r.concat_tri_is_collider, vec![1u8]);
}

#[test]
fn assemble_uv_passthrough_for_shell() {
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let c = vec![0.0; 9];
    let faces: [[u32; 3]; 1] = [[0, 1, 2]];
    let uv: Vec<f64> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let mut obj = make_assemble_obj("s", "tri", &v, &c, Some(&faces), None, None);
    obj.uv = Some(&uv);
    let mut map = std::collections::HashMap::new();
    map.insert("s".to_string(), vec![0i64, 1, 2]);
    let disp = vec![("s".to_string(), [0.0, 0.0, 0.0])];
    let r = assemble_dyn_scene(&[obj], &map, 3, &disp, &[]).unwrap();
    assert_eq!(r.concat_uv, uv);
}

#[test]
fn assemble_cross_stitch_remaps() {
    let va = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let vb = vec![5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 5.0, 1.0, 0.0];
    let c = vec![0.0; 9];
    let fa: [[u32; 3]; 1] = [[0, 1, 2]];
    let fb: [[u32; 3]; 1] = [[0, 1, 2]];
    let oa = make_assemble_obj("a", "tri", &va, &c, Some(&fa), None, None);
    let ob = make_assemble_obj("b", "tri", &vb, &c, Some(&fb), None, None);
    let mut map = std::collections::HashMap::new();
    map.insert("a".to_string(), vec![0i64, 1, 2]);
    map.insert("b".to_string(), vec![3i64, 4, 5]);
    let disp = vec![
        ("a".to_string(), [0.0, 0.0, 0.0]),
        ("b".to_string(), [0.0, 0.0, 0.0]),
    ];
    // 6-wide: source bary over a's verts (slots 0..2 -> src_map),
    // target bary over b's verts (slots 3..5 -> tgt_map).
    let cs_ind = vec![0i64, 1, 2, 0, 1, 2];
    let cs_w = vec![0.2, 0.3, 0.5, 0.5, 0.25, 0.25];
    let cs = CrossStitch {
        source_name: "a",
        target_name: "b",
        ind: &cs_ind,
        weights: &cs_w,
        k: 1,
        stitch_stiffness: 2.5,
        rest_length: None,
        rest_mode: None,
    };
    let r = assemble_dyn_scene(&[oa, ob], &map, 6, &disp, &[cs]).unwrap();
    // source a[0,1,2] -> 0,1,2; target b[0,1,2] -> 3,4,5.
    assert_eq!(r.concat_stitch_ind, vec![0i64, 1, 2, 3, 4, 5]);
    assert_eq!(r.concat_stitch_w, cs_w);
    assert_eq!(r.concat_stitch_stiffness, vec![2.5f32]);
    // No rest length named: the row derives its rest length.
    assert_eq!(r.concat_stitch_rest_mode, vec![STITCH_REST_DERIVED]);
    assert_eq!(r.concat_stitch_rest_length, vec![0.0]);
}

#[test]
fn assemble_cross_stitch_carries_rest_lengths_per_row() {
    let va = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let vb = vec![0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    let ca = vec![0.0; 9];
    let faces: [[u32; 3]; 1] = [[0, 1, 2]];
    let oa = make_assemble_obj("a", "tri", &va, &ca, Some(&faces), None, None);
    let ob = make_assemble_obj("b", "tri", &vb, &ca, Some(&faces), None, None);
    let mut map = std::collections::HashMap::new();
    map.insert("a".to_string(), vec![0i64, 1, 2]);
    map.insert("b".to_string(), vec![3i64, 4, 5]);
    let disp = vec![
        ("a".to_string(), [0.0, 0.0, 0.0]),
        ("b".to_string(), [0.0, 0.0, 0.0]),
    ];
    let cs_ind = vec![0i64, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2];
    let cs_w = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0].repeat(3);
    let lengths = [0.4, 0.0, 0.0];
    let modes = [STITCH_REST_AUTHORED, STITCH_REST_DERIVED, STITCH_REST_INITIAL];
    let cs = CrossStitch {
        source_name: "a",
        target_name: "b",
        ind: &cs_ind,
        weights: &cs_w,
        k: 3,
        stitch_stiffness: 1.0,
        rest_length: Some(&lengths),
        rest_mode: Some(&modes),
    };
    let r = assemble_dyn_scene(&[oa, ob], &map, 6, &disp, &[cs]).unwrap();
    assert_eq!(r.concat_stitch_rest_mode, modes.to_vec());
    assert_eq!(r.concat_stitch_rest_length, vec![0.4, 0.0, 0.0]);

    // An authored row must carry a finite positive length.
    for bad in [0.0, -1.0, f64::NAN] {
        let lengths = [bad];
        let modes = [STITCH_REST_AUTHORED];
        let cs = CrossStitch {
            source_name: "a",
            target_name: "b",
            ind: &cs_ind[..6],
            weights: &cs_w[..6],
            k: 1,
            stitch_stiffness: 1.0,
            rest_length: Some(&lengths),
            rest_mode: Some(&modes),
        };
        let oa = make_assemble_obj("a", "tri", &va, &ca, Some(&faces), None, None);
        let ob = make_assemble_obj("b", "tri", &vb, &ca, Some(&faces), None, None);
        let err = assemble_dyn_scene(&[oa, ob], &map, 6, &disp, &[cs]).unwrap_err();
        assert!(matches!(err, SceneAssemblyError::StitchRestLength { .. }));
    }
}

#[test]
fn assemble_static_scene_offsets_faces() {
    let v1 = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let v2 = vec![5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 5.0, 1.0, 0.0];
    let f1: [[u32; 3]; 1] = [[0, 1, 2]];
    let f2: [[u32; 3]; 1] = [[0, 1, 2]];
    let so1 = AssembleStaticObject {
        name: "g1",
        vertex_world: &v1,
        color: [0.5, 0.5, 0.5],
        faces: Some(&f1),
        n_faces: 1,
        position: [0.0, 0.0, 0.0],
    };
    let so2 = AssembleStaticObject {
        name: "g2",
        vertex_world: &v2,
        color: [0.5, 0.5, 0.5],
        faces: Some(&f2),
        n_faces: 1,
        position: [0.0, 0.0, 0.0],
    };
    let disp = vec![
        ("g1".to_string(), [0.0, 0.0, 0.0]),
        ("g2".to_string(), [0.0, 0.0, 0.0]),
    ];
    let r = assemble_static_scene(&[so1, so2], &disp).unwrap();
    // Six vertices, two triangles with offsets (0,1,2) and (3,4,5).
    assert_eq!(r.static_vert.len(), 18);
    assert_eq!(r.static_tri, vec![0u32, 1, 2, 3, 4, 5]);
    assert_eq!(r.static_vert_dmap, vec![0u32, 0, 0, 1, 1, 1]);
}

#[test]
fn assemble_static_scene_refuses_an_object_without_faces() {
    // A faceless static contributes nothing to the collision mesh; skipping
    // it would remove an obstacle from the scene, so it is refused.
    let v = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let so = AssembleStaticObject {
        name: "dowel",
        vertex_world: &v,
        color: [0.5, 0.5, 0.5],
        faces: None,
        n_faces: 0,
        position: [0.0, 0.0, 0.0],
    };
    let disp = vec![("dowel".to_string(), [0.0, 0.0, 0.0])];
    let err = assemble_static_scene(&[so], &disp).unwrap_err();
    assert!(matches!(
        err,
        SceneAssemblyError::StaticObjectWithoutFaces { ref name } if name == "dowel"
    ));
}

#[test]
fn shrink_strain_limit_conflict_detected() {
    let sx = vec![1.0, 0.5];
    let sy = vec![1.0, 1.0];
    let sl = vec![0.0, 0.1];
    let r = check_shell_shrink_strain_limit_conflict(&sx, &sy, &sl);
    assert_eq!(r, Some((1, 0.5, 1.0, 0.1)));
}

#[test]
fn shrink_strain_limit_no_conflict_when_strain_zero() {
    let sx = vec![0.5, 0.5];
    let sy = vec![1.0, 1.0];
    let sl = vec![0.0, 0.0];
    let r = check_shell_shrink_strain_limit_conflict(&sx, &sy, &sl);
    assert_eq!(r, None);
}
