// File: crates/ppf-cts-core/src/kernels/scene_build/index_map.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// `build_index_map`: the per-object `local -> global` index assignment
// (rod-first, shell-after, finalize). Mirrors `add_entry` + finalize
// loops in `Scene.build`. Every pass hands an object one contiguous run
// of slots; `renumber_runs` then reorders each run for memory locality.

use std::collections::BTreeMap;
use std::ops::Range;

/// One dynamic object as seen by the index-map builder. The index-map
/// stage only needs topology plus the vertex count; the vertex /
/// transform payload is consumed by later stages of the assembly
/// kernel.
#[derive(Debug, Clone)]
pub struct IndexMapObject<'a> {
    pub name: &'a str,
    pub n_verts: usize,
    pub edges: Option<&'a [[u32; 2]]>,
    pub faces: Option<&'a [[u32; 3]]>,
    pub tets: Option<&'a [[u32; 4]]>,
}

/// Result of `build_index_map`. `concat_count` is the global vertex
/// count after the build and finalize passes.
#[derive(Debug, Default)]
pub struct IndexMapResult {
    pub map_by_name: BTreeMap<String, Vec<i64>>,
    pub rod_vert_range: (usize, usize),
    pub shell_vert_range: (usize, usize),
    pub concat_count: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum SceneBuildError {
    #[error("vertex map for {name:?} has unassigned slot {i} after finalization")]
    UnassignedSlot { name: String, i: usize },
}

/// Walk a topology entry (rows of vertex indices) and assign global
/// slots to anything not yet assigned.
#[inline]
fn add_entry<I: Iterator<Item = u32>>(
    obj_name: &str,
    iter: I,
    map_by_name: &mut BTreeMap<String, Vec<i64>>,
    concat_count: &mut usize,
) {
    for vi_u in iter {
        let vi = vi_u as i64;
        // Skip if already assigned.
        let already = map_by_name
            .get(obj_name)
            .and_then(|m| m.get(vi as usize).copied())
            .unwrap_or(-1);
        if already >= 0 {
            continue;
        }
        let new_idx = *concat_count as i64;
        *concat_count += 1;
        if let Some(m) = map_by_name.get_mut(obj_name) {
            m[vi as usize] = new_idx;
        }
    }
}

/// The vertex groups an object's elements couple.
fn elements<'a>(obj: &IndexMapObject<'a>) -> impl Iterator<Item = &'a [u32]> {
    let edges = obj.edges.unwrap_or(&[]).iter().map(|e| &e[..]);
    let faces = obj.faces.unwrap_or(&[]).iter().map(|f| &f[..]);
    let tets = obj.tets.unwrap_or(&[]).iter().map(|t| &t[..]);
    edges.chain(faces).chain(tets)
}

/// Each vertex's place in a breadth-first walk over the object's elements,
/// started for every connected piece at a vertex far from the others.
fn breadth_first_rank(obj: &IndexMapObject<'_>) -> Vec<u32> {
    let n = obj.n_verts;
    let mut offset = vec![0usize; n + 1];
    for e in elements(obj) {
        for &v in e {
            offset[v as usize + 1] += e.len() - 1;
        }
    }
    for i in 0..n {
        offset[i + 1] += offset[i];
    }
    let mut cursor = offset.clone();
    let mut neighbor = vec![0u32; offset[n]];
    for e in elements(obj) {
        for (a, &v) in e.iter().enumerate() {
            for (b, &w) in e.iter().enumerate() {
                if a != b {
                    neighbor[cursor[v as usize]] = w;
                    cursor[v as usize] += 1;
                }
            }
        }
    }
    let walk = |start: u32, seen: &mut [bool], out: &mut Vec<u32>| {
        let mut head = out.len();
        seen[start as usize] = true;
        out.push(start);
        while head < out.len() {
            let v = out[head] as usize;
            head += 1;
            for &w in &neighbor[offset[v]..offset[v + 1]] {
                if !seen[w as usize] {
                    seen[w as usize] = true;
                    out.push(w);
                }
            }
        }
    };
    let mut probed = vec![false; n];
    let mut seen = vec![false; n];
    let mut order: Vec<u32> = Vec::with_capacity(n);
    let mut piece: Vec<u32> = Vec::new();
    for v in 0..n as u32 {
        if !seen[v as usize] {
            piece.clear();
            walk(v, &mut probed, &mut piece);
            walk(piece[piece.len() - 1], &mut seen, &mut order);
        }
    }
    let mut rank = vec![0u32; n];
    for (place, &v) in order.iter().enumerate() {
        rank[v as usize] = place as u32;
    }
    rank
}

/// Reorder an object's vertices inside each of its slot runs so that vertices
/// sharing an element lie close in memory.
///
/// Every pass over the matrix and the vertex arrays reads a vertex together
/// with its neighbors. A tetrahedralized or decimated mesh arrives in an order
/// that scatters them, and those reads then miss the cache. Only the order
/// inside a run changes, so the ranges the runs make up hold the same vertices.
///
/// AN ORDER THAT IS ALREADY LOCAL IS KEPT, such as a grid's or a rod's: the new
/// one is taken only when it at least halves the summed distance between the
/// vertices of an element.
fn renumber_runs(obj: &IndexMapObject<'_>, runs: &[Range<usize>], map: &mut [i64]) {
    // An element naming a vertex the object does not have is reported by the
    // stages that read its position, not here.
    if elements(obj).flatten().any(|&v| v as usize >= map.len()) {
        return;
    }
    let mut run_of = vec![usize::MAX; map.len()];
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); runs.len()];
    for (v, &slot) in map.iter().enumerate() {
        if let Some(r) = runs.iter().position(|run| run.contains(&(slot as usize))) {
            run_of[v] = r;
            members[r].push(v as u32);
        }
    }
    // Two runs lie a fixed distance apart whatever the order inside them, so
    // only the pairs within a run are counted.
    let spread = |map: &[i64]| -> u64 {
        elements(obj)
            .flat_map(|e| (1..e.len()).flat_map(move |b| (0..b).map(move |a| (e[a], e[b]))))
            .filter(|&(a, b)| run_of[a as usize] == run_of[b as usize])
            .map(|(a, b)| map[a as usize].abs_diff(map[b as usize]))
            .sum()
    };
    let rank = breadth_first_rank(obj);
    let mut renumbered = map.to_vec();
    for (run, member) in runs.iter().zip(&mut members) {
        member.sort_unstable_by_key(|&v| rank[v as usize]);
        for (slot, &v) in run.clone().zip(member.iter()) {
            renumbered[v as usize] = slot as i64;
        }
    }
    if 2 * spread(&renumbered) < spread(map) {
        map.copy_from_slice(&renumbered);
    }
}

/// Whether `kept` is an order this scene's slots allow: every object's vertices,
/// each once, inside the slot runs the scene gives them.
fn fits(
    kept: &BTreeMap<String, Vec<i64>>,
    objects: &[IndexMapObject<'_>],
    runs: &[Vec<Range<usize>>],
    map_by_name: &BTreeMap<String, Vec<i64>>,
    concat_count: usize,
) -> bool {
    let mut taken = vec![false; concat_count];
    kept.len() == map_by_name.len()
        && objects.iter().zip(runs).all(|(obj, runs)| {
            let (Some(old), Some(new)) = (kept.get(obj.name), map_by_name.get(obj.name)) else {
                return false;
            };
            old.len() == new.len()
                && old.iter().zip(new).all(|(&old, &new)| {
                    let run = runs.iter().find(|run| run.contains(&(new as usize)));
                    old >= 0
                        && run.is_some_and(|run| run.contains(&(old as usize)))
                        && !std::mem::replace(&mut taken[old as usize], true)
                })
        })
}

/// Run the rod-first, shell-after, finalize index-map construction
/// from `Scene.build`, then order each object's vertices for locality.
///
/// `kept` is the order that frames already on disk are written in. It is
/// returned as it is where the scene still allows it, so those frames stay
/// readable; otherwise the scene gets its own order, and the caller refuses to
/// put that beside the frames.
pub fn build_index_map(
    objects: &[IndexMapObject<'_>],
    kept: Option<&BTreeMap<String, Vec<i64>>>,
) -> Result<IndexMapResult, SceneBuildError> {
    // 1. Initialize per-object map (-1 sentinel).
    let mut map_by_name: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    for obj in objects {
        map_by_name.insert(obj.name.to_string(), vec![-1i64; obj.n_verts]);
    }

    let mut concat_count: usize = 0;
    // The slots each pass gave each object, one contiguous run a pass.
    let mut runs: Vec<Vec<Range<usize>>> = vec![Vec::new(); objects.len()];

    // 2. Rod indexing (objects with edges, no tets).
    for (obj, runs) in objects.iter().zip(&mut runs) {
        let first = concat_count;
        if obj.tets.is_some() {
            continue;
        }
        if let Some(edges) = obj.edges {
            add_entry(
                obj.name,
                edges.iter().flat_map(|e| e.iter().copied()),
                &mut map_by_name,
                &mut concat_count,
            );
        }
        runs.push(first..concat_count);
    }
    let rod_vert_range = (0, concat_count);

    // 3. Shell indexing for non-tet objects (mirrors Python's first
    //    pass over `obj.get("F")` for non-tets).
    for (obj, runs) in objects.iter().zip(&mut runs) {
        let first = concat_count;
        if obj.tets.is_some() {
            continue;
        }
        if let Some(faces) = obj.faces {
            add_entry(
                obj.name,
                faces.iter().flat_map(|f| f.iter().copied()),
                &mut map_by_name,
                &mut concat_count,
            );
        }
        runs.push(first..concat_count);
    }
    let shell_vert_range = (rod_vert_range.1, concat_count);

    // 4. Surface pass for everyone with faces (incl. tet surfaces).
    for (obj, runs) in objects.iter().zip(&mut runs) {
        let first = concat_count;
        if let Some(faces) = obj.faces {
            add_entry(
                obj.name,
                faces.iter().flat_map(|f| f.iter().copied()),
                &mut map_by_name,
                &mut concat_count,
            );
        }
        runs.push(first..concat_count);
    }

    // 4.5 Loose pass: a vertex of a NON-tet object that is referenced by no
    //     edge or face (a SAND grain, or a detached vertex) is a
    //     contact-participating vertex, not an interior one. Assign these now,
    //     before the interior finalize, so the global order is
    //     `[ ..element surface.. | loose/grains | tet-interior ]`. The only
    //     non-contact vertices are tet-interior-only verts (handled by the
    //     finalize below), which keeps the contact-vertex range contiguous from
    //     0 for every mix of object types (solid/shell/rod/PDRD/sand).
    for (obj, runs) in objects.iter().zip(&mut runs) {
        let first = concat_count;
        if obj.tets.is_some() {
            continue;
        }
        add_entry(
            obj.name,
            0..obj.n_verts as u32,
            &mut map_by_name,
            &mut concat_count,
        );
        runs.push(first..concat_count);
    }

    // 5. Finalize: assign any remaining -1 vertices a fresh global slot. After
    //    the loose pass these are exactly the tet-interior-only verts of tet
    //    objects, so they land at the tail (>= surface_vert_count).
    for (obj, runs) in objects.iter().zip(&mut runs) {
        let first = concat_count;
        let n = obj.n_verts;
        for i in 0..n {
            let cur = map_by_name
                .get(obj.name)
                .and_then(|m| m.get(i).copied())
                .unwrap_or(-1);
            if cur >= 0 {
                continue;
            }
            let new_idx = concat_count as i64;
            concat_count += 1;
            if let Some(m) = map_by_name.get_mut(obj.name) {
                m[i] = new_idx;
            }
        }
        runs.push(first..concat_count);
    }

    // Sanity: every entry should be non-negative now.
    for (name, m) in &map_by_name {
        for (i, &v) in m.iter().enumerate() {
            if v < 0 {
                return Err(SceneBuildError::UnassignedSlot {
                    name: name.clone(),
                    i,
                });
            }
        }
    }

    match kept.filter(|kept| fits(kept, objects, &runs, &map_by_name, concat_count)) {
        Some(kept) => map_by_name.clone_from(kept),
        None => {
            for (obj, runs) in objects.iter().zip(&runs) {
                if let Some(map) = map_by_name.get_mut(obj.name) {
                    renumber_runs(obj, runs, map);
                }
            }
        }
    }

    Ok(IndexMapResult {
        map_by_name,
        rod_vert_range,
        shell_vert_range,
        concat_count,
    })
}
