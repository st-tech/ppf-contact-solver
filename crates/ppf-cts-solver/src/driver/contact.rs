// File: crates/ppf-cts-solver/src/driver/contact.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! The contact subsystem: the broad phase, the barrier and friction assembly,
//! the ACCD line search and the intersection gate, wired into one step.
//!
//! # Three things make this solver penetration-free, and the barrier is not one
//!
//! The contact barrier is a CUBIC energy, finite at the surface with a finite
//! gradient there. It has no pole, so it BOUNDS NOTHING: a large enough step
//! walks straight through it. What prevents a crossing is [`Contact::line_search`],
//! which refuses the fraction of a step that would cross, plus
//! [`Contact::check_intersection`], which reports a crossing that got through
//! anyway. The barrier's job is to make the configurations near a contact
//! expensive, not to make them unreachable.
//!
//! All three are live here. A build with the barrier and only one of the other
//! two would COMPLETE and exit 0 with surfaces passed through each other, which
//! is the one outcome worse than refusing the scene, and it is why contact was
//! refused whole until the three arrived together.
//!
//! # The split
//!
//! | shared C++ | here, in Rust |
//! |---|---|
//! | the closest-point coefficients, the barrier, the dynamic stiffness, friction, the widening onto a contact's vertices (`entrypoints/shim_contact.cpp` over the neutral bodies) | which pairs, in what order, and where each result is scattered |
//! | the CCD line search: the traversal, the pair filters and all four ACCD sweeps (`contact/ccd_sweep.kernel.cpp` over `contact/accd.hpp`) | the seed, the dispatch order, and the reduce over the two per-primitive arrays |
//! | the pierce predicate and the allowance rule (`intersection.rs`) | which pairs are candidates |
//!
//! Not one force, Hessian, distance or barrier term is computed in this file,
//! and with the line search on the device not one time of impact is either: no
//! candidate pair is held anywhere.
//!
//! # The scatter is serial, and that is not a performance compromise
//!
//! `compute::atomic_add` on the host seam is a plain read, add and write back,
//! so two contacts sharing a vertex or a CSR slot make a parallel scatter a
//! DATA RACE rather than a different fold order. Every pass below evaluates
//! over disjoint candidate ranges and scatters in one serial pass in ascending
//! pair order, which is also what makes the assembled matrix independent of the
//! thread count.
//!
//! NOTHING HERE CUTS A RANGE ITSELF. Which passes may be split and which must
//! run as one ascending pass is DECLARED, in `super::kernels`, as each row's
//! `Scatter`; the backend reads that and decides the width. The four
//! narrow-phase visitors and the three collision-mesh ones are `Disjoint`,
//! because each candidate pair writes its own staging slot and folds nothing;
//! the force scatters that read those slots are `Atomic`, which is what keeps
//! them serial.
//!
//! # The candidate set is chunked, and the chunk bound is memory
//!
//! One candidate pair stages 144 floats of extended Hessian, so a scene with a
//! million candidates would stage half a gigabyte. The walk therefore runs in
//! fixed-size chunks: evaluate a chunk in parallel, scatter it, move on. Chunks
//! are taken in ascending order and each is scattered before the next is
//! evaluated, so the result is the same at any chunk size.

use crate::data::{DataSet, ParamSet};

use super::ccd::{self, Filter};
use ppf_cts_compute::{AllocLabel, Device, EncoderExt, Fault, ReadbackBuffer, StagedBuffer};
#[cfg(test)]
use ppf_cts_compute::Pod;
use super::kernels::OverlapFirstFlaggedLeafArgs;
use super::dyncsr::{DeviceStaging, DynCsrMat, BLOCKS_PER_PAIR};
use super::fixedcsr::FixedCsr;
use super::intersection::{self, Report};
use super::kernels::{
    AabbEdgeContactQueryArgs, AabbEdgeContactQueryMaskedArgs, AabbEdgeScanQueryArgs,
    AabbEdgeScanQueryMaskedArgs,
    AabbLeafActiveArgs, AabbPointContactQueryArgs, AabbPointContactQueryMaskedArgs,
    AabbVertexScanQueryMaskedArgs,
    AabbVertexScanQueryArgs, CcdCollisionEdgeEdgeArgs, CcdCollisionPointFaceC2mArgs,
    CcdCollisionPointFaceM2cArgs, CcdEdgeEdgeArgs, CcdPointEdgeArgs, CcdPointFaceArgs, CcdPointPointArgs,
    CollisionEdgeEdgeTraverseArgs,
    CollisionPointFaceC2mTraverseArgs,
    CollisionPointFaceM2cTraverseArgs,
    ContactEdgeEdgeCollectArgs, ContactEdgeEdgeGatherArgs, ContactEdgeEdgeListArgs,
    ContactEdgeEdgePairsArgs, ContactPointEdgeListArgs, ContactPointEdgePairsArgs,
    ContactPointFaceListArgs, ContactPointFacePairsArgs, ContactPointPointListArgs,
    ContactPointPointPairsArgs,
    EdgeCentroidArgs, FaceCentroidArgs, VecFillArgs, VecFillU32Args,
    VertexCentroidArgs};
use super::lbvh::{self, Aabb, Tree};
use super::scene::{Fatal, FatalResult};
use super::bvh;

/// The four contact types, in the order the assembly dispatches them.
///
/// The order is part of the answer: `force` and the two matrices are fp32
/// running sums, so a permutation of the four passes is a different last bit in
/// every entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    PointFace,
    PointEdge,
    PointPoint,
    EdgeEdge,
}

/// The record of a pass that deposits contacts: the fields every contact embed
/// (`Contact*PairsArgs`) and collision-mesh pass (`Collision*TraverseArgs`) fills the
/// same way from its inputs `a`, its force and fixed-value outputs, its dynamic
/// slab and its pair or query count, followed by the pass's own fields.
macro_rules! traverse_record {
    ($ty:ident, $a:ident, $force:ident, $out_fixed_value:ident, $dyn_stage:ident, $queries:ident;
     $($field:ident $(: $value:expr)?),* $(,)?) => {
        $ty {
            x0: $a.x0,
            x: $a.x,
            vertex_prop: $a.vertex_prop,
            start_link_index: $a.start_link.index,
            start_link_offset: $a.start_link.offset,
            has_start_link: $a.start_link.present,
            fixed_index: $a.fixed_index,
            fixed_offset: $a.fixed_offset,
            fixed_value: $a.fixed_value,
            row_count: $a.row_count,
            friction_mode: $a.friction_mode,
            friction_eps: $a.friction_eps,
            memory_word0: $a.memory.memory_word0,
            memory_word1: $a.memory.memory_word1,
            memory_slip: $a.memory.memory_slip,
            memory_count: $a.memory.memory_count,
            record_word0: $a.memory.record_word0,
            record_word1: $a.memory.record_word1,
            record_vertex: $a.memory.record_vertex,
            record_float: $a.memory.record_float,
            record_count: $a.memory.record_count,
            record_capacity: $a.memory.record_capacity,
            friction_load: $a.memory.friction_load,
            friction_cone: $a.memory.friction_cone,
            dt: $a.dt,
            out_vertex_force: $force,
            out_fixed_value: $out_fixed_value,
            dyn_claim: $dyn_stage.claim,
            dyn_row: $dyn_stage.row,
            dyn_column: $dyn_stage.column,
            dyn_block: $dyn_stage.block,
            dyn_capacity: $dyn_stage.capacity,
            statistics_contact_count: $a.statistics.contact_count,
            statistics_contact_count_size: $a.statistics.contact_count_size,
            statistics_object_index: $a.statistics.object_index,
            statistics_object_index_size: $a.statistics.object_index_size,
            count: $queries as u32,
            seam_arena_count: 0,
            $($field $(: $value)?),*
        }
    };
}

impl Kind {
    const ORDER: [Kind; 4] = [
        Kind::PointFace,
        Kind::PointEdge,
        Kind::PointPoint,
        Kind::EdgeEdge,
    ];
}

/// The contact subsystem's per-run state.
/// Write a rest-pose static array to the device, once.
///
/// # Safety
/// `source` must address `count` elements for the call's duration.
unsafe fn stage_static<D: Device, T: ppf_cts_compute::Pod + Default>(
    device: &mut D,
    buffer: &mut ppf_cts_compute::Buffer<T>,
    source: *const T,
    count: usize,
    label: &'static str,
) -> FatalResult<()> {
    buffer.size(device, count, AllocLabel(label))?;
    if count > 0 {
        buffer.write(device, 0, std::slice::from_raw_parts(source, count))?;
    }
    Ok(())
}

/// The mesh topology, as handles the caller already owns.
///
/// `SolverState` seeds `mesh_face` and `mesh_edge` once at `allocate`, and the
/// mesh does not move after the build, so what the contact subsystem needs is
/// the two handles rather than its own copies. Carried as one value so the five
/// methods that read topology take one parameter instead of two.
#[derive(Clone, Copy)]
pub struct MeshRefs {
    pub face: ppf_cts_compute::Handle,
    pub edge: ppf_cts_compute::Handle,
    /// The per-vertex properties. Staged rather than static, because the
    /// plastic creep still writes them on the host, but device-resident all the
    /// same, so the subsystems that read them take the handle.
    pub vertex_prop: ppf_cts_compute::Handle,
    pub face_prop: ppf_cts_compute::Handle,
    pub edge_prop: ppf_cts_compute::Handle,
    pub vertex_param: ppf_cts_compute::Handle,
    pub face_param: ppf_cts_compute::Handle,
    pub edge_param: ppf_cts_compute::Handle,
    /// The fixed sparsity pattern. Build-time and never rewritten, so the host
    /// readers keep the `DataSet` copy and these agree with it for the run.
    pub fixed_index: ppf_cts_compute::Handle,
    pub fixed_offset: ppf_cts_compute::Handle,
    /// The three neighbor adjacencies, each as its index array and row offsets.
    ///
    /// A table the scene does not carry is `Handle::NONE` here, beside a zero
    /// `has_*` flag the visitors branch on. The flag is what the body reads,
    /// because a body cannot ask whether a buffer is null on a target where a
    /// buffer cannot be null.
    pub vertex_edge_index: ppf_cts_compute::Handle,
    pub vertex_edge_offset: ppf_cts_compute::Handle,
    pub has_vertex_edge: u32,
    pub vertex_face_index: ppf_cts_compute::Handle,
    pub vertex_face_offset: ppf_cts_compute::Handle,
    pub has_vertex_face: u32,
    pub edge_face_index: ppf_cts_compute::Handle,
    pub edge_face_offset: ppf_cts_compute::Handle,
    pub has_edge_face: u32,
    /// Allow Existing Intersections' link table; see [`StartLinkRefs`].
    pub start_link: StartLinkRefs,
    /// Whether any vertex material, and any edge material, carries a contact
    /// offset. The final gate's two proximity walks compare a distance against
    /// the sum of two offsets, so with none they can report nothing. Read off
    /// the live tables, since materials may be animated.
    pub vertex_offset: bool,
    pub edge_offset: bool,
}

// Credit: keqingsdog proposed reusing the edge-edge contact geometry so the
// CPU's ordered pass only deposits (GitHub issue #175).
/// The pairs one query's edge-edge cache holds. A query that finds more walks
/// the tree again in the gather, which is correct and only slower, so this is
/// a cost knob and not a limit.
const EDGE_EDGE_CACHE_PAIRS: usize = 16;

/// Queries per chunk of the edge-edge cache, which bounds its memory at
/// `EDGE_EDGE_CACHE_CHUNK * (EDGE_EDGE_CACHE_PAIRS + 1)` words whatever the
/// scene.
const EDGE_EDGE_CACHE_CHUNK: usize = 65_536;

/// The smallest contact gap among each tree's leaves: what every leaf box is
/// known to reach past its primitive, and so what a sweep's query box need not
/// (`ccd_query_margin`).
struct TreeGaps {
    face: f32,
    edge: f32,
    vertex: f32,
    collider_face: f32,
    collider_edge: f32,
}

impl TreeGaps {
    fn of(data: &DataSet) -> Self {
        fn least(gaps: impl Iterator<Item = f32>) -> f32 {
            gaps.reduce(f32::min).unwrap_or(0.0)
        }
        let own = &data.param_arrays;
        let collider = &data.constraint.mesh.param_arrays;
        // Safety: both array sets belong to the live `DataSet`.
        unsafe {
            TreeGaps {
                face: least(super::scene::slice(&own.face).iter().map(|p| p.ghat)),
                edge: least(super::scene::slice(&own.edge).iter().map(|p| p.ghat)),
                vertex: least(super::scene::slice(&own.vertex).iter().map(|p| p.ghat)),
                collider_face: least(super::scene::slice(&collider.face).iter().map(|p| p.ghat)),
                collider_edge: least(super::scene::slice(&collider.edge).iter().map(|p| p.ghat)),
            }
        }
    }
}

pub struct Contact {
    /// The device fold's levels; see [`super::reduce::DeviceFold`]. The line
    /// search's two time-of-impact arrays are reduced through it rather than
    /// downloaded and folded on the host.
    fold: super::reduce::DeviceFold,
    /// The ladder that reduces the two overlap report arrays to the one slot
    /// [`Contact::collect_assembly_overlap`] reads.
    overlap_fold: super::reduce::DeviceWordFold,
    /// The scene's per-vertex inverse rolling inertia and angular velocity,
    /// staged once. Non-zero inertia is what makes a vertex a SAND grain; the
    /// omega is what the point-point visitor turns into the contact-point slip
    /// the friction term sees. Both are inert for a scene with no grain.
    grain_inv_inertia: StagedBuffer<f32>,
    /// How many grains the scene carries, so a grain-free scene pays one
    /// comparison and no readback.
    grains: usize,
    /// The three per-vertex friction accumulators, WRITTEN BY THE KERNEL.
    ///
    /// The fused point-point traversal accumulates into them by atomics,
    /// straight into the per-vertex arrays, with no per-pair staging.
    /// The three trees the broad phase walks, over the faces, the edges and
    /// the surface vertices, rebuilt each step.
    face_tree: Tree,
    edge_tree: Tree,
    vertex_tree: Tree,
    /// The Morton codes the tree build sorts, persistent across steps.
    morton: ReadbackBuffer<u32>,
    /// The tree build's own staging, persistent for the same reason.
    tree_build: super::lbvh::BuildScratch,
    /// The query boxes, one per surface vertex and one per edge.
    ///
    /// PLAIN DEVICE BUFFERS, WITH NO HOST MIRROR. A query kernel writes them
    /// and the broad-phase walk reads them through a handle, so no host reader
    /// ever names an element: the box is built inside the dispatch that
    /// traverses with it and the value never leaves the device. A mirror here
    /// would be a download per pass with nothing to consume it.
    point_query: ppf_cts_compute::Buffer<Aabb>,
    edge_query: ppf_cts_compute::Buffer<Aabb>,
    /// The intersection scan's own query boxes, which carry no ghat margin.
    /// Device-resident for the reason above: the scan walks them by handle.
    scan_edge_query: ppf_cts_compute::Buffer<Aabb>,
    scan_vertex_query: ppf_cts_compute::Buffer<Aabb>,
    /// Centroid scratch for the per-step tree rebuild.
    cx: ReadbackBuffer<f32>,
    cy: ReadbackBuffer<f32>,
    cz: ReadbackBuffer<f32>,
    /// The dynamic (contact) Hessian, whose pattern is discovered per step.
    pub matrix: DynCsrMat,
    /// The flattened form the linear operator reads, rebuilt after each
    /// assembly.
    pub flat: super::dyncsr::Flat,
    pub transpose: super::dyncsr::Transpose,
    /// The intersection scan's own device buffers: the two per-element flag
    /// arrays, the bounded record array and its claim counter. Persistent
    /// across steps for the reason every other buffer here is, and the only
    /// state the scan carries now that its four walks run on the device.
    scan: intersection::ScanState,
    /// Per-primitive time of impact, one slot per query, min-folded by the six
    /// CCD sweeps and reduced once by `reduce::DeviceFold::min`.
    ///
    /// `toi_vertex` IS AS WIDE AS THE WIDER OF TWO INDEX SPACES: the
    /// collider-to-mesh pass writes at the COLLIDER vertex index into the same
    /// array the three dynamic vertex sweeps write, so the allocation takes the
    /// larger of the two counts.
    toi_vertex: ReadbackBuffer<f32>,
    toi_edge: ReadbackBuffer<f32>,
    /// The overlapping-start report, `ccd::OVERLAP_WORDS` words per query.
    ///
    /// ALLOCATED AS `u32` RATHER THAN AS A RECORD MIRROR so one buffer serves
    /// both the `[[seam::pod(24)]]` field and the `vec_fill_u32` that clears it
    /// before every line search; see `ccd::decode_overlap`.
    overlap_vertex: ReadbackBuffer<u32>,
    overlap_edge: ReadbackBuffer<u32>,
    /// A real zero-length allocation, for a scene that authored no collision
    /// window.
    ///
    /// A generated entry resolves every buffer it is handed BEFORE the body
    /// runs, so an absent mask cannot be `Handle::NONE`, which carries
    /// `u32::MAX` as its arena. The `has_active` flag beside it is what the
    /// body reads; this only has to be resolvable.
    empty_mask: ppf_cts_compute::Buffer<u32>,
    /// The compact pair lists, one a contact kind.
    pairs: PairLists,
    /// THE EDGE-EDGE PAIR CACHE, for a device that takes the staged form of
    /// the edge-edge list (`Device::launch_or_staged`): per query of one
    /// chunk, how many pairs the collect pass found, and the first
    /// `EDGE_EDGE_CACHE_PAIRS` of them. Sized on first use, so a device that
    /// never stages holds none.
    edge_cache_count: ppf_cts_compute::Buffer<u32>,
    edge_cache_other: ppf_cts_compute::Buffer<u32>,
    /// The surface vertices that belong to no edge, which the line search's
    /// point-edge sweep queries (`ccd_point_edge`). Listed once at
    /// `initialize()` because the topology never changes; a scene with no
    /// such vertex holds a real zero-length allocation and dispatches nothing.
    edgeless_vertex: ppf_cts_compute::Buffer<u32>,
    edgeless_vertices: usize,
    /// How many edges are rods, the only ones that carry a mass of their own
    /// and the only ones the final gate's edge-edge walk is about.
    rod_edges: usize,
    vertices: usize,
    surface_vertices: usize,
    faces: usize,
    edges: usize,
    /// How many self-contact pairs the last assembly deposited.
    assembled: u64,
    /// How many collision-mesh pairs the last assembly deposited, a count of
    /// its own because the self-contact assembly runs after it.
    collider_assembled: u64,
    /// One tally per self-contact kind, downloaded together after all passes.
    /// The host widens each count before summing, preserving the u64 total.
    assembled_device: ReadbackBuffer<u32>,
    /// The fused collider passes' tally: slot 0 counts ACCEPTED contacts and
    /// slot 1 counts broad-phase CANDIDATES. Separate from
    /// `assembled_device` because the collider passes also report candidates.
    collider_tally: ReadbackBuffer<u32>,

    // The rest-pose STATIC collision mesh. It sits outside the solved namespace
    // and has ONE pose, so its two trees and the query boxes a collider vertex
    // walks the dynamic face tree with are built once at `initialize()` and
    // never refreshed: nothing about them can change between steps.
    collider_face_tree: Tree,
    collider_edge_tree: Tree,
    collider_point_query: ppf_cts_compute::Buffer<Aabb>,
    collider_vertices: usize,
    /// The rest-pose collider mesh, device-resident and seeded once.
    ///
    /// IT JOINS THE POSITION COMPONENT WITHOUT BEING A POSITION: the same
    /// broad-phase records serve it and the deformable arrays, and a record
    /// field is one type. It never moves, so it is written once and never
    /// downloaded.
    collider_vertex: ppf_cts_compute::Buffer<f32>,
    /// The COLLIDER's own per-vertex properties, which are a different array
    /// from the deformable's and are rest-pose static.
    collider_prop: ppf_cts_compute::Buffer<crate::data::VertexProp>,
    /// The REST of the collider's own arrays. All rest-pose static, so each is
    /// written once at `build_collider` and never downloaded; they are separate
    /// buffers from the deformable's because they are separate arrays.
    collider_face: ppf_cts_compute::Buffer<u32>,
    collider_edge: ppf_cts_compute::Buffer<u32>,
    collider_face_prop: ppf_cts_compute::Buffer<crate::data::FaceProp>,
    collider_edge_prop: ppf_cts_compute::Buffer<crate::data::EdgeProp>,
    collider_vertex_param: ppf_cts_compute::Buffer<crate::data::VertexParam>,
    collider_face_param: ppf_cts_compute::Buffer<crate::data::FaceParam>,
    collider_edge_param: ppf_cts_compute::Buffer<crate::data::EdgeParam>,
    collider_faces: usize,
    collider_edges: usize,
}

/// The pairs each contact kind's walk found, two words each (the query and the
/// primitive it met), and the counters the walks claim slots from. Kept across
/// steps, and grown only.
///
/// ONE READBACK FOR THE FOUR COUNTS, once every walk has run: a wait for the
/// device a kind is most of the assembly's time in a scene of few contacts.
#[derive(Default)]
struct PairLists {
    claim: ReadbackBuffer<u32>,
    pair: [ppf_cts_compute::Buffer<u32>; Kind::ORDER.len()],
}

impl PairLists {
    /// The most pairs one list may hold, two words each in one allocation.
    const MOST: usize = ppf_cts_compute::MAX_ALLOCATION_BYTES / (2 * std::mem::size_of::<u32>());

    /// Zero the four counts, so a kind that walks nothing has found nothing.
    fn start<D: Device>(&mut self, device: &mut D) -> FatalResult<()> {
        let kinds = self.pair.len();
        if self.claim.len() < kinds {
            self.claim.size(device, kinds, AllocLabel("contact.pair_claim"))?;
        }
        device.fill_zero(self.claim.handle(), kinds * std::mem::size_of::<u32>())?;
        Ok(())
    }

    /// What the walk of `kind` over `queries` queries writes: its counter, its
    /// list, and how many pairs the list holds.
    fn open<D: Device>(
        &mut self,
        device: &mut D,
        kind: Kind,
        queries: usize,
    ) -> FatalResult<(ppf_cts_compute::Handle, ppf_cts_compute::Handle, u32)> {
        let list = &mut self.pair[kind as usize];
        if list.len() < 2 * queries {
            list.size(device, 2 * queries, AllocLabel("contact.pair_list"))?;
        }
        Ok((self.claim.span(kind as usize, 1), list.handle(), (list.len() / 2) as u32))
    }

    /// Read the counts back. A walk that found more than its list holds has
    /// embedded nothing: its list grows to the count, and there is no answer
    /// until the walks have run again. The walk counts every pair, held or not,
    /// so the second walk of the same positions fits. More than `most` pairs of
    /// a kind is fatal.
    fn settle<D: Device>(
        &mut self,
        device: &mut D,
        most: usize,
    ) -> FatalResult<Option<[usize; Kind::ORDER.len()]>> {
        self.claim.download(device)?;
        let mut found = [0; Kind::ORDER.len()];
        let mut short = false;
        for ((found, &claimed), list) in
            found.iter_mut().zip(self.claim.host()).zip(&mut self.pair)
        {
            *found = claimed as usize;
            if *found > most {
                return Err(Fatal::out_of_memory(format!(
                    "solver driver: {found} contact pairs of one kind are in reach in this step, \
                     but one allocation holds at most {most}"
                )));
            }
            if *found > list.len() / 2 {
                let label = AllocLabel("contact.pair_list");
                list.size(device, 2 * *found, label)?;
                // The spare a growth allocates is offered too, or each contact
                // more than the last count would cost another walk.
                list.size(device, list.handle().allocated as usize, label)?;
                short = true;
            }
        }
        Ok((!short).then_some(found))
    }
}

/// The pairs one embed dispatch takes from its kind's list.
struct PairSpan {
    first: usize,
    count: usize,
    /// Every pair the kind listed.
    found: usize,
}

/// The mirror sibling of [`staged`], for an array the KERNEL writes and a test
/// reads back.
///
/// No PRODUCTION caller: `Contact::allocate` sizes each of its own readback
/// buffers in place. What reads this is the fixture `assemble_against_collider`
/// in this file's test module, which gives the collider assembly a force buffer
/// to read back; the two tests it serves are
/// `a_vertex_over_a_collider_triangle_is_pushed_off_it`, which checks the push
/// barrier's magnitude at a 1 mm gap, and
/// `a_vertex_clear_of_the_collider_contributes_nothing`.
#[cfg(test)]
fn readback<T: Pod + Default>(
    device: &mut impl Device,
    count: usize,
    label: &'static str,
) -> Result<ReadbackBuffer<T>, Fault> {
    let mut buffer = ReadbackBuffer::default();
    buffer.size(device, count, AllocLabel(label))?;
    Ok(buffer)
}

/// The scene's contact-vertex count, refused when that prefix is longer than
/// the vertex array.
pub(super) fn surface_vertex_count(data: &DataSet) -> FatalResult<usize> {
    let vertices = data.vertex.curr.size as usize;
    let surface_vertices = data.surface_vert_count as usize;
    if surface_vertices > vertices {
        return Err(Fatal::invariant(format!(
            "solver driver: the scene declares {surface_vertices} contact vertices over a \
             vertex array of {vertices}. The contact vertices are a PREFIX of that array, \
             so a longer prefix does not describe this mesh"
        )));
    }
    Ok(surface_vertices)
}

impl Contact {
    /// Size every buffer for this scene, once, at `initialize()`.
    ///
    /// # Safety
    /// `data` must address a live `DataSet`.
    pub unsafe fn allocate<D: Device>(device: &mut D, data: &DataSet) -> FatalResult<Self> {
        let vertices = data.vertex.curr.size as usize;
        let surface_vertices = surface_vertex_count(data)?;
        let faces = data.mesh.mesh.face.size as usize;
        let edges = data.mesh.mesh.edge.size as usize;
        let collider_vertices = data.constraint.mesh.vertex.size as usize;
        let collider_faces = data.constraint.mesh.face.size as usize;
        let collider_edges = data.constraint.mesh.edge.size as usize;
        // The centroid scratch serves the collider's trees as well as the
        // dynamic mesh's, so it is sized over the widest of all six primitive
        // counts rather than the mesh's three.
        let widest = faces
            .max(edges)
            .max(surface_vertices)
            .max(collider_faces)
            .max(collider_edges)
            .max(collider_vertices);
        let mut live = Contact {
            assembled_device: ReadbackBuffer::default(),
            collider_tally: ReadbackBuffer::default(),
            fold: super::reduce::DeviceFold::default(),
            overlap_fold: super::reduce::DeviceWordFold::default(),
            grain_inv_inertia: Default::default(),
            grains: 0,
            face_tree: Tree::default(),
            edge_tree: Tree::default(),
            vertex_tree: Tree::default(),
            morton: ReadbackBuffer::default(),
            tree_build: super::lbvh::BuildScratch::default(),
            point_query: ppf_cts_compute::Buffer::none(),
            edge_query: ppf_cts_compute::Buffer::none(),
            scan_edge_query: ppf_cts_compute::Buffer::none(),
            scan_vertex_query: ppf_cts_compute::Buffer::none(),
            cx: ReadbackBuffer::default(),
            cy: ReadbackBuffer::default(),
            cz: ReadbackBuffer::default(),
            matrix: DynCsrMat::new(vertices),
            flat: super::dyncsr::Flat::default(),
            transpose: super::dyncsr::Transpose::default(),
            scan: intersection::ScanState::default(),
            toi_vertex: ReadbackBuffer::default(),
            toi_edge: ReadbackBuffer::default(),
            overlap_vertex: ReadbackBuffer::default(),
            overlap_edge: ReadbackBuffer::default(),
            empty_mask: ppf_cts_compute::Buffer::none(),
            pairs: PairLists::default(),
            edge_cache_count: ppf_cts_compute::Buffer::none(),
            edge_cache_other: ppf_cts_compute::Buffer::none(),
            edgeless_vertex: ppf_cts_compute::Buffer::none(),
            edgeless_vertices: 0,
            rod_edges: super::scene::slice(&data.prop.edge)
                .iter()
                .filter(|edge| edge.mass > 0.0)
                .count(),
            vertices,
            surface_vertices,
            faces,
            edges,
            assembled: 0,
            collider_assembled: 0,
            collider_face_tree: Tree::default(),
            collider_edge_tree: Tree::default(),
            collider_point_query: ppf_cts_compute::Buffer::none(),
            collider_vertices,
            collider_vertex: ppf_cts_compute::Buffer::none(),
            collider_prop: ppf_cts_compute::Buffer::none(),
            collider_face: ppf_cts_compute::Buffer::none(),
            collider_edge: ppf_cts_compute::Buffer::none(),
            collider_face_prop: ppf_cts_compute::Buffer::none(),
            collider_edge_prop: ppf_cts_compute::Buffer::none(),
            collider_vertex_param: ppf_cts_compute::Buffer::none(),
            collider_face_param: ppf_cts_compute::Buffer::none(),
            collider_edge_param: ppf_cts_compute::Buffer::none(),
            collider_faces,
            collider_edges,
        };
        // EVERY QUERY BOX IS A DEVICE ALLOCATION AND NONE OF THEM CARRIES A
        // MIRROR: each is written by a query kernel and read by a walk that
        // takes a handle.
        live.edge_query
            .size(device, edges, AllocLabel("contact.edge_query"))?;
        live.scan_edge_query
            .size(device, edges, AllocLabel("contact.scan_edge_query"))?;
        live.scan_vertex_query
            .size(device, surface_vertices, AllocLabel("contact.scan_vertex_query"))?;
        // ONE ALLOCATION OF THE WIDEST ELEMENT COUNT, reused by all five
        // centroid passes; each takes the prefix its own pass writes, which is
        // what `span` is for.
        // THE SAND INPUTS, staged once. A scene with no grain gets zeros, which
        // is what every grain branch in the point-point visitor reads as false.
        {
            let vertices = data.vertex.curr.size as usize;
            live.grain_inv_inertia
                .size(device, vertices, AllocLabel("contact.grain_inv_inertia"))?;
            let inertia = (data.grain_inv_inertia.size as usize).min(vertices);
            if inertia > 0 {
                live.grain_inv_inertia.at()[..inertia].copy_from_slice(
                    std::slice::from_raw_parts(data.grain_inv_inertia.data, inertia),
                );
            }
            live.grain_inv_inertia.upload(device)?;
            live.grains = (0..inertia)
                .filter(|i| live.grain_inv_inertia.host()[*i] > 0.0)
                .count();
        }
        live.cx.size(device, widest, AllocLabel("contact.cx"))?;
        live.cy.size(device, widest, AllocLabel("contact.cy"))?;
        live.cz.size(device, widest, AllocLabel("contact.cz"))?;
        live.point_query
            .size(device, surface_vertices, AllocLabel("contact.point_query"))?;
        // THE CCD LINE SEARCH'S TWO OUTPUT ARRAYS AND THEIR REPORTS. The
        // vertex-space pair is as wide as the wider of the two index spaces
        // that write it, for the reason the field states.
        let ccd_vertex_slots = surface_vertices.max(collider_vertices);
        live.toi_vertex
            .size(device, ccd_vertex_slots, AllocLabel("contact.toi_vertex"))?;
        live.toi_edge
            .size(device, edges, AllocLabel("contact.toi_edge"))?;
        live.overlap_vertex.size(
            device,
            ccd::OVERLAP_WORDS * ccd_vertex_slots,
            AllocLabel("contact.overlap_vertex"),
        )?;
        live.overlap_edge.size(
            device,
            ccd::OVERLAP_WORDS * edges,
            AllocLabel("contact.overlap_edge"),
        )?;
        live.empty_mask
            .size(device, 0, AllocLabel("contact.empty_mask"))?;
        // THE EDGELESS VERTICES, a SAND grain being the one that occurs. Every
        // edge of the mesh is in `mesh.edge`, face edges included, so a vertex
        // no entry names belongs to no edge and no face.
        {
            let mut owned = vec![false; surface_vertices];
            for e in super::scene::slice(&data.mesh.mesh.edge) {
                for k in 0..2 {
                    if let Some(slot) = owned.get_mut(e[k] as usize) {
                        *slot = true;
                    }
                }
            }
            let list: Vec<u32> = (0..surface_vertices)
                .filter(|&i| !owned[i])
                .map(|i| i as u32)
                .collect();
            live.edgeless_vertex
                .size(device, list.len(), AllocLabel("contact.edgeless_vertex"))?;
            if !list.is_empty() {
                live.edgeless_vertex.write(device, 0, &list)?;
            }
            live.edgeless_vertices = list.len();
        }
        live.collider_point_query.size(
            device,
            collider_vertices,
            AllocLabel("contact.collider_point_query"),
        )?;
        live.build_collider(device, data)?;
        Ok(live)
    }

    /// Build the static collision mesh's two trees and its query boxes.
    ///
    /// ONCE, at `initialize()`, because the collider has one pose:
    /// `update_constraint` deliberately does not re-upload the mesh, so there
    /// is no later pose for a rebuild to track.
    /// The leaves are bounded with the collider's own start and end set to that
    /// one pose, which is the extrapolation-free form of the swept box.
    ///
    /// # Safety
    /// `data` must address a live `DataSet`.
    unsafe fn build_collider<D: Device>(&mut self, device: &mut D, data: &DataSet) -> FatalResult<()> {
        // THROUGH `stage_static`, WHICH IS THE GUARD. A scene with no collider
        // mesh leaves `data.constraint.mesh.vertex.data` NULL with a size of
        // zero, and `slice::from_raw_parts` is undefined behavior on a null
        // pointer even at length zero. Rust's debug precondition check traps
        // it and the panic is NON-UNWINDING, so it aborts the whole test
        // binary rather than failing one case. These two arrays are the
        // collider's own and rest-pose static exactly like the seven below, so
        // they take the same helper rather than a second spelling of the same
        // size-then-write.
        // Safety: the collider mesh holds `collider_vertices` position triples
        // and one prop per collider vertex.
        stage_static(device, &mut self.collider_vertex,
                     data.constraint.mesh.vertex.data as *const f32,
                     3 * self.collider_vertices, "contact.collider_vertex")?;
        stage_static(device, &mut self.collider_prop,
                     data.constraint.mesh.prop.vertex.data,
                     data.constraint.mesh.prop.vertex.size as usize,
                     "contact.collider_prop")?;
        // The rest of the collider's static arrays, written once. Safety: each
        // pointer addresses its own array in the live collider mesh.
        let m = &data.constraint.mesh;
        stage_static(device, &mut self.collider_face,
                     m.face.data as *const u32, 3 * m.face.size as usize, "contact.collider_face")?;
        stage_static(device, &mut self.collider_edge,
                     m.edge.data as *const u32, 2 * m.edge.size as usize, "contact.collider_edge")?;
        stage_static(device, &mut self.collider_face_prop,
                     m.prop.face.data, m.prop.face.size as usize, "contact.collider_face_prop")?;
        stage_static(device, &mut self.collider_edge_prop,
                     m.prop.edge.data, m.prop.edge.size as usize, "contact.collider_edge_prop")?;
        stage_static(device, &mut self.collider_vertex_param,
                     m.param_arrays.vertex.data, m.param_arrays.vertex.size as usize,
                     "contact.collider_vertex_param")?;
        stage_static(device, &mut self.collider_face_param,
                     m.param_arrays.face.data, m.param_arrays.face.size as usize,
                     "contact.collider_face_param")?;
        stage_static(device, &mut self.collider_edge_param,
                     m.param_arrays.edge.data, m.param_arrays.edge.size as usize,
                     "contact.collider_edge_param")?;
        let vertex = self.collider_vertex.handle();
        let face = self.collider_face.handle();
        let edge = self.collider_edge.handle();
        if self.collider_faces > 0 {
            let count = self.collider_faces;
            let centroid = FaceCentroidArgs {
                vert: vertex,
                face: face,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.collider_vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.collider.face_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.collider_faces,
                &mut self.collider_face_tree,
            )?;
            let pose = vertex;
            lbvh::refresh_face_leaves(
                device,
                &mut self.collider_face_tree,
                pose,
                pose,
                1.0,
                face,
                self.collider_face_prop.handle(),
                self.collider_face_param.handle(),
                false,
            )?;
            lbvh::propagate(device, &mut self.collider_face_tree)?;
        }
        if self.collider_edges > 0 {
            let count = self.collider_edges;
            let centroid = EdgeCentroidArgs {
                vert: vertex,
                edge: edge,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.collider_vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.collider.edge_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.collider_edges,
                &mut self.collider_edge_tree,
            )?;
            let pose = vertex;
            lbvh::refresh_edge_leaves(
                device,
                &mut self.collider_edge_tree,
                pose,
                pose,
                1.0,
                edge,
                self.collider_edge_prop.handle(),
                self.collider_edge_param.handle(),
            )?;
            lbvh::propagate(device, &mut self.collider_edge_tree)?;
        }
        if self.collider_vertices > 0 {
            // A collider vertex walks the DYNAMIC face tree with the same
            // point box a dynamic vertex uses, read off the collider's own
            // materials. No collision window applies: a window masks a
            // primitive of the solved mesh, and the collider carries none.
            let count = self.collider_vertices;
            let query = AabbPointContactQueryArgs {
                x: vertex,
                x0: vertex,
                sweep: 0,
                prop: self.collider_prop.handle(),
                params: self.collider_vertex_param.handle(),
                out: self.collider_point_query.handle(),
                count: count as u32,
                seam_arena_count: 0,
            };
            device.launch("contact.collider.point_query", &query, count as u32)?;
        }
        Ok(())
    }

    /// Rebuild the three trees over the current pose.
    ///
    /// Called once per step: the Morton order is recomputed from the current
    /// positions, so the tree's topology tracks the geometry rather than the
    /// pose it was authored in.
    ///
    /// # Safety
    /// `positions` must hold its `3 * vertices` position components.
    pub unsafe fn rebuild_trees<D: Device>(
        &mut self,
        device: &mut D,
        mesh: MeshRefs,
        positions: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> FatalResult<()> {
        let face = mesh.face;
        let edge = mesh.edge;
        if self.faces > 0 {
            let count = self.faces;
            let centroid = FaceCentroidArgs {
                vert: positions,
                face: face,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.face_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.faces,
                &mut self.face_tree,
            )?;
        }
        if self.edges > 0 {
            let count = self.edges;
            let centroid = EdgeCentroidArgs {
                vert: positions,
                edge: edge,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.edge_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.edges,
                &mut self.edge_tree,
            )?;
        }
        if self.surface_vertices > 0 {
            let count = self.surface_vertices;
            let centroid = VertexCentroidArgs {
                vert: positions,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.vertex_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.surface_vertices,
                &mut self.vertex_tree,
            )?;
        }
        self.refresh_leaves(device, mesh, positions, positions, 1.0, windows)
    }

    /// Refresh every leaf box against a swept motion, re-merge, and apply the
    /// collision windows.
    ///
    /// # Safety
    /// Both position arrays must be `3 * vertices` long.
    pub unsafe fn refresh_leaves<D: Device>(
        &mut self,
        device: &mut D,
        mesh: MeshRefs,
        x0: ppf_cts_compute::Handle,
        x1: ppf_cts_compute::Handle,
        extrapolate: f32,
        windows: Windows,
    ) -> FatalResult<()> {
        let face = mesh.face;
        let edge = mesh.edge;
        // The two poses are the same length for every leaf builder: three
        // position components per vertex over the whole solved array, which is
        // what the shared bodies index by the primitive's own vertex ids.
        let start = x0;
        let finish = x1;
        if self.faces > 0 {
            lbvh::refresh_face_leaves(
                device,
                &mut self.face_tree,
                start,
                finish,
                extrapolate,
                face,
                mesh.face_prop,
                mesh.face_param,
                false,
            )?;
            set_leaf_active(device, &mut self.face_tree, windows.face)?;
            lbvh::propagate(device, &mut self.face_tree)?;
        }
        if self.edges > 0 {
            lbvh::refresh_edge_leaves(
                device,
                &mut self.edge_tree,
                start,
                finish,
                extrapolate,
                edge,
                mesh.edge_prop,
                mesh.edge_param,
            )?;
            set_leaf_active(device, &mut self.edge_tree, windows.edge)?;
            lbvh::propagate(device, &mut self.edge_tree)?;
        }
        if self.surface_vertices > 0 {
            lbvh::refresh_vertex_leaves(
                device,
                &mut self.vertex_tree,
                start,
                finish,
                extrapolate,
                mesh.vertex_prop,
                mesh.vertex_param,
            )?;
            set_leaf_active(device, &mut self.vertex_tree, windows.vertex)?;
            lbvh::propagate(device, &mut self.vertex_tree)?;
        }
        Ok(())
    }

    /// Refresh the trees [`Contact::check_intersection`] walks, at the pose it
    /// is about to judge, and only those.
    ///
    /// The faces take the gate's own box, which has no contact margin. The two
    /// proximity trees keep the margin, which is their reach, and are left
    /// alone when their walk is not run.
    ///
    /// # Safety
    /// As [`Contact::refresh_leaves`].
    pub unsafe fn refresh_gate_leaves<D: Device>(
        &mut self,
        device: &mut D,
        mesh: MeshRefs,
        pose: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> FatalResult<()> {
        if self.faces > 0 {
            lbvh::refresh_face_leaves(
                device,
                &mut self.face_tree,
                pose,
                pose,
                1.0,
                mesh.face,
                mesh.face_prop,
                mesh.face_param,
                true,
            )?;
            set_leaf_active(device, &mut self.face_tree, windows.face)?;
            lbvh::propagate(device, &mut self.face_tree)?;
        }
        if self.gate_walks_edges(mesh) {
            lbvh::refresh_edge_leaves(
                device,
                &mut self.edge_tree,
                pose,
                pose,
                1.0,
                mesh.edge,
                mesh.edge_prop,
                mesh.edge_param,
            )?;
            set_leaf_active(device, &mut self.edge_tree, windows.edge)?;
            lbvh::propagate(device, &mut self.edge_tree)?;
        }
        if self.gate_walks_points(mesh) {
            lbvh::refresh_vertex_leaves(
                device,
                &mut self.vertex_tree,
                pose,
                pose,
                1.0,
                mesh.vertex_prop,
                mesh.vertex_param,
            )?;
            set_leaf_active(device, &mut self.vertex_tree, windows.vertex)?;
            lbvh::propagate(device, &mut self.vertex_tree)?;
        }
        Ok(())
    }

    /// Whether the gate's edge-edge walk can report anything: it needs a rod on
    /// one side of the pair and an offset on either.
    fn gate_walks_edges(&self, mesh: MeshRefs) -> bool {
        self.rod_edges > 0 && mesh.edge_offset
    }

    /// Whether the gate's point-point walk can report anything.
    fn gate_walks_points(&self, mesh: MeshRefs) -> bool {
        self.surface_vertices > 0 && mesh.vertex_offset
    }

    /// One Newton iteration's contact assembly.
    ///
    /// `reference` is the ELASTIC SNAPSHOT the dynamic stiffness reads, which is
    /// `tmp_fixed` and never the matrix being written. `force` and `fixed` are
    /// the accumulators, and `self.matrix` takes every block the fixed pattern
    /// has no slot for.
    ///
    /// # Safety
    /// `param` must be live and every slice sized for the scene.
    #[allow(clippy::too_many_arguments)]
    /// The three per-vertex friction accumulators, uploaded for the integrate.
    ///
    /// The fold writes the host halves, so this is where they reach the device:
    /// once per step, after the last Newton iteration's fold, which is the
    /// converged sum the integrate consumes.
    /// Query boxes must be prepared for `x` and the current materials and
    /// windows. Neither assembly pass modifies those inputs or query boxes.
    pub unsafe fn assemble_prepared<D: Device>(
        &mut self,
        device: &mut D,
        mesh: MeshRefs,
        param: *const ParamSet,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        grain_omega: ppf_cts_compute::Handle,
        // THE THREE PER-VERTEX FRICTION ACCUMULATORS, owned by `SolverState`.
        // Held here they did not exist under `disable-contact`, which is the
        // one thing that gate must not decide: the analytic colliders assemble
        // outside it, so a grain on a floor has spin to integrate either way.
        grain_torque: ppf_cts_compute::Handle,
        grain_stiffness: ppf_cts_compute::Handle,
        grain_normal: ppf_cts_compute::Handle,
        statistics: StatisticsRefs,
        // The friction's memory (`driver/friction_memory.rs`).
        memory: FrictionMemoryRefs,
        // The operator's block diagonal, where the frozen friction puts each
        // vertex's own block.
        diagonal: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        self.matrix.start_rebuild();
        self.assembled = 0;
        self.assembled_device.size(device, 4, AllocLabel("contact.assembled"))?;
        device.fill_zero(self.assembled_device.handle(), 4 * std::mem::size_of::<u32>())?;
        // THE SAND ACCUMULATORS ARE ZEROED EACH ITERATION, not each step. A
        // grain's simultaneous contacts must SUM within one iteration, which is
        // what the fold below does, and the post-solve integrate consumes the
        // converged sums once. The clear is gated on the grain count, so a
        // scene with no grain launches nothing.
        if self.grains > 0 {
            // ZEROED ON THE DEVICE, each Newton iteration, because that is
            // where they are written now. A grain's simultaneous contacts must
            // SUM within one iteration and the post-solve integrate consumes
            // the converged sums once, which is why this is per iteration and
            // not per step.
            device.fill_zero(grain_torque, 3 * self.vertices * 4)?;
            device.fill_zero(grain_stiffness, self.vertices * 4)?;
            device.fill_zero(grain_normal, 3 * self.vertices * 4)?;
        }
        let inputs =
            self.narrow_phase_inputs(
                mesh, param, x0, x, reference, grain_omega, grain_torque, grain_stiffness,
                grain_normal, statistics, memory,
            );
        // THE FOUR WALKS, THEN THE FOUR EMBEDS, with one wait for the device
        // after each group. A walk reads positions alone, so none of them
        // depends on what another kind deposited.
        let found = loop {
            self.pairs.start(device)?;
            for kind in Kind::ORDER {
                self.list_pairs(device, kind, &inputs)?;
            }
            if let Some(found) = self.pairs.settle(device, PairLists::MOST)? {
                break found;
            }
        };
        self.embed_pairs(device, &inputs, fixed, force, found)?;
        // THE STEP'S FRICTION, from the record the step's first iteration
        // wrote (`driver/friction_memory.rs`), after the four passes and into
        // the same matrix, so its blocks outside the fixed pattern land in this
        // rebuild's dynamic slots.
        self.embed_frozen_friction(device, &inputs, fixed, force, diagonal)?;
        self.assembled_device.download(device)?;
        self.assembled = self.assembled_device.host().iter().map(|&count| u64::from(count)).sum();
        self.matrix.finalize();
        // BOTH FILL IN PLACE, reusing the allocations these two fields already
        // hold. This runs once per Newton step, so a form that returned fresh
        // values would allocate seven device buffers per step and, with no
        // `Drop` on a buffer, abandon the previous seven rather than free them.
        self.matrix.to_flat_into(device, &mut self.flat)?;
        self.flat.transpose_into(device, &mut self.transpose)?;
        Ok(())
    }

    /// The vertex and edge query boxes at the Newton iterate.
    ///
    /// ONE DEFINITION FOR BOTH ASSEMBLIES, because the collision-mesh pass walks
    /// the same dynamic-side boxes the self-contact pass does. Built at the
    /// Newton iterate and inflated by the same margin the leaves carry.
    ///
    /// # Safety
    /// `x` must hold its `3 * vertices` position components.
    /// Prepare iterate boxes for both assembly passes. Swept CCD boxes are
    /// separate and cannot satisfy this preparation.
    pub unsafe fn refresh_contact_queries<D: Device>(
        &mut self,
        device: &mut D,
        mesh: MeshRefs,
        x: ppf_cts_compute::Handle,
        // The step's start pose and whether to sweep the boxes from it to `x`
        // (a restitution scene: `aabb_point_contact_query`).
        x0: ppf_cts_compute::Handle,
        sweep: bool,
        windows: Windows,
    ) -> FatalResult<()> {
        let sweep = u32::from(sweep);
        if self.surface_vertices > 0 {
            let count = self.surface_vertices;
            // WHICH OF THE TWO ENTRIES, and it is the DRIVER's decision. A
            // scene that authored no collision window has no mask to read, and
            // a record field is a handle with no spelling for absent, so the
            // pair exists and this picks. The two share one body.
            let x = x;
            let prop = mesh.vertex_prop;
            let params = mesh.vertex_param;
            match windows.vertex {
                Some(mask) => {
                    let query = AabbPointContactQueryMaskedArgs {
                        x,
                        x0,
                        sweep,
                        prop,
                        params,
                        active: mask,
                        out: self.point_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.point_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbPointContactQueryArgs {
                        x,
                        x0,
                        sweep,
                        prop,
                        params,
                        out: self.point_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.point_query", &query, count as u32)?;
                }
            }
        }
        if self.edges > 0 {
            let count = self.edges;
            let x = x;
            let edge = mesh.edge;
            let prop = mesh.edge_prop;
            let params = mesh.edge_param;
            match windows.edge {
                Some(mask) => {
                    let query = AabbEdgeContactQueryMaskedArgs {
                        x,
                        x0,
                        sweep,
                        edge,
                        prop,
                        params,
                        active: mask,
                        out: self.edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.edge_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbEdgeContactQueryArgs {
                        x,
                        x0,
                        sweep,
                        edge,
                        prop,
                        params,
                        out: self.edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.edge_query", &query, count as u32)?;
                }
            }
        }
        Ok(())
    }

    /// The walk of one kind, which lists the pairs in reach
    /// (`contact_narrow.kernel.cpp`, "The narrow phase IN TWO PASSES A KIND").
    ///
    /// # Safety
    /// Every handle `inputs` names must outlive the dispatch.
    unsafe fn list_pairs<D: Device>(
        &mut self,
        device: &mut D,
        kind: Kind,
        inputs: &NarrowPhaseInputs,
    ) -> FatalResult<()> {
        // Safety: the caller's.
        match kind {
            Kind::PointFace => unsafe { self.list_point_face(device, inputs) },
            Kind::PointEdge => unsafe { self.list_point_edge(device, inputs) },
            Kind::PointPoint => unsafe { self.list_point_point(device, inputs) },
            Kind::EdgeEdge => unsafe { self.list_edge_edge(device, inputs) },
        }
    }

    /// Embed the listed pairs of the four kinds, one thread a pair.
    ///
    /// ONE RESERVE FOR ALL OF THEM, read back once, unless it does not fit in
    /// one allocation (`DynCsrMat::staging_batch`): then a reserve serves the
    /// pairs it holds, is read back, and the next one opens. The blocks need
    /// real dynamic slots: a point-face or an edge-edge pair couples vertices
    /// of two elements, which the fixed pattern does not hold.
    ///
    /// # Safety
    /// Every handle `inputs` names must outlive the dispatches.
    unsafe fn embed_pairs<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        found: [usize; Kind::ORDER.len()],
    ) -> FatalResult<()> {
        let mut left: usize = found.iter().sum();
        // The open reserve and the pairs it still takes.
        let mut open: Option<(DeviceStaging, usize)> = None;
        for kind in Kind::ORDER {
            let found = found[kind as usize];
            let mut first = 0;
            while first < found {
                if open.as_ref().is_some_and(|(_, room)| *room == 0) {
                    self.close_reserve(device, open.take())?;
                }
                if open.is_none() {
                    let room = self.matrix.staging_batch(left, BLOCKS_PER_PAIR)?;
                    let capacity = BLOCKS_PER_PAIR * room;
                    self.matrix.reserve_device_staging(device, capacity)?;
                    open = Some((self.matrix.device_staging(device, capacity)?, room));
                }
                let Some((stage, room)) = open.as_mut() else { unreachable!("opened above") };
                let count = (*room).min(found - first);
                (*room, left) = (*room - count, left - count);
                let span = PairSpan { first, count, found };
                // Safety: the caller's.
                match kind {
                    Kind::PointFace => unsafe {
                        self.embed_point_face(device, inputs, fixed, force, stage, span)
                    }?,
                    Kind::PointEdge => unsafe {
                        self.embed_point_edge(device, inputs, fixed, force, stage, span)
                    }?,
                    Kind::PointPoint => unsafe {
                        self.embed_point_point(device, inputs, fixed, force, stage, span)
                    }?,
                    Kind::EdgeEdge => unsafe {
                        self.embed_edge_edge(device, inputs, fixed, force, stage, span)
                    }?,
                }
                first += count;
            }
        }
        self.close_reserve(device, open)
    }

    /// Read back what the embeds staged into a reserve, if one is open.
    fn close_reserve<D: Device>(
        &mut self,
        device: &mut D,
        open: Option<(DeviceStaging, usize)>,
    ) -> FatalResult<()> {
        match open {
            Some((stage, _)) => self.matrix.take_device_staged(device, stage.capacity as usize),
            None => Ok(()),
        }
    }

    /// The point-face walk: every pair in reach, into the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn list_point_face<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
    ) -> FatalResult<()> {
        let queries = self.point_query.len();
        if queries == 0 || self.face_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::PointFace, queries)?;
        let list = ContactPointFaceListArgs {
            x0: a.x0,
            x: a.x,
            face: a.face,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            face_prop: a.face_prop,
            vertex_param: a.vertex_param,
            face_param: a.face_param,
            order: self.vertex_tree.node.handle(),
            node_count: self.face_tree.node_count,
            tree_aabb: self.face_tree.aabb.span(0, self.face_tree.aabb.len()),
            query: self.point_query.handle(),
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        // Safety: every buffer the record names is borrowed for the call.
        unsafe { device.launch("contact.point_face.list", &list, queries as u32) }?;
        Ok(())
    }

    /// The point-face embed over `pairs` of the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_point_face<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = traverse_record!(ContactPointFacePairsArgs, a, force, out_fixed_value, dyn_stage, count;
            face: a.face,
            face_prop: a.face_prop,
            vertex_param: a.vertex_param,
            face_param: a.face_param,
            barrier_id: a.barrier_id,
            assembled: self.assembled_device.span(0, 1),
            out_overlap: self.overlap_vertex.handle(),
            pair: self.pairs.pair[Kind::PointFace as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::PointFace as usize, 1),
            found: pairs.found as u32,
        );
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.point_face.pairs", &record, count as u32) }?;
        Ok(())
    }

    /// The step's friction from its frozen record
    /// ([`super::friction_memory::launch_frozen`]), with this rebuild's dynamic
    /// slots for the blocks the fixed pattern does not hold: a point-face or
    /// edge-edge pair couples vertices of two elements.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_frozen_friction<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        diagonal: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        let a = inputs;
        let entries = a.memory.frozen_capacity as usize;
        if entries == 0 {
            return Ok(());
        }
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        // One dispatch wherever its reserve fits, as in the contact passes.
        let mut first = 0;
        while first < entries {
            let batch = self.matrix.staging_batch(entries - first, BLOCKS_PER_PAIR)?;
            let capacity = BLOCKS_PER_PAIR * batch;
            self.matrix.reserve_device_staging(device, capacity)?;
            let dyn_stage = self.matrix.device_staging(device, capacity)?;
            // Safety: every buffer named is borrowed for the whole call.
            unsafe {
                super::friction_memory::launch_frozen(
                    device,
                    &a.memory,
                    a.x0,
                    a.x,
                    a.friction_eps,
                    (a.fixed_index, a.fixed_offset, out_fixed_value, a.row_count),
                    force,
                    diagonal,
                    &dyn_stage,
                    (first as u32, batch as u32),
                )
            }?;
            self.matrix.take_device_staged(device, capacity)?;
            first += batch;
        }
        Ok(())
    }

    /// The point-edge walk: every pair in reach, into the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn list_point_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
    ) -> FatalResult<()> {
        let queries = self.point_query.len();
        if queries == 0 || self.edge_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::PointEdge, queries)?;
        let list = ContactPointEdgeListArgs {
            x0: a.x0,
            x: a.x,
            edge: a.edge,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            edge_prop: a.edge_prop,
            vertex_param: a.vertex_param,
            edge_param: a.edge_param,
            order: self.vertex_tree.node.handle(),
            node_count: self.edge_tree.node_count,
            tree_aabb: self.edge_tree.aabb.span(0, self.edge_tree.aabb.len()),
            query: self.point_query.handle(),
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        // Safety: every buffer the record names is borrowed for the call.
        unsafe { device.launch("contact.point_edge.list", &list, queries as u32) }?;
        Ok(())
    }

    /// The point-edge embed over `pairs` of the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_point_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = traverse_record!(ContactPointEdgePairsArgs, a, force, out_fixed_value, dyn_stage, count;
            face: a.face,
            edge: a.edge,
            edge_prop: a.edge_prop,
            vertex_param: a.vertex_param,
            edge_param: a.edge_param,
            edge_slot: a.memory.frames.edge_slot,
            edge_face_index: a.edge_face_index,
            edge_face_offset: a.edge_face_offset,
            has_edge_face: a.has_edge_face,
            barrier_id: a.barrier_id,
            assembled: self.assembled_device.span(1, 1),
            out_overlap: self.overlap_vertex.handle(),
            pair: self.pairs.pair[Kind::PointEdge as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::PointEdge as usize, 1),
            found: pairs.found as u32,
        );
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.point_edge.pairs", &record, count as u32) }?;
        Ok(())
    }

    /// The edge-edge walk: every pair in reach, into the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn list_edge_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
    ) -> FatalResult<()> {
        let queries = self.edge_query.len();
        if queries == 0 || self.edge_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::EdgeEdge, queries)?;
        let list = ContactEdgeEdgeListArgs {
            x0: a.x0,
            x: a.x,
            edge: a.edge,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            edge_prop: a.edge_prop,
            edge_param: a.edge_param,
            order: self.edge_tree.node.handle(),
            node_count: self.edge_tree.node_count,
            tree_aabb: self.edge_tree.aabb.span(0, self.edge_tree.aabb.len()),
            query: self.edge_query.handle(),
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        let (cache_count, cache_other) = (&mut self.edge_cache_count, &mut self.edge_cache_other);
        let staged = |device: &mut D| -> Result<(), Fault> {
            let chunk = EDGE_EDGE_CACHE_CHUNK.min(queries);
            if cache_count.len() < chunk {
                cache_count.size(device, chunk, AllocLabel("contact.edge_cache_count"))?;
                cache_other.size(
                    device,
                    chunk * EDGE_EDGE_CACHE_PAIRS,
                    AllocLabel("contact.edge_cache_other"),
                )?;
            }
            for first in (0..queries).step_by(chunk) {
                let count = chunk.min(queries - first);
                let collect = ContactEdgeEdgeCollectArgs {
                    x0: list.x0,
                    x: list.x,
                    edge: list.edge,
                    vertex_prop: list.vertex_prop,
                    start_link_index: list.start_link_index,
                    start_link_offset: list.start_link_offset,
                    has_start_link: list.has_start_link,
                    edge_prop: list.edge_prop,
                    edge_param: list.edge_param,
                    order: list.order,
                    node_count: list.node_count,
                    tree_aabb: list.tree_aabb,
                    query: list.query,
                    query_base: first as u32,
                    cache_count: cache_count.handle(),
                    cache_other: cache_other.handle(),
                    cache_capacity: EDGE_EDGE_CACHE_PAIRS as u32,
                    count: count as u32,
                    seam_arena_count: 0,
                };
                let gather = ContactEdgeEdgeGatherArgs {
                    x0: list.x0,
                    x: list.x,
                    edge: list.edge,
                    vertex_prop: list.vertex_prop,
                    start_link_index: list.start_link_index,
                    start_link_offset: list.start_link_offset,
                    has_start_link: list.has_start_link,
                    edge_prop: list.edge_prop,
                    edge_param: list.edge_param,
                    order: list.order,
                    node_count: list.node_count,
                    tree_aabb: list.tree_aabb,
                    query: list.query,
                    query_base: first as u32,
                    cache_count: cache_count.handle(),
                    cache_other: cache_other.handle(),
                    cache_capacity: EDGE_EDGE_CACHE_PAIRS as u32,
                    claim: list.claim,
                    pair: list.pair,
                    capacity: list.capacity,
                    count: count as u32,
                    seam_arena_count: 0,
                };
                // Safety: every buffer the records name is borrowed for the call.
                unsafe {
                    device.launch("contact.edge_edge.collect", &collect, count as u32)?;
                    device.launch("contact.edge_edge.gather", &gather, count as u32)?;
                }
            }
            Ok(())
        };
        // Safety: every buffer the record names is borrowed for the call.
        unsafe { device.launch_or_staged("contact.edge_edge.list", &list, queries as u32, staged) }?;
        Ok(())
    }

    /// The edge-edge embed over `pairs` of the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_edge_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = traverse_record!(ContactEdgeEdgePairsArgs, a, force, out_fixed_value, dyn_stage, count;
            edge: a.edge,
            edge_prop: a.edge_prop,
            edge_param: a.edge_param,
            edge_slot: a.memory.frames.edge_slot,
            barrier_id: a.barrier_id,
            assembled: self.assembled_device.span(2, 1),
            out_overlap: self.overlap_edge.handle(),
            pair: self.pairs.pair[Kind::EdgeEdge as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::EdgeEdge as usize, 1),
            found: pairs.found as u32,
        );
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.edge_edge.pairs", &record, count as u32) }?;
        Ok(())
    }

    /// The point-point walk: every pair in reach, into the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn list_point_point<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
    ) -> FatalResult<()> {
        let queries = self.point_query.len();
        if queries == 0 || self.vertex_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::PointPoint, queries)?;
        let list = ContactPointPointListArgs {
            x0: a.x0,
            x: a.x,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            vertex_param: a.vertex_param,
            order: self.vertex_tree.node.handle(),
            node_count: self.vertex_tree.node_count,
            tree_aabb: self.vertex_tree.aabb.span(0, self.vertex_tree.aabb.len()),
            query: self.point_query.handle(),
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        // Safety: every buffer the record names is borrowed for the call.
        unsafe { device.launch("contact.point_point.list", &list, queries as u32) }?;
        Ok(())
    }

    /// The point-point embed over `pairs` of the kind's list.
    /// It adds each sand grain's torque, stiffness and normal to the per-vertex
    /// arrays with atomics.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_point_point<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = traverse_record!(ContactPointPointPairsArgs, a, force, out_fixed_value, dyn_stage, count;
            face: a.face,
            edge: a.edge,
            vertex_param: a.vertex_param,
            vertex_edge_index: a.vertex_edge_index,
            vertex_edge_offset: a.vertex_edge_offset,
            has_vertex_edge: a.has_vertex_edge,
            vertex_face_index: a.vertex_face_index,
            vertex_face_offset: a.vertex_face_offset,
            has_vertex_face: a.has_vertex_face,
            barrier_id: a.barrier_id,
            grain_inv_inertia: a.grain_inv_inertia,
            grain_omega: a.grain_omega,
            grain_torque_vertex: a.grain_torque,
            grain_stiffness_vertex: a.grain_stiffness,
            grain_normal_vertex: a.grain_normal,
            grains_present: u32::from(self.grains > 0),
            assembled: self.assembled_device.span(3, 1),
            out_overlap: self.overlap_vertex.handle(),
            pair: self.pairs.pair[Kind::PointPoint as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::PointPoint as usize, 1),
            found: pairs.found as u32,
        );
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.point_point.pairs", &record, count as u32) }?;
        Ok(())
    }




    /// The ACCD filter over this step's candidate sweeps.
    ///
    /// SIX DISPATCHES AND NOTHING BETWEEN THEM: one thread per QUERY
    /// primitive, the query box built inside the kernel from that primitive's
    /// own positions and contact margin, the BVH walked there, and the
    /// conservative advance invoked as a per-hit device functor. No candidate
    /// pair is ever held.
    ///
    /// WHAT CROSSES BACK is two float arrays, one slot per primitive, and two
    /// record arrays the host reads only when a fold came out at exactly zero.
    /// The two float arrays should be reduced on the device; no
    /// `[[seam::group]]` entry exists in this tree yet, so the reduce is a
    /// download plus a host minimum, which is what the analytic sweep beside
    /// this already does. That is a difference in transport rather than in the
    /// arithmetic.
    ///
    /// Returns the per-primitive times of impact folded to one minimum, and the
    /// first pair that began the step already inside its contact offset. THE
    /// CALLER MUST ASK FOR THE OVERLAP BEFORE USING THE TIME: an overlapping
    /// start returns exactly zero, and reading that as "no progress, try again"
    /// spins forever on a state that cannot resolve.
    ///
    /// # Safety
    /// `param` must be live, both position arrays `3 * vertices`
    /// long, and the leaves refreshed against this same sweep.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn line_search<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        mesh: MeshRefs,
        param: &ParamSet,
        x0: ppf_cts_compute::Handle,
        x1: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> FatalResult<Filter> {
        let max_t = param.line_search_max_t;
        let ccd_eps = param.ccd_eps;
        let mut filter = Filter::new(max_t);
        let gaps = TreeGaps::of(data);
        // THE VERTEX-SPACE ARRAY SERVES TWO INDEX SPACES, which is why it is
        // this wide: the collider-to-mesh pass writes at the COLLIDER vertex
        // index into the same array the three dynamic vertex sweeps write, so
        // the allocation takes the larger of the two counts. Sizing it at the
        // surface count alone is an out-of-bounds write that CUDA traps and
        // Metal silently drops, which would leave a time of impact too large.
        let vertex_slots = self.surface_vertices.max(self.collider_vertices);
        if vertex_slots == 0 && self.edges == 0 {
            return Ok(filter);
        }
        // A SCENE WITH NO COLLISION WINDOW STILL NAMES A REAL ALLOCATION. A
        // generated entry resolves every buffer it is handed BEFORE the body
        // runs, so `Handle::NONE` would trip its arena assert; the flag beside
        // it is what the body reads.
        let no_mask = self.empty_mask.handle();
        let (vertex_mask, has_vertex_mask) = match windows.vertex {
            Some(mask) => (mask, 1u32),
            None => (no_mask, 0u32),
        };
        let (edge_mask, has_edge_mask) = match windows.edge {
            Some(mask) => (mask, 1u32),
            None => (no_mask, 0u32),
        };

        // THE SEEDS, on the device. Every sweep MIN-FOLDS into its slot rather
        // than writing it, so each slot has to open at the line-search ceiling,
        // and every overlap slot has to open unflagged or a later read would
        // decode whatever the arena handed out. Metal hands out allocations
        // without zeroing and never faults on an uninitialized read.
        if vertex_slots > 0 {
            let seed = VecFillArgs {
                array: self.toi_vertex.handle(),
                value: max_t,
                count: vertex_slots as u32,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.toi_vertex", &seed, vertex_slots as u32)?;
            let words = (ccd::OVERLAP_WORDS * vertex_slots) as u32;
            let clear = VecFillU32Args {
                array: self.overlap_vertex.handle(),
                value: 0,
                count: words,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.overlap_vertex", &clear, words)?;
        }
        if self.edges > 0 {
            let seed = VecFillArgs {
                array: self.toi_edge.handle(),
                value: max_t,
                count: self.edges as u32,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.toi_edge", &seed, self.edges as u32)?;
            let words = (ccd::OVERLAP_WORDS * self.edges) as u32;
            let clear = VecFillU32Args {
                array: self.overlap_edge.handle(),
                value: 0,
                count: words,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.overlap_edge", &clear, words)?;
        }

        // THE FIVE VERTEX-SPACE SWEEPS, in a fixed order. The order reaches
        // the answer only through the min-fold, which is order-free, so it is
        // held steady for a reader rather than for the arithmetic.
        //
        // EACH IS GATED ON ITS TREE EXISTING, and the gate is a handle
        // question rather than a node-count one. An unallocated buffer carries
        // `Handle::NONE`, whose arena is `u32::MAX`, and a generated entry
        // asserts every handle's arena BEFORE the body runs, so a sweep cannot
        // be dispatched with the intention of returning early inside it.
        // `rebuild_trees` builds a tree only for a
        // primitive the scene actually has, so a faceless SAND cloud has no
        // face tree at all and the point-face sweep must not be dispatched over
        // it. The tree count is what decides, not the query count.
        if self.surface_vertices > 0 && self.faces > 0 {
            let count = self.surface_vertices as u32;
            let args = CcdPointFaceArgs {
                x0,
                x1,
                face: mesh.face,
                face_count: self.faces as u32,
                vertex_prop: mesh.vertex_prop,
                start_link_index: mesh.start_link.index,
                start_link_offset: mesh.start_link.offset,
                has_start_link: mesh.start_link.present,
                face_prop: mesh.face_prop,
                vertex_param: mesh.vertex_param,
                face_param: mesh.face_param,
                // THE VERTEX TREE ORDERS THE QUERIES and the face tree is the
                // one they walk.
                order: self.vertex_tree.node.handle(),
                node_count: self.face_tree.node_count,
                aabb: self.face_tree.aabb.handle(),
                tree_ghat: gaps.face,
                active: vertex_mask,
                has_active: has_vertex_mask,
                max_t,
                ccd_eps,
                out_toi: self.toi_vertex.handle(),
                out_overlap: self.overlap_vertex.handle(),
                query_count: count,
                count,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.point_face", &args, count)?;
        }

        // Grain-grain, over the vertex tree. A faceless SAND cloud has no
        // point-face candidate among the mesh primitives, so without this
        // nothing bounds a step that drives two grains through each other, and
        // it is exactly the scene class the guard above skips the face sweep
        // for.
        if self.surface_vertices > 0 {
            let count = self.surface_vertices as u32;
            let args = CcdPointPointArgs {
                x0,
                x1,
                vertex_prop: mesh.vertex_prop,
                start_link_index: mesh.start_link.index,
                start_link_offset: mesh.start_link.offset,
                has_start_link: mesh.start_link.present,
                vertex_param: mesh.vertex_param,
                order: self.vertex_tree.node.handle(),
                place: self.vertex_tree.place.handle(),
                node_count: self.vertex_tree.node_count,
                aabb: self.vertex_tree.aabb.handle(),
                tree_ghat: gaps.vertex,
                active: vertex_mask,
                has_active: has_vertex_mask,
                max_t,
                ccd_eps,
                out_toi: self.toi_vertex.handle(),
                out_overlap: self.overlap_vertex.handle(),
                query_count: count,
                count,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.point_point", &args, count)?;
        }

        // An edgeless vertex against the edge tree, the pair none of the other
        // sweeps bounds: a grain reaching the INTERIOR of a rod edge, which
        // has no face for the point-face sweep, while the grain has no edge for
        // the edge-edge sweep and the point-point sweep sees only the rod's end
        // points. Contact assembly forms the pair all the same, so without this
        // a step carries the grain into the rod's contact offset (issue #154).
        //
        // Credit: reported by keqingsdog.
        if self.edgeless_vertices > 0 && self.edges > 0 {
            let count = self.edgeless_vertices as u32;
            let args = CcdPointEdgeArgs {
                x0,
                x1,
                edge: mesh.edge,
                edge_count: self.edges as u32,
                vertex_prop: mesh.vertex_prop,
                start_link_index: mesh.start_link.index,
                start_link_offset: mesh.start_link.offset,
                has_start_link: mesh.start_link.present,
                edge_prop: mesh.edge_prop,
                vertex_param: mesh.vertex_param,
                edge_param: mesh.edge_param,
                edgeless_vertex: self.edgeless_vertex.handle(),
                vertex_count: self.surface_vertices as u32,
                node_count: self.edge_tree.node_count,
                aabb: self.edge_tree.aabb.handle(),
                tree_ghat: gaps.edge,
                active: vertex_mask,
                has_active: has_vertex_mask,
                max_t,
                ccd_eps,
                out_toi: self.toi_vertex.handle(),
                out_overlap: self.overlap_vertex.handle(),
                count,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.point_edge", &args, count)?;
        }

        // THE COLLISION-MESH SWEEPS, after the self-contact ones, as
        // `contact::line_search` runs them. The collider has one pose, so its
        // two trees were built at `initialize()` and never refreshed. Each is
        // gated on BOTH sides' trees for the reason the self-contact ones are:
        // `build_collider` builds a tree only for a primitive the collider
        // actually has.
        if self.has_collision_mesh() {
            if self.surface_vertices > 0 && self.collider_faces > 0 {
                let count = self.surface_vertices as u32;
                let args = CcdCollisionPointFaceM2cArgs {
                    x0,
                    x1,
                    collider_vertex: self.collider_vertex.handle(),
                    collider_face: self.collider_face.handle(),
                    collider_face_count: self.collider_faces as u32,
                    vertex_prop: mesh.vertex_prop,
                    start_link_index: mesh.start_link.index,
                    start_link_offset: mesh.start_link.offset,
                    has_start_link: mesh.start_link.present,
                    collider_face_prop: self.collider_face_prop.handle(),
                    vertex_param: mesh.vertex_param,
                    collider_face_param: self.collider_face_param.handle(),
                    order: self.vertex_tree.node.handle(),
                    node_count: self.collider_face_tree.node_count,
                    aabb: self.collider_face_tree.aabb.handle(),
                    tree_ghat: gaps.collider_face,
                    active: vertex_mask,
                    has_active: has_vertex_mask,
                    max_t,
                    ccd_eps,
                    out_toi: self.toi_vertex.handle(),
                    out_overlap: self.overlap_vertex.handle(),
                    count,
                    seam_arena_count: 0,
                };
                device.launch("contact.line_search.collision_m2c", &args, count)?;
            }
            if self.collider_vertices > 0 && self.faces > 0 {
                let count = self.collider_vertices as u32;
                let args = CcdCollisionPointFaceC2mArgs {
                    x0,
                    x1,
                    collider_vertex: self.collider_vertex.handle(),
                    face: mesh.face,
                    face_count: self.faces as u32,
                    vertex_prop: mesh.vertex_prop,
                    start_link_index: mesh.start_link.index,
                    start_link_offset: mesh.start_link.offset,
                    has_start_link: mesh.start_link.present,
                    face_prop: mesh.face_prop,
                    collider_vertex_prop: self.collider_prop.handle(),
                    face_param: mesh.face_param,
                    collider_vertex_param: self.collider_vertex_param.handle(),
                    node_count: self.face_tree.node_count,
                    aabb: self.face_tree.aabb.handle(),
                    tree_ghat: gaps.face,
                    max_t,
                    ccd_eps,
                    out_toi: self.toi_vertex.handle(),
                    out_overlap: self.overlap_vertex.handle(),
                    count,
                    seam_arena_count: 0,
                };
                device.launch("contact.line_search.collision_c2m", &args, count)?;
            }
        }

        // THE VERTEX-SPACE FOLD, taken BEFORE the two edge sweeps because they
        // are seeded from it: an edge
        // collision later than `T_vf` cannot beat an already-found earlier
        // point-face hit, so bounding the edge sweep to `[0, T_vf]` prunes far
        // BVH nodes while leaving the final min bit-identical. The spatial
        // margin is untouched, so coverage of `[0, T_vf]` stays conservative.
        //
        // ONE DOWNLOAD SERVES BOTH READINGS. Nothing writes this array after
        // the five sweeps above, so the value folded here is also the value
        // folded into the filter below.
        let t_vf_seed = if vertex_slots > 0 {
            let values = self.toi_vertex.handle();
            // Safety: the buffer outlives the call and names `vertex_slots`.
            unsafe {
                self.fold
                    .min(device, "contact.toi_vertex", values, vertex_slots as u32, max_t)
            }?
        } else {
            max_t
        };

        if self.edges > 0 {
            let count = self.edges as u32;
            let args = CcdEdgeEdgeArgs {
                x0,
                x1,
                edge: mesh.edge,
                vertex_prop: mesh.vertex_prop,
                start_link_index: mesh.start_link.index,
                start_link_offset: mesh.start_link.offset,
                has_start_link: mesh.start_link.present,
                edge_prop: mesh.edge_prop,
                edge_param: mesh.edge_param,
                order: self.edge_tree.node.handle(),
                place: self.edge_tree.place.handle(),
                node_count: self.edge_tree.node_count,
                aabb: self.edge_tree.aabb.handle(),
                tree_ghat: gaps.edge,
                active: edge_mask,
                has_active: has_edge_mask,
                t_vf_seed,
                max_t,
                ccd_eps,
                out_toi_ee: self.toi_edge.handle(),
                out_overlap_ee: self.overlap_edge.handle(),
                query_count: count,
                count,
                seam_arena_count: 0,
            };
            device.launch("contact.line_search.edge_edge", &args, count)?;

            if self.has_collision_mesh() && self.collider_edges > 0 {
                let args = CcdCollisionEdgeEdgeArgs {
                    x0,
                    x1,
                    edge: mesh.edge,
                    collider_vertex: self.collider_vertex.handle(),
                    collider_edge: self.collider_edge.handle(),
                    collider_edge_count: self.collider_edges as u32,
                    vertex_prop: mesh.vertex_prop,
                    start_link_index: mesh.start_link.index,
                    start_link_offset: mesh.start_link.offset,
                    has_start_link: mesh.start_link.present,
                    edge_prop: mesh.edge_prop,
                    collider_edge_prop: self.collider_edge_prop.handle(),
                    edge_param: mesh.edge_param,
                    collider_edge_param: self.collider_edge_param.handle(),
                    order: self.edge_tree.node.handle(),
                    node_count: self.collider_edge_tree.node_count,
                    aabb: self.collider_edge_tree.aabb.handle(),
                    tree_ghat: gaps.collider_edge,
                    active: edge_mask,
                    has_active: has_edge_mask,
                    t_vf_seed,
                    max_t,
                    ccd_eps,
                    out_toi_ee: self.toi_edge.handle(),
                    out_overlap_ee: self.overlap_edge.handle(),
                    count,
                    seam_arena_count: 0,
                };
                device.launch("contact.line_search.collision_edge_edge", &args, count)?;
            }
        }

        filter.fold_time(t_vf_seed);
        let edge_toi = if self.edges > 0 {
            let values = self.toi_edge.handle();
            // Safety: as above.
            unsafe { self.fold.min(device, "contact.toi_edge", values, self.edges as u32, max_t) }?
        } else {
            max_t
        };
        filter.fold_time(edge_toi);

        // THE OVERLAP REPORT IS READ ONLY WHEN THE FOLD CAME OUT AT ZERO, which
        // is what makes a per-query record array free on a healthy step. Every
        // sweep that flags a pair returns exactly zero for it, so a folded time
        // above zero cannot hide a flagged slot; the converse does not hold,
        // which is why the RECORD's own flag decides and not the time.
        if filter.time_of_impact() <= 0.0 {
            self.collect_overlap(device, vertex_slots, &mut filter)?;
        }
        Ok(filter)
    }

    /// Zero both overlap slot arrays. Shared by the assembly and the line
    /// search, which read them under different decoders.
    ///
    /// THE ASSEMBLY CLEARS ONCE, BEFORE ITS FIRST PASS, AND THE CALLER OWNS
    /// THAT because the caller is the only code that knows which pass runs
    /// first. Putting it at the top of [`Contact::assemble`] would be correct
    /// only if the self-contact pass ran before the collision-mesh one, and it
    /// runs the other way round (the analytic and collision-mesh contacts are
    /// assembled first, so a mesh contact's friction anchor reads a residual
    /// with the normal load removed), so a clear there erases every
    /// kind 7, 8 and 9 report the collision-mesh passes have just written,
    /// before the host reads it. Every pass writes its query's slot
    /// first-writer-wins, so a clear BETWEEN two passes silently drops the
    /// earlier one's report; `rig_collider_coincident_pair` is the gate that
    /// covers it.
    pub fn clear_overlap_slots<D: Device>(&mut self, device: &mut D) -> FatalResult<()> {
        let vertex_slots = self.overlap_vertex.len() / ccd::OVERLAP_WORDS;
        if vertex_slots > 0 {
            let words = (ccd::OVERLAP_WORDS * vertex_slots) as u32;
            let clear = VecFillU32Args {
                array: self.overlap_vertex.handle(),
                value: 0,
                count: words,
                seam_arena_count: 0,
            };
            // Safety: the record names one buffer this struct owns, borrowed
            // for the whole call.
            unsafe { device.launch("contact.assembly.overlap_vertex", &clear, words)? };
        }
        if self.edges > 0 {
            let words = (ccd::OVERLAP_WORDS * self.edges) as u32;
            let clear = VecFillU32Args {
                array: self.overlap_edge.handle(),
                value: 0,
                count: words,
                seam_arena_count: 0,
            };
            // Safety: as above.
            unsafe { device.launch("contact.assembly.overlap_edge", &clear, words)? };
        }
        Ok(())
    }

    /// The first pair the ASSEMBLY found already collapsed to its contact
    /// offset, or `None`. Read after both `assemble` and
    /// `assemble_collision_mesh`, since either may have written a slot.
    ///
    /// THE LOWEST-INDEXED FLAGGED SLOT, ascending and across the vertex array
    /// before the edge one, so two runs of one scene name the same pair. A
    /// single latch taken by whichever thread arrived first, under an
    /// `atomicCAS`, would not have that property; a per-query slot needs no
    /// atomic at all, because one thread owns it.
    ///
    /// ONE WORD CROSSES PER NEWTON STEP. The device reduces both report arrays
    /// to the selected slot, and that one record is read only when a slot was
    /// selected; see [`first_assembly_overlap`].
    pub fn collect_assembly_overlap<D: Device>(
        &mut self,
        device: &mut D,
    ) -> FatalResult<Option<ccd::AssemblyOverlap>> {
        let vertex_slots = self.overlap_vertex.len() / ccd::OVERLAP_WORDS;
        first_assembly_overlap(
            device,
            &mut self.overlap_fold,
            &mut self.overlap_vertex,
            vertex_slots,
            &mut self.overlap_edge,
            self.edges,
        )
    }

    fn collect_overlap<D: Device>(
        &mut self,
        device: &mut D,
        vertex_slots: usize,
        filter: &mut Filter,
    ) -> FatalResult<()> {
        if vertex_slots > 0 {
            self.overlap_vertex.download(device)?;
            let words = self.overlap_vertex.host();
            for slot in 0..vertex_slots {
                let base = ccd::OVERLAP_WORDS * slot;
                if let Some(start) = ccd::decode_overlap(&words[base..base + ccd::OVERLAP_WORDS]) {
                    filter.record_overlap(start);
                    return Ok(());
                }
            }
        }
        if self.edges > 0 {
            self.overlap_edge.download(device)?;
            let words = self.overlap_edge.host();
            for slot in 0..self.edges {
                let base = ccd::OVERLAP_WORDS * slot;
                if let Some(start) = ccd::decode_overlap(&words[base..base + ccd::OVERLAP_WORDS]) {
                    filter.record_overlap(start);
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// The final penetration gate.
    ///
    /// The trees must hold `positions`: from [`Contact::refresh_gate_leaves`],
    /// or from [`Contact::rebuild_trees`], whose wider boxes serve as well.
    ///
    /// # Safety
    /// `positions` must address the scene's `3 * vertices` components.
    pub unsafe fn check_intersection<D: Device>(
        &mut self,
        device: &mut D,
        mesh: MeshRefs,
        positions: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> FatalResult<Report> {
        let scene = intersection::Scene {
            vert: positions,
            face: mesh.face,
            edge: mesh.edge,
            face_prop: mesh.face_prop,
            edge_prop: mesh.edge_prop,
            vert_prop: mesh.vertex_prop,
            edge_param: mesh.edge_param,
            vertex_param: mesh.vertex_param,
            start_link: mesh.start_link,
            faces: self.faces,
            edges: self.edges,
            surface_vertices: self.surface_vertices,
        };
        if self.edges > 0 {
            let count = self.edges;
            let vert = positions;
            let edge = mesh.edge;
            match windows.edge {
                Some(mask) => {
                    let query = AabbEdgeScanQueryMaskedArgs {
                        vert, edge,
                        active: mask,
                        out: self.scan_edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.edge_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbEdgeScanQueryArgs {
                        vert, edge,
                        out: self.scan_edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.edge_query", &query, count as u32)?;
                }
            }
        }
        if self.gate_walks_points(mesh) {
            let count = self.surface_vertices;
            let vert = positions;
            let prop = mesh.vertex_prop;
            let params = mesh.vertex_param;
            match windows.vertex {
                Some(mask) => {
                    let query = AabbVertexScanQueryMaskedArgs {
                        vert, prop, params,
                        active: mask,
                        out: self.scan_vertex_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.vertex_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbVertexScanQueryArgs {
                        vert, prop, params,
                        out: self.scan_vertex_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.vertex_query", &query, count as u32)?;
                }
            }
        }
        // NO READBACK ANYWHERE IN HERE. The query boxes stay on the device
        // and so does everything the four walks read; what comes back at the
        // end is a counter, at most `capacity` records and two flag arrays.
        self.scan
            .begin(device, self.edges, self.surface_vertices)?;
        // EACH WALK IS GATED ON ITS TREE EXISTING, and the gate is a handle
        // question rather than a node-count one. An unallocated buffer carries
        // `Handle::NONE`, whose arena is `u32::MAX`, and a generated entry
        // asserts every handle's arena BEFORE the body runs, so a walk cannot
        // be dispatched with the intention of returning early inside it.
        // `rebuild_trees`
        // builds a tree only for a primitive the scene actually has, so a
        // faceless SAND cloud has no face tree and the face-edge walk must not
        // be dispatched over it.
        let edge_query = self.scan_edge_query.handle();
        let vertex_query = self.scan_vertex_query.handle();
        // The queries run in their own trees' leaf order, neighbors together.
        let edge_order = self.edge_tree.node.handle();
        let vertex_order = self.vertex_tree.node.handle();
        self.scan
            .scan_face_edge(device, &scene, &mut self.face_tree, edge_order, edge_query)?;
        if self.gate_walks_edges(mesh) {
            self.scan
                .scan_edge_edge(device, &scene, &mut self.edge_tree, edge_order, edge_query)?;
        }
        if self.gate_walks_points(mesh) {
            self.scan
                .scan_point_point(device, &scene, &mut self.vertex_tree, vertex_order, vertex_query)?;
        }
        // A DYNAMIC EDGE THROUGH THE STATIC COLLISION MESH. The collider is a
        // rest-pose pool outside the solved namespace, so the pair is
        // inter-object by construction and the dynamic edge alone decides
        // whether the crossing is tolerated.
        if self.has_collision_mesh() {
            let collider = intersection::Collider {
                vert: self.collider_vertex.handle(),
                face: self.collider_face.handle(),
                faces: self.collider_faces,
                edge: self.collider_edge.handle(),
                edges: self.collider_edges,
            };
            if self.collider_faces > 0 {
                self.scan.scan_collision_mesh(
                    device,
                    &scene,
                    &collider,
                    &mut self.collider_face_tree,
                    edge_order,
                    edge_query,
                )?;
            }
            // THE SAME POSE, THE OTHER PAIRING. The dynamic face tree is the
            // one the face-edge walk above just used, refreshed against the
            // pose this gate is judging.
            if self.collider_edges > 0 {
                self.scan
                    .scan_collision_edge(device, &scene, &collider, &mut self.face_tree)?;
            }
        }
        let report = self.scan.finish(device)?;
        Ok(report)
    }

}

/// The three collision-mesh passes, in the order the constraint assembly
/// dispatches them.
///
/// The order is part of the answer: the force and the fixed matrix are fp32
/// running sums, so a permutation of the three is a different last bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColliderPass {
    /// A dynamic vertex against a collider triangle.
    PointFaceM2c,
    /// A collider vertex against a dynamic triangle.
    PointFaceC2m,
    /// A dynamic edge against a collider edge.
    EdgeEdge,
}

impl ColliderPass {
    fn slot(self) -> usize {
        match self {
            ColliderPass::PointFaceM2c => 0,
            ColliderPass::PointFaceC2m => 1,
            ColliderPass::EdgeEdge => 2,
        }
    }
}

/// The slot of the last line search that holds the smallest time of impact.
///
/// A DIAGNOSTIC, read only when a step has already failed. The line search
/// folds its per-slot times to one number on the device and that number is all
/// a running step needs; which slot produced it is what a reader of a stalled
/// run needs, and asking costs two downloads that nothing on the success path
/// pays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clamp {
    pub element: ClampElement,
    /// The smallest time of impact, in the sweep's own units, where the
    /// ceiling is `line_search_max_t`.
    pub toi: f32,
    /// How many slots of the same array sit below a hundredth of the ceiling.
    /// One means a single pair holds the whole scene.
    pub held: usize,
}

/// Which element a [`Clamp`] names, and in which index space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClampElement {
    /// A dynamic vertex, unambiguously: the slot is past the collider's own
    /// vertex count, so no collider sweep could have written it.
    Vertex(usize),
    /// A slot two sweeps share. The vertex array is indexed by DYNAMIC vertex
    /// for three of the sweeps and by COLLIDER vertex for the collider vertex
    /// against dynamic face sweep, and every sweep folds by minimum into it, so
    /// a slot below both counts does not say which of the two wrote it.
    VertexOrColliderVertex(usize),
    /// A collider vertex, unambiguously: the slot is past the dynamic surface
    /// vertex count.
    ColliderVertex(usize),
    /// A dynamic edge. Both edge sweeps index by the dynamic edge.
    Edge(usize),
}

impl Contact {
    /// How many contact pairs the last iteration deposited: self-contact and
    /// collision mesh.
    pub fn contacts(&self) -> u64 {
        self.assembled + self.collider_assembled
    }

    /// Whether this scene carries a static collision mesh at all.
    pub fn has_collision_mesh(&self) -> bool {
        self.collider_vertices > 0
    }

    /// Which slot of the LAST line search holds the step, if any does.
    ///
    /// `None` when no slot is below the ceiling, which is a step the contact
    /// sweep did not cut. An edge is named only when its time is strictly
    /// below every vertex slot, because the edge sweeps are SEEDED from the
    /// vertex minimum: an edge slot equal to it found nothing of its own.
    pub fn clamp<D: Device>(&mut self, device: &mut D, max_t: f32) -> FatalResult<Option<Clamp>> {
        let vertex_slots = self.surface_vertices.max(self.collider_vertices);
        let smallest = |values: &[f32]| -> Option<(usize, f32, usize)> {
            let (slot, toi) = values
                .iter()
                .copied()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))?;
            let held = values.iter().filter(|t| **t < 1.0e-2 * max_t).count();
            Some((slot, toi, held))
        };
        let mut found: Option<Clamp> = None;
        if vertex_slots > 0 {
            self.toi_vertex.download(device)?;
            if let Some((slot, toi, held)) = smallest(&self.toi_vertex.host()[..vertex_slots]) {
                if toi < max_t {
                    let element = if slot >= self.collider_vertices {
                        ClampElement::Vertex(slot)
                    } else if slot >= self.surface_vertices {
                        ClampElement::ColliderVertex(slot)
                    } else {
                        ClampElement::VertexOrColliderVertex(slot)
                    };
                    found = Some(Clamp { element, toi, held });
                }
            }
        }
        if self.edges > 0 {
            self.toi_edge.download(device)?;
            if let Some((slot, toi, held)) = smallest(&self.toi_edge.host()[..self.edges]) {
                let below = found.map_or(max_t, |clamp| clamp.toi);
                if toi < below {
                    found = Some(Clamp {
                        element: ClampElement::Edge(slot),
                        toi,
                        held,
                    });
                }
            }
        }
        Ok(found)
    }

    /// The pair that set the smallest time of the LAST line search, and that
    /// time, or `None` where no pair cut it.
    pub fn limit<D: Device>(
        &mut self,
        device: &mut D,
        max_t: f32,
    ) -> FatalResult<Option<(f32, ccd::Limit)>> {
        let Some(clamp) = self.clamp(device, max_t)? else {
            return Ok(None);
        };
        let (records, slot) = match clamp.element {
            ClampElement::Vertex(slot)
            | ClampElement::VertexOrColliderVertex(slot)
            | ClampElement::ColliderVertex(slot) => (&mut self.overlap_vertex, slot),
            ClampElement::Edge(slot) => (&mut self.overlap_edge, slot),
        };
        let mut words = [0u32; ccd::OVERLAP_WORDS];
        records.read(device, ccd::OVERLAP_WORDS * slot, &mut words)?;
        Ok(ccd::decode_limit(&words).map(|limit| (clamp.toi, limit)))
    }

    /// One Newton iteration's collision-mesh assembly.
    ///
    /// EVERY BLOCK LANDS IN THE FIXED PATTERN, which is why this runs after the
    /// dynamic matrix has been finalized rather than inside its rebuild window.
    /// A dynamic vertex against a collider triangle contributes to that vertex's
    /// own diagonal; a collider vertex against a dynamic triangle contributes
    /// over that triangle's three vertices; an edge pair contributes over the
    /// dynamic edge's two. `builder.rs` registers all three stencils, so a block
    /// with no slot is a scene the pattern does not describe and the step stops
    /// rather than assembling a Newton matrix missing a coupling.
    ///
    /// # Safety
    /// `param` must be live and every slice sized for the scene.
    #[allow(clippy::too_many_arguments)]
    /// Query boxes must be prepared for `x` and the current materials and
    /// windows before entering this pass.
    pub unsafe fn assemble_collision_mesh_prepared<D: Device>(
        &mut self,
        device: &mut D,
        mesh: MeshRefs,
        param: *const ParamSet,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        statistics: StatisticsRefs,
        // The friction's memory (`driver/friction_memory.rs`).
        memory: FrictionMemoryRefs,
    ) -> FatalResult<()> {
        self.collider_assembled = 0;
        if !self.has_collision_mesh() {
            return Ok(());
        }
        let inputs =
            self.collision_inputs(mesh, param, x0, x, reference, statistics, memory);
        let mut counts = [0usize; 3];
        // THE THREE PASSES, IN THE ORDER `ColliderPass` DECLARES THEM, each
        // traversing and embedding in one dispatch. Written out rather than
        // looped because each names its own record, so a field missing from
        // one is a compile error.
        //
        // Safety: `inputs` names buffers that outlive these calls, and each
        // pass borrows the matrix and the force for the whole dispatch.
        counts[ColliderPass::PointFaceM2c.slot()] = unsafe {
            self.traverse_and_embed_collider_point_face_m2c(device, &inputs, fixed, force)
        }?;
        counts[ColliderPass::PointFaceC2m.slot()] = unsafe {
            self.traverse_and_embed_collider_point_face_c2m(device, &inputs, fixed, force)
        }?;
        counts[ColliderPass::EdgeEdge.slot()] = unsafe {
            self.traverse_and_embed_collider_edge_edge(device, &inputs, fixed, force)
        }?;
        // THE THREE COLLISION-MESH KINDS, COUNTED AS CANDIDATES. They are
        // separate passes over separate candidate lists, and a scene that meant
        // to contact a static collider one way and reached it another way, or
        // not at all, reads as a physics result rather than as a miswired pass.
        //
        // CANDIDATES, NOT ACTIVE PAIRS, and the distinction is why this does
        // not carry the second number the Metal orchestrator prints beside it.
        // That backend reads its compact Hessians back at `initialize()` as
        // part of a mirrored-scene self-check and can say how many pairs
        // survived narrowing and produced a non-zero block; this driver has no
        // such readback, and adding one would be a download per step. Reporting
        // a broad-phase count under the narrowed count's name would be the
        // quieter mistake of the two.
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static SAID: AtomicBool = AtomicBool::new(false);
            // ZERO IS THE INTERESTING CASE HERE, not a reason to stay quiet:
            // a collision window that closes a collider takes every count to
            // zero, and a diagnostic that only speaks when something was found
            // cannot tell that apart from a pass that never ran. The enclosing
            // early return already establishes that the scene HAS a collision
            // mesh, so reaching this line at all is the fact worth reporting.
            //
            // IT IS `debug!` BECAUSE IT IS INSTRUMENTATION, NOT SOLVER
            // BEHAVIOR. This driver's own diagnostics stay off the default
            // transcript, so a transcript diff between two runs shows what the
            // solver did rather than what it counted. The
            // zero-is-interesting argument above and the once-only gate both
            // still apply.
            if !SAID.swap(true, Ordering::Relaxed) {
                ::log::debug!(
                    "collision-mesh broad phase has dynamic-point/static-face {} \
                     candidate(s), static-point/dynamic-face {}, and \
                     dynamic-edge/static-edge {}",
                    counts[0], counts[1], counts[2]
                );
            }
        }
        Ok(())
    }




    /// The start of each collision-mesh pass: its two-word tally zeroed, and
    /// a dynamic slab of ZERO blocks, which is the collider path's rule (see
    /// [`Self::traverse_and_embed_collider_point_face_m2c`]).
    fn begin_collider_pass<D: Device>(&mut self, device: &mut D) -> FatalResult<DeviceStaging> {
        self.collider_tally
            .size(device, 2, AllocLabel("collision.tally"))?;
        { let h = self.collider_tally.handle(); device.fill_zero(h, 8)?; }
        self.matrix.reserve_device_staging(device, 0)?;
        self.matrix.device_staging(device, 0)
    }

    /// The end of each collision-mesh pass: a staged block is the fatal
    /// below, the tally's assembled count is added to `assembled`, and its
    /// other word is the pass's result.
    fn finish_collider_pass<D: Device>(&mut self, device: &mut D) -> FatalResult<usize> {
        // A check that failed in the pass is reported as itself, by the wait.
        device.wait()?;
        self.matrix.take_device_staged(device, 0).map_err(|_| {
            Fatal::invariant(
                "solver driver: the fixed sparsity has no slot for a block a collision-mesh \
                 contact contributes. That stencil is a vertex's own diagonal, a face's three \
                 vertices or an edge's two, all of which `builder.rs` registers, so the pattern \
                 does not describe this mesh and the coupling would be dropped"
                    .to_string(),
            )
        })?;
        self.collider_tally.download(device)?;
        self.collider_assembled += u64::from(self.collider_tally.host()[0]);
        Ok(self.collider_tally.host()[1] as usize)
    }

    /// A dynamic vertex against the collider's face tree.
    ///
    /// TRAVERSES AND EMBEDS IN ONE PASS, so no pair list is built and none is
    /// read back. A staged form would download the whole candidate buffer per
    /// chunk, then the active flag, the arity and the four indices.
    ///
    /// ZERO DYNAMIC SLOTS, WHICH IS THE COLLIDER PATH'S RULE RATHER THAN A
    /// SIZE. A collision-mesh stencil is a vertex's own diagonal, a face's
    /// three vertices or an edge's two, all of which `builder.rs` registers, so
    /// a block the fixed pattern cannot hold means the pattern does not
    /// describe this mesh. `finish_collider_pass` turns a non-zero claim into
    /// a fatal.
    ///
    /// # Safety
    /// Every buffer the record names must outlive the dispatch.
    unsafe fn traverse_and_embed_collider_point_face_m2c<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &CollisionInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
    ) -> FatalResult<usize> {
        let queries = self.point_query.len();
        if queries == 0 || self.collider_face_tree.node_count == 0 {
            return Ok(0);
        }
        let dyn_stage = self.begin_collider_pass(device)?;
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let args = traverse_record!(CollisionPointFaceM2cTraverseArgs, a, force, out_fixed_value, dyn_stage, queries;
            vertex_param: a.vertex_param,
            static_x: a.static_x,
            static_face: a.static_face,
            static_face_prop: a.static_face_prop,
            static_face_param: a.static_face_param,
            statistics_static_object_index: a.statistics.static_object_index,
            statistics_static_object_index_size: a.statistics.static_object_index_size,
            order: self.vertex_tree.node.handle(),
            node_count: self.collider_face_tree.node_count,
            tree_aabb: self.collider_face_tree.aabb.span(0, self.collider_face_tree.aabb.len()),
            query: self.point_query.handle(),
            assembled: self.collider_tally.handle(),
            out_overlap: self.overlap_vertex.handle(),
        );
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("collision.point_face_m2c.traverse", &args, queries as u32) }?;
        self.finish_collider_pass(device)
    }

    /// A collider vertex against the DYNAMIC face tree, the one pass that queries the solved mesh.
    ///
    /// TRAVERSES AND EMBEDS IN ONE PASS, so no pair list is built and none is
    /// read back. A staged form would download the whole candidate buffer per
    /// chunk, then the active flag, the arity and the four indices.
    ///
    /// ZERO DYNAMIC SLOTS, WHICH IS THE COLLIDER PATH'S RULE RATHER THAN A
    /// SIZE. A collision-mesh stencil is a vertex's own diagonal, a face's
    /// three vertices or an edge's two, all of which `builder.rs` registers, so
    /// a block the fixed pattern cannot hold means the pattern does not
    /// describe this mesh. `finish_collider_pass` turns a non-zero claim into
    /// a fatal.
    ///
    /// # Safety
    /// Every buffer the record names must outlive the dispatch.
    unsafe fn traverse_and_embed_collider_point_face_c2m<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &CollisionInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
    ) -> FatalResult<usize> {
        let queries = self.collider_point_query.len();
        if queries == 0 || self.face_tree.node_count == 0 {
            return Ok(0);
        }
        let dyn_stage = self.begin_collider_pass(device)?;
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let args = traverse_record!(CollisionPointFaceC2mTraverseArgs, a, force, out_fixed_value, dyn_stage, queries;
            face: a.face,
            face_prop: a.face_prop,
            face_param: a.face_param,
            static_x: a.static_x,
            static_vertex_prop: a.static_vertex_prop,
            static_vertex_param: a.static_vertex_param,
            statistics_static_object_index: a.statistics.static_object_index,
            statistics_static_object_index_size: a.statistics.static_object_index_size,
            node_count: self.face_tree.node_count,
            tree_aabb: self.face_tree.aabb.span(0, self.face_tree.aabb.len()),
            query: self.collider_point_query.handle(),
            assembled: self.collider_tally.handle(),
            out_overlap: self.overlap_vertex.handle(),
        );
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("collision.point_face_c2m.traverse", &args, queries as u32) }?;
        self.finish_collider_pass(device)
    }

    /// A dynamic edge against the collider's edge tree.
    ///
    /// TRAVERSES AND EMBEDS IN ONE PASS, so no pair list is built and none is
    /// read back. A staged form would download the whole candidate buffer per
    /// chunk, then the active flag, the arity and the four indices.
    ///
    /// ZERO DYNAMIC SLOTS, WHICH IS THE COLLIDER PATH'S RULE RATHER THAN A
    /// SIZE. A collision-mesh stencil is a vertex's own diagonal, a face's
    /// three vertices or an edge's two, all of which `builder.rs` registers, so
    /// a block the fixed pattern cannot hold means the pattern does not
    /// describe this mesh. `finish_collider_pass` turns a non-zero claim into
    /// a fatal.
    ///
    /// # Safety
    /// Every buffer the record names must outlive the dispatch.
    unsafe fn traverse_and_embed_collider_edge_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &CollisionInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
    ) -> FatalResult<usize> {
        let queries = self.edge_query.len();
        if queries == 0 || self.collider_edge_tree.node_count == 0 {
            return Ok(0);
        }
        let dyn_stage = self.begin_collider_pass(device)?;
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let args = traverse_record!(CollisionEdgeEdgeTraverseArgs, a, force, out_fixed_value, dyn_stage, queries;
            edge: a.edge,
            edge_prop: a.edge_prop,
            edge_param: a.edge_param,
            static_x: a.static_x,
            static_edge: a.static_edge,
            static_edge_prop: a.static_edge_prop,
            static_edge_param: a.static_edge_param,
            statistics_static_object_index: a.statistics.static_object_index,
            statistics_static_object_index_size: a.statistics.static_object_index_size,
            order: self.edge_tree.node.handle(),
            node_count: self.collider_edge_tree.node_count,
            tree_aabb: self.collider_edge_tree.aabb.span(0, self.collider_edge_tree.aabb.len()),
            query: self.edge_query.handle(),
            assembled: self.collider_tally.handle(),
            out_overlap: self.overlap_edge.handle(),
        );
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("collision.edge_edge.traverse", &args, queries as u32) }?;
        self.finish_collider_pass(device)
    }

    /// The inputs half of the collision-mesh passes, which every chunk and all
    /// three passes share. See [`NarrowPhaseInputs`], which it mirrors.
    ///
    /// # Safety
    /// `param` and both position arrays must outlive the call.
    unsafe fn collision_inputs(
        &self,
        mesh: MeshRefs,
        param: *const ParamSet,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        statistics: StatisticsRefs,
        memory: FrictionMemoryRefs,
    ) -> CollisionInputs {
        let pattern = reference.pattern();
        CollisionInputs {
            statistics,
            x0: x0,
            x: x,
            face: mesh.face,
            edge: mesh.edge,
            vertex_prop: mesh.vertex_prop,
            face_prop: mesh.face_prop,
            edge_prop: mesh.edge_prop,
            vertex_param: mesh.vertex_param,
            face_param: mesh.face_param,
            edge_param: mesh.edge_param,
            start_link: mesh.start_link,
            static_x: self.collider_vertex.handle(),
            static_face: self.collider_face.handle(),
            static_edge: self.collider_edge.handle(),
            static_vertex_prop: self.collider_prop.handle(),
            static_face_prop: self.collider_face_prop.handle(),
            static_edge_prop: self.collider_edge_prop.handle(),
            static_vertex_param: self.collider_vertex_param.handle(),
            static_face_param: self.collider_face_param.handle(),
            static_edge_param: self.collider_edge_param.handle(),
            fixed_index: mesh.fixed_index,
            fixed_offset: mesh.fixed_offset,
            fixed_value: reference.value_handle(),
            row_count: pattern.rows,
            friction_mode: (*param).friction_mode as u32,
            friction_eps: (*param).friction_eps,
            memory,
            dt: (*param).dt,
        }
    }
}

/// The collision-window masks, or `None` where the scene authored none.
///
/// `None` is not the same as an all-true mask, and the difference is the whole
/// reason the option is carried: a scene that authored no window has no table
/// at all, so the shim is handed a null pointer and never reads one.
#[derive(Clone, Copy, Default)]
pub struct Windows {
    pub vertex: Option<ppf_cts_compute::Handle>,
    pub edge: Option<ppf_cts_compute::Handle>,
    pub face: Option<ppf_cts_compute::Handle>,
}
/// Take a tree over one primitive's centroids, through the shared Morton
/// pipeline.
///
/// THE CENTROIDS STAY ON THE DEVICE. `scene_bounds` is a host fold and runs
/// against the mirrors BEFORE the handles are taken, because asking for a
/// handle stales them; `primitive_order` is a host sort and runs after the
/// codes come back. Both are driver bookkeeping between two dispatches.
///
/// # Safety
/// As [`bvh::morton_codes`].
/// Rebuild one tree IN PLACE.
///
/// The destination is a parameter rather than a return value because this runs
/// once per step per tree and a `Tree` holds device allocations that nothing
/// reclaims; see `lbvh::build`.
#[allow(clippy::too_many_arguments)]
unsafe fn build_tree<D: Device>(
    device: &mut D,
    cx: &mut ReadbackBuffer<f32>,
    cy: &mut ReadbackBuffer<f32>,
    cz: &mut ReadbackBuffer<f32>,
    codes: &mut ReadbackBuffer<u32>,
    build: &mut super::lbvh::BuildScratch,
    n: usize,
    tree: &mut Tree,
) -> FatalResult<()> {
    // THE BOUNDS ARE REDUCED ON THE DEVICE and stay there. A host reduction
    // would be three O(n) reads of the centroid arrays once per tree per step,
    // and the result is three floats either way.
    let bounds = build.bounds.reduce(device, cx.handle(), cy.handle(), cz.handle(), n as u32)?;
    bvh::morton_codes(
        device,
        cx.span(0, n),
        cy.span(0, n),
        cz.span(0, n),
        codes,
        n,
        bounds,
    )?;
    // THE SORT RUNS ON THE DEVICE. A host sort here would download the codes,
    // sort and gather on the host and upload two arrays back, once per tree per
    // step: the computation relocated rather than a readback.
    let (morton, sorted) = super::lbvh::sort_morton(device, codes, build, n)?;
    lbvh::build_presorted(device, build, morton, sorted, n, tree)
}

/// Which `CcdOverlapRecord::kind` values an ASSEMBLY report carries, as
/// `ccd::decode_assembly_overlap` decodes them: 6 for a self-contact pair, and 7
/// to 9 for the three collision-mesh passes.
const ASSEMBLY_OVERLAP_KINDS: (u32, u32) = (6, 9);

/// The first flagged ASSEMBLY report over the vertex and then the edge report
/// arrays, selected on the device. See [`Contact::collect_assembly_overlap`].
///
/// ONE SUBMIT FOR BOTH LEAF PASSES AND THE WHOLE LADDER, as `bvh.rs` encodes its
/// bounds ladder, then one word read back. A selected word at or past
/// `vertex_slots` is an edge slot, which is what the edge leaf's `base` encodes.
fn first_assembly_overlap<D: Device>(
    device: &mut D,
    fold: &mut super::reduce::DeviceWordFold,
    vertex_reports: &mut ReadbackBuffer<u32>,
    vertex_slots: usize,
    edge_reports: &mut ReadbackBuffer<u32>,
    edge_slots: usize,
) -> FatalResult<Option<ccd::AssemblyOverlap>> {
    if vertex_slots == 0 && edge_slots == 0 {
        return Ok(None);
    }
    if vertex_slots + edge_slots >= u32::MAX as usize {
        return Err(Fatal::invariant(format!(
            "solver driver: {vertex_slots} vertex and {edge_slots} edge overlap slots do not \
             fit below the u32 word that means no slot was flagged"
        )));
    }
    let width = super::reduce::DeviceWordFold::WIDTH;
    let vertex_blocks = (vertex_slots as u32).div_ceil(width);
    let edge_blocks = (edge_slots as u32).div_ceil(width);
    let blocks = vertex_blocks + edge_blocks;
    // SIZED BEFORE ANY SPAN IS TAKEN: a sizing may move the block, and nothing
    // can be allocated inside the region below.
    fold.size_min(device, blocks)?;
    let (kind_first, kind_last) = ASSEMBLY_OVERLAP_KINDS;
    // AN EMPTY ARRAY DISPATCHES NOTHING, because its zero-length allocation has
    // no arena for an entry to resolve.
    let vertex_leaf = (vertex_slots > 0).then(|| OverlapFirstFlaggedLeafArgs {
        overlap: vertex_reports.handle(),
        count: vertex_slots as u32,
        kind_first,
        kind_last,
        base: 0,
        block_size: width,
        out: fold.leaves(0, vertex_blocks),
        blocks: vertex_blocks,
        seam_arena_count: 0,
    });
    let edge_leaf = (edge_slots > 0).then(|| OverlapFirstFlaggedLeafArgs {
        overlap: edge_reports.handle(),
        count: edge_slots as u32,
        kind_first,
        kind_last,
        base: vertex_slots as u32,
        block_size: width,
        out: fold.leaves(vertex_blocks, edge_blocks),
        blocks: edge_blocks,
        seam_arena_count: 0,
    });
    let ladder: &super::reduce::DeviceWordFold = fold;
    device.run("contact.assembly.overlap_select", |encoder| {
        // Safety: both report arrays and the level outlive the region, and each
        // dispatch completes before the next.
        unsafe {
            if let Some(args) = &vertex_leaf {
                encoder.elements(args, vertex_blocks)?;
            }
            if let Some(args) = &edge_leaf {
                encoder.elements(args, edge_blocks)?;
            }
            ladder.encode_min(encoder, blocks)
        }
    })?;
    let selected = fold.read_min(device)?;
    if selected == u32::MAX {
        return Ok(None);
    }
    let selected = selected as usize;
    let (reports, slot, array) = if selected < vertex_slots {
        (vertex_reports, selected, "vertex")
    } else {
        (edge_reports, selected - vertex_slots, "edge")
    };
    let mut words = [0u32; ccd::OVERLAP_WORDS];
    let record_bytes = std::mem::size_of_val(&words);
    // Safety: `u32` is plain data, so the record's bytes are its six words.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), record_bytes) };
    let handle = reports.handle();
    device.read(handle, record_bytes * slot, bytes)?;
    match ccd::decode_assembly_overlap(&words) {
        Some(found) => Ok(Some(found)),
        None => Err(Fatal::invariant(format!(
            "solver driver: the device selected {array} overlap slot {slot}, and that record \
             does not decode as an assembly overlap (flag {}, kind {}). The selection and \
             `ccd::decode_assembly_overlap` disagree about which records count",
            words[0], words[1]
        ))),
    }
}

/// Empty the box of every leaf outside its collision window.
///
/// A scene that authored no window has nothing to apply and dispatches nothing,
/// which is why this kernel's mask is required rather than optional.
fn set_leaf_active<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    mask: Option<ppf_cts_compute::Handle>,
) -> FatalResult<()> {
    let Some(mask) = mask else {
        return Ok(());
    };
    let leaves = tree.primitive_count() as usize;
    if leaves == 0 {
        return Ok(());
    }
    let args = AabbLeafActiveArgs {
        active: mask,
        nodes: tree.node.span(0, tree.node.len()),
        place: tree.place.handle(),
        aabb: tree.aabb.span(0, tree.aabb.len()),
        count: leaves as u32,
        seam_arena_count: 0,
    };
    // Safety: one leaf per thread, each writing its own box, reading a mask the
    // caller sized over the same primitives.
    unsafe { device.launch("contact.leaf_active", &args, leaves as u32) }?;
    // The caller propagates after all leaf changes, including this mask.
    Ok(())
}


/// The inputs half of the narrow phase, which every chunk and all four pair
/// kinds share.
///
/// A DRIVER-LOCAL struct rather than a kernel record. Each of the four
/// generated records names only the arrays its own pair kind reads, so there is
/// no one record left to share; what they still share is this list, which the
/// scene supplies once per step. Building it once and spreading it into four
/// literals keeps the resolution of each buffer in one place.
///
/// THE THREE ADJACENCY FLAGS ARE THE DRIVER'S DECISION, not a null test in a
/// body. A scene either has a vertex-edge table or it does not, which is known
/// here, so it crosses as a flag and the buffer beside it is a real
/// zero-length handle when the flag is zero.
/// The per-object statistics channel's three device arrays, carried together
/// because they are never useful apart.
///
/// THE TWO INDEX MAPS ARE THIS CHANNEL'S OWN AND ARE NOT
/// `VertexProp::object_index`: a different index space, so conflating the two
/// indexes one map with the other's indices. The dynamic
/// and static vertex spaces are separate again within them, which is why the
/// collision-mesh visitors take both and the self-contact visitors take one.
///
/// A scene that configures no statistics objects leaves all three zero-length,
/// `statistics_enabled` reads false on the device, and every recorder call is
/// an early return.
/// Allow Existing Intersections' vertex link table, as the contact, CCD and
/// intersection-scan passes read it through `pair_filter.kernel.cpp`'s
/// `pair_linked_at_start`.
///
/// A CSR over the dynamic vertices, built once by `builder.rs` and staged once
/// by `SolverState::allocate`: row `v` lists the vertices `v` is linked to, a
/// collision-mesh vertex carrying `START_LINK_COLLISION_VERTEX`. `present` is
/// zero for a scene that linked nothing, which is every scene that does not use
/// the option, and the body returns on it before reading either array. The two
/// handles are then REAL zero-length allocations, never `Handle::NONE`, for
/// the arena reason [`StatisticsRefs::none`] states.
#[derive(Clone, Copy)]
pub struct StartLinkRefs {
    pub index: ppf_cts_compute::Handle,
    pub offset: ppf_cts_compute::Handle,
    pub present: u32,
}

#[derive(Clone, Copy)]
pub struct StatisticsRefs {
    pub contact_count: ppf_cts_compute::Handle,
    pub contact_count_size: u32,
    pub object_index: ppf_cts_compute::Handle,
    pub object_index_size: u32,
    pub static_object_index: ppf_cts_compute::Handle,
    pub static_object_index_size: u32,
}

impl StatisticsRefs {
    /// The channel a scene that configures no statistics objects gets, and what
    /// a fixture with no interest in the channel passes.
    ///
    /// REAL ZERO-LENGTH HANDLES, NEVER `Handle::NONE`. A generated entry point
    /// resolves every buffer field against the arena table BEFORE the body
    /// runs, so an optional array must name a bound arena even where the body
    /// will not read it; `Handle::NONE` carries `u32::MAX` and is out of
    /// bounds. That is the arena rule arriving at the seam unchanged, and its
    /// symptom is the same: an assert naming a generated
    /// file nobody wrote, in exactly the scenes that omit the table, which
    /// reads like those scenes rather than like the field.
    ///
    /// It matches what `SolverState::allocate` produces for such a scene rather
    /// than approximating it, so a fixture and a live run take the same path.
    ///
    /// No PRODUCTION caller: a live run gets its channel from
    /// `SolverState::allocate`, whether or not the scene configures statistics
    /// objects. What reads this are three fixtures over scenes that configure
    /// none: `assemble_one` and
    /// `a_vertex_past_the_collider_surface_comes_back_through_the_diagnostic_channel`
    /// in `driver/collider.rs`, and `assemble_against_collider` in this file's
    /// test module.
    #[cfg(test)]
    pub fn absent(device: &mut impl Device) -> Result<Self, ppf_cts_compute::Fault> {
        let handle = device.alloc(0, size_of::<u32>(), align_of::<u32>(),
                                  AllocLabel("statistics.absent"))?;
        Ok(Self {
            contact_count: handle,
            contact_count_size: 0,
            object_index: handle,
            object_index_size: 0,
            static_object_index: handle,
            static_object_index_size: 0,
        })
    }
}

use super::friction_memory::FrictionMemoryRefs;

struct NarrowPhaseInputs {
    /// The per-object statistics channel; see [`StatisticsRefs`].
    statistics: StatisticsRefs,
    /// The SAND grain inputs and the three per-pair blocks the point-point
    /// visitor writes. Inert for a scene with no grain: `grain_inv_inertia`
    /// is all zeros and every grain branch reads false.
    grain_inv_inertia: ppf_cts_compute::Handle,
    grain_omega: ppf_cts_compute::Handle,
    /// The three per-vertex friction accumulators, owned by `SolverState` for
    /// the same reason `grain_omega` is: they must exist in a scene this layer
    /// is not built for.
    grain_torque: ppf_cts_compute::Handle,
    grain_stiffness: ppf_cts_compute::Handle,
    grain_normal: ppf_cts_compute::Handle,
    dt: f32,
    x0: ppf_cts_compute::Handle,
    x: ppf_cts_compute::Handle,
    face: ppf_cts_compute::Handle,
    edge: ppf_cts_compute::Handle,
    vertex_prop: ppf_cts_compute::Handle,
    face_prop: ppf_cts_compute::Handle,
    edge_prop: ppf_cts_compute::Handle,
    vertex_param: ppf_cts_compute::Handle,
    face_param: ppf_cts_compute::Handle,
    edge_param: ppf_cts_compute::Handle,
    vertex_edge_index: ppf_cts_compute::Handle,
    vertex_edge_offset: ppf_cts_compute::Handle,
    has_vertex_edge: u32,
    vertex_face_index: ppf_cts_compute::Handle,
    vertex_face_offset: ppf_cts_compute::Handle,
    has_vertex_face: u32,
    edge_face_index: ppf_cts_compute::Handle,
    edge_face_offset: ppf_cts_compute::Handle,
    has_edge_face: u32,
    start_link: StartLinkRefs,
    /// The ELASTIC SNAPSHOT the dynamic stiffness reads, which is `tmp_fixed`
    /// and never the matrix being assembled into.
    fixed_index: ppf_cts_compute::Handle,
    fixed_offset: ppf_cts_compute::Handle,
    fixed_value: ppf_cts_compute::Handle,
    row_count: u32,
    /// The three `ParamSet` fields the visitors read, taken here rather than
    /// crossing as a pointer to the whole struct.
    friction_mode: u32,
    barrier_id: u32,
    friction_eps: f32,
    /// The friction's memory; see [`FrictionMemoryRefs`].
    memory: FrictionMemoryRefs,
}

/// The inputs half of the collision-mesh passes.
///
/// A DRIVER-LOCAL struct, as [`NarrowPhaseInputs`] is and for the same reason.
/// It carries no barrier selector: the collision-mesh passes assemble the
/// one-sided PUSH barrier at all three sites rather than the family the scene
/// selects, so `ParamSet::barrier` is not one of the fields they read.
struct CollisionInputs {
    /// The per-object statistics channel; see [`StatisticsRefs`].
    statistics: StatisticsRefs,
    x0: ppf_cts_compute::Handle,
    x: ppf_cts_compute::Handle,
    face: ppf_cts_compute::Handle,
    edge: ppf_cts_compute::Handle,
    vertex_prop: ppf_cts_compute::Handle,
    face_prop: ppf_cts_compute::Handle,
    edge_prop: ppf_cts_compute::Handle,
    vertex_param: ppf_cts_compute::Handle,
    face_param: ppf_cts_compute::Handle,
    edge_param: ppf_cts_compute::Handle,
    start_link: StartLinkRefs,
    /// The static side, at ONE POSE: it has no start and no end.
    static_x: ppf_cts_compute::Handle,
    static_face: ppf_cts_compute::Handle,
    static_edge: ppf_cts_compute::Handle,
    static_vertex_prop: ppf_cts_compute::Handle,
    static_face_prop: ppf_cts_compute::Handle,
    static_edge_prop: ppf_cts_compute::Handle,
    static_vertex_param: ppf_cts_compute::Handle,
    static_face_param: ppf_cts_compute::Handle,
    static_edge_param: ppf_cts_compute::Handle,
    fixed_index: ppf_cts_compute::Handle,
    fixed_offset: ppf_cts_compute::Handle,
    fixed_value: ppf_cts_compute::Handle,
    row_count: u32,
    friction_mode: u32,
    friction_eps: f32,
    /// The friction's memory; see [`FrictionMemoryRefs`].
    memory: FrictionMemoryRefs,
    dt: f32,
}

/// # Safety
/// `param` and both position arrays must outlive the call.
impl Contact {
    unsafe fn narrow_phase_inputs(
        &self,
        mesh: MeshRefs,
        param: *const ParamSet,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        // THE GRAIN SPIN COMES FROM THE CALLER, `SolverState` being its single
        // owner: the recover and the integrate write it, so a copy held here
        // would be seeded once and never see either.
        grain_omega: ppf_cts_compute::Handle,
        grain_torque: ppf_cts_compute::Handle,
        grain_stiffness: ppf_cts_compute::Handle,
        grain_normal: ppf_cts_compute::Handle,
        statistics: StatisticsRefs,
        memory: FrictionMemoryRefs,
    ) -> NarrowPhaseInputs {
        let pattern = reference.pattern();
        NarrowPhaseInputs {
            statistics,
            grain_inv_inertia: self.grain_inv_inertia.handle(),
            grain_omega,
            grain_torque,
            grain_stiffness,
            grain_normal,
            dt: (*param).dt,
            x0: x0,
            x: x,
            face: mesh.face,
            edge: mesh.edge,
            vertex_prop: mesh.vertex_prop,
            face_prop: mesh.face_prop,
            edge_prop: mesh.edge_prop,
            vertex_param: mesh.vertex_param,
            face_param: mesh.face_param,
            edge_param: mesh.edge_param,
            vertex_edge_index: mesh.vertex_edge_index,
            vertex_edge_offset: mesh.vertex_edge_offset,
            has_vertex_edge: mesh.has_vertex_edge,
            vertex_face_index: mesh.vertex_face_index,
            vertex_face_offset: mesh.vertex_face_offset,
            has_vertex_face: mesh.has_vertex_face,
            edge_face_index: mesh.edge_face_index,
            edge_face_offset: mesh.edge_face_offset,
            has_edge_face: mesh.has_edge_face,
            start_link: mesh.start_link,
            fixed_index: mesh.fixed_index,
            fixed_offset: mesh.fixed_offset,
            fixed_value: reference.value_handle(),
            row_count: pattern.rows,
            friction_mode: (*param).friction_mode as u32,
            barrier_id: (*param).barrier as u32,
            friction_eps: (*param).friction_eps,
            memory,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    // The four element records the fixtures build by hand. Production code here
    // names them only through a handle, so they are a test-only import.
    use crate::data::{FaceParam, FaceProp, VertexParam, VertexProp};
    use crate::driver::launch::host_device;

    /// The oracle for [`first_assembly_overlap`]: every vertex report in
    /// ascending slot order, then every edge report, each read through the one
    /// decoder the host reads an assembly report with.
    fn host_first_assembly_overlap(vertex: &[u32], edge: &[u32]) -> Option<ccd::AssemblyOverlap> {
        vertex
            .chunks(ccd::OVERLAP_WORDS)
            .chain(edge.chunks(ccd::OVERLAP_WORDS))
            .find_map(ccd::decode_assembly_overlap)
    }

    /// Report arrays for the given slot counts, each flag written as
    /// `(on the vertex array, slot, kind)` with a record that names its slot.
    fn overlap_reports(
        vertex_slots: usize,
        edge_slots: usize,
        flags: &[(bool, usize, u32)],
    ) -> (Vec<u32>, Vec<u32>) {
        let mut vertex = vec![0u32; ccd::OVERLAP_WORDS * vertex_slots];
        let mut edge = vec![0u32; ccd::OVERLAP_WORDS * edge_slots];
        for &(on_vertex, slot, kind) in flags {
            let words = if on_vertex { &mut vertex } else { &mut edge };
            let record = [
                1u32,
                kind,
                slot as u32,
                slot as u32 + 1,
                (0.25f32 + slot as f32).to_bits(),
                0.5f32.to_bits(),
            ];
            words[ccd::OVERLAP_WORDS * slot..ccd::OVERLAP_WORDS * (slot + 1)]
                .copy_from_slice(&record);
        }
        (vertex, edge)
    }

    fn select_on_device(
        device: &mut impl Device,
        fold: &mut crate::driver::reduce::DeviceWordFold,
        vertex_words: &[u32],
        edge_words: &[u32],
    ) -> Option<ccd::AssemblyOverlap> {
        let mut vertex = readback::<u32>(device, vertex_words.len(), "test.overlap_vertex")
            .expect("the vertex reports size");
        vertex.seed(device, vertex_words).expect("the vertex reports seed");
        let mut edge = readback::<u32>(device, edge_words.len(), "test.overlap_edge")
            .expect("the edge reports size");
        edge.seed(device, edge_words).expect("the edge reports seed");
        first_assembly_overlap(
            device,
            fold,
            &mut vertex,
            vertex_words.len() / ccd::OVERLAP_WORDS,
            &mut edge,
            edge_words.len() / ccd::OVERLAP_WORDS,
        )
        .expect("the selection runs")
    }

    #[test]
    fn the_device_overlap_selection_names_the_pair_the_host_scan_names() {
        let mut device = host_device();
        let mut fold = crate::driver::reduce::DeviceWordFold::default();
        let cases: &[(usize, usize, &[(bool, usize, u32)])] = &[
            // Nothing to reduce, and the healthy case over both arrays.
            (0, 0, &[]),
            (1, 0, &[]),
            (300, 700, &[]),
            // Slot zero, and the last vertex slot in the second leaf block.
            (5, 0, &[(true, 0, 6), (true, 4, 6)]),
            (300, 700, &[(true, 299, 6)]),
            // A vertex report outranks an edge report at a lower slot.
            (300, 700, &[(false, 0, 9), (true, 299, 7)]),
            // Two edge reports straddling a leaf block boundary: the lower wins.
            (300, 700, &[(false, 513, 8), (false, 512, 9)]),
            // A sweep kind, an unknown kind and a kind just below the assembly's
            // are flagged and skipped, as the decoder skips them.
            (300, 700, &[(true, 5, 3), (true, 6, 10), (true, 7, 5), (false, 40, 6)]),
            // Every assembly kind at once: the lowest vertex slot names kind 9.
            (8, 8, &[(true, 3, 9), (true, 4, 6), (false, 0, 7), (false, 1, 8)]),
            // Three rungs over the vertex leaves.
            (65_537, 3, &[(true, 65_536, 6), (false, 2, 7)]),
            // No vertex report array at all.
            (0, 70_000, &[(false, 69_999, 8)]),
        ];
        for &(vertex_slots, edge_slots, flags) in cases {
            let (vertex, edge) = overlap_reports(vertex_slots, edge_slots, flags);
            assert_eq!(
                select_on_device(&mut device, &mut fold, &vertex, &edge),
                host_first_assembly_overlap(&vertex, &edge),
                "vertex_slots={vertex_slots} edge_slots={edge_slots} flags={flags:?}"
            );
        }
    }

    #[test]
    fn the_device_overlap_selection_agrees_with_the_host_scan_on_scattered_flags() {
        let mut device = host_device();
        let mut fold = crate::driver::reduce::DeviceWordFold::default();
        let mut state = 0x9e37_79b9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for trial in 0..40 {
            let vertex_slots = (next() % 3000) as usize;
            let edge_slots = (next() % 3000) as usize;
            let wanted = next() % 6;
            let mut flags = Vec::new();
            for _ in 0..wanted {
                let on_vertex = next() % 2 == 0;
                let slots = if on_vertex { vertex_slots } else { edge_slots };
                if slots > 0 {
                    flags.push((on_vertex, next() as usize % slots, next() % 12));
                }
            }
            let (vertex, edge) = overlap_reports(vertex_slots, edge_slots, &flags);
            assert_eq!(
                select_on_device(&mut device, &mut fold, &vertex, &edge),
                host_first_assembly_overlap(&vertex, &edge),
                "trial {trial}: vertex_slots={vertex_slots} edge_slots={edge_slots} flags={flags:?}"
            );
        }
    }

    #[test]
    #[ignore = "release timing experiment"]
    fn benchmark_contact_overlap_selection() {
        let mut device = host_device();
        let mut fold = crate::driver::reduce::DeviceWordFold::default();
        for vertex_slots in [16_384usize, 262_144, 1_048_576] {
            // About three edges per vertex, and a healthy step flags nothing,
            // so the host scan runs to the end of both arrays.
            let edge_slots = 3 * vertex_slots;
            let (vertex_words, edge_words) = overlap_reports(vertex_slots, edge_slots, &[]);
            let mut vertex = readback::<u32>(&mut device, vertex_words.len(), "bench.vertex")
                .expect("sizes");
            vertex.seed(&mut device, &vertex_words).expect("seeds");
            let mut edge =
                readback::<u32>(&mut device, edge_words.len(), "bench.edge").expect("sizes");
            edge.seed(&mut device, &edge_words).expect("seeds");
            let mut samples = [Vec::new(), Vec::new()];
            for repetition in 0..10 {
                for mode in [repetition % 2, 1 - repetition % 2] {
                    let start = std::time::Instant::now();
                    let found = if mode == 0 {
                        let _ = vertex.handle();
                        let _ = edge.handle();
                        vertex.download(&mut device).expect("downloads");
                        edge.download(&mut device).expect("downloads");
                        host_first_assembly_overlap(vertex.host(), edge.host())
                    } else {
                        first_assembly_overlap(
                            &mut device,
                            &mut fold,
                            &mut vertex,
                            vertex_slots,
                            &mut edge,
                            edge_slots,
                        )
                        .expect("selects")
                    };
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    assert!(found.is_none());
                    if repetition > 1 {
                        samples[mode].push(elapsed);
                    }
                }
            }
            for (mode, times) in samples.iter_mut().enumerate() {
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "overlap-select vertex_slots={vertex_slots} edge_slots={edge_slots} path={} \
                     median_ms={:.6} min_ms={:.6} max_ms={:.6}",
                    if mode == 0 { "host" } else { "device" },
                    times[4],
                    times[0],
                    times[7]
                );
            }
        }
    }

    // WHAT REMAINS A DIRECT CALL IN THIS FILE, AND WHY. Nothing in the driver
    // above: every dispatch the contact subsystem makes goes through
    // `Device::launch`. The three below are ORACLES, reached only from the test
    // that follows them, and a test calling a shared body directly is a test
    // rather than a driver reaching around the seam. What that test compares is
    // arithmetic no shared body checks, so the oracle has to be the body itself.
    //
    // Each takes a thread range, so each IS a dispatch by the property that
    // defines one, which is why it may be named here and nowhere above. None
    // has a production caller on any backend: the body they wrap,
    // `extend_contact_force_hessian`, is reached in production from INSIDE
    // the narrow-phase visitors of `contact/contact_narrow.kernel.cpp` and
    // `contact/collision_narrow.kernel.cpp`, so these three launchers exist for
    // the arity the test wants to call one at a time.
    extern "C" {
        fn extend_contact2_entry(
            weight: *const f32,
            force: *const f32,
            hessian: *const f32,
            extended_force: *mut f32,
            extended_hessian: *mut f32,
            begin: u32,
            end: u32,
        );
        fn extend_contact3_entry(
            weight: *const f32,
            force: *const f32,
            hessian: *const f32,
            extended_force: *mut f32,
            extended_hessian: *mut f32,
            begin: u32,
            end: u32,
        );
        fn extend_contact4_entry(
            weight: *const f32,
            force: *const f32,
            hessian: *const f32,
            extended_force: *mut f32,
            extended_hessian: *mut f32,
            begin: u32,
            end: u32,
        );
    }

    /// One contact's extended force and Hessian, from the shared body.
    fn extend(arity: usize, weight: &[f32], force: [f32; 3], hessian: [f32; 9]) -> (Vec<f32>, Vec<f32>) {
        let n = arity;
        let mut extended_force = vec![0.0f32; 3 * n];
        let mut extended_hessian = vec![0.0f32; 9 * n * n];
        // Safety: every buffer is sized for one element of this arity, which is
        // what the entry point writes over the range [0, 1).
        unsafe {
            let (w, f, h) = (weight.as_ptr(), force.as_ptr(), hessian.as_ptr());
            let (ef, eh) = (extended_force.as_mut_ptr(), extended_hessian.as_mut_ptr());
            match arity {
                2 => extend_contact2_entry(w, f, h, ef, eh, 0, 1),
                3 => extend_contact3_entry(w, f, h, ef, eh, 0, 1),
                _ => extend_contact4_entry(w, f, h, ef, eh, 0, 1),
            }
        }
        (extended_force, extended_hessian)
    }

    /// THE INDEXING THE SCATTER PERFORMS BY HAND, at every arity.
    ///
    /// `Contact::scatter` reads one 3x3 block out of a `3N x 3N` column-major
    /// matrix staged in a fixed 144-float slot, and the stride it uses is `3 *
    /// arity` rather than 12. That arithmetic is the one piece of the contact
    /// walk that no shared body checks: a wrong stride still produces a
    /// symmetric, plausible matrix, so the only symptom is a trajectory that is
    /// subtly wrong. This compares the extraction against the congruence the
    /// shared body is defined by, `w_i w_j H`.
    #[test]
    fn a_contacts_hessian_blocks_are_read_at_the_stride_its_arity_gives() {
        // Asymmetric on purpose: a symmetric H and equal weights hide a
        // transposed read and a swapped (i, j).
        let hessian = [1.0f32, 2.0, 3.0, 40.0, 50.0, 60.0, 700.0, 800.0, 900.0];
        let force = [7.0f32, -11.0, 13.0];
        for arity in [2usize, 3, 4] {
            let weight: Vec<f32> = (0..arity).map(|i| 1.0 + i as f32).collect();
            let (extended_force, extended_hessian) = extend(arity, &weight, force, hessian);
            let stride = 3 * arity;
            for i in 0..arity {
                for d in 0..3 {
                    let got = extended_force[3 * i + d];
                    let want = weight[i] * force[d];
                    assert_eq!(
                        got, want,
                        "arity {arity}: the force on vertex {i}, component {d}, reads {got} \
                         where the congruence gives {want}"
                    );
                }
            }
            for i in 0..arity {
                for j in 0..arity {
                    for c in 0..3usize {
                        for r in 0..3usize {
                            let got = extended_hessian[stride * (3 * j + c) + 3 * i + r];
                            let want = weight[i] * weight[j] * hessian[3 * c + r];
                            assert_eq!(
                                got, want,
                                "arity {arity}: block ({i}, {j}) element ({r}, {c}) reads \
                                 {got} where the congruence gives {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A 144-float slot holds every arity's matrix in its head, so the same
    /// extraction expression must reach the same numbers when the staging is
    /// the fixed-width buffer the walk actually uses.
    #[test]
    fn the_fixed_width_staging_slot_holds_each_arity_in_its_head() {
        let hessian = [1.0f32, 2.0, 3.0, 40.0, 50.0, 60.0, 700.0, 800.0, 900.0];
        let force = [7.0f32, -11.0, 13.0];
        for arity in [2usize, 3, 4] {
            let weight: Vec<f32> = (0..arity).map(|i| 1.0 + i as f32).collect();
            let (extended_force, extended_hessian) = extend(arity, &weight, force, hessian);
            let mut slot_force = [0.0f32; 12];
            let mut slot_hessian = [0.0f32; 144];
            slot_force[..3 * arity].copy_from_slice(&extended_force);
            slot_hessian[..9 * arity * arity].copy_from_slice(&extended_hessian);
            let stride = 3 * arity;
            for i in 0..arity {
                for j in 0..arity {
                    for c in 0..3usize {
                        for r in 0..3usize {
                            assert_eq!(
                                slot_hessian[stride * (3 * j + c) + 3 * i + r],
                                weight[i] * weight[j] * hessian[3 * c + r],
                                "arity {arity}: the fixed-width slot does not hold block \
                                 ({i}, {j}) where the stride says it does"
                            );
                        }
                    }
                }
            }
            assert_eq!(slot_force[3 * arity..], [0.0f32; 12][3 * arity..]);
        }
    }

    /// A dynamic vertex a millimetre above a static collider triangle, with the
    /// diagonal-only sparsity `builder.rs` registers for every vertex.
    ///
    /// Safety: `DataSet` is a `repr(C)` aggregate of `CVec` handles, plain
    /// integers and nested aggregates of the same, so an all-zero bit pattern is
    /// a valid inhabitant, and a zeroed `CVec` is the null handle `Drop` no-ops
    /// on. This is the fixture pattern `test_scene.rs` established.
    fn scene_over_a_collider(height: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::driver::test_scene::position;
        use crate::data::{Vec2u, Vec3u};

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![position(0.0, height, 0.0)];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 1;
        let rows: Vec<Vec<u32>> = vec![vec![0]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);

        // The collider: one triangle in the y = 0 plane, wide enough that the
        // vertex projects into its interior.
        let collider = vec![
            position(-1.0, 0.0, -1.0),
            position(1.0, 0.0, -1.0),
            position(0.0, 0.0, 1.0),
        ];
        data.constraint.mesh.vertex = CVec::from(&collider[..]);
        data.constraint.mesh.face = CVec::from(&[Vec3u::new(0, 1, 2)][..]);
        data.constraint.mesh.prop.vertex = CVec::from(&[VertexProp::default(); 3][..]);
        data.constraint.mesh.prop.face = CVec::from(&[FaceProp::default()][..]);
        data.constraint.mesh.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        let mut face_param = FaceParam::default();
        face_param.ghat = 0.01;
        face_param.offset = 0.0;
        face_param.friction = 0.0;
        data.constraint.mesh.param_arrays.face = CVec::from(&[face_param][..]);
        data
    }

    /// Two free grains on the x axis, `gap` apart, and NOTHING else.
    ///
    /// No faces, no edges and no collider, which is the shape of a faceless
    /// SAND cloud: the point-POINT sweep is the only one that can bound a step
    /// driving these two through each other, every other sweep needing a face
    /// or an edge to query against.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_of_two_grains(gap: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::Vec2u;
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-0.5 * gap, 0.0, 0.0),
            position(0.5 * gap, 0.0, 0.0),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop, prop][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 2;
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        data
    }

    /// Drive the two grains to `end_gap` and run the CCD line search.
    fn sweep_two_grains(gap: f32, end_gap: f32) -> f32 {
        let data = scene_of_two_grains(gap);
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.grain.x0");
            let a = crate::driver::test_scene::position(-0.5 * end_gap, 0.0, 0.0);
            let b = crate::driver::test_scene::position(0.5 * end_gap, 0.0, 0.0);
            let finish_host: [f32; 6] = [a[0], a[1], a[2], b[0], b[1], b[2]];
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.grain.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(
                filter.overlapping_start().is_none(),
                "a pair {gap} apart did not begin the step overlapping"
            );
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_two_grains_driven_through_each_other() {
        // 0.5 apart, commanded to swap places, so the separation closes by 1.0
        // over the step. The advance parks them at `park_floor(0.01) = 1e-4`,
        // so the answer is just under 0.5.
        //
        // THIS IS THE SWEEP A FACELESS CLOUD DEPENDS ON, and it is also the
        // scene shape that has no face tree at all: the point-face and both
        // collision-mesh sweeps must be SKIPPED here rather than dispatched
        // over a tree `rebuild_trees` never built.
        let toi = sweep_two_grains(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the grain sweep returned {toi}, not the ~0.4999 that stops two \
             grains at their contact offsets"
        );
    }

    #[test]
    fn two_grains_moving_apart_keep_the_whole_step() {
        let toi = sweep_two_grains(0.5, 1.5);
        assert_eq!(toi, 1.0, "two grains moving APART had their step cut to {toi}");
    }

    /// A free grain `height` above the MIDDLE of a two-meter rod edge, and no
    /// faces (public issue #154).
    ///
    /// The grain owns no edge and the rod edge has no face, so the point-face
    /// and edge-edge sweeps cannot see the pair, and the rod's end points stay
    /// a meter from the grain throughout, so the point-point sweep finds
    /// nothing either. The answer is the point-edge sweep's alone.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_of_a_grain_over_a_rod_edge(height: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{EdgeParam, EdgeProp, Vec2u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-1.0, 0.0, 0.0),
            position(1.0, 0.0, 0.0),
            position(0.0, height, 0.0),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 3][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 3;
        data.mesh.mesh.edge = CVec::from(&[Vec2u::new(0, 1)][..]);
        let mut edge_prop = EdgeProp::default();
        edge_prop.mass = 1.0;
        edge_prop.fixed = false;
        edge_prop.param_index = 0;
        data.prop.edge = CVec::from(&[edge_prop][..]);
        let mut edge_param = EdgeParam::default();
        edge_param.ghat = 0.01;
        edge_param.offset = 0.0;
        data.param_arrays.edge = CVec::from(&[edge_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1], vec![2]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        data
    }

    /// Drive the grain from `height` to `end_height` with the rod held still.
    fn sweep_grain_over_a_rod_edge(height: f32, end_height: f32) -> f32 {
        let data = scene_of_a_grain_over_a_rod_edge(height);
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.rod.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, 0.0, 0.0),
                crate::driver::test_scene::position(1.0, 0.0, 0.0),
                crate::driver::test_scene::position(0.0, end_height, 0.0),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.rod.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_a_grain_driven_through_the_middle_of_a_rod_edge() {
        // Half a meter above the edge and commanded a full meter down, so an
        // unfiltered step carries the grain through it. The advance parks the
        // grain at `park_floor(0.01) = 1e-4`, so the answer is just under 0.5.
        let toi = sweep_grain_over_a_rod_edge(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the line search returned {toi} for a grain driven through the \
             middle of a rod edge, not the ~0.4999 that stops it at the edge"
        );
    }

    #[test]
    fn a_grain_moving_away_from_a_rod_edge_keeps_the_whole_step() {
        let toi = sweep_grain_over_a_rod_edge(0.5, 1.5);
        assert_eq!(toi, 1.0, "a grain moving AWAY from a rod edge had its step cut to {toi}");
    }

    /// A soup for the final gate: triangles, loose edges that are rods or not,
    /// and a collision mesh, every element on vertices of its own unless the
    /// caller shares them.
    struct GateScene {
        vertex: Vec<[f32; 3]>,
        face: Vec<[u32; 3]>,
        edge: Vec<([u32; 2], bool)>,
        collider_vertex: Vec<[f32; 3]>,
        collider_face: Vec<[u32; 3]>,
        collider_edge: Vec<[u32; 2]>,
        offset: f32,
    }

    type GatePair = (u32, u32, u32);

    impl GateScene {
        fn data(&self) -> Box<crate::data::DataSet> {
            use crate::cvec::CVec;
            use crate::cvecvec::CVecVec;
            use crate::data::{EdgeParam, EdgeProp, FaceParam, FaceProp, Vec2u, Vec3u};
            use crate::driver::test_scene::position;
            let place = |p: &[[f32; 3]]| -> Vec<_> {
                p.iter().map(|p| position(p[0], p[1], p[2])).collect()
            };
            let faces = |f: &[[u32; 3]]| -> Vec<_> {
                f.iter().map(|f| Vec3u::new(f[0], f[1], f[2])).collect()
            };
            let (ghat, offset) = (0.05, self.offset);
            let vertex_param = VertexParam { ghat, offset, friction: 0.0 };
            let face_param = FaceParam { ghat, offset, ..Default::default() };
            let edge_param = EdgeParam { ghat, offset, ..Default::default() };
            let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
            let n = self.vertex.len();
            data.vertex.curr = CVec::from(&place(&self.vertex)[..]);
            data.vertex.prev = CVec::from(&place(&self.vertex)[..]);
            let prop = VertexProp { mass: 1.0, ..Default::default() };
            data.prop.vertex = CVec::from(&vec![prop; n][..]);
            data.param_arrays.vertex = CVec::from(&[vertex_param][..]);
            data.surface_vert_count = n as u32;
            data.mesh.mesh.face = CVec::from(&faces(&self.face)[..]);
            data.prop.face = CVec::from(&vec![FaceProp::default(); self.face.len()][..]);
            data.param_arrays.face = CVec::from(&[face_param][..]);
            let edge: Vec<_> = self.edge.iter().map(|(e, _)| Vec2u::new(e[0], e[1])).collect();
            data.mesh.mesh.edge = CVec::from(&edge[..]);
            let edge_prop: Vec<_> = self
                .edge
                .iter()
                .map(|(_, rod)| EdgeProp { mass: f32::from(*rod), ..Default::default() })
                .collect();
            data.prop.edge = CVec::from(&edge_prop[..]);
            data.param_arrays.edge = CVec::from(&[edge_param][..]);
            let rows: Vec<Vec<u32>> = (0..n as u32).map(|i| vec![i]).collect();
            let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(); n];
            data.fixed_index_table = CVecVec::from(&rows[..]);
            data.transpose_table = CVecVec::from(&transpose[..]);
            if !self.collider_vertex.is_empty() {
                let mesh = &mut data.constraint.mesh;
                mesh.vertex = CVec::from(&place(&self.collider_vertex)[..]);
                mesh.prop.vertex =
                    CVec::from(&vec![VertexProp::default(); self.collider_vertex.len()][..]);
                mesh.param_arrays.vertex = CVec::from(&[vertex_param][..]);
                mesh.face = CVec::from(&faces(&self.collider_face)[..]);
                mesh.prop.face =
                    CVec::from(&vec![FaceProp::default(); self.collider_face.len()][..]);
                mesh.param_arrays.face = CVec::from(&[face_param][..]);
                let edge: Vec<_> =
                    self.collider_edge.iter().map(|e| Vec2u::new(e[0], e[1])).collect();
                mesh.edge = CVec::from(&edge[..]);
                mesh.prop.edge = CVec::from(&vec![EdgeProp::default(); edge.len()][..]);
                mesh.param_arrays.edge = CVec::from(&[edge_param][..]);
            }
            data
        }

        /// The pairs the gate reports over the step's contact-margin boxes, and
        /// over the boxes `refresh_gate_leaves` fits to the pose.
        fn reports(&self) -> [std::collections::BTreeSet<GatePair>; 2] {
            let data = self.data();
            // Safety: the boxed scene outlives every borrow below.
            unsafe {
                let mut device = host_device();
                let mut contact = Contact::allocate(&mut device, &data).expect("the scene allocates");
                let mesh = crate::driver::state::test_mesh_of(&mut device, &data);
                let refs = mesh.refs();
                let flat: Vec<f32> = self.vertex.iter().flatten().copied().collect();
                let block = crate::driver::state::position_block(&mut device, &flat, "test.gate.x");
                let pose = block.handle();
                contact
                    .rebuild_trees(&mut device, refs, pose, Windows::default())
                    .expect("the trees build");
                [false, true].map(|gate| {
                    if gate {
                        contact
                            .refresh_gate_leaves(&mut device, refs, pose, Windows::default())
                            .expect("the gate's leaves refresh");
                    }
                    let report = contact
                        .check_intersection(&mut device, refs, pose, Windows::default())
                        .expect("the gate runs");
                    assert_eq!(report.found as usize, report.records.len(), "records overflowed");
                    let set: std::collections::BTreeSet<GatePair> =
                        report.records.iter().map(|r| (r.itype, r.elem0, r.elem1)).collect();
                    assert_eq!(set.len(), report.records.len(), "a pair was reported twice");
                    set
                })
            }
        }
    }

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
        std::array::from_fn(|k| f64::from(a[k]) - f64::from(b[k]))
    }

    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        (0..3).map(|k| a[k] * b[k]).sum()
    }

    /// Whether the segment clearly crosses the triangle, in `f64` and away from
    /// every boundary, so the solver's `f32` predicate has no excuse.
    fn clearly_pierces(e: [[f32; 3]; 2], t: [[f32; 3]; 3]) -> bool {
        let (d1, d2) = (sub(t[1], t[0]), sub(t[2], t[0]));
        let n = [
            d1[1] * d2[2] - d1[2] * d2[1],
            d1[2] * d2[0] - d1[0] * d2[2],
            d1[0] * d2[1] - d1[1] * d2[0],
        ];
        let area = dot(n, n).sqrt();
        let (a, b) = (sub(e[0], t[0]), sub(e[1], t[0]));
        let (s, u) = (dot(a, n), dot(b, n));
        if area < 1e-3 || s * u >= 0.0 || s.abs().min(u.abs()) < 1e-4 * area {
            return false;
        }
        let w = s / (s - u);
        let r: [f64; 3] = std::array::from_fn(|k| a[k] + w * (b[k] - a[k]));
        let (a00, a01, a11) = (dot(d1, d1), dot(d1, d2), dot(d2, d2));
        let det = a00 * a11 - a01 * a01;
        let p = (a11 * dot(d1, r) - a01 * dot(d2, r)) / det;
        let q = (a00 * dot(d2, r) - a01 * dot(d1, r)) / det;
        p > 1e-3 && q > 1e-3 && p + q < 1.0 - 1e-3
    }

    #[test]
    fn the_gate_reports_grazing_and_collider_crossings() {
        // One triangle and one edge, as a dynamic pair, as a dynamic edge
        // through a collider face, and as a collider edge through a dynamic
        // face. Every one crosses, some by the last bits of a coordinate.
        let tiny = f32::EPSILON;
        let triangle = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
        let crossing: [[[f32; 3]; 2]; 6] = [
            [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
            // Through the interior by one step of a float.
            [[0.1, 0.1, -1.0], [0.1, 0.1, tiny]],
            // Beside the bottom side, inside it by a few steps.
            [[0.0, -1.0 + 4.0 * tiny, -0.5], [0.0, -1.0 + 4.0 * tiny, 0.5]],
            // Beside the top corner.
            [[0.0, 1.0 - 8.0 * tiny, -0.5], [0.0, 1.0 - 8.0 * tiny, 0.5]],
            // Nearly in the plane, so its box is as flat as the triangle's.
            [[-0.4, 0.0, -1e-7], [0.4, 0.0, 1e-7]],
            // A very short edge.
            [[0.2, -0.3, -1e-12], [0.2, -0.3, 1e-12]],
        ];
        for (case, e) in crossing.iter().enumerate() {
            let vertex: Vec<[f32; 3]> = triangle.iter().chain(e).copied().collect();
            let pair = GateScene {
                vertex: vertex.clone(),
                face: vec![[0, 1, 2]],
                edge: vec![([3, 4], false)],
                collider_vertex: Vec::new(),
                collider_face: Vec::new(),
                collider_edge: Vec::new(),
                offset: 0.0,
            };
            let expect = |scene: &GateScene, kind: u32| {
                let [wide, gate] = scene.reports();
                assert!(gate.contains(&(kind, 0, 0)), "case {case} kind {kind}: missed");
                assert_eq!(wide, gate, "case {case} kind {kind}");
            };
            expect(&pair, intersection::RECORD_FACE_EDGE);
            expect(
                &GateScene {
                    vertex: e.to_vec(),
                    face: Vec::new(),
                    edge: vec![([0, 1], false)],
                    collider_vertex: triangle.to_vec(),
                    collider_face: vec![[0, 1, 2]],
                    collider_edge: Vec::new(),
                    offset: 0.0,
                },
                intersection::RECORD_COLLISION_MESH,
            );
            expect(
                &GateScene {
                    vertex: triangle.to_vec(),
                    face: vec![[0, 1, 2]],
                    edge: Vec::new(),
                    collider_vertex: e.to_vec(),
                    collider_face: Vec::new(),
                    collider_edge: vec![[0, 1]],
                    offset: 0.0,
                },
                intersection::RECORD_COLLISION_EDGE,
            );
        }
    }

    #[test]
    fn the_gates_own_boxes_lose_no_pair_of_a_random_soup() {
        // Triangles, rods, shell edges and a collider thrown into one box, on
        // free coordinates, on a coarse grid (touching, coplanar and collapsed
        // elements) and far from the origin.
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        let mut random = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((mixed ^ (mixed >> 31)) >> 40) as f32 / 16_777_216.0
        };
        let mut seen = [0usize; 5];
        for trial in 0..240 {
            let mut points = |n: usize| -> Vec<[f32; 3]> {
                (0..n)
                    .map(|_| {
                        std::array::from_fn(|_| match trial % 3 {
                            0 => random(),
                            1 => (random() * 6.0).round() / 6.0,
                            _ => random() + 500.0,
                        })
                    })
                    .collect()
            };
            let (t, s) = (8u32, 14u32);
            let vertex = points((3 * t + 2 * s) as usize);
            let collider_vertex = points(12);
            let mut edge: Vec<([u32; 2], bool)> = Vec::new();
            for f in 0..t {
                edge.extend([[0, 1], [1, 2], [2, 0]].map(|[a, b]| ([3 * f + a, 3 * f + b], false)));
            }
            // Rods and shell edges interleave, so a rod is the higher edge of
            // some mixed pairs and the lower one of others.
            for k in 0..s {
                let at = (k as usize * 7) % (edge.len() + 1);
                edge.insert(at, ([3 * t + 2 * k, 3 * t + 2 * k + 1], k % 2 == 0));
            }
            let scene = GateScene {
                vertex,
                face: (0..t).map(|f| [3 * f, 3 * f + 1, 3 * f + 2]).collect(),
                edge,
                collider_face: (0..4).map(|f| [3 * f, 3 * f + 1, 3 * f + 2]).collect(),
                collider_edge: (0..4)
                    .flat_map(|f| [[3 * f, 3 * f + 1], [3 * f + 1, 3 * f + 2], [3 * f + 2, 3 * f]])
                    .collect(),
                collider_vertex,
                offset: 0.004,
            };
            let [wide, gate] = scene.reports();
            assert!(gate.is_subset(&wide), "trial {trial}: the wide boxes missed a pair");
            for r in &gate {
                seen[r.0 as usize] += 1;
            }
            let at = |i: u32| scene.vertex[i as usize];
            let still = |i: u32| scene.collider_vertex[i as usize];
            // WHAT ONLY THE WIDE BOXES REPORT IS NOT A CROSSING: the two boxes
            // are exact and apart, so the elements are too. The predicate can
            // say otherwise on a sliver, where its 2x2 solve is all rounding.
            for &(kind, face, e) in wide.difference(&gate) {
                assert_eq!(kind, intersection::RECORD_FACE_EDGE, "trial {trial}");
                let f = scene.face[face as usize].map(at);
                let e = scene.edge[e as usize].0.map(at);
                let apart = (0..3).any(|k| {
                    let low = |p: &[[f32; 3]]| p.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
                    let high =
                        |p: &[[f32; 3]]| p.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
                    low(&f) > high(&e) || low(&e) > high(&f)
                });
                assert!(apart, "trial {trial}: a touching pair was lost");
            }
            // Every clear crossing, found by testing all pairs, is reported.
            for (i, (e, _)) in scene.edge.iter().enumerate() {
                for (j, f) in scene.face.iter().enumerate() {
                    if !e.iter().any(|v| f.contains(v))
                        && clearly_pierces(e.map(at), f.map(at))
                    {
                        let pair = (intersection::RECORD_FACE_EDGE, j as u32, i as u32);
                        assert!(gate.contains(&pair), "trial {trial}: {pair:?}");
                    }
                }
                for (j, f) in scene.collider_face.iter().enumerate() {
                    if clearly_pierces(e.map(at), f.map(still)) {
                        let pair = (intersection::RECORD_COLLISION_MESH, j as u32, i as u32);
                        assert!(gate.contains(&pair), "trial {trial}: {pair:?}");
                    }
                }
                // A rod against any edge, within the two offsets.
                for (j, (o, rod)) in scene.edge.iter().enumerate().take(i) {
                    if !(*rod || scene.edge[i].1) || o.iter().any(|v| e.contains(v)) {
                        continue;
                    }
                    let distance = edge_gap(e.map(at), o.map(at));
                    let pair = (intersection::RECORD_EDGE_EDGE, i as u32, j as u32);
                    if distance < 0.0078 {
                        assert!(gate.contains(&pair), "trial {trial}: {pair:?} at {distance}");
                    }
                    if distance > 0.0082 {
                        assert!(!gate.contains(&pair), "trial {trial}: {pair:?} at {distance}");
                    }
                }
            }
            for (i, e) in scene.collider_edge.iter().enumerate() {
                for (j, f) in scene.face.iter().enumerate() {
                    if clearly_pierces(e.map(still), f.map(at)) {
                        let pair = (intersection::RECORD_COLLISION_EDGE, j as u32, i as u32);
                        assert!(gate.contains(&pair), "trial {trial}: {pair:?}");
                    }
                }
            }
        }
        // A soup in which a kind never occurs would prove nothing about it.
        assert!(seen.iter().all(|&n| n > 50), "{seen:?}");
    }

    /// The distance of two segments in `f64`, by alternating projection from
    /// the four ends and the crossing of the two lines.
    fn edge_gap(a: [[f32; 3]; 2], b: [[f32; 3]; 2]) -> f64 {
        let (u, v, w) = (sub(a[1], a[0]), sub(b[1], b[0]), sub(a[0], b[0]));
        let (uu, uv, vv, uw, vw) = (dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w));
        let unit = |x: f64, d: f64| if d > 0.0 { (x / d).clamp(0.0, 1.0) } else { 0.0 };
        let gap = |s: f64, t: f64| {
            let d: [f64; 3] = std::array::from_fn(|k| w[k] + s * u[k] - t * v[k]);
            dot(d, d).sqrt()
        };
        let det = uu * vv - uv * uv;
        let mut best = f64::INFINITY;
        if det > 1e-14 {
            let (s, t) = ((uv * vw - vv * uw) / det, (uu * vw - uv * uw) / det);
            if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
                best = gap(s, t);
            }
        }
        for s in [0.0, 1.0] {
            best = best.min(gap(s, unit(vw + s * uv, vv)));
        }
        for t in [0.0, 1.0] {
            best = best.min(gap(unit(t * uv - uw, uu), t));
        }
        best
    }

    #[test]
    fn the_gate_skips_a_proximity_walk_only_when_it_can_report_nothing() {
        let mut scene = GateScene {
            vertex: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.01], [0.0, 1.0, 0.01]],
            face: Vec::new(),
            edge: vec![([0, 1], true), ([2, 3], false)],
            collider_vertex: Vec::new(),
            collider_face: Vec::new(),
            collider_edge: Vec::new(),
            offset: 0.01,
        };
        // A rod and an edge that is not one, each way round.
        for _ in 0..2 {
            let [_, gate] = scene.reports();
            assert!(gate.contains(&(intersection::RECORD_EDGE_EDGE, 1, 0)));
            scene.edge.swap(0, 1);
        }
        // Without a rod the pair is the face-edge walk's.
        scene.edge[0].1 = false;
        scene.edge[1].1 = false;
        assert!(scene.reports()[1].is_empty());
    }

    /// Two perpendicular edges, `separation` apart in z, and no faces.
    ///
    /// The only sweep that can bound a step driving these through each other is
    /// the edge-edge one; the four endpoints stay about 1.5 apart throughout, so
    /// the point-point sweep finds nothing and the answer is the edge pass's
    /// alone.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_of_two_edges(separation: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{EdgeParam, EdgeProp, Vec2u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-1.0, 0.0, 0.0),
            position(1.0, 0.0, 0.0),
            position(0.0, -1.0, separation),
            position(0.0, 1.0, separation),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 4][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 4;
        data.mesh.mesh.edge = CVec::from(&[Vec2u::new(0, 1), Vec2u::new(2, 3)][..]);
        let mut edge_prop = EdgeProp::default();
        edge_prop.mass = 1.0;
        edge_prop.fixed = false;
        edge_prop.param_index = 0;
        data.prop.edge = CVec::from(&[edge_prop; 2][..]);
        let mut edge_param = EdgeParam::default();
        edge_param.ghat = 0.01;
        edge_param.offset = 0.0;
        data.param_arrays.edge = CVec::from(&[edge_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1], vec![2], vec![3]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        data
    }

    /// `n` edges along x under `n` along y, each crossing all of the other
    /// layer: `n * n` contacts of `2 * n` edges, with friction. `lone` more
    /// edges touch nothing.
    fn scene_of_crossed_layers(n: u32, lone: u32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{EdgeParam, Vec2u};
        use crate::driver::test_scene::position;

        let mut data = scene_of_two_edges(0.005);
        let at = |k: u32| 0.3 * (k as f32 - 0.5 * (n - 1) as f32);
        let layer = |y: bool| {
            (0..n).flat_map(move |k| {
                [-2.0f32, 2.0].map(|end| {
                    if y { position(at(k), end, 0.005) } else { position(end, at(k), 0.0) }
                })
            })
        };
        let apart = (0..2 * lone).map(|v| position((v % 2) as f32, 0.0, 1.0 + (v / 2) as f32));
        let positions: Vec<_> = layer(false).chain(layer(true)).chain(apart).collect();
        let edge_count = 2 * n + lone;
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        data.prop.vertex = CVec::from(&vec![prop; positions.len()][..]);
        data.surface_vert_count = 2 * edge_count;
        let edges: Vec<_> = (0..edge_count).map(|e| Vec2u::new(2 * e, 2 * e + 1)).collect();
        data.mesh.mesh.edge = CVec::from(&edges[..]);
        let mut edge_prop = crate::data::EdgeProp::default();
        edge_prop.mass = 1.0;
        data.prop.edge = CVec::from(&vec![edge_prop; edges.len()][..]);
        let mut edge_param = EdgeParam::default();
        edge_param.ghat = 0.01;
        edge_param.friction = 0.5;
        data.param_arrays.edge = CVec::from(&[edge_param][..]);
        let rows: Vec<Vec<u32>> = (0..2 * edge_count).map(|v| vec![v]).collect();
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&vec![Vec::<Vec2u>::new(); 2 * edge_count as usize][..]);
        data
    }

    /// Drive the second edge from `separation` to `end_separation` in z.
    fn sweep_two_edges(separation: f32, end_separation: f32) -> f32 {
        let data = scene_of_two_edges(separation);
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.edge.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, 0.0, 0.0),
                crate::driver::test_scene::position(1.0, 0.0, 0.0),
                crate::driver::test_scene::position(0.0, -1.0, end_separation),
                crate::driver::test_scene::position(0.0, 1.0, end_separation),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.edge.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_two_edges_swept_across_each_other() {
        // Half a metre apart in z and commanded a full metre down, so an
        // unfiltered step crosses. The advance parks them at
        // `park_floor(0.01) = 1e-4`, so the answer is just under 0.5.
        //
        // IT ALSO EXERCISES THE `T_vf` SEED: the edge sweep opens its register
        // at the point-face minimum rather than at the ceiling, and here that
        // minimum is the whole step, so a seed wired to the wrong value would
        // show as a step cut to something other than this.
        let toi = sweep_two_edges(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the edge-edge sweep returned {toi}, not the ~0.4999 that stops two \
             edges at their contact offsets"
        );
    }

    #[test]
    fn a_sweep_that_ends_just_inside_the_parking_distance_is_cut() {
        // The query box reaches only a little past the parking distance, 1e-4
        // here against a contact gap of 1e-2, so this is the pair it would
        // lose first: along the z axis, never closer than half that distance.
        let toi = sweep_two_edges(0.5, 5.0e-5);
        assert!(toi > 0.999 && toi < 1.0, "the grazing pair was cut to {toi}");
    }

    #[test]
    fn two_edges_moving_apart_keep_the_whole_step() {
        let toi = sweep_two_edges(0.5, 1.5);
        assert_eq!(toi, 1.0, "two edges moving APART had their step cut to {toi}");
    }

    /// Loose edges scattered in a box, every one moving its own way, with two
    /// materials whose contact gaps differ by `10x`. Returns the end pose too.
    fn scene_of_scattered_edges(
        seed: u32,
        count: usize,
    ) -> (Box<crate::data::DataSet>, Vec<[f32; 3]>) {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{EdgeParam, EdgeProp, Vec2u};
        use crate::driver::intersection::PositionTriple;

        let mut state = seed;
        let mut unit = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let (mut start, mut finish) = (Vec::new(), Vec::new());
        for _ in 0..count {
            let center = [unit(), unit(), unit()];
            let half = [0.2 * unit(), 0.2 * unit(), 0.2 * unit()];
            let moved = [0.2 * unit(), 0.2 * unit(), 0.2 * unit()];
            for sign in [-1.0f32, 1.0] {
                let at: PositionTriple = std::array::from_fn(|k| center[k] + sign * half[k]);
                start.push(at);
                finish.push(std::array::from_fn(|k| at[k] + moved[k]));
            }
        }
        let vertices = 2 * count;
        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions: Vec<_> = start
            .iter()
            .map(|p| crate::driver::test_scene::position(p[0], p[1], p[2]))
            .collect();
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let prop: Vec<VertexProp> = (0..vertices)
            .map(|_| {
                let mut prop = VertexProp::default();
                prop.mass = 1.0;
                prop
            })
            .collect();
        data.prop.vertex = CVec::from(&prop[..]);
        data.param_arrays.vertex =
            CVec::from(&[VertexParam { ghat: 1e-3, offset: 0.0, friction: 0.0 }][..]);
        data.surface_vert_count = vertices as u32;
        let edges: Vec<Vec2u> =
            (0..count as u32).map(|i| Vec2u::new(2 * i, 2 * i + 1)).collect();
        data.mesh.mesh.edge = CVec::from(&edges[..]);
        let edge_prop: Vec<EdgeProp> = (0..count as u32)
            .map(|i| {
                let mut prop = EdgeProp::default();
                prop.mass = 1.0;
                prop.param_index = i % 2;
                prop
            })
            .collect();
        data.prop.edge = CVec::from(&edge_prop[..]);
        let edge_param = [(2e-3, 1e-4), (2e-2, 2e-4)].map(|(ghat, offset)| {
            let mut param = EdgeParam::default();
            param.ghat = ghat;
            param.offset = offset;
            param
        });
        data.param_arrays.edge = CVec::from(&edge_param[..]);
        let rows: Vec<Vec<u32>> = (0..vertices as u32).map(|i| vec![i]).collect();
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(); vertices];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        (data, finish)
    }

    #[test]
    fn the_line_search_takes_the_minimum_over_every_pair() {
        // THE SWEEPS MAY SKIP A PAIR ONLY IF IT CANNOT LOWER THE MINIMUM. The
        // query boxes reach less far than a contact gap, the two materials make
        // the leaves reach differently, the walk hands each pair over from one
        // side only. So the answer is checked against the same advance run over
        // every pair with no tree at all.
        let param = collision_param();
        let mut cut = 0;
        for seed in 1..=100u32 {
            let (data, finish) = scene_of_scattered_edges(seed, 60);
            // Safety: the boxed scene outlives every borrow below.
            unsafe {
                let edges = crate::driver::scene::slice(&data.mesh.mesh.edge);
                let props = crate::driver::scene::slice(&data.prop.edge);
                let params = crate::driver::scene::slice(&data.param_arrays.edge);
                let start_host = crate::driver::state::slice_or_empty(
                    data.vertex.curr.data as *const f32,
                    3 * data.vertex.curr.size as usize,
                );
                let start: Vec<[f32; 3]> =
                    start_host.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
                let mut device = host_device();
                let mut contact = Contact::allocate(&mut device, &data)
                    .expect("a scene with vertices allocates");
                let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
                let mesh = test_mesh.refs();
                let from =
                    crate::driver::state::position_block(&mut device, start_host, "test.many.x0");
                let open = Windows::default();
                contact
                    .rebuild_trees(&mut device, mesh, from.handle(), open)
                    .expect("the trees build");
                // The same motion, a longer one, one that ends early, and the
                // way back.
                for scale in [1.0f32, 1.7, 0.4, -1.0] {
                    let end: Vec<[f32; 3]> = start
                        .iter()
                        .zip(&finish)
                        .map(|(a, b)| std::array::from_fn(|k| a[k] + scale * (b[k] - a[k])))
                        .collect();
                    let end_host: Vec<f32> = end.iter().flatten().copied().collect();
                    let to =
                        crate::driver::state::position_block(&mut device, &end_host, "test.many.x1");
                    let (x0, x1) = (from.handle(), to.handle());
                    contact
                        .refresh_leaves(&mut device, mesh, x0, x1, param.line_search_max_t, open)
                        .expect("the leaves refresh");
                    let swept = contact
                        .line_search(&mut device, &data, mesh, &param, x0, x1, open)
                        .expect("the line search runs");
                    let frame = ccd::SweepFrame { x0: &start, x1: &end, param: &param };
                    let mut every = Filter::new(param.line_search_max_t);
                    for a in 0..start.len() as u32 {
                        for b in 0..a {
                            ccd::point_point(&frame, &mut every, a, b, 0.0, 1e-3);
                        }
                    }
                    for a in 0..edges.len() {
                        for b in a + 1..edges.len() {
                            let (pa, pb) = (
                                params[props[a].param_index as usize],
                                params[props[b].param_index as usize],
                            );
                            ccd::edge_edge(
                                &frame,
                                &mut every,
                                [edges[a][0], edges[a][1]],
                                [edges[b][0], edges[b][1]],
                                (a as u32, b as u32),
                                pa.offset + pb.offset,
                                0.5 * (pa.ghat + pb.ghat),
                            );
                        }
                    }
                    assert_eq!(
                        swept.overlapping_start().is_some(),
                        every.overlapping_start().is_some(),
                        "seed {seed}, motion {scale}: they disagree on an overlapping start"
                    );
                    assert_eq!(
                        swept.time_of_impact(),
                        every.time_of_impact(),
                        "seed {seed}, motion {scale}: the sweep missed the earliest pair"
                    );
                    cut += u32::from(every.time_of_impact() < param.line_search_max_t);
                }
            }
        }
        assert!(cut >= 100, "only {cut} of 400 motions met a pair, so little was tested");
    }

    /// One free vertex `height` above a dynamic triangle, and no edges.
    ///
    /// The triangle's own vertices sit at least 1.1 away from the free one, so
    /// the point-POINT sweep finds nothing and the answer is the point-FACE
    /// pass's alone.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_over_a_dynamic_face(height: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{Vec2u, Vec3u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-1.0, 0.0, -1.0),
            position(1.0, 0.0, -1.0),
            position(0.0, 0.0, 1.0),
            position(0.0, height, 0.0),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 4][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 4;
        data.mesh.mesh.face = CVec::from(&[Vec3u::new(0, 1, 2)][..]);
        let mut face_prop = FaceProp::default();
        face_prop.mass = 1.0;
        face_prop.fixed = false;
        face_prop.param_index = 0;
        data.prop.face = CVec::from(&[face_prop][..]);
        let mut face_param = FaceParam::default();
        face_param.ghat = 0.01;
        face_param.offset = 0.0;
        data.param_arrays.face = CVec::from(&[face_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1], vec![2], vec![3]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        data
    }

    /// Drive the free vertex from `height` to `end_height` over the triangle.
    fn sweep_over_a_dynamic_face(height: f32, end_height: f32) -> f32 {
        sweep_scene_over_a_dynamic_face(scene_over_a_dynamic_face(height), end_height)
    }

    /// The same sweep over a scene the caller has already built, so a test can
    /// install Allow Existing Intersections' links on it first.
    fn sweep_scene_over_a_dynamic_face(
        data: Box<crate::data::DataSet>,
        end_height: f32,
    ) -> f32 {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.face.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, 0.0, -1.0),
                crate::driver::test_scene::position(1.0, 0.0, -1.0),
                crate::driver::test_scene::position(0.0, 0.0, 1.0),
                crate::driver::test_scene::position(0.0, end_height, 0.0),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.face.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_a_vertex_at_the_dynamic_face_it_is_driven_through() {
        // THE POINT-FACE SWEEP, which is the one the Morton remap is applied
        // at: it walks the FACE tree while remapping the thread through the
        // VERTEX tree, so the record carries two node arrays and a remap taken
        // from the wrong one would query the wrong primitive.
        let toi = sweep_over_a_dynamic_face(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the point-face sweep returned {toi}, not the ~0.4999 that stops the \
             vertex at the triangle it is driven through"
        );
    }

    #[test]
    fn a_vertex_moving_away_from_a_dynamic_face_keeps_the_whole_step() {
        let toi = sweep_over_a_dynamic_face(0.5, 1.5);
        assert_eq!(toi, 1.0, "a vertex moving AWAY had its step cut to {toi}");
    }

    #[test]
    fn a_vertex_linked_at_start_to_the_face_is_not_stopped_by_it() {
        // Allow Existing Intersections: the vertex is linked to ONE vertex of
        // the face, which is enough, so the pair is a neighbor and the sweep
        // does not filter the step against it. The unlinked twin above stops
        // at ~0.5, which is what makes this a result rather than a no-op.
        let mut data = scene_over_a_dynamic_face(0.5);
        data.start_link = crate::cvecvec::CVecVec::from(
            &crate::builder::start_link_table(&[0, 3], 4, 0)[..],
        );
        let toi = sweep_scene_over_a_dynamic_face(data, -0.5);
        assert_eq!(
            toi, 1.0,
            "a vertex linked at start to the face it crosses had its step cut to {toi}"
        );
    }

    #[test]
    fn a_link_elsewhere_does_not_free_the_vertex() {
        // The negative control: a table is present, but it links two vertices
        // of the face to each other and nothing to the swept vertex.
        let mut data = scene_over_a_dynamic_face(0.5);
        data.start_link = crate::cvecvec::CVecVec::from(
            &crate::builder::start_link_table(&[0, 1], 4, 0)[..],
        );
        let toi = sweep_scene_over_a_dynamic_face(data, -0.5);
        assert!(toi > 0.49 && toi < 0.5, "the sweep returned {toi}");
    }

    /// One dynamic edge `height` above a collider edge crossing it, and no faces.
    ///
    /// The collider carries an EDGE and no face, so `build_collider` builds
    /// only its edge tree and the two point-face collision sweeps must be
    /// skipped rather than dispatched over a tree that does not exist.
    ///
    /// THE EDGE IS BUILT THE WAY THE BUILD MAKES A SHELL OR SOLID EDGE: no mass
    /// of its own, and its inertia on its two vertices. `EdgeProp::mass` is a
    /// rod's, so a fixture that set it would exercise the sweep on the one kind
    /// of edge for which the field and the vertices agree, and pass whether or
    /// not the sweep can see any other edge.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_over_a_collider_edge(height: f32) -> Box<crate::data::DataSet> {
        scene_over_a_collider_edge_of(height, 0.0, 1.0)
    }

    /// The same scene with the edge's own mass and its vertices' mass chosen.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_over_a_collider_edge_of(
        height: f32,
        edge_mass: f32,
        vertex_mass: f32,
    ) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{EdgeParam, EdgeProp, Vec2u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![position(-1.0, height, 0.0), position(1.0, height, 0.0)];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = vertex_mass;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 2][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data.surface_vert_count = 2;
        data.mesh.mesh.edge = CVec::from(&[Vec2u::new(0, 1)][..]);
        let mut edge_prop = EdgeProp::default();
        edge_prop.mass = edge_mass;
        edge_prop.fixed = false;
        edge_prop.param_index = 0;
        data.prop.edge = CVec::from(&[edge_prop][..]);
        let mut edge_param = EdgeParam::default();
        edge_param.ghat = 0.01;
        edge_param.offset = 0.0;
        data.param_arrays.edge = CVec::from(&[edge_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);

        // The collider: one edge along z through the origin, crossing under the
        // dynamic edge.
        let collider = vec![position(0.0, 0.0, -1.0), position(0.0, 0.0, 1.0)];
        data.constraint.mesh.vertex = CVec::from(&collider[..]);
        data.constraint.mesh.prop.vertex = CVec::from(&[VertexProp::default(); 2][..]);
        data.constraint.mesh.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data.constraint.mesh.edge = CVec::from(&[Vec2u::new(0, 1)][..]);
        data.constraint.mesh.prop.edge = CVec::from(&[EdgeProp::default()][..]);
        data.constraint.mesh.param_arrays.edge = CVec::from(&[edge_param][..]);
        data
    }

    /// Drive the dynamic edge from `height` to `end_height`.
    fn sweep_over_a_collider_edge(height: f32, end_height: f32) -> f32 {
        sweep_scene_over_a_collider_edge(scene_over_a_collider_edge(height), end_height)
    }

    /// Drive the dynamic edge of `data` to `end_height`.
    fn sweep_scene_over_a_collider_edge(
        data: Box<crate::data::DataSet>,
        end_height: f32,
    ) -> f32 {
        sweep_and_clamp_over_a_collider_edge(data, end_height).0
    }

    /// The same sweep, with the slot that holds the step read back after it.
    fn sweep_and_clamp_over_a_collider_edge(
        data: Box<crate::data::DataSet>,
        end_height: f32,
    ) -> (f32, Option<Clamp>) {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block = crate::driver::state::position_block(
                &mut device, start_host, "test.collider_edge.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, end_height, 0.0),
                crate::driver::test_scene::position(1.0, end_height, 0.0),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block = crate::driver::state::position_block(
                &mut device, &finish_host, "test.collider_edge.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device, mesh_refs, x0, x1,
                    param.line_search_max_t, Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            let clamp = contact
                .clamp(&mut device, param.line_search_max_t)
                .expect("the two per-slot arrays download");
            // The record behind the slot names the pair, and only a held step
            // has one.
            let limit = contact
                .limit(&mut device, param.line_search_max_t)
                .expect("the slot's record reads back");
            assert_eq!(limit.map(|(toi, _)| toi), clamp.map(|clamp| clamp.toi));
            if let Some((_, limit)) = limit {
                assert_eq!(limit.kind, ccd::LimitKind::EdgeColliderEdge);
                assert_eq!(limit.elements, (0, 0));
            }
            (filter.time_of_impact(), clamp)
        }
    }

    #[test]
    fn a_held_step_names_the_slot_that_holds_it() {
        // THE REPORT A STALLED RUN PRINTS, read off the same arrays the line
        // search folded. The scene has one dynamic edge and nothing else, and
        // the collider is an edge with no face, so the vertex sweeps find
        // nothing and the edge sweep alone cuts the step: the slot named has to
        // be that edge, and a report naming a vertex would be reading the seed.
        let data = scene_over_a_collider_edge(0.5);
        let (toi, clamp) = sweep_and_clamp_over_a_collider_edge(data, -0.5);
        let clamp = clamp.expect("a step cut to about half names what cut it");
        assert_eq!(clamp.element, ClampElement::Edge(0));
        assert_eq!(clamp.toi, toi, "the slot's time is the one the fold returned");
        assert_eq!(clamp.held, 0, "a step cut to a half is nowhere near a stall");

        // A step nothing cut names nothing.
        let data = scene_over_a_collider_edge(0.5);
        let (toi, clamp) = sweep_and_clamp_over_a_collider_edge(data, 1.5);
        assert_eq!(toi, 1.0);
        assert_eq!(clamp, None);
    }

    #[test]
    fn the_line_search_stops_a_dynamic_edge_at_the_collider_edge_it_crosses() {
        // THE COLLIDER EDGE-EDGE SWEEP, which is also seeded from `T_vf` rather
        // than from the ceiling: the point-face pass finds nothing here, so the
        // seed is the whole step and a seed wired to the wrong value would show
        // as a step cut to something other than this.
        let toi = sweep_over_a_collider_edge(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the collider edge sweep returned {toi}, not the ~0.4999 that stops \
             the dynamic edge at the collider edge it crosses"
        );
    }

    #[test]
    fn a_dynamic_edge_moving_away_from_a_collider_edge_keeps_the_whole_step() {
        let toi = sweep_over_a_collider_edge(0.5, 1.5);
        assert_eq!(toi, 1.0, "a dynamic edge moving AWAY had its step cut to {toi}");
    }

    #[test]
    fn the_collider_edge_sweep_reads_an_edges_mass_off_its_vertices() {
        // THREE KINDS OF EDGE, AND THE SWEEP OWES TWO OF THEM A STOP. A shell
        // or solid edge has no mass of its own and massive vertices, a rod
        // edge has both, and a static solid has neither. Only the last cannot
        // yield, so only the last keeps its whole step.
        //
        // The first is guarantee-class: it is every edge of every cloth and
        // every solid, and a sweep that skipped it would let one cross a
        // collider's boundary edge, where no collider face and no collider
        // vertex stands in the way for another pass to catch.
        for (kind, edge_mass, vertex_mass, stops) in [
            ("a shell or solid edge", 0.0, 1.0, true),
            ("a rod edge", 1.0, 1.0, true),
            ("a static solid's edge", 0.0, 0.0, false),
        ] {
            let data = scene_over_a_collider_edge_of(0.5, edge_mass, vertex_mass);
            let toi = sweep_scene_over_a_collider_edge(data, -0.5);
            if stops {
                assert!(
                    toi > 0.49 && toi < 0.5,
                    "{kind} swept through a collider edge with its step cut to \
                     {toi}, not the ~0.4999 that stops it there"
                );
            } else {
                assert_eq!(toi, 1.0, "{kind} cannot yield and had its step cut to {toi}");
            }
        }
    }

    /// A dynamic triangle `height` above a single collider VERTEX.
    ///
    /// The collider carries one vertex and neither a face nor an edge, so the
    /// only collision sweep with anything to do is the collider-to-mesh one,
    /// which dispatches over COLLIDER vertices and walks the DYNAMIC face tree.
    /// It is also the one pass whose query box is UNSWEPT, the collider having
    /// one pose.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_under_a_collider_vertex(height: f32) -> Box<crate::data::DataSet> {
        scene_under_a_collider_vertex_of(height, 1.0, 1.0)
    }

    /// The same scene with the face's own mass and its vertices' mass chosen.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_under_a_collider_vertex_of(
        height: f32,
        face_mass: f32,
        vertex_mass: f32,
    ) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{Vec2u, Vec3u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-1.0, height, -1.0),
            position(1.0, height, -1.0),
            position(0.0, height, 1.0),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = vertex_mass;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 3][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data.surface_vert_count = 3;
        data.mesh.mesh.face = CVec::from(&[Vec3u::new(0, 1, 2)][..]);
        let mut face_prop = FaceProp::default();
        face_prop.mass = face_mass;
        face_prop.fixed = false;
        face_prop.param_index = 0;
        data.prop.face = CVec::from(&[face_prop][..]);
        let mut face_param = FaceParam::default();
        face_param.ghat = 0.01;
        face_param.offset = 0.0;
        data.param_arrays.face = CVec::from(&[face_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1], vec![2]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);

        data.constraint.mesh.vertex = CVec::from(&[position(0.0, 0.0, 0.0)][..]);
        data.constraint.mesh.prop.vertex = CVec::from(&[VertexProp::default()][..]);
        data.constraint.mesh.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data
    }

    /// Drive the dynamic triangle from `height` to `end_height`.
    fn sweep_onto_a_collider_vertex(height: f32, end_height: f32) -> f32 {
        sweep_scene_onto_a_collider_vertex(scene_under_a_collider_vertex(height), end_height)
    }

    /// Drive the dynamic triangle of `data` to `end_height`.
    fn sweep_scene_onto_a_collider_vertex(
        data: Box<crate::data::DataSet>,
        end_height: f32,
    ) -> f32 {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block = crate::driver::state::position_block(
                &mut device, start_host, "test.c2m.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, end_height, -1.0),
                crate::driver::test_scene::position(1.0, end_height, -1.0),
                crate::driver::test_scene::position(0.0, end_height, 1.0),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block = crate::driver::state::position_block(
                &mut device, &finish_host, "test.c2m.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device, mesh_refs, x0, x1,
                    param.line_search_max_t, Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_a_dynamic_face_at_the_collider_vertex_it_is_driven_onto() {
        // THE COLLIDER-TO-MESH SWEEP, and it is the one whose OUTPUT SLOT is in
        // a foreign index space: it writes at the COLLIDER vertex index into
        // the same array the three dynamic vertex sweeps write, which is why
        // that array is as wide as the wider of the two spaces.
        let toi = sweep_onto_a_collider_vertex(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the collider-to-mesh sweep returned {toi}, not the ~0.4999 that \
             stops the triangle at the collider vertex it is driven onto"
        );
    }

    #[test]
    fn a_dynamic_face_moving_away_from_a_collider_vertex_keeps_the_whole_step() {
        let toi = sweep_onto_a_collider_vertex(0.5, 1.5);
        assert_eq!(toi, 1.0, "a triangle moving AWAY had its step cut to {toi}");
    }

    #[test]
    fn the_collider_vertex_sweep_reads_a_faces_mass_off_its_vertices() {
        // THREE KINDS OF FACE, AND THE SWEEP OWES TWO OF THEM A STOP. A shell
        // face, or a solid's surface face, carries density times area and has
        // massive vertices; a PDRD rigid body's face carries ZERO, because the
        // build hands a body's volumetric mass to its vertices and zeroes the
        // per-face figure so the face aggregation does not count it twice; and
        // a static solid has no mass anywhere. Only the last cannot yield.
        //
        // The second is guarantee-class: a sweep that skipped it would leave
        // nothing between a collider's vertex and the face of a rigid body
        // landing on it.
        for (kind, face_mass, vertex_mass, stops) in [
            ("a shell or solid face", 1.0, 1.0, true),
            ("a rigid body's face", 0.0, 1.0, true),
            ("a static solid's face", 0.0, 0.0, false),
        ] {
            let data = scene_under_a_collider_vertex_of(0.5, face_mass, vertex_mass);
            let toi = sweep_scene_onto_a_collider_vertex(data, -0.5);
            if stops {
                assert!(
                    toi > 0.49 && toi < 0.5,
                    "{kind} swept through a collider vertex with its step cut to \
                     {toi}, not the ~0.4999 that stops it there"
                );
            } else {
                assert_eq!(toi, 1.0, "{kind} cannot yield and had its step cut to {toi}");
            }
        }
    }

    /// A `ParamSet` with only the fields the collision-mesh pass reads set.
    ///
    /// Safety: as the fixture above.
    fn collision_param() -> ParamSet {
        let mut out: ParamSet = unsafe { std::mem::zeroed() };
        out.line_search_max_t = 1.0;
        out.friction_eps = 1e-5;
        out
    }

    fn assemble_against_collider(height: f32) -> (Vec<f32>, [f32; 9], u64) {
        assemble_scene_against_collider(scene_over_a_collider(height))
    }

    /// The same assembly over a scene the caller has already built.
    fn assemble_scene_against_collider(
        data: Box<crate::data::DataSet>,
    ) -> (Vec<f32>, [f32; 9], u64) {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            // ONE DEVICE FOR BOTH CALLS. The contact state's buffers are
            // handles into the arena that allocated them, and a handle means
            // nothing to a second backend instance: a throwaway device here and
            // another below would dispatch against an arena that was never
            // opened.
            let mut device = host_device();
            // The matrix owns its pattern handles, so the fixture stages the
            // scene's pattern once and hands the same image to both matrices.
            let pattern = super::super::fixedcsr::borrow_pattern(
                &data.fixed_index_table,
                &data.transpose_table,
            )
            .expect("the fixture's pattern is valid");
            let pattern_dev = super::super::state::PatternDevice::of(&mut device, &pattern);
            let mut reference =
                FixedCsr::from_dataset(&mut device, pattern_dev.refs(), &data).expect("the fixture builds a pattern");
            let mut fixed = FixedCsr::from_dataset(&mut device, pattern_dev.refs(), &data).expect("the fixture builds a pattern");
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let mut force = readback::<f32>(&mut device, 3, "test.force")
                .expect("the test allocation succeeds");
            // The positions are device-resident, so a test needs an
            // allocation for the handle to name.
            let positions_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let positions_block = crate::driver::state::position_block(
                &mut device,
                positions_host,
                "test.positions",
            );
            let positions = positions_block.handle();
            // The topology as handles, seeded the same way the state seeds it.
            let test_mesh = { crate::driver::state::test_mesh_of(&mut device, &data) };
            let mesh_refs = test_mesh.refs();
            let statistics =
                crate::driver::contact::StatisticsRefs::absent(&mut device).unwrap();
            let mut residual = readback::<f32>(&mut device, 3, "test.residual")
                .expect("the test allocation succeeds");
            // The vertex tree orders the point queries, so it is built first, as
            // every step does.
            contact
                .rebuild_trees(&mut device, mesh_refs, positions, Windows::default())
                .expect("the trees build");
            contact.refresh_contact_queries(
                &mut device, mesh_refs, positions, positions, false, Windows::default(),
            ).expect("the query boxes are prepared");
            let mut friction_memory =
                crate::driver::friction_memory::FrictionMemory::allocate(&mut device, 0, 1).unwrap();
            // Safety: the residual holds three floats per vertex of the scene.
            let memory = { friction_memory.open(&mut device, residual.handle(), true) }.unwrap();
            contact
                .assemble_collision_mesh_prepared(
                    &mut device,
                    mesh_refs,
                    &param,
                    positions,
                    positions,
                    &mut reference,
                    &mut fixed,
                    force.handle(),
                    statistics,
                    memory,
                )
                .expect("the assembly runs");
            // The self-contact assembly follows in every Newton iteration, and
            // what the mesh passes counted must survive it. The fixture has no
            // self-contact, so it adds nothing to the count.
            let mut grain = readback::<f32>(&mut device, 9, "test.grain")
                .expect("the test allocation succeeds");
            contact
                .assemble_prepared(
                    &mut device,
                    mesh_refs,
                    &param,
                    positions,
                    positions,
                    &mut reference,
                    &mut fixed,
                    force.handle(),
                    grain.handle(),
                    grain.handle(),
                    grain.handle(),
                    grain.handle(),
                    statistics,
                    memory,
                    grain.handle(),
                )
                .expect("the self-contact assembly runs");
            {
                force.download(&mut device).expect("the force mirror refreshes");
                // The matrix is device-resident too, and the assembly dispatch
                // above invalidated its mirror.
                fixed.download(&mut device).expect("the matrix reads back");
                (force.host().to_vec(), fixed.read(0, 0), contact.contacts())
            }
        }
    }

    /// The force, the grains' torque, stiffness and normal, and the friction's
    /// diagonal; the dynamic rows; the fixed diagonal; the contacts.
    type Assembled = (Vec<f32>, Vec<(Vec<u32>, Vec<f32>)>, Vec<[f32; 9]>, u64);

    /// The self-contact assembly of `data`: the force, the dynamic rows, the
    /// fixed diagonal and the contact count, under the given staging limits.
    fn assemble_self_contact(
        data: Box<crate::data::DataSet>,
        limits: super::super::dyncsr::StagingLimits,
        record_capacity: usize,
    ) -> Assembled {
        assemble_with_slab(data, limits, record_capacity, 0)
    }

    /// [`assemble_self_contact`] with a slab that holds `slab` blocks already.
    fn assemble_with_slab(
        data: Box<crate::data::DataSet>,
        limits: super::super::dyncsr::StagingLimits,
        record_capacity: usize,
        slab: usize,
    ) -> Assembled {
        let mut param = collision_param();
        param.dt = 0.01;
        let vertices = data.vertex.curr.size as usize;
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let pattern = super::super::fixedcsr::borrow_pattern(
                &data.fixed_index_table,
                &data.transpose_table,
            )
            .unwrap();
            let pattern_dev = super::super::state::PatternDevice::of(&mut device, &pattern);
            let mut reference =
                FixedCsr::from_dataset(&mut device, pattern_dev.refs(), &data).unwrap();
            let mut fixed =
                FixedCsr::from_dataset(&mut device, pattern_dev.refs(), &data).unwrap();
            let mut contact = Contact::allocate(&mut device, &data).unwrap();
            contact.matrix.staging_limits = limits;
            contact.matrix.reserve_device_staging(&mut device, slab).unwrap();
            let mut force =
                readback::<f32>(&mut device, 3 * vertices, "test.force").unwrap();
            let mut residual =
                readback::<f32>(&mut device, 3 * vertices, "test.residual").unwrap();
            // Every grain spins; the grain sums are torque, stiffness, normal.
            let spin = crate::driver::state::position_block(
                &mut device, &vec![30.0; 3 * vertices], "test.spin",
            );
            let mut grain = [3, 1, 3].map(|floats| {
                readback::<f32>(&mut device, floats * vertices, "test.grain").unwrap()
            });
            let mut own = readback::<f32>(&mut device, 9 * vertices, "test.diagonal").unwrap();
            let host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * vertices,
            );
            let block =
                crate::driver::state::position_block(&mut device, host, "test.positions");
            let positions = block.handle();
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let statistics =
                crate::driver::contact::StatisticsRefs::absent(&mut device).unwrap();
            contact
                .rebuild_trees(&mut device, mesh_refs, positions, Windows::default())
                .unwrap();
            contact
                .refresh_contact_queries(
                    &mut device, mesh_refs, positions, positions, false,
                    Windows::default(),
                )
                .unwrap();
            let mut friction_memory =
                crate::driver::friction_memory::FrictionMemory::allocate(
                    &mut device,
                    record_capacity,
                    vertices,
                )
                .unwrap();
            let memory = friction_memory.open(&mut device, residual.handle(), true).unwrap();
            contact
                .assemble_prepared(
                    &mut device, mesh_refs, &param, positions, positions,
                    &mut reference, &mut fixed, force.handle(),
                    spin.handle(), grain[0].handle(), grain[1].handle(), grain[2].handle(),
                    statistics, memory, own.handle(),
                )
                .unwrap();
            assert!(contact.matrix.slab_blocks() <= limits.blocks, "the slab grew past its bound");
            force.download(&mut device).unwrap();
            fixed.download(&mut device).unwrap();
            let rows = (0..vertices)
                .map(|row| contact.matrix.read_row(&mut device, &contact.flat, row).unwrap())
                .collect();
            let diagonal =
                (0..vertices as u32).map(|row| fixed.read(row, row)).collect();
            own.download(&mut device).unwrap();
            let mut sums = force.host().to_vec();
            for sum in &mut grain {
                sum.download(&mut device).unwrap();
                sums.extend_from_slice(sum.host());
            }
            sums.extend_from_slice(own.host());
            (sums, rows, diagonal, contact.contacts())
        }
    }

    /// A walk that finds more pairs than its list holds gives no counts and a
    /// list that holds them, so the walks run again; the next ones that fit do.
    #[test]
    fn a_pair_list_too_short_for_its_walk_grows_and_is_walked_again() {
        let mut device = host_device();
        let mut lists = PairLists::default();
        let counts = [0u32, 0, 7, 2];
        for (round, answer) in [None, Some([0, 0, 7, 2])].into_iter().enumerate() {
            lists.start(&mut device).unwrap();
            assert_eq!(lists.claim.len(), 4);
            for kind in Kind::ORDER {
                let (_, _, capacity) = lists.open(&mut device, kind, 2).unwrap();
                let short = round == 0 || kind != Kind::PointPoint;
                assert_eq!(capacity >= 7, !short, "{kind:?} in round {round}");
            }
            let bytes = counts.map(u32::to_ne_bytes).concat();
            device.write(lists.claim.handle(), 0, &bytes).unwrap();
            assert_eq!(lists.settle(&mut device, PairLists::MOST).unwrap(), answer);
        }
        // The next step's few more pairs fit in what the growth left spare.
        lists.start(&mut device).unwrap();
        let (_, _, capacity) = lists.open(&mut device, Kind::PointPoint, 2).unwrap();
        assert!(capacity > 7, "{capacity}");
        // Counts of a former assembly do not survive into the next.
        lists.start(&mut device).unwrap();
        assert_eq!(lists.settle(&mut device, PairLists::MOST).unwrap(), Some([0; 4]));
        // A step past one allocation stops as out of memory, before it grows.
        let held = lists.pair[Kind::PointPoint as usize].len();
        device.write(lists.claim.handle(), 0, &counts.map(u32::to_ne_bytes).concat()).unwrap();
        let fault = lists.settle(&mut device, 6).unwrap_err();
        assert!(format!("{fault:?}").contains("7 contact pairs"), "{fault:?}");
        assert_eq!(lists.pair[Kind::PointPoint as usize].len(), held);
    }

    /// A pass split over several dispatches assembles what one dispatch does.
    /// Each fixture holds two contacts of one kind, and twenty blocks cannot
    /// take the reserve of both.
    #[test]
    fn a_split_contact_pass_assembles_the_same_system() {
        use super::super::dyncsr::StagingLimits;
        let split = StagingLimits { blocks: 20, batch: 1 };
        for scene in [scene_of_two_edges_across_one as fn(f32) -> _, scene_of_two_over_a_face] {
            let whole = assemble_self_contact(scene(0.005), StagingLimits::default(), 0);
            assert_eq!(whole.3, 2, "both contacts of the fixture");
            assert_eq!(split.pairs(0, 0, 2, BLOCKS_PER_PAIR), 1, "the limits split two pairs");
            assert!(whole.1.iter().any(|row| !row.0.is_empty()), "with dynamic blocks");
            assert_eq!(whole, assemble_self_contact(scene(0.005), split, 0));
        }
    }

    /// [`scene_of_two_edges`] with a third edge beside the second, so two pairs
    /// of edges are in reach.
    fn scene_of_two_edges_across_one(separation: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::data::Vec2u;
        use crate::driver::test_scene::position;

        let mut data = scene_of_two_edges(separation);
        with_two_more_vertices(
            &mut data,
            [position(0.5, -1.0, separation), position(0.5, 1.0, separation)],
        );
        data.mesh.mesh.edge =
            CVec::from(&[Vec2u::new(0, 1), Vec2u::new(2, 3), Vec2u::new(4, 5)][..]);
        let edge_prop = data.prop.edge.as_slice()[0];
        data.prop.edge = CVec::from(&[edge_prop; 3][..]);
        data
    }

    /// [`scene_over_a_dynamic_face`] with two more free vertices, one in reach
    /// of the face and one far from everything.
    fn scene_of_two_over_a_face(height: f32) -> Box<crate::data::DataSet> {
        use crate::driver::test_scene::position;

        let mut data = scene_over_a_dynamic_face(height);
        with_two_more_vertices(
            &mut data,
            [position(0.2, height, -0.2), position(0.0, 5.0, 0.0)],
        );
        data
    }

    /// Append `more` to a four-vertex fixture, with the properties of its first
    /// vertex and a diagonal-only fixed pattern.
    fn with_two_more_vertices(data: &mut crate::data::DataSet, more: [crate::data::Vec3f; 2]) {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::Vec2u;

        let mut positions = data.vertex.curr.as_slice().to_vec();
        positions.extend(more);
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let prop = data.prop.vertex.as_slice()[0];
        data.prop.vertex = CVec::from(&[prop; 6][..]);
        data.surface_vert_count = 6;
        let rows: Vec<Vec<u32>> = (0..6).map(|row| vec![row]).collect();
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(); 6];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
    }

    /// The step's friction reserves ten blocks for every slot of its record,
    /// and is split as the contact passes are where that does not fit.
    #[test]
    fn a_split_friction_pass_assembles_the_same_system() {
        use super::super::dyncsr::StagingLimits;
        let scene = |friction: f32| {
            let mut data = scene_of_two_edges(0.005);
            let mut edge = crate::data::EdgeParam::default();
            edge.ghat = 0.01;
            edge.friction = friction;
            data.param_arrays.edge = crate::cvec::CVec::from(&[edge][..]);
            data
        };
        let whole = assemble_self_contact(scene(0.5), StagingLimits::default(), 8);
        let slick = assemble_self_contact(scene(0.0), StagingLimits::default(), 8);
        assert_ne!(whole.1, slick.1, "the friction has dynamic blocks");
        let split = StagingLimits { blocks: 64, batch: 1 };
        assert_eq!(whole, assemble_self_contact(scene(0.5), split, 8));
    }

    /// 48 spinning grains, each within reach of every other: 1128 pairs of one
    /// block.
    fn scene_of_a_grain_heap() -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::Vec2u;
        use crate::driver::test_scene::position;

        let mut data = scene_of_two_grains(0.005);
        let at = |k: u32| 0.002 * k as f32;
        let positions: Vec<_> =
            (0..48).map(|k| position(at(k % 4), at(k / 4 % 4), at(k / 16))).collect();
        let count = positions.len();
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        data.prop.vertex = CVec::from(&vec![prop; count][..]);
        data.param_arrays.vertex =
            CVec::from(&[VertexParam { ghat: 0.01, offset: 0.0005, friction: 0.5 }][..]);
        data.surface_vert_count = count as u32;
        data.grain_inv_inertia = CVec::from(&vec![1.0f32; count][..]);
        let rows: Vec<Vec<u32>> = (0..count as u32).map(|v| vec![v]).collect();
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&vec![Vec::<Vec2u>::new(); count][..]);
        data
    }

    /// The same for the point-point pass, whose grain sums are its own.
    #[test]
    fn a_crowded_grain_pass_assembles_every_block() {
        use super::super::dyncsr::StagingLimits;
        let assemble = |slab| {
            assemble_with_slab(scene_of_a_grain_heap(), StagingLimits::default(), 0, slab)
        };
        let crowded = assemble(0);
        assert_eq!(crowded.3, 1128);
        assert!(crowded.0[3 * 48..6 * 48].iter().any(|&torque| torque != 0.0));
        assert_eq!(crowded, assemble(4096));
    }

    /// Contacts so dense that a pass lists more pairs than it has queries: 8 by 8
    /// crossed edges are 64 pairs of six blocks for 16 queries, 24 a query. The
    /// list starts at 16 and the walk runs again.
    #[test]
    fn a_crowded_pass_assembles_every_block() {
        use super::super::dyncsr::StagingLimits;
        let assemble = |lone, limits, record, slab| {
            assemble_with_slab(scene_of_crossed_layers(8, lone), limits, record, slab)
        };
        // A slab grown for this step, against one that held enough before.
        let crowded = assemble(0, StagingLimits::default(), 128, 0);
        assert_eq!(crowded.3, 64);
        assert_eq!(crowded, assemble(0, StagingLimits::default(), 128, 4096));
        // Split batches. The friction, which has blocks of its own, stays out:
        // they would not fit the bound.
        let split = StagingLimits { blocks: 700, batch: 8 };
        assert_eq!(assemble(40, split, 0, 0), assemble(40, StagingLimits::default(), 0, 4096));
    }

    /// Drive the collider fixture's one vertex from `from` to `to` and run the
    /// CCD line search over it.
    ///
    /// THE POINT OF THE FIXTURE IS WHAT IT DOES NOT HAVE. It carries one
    /// dynamic vertex, NO faces and NO edges, so `rebuild_trees` builds only
    /// the vertex tree and the point-face, collider-to-mesh and both edge
    /// sweeps must be skipped rather than dispatched over a tree that was never
    /// allocated. An unallocated buffer is `Handle::NONE`, whose arena is
    /// `u32::MAX`, and a generated entry asserts every handle's arena BEFORE the
    /// body runs, so a missing guard here is a trapped dispatch rather than a
    /// wrong number. This is also the shape of a faceless SAND cloud.
    fn sweep_against_collider(from: f32, to: f32) -> (f32, bool) {
        sweep_against_collider_windowed(from, to, None)
    }

    /// As [`sweep_against_collider`], with an optional per-vertex collision
    /// window.
    ///
    /// NO EXAMPLE SCENE AUTHORS A WINDOW, so the 23-scene sweep exercises only
    /// the unmasked path and the mask is a driver-side flag the six bodies read.
    /// What is untested without this is the `has_active` branch itself: the
    /// `active[element] == 0` test, the flag's pairing with a REAL zero-length
    /// allocation when there is no mask, and the fact that the index it reads is
    /// the query's own.
    fn sweep_against_collider_windowed(
        from: f32,
        to: f32,
        window: Option<&[u32]>,
    ) -> (f32, bool) {
        sweep_scene_against_collider(scene_over_a_collider(from), to, window)
    }

    /// The same sweep over a scene the caller has already built, so a test can
    /// install Allow Existing Intersections' links on it first.
    fn sweep_scene_against_collider(
        data: Box<crate::data::DataSet>,
        to: f32,
        window: Option<&[u32]>,
    ) -> (f32, bool) {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.x0");
            // THE END POSE AS POSITION COMPONENTS, which is what a device block
            // of positions holds.
            let finish = crate::driver::test_scene::position(0.0, to, 0.0);
            let finish_host: [f32; 3] = [finish[0], finish[1], finish[2]];
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            let mut mask = StagedBuffer::<u32>::default();
            let windows = match window {
                Some(bits) => {
                    mask.size(&mut device, bits.len(), AllocLabel("test.window"))
                        .expect("the mask allocation succeeds");
                    mask.at().copy_from_slice(bits);
                    mask.upload(&mut device).expect("the mask uploads");
                    Windows {
                        vertex: Some(mask.handle()),
                        edge: None,
                        face: None,
                    }
                }
                None => Windows::default(),
            };
            contact
                .rebuild_trees(&mut device, mesh_refs, x0, windows)
                .expect("the trees build");
            // THE LEAVES ARE REFRESHED AGAINST THIS SWEEP, exactly as `advance`
            // refreshes them before the line search: a leaf box bounding only
            // the start pose would prune the very pair the sweep is for.
            contact
                .refresh_leaves(
                    &mut device,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    windows,
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, windows)
                .expect("the line search runs");
            (
                filter.time_of_impact(),
                filter.overlapping_start().is_some(),
            )
        }
    }

    #[test]
    fn the_line_search_stops_a_vertex_at_the_collider_it_is_driven_through() {
        // The vertex starts half a metre above the triangle and is commanded a
        // full metre down, so an unfiltered step would put it half a metre
        // BELOW. The sweep must return the fraction that stops it short: the
        // gap is 0.5, the travel is 1.0, and `park_floor(ghat) = 1e-2 * 0.01`
        // is the clearance the advance leaves, so the answer is just under 0.5.
        let (toi, overlapping) = sweep_against_collider(0.5, -0.5);
        assert!(!overlapping, "a pair half a metre apart did not begin overlapping");
        assert!(
            toi > 0.49 && toi < 0.5,
            "the collider sweep returned {toi}, not the ~0.4999 that stops the \
             vertex at the triangle it is driven through"
        );
    }

    #[test]
    fn a_windowed_out_vertex_is_not_swept_at_all() {
        // THE SAME GEOMETRY AS THE TEST ABOVE, with the one vertex silenced by
        // a collision window. The sweep must grant the whole step: the query
        // box is inactive, so the traversal prunes at the root and the ACCD
        // advance is never reached. Paired with the unmasked case, which cuts
        // the step to ~0.4999, so a mask read at the wrong index or ignored
        // altogether cannot pass either test.
        let (toi, overlapping) = sweep_against_collider_windowed(0.5, -0.5, Some(&[0]));
        assert!(!overlapping);
        assert_eq!(
            toi, 1.0,
            "a vertex the collision window silences had its step cut to {toi}"
        );
        // AND THE WINDOW ADMITS WHAT IT NAMES, which is the half that fails if
        // the body inverted the test.
        let (toi, _) = sweep_against_collider_windowed(0.5, -0.5, Some(&[1]));
        assert!(
            toi > 0.49 && toi < 0.5,
            "a vertex the window admits was not swept: {toi}"
        );
    }

    #[test]
    fn the_line_search_grants_the_whole_step_to_a_vertex_moving_away() {
        // THE NEGATIVE CASE THE TEST ABOVE NEEDS BESIDE IT: a sweep that
        // returned a filtered time for every pair would pass without it, and so
        // would one whose seed never reached the output array.
        let (toi, overlapping) = sweep_against_collider(0.5, 1.5);
        assert!(!overlapping);
        assert_eq!(
            toi, 1.0,
            "a vertex moving AWAY from the collider had its step cut to {toi}"
        );
    }

    #[test]
    fn a_vertex_over_a_collider_triangle_is_pushed_off_it() {
        // THE VALUE, NOT MERELY THE SIGN. This site assembles the ONE-SIDED
        // PUSH barrier, not the barrier family the self-contact path selects,
        // and the two differ by a factor of two, so the magnitude is what
        // distinguishes them.
        //
        // gap  = 0.001, ghat = 0.01, offset = 0, mass = 1
        // k    = 0 + 1 / 0.001^2         = 1e6
        // d    = 0.001 - 0.01            = -0.009
        // f    = k * -(d^2) / ghat * n   = -8100 * n
        // H    = (k * -2 d / ghat + 2 m / gap^3 * d^2 / ghat) * nn^T
        //      = (1.8e6 + 1.62e7) * nn^T
        let (force, block, count) = assemble_against_collider(0.001);
        assert_eq!(count, 1, "the collider contact was not counted");
        assert!(
            (force[1] + 8100.0).abs() < 1.0,
            "the collider's barrier force is {force:?}, not the -8100 along +y the \
             push barrier gives at a 1 mm gap under a 10 mm contact gap"
        );
        assert!(force[0].abs() < 1e-3 && force[2].abs() < 1e-3, "got {force:?}");
        // Column-major: element (1, 1) is index 3 * 1 + 1.
        assert!(
            (block[4] - 1.8e7).abs() < 1.0e4,
            "the barrier's curvature landed as {} rather than 1.8e7",
            block[4]
        );
    }

    /// The collider fixture with its one dynamic vertex linked at start to the
    /// collider's first vertex, which is combined index 1: the dynamic pool
    /// holds one vertex and the collision mesh follows it.
    fn scene_over_a_collider_linked(height: f32) -> Box<crate::data::DataSet> {
        let mut data = scene_over_a_collider(height);
        data.start_link = crate::cvecvec::CVecVec::from(
            &crate::builder::start_link_table(&[0, 1], 1, 3)[..],
        );
        data
    }

    #[test]
    fn a_vertex_linked_at_start_to_the_collider_is_not_pushed() {
        // The twin of `a_vertex_over_a_collider_triangle_is_pushed_off_it`,
        // which assembles -8100 at this gap: a pair linked at start is a
        // neighbor, so the barrier assembles nothing for it.
        let (force, block, count) =
            assemble_scene_against_collider(scene_over_a_collider_linked(0.001));
        assert_eq!(count, 0, "a linked collider pair was assembled");
        assert!(force.iter().all(|&f| f == 0.0), "got {force:?}");
        assert!(block.iter().all(|&h| h == 0.0), "got {block:?}");
    }

    #[test]
    fn a_vertex_linked_at_start_to_the_collider_is_not_stopped_by_it() {
        // The sweep half of the same pair, which must agree with the assembly
        // above: a pair the barrier does not assemble and the sweep still
        // filtered would stall the vertex at a surface nothing pushes it off.
        let (toi, overlapping) =
            sweep_scene_against_collider(scene_over_a_collider_linked(0.5), -0.5, None);
        assert_eq!(toi, 1.0, "a linked vertex had its step cut to {toi}");
        assert!(!overlapping);
        // And unlinked, the same motion stops at the collider.
        let (toi, _) = sweep_against_collider(0.5, -0.5);
        assert!(toi < 0.5, "the unlinked control returned {toi}");
    }

    #[test]
    fn a_vertex_clear_of_the_collider_contributes_nothing() {
        // The negative case the test above needs beside it: without it, an
        // assembly that pushed on EVERY candidate would pass.
        let (force, block, count) = assemble_against_collider(0.5);
        assert_eq!(count, 0, "a vertex half a metre up was counted as a contact");
        assert!(force.iter().all(|v| *v == 0.0), "got {force:?}");
        assert!(block.iter().all(|v| *v == 0.0), "got {block:?}");
    }
    /// THE MASKED QUERY CLEARS EXACTLY THE PRIMITIVES ITS MASK SILENCES, and
    /// nothing in the notebook sweep reaches this path.
    ///
    /// A collision window is authorable from the frontend and NO example
    /// scene authors one, so the 23-scene sweep exercises only the unmasked
    /// entry. The two share a body, so what is untested without this is the
    /// masked wrapper itself: the `active[element] == 0` test and the record's
    /// field layout. Both are exactly what the deleted shim did, and "exactly
    /// what it did" is a claim worth a test rather than a comment.
    ///
    /// It also pins the PAIRING. The two entries hold two kernel ids and the
    /// launch table is a dense index, so a mis-ordered table would dispatch the
    /// unmasked body for a masked record and silently ignore the window.
    #[test]
    fn the_masked_point_query_clears_only_what_the_mask_silences() {
        use crate::driver::launch::host_device;
        let mut device = host_device();
        let count = 4usize;
        let x: Vec<f32> = (0..count).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
        let prop = vec![VertexProp::default(); count];
        let params = vec![VertexParam::default(); count];
        // Two silenced, two left alone, so a mask read at the wrong index or
        // ignored altogether cannot pass. STAGED, because the record's `active`
        // is a handle now: the production table stages it the same way.
        let mut mask = StagedBuffer::<u32>::default();
        mask.size(&mut device, count, AllocLabel("test.window_mask"))
            .expect("the mask allocation succeeds");
        mask.at().copy_from_slice(&[1, 0, 1, 0]);
        mask.upload(&mut device).expect("the mask uploads");

        // A DEVICE ALLOCATION, because the record's `out` is a handle now.
        let mut masked_out = ReadbackBuffer::<Aabb>::default();
        masked_out
            .size(&mut device, count, AllocLabel("test.masked_query"))
            .expect("the query allocation succeeds");
        let args = AabbPointContactQueryMaskedArgs {
            // Safety: `x` outlives both dispatches below.
            x: crate::driver::state::position_block(&mut device, &x, "test.x").handle(),
            x0: crate::driver::state::position_block(&mut device, &x, "test.x0").handle(),
            sweep: 0,
            prop: crate::driver::state::record_block(&mut device, &prop, "test.prop").handle(),
            params: crate::driver::state::record_block(&mut device, &params, "test.params").handle(),
            active: mask.handle(),
            out: masked_out.handle(),
            count: count as u32,
            seam_arena_count: 0,
        };
        unsafe { device.launch("test.point_query.masked", &args, count as u32) }
            .expect("the masked query dispatches");

        // A DEVICE ALLOCATION, because the record's `out` is a handle now.
        let mut plain_out = ReadbackBuffer::<Aabb>::default();
        plain_out
            .size(&mut device, count, AllocLabel("test.plain_query"))
            .expect("the query allocation succeeds");
        let args = AabbPointContactQueryArgs {
            // Safety: `x` outlives both dispatches below.
            x: crate::driver::state::position_block(&mut device, &x, "test.x").handle(),
            x0: crate::driver::state::position_block(&mut device, &x, "test.x0").handle(),
            sweep: 0,
            prop: crate::driver::state::record_block(&mut device, &prop, "test.prop").handle(),
            params: crate::driver::state::record_block(&mut device, &params, "test.params").handle(),
            out: plain_out.handle(),
            count: count as u32,
            seam_arena_count: 0,
        };
        unsafe { device.launch("test.point_query", &args, count as u32) }
            .expect("the unmasked query dispatches");

        masked_out
            .download(&mut device)
            .expect("the masked mirror refreshes");
        plain_out
            .download(&mut device)
            .expect("the plain mirror refreshes");
        let masked = masked_out.host();
        let plain = plain_out.host();
        for i in 0..count {
            assert!(plain[i].active, "the unmasked entry leaves every box in");
            assert_eq!(
                masked[i].active,
                mask.host()[i] != 0,
                "box {i} must follow its own mask entry"
            );
            // The BOX is the same either way: the mask decides participation
            // and nothing else, so a wrapper that perturbed the bounds would
            // fail here rather than in a scene weeks later.
            assert_eq!(masked[i].min, plain[i].min, "box {i} bounds must match");
            assert_eq!(masked[i].max, plain[i].max, "box {i} bounds must match");
        }
    }

}
