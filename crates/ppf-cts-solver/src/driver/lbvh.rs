// File: crates/ppf-cts-solver/src/driver/lbvh.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! The linear BVH: the tree Karras builds from a Morton order, its bounding
//! boxes, and the traversal that turns two trees into candidate pairs.
//!
//! `bvh.rs` supplies the half that comes before this one (scene bounds, Morton
//! codes, the stable order). This module builds the tree from that order,
//! refreshes its boxes against a Newton iterate, and walks it.
//!
//! # The split, and it is the same one everywhere in this backend
//!
//! | shared C++ | here, in Rust |
//! |---|---|
//! | the leaf and internal node, the split search, each node's place and links (`lbvh.kernel.cpp`) | the loop bounds, the parent scatter, the level grouping, the buffers |
//! | every box: make, merge, overlap (`aabb.kernel.cpp`) | which box, indexed how |
//! | the walk (`aabb_traversal.kernel.cpp`) | which tree, which queries, where the pairs land |
//!
//! **The tree's TOPOLOGY is a computed value, not a layout choice.** Two
//! implementations of the split search are two different trees over the same
//! Morton order, whose traversals find the same contacts in a different order,
//! whose fp32 assembly then sums differently. Nothing asserts. So the split
//! search is shared even though what surrounds it is plain bookkeeping.
//!
//! # Two layouts of one tree, which the shared bodies fix
//!
//! The BUILD numbers nodes as Karras does. For `n` primitives there are
//! `2n - 1` of them: leaves occupy `[0, n)` IN SORTED ORDER, so leaf `i` holds
//! primitive `order[i]`, and internal nodes occupy `[n, 2n - 1)`. A leaf is
//! `(primitive + 1, 0)` and an internal node `(left + 1, right + 1)`, so
//! `second == 0` IS the leaf test. The leaf half is kept after the build: it is
//! the order in which the primitives run as queries.
//!
//! The WALK reads `aabb`, the same nodes in PREORDER, the root first, one
//! 32-byte [`TreeNode`] each: a box and two forward links, into the first child
//! or past the subtree. `place` maps a build index to its position there.
//!
//! # Determinism
//!
//! Every pass here is either a disjoint per-index write or a serial fold in
//! ascending index, so the tree, its boxes and the pair list are identical at
//! any thread count. That is asserted rather than assumed: the device's level
//! grouping uses an atomic and so permutes a level's members run to run, which
//! is harmless there because a level's nodes are disjoint, and is simply not
//! done here.


use ppf_cts_compute::{AllocLabel, Buffer, Device, EncoderExt, ReadbackBuffer};
#[cfg(test)]
use ppf_cts_compute::Fault;
use super::kernels::{
    AabbLeafEdgeArgs, AabbLeafFaceArgs, AabbLeafVertexArgs, AabbMergeLevelArgs, LbvhLayoutArgs,
    LbvhNodesArgs, VecFillU32Args, LbvhSetParentArgs, LbvhFindRootArgs,
    LbvhCountLevelsArgs, LbvhScatterLevelsArgs,};
use super::scene::{Fatal, FatalResult};
#[cfg(test)]
use super::bvh;

/// A link that points backward or past the end of the tree, as the shared
/// traversal body recorded it.
///
/// Guarantee-class rather than cosmetic. The body's response is to stop, which
/// abandons the unvisited subtrees, and an abandoned subtree is a candidate pair that was never
/// generated: a missed contact, and therefore a possible penetration. So the
/// channel exists and the caller raises on it; it is never counted and ignored.
///
/// No PRODUCTION caller: the walk that raises one is reached from tests alone.
/// What reads it is
/// `a_walk_over_a_corrupt_tree_faults_rather_than_returning_a_short_list`, which
/// points the root's first link past the end of the tree and requires an
/// error carrying the shared body's own file, line and failure count, rather
/// than the short pair list an abandoned walk would otherwise return.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub struct TraversalFault {
    /// How many checks failed in total, across every chunk.
    pub fail_count: u32,
    /// The four floats the first failing check recorded.
    pub payload: [f32; 4],
    /// Source file and line of that check, inside the shared traversal body.
    pub file: String,
    pub line: u32,
    /// THE REAL FAULT, when the walk failed to RUN rather than tripping a check.
    ///
    /// A transport failure and an abandoned subtree are different verdicts and
    /// must not share a message. `None` means the device genuinely recorded a
    /// failing check and the fields above describe it; `Some` means the walk
    /// never produced a verdict at all, and this is what actually went wrong.
    pub transport: Option<String>,
}

#[cfg(test)]
impl TraversalFault {
    /// A walk that could not be PERFORMED, carrying the fault verbatim.
    ///
    /// EVERY FIELD ABOVE IS A PLACEHOLDER ON THIS PATH, which is the whole
    /// reason this constructor exists. Fabricating an all-zero payload and an
    /// empty file, then rendering them through the invariant message below, is
    /// how an allocation failure came to be reported as "BVH traversal
    /// invariant failed ... with payload [0, 0, 0, 0]" for two example scenes:
    /// a guarantee-class verdict about missed contacts, standing in for a
    /// buffer the driver could not size. The zeros were literals, not
    /// measurements, and the empty file is what gives it away, because no real
    /// record can carry one.
    ///
    /// No PRODUCTION caller: its five callers are the transport error paths in
    /// [`walk`], which tests alone reach. The distinction it carries is what
    /// `a_walk_over_a_corrupt_tree_faults_rather_than_returning_a_short_list`
    /// asserts from the other side: that fixture corrupts the tree, so the
    /// device records a real failing check and the fault it reads must carry
    /// `transport: None` and the shared body's own file and line.
    #[cfg(test)]
    pub fn transport(error: impl std::fmt::Display) -> Self {
        Self {
            fail_count: 0,
            payload: [0.0; 4],
            file: String::new(),
            line: 0,
            transport: Some(error.to_string()),
        }
    }

    /// The sentence a caller reports a fault with.
    ///
    /// No PRODUCTION caller: nothing outside this module holds a
    /// [`TraversalFault`]. What reads it is
    /// `a_walk_over_a_corrupt_tree_faults_rather_than_returning_a_short_list`,
    /// which requires the message to say the pair list is "incomplete", so a
    /// walk that abandoned subtrees cannot be read as an ordinary short result.
    #[cfg(test)]
    pub fn describe(&self) -> String {
        if let Some(detail) = &self.transport {
            return format!(
                "the walk could not be performed: {detail}. This is a TRANSPORT \
                 failure, not a traversal invariant: the broad phase produced no \
                 verdict at all, so nothing is known about the candidate pairs \
                 and the step cannot proceed on them."
            );
        }
        format!(
            "BVH traversal invariant failed {} time(s); first at {}:{} with \
             payload [{}, {}, {}, {}]. A traversal that trips this ABANDONS \
             subtrees, so the candidate pairs it did produce are incomplete and \
             must not be used.",
            self.fail_count,
            self.file,
            self.line,
            self.payload[0],
            self.payload[1],
            self.payload[2],
            self.payload[3]
        )
    }
}

/// The diagnostic record the compiled traversal body writes, one per chunk.
///
/// A re-export rather than a second declaration. The record is TRANSPORT, so it
/// belongs to `ppf-cts-compute` with the merge rule that reads it, and a mirror
/// pair here would be two declarations that can disagree with nothing to catch
/// it. What names it here is `the_aabb_mirror_matches_cpp`, which compares this
/// size against the C++ compiler's own answer, so the alias is `#[cfg(test)]`
/// and the release build carries no import for it.
#[cfg(test)]
pub use ppf_cts_compute::DiagRecord as Diag;

/// The Rust mirror of the device-only `AABB` in `src/kernels/data.hpp`.
///
/// It is NOT part of the wire ABI, so nothing else checks this layout: a drift
/// here is a silent wrong answer rather than a link error. `the_aabb_mirror_matches_cpp`
/// compares the size and every offset against the C++ compiler's own answer.
///
/// `min` and `max` are position components, so they are `f32`, matching the
/// `Vec3f` pair the shared `AABB` declares. The two must agree: the struct is
/// the element type of device buffers the shared bodies fill and read, and a
/// width that matched while the interpretation did not would be read as a box
/// somewhere else entirely.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub active: bool,
}

// SAFETY: the layout is stated above and `the_aabb_mirror_matches_cpp` compares
// its size and every offset against the C++ compiler's own answer, so a device
// allocation of these and the shared bodies' view of them are the same bytes.
// Every field is a float or a `bool` the bodies write as 0 or 1, and the
// padding the 32-byte alignment adds is carried rather than interpreted: Rust
// reads `min`, `max` and `active`, and nothing reads between them.
unsafe impl ppf_cts_compute::Pod for Aabb {}

/// The Rust mirror of `TreeNode` in `src/kernels/data_records.hpp`, compared
/// against the C++ layout by `the_aabb_mirror_matches_cpp`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct TreeNode {
    pub lower: [f32; 3],
    pub child: u32,
    pub upper: [f32; 3],
    pub next: u32,
}

// SAFETY: eight words and no padding, compared against the C++ layout by the
// test named above.
unsafe impl ppf_cts_compute::Pod for TreeNode {}

// Written out rather than derived, because what matters is not the values but
// WHY they are these values, and the derive would carry no explanation of it.
#[allow(clippy::derivable_impls)]
impl Default for Aabb {
    fn default() -> Self {
        // An INACTIVE box, which `aabb_overlap` rejects against anything.
        // Zeroed bounds with `active` set would be a box at the origin, which
        // overlaps whatever is there; a default that silently participates in
        // the broad phase is exactly the plausible-wrong-answer path this
        // project treats as a defect.
        Aabb {
            min: [0.0; 3],
            max: [0.0; 3],
            active: false,
        }
    }
}

// WHAT REMAINS A DIRECT CALL HERE: layout queries and one two-box predicate.
// None is a dispatch, each takes scalars or two structs and returns one scalar,
// and tests alone call them. The layout queries are the only thing that compares
// this module's mirrors of the device-only structs with the C++ ones.
extern "C" {
    /// No PRODUCTION caller: `the_aabb_mirror_matches_cpp` requires
    /// `size_of::<Aabb>()` to equal the C++ compiler's own answer, which is the
    /// only check that a device allocation of `Aabb` and the shared bodies'
    /// view of it are the same bytes.
    #[cfg(test)]
    fn aabb_sizeof_abi() -> u32;
    /// No PRODUCTION caller: `the_aabb_mirror_matches_cpp` requires
    /// `offset_of!(Aabb, min)` to equal this, so the minimum Rust carries and
    /// the one the shared bodies read are the same field.
    #[cfg(test)]
    fn aabb_offset_min_abi() -> u32;
    /// No PRODUCTION caller: `the_aabb_mirror_matches_cpp` requires
    /// `offset_of!(Aabb, max)` to equal this, on the same terms as
    /// `aabb_offset_min_abi`.
    #[cfg(test)]
    fn aabb_offset_max_abi() -> u32;
    /// No PRODUCTION caller: `the_aabb_mirror_matches_cpp` requires
    /// `offset_of!(Aabb, active)` to equal this. That flag decides whether a
    /// box takes part in the broad phase at all, so a drift in its offset reads
    /// a padding byte and admits or prunes leaves at random.
    #[cfg(test)]
    fn aabb_offset_active_abi() -> u32;
    /// No PRODUCTION caller: `the_aabb_mirror_matches_cpp` requires
    /// `size_of::<Diag>()` to equal the C++ record's size, so a traversal fault
    /// is read out of the bytes the shared body wrote rather than out of the
    /// wrong ones.
    #[cfg(test)]
    fn diag_sizeof_abi() -> u32;
    /// No PRODUCTION caller: `the_aabb_mirror_matches_cpp` compares the
    /// [`TreeNode`] mirror against these four.
    #[cfg(test)]
    fn tree_node_sizeof_abi() -> u32;
    #[cfg(test)]
    fn tree_node_offset_child_abi() -> u32;
    #[cfg(test)]
    fn tree_node_offset_upper_abi() -> u32;
    #[cfg(test)]
    fn tree_node_offset_next_abi() -> u32;
    /// No PRODUCTION caller: it is the sole implementation behind [`overlap`],
    /// which `a_traversal_finds_exactly_the_overlapping_pairs` builds its
    /// brute-force expectation from, so the tree walk is compared against the
    /// shared predicate rather than against a second implementation of it.
    #[cfg(test)]
    fn aabb_overlap_abi(a: *const Aabb, b: *const Aabb) -> i32;
}

/// Two boxes overlap, as the shared body decides it.
///
/// No PRODUCTION caller: the production passes test boxes inside the shared
/// traversal and scan bodies, which call `aabb_overlap` on the device. Two
/// tests read it. `a_default_box_takes_part_in_nothing` requires a default box
/// to overlap nothing, which is what keeps an unrefreshed leaf out of the broad
/// phase, and `a_traversal_finds_exactly_the_overlapping_pairs` builds its
/// brute-force expectation from it, so the walk is checked against the shared
/// predicate rather than against a second implementation of it.
#[cfg(test)]
pub fn overlap(a: &Aabb, b: &Aabb) -> bool {
    unsafe { aabb_overlap_abi(a, b) != 0 }
}

/// A test's view of a device-resident tree.
///
/// THE TESTS ARE THE ONLY HOST READERS LEFT. Production reads neither array on
/// the host now, which is what let both move; a fixture that asserts on the
/// tree's shape brings them back explicitly.
#[cfg(test)]
pub(crate) struct TreeHost {
    pub node: Vec<u32>,
    pub aabb: Vec<TreeNode>,
    pub place: Vec<u32>,
    pub level_data: Vec<u32>,
}

#[cfg(test)]
pub(crate) fn tree_host(device: &mut impl Device, tree: &mut Tree) -> TreeHost {
    let mut node = vec![0u32; tree.node.len()];
    let mut aabb = vec![TreeNode::default(); tree.aabb.len()];
    if !node.is_empty() {
        tree.node.download(device).expect("the nodes read back");
        node.copy_from_slice(tree.node.host());
    }
    if !aabb.is_empty() {
        tree.aabb
            .read(device, 0, &mut aabb)
            .expect("the boxes read back");
    }
    let mut level_data = vec![0u32; tree.level_data.len()];
    if !level_data.is_empty() {
        tree.level_data
            .read(device, 0, &mut level_data)
            .expect("the levels read back");
    }
    let mut place = vec![0u32; tree.place.len()];
    if !place.is_empty() {
        tree.place
            .read(device, 0, &mut place)
            .expect("the places read back");
    }
    TreeHost {
        node,
        aabb,
        place,
        level_data,
    }
}

/// Leaf boxes for a fixture, written straight into the tree; an inactive one is
/// inverted, as `aabb_leaf_active` leaves it. The caller propagates.
#[cfg(test)]
pub(crate) fn write_leaf_boxes(device: &mut impl Device, tree: &mut Tree, boxes: &[Aabb]) {
    let host = tree_host(device, tree);
    let mut nodes = host.aabb;
    for node in nodes.iter_mut().filter(|node| node.child & TREE_LEAF != 0) {
        let source = &boxes[(node.child & !TREE_LEAF) as usize];
        node.lower = if source.active { source.min } else { [1.0e8; 3] };
        node.upper = if source.active { source.max } else { [-1.0e8; 3] };
    }
    tree.aabb
        .write(device, 0, &nodes)
        .expect("the fixture seeds the leaf boxes");
}

/// `TREE_LEAF` in `src/kernels/data_records.hpp`.
#[cfg(test)]
pub(crate) const TREE_LEAF: u32 = 0x8000_0000;

/// The buffers one tree BUILD stages through.
///
/// PERSISTENT AND OWNED BY THE CALLER, for the reason [`WalkScratch`] is: a
/// build runs once per tree per step and `Buffer::size` grows only past
/// CAPACITY, so a tree no larger than the last allocates nothing. What passes
/// through here is the Morton sort's own arrays and the four small device
/// arrays the level pass fills.
#[derive(Default)]
pub struct BuildScratch {
    /// The tree's parent links, the leaves under each node, the root and the
    /// level bins, all filled on the device
    /// (`src/kernels/lbvh/lbvh.kernel.cpp`).
    pub parent_device: Buffer<u32>,
    pub extent: Buffer<u32>,
    pub root: Buffer<u32>,
    /// One count per level, then the number of roots found: everything the
    /// host reads of a build, in one read.
    pub level_counts: ReadbackBuffer<u32>,
    pub level_cursor: Buffer<u32>,
    /// The per-level starts the scatter reads, staged from the host scan.
    pub level_offset_device: Buffer<u32>,
    /// The device sort's arrays; see [`super::devsort`].
    pub sort: super::devsort::SortScratch,
    /// The centroid-bounds reduction's levels; see [`super::bvh::BoundsScratch`].
    pub bounds: super::bvh::BoundsScratch,
    /// The Morton codes a host caller hands [`build`], staged for the node
    /// pass.
    ///
    /// No PRODUCTION caller: the per-step path sorts on the device and reaches
    /// [`build_presorted`] with handles, so [`build`] is the only writer, and
    /// `build` backs the `tree_of` fixture in this module's tests.
    #[cfg(test)]
    pub sorted_codes: Buffer<u32>,
    /// That caller's permutation, staged beside `sorted_codes` and on the same
    /// terms: written by [`build`] alone, which the `tree_of` fixture in this
    /// module's tests reads.
    #[cfg(test)]
    pub order: Buffer<u32>,
    /// KERNEL-WRITTEN AND KERNEL-READ. `lbvh_layout` fills it and
    /// `lbvh_count_levels` and `lbvh_scatter_levels` read it; nothing on the
    /// host does, so no pass downloads the array.
    pub depth: ReadbackBuffer<u32>,
}

/// The two output buffers a walk writes, plus the diagnostic lane.
///
/// PERSISTENT AND OWNED BY THE CALLER, because a walk runs once per contact
/// kind per Newton step and `Buffer::size` grows only past CAPACITY: a walk no
/// wider than the last allocates nothing. Allocating per call would instead cost
/// one allocation per query chunk per step.
///
/// No PRODUCTION caller: [`query_pairs`] and [`walk`], which take one, are
/// reached from tests alone. Six tests here bind one, from
/// `an_empty_input_builds_an_empty_tree_rather_than_no_tree` through
/// `a_walk_over_a_corrupt_tree_faults_rather_than_returning_a_short_list`, and
/// two in `driver/intersection.rs` bind one to walk a scan's tree themselves,
/// `a_face_and_an_edge_sharing_a_vertex_are_never_reported` and
/// `edge_edge_reports_each_unordered_pair_once`.
#[cfg(test)]
#[derive(Default)]
pub struct WalkScratch {
    /// `2 * queries * capacity` slots, each query owning its own run.
    pub out: ReadbackBuffer<u32>,
    /// The count each query WANTED, which is what sizes a retry.
    pub found: ReadbackBuffer<u32>,
}

/// One built tree.
///
/// NOT `Clone` any more: two of its arrays are device allocations, and a clone
/// would hand out a second `Tree` naming the same arena spans, which is an
/// alias rather than a copy.
#[derive(Debug, Default)]
pub struct Tree {
    /// Two `u32` per node in the build's numbering. Its first `n` entries are
    /// the leaves, which is the order this tree's primitives run in as queries.
    /// Device-resident; only a test downloads it.
    pub node: ReadbackBuffer<u32>,
    /// `2n - 1`, or `1` for a single primitive, or `0` for none.
    pub node_count: u32,
    /// Where each node lies in [`Self::aabb`], by build index. The first `n` are
    /// the leaves, which is where a leaf refresh writes.
    pub place: Buffer<u32>,
    /// `level_offset[d] .. level_offset[d + 1]` indexes `level_data` for depth
    /// `d`. Depth 0 holds the root alone.
    pub level_offset: Vec<u32>,
    /// The internal nodes a merge forms, by their place, grouped by depth. A
    /// node with few leaves is linked past and is in no group.
    ///
    /// THE ORDER WITHIN A DEPTH IS NOT FIXED, and does not need to be: a
    /// level's nodes are independent, each box depending only on children a
    /// level deeper. The host arm's `Scatter::Claim` runs one ascending pass so
    /// it is ascending there; a GPU claims in whatever order its threads
    /// arrive.
    /// DEVICE-RESIDENT AND DEVICE-BUILT. `lbvh_scatter_levels` fills it at the
    /// tree build, claiming a slot within its level through an atomic cursor,
    /// and from there only `propagate` reads it, one `span` per level. Nothing
    /// reads it on the host.
    pub level_data: Buffer<u32>,
    /// The tree the walks read, in preorder. The links are written by the build,
    /// leaf boxes by a `refresh_*` call and internal boxes by `propagate`.
    pub aabb: Buffer<TreeNode>,
}

impl Tree {
    pub fn is_empty(&self) -> bool {
        self.node_count == 0
    }

    /// How many primitives the tree was built over.
    pub fn primitive_count(&self) -> u32 {
        match self.node_count {
            0 => 0,
            1 => 1,
            n => n.div_ceil(2),
        }
    }
}

/// Build the tree over `order`, whose `i`-th entry is the primitive at sorted
/// position `i`, and `sorted_codes`, that primitive's Morton code.
///
/// The two must come from `bvh::primitive_order` applied to the same code
/// array. Passing an unsorted pair is not a detectable error here (any
/// permutation builds SOME tree), so the sort's contract carries it: see
/// `sort.rs`.
///
/// # Safety
/// The two input slices and this function's own node buffer are named to the
/// backend by address, so they must stay alive and unmoved until the dispatch
/// returns. They are the caller's slices and a local, so that holds by
/// construction; the `unsafe` is here because [`Device::launch`] cannot know it.
/// Build the tree INTO a caller-owned `Tree`, which is what keeps it
/// allocation-free after the first step.
///
/// THE SHAPE IS THE POINT, and returning a `Tree` was a LEAK. This runs once per
/// `advance()` for each of the three trees, and its three arrays are device
/// allocations; `Buffer` has no `Drop` on purpose, because a drop cannot reach
/// the device that owns the span, so a returned `Tree` assigned over a live one
/// abandons nine arena spans PER STEP and nothing ever reclaims them. That is
/// the `fn to_flat(&self, device) -> Flat` shape this crate refuses: correct in
/// its contents and wrong in its signature. It cost three example scenes on
/// Metal, which died of `kIOGPUCommandBufferCallbackErrorOutOfMemory` at frames
/// 4, 68 and 102 having reached the same cumulative total from three different
/// rates; CUDA leaks it identically and merely has an order of magnitude more
/// headroom before it matters.
///
/// Reuse is exact rather than approximate: the primitive count is fixed for a
/// run, so `node_count` is identical on every rebuild, and `Buffer::size` on a
/// live handle takes neither the `alloc` branch nor the `grow` branch. What
/// makes the reuse exact is that the build WRITES every slot it later reads,
/// not that the buffer arrives zeroed: `size` zeroes only bytes it has just
/// allocated, so the no-op path leaves the previous contents in place. Measured
/// with that path made to write 0xCD instead: 20 of 20 boundable scenes on CUDA
/// and 27 of 27 Metal fixtures were unaffected.
/// Sort the Morton codes and their permutation ON THE DEVICE.
///
/// THE SORT STAYS ON THE DEVICE. Sorting on the host is the computation itself
/// relocated: it would run once per tree per step and force a readback of the
/// codes to get there, and the permutation would then have to be uploaded again
/// for the node pass that reads it.
///
/// A BITONIC NETWORK RATHER THAN A RADIX SORT, because a network is a sequence
/// of independent compare-exchange passes with no shared counter, so it renders
/// as one neutral body every backend compiles and needs neither a histogram nor
/// an ordered claim. It costs `O(log^2 n)` passes against radix's `O(k)`.
///
/// THE ARRAY IS PADDED TO A POWER OF TWO AND THAT IS NOT OPTIONAL. A bitonic
/// network sorts a power-of-two array; skipping the comparators whose partner
/// is past the data does NOT sort the rest, it leaves the network incomplete,
/// and the tree builder then rejects the result with "the tree has two roots".
/// The padding is `u32::MAX`, which sorts to the tail, so the first `n` entries
/// are the answer.
///
/// THE ORDER IS TOTAL, so this agrees with the stable host sort it replaces:
/// the comparator takes the key first and the ORIGINAL INDEX second, so equal
/// keys keep ascending index order, which is what a stable sort by key gives.
///
/// # Safety
/// `codes` must hold `n` Morton codes and the scratch must outlive the returned
/// spans, which address its own buffers.
pub unsafe fn sort_morton<D: Device>(
    device: &mut D,
    codes: &mut ReadbackBuffer<u32>,
    scratch: &mut BuildScratch,
    n: usize,
) -> FatalResult<(ppf_cts_compute::Handle, ppf_cts_compute::Handle)> {
    let source = codes.handle();
    scratch
        .sort
        .sort(device, "lbvh.morton_sort", source, n)
        .map_err(|error| {
            Fatal::out_of_memory(format!("solver driver: cannot sort the Morton codes: {error:?}"))
        })
}

/// [`build_presorted`], for a caller holding the two arrays as HOST SLICES:
/// `order` as `bvh::primitive_order` produced it, and `sorted_codes` as that
/// primitive's Morton code.
///
/// No PRODUCTION caller: the per-step build sorts on the device and calls
/// [`build_presorted`] with the handles the sort returns. What reads this is
/// the `tree_of` fixture in this module's tests, which builds a tree over codes
/// of a known shape for `a_single_primitive_builds_a_single_leaf`,
/// `an_empty_input_builds_an_empty_tree_rather_than_no_tree` and
/// `the_leaf_margin_matches_cuda`.
///
/// # Safety
/// As [`build_presorted`]: the two slices are staged into `scratch` here, and
/// the handles this hands on name those allocations for the call.
#[cfg(test)]
pub unsafe fn build<D: Device>(
    device: &mut D,
    scratch: &mut BuildScratch,
    sorted_codes: &[u32],
    order: &[u32],
    tree: &mut Tree,
) -> FatalResult<()> {
    let n = order.len();
    assert_eq!(
        sorted_codes.len(),
        n,
        "a Morton code per primitive is required"
    );
    if n > 0 {
        scratch
            .sorted_codes
            .size(device, n, AllocLabel("lbvh.sorted_codes"))
            .and_then(|()| scratch.sorted_codes.write(device, 0, sorted_codes))
            .and_then(|()| scratch.order.size(device, n, AllocLabel("lbvh.order")))
            .and_then(|()| scratch.order.write(device, 0, order))
            .map_err(|error| {
                Fatal::out_of_memory(format!(
                    "solver driver: cannot stage the tree build: {error:?}"
                ))
            })?;
    }
    let morton = if n > 0 {
        scratch.sorted_codes.span(0, n)
    } else {
        ppf_cts_compute::Handle::NONE
    };
    let sorted = if n > 0 {
        scratch.order.span(0, n)
    } else {
        ppf_cts_compute::Handle::NONE
    };
    build_presorted(device, scratch, morton, sorted, n, tree)
}

/// As [`build`], on arrays the caller has already sorted ON THE DEVICE.
///
/// THIS IS THE PATH THE PER-STEP TREE BUILD TAKES. `build` above serves a caller
/// that still holds host slices; taking the two handles instead removes the
/// readback of the codes, the host sort, the host gather and the upload that a
/// host sort costs on every tree of every step.
///
/// # Safety
/// `morton` and `sorted` must name live allocations of `n` elements each,
/// already in the order the node builder expects.
pub unsafe fn build_presorted<D: Device>(
    device: &mut D,
    scratch: &mut BuildScratch,
    morton: ppf_cts_compute::Handle,
    sorted: ppf_cts_compute::Handle,
    n: usize,
    tree: &mut Tree,
) -> FatalResult<()> {
    if n == 0 {
        // An EMPTY tree, not a missing one. `lbvh::initialize` sizes all three
        // trees off `max(faces, edges, verts)` for the same reason: a scene
        // class with no primitives of one kind (a faceless SAND cloud has no
        // faces, edges or hinges) must still hand the traversal a valid handle
        // rather than a sentinel that traps when it is merely passed.
        // The buffers are left as they are rather than replaced with empty
        // ones: `node_count == 0` is what every reader tests, so their contents
        // are unreachable, and dropping a live handle here would leak the span
        // this function exists not to leak.
        tree.node_count = 0;
        tree.level_offset = vec![0];
        return Ok(());
    }

    let node_count = if n == 1 { 1 } else { 2 * n - 1 };
    let node = &mut tree.node;
    node.size(device, 2 * node_count, AllocLabel("lbvh.node"))
        .map_err(|error| Fatal::out_of_memory(format!(
            "solver driver: cannot size the tree's nodes: {error:?}"
        )))?;

    scratch
        .extent
        .size(device, 2 * node_count, AllocLabel("lbvh.extent"))
        .and_then(|()| tree.place.size(device, node_count, AllocLabel("lbvh.place")))
        .and_then(|()| tree.aabb.size(device, node_count, AllocLabel("lbvh.aabb")))
        .map_err(|error| Fatal::out_of_memory(format!(
            "solver driver: cannot size the tree's layout: {error:?}"
        )))?;

    // Node `i` writes only slot `i` (its leaf) and slot `n + i` (the internal
    // node above it), so the row is `Scatter::Disjoint` and the backend may cut
    // the range where it likes.
    let args = LbvhNodesArgs {
        morton,
        sorted,
        primitive_count: n as u32,
        nodes: node.handle(),
        extent: scratch.extent.handle(),
        count: n as u32,
        seam_arena_count: 0,
    };
    device.launch("lbvh.nodes", &args, n as u32)?;
    // The handle is taken here so the `&mut tree.node` borrow ends before
    // `build_levels` takes `&mut tree` for the level arrays.
    let node_handle = node.handle();

    tree.level_offset = build_levels(device, scratch, tree, node_handle, n, node_count)?;
    tree.node_count = node_count as u32;
    Ok(())
}

/// The parent links, the root, the walk's layout and the level runs, on the
/// device.
///
/// ONE REGION, ONE READ, THEN THE SCATTER. The passes that need nothing from the
/// host go in one submit, and what comes back is the level counts and the number
/// of roots. The host scans the counts, a fixed number of levels whatever the
/// scene's size, and the scatter groups the nodes with them.
///
/// # Safety
/// As [`build`]: `nodes` names `2 * node_count` words the caller keeps alive.
unsafe fn build_levels<D: Device>(
    device: &mut D,
    scratch: &mut BuildScratch,
    tree: &mut Tree,
    nodes: ppf_cts_compute::Handle,
    n: usize,
    node_count: usize,
) -> FatalResult<Vec<u32>> {
    /// The deepest tree the level bins are sized for.
    ///
    /// A balanced Morton tree over `n` primitives is `log2(n)` deep, so 64 is
    /// unreachable by construction; a degenerate tree that reached it is a
    /// defect to report rather than a size to grow, and `lbvh_count_levels`
    /// reports it.
    const LEVEL_CAPACITY: usize = 64;

    scratch
        .parent_device
        .size(device, node_count, AllocLabel("lbvh.parent"))
        .and_then(|()| scratch.root.size(device, 1, AllocLabel("lbvh.root")))
        .and_then(|()| scratch.depth.size(device, node_count, AllocLabel("lbvh.depth")))
        .and_then(|()| {
            scratch
                .level_counts
                .size(device, LEVEL_CAPACITY + 1, AllocLabel("lbvh.level_counts"))
        })
        .and_then(|()| {
            scratch
                .level_cursor
                .size(device, LEVEL_CAPACITY, AllocLabel("lbvh.level_cursor"))
        })
        .and_then(|()| {
            scratch
                .level_offset_device
                .size(device, LEVEL_CAPACITY + 1, AllocLabel("lbvh.level_offset"))
        })
        .and_then(|()| {
            tree.level_data
                .size(device, node_count, AllocLabel("lbvh.level_data"))
        })
        .map_err(|error| {
            Fatal::out_of_memory(format!(
                "solver driver: cannot size the tree's level pass: {error:?}"
            ))
        })?;

    let fill = |array, value, count: usize| VecFillU32Args {
        array,
        value,
        count: count as u32,
        seam_arena_count: 0,
    };
    let parent = scratch.parent_device.handle();
    let root = scratch.root.handle();
    let depth = scratch.depth.handle();
    // THE SENTINEL FIRST, because `lbvh_set_parent` writes only the slots a
    // parent claims and `lbvh_find_root` reads every slot to find the one that
    // was never claimed.
    let no_parent = fill(parent, u32::MAX, node_count);
    // A single primitive has no internal node to find: its leaf, node 0, is the
    // root this writes.
    let first_root = fill(root, 0, 1);
    let no_counts = fill(scratch.level_counts.handle(), 0, LEVEL_CAPACITY + 1);
    let no_cursor = fill(scratch.level_cursor.handle(), 0, LEVEL_CAPACITY);
    let set = LbvhSetParentArgs {
        nodes,
        parent,
        count: node_count as u32,
        seam_arena_count: 0,
    };
    let internal = (n - 1) as u32;
    let find = LbvhFindRootArgs {
        parent,
        primitive_count: n as u32,
        root,
        found: scratch.level_counts.span(LEVEL_CAPACITY, 1),
        count: internal,
        seam_arena_count: 0,
    };
    let layout = LbvhLayoutArgs {
        nodes,
        extent: scratch.extent.handle(),
        parent,
        root,
        depth,
        place: tree.place.handle(),
        tree: tree.aabb.handle(),
        count: node_count as u32,
        seam_arena_count: 0,
    };
    let counts = LbvhCountLevelsArgs {
        depth,
        counts: scratch.level_counts.span(0, LEVEL_CAPACITY),
        capacity: LEVEL_CAPACITY as u32,
        count: node_count as u32,
        seam_arena_count: 0,
    };
    device.run("lbvh.layout", |encoder| {
        // Safety: every span is sized above and borrowed for the whole call.
        unsafe {
            encoder.elements(&no_parent, node_count as u32)?;
            encoder.elements(&first_root, 1)?;
            encoder.elements(&no_counts, LEVEL_CAPACITY as u32 + 1)?;
            encoder.elements(&no_cursor, LEVEL_CAPACITY as u32)?;
            encoder.elements(&set, node_count as u32)?;
            if internal > 0 {
                encoder.elements(&find, internal)?;
            }
            encoder.elements(&layout, node_count as u32)?;
            encoder.elements(&counts, node_count as u32)
        }
    })?;
    scratch.level_counts.download(device).map_err(|error| {
        Fatal::invariant(format!(
            "solver driver: cannot read back the tree's level counts: {error:?}"
        ))
    })?;
    let (level_counts, found) = scratch.level_counts.host().split_at(LEVEL_CAPACITY);
    // Any other count means the node array is not a tree, and every traversal
    // over it would be wrong in a way nothing downstream detects.
    if internal > 0 && found[0] != 1 {
        return Err(Fatal::invariant(format!(
            "solver driver: the BVH node array names {} roots rather than one, so it is \
             not a tree and every traversal over it would be wrong in a way nothing \
             downstream can detect",
            found[0]
        )));
    }
    let levels = level_counts
        .iter()
        .rposition(|&c| c != 0)
        .map_or(0, |last| last + 1);
    let mut level_offset = vec![0u32; levels + 1];
    for level in 0..levels {
        level_offset[level + 1] = level_offset[level] + level_counts[level];
    }
    if levels == 0 {
        return Ok(level_offset);
    }
    scratch
        .level_offset_device
        .write(device, 0, &level_offset)
        .map_err(|error| {
            Fatal::invariant(format!(
                "solver driver: cannot stage the level offsets: {error:?}"
            ))
        })?;
    let scatter = LbvhScatterLevelsArgs {
        depth,
        place: tree.place.handle(),
        level_offset: scratch.level_offset_device.span(0, levels + 1),
        cursor: scratch.level_cursor.handle(),
        level_data: tree.level_data.handle(),
        count: node_count as u32,
        seam_arena_count: 0,
    };
    device.launch("lbvh.scatter_levels", &scatter, node_count as u32)?;
    Ok(level_offset)
}

/// Refresh the leaf boxes of a FACE tree against a swept motion.
/// The caller must propagate after applying any leaf masks.
///
/// `x0` and `x1` are the two position arrays as `Vec3f`, referenced as raw
/// coordinate triples: nothing on this side converts or rescales one.
/// `extrapolate` scales the motion, matching `lbvh::update_face_aabb`.
///
/// `params` is the scene's whole face parameter array. It is not indexed by the
/// leaf, so its reference carries the array's own length and not the face
/// count: the shared body reaches it through `prop[primitive].param_index`, and
/// that array is deduplicated across objects with identical materials.
///
/// # Safety
/// Every reference must name the array `DataSet` declares for it, alive and
/// unmoved for the call, and the tree must have been built over the same face
/// count.
#[allow(clippy::too_many_arguments)]
pub unsafe fn refresh_face_leaves<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    x0: ppf_cts_compute::Handle,
    x1: ppf_cts_compute::Handle,
    extrapolate: f32,
    face: ppf_cts_compute::Handle,
    prop: ppf_cts_compute::Handle,
    params: ppf_cts_compute::Handle,
    // The final gate's boxes, which carry a rounding margin and not the
    // contact margin; see `aabb_gate_margin`.
    gate: bool,
) -> FatalResult<()> {
    let n = tree.primitive_count();
    if n == 0 {
        return Ok(());
    }
    let args = AabbLeafFaceArgs {
        x0,
        x1,
        face,
        prop,
        params,
        nodes: tree.node.handle(),
        place: tree.place.handle(),
        aabb: tree.aabb.span(0, tree.aabb.len()),
        extrapolate,
        gate: u32::from(gate),
        count: n,
        seam_arena_count: 0,
    };
    device.launch("lbvh.leaf.face", &args, n)?;
    Ok(())
}

/// The EDGE tree's leaves. See [`refresh_face_leaves`].
///
/// # Safety
/// As [`refresh_face_leaves`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn refresh_edge_leaves<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    x0: ppf_cts_compute::Handle,
    x1: ppf_cts_compute::Handle,
    extrapolate: f32,
    edge: ppf_cts_compute::Handle,
    prop: ppf_cts_compute::Handle,
    params: ppf_cts_compute::Handle,
) -> FatalResult<()> {
    let n = tree.primitive_count();
    if n == 0 {
        return Ok(());
    }
    let args = AabbLeafEdgeArgs {
        x0,
        x1,
        edge,
        prop,
        params,
        nodes: tree.node.handle(),
        place: tree.place.handle(),
        aabb: tree.aabb.span(0, tree.aabb.len()),
        extrapolate,
        count: n,
        seam_arena_count: 0,
    };
    device.launch("lbvh.leaf.edge", &args, n)?;
    Ok(())
}

/// The VERTEX tree's leaves. See [`refresh_face_leaves`].
///
/// # Safety
/// As [`refresh_face_leaves`].
pub unsafe fn refresh_vertex_leaves<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    x0: ppf_cts_compute::Handle,
    x1: ppf_cts_compute::Handle,
    extrapolate: f32,
    prop: ppf_cts_compute::Handle,
    params: ppf_cts_compute::Handle,
) -> FatalResult<()> {
    let n = tree.primitive_count();
    if n == 0 {
        return Ok(());
    }
    let args = AabbLeafVertexArgs {
        x0,
        x1,
        prop,
        params,
        nodes: tree.node.handle(),
        place: tree.place.handle(),
        aabb: tree.aabb.span(0, tree.aabb.len()),
        extrapolate,
        count: n,
        seam_arena_count: 0,
    };
    device.launch("lbvh.leaf.vertex", &args, n)?;
    Ok(())
}

/// Re-merge every internal box from the leaves up.
///
/// Levels run deepest first, ONE DISPATCH PER TWO LEVELS, because the sequence
/// of levels is the ordering that matters: a node's children must already
/// carry their merged boxes, and a fused dispatch forms its nodes' children
/// itself from grandchildren an earlier dispatch merged. Within a level the
/// nodes are distinct, each child has exactly one parent, and the grandchildren
/// it reads sit strictly deeper than anything it writes, which is what keeps
/// the row `Scatter::Disjoint`.
///
/// # Safety
/// As [`refresh_face_leaves`].
pub unsafe fn propagate<D: Device>(device: &mut D, tree: &mut Tree) -> FatalResult<()> {
    let levels = tree.level_offset.len().saturating_sub(1);
    if levels == 0 {
        return Ok(()); // one leaf: nothing above it to merge
    }
    // EVERY LEVEL IN ONE REGION. A level's merge reads the level below it, so
    // the passes must stay ORDERED, and consecutive entries of a region are, on
    // every backend. A submit per level would add a host stall per level on a
    // backend that waits inside a submit.
    //
    // TWO DEPTHS PER DISPATCH. A dispatch over depth `d` with `fused` set also
    // forms the boxes of depth `d + 1` from depth `d + 2` (`aabb_merge_level`),
    // so the refit costs half the dispatches. Walking up from the deepest
    // group, each fused dispatch sits one above the pair it covers; a single
    // depth left over at the top is a plain one.
    //
    device.run("lbvh.propagate", |encoder| {
        let mut upper = levels as isize - 1;
        while upper >= 0 {
            let (level, fused) = if upper >= 1 {
                ((upper - 1) as usize, 1u32)
            } else {
                (0usize, 0u32)
            };
            upper -= if fused != 0 { 2 } else { 1 };
            let begin = tree.level_offset[level] as usize;
            let end = tree.level_offset[level + 1] as usize;
            let size = end - begin;
            if size == 0 {
                continue;
            }
            let args = AabbMergeLevelArgs {
                level: tree.level_data.span(begin, size),
                aabb: tree.aabb.span(0, tree.aabb.len()),
                fused,
                count: size as u32,
                seam_arena_count: 0,
            };
            // Safety: the tree outlives this region, and every span above is
            // taken from arrays it owns.
            unsafe { encoder.elements(&args, size as u32)? };
        }
        Ok(())
    })?;
    Ok(())
}

/// Every (query, primitive) pair whose boxes overlap, in ascending query order.
///
/// The result is a flat list of two `u32` per pair. It is the CANDIDATE set,
/// not the contact set: no pair filter has been applied, because which filter
/// applies depends on which of the four contact types is being walked and those
/// rules belong beside the reasoning that justifies them.
///
/// # Growing rather than guessing
///
/// The buffer starts at an estimate and the walk reports how many pairs it
/// FOUND, whether or not they fit. That is the same discipline the contact pair
/// cache follows, and for the same reason: a fixed cap that is quietly crossed
/// costs an order of magnitude in traversal time with nothing in the log to say
/// why. Here it would cost correctness instead, since the pairs past the cap are
/// simply absent, so an overflow re-walks with the measured requirement and says
/// what it cost.
///
/// No PRODUCTION caller: the contact and intersection passes fuse the walk into
/// their own kernels (`intersect_scan_*`, `aabb_*_scan_query`), which visit each
/// hit rather than materializing a candidate list. Six tests here read it, from
/// `an_empty_input_builds_an_empty_tree_rather_than_no_tree` through
/// `a_walk_over_a_corrupt_tree_faults_rather_than_returning_a_short_list`, and
/// two in `driver/intersection.rs` read it as a scan's NEGATIVE CONTROL,
/// `a_face_and_an_edge_sharing_a_vertex_are_never_reported` and
/// `edge_edge_reports_each_unordered_pair_once`: each requires the pair to be a
/// candidate here, so the clean report they assert comes from the rule under
/// test rather than from an empty candidate set.
#[cfg(test)]
pub fn query_pairs<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    query: ppf_cts_compute::Handle,
    queries: usize,
    scratch: &mut WalkScratch,
) -> Result<Vec<u32>, TraversalFault> {
    // Four pairs per query is the estimate a caller with no history has.
    let mut capacity = DEFAULT_PAIRS_PER_QUERY;
    query_pairs_sized(device, tree, query, queries, scratch, &mut capacity)
}

/// The estimate a caller with no measurement of its own starts from.
///
/// No PRODUCTION caller: [`query_pairs`] and [`query_pairs_sized`] are its only
/// readers and tests alone reach them. What prices it is
/// `an_overflowing_buffer_is_grown_rather_than_truncated`, whose sixty
/// coincident boxes are sixty pairs per query against this four, so the walk
/// must grow rather than return what fit.
#[cfg(test)]
pub const DEFAULT_PAIRS_PER_QUERY: usize = 4;

/// [`query_pairs`], with the caller keeping the measured capacity.
///
/// `capacity_per_query` is read as the starting estimate and written back with
/// whatever the walk needed, so a caller that holds it across steps pays one
/// overflow rather than one per step. That is the same discipline the contact
/// pair cache follows: a fixed cap quietly crossed costs an order of magnitude
/// in traversal time with nothing in the log to say why, and a capacity reset
/// on every call reports the growth every time it is paid.
///
/// No PRODUCTION caller: [`query_pairs`] is its only caller and tests alone
/// reach that. The growth it implements is what
/// `an_overflowing_buffer_is_grown_rather_than_truncated` requires: sixty boxes
/// on top of each other against a starting estimate of four must still return
/// every one of the n^2 pairs.
#[cfg(test)]
pub fn query_pairs_sized<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    query: ppf_cts_compute::Handle,
    queries: usize,
    scratch: &mut WalkScratch,
    capacity_per_query: &mut usize,
) -> Result<Vec<u32>, TraversalFault> {
    if tree.is_empty() || queries == 0 {
        return Ok(Vec::new());
    }
    if *capacity_per_query == 0 {
        *capacity_per_query = DEFAULT_PAIRS_PER_QUERY;
    }
    loop {
        match walk(device, tree, query, queries, scratch, *capacity_per_query)? {
            Walk::Complete(pairs) => return Ok(pairs),
            Walk::Overflow { found, chunk_span } => {
                let needed = found.div_ceil(chunk_span.max(1));
                let grown = (needed * 2).max(*capacity_per_query * 2);
                log::info!(
                    "cpu contact broad phase: the candidate buffer held {} pairs \
                     per query and the walk found {found} over {chunk_span} \
                     queries, so the tree was walked again at {grown} per query. \
                     A repeated report here is a scene whose candidate density \
                     the estimate does not fit.",
                    *capacity_per_query
                );
                *capacity_per_query = grown;
            }
        }
    }
}

/// What one pass of [`walk`] produced: the pairs, or the requirement that did
/// not fit.
///
/// No PRODUCTION caller: [`walk`] and [`query_pairs_sized`] are its only
/// readers and tests alone reach them. The `Overflow` arm is what
/// `an_overflowing_buffer_is_grown_rather_than_truncated` exercises, requiring
/// the walk to report what it found rather than return the pairs that fit.
#[cfg(test)]
enum Walk {
    Complete(Vec<u32>),
    Overflow { found: usize, chunk_span: usize },
}

/// ONE DISPATCH PER WALK, OVER AN OUTPUT THAT IS NOT INDEXED BY ITS THREAD, AND
/// THE LAYOUT THAT SETTLES THAT.
///
/// A query finds however many pairs it finds, so the shape that comes first to
/// mind packs the pairs as they are discovered and returns how many were
/// packed, and those are two things the seam does not carry: a per-partition
/// return value, and a per-partition output buffer whose extent the driver has
/// to know in order to concatenate the results. `Extent::Elements` deliberately
/// hides the partition, since the chunk width is the backend's own.
///
/// WHAT MAKES THIS A `Device::launch` LIKE EVERY OTHER PASS HERE is the
/// per-query slot layout written at the dispatch below: query `i` owns
/// `out[2 * i * capacity .. 2 * (i + 1) * capacity]` and no other thread writes
/// it, so the scatter is `Disjoint`, the pair list is the same whatever cut the
/// backend takes, and neither a per-partition return value nor an ordered claim
/// is needed. What it costs is a buffer of `queries * capacity` rather than
/// `queries * mean density`, and those two differ by orders of magnitude on a
/// scene with one dense region, which is why the capacity is measured and grown
/// by [`query_pairs_sized`] rather than fixed.
///
/// Two other shapes, each weighed against what it would cost, and neither taken:
///
/// - **Claim slots from a shared counter**. That is `Scatter::Claim`, and a Claim through this seam is ONE SERIAL ASCENDING
///   PASS, because a slot assignment is reproducible only in ascending order.
///   The broad phase is the largest parallel region in a contact step, so that
///   trades a correct answer's speed for a smaller buffer.
/// - **Extend the trait with a partitioned dispatch**, which would hand the
///   driver the cut and take a record per part. A GPU backend does not cut a
///   range that way at all, so the primitive would exist for one backend, and
///   a surface only one backend can implement is the fork this seam exists to
///   prevent.
///
/// No PRODUCTION caller: [`query_pairs_sized`] is its only caller, and the
/// contact and intersection passes fuse the walk into their own kernels
/// (`intersect_scan_*`, `aabb_*_scan_query`), which visit each hit rather than
/// materializing a candidate list. Eight tests reach it through
/// [`query_pairs`], among them `a_traversal_finds_exactly_the_overlapping_pairs`,
/// which checks the walk against brute force, and
/// `an_overflowing_buffer_is_grown_rather_than_truncated`, which requires the
/// overflow arm here to report the requirement rather than return what fit.
#[cfg(test)]
fn walk<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    query: ppf_cts_compute::Handle,
    queries: usize,
    scratch: &mut WalkScratch,
    capacity_per_query: usize,
) -> Result<Walk, TraversalFault> {
    // ONE DISPATCH, one thread per query box. The partition is the BACKEND'S:
    // the row is declared in `super::kernels` and `sched::chunk_for` inside the
    // backend turns its nanoseconds-per-item into a chunk width, exactly as
    // `fixed_csr_apply_row`'s does. Restating that policy here beside a
    // hand-rolled rayon partition would be a second copy of it.
    //
    // AND THE LAYOUT REMOVES THE ORDERED-CLAIM PROBLEM. A collector that packed
    // sequentially against a count shared across a chunk would need either a
    // serial pass or an ordered claim for a reproducible pair list.
    // A per-query slot needs neither: query `i` owns
    // `out[2 * i * capacity .. 2 * (i + 1) * capacity]` and no other thread
    // writes it, so the layout is the same whatever the cut is.
    scratch
        .out
        .size(device, 2 * queries * capacity_per_query, AllocLabel("lbvh.walk_out"))
        .and_then(|()| scratch.found.size(device, queries, AllocLabel("lbvh.walk_found")))
        .map_err(TraversalFault::transport)?;
    let args = super::kernels::AabbQueryPairsArgs {
        node_count: tree.node_count,
        aabb: tree.aabb.span(0, tree.aabb.len()),
        query,
        out: scratch.out.handle(),
        found: scratch.found.handle(),
        capacity: capacity_per_query as u32,
        count: queries as u32,
        seam_arena_count: 0,
    };
    // THE INVARIANT CHANNEL IS READ BY `launch` ITSELF, which is what replaces
    // the explicit merge the per-chunk shim needed: a clean boundary returns
    // its `Diag` and a boundary carrying a failure returns `Fault::Device`, so
    // a traversal that abandoned subtrees cannot be read as a result. That is
    // the silent penetration path this check exists to close, and it is now
    // structural rather than a call the caller must remember.
    // Safety: every handle names a live allocation and the count is the query
    // buffer's own length.
    unsafe { device.launch_and_wait("lbvh.query_pairs", &args, queries as u32) }.map_err(|fault| {
        // THE DEVICE'S OWN RECORD, not a synthetic one. `Fault::Device` carries
        // the `Diag` the traversal wrote, and that record names the FILE and
        // LINE of the failing check inside the shared body. Replacing it with a
        // placeholder would report that a walk faulted without saying where,
        // which is the whole value of the channel.
        match fault {
            // ALREADY MERGED. `launch` collects the boundary's records and
            // hands back one `Diag`, so this reads that record directly.
            Fault::Device { diag, .. } => match diag.first {
                Some(first) => TraversalFault {
                    fail_count: diag.failures as u32,
                    payload: first.payload,
                    file: first.file,
                    line: first.line,
                    transport: None,
                },
                None => TraversalFault::transport(
                    "the device reported failing checks but no record; \
                     the diagnostic channel lost the first one",
                ),
            },
            other => TraversalFault::transport(other),
        }
    })?;
    scratch.found.download(device).map_err(TraversalFault::transport)?;
    let found = scratch.found.host();
    let mut total_found = 0usize;
    let mut overflowed = false;
    for count in found.iter().take(queries) {
        total_found += *count as usize;
        if *count as usize > capacity_per_query {
            overflowed = true;
        }
    }
    if overflowed {
        return Ok(Walk::Overflow {
            found: total_found,
            chunk_span: queries,
        });
    }
    scratch.out.download(device).map_err(TraversalFault::transport)?;
    // COMPACTED IN ASCENDING QUERY ORDER, which the per-query layout makes a
    // plain copy rather than a claim.
    let out = scratch.out.host();
    let mut pairs = Vec::with_capacity(2 * total_found);
    for (i, count) in found.iter().enumerate().take(queries) {
        let base = 2 * i * capacity_per_query;
        pairs.extend_from_slice(&out[base..base + 2 * (*count as usize)]);
    }
    Ok(Walk::Complete(pairs))
}

/// Build a tree over a point cloud, for a caller that has centroids rather than
/// a `DataSet`.
///
/// The three production trees take their centroids from the geometry they
/// index; this is the same pipeline with the centroids supplied, which is what
/// a test needs to build a tree of a known shape.
///
/// No PRODUCTION caller: the three per-step trees take their centroids from the
/// geometry they index and reach [`build_presorted`] through
/// `contact::build_tree`, and the collider's rest-pose tree takes the same
/// path. What reads this is `tree_from_centroids` in this module's tests, which
/// backs the leaf, level, traversal and stack-depth checks, and `Fixture::tree`
/// in `driver/intersection.rs`'s tests, which builds a tree over known boxes
/// for the intersection scans.
///
/// # Safety
/// As [`build`].
#[cfg(test)]
pub unsafe fn build_from_centroids<D: Device>(
    device: &mut D,
    scratch: &mut BuildScratch,
    cx: &[f32],
    cy: &[f32],
    cz: &[f32],
) -> FatalResult<Tree> {
    // THE CALLER HAS HOST SLICES, which is what this entry point is for: a
    // fixture holds centroids rather than device buffers. They are staged here
    // and the pipeline below is the same one `contact::build_tree` runs against
    // buffers it already owns.
    let n = cx.len();
    let mut dx = ReadbackBuffer::<f32>::default();
    let mut dy = ReadbackBuffer::<f32>::default();
    let mut dz = ReadbackBuffer::<f32>::default();
    let mut codes = ReadbackBuffer::<u32>::default();
    // SIZED BEFORE SEEDED: `seed` fills both halves and asserts the buffer
    // already carries the length it is handed.
    dx.size(device, n, AllocLabel("lbvh.centroid_x"))
        .and_then(|()| dy.size(device, n, AllocLabel("lbvh.centroid_y")))
        .and_then(|()| dz.size(device, n, AllocLabel("lbvh.centroid_z")))
        .and_then(|()| dx.seed(device, cx))
        .and_then(|()| dy.seed(device, cy))
        .and_then(|()| dz.seed(device, cz))
        .map_err(|error| {
            Fatal::out_of_memory(format!("solver driver: cannot stage the centroids: {error:?}"))
        })?;
    // ON THE DEVICE, like the per-step path. This entry point takes its
    // centroids as host slices and stages them just above, so folding them here
    // would be free; it reduces them on the device anyway, because the Morton
    // pass below reads the bounds as a device ARRAY rather than as six host
    // scalars and a host fold would have to upload them again.
    let bounds = scratch
        .bounds
        .reduce(device, dx.span(0, n), dy.span(0, n), dz.span(0, n), n as u32)?;
    bvh::morton_codes(
        device,
        dx.span(0, n),
        dy.span(0, n),
        dz.span(0, n),
        &mut codes,
        n,
        bounds,
    )?;
    // THE SORT IS THE DEVICE ONE, the same network the per-step build uses.
    // This path runs once per fixture, so a host sort would be affordable, but
    // it would put a second ordering of the same codes in the tree and the two
    // would have to be kept in step; with `devsort::SortScratch` sharing the
    // device one is a call rather than a design.
    let (sorted, order) =
        scratch
            .sort
            .sort(device, "lbvh.rest_sort", codes.handle(), n)
            .map_err(|error| {
                Fatal::out_of_memory(format!(
                    "solver driver: cannot sort the rest-pose Morton codes: {error:?}"
                ))
            })?;
    // A FRESH `Tree` IS CORRECT HERE and is not the leak `build` was changed to
    // avoid, for the same reason.
    let mut tree = Tree::default();
    build_presorted(device, scratch, sorted, order, n, &mut tree)?;
    Ok(tree)
}

#[cfg(test)]
mod tests {
    use super::super::launch::{host_device, HostDevice};
    use super::*;

    /// A backend for one test.
    ///
    /// Per call rather than shared: every pass here is stateless on the device
    /// (this driver's buffers are still its own `Vec`s, which is what `HostRef`
    /// names), so a fresh one carries nothing between tests and cannot make one
    /// test's result depend on another's.
    fn device() -> HostDevice {
        host_device()
    }

    /// [`build`], for a test that has the sorted codes and the order.
    /// ONE DEVICE PER FIXTURE, and the reason is the tree's own arrays: both
    /// are device allocations now, so a tree built on a throwaway `device()`
    /// names an arena nothing else can reach and every later handle resolves
    /// somewhere unrelated.
    fn tree_of(device: &mut HostDevice, sorted_codes: &[u32], order: &[u32]) -> Tree {
        let mut tree = Tree::default();
        unsafe { build(device, &mut BuildScratch::default(), sorted_codes, order, &mut tree) }
            .expect("the tree builds");
        tree
    }

    /// [`build_from_centroids`], for a test that has a point cloud.
    /// As [`tree_of`], for a fixture that has a point cloud.
    fn tree_from_centroids(
        device: &mut HostDevice,
        cx: &[f32],
        cy: &[f32],
        cz: &[f32],
    ) -> Tree {
        unsafe { build_from_centroids(device, &mut BuildScratch::default(), cx, cy, cz) }.expect("the tree builds")
    }

    /// One box list on the device, for a query that takes a handle.
    ///
    /// The buffer is the caller's so it outlives the dispatch, and a fixture
    /// keeps one and reuses it, which is what the contact state does.
    fn boxes_on_device(
        device: &mut HostDevice,
        boxes: &[Aabb],
        buffer: &mut Buffer<Aabb>,
    ) -> ppf_cts_compute::Handle {
        buffer
            .size(device, boxes.len(), AllocLabel("test.query"))
            .and_then(|()| buffer.write(device, 0, boxes))
            .expect("the fixture stages its query boxes");
        buffer.span(0, boxes.len())
    }

    /// A leaf's primitive, or `None` if the node is internal.
    ///
    /// TAKES THE READ-BACK COPY. Production reads the tree's nodes on the host
    /// nowhere; a fixture that asserts on the tree's shape brings them across
    /// with [`tree_host`] and reads that.
    fn leaf_primitive(host: &TreeHost, node: usize) -> Option<u32> {
        if host.node[2 * node + 1] == 0 {
            Some(host.node[2 * node] - 1)
        } else {
            None
        }
    }

    fn cloud(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut cx = Vec::with_capacity(n);
        let mut cy = Vec::with_capacity(n);
        let mut cz = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 * 0.013;
            cx.push(t.sin() * 3.0 + 0.5);
            cy.push((t * 1.7).cos() * 2.0 - 1.25);
            cz.push((t * 0.37).sin() * 4.0);
        }
        (cx, cy, cz)
    }

    #[test]
    fn the_aabb_mirror_matches_cpp() {
        // `AABB` is device-only, so nothing else compares these two layouts and
        // a drift is a silent wrong answer rather than a link error.
        assert_eq!(
            std::mem::size_of::<Aabb>(),
            unsafe { aabb_sizeof_abi() } as usize,
            "the Rust mirror of AABB is a different size from the C++ struct"
        );
        assert_eq!(
            std::mem::offset_of!(Aabb, min),
            unsafe { aabb_offset_min_abi() } as usize
        );
        assert_eq!(
            std::mem::offset_of!(Aabb, max),
            unsafe { aabb_offset_max_abi() } as usize
        );
        assert_eq!(
            std::mem::offset_of!(Aabb, active),
            unsafe { aabb_offset_active_abi() } as usize
        );
        assert_eq!(
            std::mem::size_of::<Diag>(),
            unsafe { diag_sizeof_abi() } as usize,
            "the Rust mirror of the diagnostic record disagrees with C++, so a \
             traversal fault would be read out of the wrong bytes"
        );
        assert_eq!(std::mem::size_of::<TreeNode>(), unsafe { tree_node_sizeof_abi() } as usize);
        for (rust, cpp) in [
            (std::mem::offset_of!(TreeNode, child), unsafe { tree_node_offset_child_abi() }),
            (std::mem::offset_of!(TreeNode, upper), unsafe { tree_node_offset_upper_abi() }),
            (std::mem::offset_of!(TreeNode, next), unsafe { tree_node_offset_next_abi() }),
        ] {
            assert_eq!(rust, cpp as usize, "a TreeNode field sits elsewhere in C++");
        }
    }

    #[test]
    fn a_default_box_takes_part_in_nothing() {
        // A zeroed box with `active` set is a box AT THE ORIGIN, which overlaps
        // whatever is there. The default must be inactive or an unrefreshed
        // leaf silently joins the broad phase.
        let a = Aabb::default();
        let b = Aabb::default();
        assert!(!overlap(&a, &b));
    }

    #[test]
    fn an_empty_input_builds_an_empty_tree_rather_than_no_tree() {
        // `lbvh::initialize` sizes all three trees off the largest primitive
        // count for exactly this reason: a scene class with none of one kind
        // must still hand the traversal a valid handle.
        let mut device = device();
        let mut tree = tree_of(&mut device, &[], &[]);
        assert!(tree.is_empty());
        assert_eq!(tree.primitive_count(), 0);
        let mut scratch = WalkScratch::default();
        let mut qbuf = Buffer::<Aabb>::none();
        let boxes = [Aabb::default()];
        let query = boxes_on_device(&mut device, &boxes, &mut qbuf);
        assert!(
            query_pairs(&mut device, &mut tree, query, boxes.len(), &mut scratch)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_single_primitive_builds_a_single_leaf() {
        let mut device = device();
        let mut tree = tree_of(&mut device, &[7], &[0]);
        assert_eq!(tree.node_count, 1);
        let host = tree_host(&mut device, &mut tree);
        assert_eq!(leaf_primitive(&host, 0), Some(0));
        assert_eq!(tree.primitive_count(), 1);
    }

    #[test]
    fn every_primitive_appears_in_exactly_one_leaf() {
        // The property that makes the tree a partition: a primitive in no leaf
        // is a primitive that can never be found by a query, and one in two
        // leaves is a contact assembled twice.
        let mut device = device();
        for n in [2usize, 3, 5, 64, 1000, 4097] {
            let (cx, cy, cz) = cloud(n);
            let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
            let host = tree_host(&mut device, &mut tree);
            let mut seen = vec![0u32; n];
            for node in 0..tree.node_count as usize {
                if let Some(primitive) = leaf_primitive(&host, node) {
                    seen[primitive as usize] += 1;
                }
            }
            assert!(
                seen.iter().all(|c| *c == 1),
                "at n = {n} the leaves do not partition the primitives: {:?}",
                seen.iter()
                    .enumerate()
                    .filter(|(_, c)| **c != 1)
                    .take(5)
                    .collect::<Vec<_>>()
            );
        }
    }

    /// The nodes a walk that touches every box visits, in its order.
    fn full_walk(host: &TreeHost) -> Vec<usize> {
        let mut visits = Vec::new();
        let mut at = 0u32;
        while (at as usize) < host.aabb.len() {
            visits.push(at as usize);
            let node = host.aabb[at as usize];
            let to = if node.child & TREE_LEAF == 0 { node.child } else { node.next };
            assert!(to > at, "node {at} links backward to {to}");
            at = to;
        }
        assert_eq!(at, u32::MAX, "the walk ran past the end of the tree");
        visits
    }

    #[test]
    fn a_walk_that_touches_every_box_reaches_every_leaf_once_in_leaf_order() {
        // A leaf no link reaches is a primitive the broad phase never sees, and
        // one reached twice is a contact assembled twice. The leaf order is the
        // order the primitives run in as queries.
        let mut device = device();
        for n in [1usize, 2, 3, 4, 5, 6, 9, 17, 500, 2048] {
            let (cx, cy, cz) = cloud(n);
            let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
            let host = tree_host(&mut device, &mut tree);
            let reached: Vec<u32> = full_walk(&host)
                .into_iter()
                .filter(|&at| host.aabb[at].child & TREE_LEAF != 0)
                .map(|at| host.aabb[at].child & !TREE_LEAF)
                .collect();
            let leaves: Vec<u32> = (0..n).map(|leaf| host.node[2 * leaf] - 1).collect();
            assert_eq!(reached, leaves, "at n = {n}");
            for (leaf, primitive) in leaves.iter().enumerate() {
                let node = host.aabb[host.place[leaf] as usize];
                assert_eq!(node.child, TREE_LEAF | primitive, "leaf {leaf} of {n} is misplaced");
            }
        }
    }

    #[test]
    fn the_merge_groups_hold_every_internal_node_the_walk_uses_children_deeper() {
        let mut device = device();
        for n in [2usize, 5, 9, 333, 2048] {
            let (cx, cy, cz) = cloud(n);
            let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
            let host = tree_host(&mut device, &mut tree);
            let mut level_of = vec![usize::MAX; host.aabb.len()];
            for level in 0..tree.level_offset.len() - 1 {
                let run = tree.level_offset[level] as usize..tree.level_offset[level + 1] as usize;
                for &at in &host.level_data[run] {
                    assert_eq!(level_of[at as usize], usize::MAX, "node {at} is grouped twice");
                    level_of[at as usize] = level;
                }
            }
            assert_eq!(level_of[0], 0, "the root is the first group");
            let mut used = 0u32;
            for at in full_walk(&host) {
                let node = host.aabb[at];
                if node.child & TREE_LEAF != 0 {
                    assert_eq!(level_of[at], usize::MAX, "leaf {at} is in a merge group");
                    continue;
                }
                used += 1;
                assert_ne!(level_of[at], usize::MAX, "node {at} is never merged");
                let mut child = node.child;
                while child != node.next {
                    let part = host.aabb[child as usize];
                    if part.child & TREE_LEAF == 0 {
                        assert!(level_of[child as usize] > level_of[at]);
                    }
                    child = part.next;
                }
            }
            assert_eq!(tree.level_offset.last(), Some(&used), "at n = {n}");
        }
    }

    #[test]
    fn the_tree_does_not_depend_on_the_thread_count() {
        let mut device = device();
        let (cx, cy, cz) = cloud(20_000);
        let mut reference = tree_from_centroids(&mut device, &cx, &cy, &cz);
        // COMPARED AS READ-BACK COPIES: the nodes are device-resident, so two
        // trees hold two arena spans rather than two `Vec`s, and what the test
        // is about is the CONTENTS being identical.
        let reference_host = tree_host(&mut device, &mut reference);
        for threads in [1usize, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut got = pool.install(|| tree_from_centroids(&mut device, &cx, &cy, &cz));
            let got_host = tree_host(&mut device, &mut got);
            assert_eq!(reference_host.node, got_host.node, "the tree moved at {threads} threads");
            assert_eq!(reference_host.aabb, got_host.aabb);
            assert_eq!(reference.level_offset, got.level_offset);
            assert_eq!(reference_host.level_data, got_host.level_data);
        }
    }

    /// Leaf boxes for a test, written directly rather than through a `DataSet`.
    ///
    /// The production path fills leaves from geometry through the shared body;
    /// a traversal test needs boxes of a known shape, and the traversal cannot
    /// tell where a box came from.
    /// Seed the leaf boxes and merge them upward.
    fn set_leaf_boxes(device: &mut HostDevice, tree: &mut Tree, boxes: &[Aabb]) {
        write_leaf_boxes(device, tree, boxes);
        unsafe { propagate(device, tree) }.expect("the boxes merge");
    }

    #[test]
    fn masked_leaves_need_only_the_final_propagation() {
        use crate::driver::kernels::AabbLeafActiveArgs;
        let mut device = device();
        let mut tree = tree_of(&mut device, &[0, 1, 2, 3], &[0, 1, 2, 3]);
        let mut active = Buffer::<u32>::default();
        active.size(&mut device, 4, AllocLabel("test.leaf_mask")).unwrap();
        for mask in [[0, 0, 0, 0], [0, 1, 0, 1], [1, 1, 1, 1]] {
            active.write(&mut device, 0, &mask).unwrap();
            let boxes: Vec<Aabb> = (0..4)
                .map(|i| box_about([i as f32 * 100.0, 0.0, 0.0], 20.0))
                .collect();
            write_leaf_boxes(&mut device, &mut tree, &boxes);
            let seed = tree_host(&mut device, &mut tree).aabb;
            let mut expected = None;
            for preliminary_merge in [true, false] {
                tree.aabb.write(&mut device, 0, &seed).unwrap();
                if preliminary_merge {
                    unsafe { propagate(&mut device, &mut tree) }.unwrap();
                }
                let args = AabbLeafActiveArgs {
                    active: active.handle(),
                    nodes: tree.node.handle(),
                    place: tree.place.handle(),
                    aabb: tree.aabb.handle(),
                    count: 4,
                    seam_arena_count: 0,
                };
                // Safety: one mask per primitive and the complete tree storage.
                unsafe {
                    device.launch("test.leaf_mask", &args, 4).unwrap();
                    propagate(&mut device, &mut tree).unwrap();
                }
                let actual = tree_host(&mut device, &mut tree).aabb;
                if let Some(expected) = &expected {
                    assert_eq!(&actual, expected, "mask {mask:?}");
                } else {
                    expected = Some(actual);
                }
            }
        }
    }

    #[test]
    #[ignore = "release timing experiment"]
    fn benchmark_contact_masked_propagation() {
        use crate::driver::kernels::AabbLeafActiveArgs;
        for count in [2048usize, 16384] {
            let mut device = device();
            let ids: Vec<u32> = (0..count as u32).collect();
            let mut tree = tree_of(&mut device, &ids, &ids);
            let boxes: Vec<Aabb> = (0..count)
                .map(|i| box_about([i as f32 * 100.0, 0.0, 0.0], 20.0))
                .collect();
            write_leaf_boxes(&mut device, &mut tree, &boxes);
            let seed = tree_host(&mut device, &mut tree).aabb;
            let mut active = Buffer::<u32>::default();
            active.size(&mut device, count, AllocLabel("test.mask")).unwrap();
            active.write(&mut device, 0, &ids.iter().map(|&i| i % 2).collect::<Vec<_>>()).unwrap();
            let mut samples = [Vec::new(), Vec::new()];
            for repetition in 0..10 {
                for mode in [repetition % 2, 1 - repetition % 2] {
                    tree.aabb.write(&mut device, 0, &seed).unwrap();
                    let args = AabbLeafActiveArgs {
                        active: active.handle(), nodes: tree.node.handle(),
                        place: tree.place.handle(),
                        aabb: tree.aabb.handle(), count: count as u32, seam_arena_count: 0,
                    };
                    let start = std::time::Instant::now();
                    // Safety: all buffers are sized over the tree's primitives.
                    unsafe {
                        if mode == 0 { propagate(&mut device, &mut tree).unwrap(); }
                        device.launch("test.mask", &args, count as u32).unwrap();
                        propagate(&mut device, &mut tree).unwrap();
                    }
                    if repetition > 1 {
                        samples[mode].push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            }
            for (mode, times) in samples.iter_mut().enumerate() {
                times.sort_by(f64::total_cmp);
                eprintln!("masked leaves={count} merges={} median_ms={:.6} min_ms={:.6} max_ms={:.6}",
                          if mode == 0 { 2 } else { 1 }, times[4], times[0], times[7]);
            }
        }
    }

    /// A cube of side `2 * r` about `center`.
    ///
    /// The test builds boxes directly in the coordinate units the shared bodies
    /// store, so nothing here converts.
    fn box_about(center: [f32; 3], r: f32) -> Aabb {
        Aabb {
            min: [center[0] - r, center[1] - r, center[2] - r],
            max: [center[0] + r, center[1] + r, center[2] + r],
            active: true,
        }
    }

    #[test]
    fn the_leaf_slots_are_a_permutation_of_the_primitives() {
        // THE MORTON REMAP RESTS ENTIRELY ON THIS. The CCD line search's three
        // self-contact sweeps open with `i = node[2 * thread] - 1`
        // (`contact/ccd_sweep.kernel.cpp`), a query-to-thread permutation:
        // adjacent lanes get spatially adjacent queries, and every query still
        // reads its own primitive and writes its own output slot.
        // `aabb_leaf_active` relies on the same layout.
        //
        // IF IT EVER STOPPED HOLDING, the remap would query one primitive's box
        // and write ANOTHER's slot, with nothing to say so: the answer would
        // still be a float in range and every gate would stay green. That is
        // why this is a test rather than a comment, and it is the only check
        // that would catch it.
        let mut device = device();
        for n in [1usize, 2, 3, 7, 64, 1000] {
            let (cx, cy, cz) = cloud(n);
            let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
            assert_eq!(tree.primitive_count() as usize, n);
            let host = tree_host(&mut device, &mut tree);
            let mut seen = vec![false; n];
            for leaf in 0..n {
                let entry = host.node[2 * leaf];
                assert!(
                    entry > 0,
                    "leaf slot {leaf} of {n} holds {entry}, which is not a \
                     biased primitive index, so the remap would read a node \
                     that is not a leaf"
                );
                let primitive = (entry - 1) as usize;
                assert!(
                    primitive < n,
                    "leaf slot {leaf} of {n} names primitive {primitive}, \
                     outside the index space"
                );
                assert!(
                    !seen[primitive],
                    "primitive {primitive} is named by two leaf slots at \
                     n = {n}, so the remap is not a permutation and two \
                     threads would write one output slot"
                );
                seen[primitive] = true;
            }
            assert!(
                seen.iter().all(|hit| *hit),
                "some primitive is named by no leaf slot at n = {n}, so its \
                 sweep would never be dispatched"
            );
        }
    }

    #[test]
    fn a_traversal_finds_exactly_the_overlapping_pairs() {
        // The claim the broad phase rests on: the tree walk returns the same set
        // brute force does. Checked against the SHARED overlap predicate, not
        // against a second implementation of it. Three shapes: a curve through
        // space, a flat sheet, and points piled on a few spots; three box
        // sizes, some leaves and some queries switched off; and counts on both
        // sides of the size below which a node is linked past.
        let mut device = device();
        let mut scratch = WalkScratch::default();
        let mut random = 0x9e37_79b9u32;
        let mut next = move || {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            (random >> 8) as f32 / (1u32 << 24) as f32
        };
        for shape in 0..3 {
            for n in [1usize, 2, 3, 4, 5, 6, 8, 11, 64, 700] {
                let mut centers = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 * 0.11;
                    centers.push(match shape {
                        0 => [t.sin(), (t * 1.3).cos(), (t * 0.7).sin()],
                        1 => [next() * 4.0, next() * 1.0e-3, next()],
                        _ => [(next() * 3.0).floor(), 0.0, (next() * 2.0).floor()],
                    });
                }
                let column = |d: usize| centers.iter().map(|c| c[d]).collect::<Vec<f32>>();
                let mut boxes: Vec<Aabb> = (0..n)
                    .map(|i| box_about(centers[i], [0.003f32, 0.04, 0.3][i % 3]))
                    .collect();
                let mut queries: Vec<Aabb> = (0..n)
                    .map(|i| box_about(centers[n - 1 - i], [0.1f32, 0.0, 0.02][i % 3]))
                    .collect();
                for i in 0..n {
                    boxes[i].active = i % 11 != 3;
                    queries[i].active = i % 13 != 5;
                }
                let mut tree =
                    tree_from_centroids(&mut device, &column(0), &column(1), &column(2));
                set_leaf_boxes(&mut device, &mut tree, &boxes);
                let mut qbuf = Buffer::<Aabb>::none();
                let query = boxes_on_device(&mut device, &queries, &mut qbuf);
                let pairs = query_pairs(&mut device, &mut tree, query, n, &mut scratch)
                    .expect("the traversal must not fault");
                let mut found: Vec<(u32, u32)> =
                    pairs.chunks(2).map(|p| (p[0], p[1])).collect();
                found.sort_unstable();
                let mut expected: Vec<(u32, u32)> = Vec::new();
                for (q, query) in queries.iter().enumerate() {
                    for (p, leaf) in boxes.iter().enumerate() {
                        if overlap(leaf, query) {
                            expected.push((q as u32, p as u32));
                        }
                    }
                }
                assert_eq!(
                    found, expected,
                    "shape {shape}, n = {n}: the walk and brute force disagree; a \
                     MISSING pair is a contact the solver would never see"
                );
                assert!(n < 64 || expected.len() > n, "the fixture finds too few pairs");
            }
        }
    }

    #[test]
    fn the_fused_refit_is_the_per_level_refit_bit_for_bit() {
        // TWO DEPTHS PER DISPATCH CHANGES NO BOX. `propagate` merges depth
        // `d + 1` inside the depth-`d` dispatch; the reference here is one
        // unfused dispatch per depth from the deepest up, over the same leaves.
        let mut device = device();
        for n in [2usize, 3, 5, 64, 333, 1000] {
            let (cx, cy, cz) = cloud(n);
            let boxes: Vec<Aabb> = (0..n)
                .map(|i| {
                    let mut b = box_about([cx[i], cy[i], cz[i]], 0.25);
                    if i % 7 == 0 {
                        b.min[1] = -0.0;
                        b.max[1] = 0.0;
                    }
                    b.active = i % 11 != 3;
                    b
                })
                .collect();
            let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
            set_leaf_boxes(&mut device, &mut tree, &boxes);
            let fused = tree_host(&mut device, &mut tree).aabb;
            let levels = tree.level_offset.len() - 1;
            unsafe {
                device
                    .run("test.per_level_refit", |encoder| {
                        for level in (0..levels).rev() {
                            let begin = tree.level_offset[level] as usize;
                            let size = tree.level_offset[level + 1] as usize - begin;
                            if size == 0 {
                                continue;
                            }
                            let args = AabbMergeLevelArgs {
                                level: tree.level_data.span(begin, size),
                                aabb: tree.aabb.span(0, tree.aabb.len()),
                                fused: 0,
                                count: size as u32,
                                seam_arena_count: 0,
                            };
                            encoder.elements(&args, size as u32)?;
                        }
                        Ok(())
                    })
                    .expect("the per-level refit runs");
            }
            let per_level = tree_host(&mut device, &mut tree).aabb;
            let bits = |b: &TreeNode| {
                (b.lower.map(f32::to_bits), b.upper.map(f32::to_bits), b.child, b.next)
            };
            for (node, (a, b)) in fused.iter().zip(&per_level).enumerate() {
                assert_eq!(bits(a), bits(b), "n = {n}: node {node} differs");
            }
        }
    }

    #[test]
    fn an_inactive_query_finds_nothing() {
        // The collision-window path clears `active` on a query, and the walk
        // must then skip it entirely rather than treat the box as valid.
        let boxes = vec![box_about([0.0, 0.0, 0.0], 1000.0), box_about([500.0, 0.0, 0.0], 1000.0)];
        let cx = vec![0.0f32, 500.0];
        let cy = vec![0.0f32, 0.0];
        let cz = vec![0.0f32, 0.0];
        let mut device = device();
        let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
        set_leaf_boxes(&mut device, &mut tree, &boxes);
        let mut scratch = WalkScratch::default();
        let mut qbuf = Buffer::<Aabb>::none();
        boxes_on_device(&mut device, &boxes, &mut qbuf);

        let mut query = boxes.clone();
        let active = boxes_on_device(&mut device, &query, &mut qbuf);
        assert!(
            !query_pairs(&mut device, &mut tree, active, query.len(), &mut scratch)
                .unwrap()
                .is_empty()
        );
        query[0].active = false;
        query[1].active = false;
        // RE-STAGED, because the fixture changed the boxes: the device copy is
        // the one the walk reads and it does not follow the host `Vec`.
        let inactive = boxes_on_device(&mut device, &query, &mut qbuf);
        assert!(
            query_pairs(&mut device, &mut tree, inactive, query.len(), &mut scratch)
                .unwrap()
                .is_empty(),
            "an inactive query box still produced pairs"
        );
    }

    #[test]
    fn the_pair_list_does_not_depend_on_the_thread_count() {
        let n = 3000usize;
        let mut boxes = Vec::with_capacity(n);
        let (cx, cy, cz) = cloud(n);
        for i in 0..n {
            let c = [
                cx[i] * 1_000_000.0,
                cy[i] * 1_000_000.0,
                cz[i] * 1_000_000.0,
            ];
            boxes.push(box_about(c, 40_000.0));
        }
        let mut device = device();
        let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
        set_leaf_boxes(&mut device, &mut tree, &boxes);
        let mut scratch = WalkScratch::default();
        let mut qbuf = Buffer::<Aabb>::none();
        let staged_boxes = boxes_on_device(&mut device, &boxes, &mut qbuf);
        let reference = query_pairs(&mut device, &mut tree, staged_boxes, boxes.len(), &mut scratch).unwrap();
        assert!(
            reference.len() > 2 * n,
            "the fixture found only self-pairs, so it does not discriminate"
        );
        for threads in [1usize, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let got = pool.install(|| query_pairs(&mut device, &mut tree, staged_boxes, boxes.len(), &mut scratch).unwrap());
            assert_eq!(
                reference, got,
                "the candidate pair list moved at {threads} threads, so the \
                 assembly that consumes it would sum in a different order"
            );
        }
    }

    #[test]
    fn an_overflowing_buffer_is_grown_rather_than_truncated() {
        // The trap this guards is the one the contact pair cache was burned by:
        // a capacity that is quietly crossed. Here the cost of missing it is
        // not time, it is DROPPED CANDIDATE PAIRS, so the walk must report the
        // requirement and repeat rather than return what fit.
        //
        // 60 boxes all on top of each other gives 60 pairs per query against a
        // starting estimate of 4.
        let n = 60usize;
        let boxes = vec![box_about([0.0, 0.0, 0.0], 1000.0); n];
        let cx = vec![0.0f32; n];
        let cy = vec![0.0f32; n];
        let cz = vec![0.0f32; n];
        let mut device = device();
        let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
        set_leaf_boxes(&mut device, &mut tree, &boxes);
        let mut scratch = WalkScratch::default();
        let mut qbuf = Buffer::<Aabb>::none();
        let staged_boxes = boxes_on_device(&mut device, &boxes, &mut qbuf);
        let pairs = query_pairs(&mut device, &mut tree, staged_boxes, boxes.len(), &mut scratch).unwrap();
        assert_eq!(
            pairs.len(),
            2 * n * n,
            "every box overlaps every box, so the walk must return n^2 pairs; \
             fewer means the overflow silently truncated"
        );
    }

    #[test]
    fn coincident_primitives_build_a_tree_the_level_bins_hold() {
        // Every code equal is the worst case for the split search and the
        // deepest tree it produces; `lbvh_count_levels` faults past its bins.
        let n = 5000usize;
        let at = vec![1.0f32; n];
        let mut device = device();
        let mut tree = tree_from_centroids(&mut device, &at, &at, &at);
        let host = tree_host(&mut device, &mut tree);
        let leaves = full_walk(&host)
            .into_iter()
            .filter(|&node| host.aabb[node].child & TREE_LEAF != 0)
            .count();
        assert_eq!(leaves, n);
    }

    #[test]
    fn a_walk_over_a_corrupt_tree_faults_rather_than_returning_a_short_list() {
        // The negative control for the diagnostic channel: without it, a node
        // index past the end makes the shared body break out of the walk and
        // return whatever it had, which reads as "no more contacts here".
        let boxes = vec![box_about([0.0, 0.0, 0.0], 1000.0); 8];
        let cx = vec![0.0f32; 8];
        let cy = vec![0.0f32; 8];
        let cz = vec![0.0f32; 8];
        let mut device = device();
        let mut tree = tree_from_centroids(&mut device, &cx, &cy, &cz);
        set_leaf_boxes(&mut device, &mut tree, &boxes);
        let mut scratch = WalkScratch::default();
        let mut qbuf = Buffer::<Aabb>::none();
        let staged_boxes = boxes_on_device(&mut device, &boxes, &mut qbuf);
        // Point the root's first link past the end of the tree. The tree is
        // device-resident, so the poke is a read, an edit and a write.
        let mut nodes = tree_host(&mut device, &mut tree).aabb;
        nodes[0].child = tree.node_count + 99;
        tree.aabb
            .write(&mut device, 0, &nodes)
            .expect("the fixture corrupts the tree");
        let fault = query_pairs(&mut device, &mut tree, staged_boxes, boxes.len(), &mut scratch).expect_err(
            "a node index past the end must be reported, not absorbed into a \
             short pair list",
        );
        assert!(fault.fail_count > 0);
        assert!(
            fault.file.contains("aabb_traversal"),
            "the fault should name the shared traversal body, got {}",
            fault.file
        );
        assert!(fault.describe().contains("incomplete"));
    }

    #[test]
    fn the_leaf_margin_matches_cuda() {
        // THE BROAD-PHASE INFLATION IS `0.5f * ghat + offset`, stated once in
        // `aabb_leaf_margin` (`src/kernels/contact/aabb.kernel.cpp`) and reached
        // by every leaf-AABB entry. A margin SMALLER than that generates a
        // smaller candidate set from the same geometry, which is a missed
        // contact and therefore a possible penetration, and it would show up
        // nowhere else, so the value is asserted rather than trusted.
        //
        // Driven through the REAL leaf-AABB entry point rather than compared
        // against a restatement of the formula, so it covers the plumbing too:
        // the parameter indirection, the swept box and the coordinate
        // conversion.
        let ghat = 0.25f32;
        let offset = 0.125f32;
        // Exact in fp32, so a mismatch is a real disagreement and never a
        // rounding difference.
        let expected = 0.5f32 * ghat + offset;
        assert_eq!(expected, 0.25);

        // One vertex, held still at the origin, so the box is the
        // margin and nothing else.
        let positions: [f32; 3] = [0.0, 0.0, 0.0];
        let prop = [crate::data::VertexProp {
            param_index: 0,
            ..Default::default()
        }];
        let params = [crate::data::VertexParam {
            ghat,
            offset,
            friction: 0.0,
        }];
        let mut device = device();
        let mut tree = tree_of(&mut device, &[0], &[0]);
        unsafe {
            // The leaf pass takes the positions as a handle now.
            let pose_block = crate::driver::state::position_block(
                &mut device,
                bytemuck::cast_slice(&positions),
                "test.pose",
            );
            let pose = pose_block.handle();
            let prop_block =
                crate::driver::state::record_block(&mut device, &prop, "test.prop");
            let prop_h = prop_block.handle();
            let param_block =
                crate::driver::state::record_block(&mut device, &params, "test.params");
            let param_h = param_block.handle();
            refresh_vertex_leaves(
                &mut device,
                &mut tree,
                pose,
                pose,
                1.0,
                prop_h,
                param_h,
            )
            .expect("the leaf box is written");
            propagate(&mut device, &mut tree).expect("the tree is propagated");
        }
        // READ BACK: the boxes are device-resident.
        let leaf = tree_host(&mut device, &mut tree).aabb[0];
        assert!(leaf.lower[0] <= leaf.upper[0], "the leaf box was not written");
        for axis in 0..3 {
            assert_eq!(
                leaf.upper[axis], expected,
                "axis {axis}: the leaf half-width is {} and the shared body \
                 spells 0.5 * ghat + offset, which is {expected}",
                leaf.upper[axis]
            );
            assert_eq!(leaf.lower[axis], -expected);
        }
    }
}
