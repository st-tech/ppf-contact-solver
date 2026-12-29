// File: fluid_sim/blocks.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The octree on the device: built there, from requests found there.
//!
//! `fluid_tree.kernel.cpp` says how a block gets its number. The host reads one
//! thing back, how many blocks each level splits, to size the tables.

use ppf_cts_compute::{AllocLabel, Buffer, Device, Fault, Handle};

use super::super::devsort::SortScratch;
use super::super::kernels::{
    FluidBlockFillArgs, FluidBlockSidesArgs, FluidSplitAskArgs, FluidSplitFlagArgs,
    FluidSplitKeepArgs,
};
use super::super::scan::ScanScratch;

/// The coarsest level a tree may have: a key holds ten bits an axis.
pub const TOP_LIMIT: u32 = 10;
const LEVELS: usize = TOP_LIMIT as usize + 2;

#[derive(Debug, Default)]
pub struct Blocks {
    /// The domain is one cube of 2^top finest blocks a side.
    pub top: u32,
    pub leaves: u32,
    pub nodes: u32,
    /// The inner nodes of each level that has any, finest first: first node, count.
    pub inner: Vec<(u32, u32)>,
    pub level: Buffer<u32>,
    pub coord: Buffer<u32>,
    pub parent: Buffer<u32>,
    pub child: Buffer<u32>,
    pub around: Buffer<u32>,
    pub next: Buffer<u32>,
    pub side_kind: Buffer<u32>,
    pub side_node: Buffer<u32>,
    split: Buffer<u32>,
    offset: Buffer<u32>,
    splits: Buffer<u32>,
    first_leaf: Buffer<u32>,
    first_inner: Buffer<u32>,
    asked: Buffer<u32>,
    flag: Buffer<u32>,
    sort: SortScratch,
    scan: ScanScratch,
}

impl Blocks {
    /// The number of the root, which is the last one.
    pub fn root(&self) -> u32 {
        self.nodes - 1
    }

    /// Build the coarsest tree that has a block at every place `request` names,
    /// a level and a key each; past the first `mixed` they are all of level 0.
    /// `Ok(false)` when it needs more than `max_leaves`, which leaves the tables
    /// unusable.
    ///
    /// # Safety
    /// `request` must name `2 * requests` live words.
    pub unsafe fn build<D: Device>(
        &mut self,
        device: &mut D,
        top: u32,
        request: Handle,
        requests: u32,
        mixed: u32,
        max_leaves: u32,
    ) -> Result<bool, Fault> {
        assert!(top <= TOP_LIMIT, "a tree of {top} levels does not fit its keys");
        // A split block adds seven leaves, so no level can split more than this.
        let most = max_leaves / 7 + 1;
        let mut room = [0u32; LEVELS];
        let mut offset = [0u32; LEVELS];
        let mut held = 0;
        for level in 1..=top as usize {
            room[level] = most.min(1u32 << (3 * (top - level as u32)));
            offset[level] = held;
            held += room[level];
        }
        let widest = 8 * room.iter().max().unwrap() + requests;
        let label = AllocLabel("fluid.tree");
        self.split.size(device, held as usize + 1, label)?;
        self.offset.size(device, LEVELS, label)?;
        self.splits.size(device, LEVELS, label)?;
        self.first_leaf.size(device, LEVELS, label)?;
        self.first_inner.size(device, LEVELS, label)?;
        self.asked.size(device, widest as usize + 1, label)?;
        self.flag.size(device, widest as usize + 1, label)?;
        self.offset.write(device, 0, &offset)?;
        self.splits.write(device, 0, &[0; LEVELS])?;

        for level in 1..=top {
            let below_slots = 8 * room[level as usize - 1];
            // Only level 1 is asked by a level 0 request.
            let slots = below_slots + if level == 1 { requests } else { mixed };
            if slots == 0 {
                continue;
            }
            let ask = FluidSplitAskArgs {
                split: self.split.handle(),
                offset: self.offset.handle(),
                splits: self.splits.handle(),
                request,
                asked: self.asked.handle(),
                top,
                level,
                below_slots,
                count: slots,
                seam_arena_count: 0,
            };
            device.launch("fluid.tree", &ask, slots)?;
            // A key here has three bits a level above, and one more sets NONE apart.
            let bits = 3 * (top - level) + 1;
            let (sorted, _) = self.sort.sort_low(
                device, "fluid.tree", self.asked.handle(), slots as usize, bits,
            )?;
            let flag = FluidSplitFlagArgs {
                sorted,
                flag: self.flag.handle(),
                count: slots,
                seam_arena_count: 0,
            };
            device.launch("fluid.tree", &flag, slots)?;
            self.scan.exclusive(device, "fluid.tree", self.flag.handle(), slots)?;
            let keep = FluidSplitKeepArgs {
                sorted,
                flag: self.flag.handle(),
                split: self.split.handle(),
                splits: self.splits.handle(),
                level,
                at: offset[level as usize],
                room: room[level as usize],
                total: slots,
                count: slots + 1,
                seam_arena_count: 0,
            };
            device.launch("fluid.tree", &keep, slots + 1)?;
        }

        let mut splits = [0u32; LEVELS];
        self.splits.read(device, 0, &mut splits)?;
        if (0..LEVELS).any(|level| splits[level] > room[level]) {
            return Ok(false);
        }
        let blocks = |level: usize| if level == top as usize { 1 } else { 8 * splits[level + 1] };
        let mut first_leaf = [0u32; LEVELS];
        let mut first_inner = [0u32; LEVELS];
        let mut at = 0;
        for level in 0..=top as usize {
            first_leaf[level] = at;
            at += blocks(level) - splits[level];
        }
        let leaves = at;
        if leaves > max_leaves {
            return Ok(false);
        }
        self.inner.clear();
        for level in 1..=top as usize {
            first_inner[level] = at;
            if splits[level] > 0 {
                self.inner.push((at, splits[level]));
            }
            at += splits[level];
        }
        (self.top, self.leaves, self.nodes) = (top, leaves, at);
        self.first_leaf.write(device, 0, &first_leaf)?;
        self.first_inner.write(device, 0, &first_inner)?;

        let nodes = self.nodes as usize;
        self.level.size(device, nodes, label)?;
        self.coord.size(device, 3 * nodes, label)?;
        self.parent.size(device, nodes, label)?;
        self.child.size(device, 8 * nodes, label)?;
        self.around.size(device, 27 * nodes, label)?;
        self.next.size(device, nodes, label)?;
        self.side_kind.size(device, 6 * leaves as usize, label)?;
        self.side_node.size(device, 24 * leaves as usize, label)?;
        for level in 0..=top {
            let slots = blocks(level as usize);
            if slots == 0 {
                continue;
            }
            let fill = FluidBlockFillArgs {
                split: self.split.handle(),
                offset: self.offset.handle(),
                splits: self.splits.handle(),
                first_leaf: self.first_leaf.handle(),
                first_inner: self.first_inner.handle(),
                level_of: self.level.handle(),
                coord: self.coord.handle(),
                parent: self.parent.handle(),
                child: self.child.handle(),
                around: self.around.handle(),
                next: self.next.handle(),
                top,
                level,
                count: slots,
                seam_arena_count: 0,
            };
            device.launch("fluid.tree", &fill, slots)?;
        }
        let sides = FluidBlockSidesArgs {
            level_of: self.level.handle(),
            coord: self.coord.handle(),
            parent: self.parent.handle(),
            child: self.child.handle(),
            around: self.around.handle(),
            side_kind: self.side_kind.handle(),
            side_node: self.side_node.handle(),
            leaves,
            top,
            count: leaves,
            seam_arena_count: 0,
        };
        device.launch("fluid.tree", &sides, leaves)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::meter::Meter;
    use super::super::tree::{Domain, Place, Tree, NONE};
    use super::*;

    fn key(at: [u32; 3]) -> u32 {
        (0..30).map(|bit| (at[bit % 3] >> (bit / 3) & 1) << bit).sum()
    }

    fn build(top: u32, wanted: &[Place], max_leaves: u32) -> Option<(Blocks, Tables)> {
        let mut device = Meter::new();
        let mut request = Buffer::<u32>::default();
        let words: Vec<u32> = wanted.iter().flat_map(|&(l, at)| [l, key(at)]).collect();
        request.size(&mut device, words.len() + 1, AllocLabel("test")).unwrap();
        request.write(&mut device, 0, &words).unwrap();
        let mut blocks = Blocks::default();
        // Safety: `request` holds two words a place.
        let fits = unsafe {
            blocks.build(
                &mut device, top, request.handle(), wanted.len() as u32, wanted.len() as u32,
                max_leaves,
            )
        };
        if !fits.unwrap() {
            return None;
        }
        let mut read = |buffer: &Buffer<u32>, len: u32| {
            let mut out = vec![0; len as usize];
            buffer.read(&mut device, 0, &mut out).unwrap();
            out
        };
        let (n, l) = (blocks.nodes, blocks.leaves);
        let tables = Tables {
            level: read(&blocks.level, n),
            coord: read(&blocks.coord, 3 * n),
            next: read(&blocks.next, n),
            links: vec![
                (1, read(&blocks.parent, n)),
                (8, read(&blocks.child, 8 * n)),
                (27, read(&blocks.around, 27 * n)),
                (24, read(&blocks.side_node, 24 * l)),
            ],
            side_kind: read(&blocks.side_kind, 6 * l),
        };
        Some((blocks, tables))
    }

    struct Tables {
        level: Vec<u32>,
        coord: Vec<u32>,
        next: Vec<u32>,
        links: Vec<(usize, Vec<u32>)>,
        side_kind: Vec<u32>,
    }

    /// Every block and every link of the device's tree is the host oracle's, up
    /// to the numbering.
    #[test]
    fn the_device_tree_is_the_host_tree() {
        let scattered: Vec<Place> = (0..60u32)
            .map(|i| {
                let level = i % 3;
                let side = 64 >> level;
                (level, [i * 37 % side, i * i * 11 % side, i * 23 % side])
            })
            .collect();
        for (top, wanted) in [
            (0, vec![]),
            (4, vec![(0, [0, 0, 0])]),
            (5, vec![(0, [21, 13, 30]), (0, [31, 31, 31]), (2, [7, 3, 1])]),
            (6, scattered),
        ] {
            let oracle = Tree::build(Domain { top, roots: [1; 3] }, &wanted);
            let (blocks, got) = build(top, &wanted, 1 << 16).unwrap();
            let nodes = blocks.nodes as usize;
            assert_eq!((blocks.leaves as usize, nodes), (oracle.leaves, oracle.level.len()));
            let place = |level: &[u32], coord: &[u32], n: usize| {
                (level[n], [coord[3 * n], coord[3 * n + 1], coord[3 * n + 2]])
            };
            let named = |level: &[u32], coord: &[u32], n: u32| {
                (n != NONE).then(|| place(level, coord, n as usize))
            };
            let numbers: std::collections::HashMap<Place, usize> =
                (0..nodes).map(|n| (place(&oracle.level, &oracle.coord, n), n)).collect();
            assert_eq!(numbers.len(), nodes);
            for n in 0..nodes {
                let m = numbers[&place(&got.level, &got.coord, n)];
                assert_eq!(n < blocks.leaves as usize, m < oracle.leaves);
                let theirs = [&oracle.parent, &oracle.child, &oracle.around, &oracle.side_node];
                for ((width, mine), theirs) in got.links.iter().zip(theirs) {
                    if n * width >= mine.len() {
                        continue;
                    }
                    for k in 0..*width {
                        assert_eq!(
                            named(&got.level, &got.coord, mine[width * n + k]),
                            named(&oracle.level, &oracle.coord, theirs[width * m + k]),
                            "link {k} of {width} at {:?}",
                            place(&got.level, &got.coord, n)
                        );
                    }
                }
                if n < blocks.leaves as usize {
                    assert_eq!(got.side_kind[6 * n..6 * n + 6], oracle.side_kind[6 * m..6 * m + 6]);
                }
            }
            // A walk that enters every block meets each once, in the oracle's order.
            let child = &got.links[1].1;
            let mut at = blocks.root();
            for &expected in &oracle.order {
                assert_eq!(
                    place(&got.level, &got.coord, at as usize),
                    place(&oracle.level, &oracle.coord, expected as usize)
                );
                at = if at < blocks.leaves { got.next[at as usize] } else { child[8 * at as usize] };
            }
            assert_eq!(at, NONE);
        }
    }

    #[test]
    fn a_tree_past_its_budget_is_refused() {
        let wanted = [(0, [0, 0, 0]), (0, [31, 31, 31])];
        let needed = Tree::build(Domain { top: 5, roots: [1; 3] }, &wanted).leaves as u32;
        assert!(build(5, &wanted, needed).is_some());
        assert!(build(5, &wanted, needed - 1).is_none());
    }
}
