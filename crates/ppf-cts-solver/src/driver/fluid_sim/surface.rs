// File: fluid_sim/surface.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The solver's surfaces on the fluid grid: the faces their triangles block, and
//! the transfers between those faces and the vertices. All of it on the device,
//! from the solver's own buffers.

use ppf_cts_compute::{encode_zero, AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

use super::super::kernels::*;
use super::super::scan::ScanScratch;
use super::blocks::Blocks;
use super::CELLS;

/// The most passes the averaging takes, enough for edges a fifth of a cell.
const MOST_PASSES: u32 = 40;

/// How wide the averaging is, as the mean square distance it carries a velocity,
/// in cells' squares: half a cell's square along each direction of the sheet. The
/// grid meets the sheet once a cell, and of what repeats every cell this leaves
/// 5e-5. At half the width the mesh and the grid beat: one pressure everywhere
/// pushed neighbors a fifth apart, at this one 5 parts in 100.
const MEAN_SQUARE_REACH: f32 = 1.0;

fn minus(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn square(a: [f32; 3]) -> f32 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

/// Where the grid's corner is and how large its finest cell is.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub origin: [f32; 3],
    pub cell: f32,
}

/// What the friction needs beside the grid, in SI units; `viscosity` is the air's over
/// its density, `scale` as in the pressure's `Medium`.
#[derive(Clone, Copy, Debug)]
pub struct Friction {
    pub unit: f32,
    pub dt: f32,
    pub viscosity: f32,
    pub scale: f32,
}

#[derive(Debug, Default)]
pub struct Surface {
    pub triangles: u32,
    pub vertices: u32,
    /// The first of them are the solver's. The rest are walls, which never move.
    pub free_triangles: u32,
    pub free_vertices: u32,
    pub triangle: Buffer<u32>,
    pub(super) corner_offset: Buffer<u32>,
    pub(super) corner_index: Buffer<u32>,
    pub pose: Buffer<f32>,
    /// The pose the last step saw.
    pub past: Buffer<f32>,
    /// The velocity expected at the step's end, before the air's push.
    pub velocity: Buffer<f32>,
    /// Inverse mass, 0 for a vertex the air cannot move.
    pub give: Buffer<f32>,
    /// The inverse of the mass with the air that goes with the surface, six values a
    /// vertex, and what meeting that air changed its velocity by.
    pub inverse: Buffer<f32>,
    pub lead: Buffer<f32>,
    beside: Buffer<f32>,
    rub: Buffer<f32>,
    carried: Buffer<f32>,
    /// What the air changed the velocity by.
    pub change: Buffer<f32>,

    pub hits: u32,
    pub faces: u32,
    pub(super) pairs: Buffer<u32>,
    pair_triangle: Buffer<u32>,
    pair_node: Buffer<u32>,
    pub(super) hit_offset: Buffer<u32>,
    hit_key: Buffer<u32>,
    pub hit_triangle: Buffer<u32>,
    pub hit_place: Buffer<f32>,
    hit_face: Buffer<u32>,
    pub(super) hit_share: Buffer<f32>,
    /// Over the cells: the crossings each owns, for the cut alone. The sweep after
    /// it keeps in them which crossing each cell follows, twice, plus its side.
    owned: Buffer<u32>,
    cursor: Buffer<u32>,
    pub(super) run: Buffer<u32>,
    face_offset: Buffer<u32>,
    pub(super) face_record: Buffer<u32>,
    pub word: Buffer<u32>,
    pub cut: Buffer<u32>,
    pub cut_face: Buffer<u32>,
    /// Whether a cell is in a pocket that no mesh closes, over the cells, and for each
    /// cut cell's faces where in the speeds it reads. Without such a cell `tight` is
    /// false and neither is read.
    pub closed: Buffer<u32>,
    cut_side: Buffer<u32>,
    pub tight: bool,
    pub(super) node_cut: Buffer<u32>,
    pub near_sheet: Buffer<u32>,
    /// The last cut's, which the trace back through the last step reads.
    pub old_word: Buffer<u32>,
    pub old_near: Buffer<u32>,
    push: Buffer<f32>,
    corner: Buffer<f32>,
    /// The area a triangle takes from each corner in a pass, one over a vertex's
    /// own area, and the passes.
    weight: Buffer<f32>,
    inverse_area: Buffer<f32>,
    passes: u32,
    /// Each triangle's area a corner, and the passes it takes to reach far enough at
    /// the finest cell.
    sizes: Vec<(f32, f32)>,
    mean: Buffer<f32>,
    smooth: [Buffer<f32>; 2],
    scan: ScanScratch,
}

impl Surface {
    /// Take the triangles, by the surface's own vertex numbers. Those of the walls
    /// follow the rest, and so do their vertices, which are at `walls`.
    pub fn install(
        &mut self,
        device: &mut impl Device,
        triangles: &[[u32; 3]],
        free_triangles: usize,
        free_vertices: usize,
        walls: &[[f32; 3]],
    ) -> Result<(), Fault> {
        let label = AllocLabel("fluid.surface");
        let vertices = free_vertices + walls.len();
        self.free_triangles = free_triangles as u32;
        self.free_vertices = free_vertices as u32;
        self.triangles = triangles.len() as u32;
        self.vertices = vertices as u32;
        let flat: Vec<u32> = triangles.iter().flatten().copied().collect();
        let mut offset = vec![0u32; vertices + 1];
        for &v in &flat {
            offset[v as usize + 1] += 1;
        }
        for v in 0..vertices {
            offset[v + 1] += offset[v];
        }
        let mut at = offset.clone();
        let mut index = vec![0u32; flat.len()];
        for (corner, &v) in flat.iter().enumerate() {
            index[at[v as usize] as usize] = corner as u32;
            at[v as usize] += 1;
        }
        self.triangle.size(device, flat.len().max(1), label)?;
        self.triangle.write(device, 0, &flat)?;
        self.corner_offset.size(device, vertices + 1, label)?;
        self.corner_offset.write(device, 0, &offset)?;
        self.corner_index.size(device, index.len().max(1), label)?;
        self.corner_index.write(device, 0, &index)?;
        for buffer in [&mut self.pose, &mut self.past, &mut self.velocity, &mut self.change] {
            buffer.size(device, (3 * vertices).max(1), label)?;
        }
        self.give.size(device, vertices.max(1), label)?;
        self.inverse.size(device, (6 * vertices).max(1), label)?;
        device.fill_zero(self.inverse.handle(), 4 * self.inverse.len())?;
        self.lead.size(device, (3 * vertices).max(1), label)?;
        self.carried.size(device, (9 * vertices).max(1), label)?;
        self.corner.size(device, (9 * triangles.len()).max(1), label)?;
        self.mean.size(device, (3 * triangles.len()).max(1), label)?;
        self.weight.size(device, triangles.len().max(1), label)?;
        self.inverse_area.size(device, vertices.max(1), label)?;
        for buffer in &mut self.smooth {
            buffer.size(device, (3 * vertices).max(1), label)?;
        }
        if walls.is_empty() {
            return Ok(());
        }
        // What the steps read of a wall's vertices and never write.
        let at = 3 * free_vertices;
        let still = vec![0.0f32; 3 * walls.len()];
        for buffer in [&mut self.pose, &mut self.past] {
            buffer.write(device, at, walls.as_flattened())?;
        }
        let [one, other] = &mut self.smooth;
        for buffer in [&mut self.velocity, &mut self.change, one, other] {
            buffer.write(device, at, &still)?;
        }
        self.give.write(device, free_vertices, &still[..walls.len()])
    }

    /// Say how the mesh is averaged where it meets cells of `cell`, from its
    /// triangles at rest.
    pub fn average_over(
        &mut self,
        device: &mut impl Device,
        triangles: &[[u32; 3]],
        rest: &[[f32; 3]],
        cell: f32,
    ) -> Result<(), Fault> {
        let reach = MEAN_SQUARE_REACH * cell * cell;
        let mut own = vec![0.0f32; rest.len()];
        self.sizes = triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| rest[v as usize]);
                let (u, v, w) = (minus(b, a), minus(c, a), minus(c, b));
                let n = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                let area = square(n).sqrt() / 6.0;
                for &v in t {
                    own[v as usize] += area;
                }
                // A pass takes two thirds of a corner's weight one edge away.
                let step = 2.0 / 9.0 * (square(u) + square(v) + square(w));
                (area, if step > 0.0 { reach / step } else { 0.0 })
            })
            .collect();
        let inverse: Vec<f32> =
            own.iter().map(|&area| if area > 0.0 { area.recip() } else { 0.0 }).collect();
        self.inverse_area.write(device, 0, &inverse)?;
        self.average_by(device, 1.0)
    }

    /// Average over `times` the square the finest cell asks for.
    pub fn average_by(&mut self, device: &mut impl Device, times: f32) -> Result<(), Fault> {
        let most = times * self.sizes.iter().map(|&(_, wanted)| wanted).fold(0.0, f32::max);
        self.passes = (most.ceil() as u32).min(MOST_PASSES);
        let passes = self.passes.max(1) as f32;
        let weight: Vec<f32> = self
            .sizes
            .iter()
            .map(|&(area, wanted)| area * (times * wanted / passes).min(1.0))
            .collect();
        self.weight.write(device, 0, &weight)
    }

    /// Find the faces the surface blocks on `blocks`, from `pose`.
    ///
    /// # Safety
    /// `blocks` must hold a built tree.
    pub unsafe fn cut<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        frame: Frame,
    ) -> Result<(), Fault> {
        const REGION: &str = "fluid.cut";
        let label = AllocLabel("fluid.cut");
        let cells = CELLS * blocks.leaves;
        std::mem::swap(&mut self.word, &mut self.old_word);
        std::mem::swap(&mut self.near_sheet, &mut self.old_near);
        let [origin_x, origin_y, origin_z] = frame.origin;
        let cell = frame.cell;
        self.pairs.size(device, self.triangles as usize + 1, label)?;
        self.owned.size(device, cells as usize + 1, label)?;
        self.cursor.size(device, cells as usize + 1, label)?;
        self.face_offset.size(device, cells as usize + 1, label)?;
        self.word.size(device, cells as usize, label)?;
        self.cut.size(device, cells as usize + 1, label)?;
        self.node_cut.size(device, blocks.nodes as usize, label)?;
        self.near_sheet.size(device, blocks.nodes as usize, label)?;

        launch!(device, REGION, self.triangles, FluidPairCountArgs {
            triangle: self.triangle.handle(), pose: self.pose.handle(),
            level: blocks.level.handle(), coord: blocks.coord.handle(),
            child: blocks.child.handle(), next: blocks.next.handle(),
            pairs: self.pairs.handle(), root: blocks.root(), leaves: blocks.leaves,
            origin_x, origin_y, origin_z, cell,
        });
        let pairs = if self.triangles == 0 {
            0
        } else {
            self.scan.exclusive(device, REGION, self.pairs.handle(), self.triangles)?;
            self.pairs.read_one(device, self.triangles as usize)?
        };
        // A scan of none still has to leave its total.
        let some = pairs.max(1);
        self.scan.size(device, some.max(cells))?;
        self.pair_triangle.size(device, pairs as usize + 1, label)?;
        self.pair_node.size(device, pairs as usize + 1, label)?;
        self.hit_offset.size(device, some as usize + 1, label)?;
        device.run(REGION, |e| {
            encode_zero(e, self.hit_offset.handle(), 4)?;
            encode!(e, self.triangles, FluidPairFillArgs {
                triangle: self.triangle.handle(), pose: self.pose.handle(),
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                child: blocks.child.handle(), next: blocks.next.handle(),
                pairs: self.pairs.handle(), pair_triangle: self.pair_triangle.handle(),
                pair_node: self.pair_node.handle(), root: blocks.root(), leaves: blocks.leaves,
                origin_x, origin_y, origin_z, cell,
            });
            encode!(e, pairs, FluidHitCountArgs {
                triangle: self.triangle.handle(), pose: self.pose.handle(),
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), pair_triangle: self.pair_triangle.handle(),
                pair_node: self.pair_node.handle(), hits: self.hit_offset.handle(),
                origin_x, origin_y, origin_z, cell,
            });
            self.scan.encode_exclusive(e, self.hit_offset.handle(), some)
        })?;
        self.hits = self.hit_offset.read_one(device, some as usize)?;
        let hits = self.hits as usize + 1;
        self.hit_key.size(device, 2 * hits, label)?;
        self.hit_triangle.size(device, hits, label)?;
        self.hit_place.size(device, 3 * hits, label)?;
        self.hit_face.size(device, hits, label)?;
        self.hit_share.size(device, hits, label)?;
        self.run.size(device, hits, label)?;
        device.run(REGION, |e| {
            encode_zero(e, self.owned.handle(), 4 * (cells as usize + 1))?;
            encode_zero(e, self.cursor.handle(), 4 * cells as usize)?;
            encode_zero(e, self.node_cut.handle(), 4 * blocks.nodes as usize)?;
            encode!(e, pairs, FluidHitFillArgs {
                triangle: self.triangle.handle(), pose: self.pose.handle(),
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(),
                pair_triangle: self.pair_triangle.handle(), pair_node: self.pair_node.handle(),
                hits: self.hit_offset.handle(), hit_key: self.hit_key.handle(),
                hit_triangle: self.hit_triangle.handle(), hit_place: self.hit_place.handle(),
                owned: self.owned.handle(), origin_x, origin_y, origin_z, cell,
            });
            self.scan.encode_exclusive(e, self.owned.handle(), cells)?;
            encode!(e, self.hits, FluidHitClaimArgs {
                hit_key: self.hit_key.handle(), owned: self.owned.handle(),
                cursor: self.cursor.handle(), run: self.run.handle(),
            });
            encode!(e, cells, FluidRunSortArgs {
                hit_key: self.hit_key.handle(), owned: self.owned.handle(),
                run: self.run.handle(), faces: self.face_offset.handle(),
            });
            self.scan.encode_exclusive(e, self.face_offset.handle(), cells)
        })?;
        self.faces = self.face_offset.read_one(device, cells as usize)?;
        let faces = self.faces as usize + 1;
        self.face_record.size(device, 4 * faces, label)?;
        self.push.size(device, 2 * faces, label)?;
        // A face touches two cells, or five where the level changes.
        self.cut_face.size(device, 30 * faces, label)?;
        device.run(REGION, |e| {
            encode!(e, cells, FluidFaceFillArgs {
                hit_key: self.hit_key.handle(), owned: self.owned.handle(),
                run: self.run.handle(), faces: self.face_offset.handle(),
                face_record: self.face_record.handle(), hit_face: self.hit_face.handle(),
                hit_share: self.hit_share.handle(),
            });
            encode!(e, cells, FluidMarkCellArgs {
                coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), faces: self.face_offset.handle(),
                face_record: self.face_record.handle(), word: self.word.handle(),
                cut: self.cut.handle(),
            });
            self.scan.encode_exclusive(e, self.cut.handle(), cells)?;
            encode!(e, cells, FluidCutFillArgs {
                coord: blocks.coord.handle(), side_kind: blocks.side_kind.handle(),
                side_node: blocks.side_node.handle(), faces: self.face_offset.handle(),
                face_record: self.face_record.handle(), word: self.word.handle(),
                cut: self.cut.handle(), parent: blocks.parent.handle(),
                cut_face: self.cut_face.handle(), node_cut: self.node_cut.handle(),
            });
            encode!(e, blocks.nodes, FluidNodeNearArgs {
                parent: blocks.parent.handle(), coord: blocks.coord.handle(),
                around: blocks.around.handle(), node_cut: self.node_cut.handle(),
                near_sheet: self.near_sheet.handle(),
            });
            Ok(())
        })?;
        Ok(())
    }

    /// Give every cell the surface may have passed over since `past` the crossing it
    /// follows. No vertex moved further than `drift` finest cells, and no cell got
    /// smaller by more than that.
    ///
    /// # Safety
    /// [`Self::cut`] must have run on `blocks`.
    pub unsafe fn sweep<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        frame: Frame,
        drift: f32,
    ) -> Result<(), Fault> {
        const REGION: &str = "fluid.sweep";
        let cells = CELLS * blocks.leaves;
        let [origin_x, origin_y, origin_z] = frame.origin;
        let size = frame.cell;
        launch!(device, REGION, cells, FluidGuideFirstArgs {
            level: blocks.level.handle(), coord: blocks.coord.handle(),
            side_kind: blocks.side_kind.handle(),
            word: self.word.handle(), cut: self.cut.handle(), cut_face: self.cut_face.handle(),
            face_record: self.face_record.handle(), run: self.run.handle(),
            hit_triangle: self.hit_triangle.handle(), hit_place: self.hit_place.handle(),
            triangle: self.triangle.handle(), pose: self.pose.handle(),
            guide: self.owned.handle(),
            origin_x, origin_y, origin_z, size,
        });
        // A cut cell is within one cell of the sheet; each pass goes one further.
        for _ in 1..(drift.min(64.0).ceil() as u32 * 2).max(1) {
            launch!(device, REGION, cells, FluidGuidePassArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                word: self.word.handle(), near_sheet: self.near_sheet.handle(),
                hit_triangle: self.hit_triangle.handle(), hit_place: self.hit_place.handle(),
                triangle: self.triangle.handle(), pose: self.pose.handle(),
                guide: self.owned.handle(), next: self.cursor.handle(),
                origin_x, origin_y, origin_z, size, far: (drift > 8.0) as u32,
            });
            std::mem::swap(&mut self.owned, &mut self.cursor);
        }
        Ok(())
    }

    /// Over the cells, what [`Self::sweep`] left there.
    pub fn guide(&self) -> Handle {
        self.owned.handle()
    }

    /// Say which cells are in a pocket that no mesh closes: `pocket` is each cell's, and
    /// `part_of` is 0 for such a one of `pockets`. `tight` is whether there is any.
    ///
    /// # Safety
    /// The surface must be cut on `blocks`, and the handles name their values.
    pub unsafe fn close<D: Device>(
        &mut self, device: &mut D, blocks: &Blocks, pocket: Handle, part_of: Handle,
        pockets: u32, tight: bool,
    ) -> Result<(), Fault> {
        let label = AllocLabel("fluid.surface");
        let cells = CELLS * blocks.leaves;
        self.tight = tight;
        self.closed.size(device, if tight { cells as usize } else { 1 }, label)?;
        if !tight {
            return Ok(());
        }
        self.cut_side.size(device, self.cut_face.len(), label)?;
        launch!(device, "fluid.surface", cells, FluidSideCloseArgs {
            pocket, part_of, word: self.word.handle(), cut: self.cut.handle(),
            cut_face: self.cut_face.handle(), closed: self.closed.handle(),
            cut_side: self.cut_side.handle(), pockets, faces: self.faces,
        });
        Ok(())
    }

    /// Room for `rows` more of the faces' tables, those of the cut cells kept: a buffer
    /// that grows is cleared. `spare` holds them meanwhile.
    pub fn more_rows(
        &mut self, device: &mut impl Device, rows: usize, spare: &mut Buffer<u32>,
    ) -> Result<(), Fault> {
        let label = AllocLabel("fluid.surface");
        for (table, wanted) in [(&mut self.cut_face, true), (&mut self.cut_side, self.tight)] {
            if !wanted {
                continue;
            }
            if 6 * rows > table.handle().allocated as usize {
                let held = table.len();
                spare.size(device, held, label)?;
                spare.copy_from(device, table)?;
                table.size(device, 6 * rows, label)?;
                device.copy(table.handle(), 0, spare.handle(), 0, 4 * held)?;
            } else {
                table.size(device, 6 * rows, label)?;
            }
        }
        Ok(())
    }

    /// Where a cut cell finds the speed through each of its blocked faces.
    pub fn cut_side(&self) -> Handle {
        if self.tight { self.cut_side.handle() } else { self.cut_face.handle() }
    }

    /// The room the faces' speeds take.
    pub fn speeds(&self) -> usize {
        2 * self.faces as usize + 1
    }

    /// Each blocked face's speed along its axis, from the vertices' `velocity`.
    pub unsafe fn encode_gather(
        &self,
        e: &mut dyn Encoder,
        velocity: Handle,
        speed: Handle,
    ) -> Result<(), Fault> {
        self.encode_gather_as(e, velocity, speed, false)
    }

    /// How far each blocked face gives under a push of one on every face, no two
    /// pushes cancelling: the most the faces' row of the coupling can add up to.
    /// It goes through `change`, the push staying in [`Self::push`].
    pub unsafe fn encode_give(
        &self,
        e: &mut dyn Encoder,
        blocks: &Blocks,
        x: Handle,
        scale: f32,
        speed: Handle,
    ) -> Result<(), Fault> {
        self.encode_push(e, blocks, x, true, scale)?;
        self.encode_gather_as(e, self.change.handle(), speed, true)
    }

    unsafe fn encode_gather_as(
        &self,
        e: &mut dyn Encoder,
        velocity: Handle,
        speed: Handle,
        unit: bool,
    ) -> Result<(), Fault> {
        let mut velocity = velocity;
        for pass in 0..self.passes as usize {
            encode!(e, self.free_triangles, FluidMeanTriangleArgs {
                triangle: self.triangle.handle(), weight: self.weight.handle(), velocity,
                mean: self.mean.handle(),
            });
            let next = self.smooth[pass % 2].handle();
            encode!(e, self.free_vertices, FluidMeanVertexArgs {
                corner_offset: self.corner_offset.handle(),
                corner_index: self.corner_index.handle(), weight: self.weight.handle(),
                inverse_area: self.inverse_area.handle(), mean: self.mean.handle(), velocity,
                next,
            });
            velocity = next;
        }
        encode!(e, self.faces, FluidFaceGatherArgs {
            face_record: self.face_record.handle(), run: self.run.handle(),
            hit_triangle: self.hit_triangle.handle(), hit_place: self.hit_place.handle(),
            hit_share: self.hit_share.handle(), triangle: self.triangle.handle(),
            pose: self.pose.handle(), velocity, speed, unit: unit as u32,
        });
        if self.tight && !unit {
            encode!(e, self.faces, FluidFaceWholeArgs {
                face_record: self.face_record.handle(), run: self.run.handle(),
                hit_triangle: self.hit_triangle.handle(), hit_place: self.hit_place.handle(),
                hit_share: self.hit_share.handle(), triangle: self.triangle.handle(),
                velocity, speed, faces: self.faces,
            });
        }
        Ok(())
    }

    /// What the pressure `x` changes the vertices' velocity by, into `change`.
    /// With `unit` every face is pushed by one instead, for [`Self::encode_give`].
    pub unsafe fn encode_push(
        &self,
        e: &mut dyn Encoder,
        blocks: &Blocks,
        x: Handle,
        unit: bool,
        scale: f32,
    ) -> Result<(), Fault> {
        let tight = self.tight && !unit;
        if tight {
            encode!(e, self.faces, FluidFaceSplitArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                face_record: self.face_record.handle(), closed: self.closed.handle(), x,
                push: self.push.handle(), faces: self.faces,
            });
        } else {
            encode!(e, self.faces, FluidFaceJumpArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                face_record: self.face_record.handle(), x, push: self.push.handle(),
                unit: unit as u32,
            });
        }
        encode!(e, self.free_triangles, FluidTrianglePushArgs {
            pairs: self.pairs.handle(), hits: self.hit_offset.handle(),
            hit_key: self.hit_key.handle(), hit_face: self.hit_face.handle(),
            hit_place: self.hit_place.handle(), hit_share: self.hit_share.handle(),
            triangle: self.triangle.handle(), pose: self.pose.handle(),
            push: self.push.handle(), corner: self.corner.handle(), unit: unit as u32,
        });
        if tight {
            encode!(e, self.free_triangles, FluidTriangleWholeArgs {
                pairs: self.pairs.handle(), hits: self.hit_offset.handle(),
                hit_key: self.hit_key.handle(), hit_face: self.hit_face.handle(),
                hit_place: self.hit_place.handle(), hit_share: self.hit_share.handle(),
                push: self.push.handle(), corner: self.corner.handle(), faces: self.faces,
            });
        }
        let force = self.encode_collect(e)?;
        encode!(e, self.free_vertices, FluidVertexChangeArgs {
            force, inverse: self.inverse.handle(), change: self.change.handle(), scale,
            unit: unit as u32,
        });
        Ok(())
    }

    /// Sum the triangles' corners over the vertices, spread as the mean the faces see
    /// is taken, and say where that is.
    unsafe fn encode_collect(&self, e: &mut dyn Encoder) -> Result<Handle, Fault> {
        encode!(e, self.free_vertices, FluidVertexPushArgs {
            corner_offset: self.corner_offset.handle(), corner_index: self.corner_index.handle(),
            corner: self.corner.handle(), force: self.smooth[0].handle(),
        });
        for pass in 0..self.passes as usize {
            let (force, next) = (&self.smooth[pass % 2], &self.smooth[1 - pass % 2]);
            encode!(e, self.free_triangles, FluidSpreadTriangleArgs {
                triangle: self.triangle.handle(), weight: self.weight.handle(),
                inverse_area: self.inverse_area.handle(), force: force.handle(),
                mean: self.mean.handle(),
            });
            encode!(e, self.free_vertices, FluidSpreadVertexArgs {
                corner_offset: self.corner_offset.handle(),
                corner_index: self.corner_index.handle(), weight: self.weight.handle(),
                inverse_area: self.inverse_area.handle(), mean: self.mean.handle(),
                force: force.handle(), next: next.handle(),
            });
        }
        Ok(self.smooth[self.passes as usize % 2].handle())
    }

    /// Let the vertices meet the air that goes with them, half of each cell beside the
    /// surface, before the solve: their `velocity` becomes the one both have, and
    /// `inverse` the mass that the pressure then acts on. `air` is the cells' velocity
    /// and `full` which of them are inside a solid, where the scene has one. `drag` is
    /// what [`super::hair::Hair::drag`] gives.
    ///
    /// # Safety
    /// The surface must be cut on `blocks`, and `air` hold three channels of `stride`.
    pub unsafe fn meet_the_air<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        full: Option<Handle>,
        drag: Option<[Handle; 2]>,
        air: Handle,
        stride: u32,
        scale: f32,
    ) -> Result<(), Fault> {
        let halves = if self.tight { 2 } else { 1 };
        self.beside.size(device, 4 * halves * self.faces as usize + 1, AllocLabel("fluid.beside"))?;
        // Without a solid or hair the kernel does not read theirs.
        let [place, load] = match drag {
            Some(drag) => drag,
            None => [self.word.handle(), self.give.handle()],
        };
        let cells = match full {
            Some(full) => full,
            None => self.word.handle(),
        };
        device.run("fluid.beside", |e| {
            encode!(e, self.faces, FluidBesideFaceArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                face_record: self.face_record.handle(),
                full: cells, closed: self.closed.handle(), velocity: air,
                place, load, beside: self.beside.handle(), stride,
                solids: full.is_some() as u32, hair: drag.is_some() as u32,
                faces: self.faces, tight: self.tight as u32,
            });
            for triple in 0..3 {
                encode!(e, self.free_triangles, FluidBesideTriangleArgs {
                    pairs: self.pairs.handle(), hits: self.hit_offset.handle(),
                    hit_key: self.hit_key.handle(), hit_face: self.hit_face.handle(),
                    hit_place: self.hit_place.handle(), hit_share: self.hit_share.handle(),
                    triangle: self.triangle.handle(), pose: self.pose.handle(),
                    beside: self.beside.handle(), corner: self.corner.handle(), triple,
                });
                if self.tight {
                    encode!(e, self.free_triangles, FluidBesideWholeArgs {
                        pairs: self.pairs.handle(), hits: self.hit_offset.handle(),
                        hit_key: self.hit_key.handle(), hit_face: self.hit_face.handle(),
                        hit_place: self.hit_place.handle(), hit_share: self.hit_share.handle(),
                        beside: self.beside.handle(), corner: self.corner.handle(),
                        faces: self.faces, triple,
                    });
                }
                let gathered = self.encode_collect(e)?;
                encode!(e, self.free_vertices, FluidBesideKeepArgs {
                    gathered, carried: self.carried.handle(), triple,
                });
            }
            encode!(e, self.free_vertices, FluidBesideVertexArgs {
                give: self.give.handle(), carried: self.carried.handle(),
                velocity: self.velocity.handle(), inverse: self.inverse.handle(),
                lead: self.lead.handle(), scale,
            });
            encode!(e, 3 * self.free_vertices, FluidVertexSettleArgs {
                change: self.lead.handle(), velocity: self.velocity.handle(),
            });
            Ok(())
        })?;
        Ok(())
    }

    /// Take the air's friction on the surface off the velocity in `corrected`, which
    /// goes to `velocity`, and add the surface's share to `change`. Both have three
    /// channels of `stride`; `unit` is the finest cell's width in meters.
    ///
    /// # Safety
    /// The surface must be cut on `blocks`, and `change` hold the step's change.
    pub unsafe fn rub<D: Device>(
        &mut self,
        device: &mut D,
        blocks: &Blocks,
        full: Option<Handle>,
        [corrected, velocity]: [Handle; 2],
        stride: u32,
        Friction { unit, dt, viscosity, scale }: Friction,
    ) -> Result<(), Fault> {
        self.rub.size(device, 3 * self.faces as usize + 1, AllocLabel("fluid.rub"))?;
        let solids = full.is_some() as u32;
        // Without a solid the kernels do not read it.
        let full = match full {
            Some(full) => full,
            None => self.word.handle(),
        };
        device.run("fluid.rub", |e| {
            encode!(e, CELLS * blocks.leaves, FluidRubCellArgs {
                level: blocks.level.handle(), word: self.word.handle(),
                cut: self.cut.handle(), cut_face: self.cut_face.handle(),
                face_record: self.face_record.handle(), run: self.run.handle(),
                hit_triangle: self.hit_triangle.handle(), hit_place: self.hit_place.handle(),
                hit_share: self.hit_share.handle(), triangle: self.triangle.handle(),
                pose: self.pose.handle(), motion: self.velocity.handle(), full, corrected,
                velocity, stride, solids, unit, dt, viscosity,
            });
            encode!(e, self.faces, FluidRubFaceArgs {
                level: blocks.level.handle(), coord: blocks.coord.handle(),
                side_kind: blocks.side_kind.handle(), side_node: blocks.side_node.handle(),
                word: self.word.handle(), cut: self.cut.handle(),
                cut_face: self.cut_face.handle(), face_record: self.face_record.handle(),
                run: self.run.handle(), hit_triangle: self.hit_triangle.handle(),
                hit_place: self.hit_place.handle(), hit_share: self.hit_share.handle(),
                triangle: self.triangle.handle(), pose: self.pose.handle(),
                motion: self.velocity.handle(), full, corrected, rub: self.rub.handle(),
                stride, solids, unit, dt, viscosity,
            });
            encode!(e, self.free_triangles, FluidRubTriangleArgs {
                pairs: self.pairs.handle(), hits: self.hit_offset.handle(),
                hit_face: self.hit_face.handle(), hit_place: self.hit_place.handle(),
                hit_share: self.hit_share.handle(), rub: self.rub.handle(),
                corner: self.corner.handle(),
            });
            let force = self.encode_collect(e)?;
            encode!(e, self.free_vertices, FluidRubVertexArgs {
                force, give: self.give.handle(), change: self.change.handle(), scale,
            });
            Ok(())
        })?;
        Ok(())
    }

    /// Set the inverse masses alone, with no air beside the surface.
    #[cfg(test)]
    pub fn give_for_test<D: Device>(&mut self, device: &mut D, give: &[f32]) {
        self.give.write(device, 0, give).unwrap();
        let inverse: Vec<f32> = give.iter().flat_map(|&g| [g, g, g, 0.0, 0.0, 0.0]).collect();
        self.inverse.write(device, 0, &inverse).unwrap();
    }

    pub(super) fn push(&self) -> Handle {
        self.push.handle()
    }

    #[cfg(test)]
    pub(super) fn push_buffer(&self) -> &Buffer<f32> {
        &self.push
    }
}
