// File: crates/ppf-cts-solver/src/driver/stitch_line.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Stitch lines on the device (`crate::stitch_line`): the rod's stretch and
//! bending dispatches over the lines' own edges, properties and materials.

use ppf_cts_compute::{AllocLabel, Device, StagedBuffer};

use super::fixedcsr::FixedCsr;
use super::kernels::{RodBendEmbedArgs, RodStretchEmbedArgs};
use super::scene::{Fatal, FatalResult};
use super::state::SolverState;
use crate::data::{DataSet, EdgeParam, EdgeProp, Vec2u, Vec3u, VertexProp};

/// The bends dispatched together: no two of them share a middle vertex.
#[derive(Default)]
struct Layer {
    count: usize,
    node: StagedBuffer<u32>,
    edge: StagedBuffer<u32>,
    /// Indexed by vertex, as the rod's kernel reads it. Only the weight and the
    /// rest angle are the line's. No vertex is marked held: the Dirichlet pass
    /// eliminates the rows of those that are.
    vertex: StagedBuffer<VertexProp>,
}

#[derive(Default)]
pub struct State {
    count: usize,
    edge: StagedBuffer<u32>,
    prop: StagedBuffer<EdgeProp>,
    param: StagedBuffer<EdgeParam>,
    layers: Vec<Layer>,
    /// The lines carry no slot table, so the kernels search the row.
    no_slots: StagedBuffer<u32>,
}

fn stage<D: Device, T: ppf_cts_compute::Pod + Default>(
    device: &mut D,
    buffer: &mut StagedBuffer<T>,
    source: &[T],
    label: &'static str,
) -> FatalResult<()> {
    // One element at least, so an empty array still names an allocation.
    buffer.size(device, source.len().max(1), AllocLabel(label))?;
    buffer.at()[..source.len()].copy_from_slice(source);
    buffer.upload(device)?;
    Ok(())
}

impl State {
    /// Stage the scene's stitch lines.
    ///
    /// # Safety
    /// `data` must be live.
    pub unsafe fn allocate<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        vertices: usize,
    ) -> FatalResult<()> {
        let edge: &[Vec2u] = super::scene::slice(&data.line_edge);
        let prop: &[EdgeProp] = super::scene::slice(&data.line_prop);
        let param: &[EdgeParam] = super::scene::slice(&data.line_param);
        self.count = edge.len();
        self.layers.clear();
        if self.count == 0 {
            return Ok(());
        }
        for (e, p) in edge.iter().zip(prop) {
            if e.iter().any(|&v| v as usize >= vertices) || !p.length.is_finite() || p.length <= 0.0 {
                return Err(Fatal::invariant(format!(
                    "solver driver: stitch line {}-{} has rest length {} in a scene of {vertices} \
                     vertices",
                    e[0], e[1], p.length
                )));
            }
        }
        let flat: Vec<u32> = edge.iter().flat_map(|e| [e[0], e[1]]).collect();
        stage(device, &mut self.edge, &flat, "stitch_line.edge")?;
        stage(device, &mut self.prop, prop, "stitch_line.prop")?;
        stage(device, &mut self.param, param, "stitch_line.param")?;
        stage(device, &mut self.no_slots, &[], "stitch_line.no_slots")?;

        let node: &[Vec3u] = super::scene::slice(&data.line_node);
        let pair: &[Vec2u] = super::scene::slice(&data.line_site_edge);
        let layer: &[u32] = super::scene::slice(&data.line_layer);
        let mass: &[f32] = super::scene::slice(&data.line_site_mass);
        let angle: &[f32] = super::scene::slice(&data.line_site_angle);
        for l in 0..layer.iter().max().map_or(0, |&l| l + 1) {
            let mut vertex = vec![VertexProp::default(); vertices];
            let (mut nodes, mut edges) = (Vec::new(), Vec::new());
            for s in (0..layer.len()).filter(|&s| layer[s] == l) {
                nodes.extend(node[s].iter());
                edges.extend(pair[s].iter());
                let v = &mut vertex[node[s][1] as usize];
                v.mass = mass[s];
                v.rest_bend_angle = angle[s];
            }
            let mut staged = Layer { count: nodes.len() / 3, ..Default::default() };
            stage(device, &mut staged.node, &nodes, "stitch_line.node")?;
            stage(device, &mut staged.edge, &edges, "stitch_line.site_edge")?;
            stage(device, &mut staged.vertex, &vertex, "stitch_line.vertex")?;
            self.layers.push(staged);
        }
        ::log::info!("Stitch lines: {} edges, {} bends", self.count, layer.len());
        Ok(())
    }

    /// Add the lines' forces and Hessian blocks at the iterate.
    ///
    /// # Safety
    /// `state` must be sized for the scene and hold its positions.
    pub unsafe fn assemble<D: Device>(
        state: &mut SolverState,
        device: &mut D,
        fixed: &mut FixedCsr<'_>,
        dt: f32,
    ) -> FatalResult<()> {
        let count = state.stitch_line.count as u32;
        if count == 0 {
            return Ok(());
        }
        let vertex_count = state.sizes.vertices as u32;
        let (fixed_index, fixed_offset, fixed_value, row_count) = fixed.device_push_refs();
        FixedCsr::seed_push_staging(device, &mut state.push)?;
        let line = &state.stitch_line;
        let stretch = RodStretchEmbedArgs {
            x: state.eval_x.handle(),
            current: state.positions.handle(),
            edge: line.edge.handle(),
            vertex_count,
            edge_slots: line.edge.handle(),
            prop: line.prop.handle(),
            edge_param: line.param.handle(),
            dt,
            hess_slots: line.no_slots.handle(),
            has_hess_slots: 0,
            force: state.force.handle(),
            fixed_index,
            fixed_offset,
            fixed_value,
            row_count,
            refused: state.push.refused.handle(),
            witness: state.push.witness.handle(),
            count,
            seam_arena_count: 0,
        };
        device.launch("assemble.stitch_line.stretch", &stretch, count)?;
        for layer in &line.layers {
            let bend = RodBendEmbedArgs {
                x: state.eval_x.handle(),
                current: state.positions.handle(),
                node: layer.node.handle(),
                vertex_count,
                node_slots: layer.node.handle(),
                site_edge: layer.edge.handle(),
                edge_prop: line.prop.handle(),
                edge_param: line.param.handle(),
                vertex_prop: layer.vertex.handle(),
                dt,
                force: state.force.handle(),
                fixed_index,
                fixed_offset,
                fixed_value,
                row_count,
                refused: state.push.refused.handle(),
                witness: state.push.witness.handle(),
                hess_slots: line.no_slots.handle(),
                has_hess_slots: 0,
                count: layer.count as u32,
                seam_arena_count: 0,
            };
            device.launch("assemble.stitch_line.bend", &bend, layer.count as u32)?;
        }
        fixed.report_refusals(device, &mut state.push, "stitch line")
    }
}
