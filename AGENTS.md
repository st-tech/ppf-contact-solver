# Agent Guide

Start here if you are an AI agent working with this repository.
It contains ZOZO's Contact Solver, its Blender add-on and its Python frontend. See the [README](./README.md).

## Start With the Node UI

The add-on's node editor, **Contact Solver Nodes**, gives you all the controls. Build scenes there.
The whole setup is then one graph that your user can read and edit.

Read these first:

- [Node Interface](./docs/blender_addon/workflow/node_editor.md): building, checking, applying and running a graph.
- [Node Reference](./docs/blender_addon/workflow/node_reference.md): every node and its inputs.

Then work in this order:

1. Start a graph with **Add Starter Nodes**. For a scene already set up, use **Graph from Scene**.
2. Wire **Objects** and **Material** into a **Dynamics Group**, and that into **Solver Output**.
3. Add settings, maps, pins, colliders and forces as nodes.
4. Click **Check** and fix what it reports, then click **Apply**.
5. Run it from the graph with **Run Actions**.

## The Code

| Path | What is there |
| --- | --- |
| `blender_addon/` | The Blender add-on. It needs Blender 5.0 or newer. |
| `blender_addon/nodes/` | The node editor |
| `blender_addon/ui/` | The sidebar panels |
| `blender_addon/core/` | Connection, transfer, caches and handlers |
| `blender_addon/debug/` | Debug tools and the test rig |
| `addon_host_tests/` | Add-on tests that run without Blender |
| `frontend/` | The Python interface used from JupyterLab |
| `crates/` | The solver engine and its server |
| `docs/` | The documentation site |

## Building and Testing

- Build the solver with `cargo build --release`. It needs CUDA, or Metal on macOS.
- Without either, add `--features cpu`. That backend is much slower and refuses some features.
- Run a host test with `python3 -m pytest addon_host_tests/_node_markers_.py`.
- Run a rig scenario with `python3 blender_addon/debug/orchestrator.py <name> --backend real`.
  Set `PPF_BLENDER_BIN` to your Blender. Read the [test rig](./blender_addon/debug/TEST_RIG.md) first.

## Rules for Changes

- The panels and the node editor cover the same settings. A change to one needs the other.
  Run `python3 blender_addon/debug/node_markers.py check` to find gaps.
- Never call an operator from an undo or redo handler. Blender can crash on the widget under the mouse.
- Keep new rig scenarios small and fast.
- Read [Contributing](./CONTRIBUTING.md). Pull requests are not accepted directly.

## Invoking a Single Control

To trigger one UI control on the spot, use the add-on's [MCP server](./docs/blender_addon/integrations/mcp.md).
