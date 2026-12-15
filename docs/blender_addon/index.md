# 💡 Overview

[ZOZO's Contact Solver](https://github.com/st-tech/ppf-contact-solver) is a
GPU-accelerated contact simulation engine developed by
[ZOZO, Inc](https://corp.zozo.com/en/). It has two front-ends: the Blender
5.0+ add-on documented here, and a JupyterLab notebook interface (see the
[JupyterLab Python API](../jupyterlab_api/index.rst)).

With the add-on you:

1. Model the scene in Blender.
2. Assign objects to [groups](workflow/scene/object_groups.md#group-types):
   **Solid**, **Shell**, **Rod**, **PDRD** (rigid bodies), **Sand** (granular
   bodies) or **Static**.
3. Add pins and colliders.
4. Solve on a remote host or on Blender's machine, and fetch the animation
   back.

The engine runs on NVIDIA GPUs (CUDA), Apple silicon (Metal), and any CPU
(portable SIMD). The ROCm build for AMD GPUs has not been run on AMD hardware;
see [Install](getting_started/install.md#prerequisites). Choose the build with
the **GPU** / **CPU** toggle (**Compute Device**), plus **GPU Backend** where a
host has several GPU builds. See
{ref}`Choosing the build <choosing-the-build>`.

## Where to Go Next

- **New to the add-on:** [Getting Started](getting_started/index.md) covers
  install, connection, and a first cloth simulation.
- **Connecting to a solver:** [Connections](connections/index.md) covers each
  type. Read [Security](security.md) before using a host you do not fully
  control.
- **Day-to-day work:** [Workflow](workflow/index.md) covers groups,
  parameters, pins, colliders, and **Transfer**, **Run**, **Fetch All
  Animation**. [JupyterLab](workflow/sim/jupyterlab.md) continues a transferred
  scene in a notebook on the solver host.
- **Scripts and agents:** the [Blender Python API](integrations/python_api.md)
  and [MCP Server](integrations/mcp.md).
- **Examples:** the [Gallery](gallery.md) and
  [Video Tutorials](tutorial.md).
- **Problems and terms:** [Troubleshooting](troubleshooting.md) and the
  [Glossary](glossary.md).
- **Reference:** the
  [Blender Python API Reference](integrations/python_api_reference.rst), the
  [MCP Tool Reference](integrations/mcp_reference.rst), and the
  [JupyterLab Python API](../jupyterlab_api/index.rst).
- **About this project:** [Reaching the Author](reaching_the_author.md) and
  [LLM Transparency](llm_transparency.md).
