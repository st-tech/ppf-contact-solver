# Debug tooling

Two independent tool families:

1. **Live-Blender debug client** (`main.py`, `perf.py`, `client.py`,
   `output.py`): talks over TCP to Blender with the debug-reload server on.
2. **Headless test rig** (`orchestrator.py`, `blender_harness.py`, `probe.py`,
   `scenarios/`): see [`TEST_RIG.md`](TEST_RIG.md).

## Live-Blender debug client

Launch Blender with the add-on and the reload server on TCP `8765` (the
standard launch script does this).

```sh
# Status of debug + MCP ports.
python blender_addon/debug/main.py status

# List MCP tools the live addon exposes.
python blender_addon/debug/main.py tools

# Call a specific MCP tool with JSON arguments.
python blender_addon/debug/main.py call <tool> '{"arg": "value"}'

# Run a Python snippet inside the live Blender process.
python blender_addon/debug/main.py exec 'print(bpy.data.objects.keys())'

# Reload the addon (Python module + handlers).
python blender_addon/debug/main.py reload

# Boot the MCP server inside Blender if it's not already up.
python blender_addon/debug/main.py start-mcp

# Inspect the current scene snapshot.
python blender_addon/debug/main.py scene

# List MCP resources, read one by URI.
python blender_addon/debug/main.py resources
python blender_addon/debug/main.py read <uri>
```

`--mcp-port` overrides the MCP port (default `9633`). The reload port is fixed.

`perf.py` drives the draw-time profiler, `blender_addon/ui/perf.py`:

```sh
python blender_addon/debug/perf.py enable    # start collecting timings
python blender_addon/debug/perf.py sample    # enable, force redraws, report
python blender_addon/debug/perf.py report    # dump aggregated draw times
python blender_addon/debug/perf.py reset     # clear the collected timings
python blender_addon/debug/perf.py disable
```

See [Profiling](../../docs/blender_addon/debug/profiling.md).

## Headless test rig

The rig spawns its own Blender and server per worker, in temp dirs. It runs
end-to-end scenarios against the real `frontend` and Rust solver
(`cargo build --release`).

**It needs a backend that computes real physics:** CUDA, Metal (macOS) or the
CPU backend (`cargo build --release --features cpu`, about 30x slower). Every
scenario declares `BACKENDS = ("real",)`; one that declares none is refused.
`--backend` is REQUIRED, with no default.

```sh
# Every scenario this backend can run, sequential. Also prints, by name,
# the scenarios it cannot run and why.
.venv/bin/python blender_addon/debug/main.py runtests --backend real

# Parallel, four workers.
.venv/bin/python blender_addon/debug/main.py runtests --backend real --parallel 4

# A specific subset.
.venv/bin/python blender_addon/debug/main.py runtests --backend real \
    bl_overlay_invalidation bl_timeline_statistics

# List the runnable scenarios (stdout); the unrunnable ones go to stderr.
.venv/bin/python blender_addon/debug/main.py runtests --backend real --list

# Stability shake-out.
.venv/bin/python blender_addon/debug/main.py runtests --backend real \
    --parallel 4 --repeat 3
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `PPF_DEBUG_ROOT` | `$TMPDIR/ppf-debug` | Where worker dirs are created. |
| `PPF_BLENDER_BIN` | (auto) | Override Blender binary path. |

Results go to `$PPF_DEBUG_ROOT/<run-id>/`: `report.json`, server logs, Blender
stdout/stderr and `scenario_result.json`. Failed worker dirs are kept;
successful ones are removed.

See [`TEST_RIG.md`](TEST_RIG.md) for scenarios, knobs and troubleshooting.
