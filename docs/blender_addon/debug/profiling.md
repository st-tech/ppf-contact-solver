# Profiling

For a laggy sidebar or slow overlay redraws, the draw-time profiler shows which
draw callbacks cost most.

The profiler is `blender_addon/ui/perf.py`, driven by the CLI
`blender_addon/debug/perf.py`. Blender needs the MCP or reload server running;
see [Hot Reload](hot_reload.md).

## What It Instruments

| Category         | Target                                                                          |
| ---------------- | ------------------------------------------------------------------------------- |
| Panels           | The `draw` method of each `Panel` class that this add-on defines.               |
| UILists          | The `draw_item`, `draw_filter`, and `filter_items` methods of each `UIList` class that this add-on defines. |
| Viewport overlay | The `POST_VIEW` callback `draw_overlay_callback` and the `POST_PIXEL` callback `_draw_overlay_labels` in `ui/dynamics/overlay.py`. |

It records call count and total, minimum and maximum time. Other add-ons,
operator `draw` (popups) and panel headers are not wrapped.

## CLI

```bash
python blender_addon/debug/perf.py enable           # install timing wrappers
python blender_addon/debug/perf.py sample           # enable + force redraws + report
python blender_addon/debug/perf.py report           # print current stats
python blender_addon/debug/perf.py report --json    # raw JSON for further analysis
python blender_addon/debug/perf.py reset            # clear collected stats
python blender_addon/debug/perf.py disable          # restore original draw methods
```

`enable` installs wrappers, clears stats, redraws all areas and prints what it
wrapped.

| Flag            | Effect                                           |
| --------------- | ------------------------------------------------ |
| `--no-panels`   | Skip wrapping `Panel.draw` methods.              |
| `--no-uilists`  | Skip wrapping `UIList` methods.                  |
| `--no-overlay`  | Skip wrapping viewport overlay callbacks.        |

`report` prints 30 rows (`--top N` changes it). `--json` gives `enabled` and
`rows` with `name`, `count`, `total_ms`, `mean_ms`, `max_ms`, `min_ms`. The
text table omits `min_ms`.

`sample` enables, forces redraws (`bpy.ops.wm.redraw_timer`) and reports in one
step. Use it for a first readout.

- `--iterations N`: redraws (default 5). `--top N`: rows (default 30).
- Only **visible** panels and overlays are measured, not collapsed, closed or
  other-workspace ones.
- With no samples, the table says so under the header.

Global options go before the subcommand:

| Option             | Default     | Description                       |
| ------------------ | ----------- | --------------------------------- |
| `--host HOST`      | `localhost` | Target host.                      |
| `--mcp-port PORT`  | `9633`      | MCP server port.                  |

## Recommended Workflow

1. Run `perf.py enable`.
2. Cause the draws: hover panels, resize the sidebar, scrub, toggle overlays.
3. Run `perf.py report`. Rows are sorted by total time.
4. Run `perf.py disable`. Wrappers add two `time.perf_counter()` calls per draw.

For one interaction: `enable`, leave Blender idle, `reset`, act, `report`.

## Reading the Output

Illustrative values:

```text
name                                                          count  total(ms)  mean(ms)   max(ms)
----------------------------------------------------------------------------------------------------
Panel:DYNAMICS_PT_Groups.draw                                    42     318.14     7.575    18.402
Overlay:draw_overlay_callback                                   180      84.20     0.468     2.031
UIList:OBJECT_UL_PinOperationsList.draw_item                    612      31.44     0.051     0.330
```

- **High `count`, low `mean`:** it runs often. Look for repeated `tag_redraw`,
  such as per-tick timers or loops.
- **`Overlay:` rows:** `draw_overlay_callback` is geometry;
  `_draw_overlay_labels` is text. If labels dominate, check how many direction,
  operation, velocity, violation and exemption labels show.
- **`max` spikes:** for example an overlay rebuild. Check the cache keys in
  `_overlay_cache` (`ui/dynamics/overlay.py`).

:::{tip}
`draw_item` is timed per row. Use `mean` for one row, `total` for the list.
:::

## Related Pages

- [Hot Reload](hot_reload.md): the CLI's transport.

:::{admonition} Under the hood
:class: toggle

**Overlay handler install**

Blender stores a function pointer per draw handler. So the profiler
unregisters the overlay handlers, swaps in timed callbacks and re-registers.

**Calling the profiler from your own script**

The add-on's package name depends on the install. Find it from a loaded module
ending in `.ui.dynamics.overlay`, as the CLI does:

```python
import sys
import importlib

top = next(
    (n.removesuffix(".ui.dynamics.overlay") for n in sys.modules
     if n.endswith(".ui.dynamics.overlay")),
    None,
)
if top is None:
    raise RuntimeError("ppf_contact_solver addon does not appear to be loaded")

perf = importlib.import_module(top + ".ui.perf")
perf.enable()
perf.tag_redraw_all()
# ... trigger redraws ...
print(perf.report())
perf.disable()
```

- `perf.report(top_n)`: the text table (default 20 rows).
- `perf.report_json(top_n)`: the same rows as a dictionary.
- `perf.enable()` does not clear stats; call `perf.reset()`.

Timings are wall-clock, so expect run-to-run variation in regression checks.
:::
