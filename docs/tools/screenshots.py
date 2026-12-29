#!/usr/bin/env python3
# File: docs/tools/screenshots.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""Remake the documentation's UI screenshots.

    python3 docs/tools/screenshots.py                  # every shot
    python3 docs/tools/screenshots.py tour/ pins/pin_section.png
    python3 docs/tools/screenshots.py --list

Every UI screenshot is one ``[[shot]]`` table in a ``docs/tools/shots/*.toml``
file::

    [[shot]]
    image = "tour/solver.png"          # under docs/blender_addon/images
    panel = "SSH_PT_SolverPanel"
    widget = "Transfer"                # optional: box this widget
    pre = "capture_scene.py"           # optional: scene script in docs/tools
    env = { PPF_CAPTURE_PIN = "Top" }  # optional: what the scene script reads
    expand = false                     # optional: open the panel's sections
    sidebar_width = 560                # optional

A dialog, popup, menu or viewport overlay is ``panel = "WINDOW"`` with
``action = "open_thing.py"`` (a script in docs/tools, see ``--action`` in
capture.sh) and optionally ``crop = "changed" | "viewport" | "sidebar" |
"editor" | "window"``. ``trim = true`` cuts a node editor shot to its nodes. ``shows = ["PANEL_ID"]`` names a panel it shows that is not in the
3D Viewport's sidebar.

Each runs through ``blender_addon/capture.sh`` on a private Xvfb screen. Shots
with the same scene and options share one Blender run. An image whose pixels
did not change is left alone.

Needs Pillow in this Python, and Xvfb, ffmpeg and Blender on the host.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
IMAGES = ROOT / "docs" / "blender_addon" / "images"
SHOTS = TOOLS / "shots"
CAPTURE = ROOT / "blender_addon" / "capture.sh"
PROJECT_NAME = "cloth-demo"
KEYS = {"image", "panel", "widget", "pre", "env", "expand", "sidebar_width",
        "action", "crop", "shows", "trim"}


def load_shots() -> list[dict]:
    shots, seen = [], {}
    for path in sorted(SHOTS.glob("*.toml")):
        for shot in tomllib.loads(path.read_text(encoding="utf-8")).get("shot", []):
            where = f"{path.name}: {shot.get('image', '?')}"
            if set(shot) - KEYS or not {"image", "panel"} <= set(shot):
                sys.exit(f"{where}: needs image and panel, allows only {sorted(KEYS)}")
            if shot["image"] in seen:
                sys.exit(f"{where}: already listed in {seen[shot['image']]}")
            if "pre" in shot and not (TOOLS / shot["pre"]).is_file():
                sys.exit(f"{where}: no scene script docs/tools/{shot['pre']}")
            if ("action" in shot) != (shot["panel"] == "WINDOW"):
                sys.exit(f"{where}: panel WINDOW and action go together")
            if "action" in shot and not (TOOLS / shot["action"]).is_file():
                sys.exit(f"{where}: no action script docs/tools/{shot['action']}")
            seen[shot["image"]] = path.name
            shots.append(shot)
    return shots


def settings(shot: dict) -> tuple:
    """What one Blender run is set up with."""
    return (
        shot.get("pre", ""),
        tuple(sorted(shot.get("env", {}).items())),
        shot.get("expand", False),
        shot.get("sidebar_width", 560),
        "widget" in shot,
        shot.get("action", ""),
        shot.get("crop", "changed"),
    )


def batches(shots: list[dict]) -> list[list[dict]]:
    """Group shots into runs; a run holds one shot per panel (and widget)."""
    runs: dict[tuple, list[list[dict]]] = {}
    for shot in shots:
        group = runs.setdefault(settings(shot), [])
        key = (shot["panel"], shot.get("widget"))
        for run in group:
            if all((s["panel"], s.get("widget")) != key for s in run):
                run.append(shot)
                break
        else:
            group.append([shot])
    return [run for group in runs.values() for run in group]


def capture(run: list[dict], out: Path) -> dict[str, Path]:
    """Capture one batch into ``out``; returns ``{image: captured file}``."""
    pre, env, expand, width, widgets, action, crop = settings(run[0])
    args = ["bash", str(CAPTURE), "-o", str(out), "--open-closed-panels",
            "--sidebar-width", str(width)]
    if pre:
        args += ["--pre-python", str(TOOLS / pre)]
    if expand:
        args.append("--expand")
    if action:
        args += ["--action", str(TOOLS / action), "--crop", crop]
    elif widgets:
        args += [f"{s['panel']}:{s['widget']}" for s in run]
    else:
        args.append("--panel-only")
        for s in run:
            args += ["--all", s["panel"]]
    environ = dict(os.environ, PPF_CAPTURE_PROJECT=PROJECT_NAME, **dict(env))
    environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), environ["PATH"]])
    environ.pop("PPF_BLENDER_DISPLAY", None)
    proc = subprocess.run(args, env=environ, capture_output=True, text=True, timeout=600)
    manifest = out / "manifest.json"
    results = json.loads(manifest.read_text())["results"] if manifest.is_file() else []
    found = {}
    for shot in run:
        for r in results:
            label = r.get("draw_string") or r.get("op_idname") or None
            wanted = shot.get("widget", "").removeprefix("op=") or None
            if r["panel"] == shot["panel"] and label == wanted and r.get("status") == "ok":
                found[shot["image"]] = out / r["file"]
    missing = [s["image"] for s in run
               if s["image"] not in found or not found[s["image"]].is_file()]
    if missing:
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        sys.stderr.write(f"\nnot captured: {missing}\n{json.dumps(results, indent=1)[:3000]}\n")
    return {k: v for k, v in found.items() if v.is_file()}


# A node editor's header height, and how far a pixel is from its background
# before it belongs to a node or a link and not to the grid.
HEADER_PX, EDGE_PX, MARGIN_PX, NODE_CONTRAST = 40, 36, 22, 12
GRID_DOT_PX = 7  # an erosion this wide leaves no grid dot and every node


def trim_to_nodes(source: Path) -> None:
    """Cut a node editor capture to what is drawn on its canvas."""
    from PIL import Image, ImageChops, ImageFilter

    with Image.open(source) as im:
        rgb = im.convert("RGB")
    canvas = rgb.crop((EDGE_PX, HEADER_PX, rgb.width - EDGE_PX, rgb.height - EDGE_PX))
    background = Image.new("RGB", canvas.size, canvas.getpixel((canvas.width // 2, 4)))
    drawn = ImageChops.difference(canvas, background).convert("L").point(
        lambda v: 255 if v > NODE_CONTRAST else 0).filter(
        ImageFilter.MinFilter(GRID_DOT_PX)).getbbox()
    if drawn:
        rgb.crop((max(EDGE_PX + drawn[0] - MARGIN_PX, 0), max(HEADER_PX + drawn[1] - MARGIN_PX, HEADER_PX),
                  min(EDGE_PX + drawn[2] + MARGIN_PX, rgb.width),
                  min(HEADER_PX + drawn[3] + MARGIN_PX, rgb.height))).save(source)


def install(source: Path, image: str) -> str:
    """Copy a capture into the docs, shrunk; skip it when no pixel changed."""
    from PIL import Image, ImageChops

    sys.path.insert(0, str(TOOLS))
    import shrink_images

    with Image.open(source) as im:
        im.load()
        if source.stat().st_size > shrink_images.MAX_BYTES:
            data, _ = shrink_images.find_best(im)
        else:
            data = source.read_bytes()
    staged = source.with_suffix(".staged.png")
    staged.write_bytes(data)
    target = IMAGES / image
    if target.is_file():
        with Image.open(target) as a, Image.open(staged) as b:
            if a.size == b.size and not ImageChops.difference(
                    a.convert("RGB"), b.convert("RGB")).getbbox():
                return "unchanged"
    state = "replaced" if target.is_file() else "added"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(staged, target)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="image paths or directory prefixes")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    shots = load_shots()
    if args.names:
        for name in args.names:
            if not any(s["image"] == name or s["image"].startswith(name.rstrip("/") + "/")
                       for s in shots):
                sys.exit(f"no shot matches {name}")
        shots = [s for s in shots
                 if any(s["image"] == n or s["image"].startswith(n.rstrip("/") + "/")
                        for n in args.names)]
    if args.list:
        for s in shots:
            print(s["image"], s["panel"], s.get("widget", ""), s.get("pre", ""))
        return 0
    failed = []
    for run in batches(shots):
        with tempfile.TemporaryDirectory(prefix="ppf-shots.") as tmp:
            found = capture(run, Path(tmp))
            for shot in run:
                if shot["image"] in found:
                    if shot.get("trim"):
                        trim_to_nodes(found[shot["image"]])
                    print(f"{install(found[shot['image']], shot['image'])}: {shot['image']}")
                else:
                    failed.append(shot["image"])
    if failed:
        print(f"FAILED: {failed}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
