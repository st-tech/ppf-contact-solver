#!/usr/bin/env python3
# File: check-win-build-lists.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""The Windows CUDA build compiles the same source files the Linux recipe does.

`crates/ppf-cts-compute/cuda/Makefile` names the CUDA backend library's hand-kept
translation units: the mechanism directories, the ABI translation unit, and
the headers every generated entry is compiled against. `build-win-native/scripts/build-cuda.bat` builds the same
library on Windows, and cmd.exe cannot read a Makefile, so it spells those lists
again. This check reads both and fails when they name different files, so a
translation unit added, removed or renamed on one side cannot leave the other
compiling a different library. (The ROCm Windows build, `build_rocm.py`, reads
its lists from `rocm/Makefile` directly and needs no check.)

It also requires the CUDA and ROCm recipes to name the same entry-context
headers: both compile the same generated entries against the same neutral tree.

It reads text, needs nothing built, and fails loudly when a variable it reads is
missing, so a renamed variable cannot turn it into a pass over nothing.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CUDA_MAKEFILE = ROOT / "crates" / "ppf-cts-compute" / "cuda" / "Makefile"
ROCM_MAKEFILE = ROOT / "crates" / "ppf-cts-compute" / "rocm" / "Makefile"
BUILD_BAT = ROOT / "build-win-native" / "scripts" / "build-cuda.bat"


def make_var(path, name):
    text = path.read_text(encoding="utf-8")
    found = re.search(rf"^{name}[ \t]*[?:]?=[ \t]*(.*)$", text, re.M)
    if not found or not found.group(1).split():
        sys.exit(f"check-win-build-lists: {path.relative_to(ROOT)} assigns no {name}")
    return found.group(1).split()


def bat_var(name):
    text = BUILD_BAT.read_text(encoding="utf-8")
    found = re.search(rf"^set {name}=(.*)$", text, re.M | re.I)
    if not found or not found.group(1).split():
        sys.exit(f"check-win-build-lists: {BUILD_BAT.relative_to(ROOT)} sets no {name}")
    return found.group(1).split()


def bat_paths(name, root_var):
    """A .bat list of `%ROOT%\\a\\b` entries, as `a/b` relative to that root."""
    out = []
    prefix = f"%{root_var}%\\"
    for item in bat_var(name):
        if not item.startswith(prefix):
            sys.exit(f"check-win-build-lists: {name} entry {item!r} in "
                     f"{BUILD_BAT.relative_to(ROOT)} is not under %{root_var}%")
        out.append(item[len(prefix):].replace("\\", "/"))
    return out


def main():
    pairs = []
    mech = [f"{d}/{d}.cu" for d in make_var(CUDA_MAKEFILE, "MECHANISM_DIRS")]
    pairs.append(("mechanism translation units", mech, bat_paths("MECH_SRCS", "CPP_DIR")))
    pairs.append(("ABI translation unit", make_var(CUDA_MAKEFILE, "ABI_FILES"),
                  bat_paths("BACKEND_SRC", "CPP_DIR")))
    context = make_var(CUDA_MAKEFILE, "ENTRY_CONTEXT_HEADERS")
    flags = bat_var("ENTRY_CONTEXT_FLAGS")
    if len(flags) % 2 or any(f != "-include" for f in flags[0::2]):
        sys.exit("check-win-build-lists: ENTRY_CONTEXT_FLAGS in "
                 f"{BUILD_BAT.relative_to(ROOT)} is not a list of `-include <header>`")
    pairs.append(("entry-context headers (build-cuda.bat)", context, flags[1::2]))
    pairs.append(("entry-context headers (rocm/Makefile)", context,
                  make_var(ROCM_MAKEFILE, "ENTRY_CONTEXT_HEADERS")))

    bad = []
    for what, linux, other in pairs:
        # Order is compared too: the entry-context headers are force-included
        # in sequence, and the source lists are kept in one order to read.
        if linux != other:
            bad.append(f"  {what}: cuda/Makefile names {linux}, the other side {other}")
        print(f"  {what:<40}: {len(linux)}")
    if bad:
        print("\nFAIL: the Windows build and the Linux recipe name different files:")
        print("\n".join(bad))
        sys.exit(1)
    print("\nOK: the Windows CUDA build compiles what cuda/Makefile compiles")


main()
