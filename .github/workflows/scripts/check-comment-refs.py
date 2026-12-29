#!/usr/bin/env python3
# File: .github/workflows/scripts/check-comment-refs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A comment that names a file in this repository names one that exists.
#
# Comments in the engine cite each other by path (`driver/assemble.rs`,
# `src/kernels/solver/pcg.kernel.cpp:359`), and a file that is moved, renamed
# or deleted leaves those citations pointing at nothing. This refuses, in the
# comments of the solver crate's sources (`src/`, `entrypoints/`, `build.rs`):
#
#   - a path with a directory in it that resolves to no tracked file, read as
#     a suffix of a tracked path or relative to the citing file;
#   - a bare file name (`scene.rs`) that is the name of no tracked file;
#   - a `path:line` or `path:first-last` past the end of the file it names.
#
# What it accepts without a tracked file behind it:
#
#   - `X.entry.cpp` and `X.entry.rs`, which kernelgen renders from
#     `X.kernel.cpp` into the build tree; the kernel source must exist;
#   - a `{a,b}` brace group, which is expanded and each name checked;
#   - anything inside a URL, and a path under `OUT_DIR/`;
#   - the names on RUNTIME_NAMES below, which are files a run writes or reads
#     rather than files in this repository;
#   - the paths on EXTERNAL below, each a file of a cited paper's released
#     code. The reference solver is not on it: a comment says "the reference"
#     rather than naming its files.
#
# A line that is in range but points at the wrong code is not caught; a line
# citation that must stay right is better replaced by a name.
#
# Fast: it reads tracked text only and builds nothing.

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCOPE = ("crates/ppf-cts-solver/src/", "crates/ppf-cts-solver/entrypoints/",
         "crates/ppf-cts-solver/build.rs")
SOURCE = re.compile(r"\.(rs|cpp|hpp|h|cu|cuh|mm|hip|hiph|metal|py)$")

# Files a run reads or writes, or a toolchain provides, named in prose.
RUNTIME_NAMES = {
    "param.toml",  # a session's parameter file
    "mg_manifest.json",  # the multigrid breakdown dump's index
    "command.sh",  # the launcher a session directory carries
}

# Files of a cited paper's released code, which are not in this repository.
EXTERNAL = {
    "CubicBarrier/arap.hpp",  # Barrier-Free comparison, arXiv 2512.12151
}

EXT = r"(?:rs|cpp|hpp|h|cu|cuh|mm|hip|hiph|metal|py|md|yml|yaml|toml|lean|json|sh|bat)"
PATH = re.compile(
    r"(?<![\w/.\-{,])"
    r"((?:\.{1,2}/)?(?:(?:[\w.\-]|\{[\w.\-,]+\})+/)*(?:[\w\-]|\{[\w.\-,]+\})+(?:\.[\w\-]+)*\." + EXT + r")"
    r"(?::(\d+)(?:-(\d+))?)?(?![\w/])"
)
URL = re.compile(r"\b[a-z][a-z0-9+.\-]*://\S+")
LINE_COMMENT = re.compile(r"^\s*(?://|/\*|\*(?!\w))")
HASH_COMMENT = re.compile(r"^\s*#(?!\s*(?:include|define|if|ifdef|ifndef|endif|else|elif|pragma|undef|error)\b)")


def tracked():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"],
                         capture_output=True, text=True, check=True).stdout
    return [f for f in out.split("\0") if f]


def expand(token):
    m = re.search(r"\{([^{}]*)\}", token)
    if not m:
        return [token]
    out = []
    for alt in m.group(1).split(","):
        out.extend(expand(token[:m.start()] + alt + token[m.end():]))
    return out


def comment_lines(path, text):
    py = path.endswith(".py")
    for n, line in enumerate(text.splitlines(), 1):
        if py:
            if HASH_COMMENT.match(line):
                yield n, line
        elif LINE_COMMENT.match(line):
            yield n, line


def main():
    files = tracked()
    fileset = set(files)
    names = {}
    for f in files:
        names.setdefault(os.path.basename(f), []).append(f)
    by_suffix = {}
    for f in files:
        parts = f.split("/")
        for i in range(1, len(parts)):
            by_suffix.setdefault("/".join(parts[i:]), []).append(f)
    lengths = {}

    def length(f):
        if f not in lengths:
            with open(ROOT / f, errors="replace") as fh:
                lengths[f] = sum(1 for _ in fh)
        return lengths[f]

    def resolve(ref, citing):
        ref = re.sub(r"\.entry\.(cpp|rs)$", ".kernel.cpp", ref)
        if "/" not in ref:
            return names.get(ref, [])
        rel = os.path.normpath(os.path.join(os.path.dirname(citing), ref))
        if rel in fileset:
            return [rel]
        bare = ref
        while bare.startswith(("./", "../")):
            bare = bare.split("/", 1)[1]
        if bare in fileset:
            return [bare]
        return by_suffix.get(bare, [])

    bad = []
    checked = 0
    for f in files:
        if not f.startswith(SCOPE) or not SOURCE.search(f):
            continue
        try:
            text = (ROOT / f).read_text(errors="replace")
        except OSError:
            continue
        for n, line in comment_lines(f, text):
            line = URL.sub(" ", line)
            for m in PATH.finditer(line):
                token, first, last = m.group(1), m.group(2), m.group(3)
                for ref in expand(token):
                    if (os.path.basename(ref) in RUNTIME_NAMES or ref in EXTERNAL
                            or ref.startswith("OUT_DIR/")):
                        continue
                    checked += 1
                    hits = resolve(ref, f)
                    if not hits:
                        bad.append(f"{f}:{n}: names `{ref}`, which is no tracked file")
                        continue
                    if first:
                        hi = int(last or first)
                        if all(length(h) < hi for h in hits):
                            have = ", ".join(f"{h} has {length(h)}" for h in hits)
                            bad.append(f"{f}:{n}: cites `{ref}:{first}`"
                                       f"{'-' + last if last else ''}, past the end ({have})")
    print(f"comment references checked: {checked}, unresolved: {len(bad)}")
    if bad:
        print("\n".join(bad))
        print("\nA comment names a file or line that does not exist. Point it at the "
              "file that now holds the code, or say what the code does instead.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
