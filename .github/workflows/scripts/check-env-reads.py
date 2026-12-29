#!/usr/bin/env python3
"""The solver binary, and each language unit of the compute crate, reads its
environment in ONE file.

`crates/ppf-cts-solver/src/env_options.rs` names every variable once, with its
meaning in the table at the top. This refuses:

  - an `env::var`, `env::var_os` or `env::vars` call anywhere else in the
    crate's `src/` (outside `src/kernels/`), except in a test child process
    that `signal_sidecar.rs` spawns on itself;
  - a `PPF_*` variable read in `env_options.rs` that its table does not list;
  - a `PPF_*` variable in the table that no script, workflow, test, tool, doc,
    example or add-on file sets, other than the ones on the short list of
    variables a build or a rig sets from outside this repository's text.

`crates/ppf-cts-compute` is held to the same three rules, once per unit:

  - its Rust library reads only in `src/env_options.rs`; its build-script API
    (`build.rs`, `src/build/`, `cpu/recipe.rs`) reads only what cargo sets
    and the build-time table of that file;
  - a C, C++, Objective-C++ or HIP source reads only in its backend's file:
    `cuda/backend/backend.cu`, `rocm/backend/backend.hip`,
    `metal/env_options.hpp`. CUDA and ROCm cannot share one, because neither
    backend includes the other's sources;
  - each registry's table and its reads agree, and every `PPF_*` name in a
    table is set or named somewhere other than the crate's own Rust and
    C-family sources (a recipe in the crate counts), other than the short
    list below.

`crates/ppf-cts-core` and `crates/ppf-cts-formats` likewise:

  - a library reads only in its `src/env_options.rs`, and its tests and
    benches read nothing; a crate with no such file (formats) reads nothing;
  - `build.rs` names each variable literally, and each is in that file's
    table, or is one cargo sets;
  - the table and the reads agree, the `TREE_ENV_DIRS` names counting as read
    (`env_options::tree_dir`), and every `PPF_*` name is set or named outside
    the crate's own Rust sources.

And the other direction, over the solver's recipes, scripts and workflows: a
`PPF_*` variable that one of them sets is named somewhere other than where it
is set, so no recipe passes a variable that nothing reads.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "crates" / "ppf-cts-solver" / "src"
REGISTRY = SRC / "env_options.rs"
# Test-only readers: the child side of a test that re-executes its own binary.
ALLOWED_FILES = {"signal_sidecar.rs"}
# Diagnostics read for a person at a terminal. Nothing in the repository sets
# them, and that is their design, so they are listed here instead of failing.
# Adding a name here is a decision; a variable nothing sets is otherwise removed.
UNSET_BY_DESIGN = {
    "PPF_LOCK_PROBE",
    "PPF_DUMP_MG_ON_BREAKDOWN", "PPF_DUMP_DIR",
}

CALL = re.compile(r"\benv::(var|var_os|vars|vars_os)\b")


COMPUTE = ROOT / "crates" / "ppf-cts-compute"
COMPUTE_RUST_REGISTRY = "src/env_options.rs"
# The build-script API: another compilation, which reads what cargo sets and
# the build-time table of the registry.
COMPUTE_BUILD_FILES = {"build.rs", "cpu/recipe.rs"}
COMPUTE_BUILD_DIR = "src/build/"
# One file per C-family backend. CUDA and ROCm cannot share a header: neither
# backend includes the other's sources.
COMPUTE_CXX_REGISTRIES = (
    "cuda/backend/backend.cu",
    "rocm/backend/backend.hip",
    "metal/env_options.hpp",
)
CXX_SUFFIXES = (".cu", ".cuh", ".hip", ".hiph", ".mm", ".hpp", ".h", ".cpp", ".c")
CXX_CALL = re.compile(r"\b(?:getenv|secure_getenv|_wgetenv|_dupenv_s|GetEnvironmentVariable[AW]?)\s*\(")
CXX_READ = re.compile(r"\bgetenv\s*\(\s*(?:\"([A-Z0-9_]+)\"|([A-Za-z_]\w*))\s*\)")
CXX_CONST = re.compile(r"\b([A-Za-z_]\w*)\s*\[\]\s*=\s*\"([A-Z0-9_]+)\"")
RUST_READ = re.compile(r'(?:env::var(?:_os)?|flag_once)\(\s*(?:&[A-Z]+,\s*)?"([A-Z0-9_]+)"\s*\)')
TABLE_ROW = re.compile(r"^\s*(?://!?|//) \| `([A-Z0-9_]+)` \|", re.M)
def code_lines(text):
    """(number, line) for every line that is not a whole-line comment."""
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        yield number, line.split("//")[0]


def set_outside_sources(name):
    """Files naming `name` other than the crate's own Rust and C-family
    sources: a workflow, a script, a doc, or a recipe such as a Makefile."""
    hits = subprocess.run(
        ["git", "grep", "-l", "-w", name, "--", "."],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.split()
    return [h for h in hits if not (h.startswith("crates/ppf-cts-compute/")
                                    and h.endswith((".rs",) + CXX_SUFFIXES))]


def check_compute(bad):
    tracked = subprocess.run(
        ["git", "ls-files", "--", "crates/ppf-cts-compute"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()
    rels = sorted(t[len("crates/ppf-cts-compute/"):] for t in tracked)
    registry_text = (COMPUTE / COMPUTE_RUST_REGISTRY).read_text()
    tables = set(TABLE_ROW.findall(registry_text))
    runtime_read = set(RUST_READ.findall(registry_text))
    build_read = set()
    for rel in rels:
        path = COMPUTE / rel
        if rel.endswith(".rs") and rel != COMPUTE_RUST_REGISTRY:
            build = rel in COMPUTE_BUILD_FILES or rel.startswith(COMPUTE_BUILD_DIR)
            for number, line in code_lines(path.read_text()):
                if not CALL.search(line):
                    continue
                names = RUST_READ.findall(line)
                if not build:
                    bad.append(f"ppf-cts-compute/{rel}:{number}: environment read outside "
                               f"{COMPUTE_RUST_REGISTRY}: {line.strip()}")
                    continue
                if not names:
                    bad.append(f"ppf-cts-compute/{rel}:{number}: a build-time read must "
                               f"name its variable literally: {line.strip()}")
                for name in names:
                    if name.startswith("CARGO_") or name == "OUT_DIR":
                        continue
                    build_read.add(name)
                    if name not in tables:
                        bad.append(f"ppf-cts-compute/{rel}:{number}: build-time read of "
                                   f"{name}, which {COMPUTE_RUST_REGISTRY}'s table does not list")
        elif rel.endswith(CXX_SUFFIXES) and rel not in COMPUTE_CXX_REGISTRIES:
            for number, line in code_lines(path.read_text(errors="replace")):
                if CXX_CALL.search(line):
                    bad.append(f"ppf-cts-compute/{rel}:{number}: environment read outside "
                               f"its backend's registry: {line.strip()}")
    for name in sorted(runtime_read - tables):
        bad.append(f"{COMPUTE_RUST_REGISTRY} reads {name}, which its table does not list")
    for name in sorted(tables - runtime_read - build_read):
        bad.append(f"{COMPUTE_RUST_REGISTRY} lists {name}, which no file of the crate reads")
    names = set(tables)
    for rel in COMPUTE_CXX_REGISTRIES:
        text = (COMPUTE / rel).read_text()
        table = set(TABLE_ROW.findall(text))
        consts = dict(CXX_CONST.findall(text))
        read = set()
        for number, line in code_lines(text):
            for literal, ident in CXX_READ.findall(line):
                if literal:
                    read.add(literal)
                elif ident in consts:
                    read.add(consts[ident])
                else:
                    bad.append(f"ppf-cts-compute/{rel}:{number}: getenv of {ident}, "
                               f"which names no variable this check can read")
        for name in sorted(read - table):
            bad.append(f"ppf-cts-compute/{rel} reads {name}, which its table does not list")
        for name in sorted(table - read):
            bad.append(f"ppf-cts-compute/{rel} lists {name}, which nothing there reads")
        names |= table
    for name in sorted(n for n in names if n.startswith("PPF_")):
        if not set_outside_sources(name):
            bad.append(f"{name} is read by ppf-cts-compute but no script, workflow, test, "
                       f"tool, doc or example sets or names it")
    return len(names)


# Library crates held to one registry each, and the files of each that are
# not the library's own reads: the source text of a child program a test
# compiles and runs.
LIB_CRATES = {
    "ppf-cts-core": {"src/datamodel/session/tests.rs"},
    "ppf-cts-formats": set(),
}
LIB_REGISTRY = "src/env_options.rs"
TREE_ROW = re.compile(r'\(\s*"([A-Z0-9_]+)"\s*,\s*"[^"]*"\s*\)')
# Mixed case too: Windows names some of its variables so (`ComSpec`).
LIB_READ = re.compile(r'env::var(?:_os)?\(\s*"([A-Za-z0-9_]+)"\s*\)')
LIB_TABLE_ROW = re.compile(r"^\s*//! \| `([A-Za-z0-9_]+)` \|", re.M)


def check_lib(crate, skip, bad):
    base = ROOT / "crates" / crate
    tracked = subprocess.run(
        ["git", "ls-files", "--", f"crates/{crate}"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()
    rels = sorted(t[len(f"crates/{crate}/"):] for t in tracked if t.endswith(".rs"))
    registry = base / LIB_REGISTRY
    text = registry.read_text() if registry.exists() else ""
    table = set(LIB_TABLE_ROW.findall(text))
    tree = set()
    if "TREE_ENV_DIRS" in text:
        start = text.index("TREE_ENV_DIRS: ")
        tree = set(TREE_ROW.findall(text[start:text.index("];", start)]))
    read = set(LIB_READ.findall(text))
    build_read = set()
    for rel in rels:
        if rel == LIB_REGISTRY or rel in skip:
            continue
        for number, line in code_lines((base / rel).read_text()):
            if not CALL.search(line):
                continue
            if rel != "build.rs":
                bad.append(f"{crate}/{rel}:{number}: environment read outside "
                           f"{LIB_REGISTRY}: {line.strip()}")
                continue
            names = LIB_READ.findall(line)
            if not names:
                bad.append(f"{crate}/build.rs:{number}: a build-time read must name its "
                           f"variable literally: {line.strip()}")
            for name in names:
                if name.startswith("CARGO_") or name == "OUT_DIR":
                    continue
                build_read.add(name)
                if name not in table:
                    bad.append(f"{crate}/build.rs:{number}: build-time read of {name}, "
                               f"which {LIB_REGISTRY}'s table does not list")
    if "tree_dir(" in text and not tree:
        bad.append(f"{crate}/{LIB_REGISTRY} reads through tree_dir but lists no TREE_ENV_DIRS")
    for name in sorted(read - table):
        bad.append(f"{crate}/{LIB_REGISTRY} reads {name}, which its table does not list")
    for name in sorted(table - read - build_read):
        bad.append(f"{crate}/{LIB_REGISTRY} lists {name}, which no file of the crate reads")
    for name in sorted(n for n in table | tree if n.startswith("PPF_")):
        hits = subprocess.run(
            ["git", "grep", "-l", "-w", name, "--", "."],
            cwd=ROOT, capture_output=True, text=True,
        ).stdout.split()
        if not [h for h in hits if not (h.startswith(f"crates/{crate}/") and h.endswith(".rs"))]:
            bad.append(f"{name} is read by {crate} but no script, workflow, test, tool, "
                       f"doc or example sets or names it")
    return len(table | tree)


# A `PPF_*` name being given a value: a shell, make or batch assignment, a
# workflow `env:` key, a Python `environ[...]` store or a PowerShell `$env:`.
SETTERS = (
    re.compile(r"(?<![$\w{%!])(_?PPF_[A-Z0-9_]+)=(?!=)"),
    re.compile(r"^\s*(PPF_[A-Z0-9_]+):\s"),
    re.compile(r"""\b(?:environ|env)\[["'](PPF_[A-Z0-9_]+)["']\]\s*=(?!=)"""),
    re.compile(r"\$env:(PPF_[A-Z0-9_]+)\s*=(?!=)"),
)
ANY_NAME = re.compile(r"(?<!\w)_?PPF_[A-Z0-9_]+")
COMMENT = re.compile(r"\s*(#|//|/\*|\*|::|(?i:rem)\b)")
# The add-on and the server answer to their own checks.
NOT_SOLVER = ("blender_addon/", "crates/ppf-cts-server/")


def check_set_only(bad):
    """A variable that is set must be named somewhere other than a setter."""
    hits = subprocess.run(
        ["git", "grep", "-n", "-I", "PPF_", "--", ".", ":!*.md", ":!*.ipynb",
         ":!" + str(Path(__file__).resolve().relative_to(ROOT))],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    set_at, read = {}, set()
    for hit in hits:
        path, number, line = hit.split(":", 2)
        if COMMENT.match(line):
            continue
        spans = set()
        for setter in SETTERS:
            for m in setter.finditer(line):
                spans.add(m.start(1))
                if not path.startswith(NOT_SOLVER):
                    set_at.setdefault(m.group(1), f"{path}:{number}")
        read.update(m.group() for m in ANY_NAME.finditer(line) if m.start() not in spans)
    for name in sorted(set(set_at) - read):
        bad.append(f"{set_at[name]}: sets {name}, which nothing reads")
    return len(set_at)


def main() -> int:
    bad = []
    for path in sorted(SRC.rglob("*.rs")):
        rel = path.relative_to(SRC)
        if rel.parts[0] == "kernels" or path == REGISTRY or path.name in ALLOWED_FILES:
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("//"):
                continue
            if CALL.search(line):
                bad.append(f"{rel}:{number}: environment read outside env_options.rs: {line.strip()}")
    text = REGISTRY.read_text()
    table = {m.group(1) for m in re.finditer(r"^//! \| `([A-Z_]+)` \|", text, re.M)}
    read = set(re.findall(r'(?:env::var(?:_os)?|flag_once)\(\s*(?:&[A-Z]+,\s*)?"([A-Z_]+)"\)', text))
    for name in sorted(read - table):
        bad.append(f"env_options.rs reads {name}, which its table does not list")
    for name in sorted(table - read - {"PPF_RESUMED_FROM_LAUNCH"}):
        bad.append(f"env_options.rs lists {name}, which nothing there reads")
    for name in sorted(n for n in table if n.startswith("PPF_") and n not in UNSET_BY_DESIGN):
        hits = subprocess.run(
            ["git", "grep", "-l", "-w", name, "--", ".", ":!crates/ppf-cts-solver/src/env_options.rs"],
            cwd=ROOT, capture_output=True, text=True,
        ).stdout.split()
        outside = [h for h in hits if not h.startswith("crates/ppf-cts-solver/src/")]
        if not outside:
            bad.append(f"{name} is read but no script, workflow, test, tool, doc or example sets it")
    compute = check_compute(bad)
    libs = {crate: check_lib(crate, skip, bad) for crate, skip in LIB_CRATES.items()}
    set_count = check_set_only(bad)
    for line in bad:
        print(line)
    if bad:
        print(f"{len(bad)} problem(s)")
        return 1
    print(f"ok: {len(table)} variables, all read in env_options.rs")
    print(f"ok: ppf-cts-compute: {compute} variables, each read in its unit's one file")
    for crate, count in libs.items():
        print(f"ok: {crate}: {count} variables, all read in {LIB_REGISTRY}" if count
              else f"ok: {crate}: reads no environment variable")
    print(f"ok: {set_count} variables set by a recipe, script or workflow, each one read")
    return 0


if __name__ == "__main__":
    sys.exit(main())
