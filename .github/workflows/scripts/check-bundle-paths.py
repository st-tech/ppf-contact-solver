#!/usr/bin/env python3
"""A native distribution names no location outside its own folder.

THE PROPERTY. A person who unpacks a Linux, macOS or Windows distribution can
delete that folder and have nothing of the program left behind: every file the
server, the solver, the build worker and the frontend write lands inside it.
Two other guards hold that at run time (the tree's own path resolver refuses a
location outside a packaged tree, and the release jobs run each fresh bundle in
a sandbox that denies writes outside it). This one holds it at the SOURCE, in
seconds, so a change that would reach for the home directory or the system
temporary directory fails review before any bundle is built.

WHAT IS A HIT. Every expression that resolves a location outside the tree
without being told one:

  Rust      std::env::temp_dir, std::env::home_dir, the dirs / directories /
            home crates, env::var / var_os / set_var of HOME, USERPROFILE,
            TMPDIR, TEMP, TMP, XDG_*, APPDATA, LOCALAPPDATA, HOMEDRIVE,
            HOMEPATH, and a string literal that is a /tmp or ~ path.
  C, C++,   getenv / _wgetenv / _dupenv_s of the same variables, and the same
  ObjC, CUDA  literals.
  Python    tempfile.* without dir=, tempfile.gettempdir, os.path.expanduser,
            Path.home / Path.expanduser, os.environ / os.getenv of the same
            variables, platformdirs / appdirs, and a /tmp or ~ literal that is
            not a docstring.
  sh, bat   $HOME, $TMPDIR, ~/, /tmp, mktemp without a path, %TEMP%, %TMP%,
  (--dist)  %APPDATA%, %LOCALAPPDATA%, %USERPROFILE%, in the launchers a
            distribution ships.

Code is parsed, not grepped: Python through `ast` (so docstrings, comments and
aliases such as `import tempfile as tf` are understood), Rust and the C family
through a lexer that drops comments and keeps string literals whole, and whose
`#[cfg(test)]` items and `#[test]` functions are skipped (they never ship).

AND EVERY DISK ACCESS GOES THROUGH ONE MODULE PER LANGUAGE, which holds the
rule and is where any later rule on disk access goes:

  Rust      crates/ppf-cts-disk. A hit is std::fs::<fn>(, a bare fs::<fn>(,
            std::fs::File::open / create / create_new / options, a bare
            File::open or OpenOptions::new where std::fs's are imported,
            tokio::fs::*, std::os::*::fs::symlink*, and the Path methods
            .exists() .try_exists() .canonicalize() .read_link()
            .symlink_metadata() .read_dir(). (is_file, is_dir and metadata are
            also Metadata's and FileType's, so clippy, which knows types, holds
            those: clippy.toml, denied in unit-tests.yml.)
  Python    frontend/_disk_.py. A hit is open(, os.<file call>(, os.path.<disk
            query>(, shutil.*, tempfile.*, numpy's load / save / fromfile /
            loadtxt / savetxt, an array's .tofile, and pathlib's read_text /
            write_text / read_bytes / write_bytes / touch / iterdir.
  Tests     frontend/tests, held to every rule but the disk one (TEST_ROOTS).

WHERE A HIT MAY STAND. Inside the module of its language that owns the
decision (the CHOKEPOINTS below, each exempt from the rules it owns only); or
on a line carrying, or directly under a comment carrying,
`bundle-paths: allow -- <reason>`. The reason is required, so every exception
is a reviewed sentence rather than a silenced line.

    check-bundle-paths.py              scan the repository's sources
    check-bundle-paths.py --dist DIR   also scan the launchers a built
                                       distribution ships
    check-bundle-paths.py --self-test  plant one violation of each kind and
                                       require each to be caught

Exit 0 when clean; 1 with file:line for each hit; 2 on a usage error.
"""

import argparse
import ast
import os
import re
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# The sources whose code runs inside a native distribution.
RUST_ROOTS = [
    "crates/ppf-cts-disk/src",
    "crates/ppf-cts-server/src",
    "crates/ppf-cts-solver/src",
    "crates/ppf-cts-core/src",
    "crates/ppf-cts-py/src",
    "crates/ppf-cts-formats/src",
    "crates/ppf-cts-compute/src",
]
NATIVE_ROOTS = ["crates/ppf-cts-compute"]
PYTHON_ROOTS = ["frontend"]
# Test trees that never ship but run against the same code, scanned for every
# rule except "disk": a test writes its fixtures directly into the temporary
# directory pytest gives it, and that is what it is for. A test that reaches a
# location outside the tree by itself (the home directory, the system
# temporary directory) is still caught.
TEST_ROOTS = {"frontend/tests": {"disk"}}
# Directories under those roots that never ship or never run in a bundle.
SKIP_DIRS = {"tests", "test", "benches", "examples", "__pycache__", "target", "build", "proofs"}

# file -> the rules it owns, and so is exempt from: "env" (a location outside
# the tree taken from the environment or the system) and "disk" (a direct
# filesystem call).
CHOKEPOINTS = {
    "crates/ppf-cts-core/src/datamodel/app.rs": {"env"},
    "crates/ppf-cts-core/src/env_options.rs": {"env"},
    "frontend/_utils_.py": {"env"},
    "crates/ppf-cts-disk/src/lib.rs": {"env", "disk"},
    "frontend/_disk_.py": {"env", "disk"},
}

# What clippy.toml must forbid for the Rust half of the disk rule to hold
# where this lexer cannot see types.
CLIPPY_REQUIRED = {
    "std::fs::write", "std::fs::read", "std::fs::create_dir_all", "std::fs::remove_file",
    "std::fs::File::open", "std::fs::File::create", "std::fs::OpenOptions::new",
    "std::path::Path::exists", "std::path::Path::is_file", "std::path::Path::is_dir",
    "std::path::Path::metadata", "std::env::temp_dir", "std::env::home_dir",
    "tokio::fs::write", "tokio::fs::read",
}

ALLOW = re.compile(r"bundle-paths:\s*allow\s*--\s*\S")

SENSITIVE_VARS = {
    "HOME", "USERPROFILE", "TMPDIR", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA",
    "HOMEDRIVE", "HOMEPATH", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "XDG_STATE_HOME", "XDG_RUNTIME_DIR",
}


def outside_literal(value):
    """A string literal that is itself a location outside any tree."""
    v = value.strip()
    return (v == "/tmp" or v.startswith("/tmp/") or v == "~" or v.startswith("~/")
            or v.startswith("~\\") or v.startswith("/var/tmp"))


class Hit:
    def __init__(self, path, line, what, rule="env"):
        self.path, self.line, self.what, self.rule = path, line, what, rule

    def __str__(self):
        return f"{self.path}:{self.line}: {self.what}"


# ---------------------------------------------------------------------------
# Rust and the C family: a lexer, then token patterns.

def lex_c_like(text, rust):
    """Tokens (kind, value, line) with comments dropped and strings whole.

    kind is 'id', 'str', 'punct' or 'attr' (a Rust `#[...]` attribute, value
    its inner text with whitespace removed).
    """
    toks = []
    i, n, line = 0, len(text), 1
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
        elif c.isspace():
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if rust and text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            line += text.count("\n", i, j)
            i = j
        elif rust and re.match(r'b?r#*"', text[i:i + 8]):
            m = re.match(r'(b?r)(#*)"', text[i:])
            close = '"' + m.group(2)
            start = i + m.end()
            j = text.find(close, start)
            j = n if j < 0 else j
            toks.append(("str", text[start:j], line))
            line += text.count("\n", i, j)
            i = j + len(close)
        elif c == '"' or (c in "bLuU8" and text[i + 1:i + 2] == '"' and not (i and (text[i - 1].isalnum() or text[i - 1] == "_"))):
            j = i + 1 if c == '"' else i + 2
            start = j
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            toks.append(("str", text[start:j], line))
            line += text.count("\n", i, j)
            i = j + 1
        elif c == "'":
            m = re.match(r"'(\\.[^']*|[^'\\])'", text[i:])
            if m:
                toks.append(("str", m.group(1), line))
                i += m.end()
            else:  # a Rust lifetime or label
                i += 1
        elif rust and text.startswith("#[", i) or rust and text.startswith("#![", i):
            j = text.index("[", i) + 1
            depth = 1
            while j < n and depth:
                depth += {"[": 1, "]": -1}.get(text[j], 0)
                j += 1
            toks.append(("attr", re.sub(r"\s+", "", text[i:j]), line))
            line += text.count("\n", i, j)
            i = j
        elif c.isalpha() or c == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            toks.append(("id", text[i:j], line))
            i = j
        else:
            if text.startswith("::", i):
                toks.append(("punct", "::", line))
                i += 2
            else:
                toks.append(("punct", c, line))
                i += 1
    return toks


def drop_test_items(toks):
    """Remove every item a `#[cfg(test)]` or `#[test]` attribute marks."""
    out, i, n = [], 0, len(toks)
    while i < n:
        kind, value, _ = toks[i]
        if kind == "attr" and (value in ("#[test]", "#[cfg(test)]") or value.startswith("#[cfg(all(test")):
            # Skip further attributes, then the item up to its matching brace
            # (or its terminating semicolon for a braceless item).
            j = i + 1
            depth = 0
            while j < n:
                k, v, _ = toks[j]
                if k == "punct" and v == "{":
                    depth += 1
                elif k == "punct" and v == "}":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                elif k == "punct" and v == ";" and depth == 0:
                    j += 1
                    break
                j += 1
            i = j
            continue
        out.append(toks[i])
        i += 1
    return out


RUST_FS_FNS = {
    "read", "read_to_string", "write", "create_dir", "create_dir_all", "read_dir", "metadata",
    "symlink_metadata", "rename", "remove_file", "remove_dir", "remove_dir_all", "copy",
    "hard_link", "canonicalize", "read_link", "set_permissions",
}
RUST_FILE_CTORS = {"open", "create", "create_new", "options"}
RUST_PATH_METHODS = {"exists", "try_exists", "canonicalize", "read_link", "symlink_metadata", "read_dir"}


def std_fs_imports(toks):
    """The names `use std::fs::...` brings in: 'File', 'OpenOptions'."""
    out, i = set(), 0
    while i < len(toks):
        if toks[i][1] == "use":
            j = i
            seq = []
            while j < len(toks) and toks[j][1] != ";":
                seq.append(toks[j][1])
                j += 1
            text = "".join(seq[1:])
            if text.startswith("std::fs::"):
                rest = text[len("std::fs::"):]
                for name in ("File", "OpenOptions"):
                    if re.search(rf"(^|[{{,]){name}([,}}]|$)", rest):
                        out.add(name)
            i = j
        i += 1
    return out


def scan_rust_disk(rel, toks):
    hits = []
    imported = std_fs_imports(toks)
    vals = [t[1] for t in toks]
    for i, (kind, value, line) in enumerate(toks):
        if kind != "id":
            continue
        before = vals[i - 1] if i else ""
        after = vals[i + 1:i + 6]
        if value == "fs" and before == "::" and vals[i - 2:i - 1] == ["std"] and after[:1] == ["::"]:
            name = after[1] if len(after) > 1 else ""
            if name in RUST_FS_FNS and after[2:3] == ["("]:
                hits.append(Hit(rel, line, f"std::fs::{name}() bypasses ppf-cts-disk", "disk"))
            elif name == "File" and after[2:3] == ["::"] and after[3:4] and after[3] in RUST_FILE_CTORS:
                hits.append(Hit(rel, line, f"std::fs::File::{after[3]}() bypasses ppf-cts-disk", "disk"))
            elif name == "OpenOptions" and after[2:4] == ["::", "new"]:
                hits.append(Hit(rel, line, "std::fs::OpenOptions::new() bypasses ppf-cts-disk", "disk"))
        elif value == "fs" and before != "::" and after[:1] == ["::"] and len(after) > 2 \
                and after[1] in RUST_FS_FNS and after[2] == "(":
            hits.append(Hit(rel, line, f"fs::{after[1]}() bypasses ppf-cts-disk", "disk"))
        elif value == "fs" and before == "::" and vals[i - 2:i - 1] == ["tokio"]:
            hits.append(Hit(rel, line, "tokio::fs bypasses ppf-cts-disk (use ppf_cts_disk::tokio)", "disk"))
        elif value == "fs" and before == "::" and vals[i - 2:i - 1] in (["unix"], ["windows"]) \
                and after[:1] == ["::"] and len(after) > 1 and after[1].startswith("symlink"):
            hits.append(Hit(rel, line, f"{after[1]}() bypasses ppf-cts-disk", "disk"))
        elif value in imported and before != "::" and after[:1] == ["::"] and len(after) > 1 \
                and ((value == "File" and after[1] in RUST_FILE_CTORS) or (value == "OpenOptions" and after[1] == "new")):
            hits.append(Hit(rel, line, f"std::fs::{value}::{after[1]}() bypasses ppf-cts-disk", "disk"))
        elif value in RUST_PATH_METHODS and before == "." and after[:2] == ["(", ")"]:
            hits.append(Hit(rel, line, f".{value}() reads the disk past ppf-cts-disk (use PathExt::disk_{value})", "disk"))
    return hits


def scan_c_like(rel, text, rust):
    toks = lex_c_like(text, rust)
    if rust:
        toks = drop_test_items(toks)
    hits = scan_rust_disk(rel, toks) if rust else []
    for idx, (kind, value, line) in enumerate(toks):
        prev = [t[1] for t in toks[max(0, idx - 3):idx]]
        nxt = [t for t in toks[idx + 1:idx + 4]]
        if kind == "str" and outside_literal(value):
            hits.append(Hit(rel, line, f"literal {value!r} names a location outside the tree"))
        if kind != "id":
            continue
        if rust and value in ("temp_dir", "home_dir") and prev[-2:] == ["env", "::"]:
            hits.append(Hit(rel, line, f"std::env::{value}() resolves outside the tree"))
        if rust and value in ("dirs", "dirs_next", "directories", "home") and nxt[:1] and nxt[0][1] == "::":
            hits.append(Hit(rel, line, f"the {value} crate resolves locations outside the tree"))
        getter = (rust and value in ("var", "var_os", "set_var", "remove_var")) or \
                 (not rust and value in ("getenv", "_wgetenv", "secure_getenv", "_dupenv_s", "GetEnvironmentVariableA", "GetEnvironmentVariableW"))
        if getter and nxt[:1] and nxt[0][1] == "(":
            arg = next((t for t in toks[idx + 2:idx + 6] if t[0] == "str"), None)
            if arg and arg[1] in SENSITIVE_VARS:
                hits.append(Hit(rel, line, f"{value}({arg[1]!r}) reads a location outside the tree"))
    return hits


# ---------------------------------------------------------------------------
# Python: the ast.

TEMPFILE_MAKERS = {"mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryFile",
                   "SpooledTemporaryFile", "TemporaryDirectory"}
TEMPFILE_DIRS = {"gettempdir", "gettempdirb", "mktemp"}


def scan_python(rel, text):
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [Hit(rel, e.lineno or 0, f"does not parse: {e.msg}")]
    hits = []
    modules = {}   # local name -> module it names
    names = {}     # local name -> "module.attr"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                modules[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                if a.name.split(".")[0] in ("platformdirs", "appdirs"):
                    hits.append(Hit(rel, node.lineno, f"imports {a.name}, which resolves locations outside the tree"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                names[a.asname or a.name] = f"{node.module}.{a.name}"
            if node.module.split(".")[0] in ("platformdirs", "appdirs"):
                hits.append(Hit(rel, node.lineno, f"imports from {node.module}, which resolves locations outside the tree"))

    def dotted(expr):
        """The fully qualified name an attribute chain or a name refers to."""
        parts = []
        while isinstance(expr, ast.Attribute):
            parts.append(expr.attr)
            expr = expr.value
        if not isinstance(expr, ast.Name):
            return None
        head = expr.id
        if head in names:
            head = names[head]
        elif head in modules:
            head = modules[head]
        return ".".join([head] + parts[::-1])

    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                docstrings.add(id(body[0].value))

    def const_str(e):
        return e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else None

    shadowed_open = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "open"
                        and n in tree.body for n in tree.body)

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if outside_literal(node.value):
                hits.append(Hit(rel, node.lineno, f"literal {node.value!r} names a location outside the tree"))
        if isinstance(node, ast.Subscript):
            if dotted(node.value) == "os.environ" and const_str(node.slice) in SENSITIVE_VARS:
                hits.append(Hit(rel, node.lineno, f"os.environ[{const_str(node.slice)!r}] reads a location outside the tree"))
        if not isinstance(node, ast.Call):
            continue
        name = dotted(node.func) or ""
        kw = {k.arg for k in node.keywords}
        disk = python_disk_call(node, name, shadowed_open)
        if disk:
            hits.append(Hit(rel, node.lineno, f"{disk}() bypasses frontend/_disk_.py", "disk"))
        if name.startswith("tempfile."):
            attr = name.split(".", 1)[1]
            if attr in TEMPFILE_DIRS or (attr in TEMPFILE_MAKERS and "dir" not in kw):
                hits.append(Hit(rel, node.lineno, f"{name}() without dir= uses the system temporary directory"))
        if name in ("os.path.expanduser", "posixpath.expanduser", "ntpath.expanduser"):
            hits.append(Hit(rel, node.lineno, f"{name}() resolves the home directory"))
        if name.endswith("Path.home") or (isinstance(node.func, ast.Attribute) and node.func.attr in ("home", "expanduser")
                                          and "Path" in (dotted(node.func.value) or ast.unparse(node.func.value))):
            hits.append(Hit(rel, node.lineno, f"{ast.unparse(node.func)}() resolves the home directory"))
        if name in ("os.getenv", "os.environ.get", "os.environ.setdefault", "os.environ.pop", "os.putenv", "os.unsetenv"):
            arg = const_str(node.args[0]) if node.args else None
            if arg in SENSITIVE_VARS:
                hits.append(Hit(rel, node.lineno, f"{name}({arg!r}) reads a location outside the tree"))
    return hits


PY_OS_CALLS = {
    "open", "makedirs", "mkdir", "remove", "unlink", "rmdir", "removedirs", "rename", "renames",
    "replace", "symlink", "link", "listdir", "scandir", "walk", "stat", "lstat", "readlink",
    "truncate", "chmod", "utime", "mkfifo",
}
PY_OSPATH_CALLS = {"exists", "lexists", "isfile", "isdir", "islink", "getsize", "getmtime",
                   "getctime", "getatime", "realpath", "samefile"}
PY_NUMPY_CALLS = {"load", "save", "savez", "savez_compressed", "fromfile", "loadtxt", "savetxt",
                  "genfromtxt", "memmap"}
PY_PATHLIB_METHODS = {"read_text", "write_text", "read_bytes", "write_bytes", "touch", "iterdir"}


def python_disk_call(node, name, shadowed_open):
    """The disk call *node* makes directly, or None."""
    if isinstance(node.func, ast.Name) and node.func.id == "open" and not shadowed_open:
        return "open"
    head, _, attr = name.rpartition(".")
    if head == "os" and attr in PY_OS_CALLS:
        return name
    if head in ("os.path", "posixpath", "ntpath") and attr in PY_OSPATH_CALLS:
        return name
    if head in ("shutil", "tempfile", "io") and (head != "io" or attr == "open"):
        return name
    if head in ("numpy", "np") and attr in PY_NUMPY_CALLS:
        return name
    if isinstance(node.func, ast.Attribute) and node.func.attr in PY_PATHLIB_METHODS:
        return f"<path>.{node.func.attr}"
    if (isinstance(node.func, ast.Attribute) and node.func.attr == "tofile"
            and not (isinstance(node.func.value, ast.Name) and node.func.value.id == "_disk_")):
        return "<array>.tofile"
    return None


# ---------------------------------------------------------------------------
# Shell and batch launchers of a built distribution.

SH_PATTERNS = [
    (re.compile(r"\$\{?HOME\b"), "$HOME"),
    (re.compile(r"\$\{?TMPDIR\b"), "$TMPDIR"),
    (re.compile(r"\$\{?XDG_[A-Z_]+"), "$XDG_*"),
    (re.compile(r"(^|[\s=:\"'])~/"), "~/"),
    (re.compile(r"(^|[\s=:\"'(])/tmp\b"), "/tmp"),
    (re.compile(r"\bmktemp\b(?![^\n]*(\$ROOT|\$PKG|\$DIST|\$STATE|-p\s))"), "mktemp without a path in the tree"),
]
BAT_PATTERNS = [
    (re.compile(r"%(TEMP|TMP|APPDATA|LOCALAPPDATA|USERPROFILE|HOMEPATH|HOMEDRIVE)%", re.I), "%{}%"),
    (re.compile(r"\$env:(TEMP|TMP|APPDATA|LOCALAPPDATA|USERPROFILE)\b", re.I), "$env:{}"),
]


def scan_script(rel, text, batch):
    hits = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if batch:
            if re.match(r"(?i)(rem\b|::)", line):
                continue
            for pat, label in BAT_PATTERNS:
                m = pat.search(line)
                if m:
                    hits.append(Hit(rel, lineno, f"{label.format(m.group(1).upper())} names a location outside the tree"))
        else:
            if line.startswith("#"):
                continue
            code = re.sub(r"\s#.*$", "", line)
            for pat, label in SH_PATTERNS:
                if pat.search(code):
                    hits.append(Hit(rel, lineno, f"{label} names a location outside the tree"))
    return hits


# ---------------------------------------------------------------------------


def allowed(lines, hit):
    """The hit's line, or the comment lines directly above it, carry an allow."""
    idx = hit.line - 1
    if 0 <= idx < len(lines) and ALLOW.search(lines[idx]):
        return True
    j = idx - 1
    while j >= 0 and re.match(r"\s*(//|#|REM\b|::|--)", lines[j], re.I):
        if ALLOW.search(lines[j]):
            return True
        j -= 1
    return False


def walk(root_rel, exts):
    root = os.path.join(REPO, root_rel)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(filenames):
            if f == "build.rs" or f in ("tests.rs",) or f.endswith("_tests.rs"):
                continue
            if os.path.splitext(f)[1] in exts:
                yield os.path.relpath(os.path.join(dirpath, f), REPO).replace(os.sep, "/")


def scan_file(rel, base=REPO):
    path = os.path.join(base, rel)
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    ext = os.path.splitext(rel)[1].lower()
    if ext == ".rs":
        hits = scan_c_like(rel, text, rust=True)
    elif ext in (".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".cuh", ".m", ".mm", ".metal"):
        hits = scan_c_like(rel, text, rust=False)
    elif ext == ".py":
        hits = scan_python(rel, text)
    elif ext in (".bat", ".cmd", ".ps1"):
        hits = scan_script(rel, text, batch=True)
    else:
        hits = scan_script(rel, text, batch=False)
    owned = set(CHOKEPOINTS.get(rel, set()))
    for root, rules in TEST_ROOTS.items():
        if rel.startswith(root + "/"):
            owned |= rules
    lines = text.splitlines()
    return [h for h in hits if h.rule not in owned and not allowed(lines, h)]


def repo_files():
    for r in RUST_ROOTS:
        yield from walk(r, {".rs"})
    for r in NATIVE_ROOTS:
        yield from walk(r, {".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".cuh", ".m", ".mm"})
    for r in PYTHON_ROOTS:
        yield from walk(r, {".py"})
    for r in TEST_ROOTS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(REPO, r)):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for f in sorted(filenames):
                if f.endswith(".py"):
                    yield os.path.relpath(os.path.join(dirpath, f), REPO).replace(os.sep, "/")


def dist_scripts(dist):
    """The launchers and scripts a built distribution ships, outside its
    bundled interpreter and toolkits (third-party code the sandboxed run
    covers instead)."""
    # mingit is Git for Windows' own scripts (its ARM64 build ships far more of
    # them than the x64 one): third-party like python, and the confined run
    # (run-confined.ps1) covers it by denying every write outside the tree.
    skip = {"python", "mingit", "lib", "bin", "target", "local", "cache", "licenses", "examples", "crates", "frontend"}
    for dirpath, dirnames, filenames in os.walk(dist):
        rel_dir = os.path.relpath(dirpath, dist)
        if rel_dir == ".":
            dirnames[:] = [d for d in dirnames if d not in skip]
        for f in filenames:
            p = os.path.join(dirpath, f)
            ext = os.path.splitext(f)[1].lower()
            is_script = ext in (".sh", ".bat", ".cmd", ".ps1", ".command")
            if not is_script and ext == "" and os.path.getsize(p) < 1 << 20:
                with open(p, "rb") as fh:
                    is_script = fh.read(2) == b"#!"
            if is_script:
                yield os.path.relpath(p, dist).replace(os.sep, "/")


def clippy_config_hits():
    """clippy.toml must exist and forbid what the lexer cannot see."""
    import tomllib

    path = os.path.join(REPO, "clippy.toml")
    if not os.path.isfile(path):
        return [Hit("clippy.toml", 0, "is missing: the Rust half of the disk rule needs it", "disk")]
    with open(path, "rb") as fh:  # bundle-paths: allow -- CI tool, never shipped
        listed = {e["path"] if isinstance(e, dict) else e
                  for e in tomllib.load(fh).get("disallowed-methods", [])}
    return [Hit("clippy.toml", 0, f"does not forbid {m}", "disk") for m in sorted(CLIPPY_REQUIRED - listed)]


def run(dist=None):
    hits = clippy_config_hits()
    count = 0
    for rel in repo_files():
        count += 1
        hits += scan_file(rel)
    if dist:
        for rel in dist_scripts(dist):
            count += 1
            hits += [Hit(f"<dist>/{h.path}", h.line, h.what) for h in scan_file(rel, base=dist)]
    for h in hits:
        print(f"ERROR {h}")
    if hits:
        print(f"{len(hits)} hit(s) in {count} files. Resolve a location through the tree's path "
              "resolver (crates/ppf-cts-core/src/datamodel/app.rs, frontend/_utils_.py) and a "
              "disk call through the disk module (crates/ppf-cts-disk, frontend/_disk_.py), or "
              "mark a line that never runs in a distribution with "
              "`bundle-paths: allow -- <reason>`.")
        return 1
    print(f"check-bundle-paths: {count} files, no location outside the tree, every disk "
          "access through the disk module.")
    return 0


PLANTS = [
    ("crates/ppf-cts-server/src/planted.rs", 'fn f() { let p = std::env::temp_dir().join("x"); }\n'),
    ("crates/ppf-cts-server/src/planted2.rs", 'fn f() { let h = std::env::var_os("HOME"); }\n'),
    ("crates/ppf-cts-solver/src/planted.rs", 'fn f() { std::fs::write("/tmp/ppf-log", b"x").unwrap(); }\n'),
    ("crates/ppf-cts-compute/metal/planted.mm", 'const char *h = getenv("HOME");\n'),
    ("frontend/planted.py", "import tempfile as tf\nf = tf.NamedTemporaryFile()\n"),
    ("frontend/planted2.py", "import os\nd = os.path.expanduser('~/.cache/x')\n"),
    ("frontend/planted3.py", "from pathlib import Path\nd = Path.home() / 'x'\n"),
    ("frontend/planted4.py", "import os\nd = os.environ.get('TMPDIR')\n"),
    ("crates/ppf-cts-server/src/planted3.rs", "use std::fs;\nfn f(p: &Path) { fs::write(p, b\"x\").unwrap(); }\n"),
    ("crates/ppf-cts-server/src/planted4.rs", "use std::fs::File;\nfn f(p: &Path) { let _ = File::create(p); }\n"),
    ("crates/ppf-cts-server/src/planted5.rs", "async fn f(p: &Path) { tokio::fs::write(p, b\"x\").await.unwrap(); }\n"),
    ("crates/ppf-cts-solver/src/planted2.rs", "fn f(p: &Path) -> bool { p.exists() }\n"),
    ("frontend/planted5.py", "def f(p):\n    with open(p, 'w') as fh:\n        fh.write('x')\n"),
    ("frontend/planted6.py", "import os as _os\ndef f(p):\n    _os.makedirs(p)\n"),
    ("frontend/planted7.py", "import numpy as np\ndef f(p, a):\n    np.save(p, a)\n"),
    ("frontend/planted8.py", "import shutil\ndef f(p):\n    shutil.rmtree(p)\n"),
    ("frontend/planted9.py", "def f(p):\n    p.write_text('x')\n"),
    ("frontend/planted10.py", "def f(a, p):\n    a.tofile(p)\n"),
    ("frontend/tests/_planted_.py", "import tempfile\nd = tempfile.mkdtemp()\n"),
]
CLEAN = [
    ("crates/ppf-cts-server/src/clean.rs",
     '#[cfg(test)]\nmod tests { fn t() { let p = std::env::temp_dir(); } }\n'
     '// std::env::temp_dir() in a comment\nfn f() { let s = "std::env::temp_dir"; }\n'
     'fn g() {\n    // bundle-paths: allow -- dev-only probe\n    let h = std::env::var_os("HOME");\n}\n'),
    ("frontend/clean.py",
     '"""Example: MeshManager("/tmp/cache")."""\nfrom . import _disk_\n'
     'def f(root):\n    """Writes /tmp/x in the docs only."""\n    return _disk_.makedirs(root)\n'),
    ("frontend/tests/_clean_.py",
     "def test_f(tmp_path):\n    with open(tmp_path / 'x', 'w') as fh:\n        fh.write('x')\n"),
    ("crates/ppf-cts-server/src/clean2.rs",
     "use ppf_cts_disk::PathExt as _;\nfn f(p: &Path) { ppf_cts_disk::write(p, b\"x\").unwrap(); "
     "let _ = ppf_cts_disk::File::create(p); let _ = p.disk_exists(); "
     "let _ = entry.file_type().is_dir(); }\n"
     "#[cfg(test)]\nmod tests { use std::fs; fn t(p: &Path) { fs::write(p, b\"x\").unwrap(); } }\n"),
]


def self_test():
    """Each planted violation is caught, and none of the clean forms is."""
    global REPO
    saved = REPO
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:  # bundle-paths: allow -- CI tool, never shipped
        REPO = tmp
        for rel, body in PLANTS + CLEAN:
            os.makedirs(os.path.join(tmp, os.path.dirname(rel)), exist_ok=True)
            with open(os.path.join(tmp, rel), "w") as fh:
                fh.write(body)
        for rel, _ in PLANTS:
            got = scan_file(rel, tmp)
            print(f"planted {rel}: {'caught' if got else 'MISSED'} {[str(h) for h in got]}")
            failures += not got
        for rel, _ in CLEAN:
            got = scan_file(rel, tmp)
            print(f"clean   {rel}: {'clean' if not got else 'FALSE HIT'} {[str(h) for h in got]}")
            failures += bool(got)
    REPO = saved
    print("self-test:", "PASS" if not failures else f"FAIL ({failures})")
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dist", help="also scan the launchers of this built distribution")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.dist and not os.path.isdir(a.dist):
        print(f"no distribution at {a.dist}", file=sys.stderr)
        return 2
    return run(a.dist)


if __name__ == "__main__":
    sys.exit(main())
