#!/usr/bin/env python3
# Credit: Thomas Boni, for security patch support (reported by email).
"""Guard the CI pipeline against supply-chain and token-abuse mistakes.

A workflow runs code on a runner that may hold a cloud role, an OIDC token or
a write-scoped GITHUB_TOKEN. Whoever controls that code controls those. This
checker reads each workflow as YAML (a node tree, so every finding carries its
line) and refuses the patterns below. It reads structure; it does not grep.

Refused (exit 1; copy-to-pub-main.py turns each into a leak-gate hit):

  unpinned-action     `uses: owner/repo@ref` where ref is not a 40-hex commit
                      SHA. Tags and branches move; a SHA does not. Applies to
                      steps, reusable-workflow calls and composite actions.
                      `./local` paths are exempt; `docker://image` needs
                      `@sha256:<digest>`.
  trigger             `pull_request_target` or `workflow_run`: they run with
                      secrets and a write token on behalf of untrusted code.
  permissions-missing no top-level `permissions:` (the repository default may
                      be read-write) unless every job sets its own.
  permissions-wide    `write-all` / `read-all`, or `id-token: write` or any
                      `write` scope at TOP level. Grant writes per job, so a
                      job that needs none holds none.
  injection           an attacker-controlled context (issue or PR title and
                      body, branch name, commit message, comment, ...) inside
                      a `run:` script or `github-script`. The text is pasted
                      into the script before the shell parses it. Pass it
                      through `env:` and read "$VAR" instead.
  pipe-to-shell       `curl ... | sh`, `wget ... | bash`, `bash <(curl ...)`:
                      runs whatever the server returns at that moment.
  self-hosted         `runs-on: self-hosted` (persistent runner state that a
                      pull request can poison).
  secrets-inherit     `secrets: inherit` into a reusable workflow that is not
                      in this repository.
  unsecure-commands   ACTIONS_ALLOW_UNSECURE_COMMANDS set anywhere.
  unpinned-pip        a `pip install` in a `run:` script that passes neither a
                      constraints file (-c) nor a requirements file (-r) and
                      names a package without `==`. The workflows pass
                      .github/requirements-ci.txt, which fixes every package and
                      each dependency it pulls.
  unpinned-image      a container image without an @sha256: digest: a
                      `*_IMAGE` variable in an env block, a job `container:`,
                      a service `image:`, and every FROM of a Dockerfile.

Reported, not refused (WARNINGS): `inputs.*` / `github.event.inputs.*` inside
a `run:` script. Only someone who can already dispatch the workflow controls
it, but it is the same shape as an injection; prefer `env:`.

A finding is cleared by fixing the workflow, never by loosening a rule here.

Usage:
    python3 check-workflow-security.py                 # every workflow in the repo
    python3 check-workflow-security.py FILE.yml ...    # named files
    python3 check-workflow-security.py --self-test     # prove each rule fires
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # fail closed: a guard that cannot parse reports nothing
    yaml = None

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
EXPR_RE = re.compile(r"\$\{\{(.*?)\}\}", re.S)

# Contexts an outsider controls. A pull request's author picks its title,
# body, branch and commit messages without any write access to this repo.
UNTRUSTED = re.compile(
    r"""^\s*(
        github\.head_ref
      | github\.event\.(
            issue\.(title|body)
          | pull_request\.(title|body|head\.(ref|label)|head\.repo\.(default_branch|description|homepage))
          | comment\.body
          | review\.body
          | review_comment\.body
          | discussion\.(title|body)
          | pages\.[^.\s]+\.page_name
          | commits\.[^.\s]+\.(message|author\.(email|name))
          | head_commit\.(message|author\.(email|name))
          | workflow_run\.(head_branch|head_commit\.(message|author\.(email|name))|head_repository\.description|pull_requests\.[^.\s]+\.head\.(ref|repo\.name))
          | (pull_request|issue|comment|review|discussion)\.user\.(login|name)
        )
    )\b""",
    re.X,
)
DISPATCH_INPUT = re.compile(r"^\s*(github\.event\.inputs\.|inputs\.)")

PIPE_TO_SHELL = re.compile(
    r"(\b(curl|wget)\b[^\n|;&]*\|\s*(sudo\s+(-\S+\s+)*)?(ba|z|da|k)?sh\b"
    r"|\b(ba|z|da|k)?sh\b[^\n]*<\(\s*(curl|wget)\b"
    r"|\b(ba|z|da|k)?sh\s+-c\s+[\"']?\$\(\s*(curl|wget)\b)"
)

PIP_INSTALL = re.compile(r"(?:^|[\s;&|(])(?:pip3?|-m\s+pip)\s+install\b([^\n;&|]*)")

Hit = tuple  # (line, label, match, snippet)


# ---- YAML node helpers ------------------------------------------------------

def _items(node):
    """(key text, key node, value node) of a mapping; [] for anything else."""
    if node is None or not isinstance(node, yaml.MappingNode):
        return []
    return [(k.value, k, v) for k, v in node.value if isinstance(k, yaml.ScalarNode)]


def _get(node, key):
    for name, _k, v in _items(node):
        if name == key:
            return v
    return None


def _scalar(node):
    return node.value if isinstance(node, yaml.ScalarNode) else None


def _line(node) -> int:
    return node.start_mark.line + 1


def _snippet(lines: list[str], node) -> str:
    i = node.start_mark.line
    return lines[i].strip()[:160] if 0 <= i < len(lines) else ""


# ---- rules ------------------------------------------------------------------

def _check_uses(ref: str, node, lines, out: list) -> None:
    ref = ref.strip()
    if ref.startswith("./"):
        return
    if ref.startswith("docker://"):
        if "@" not in ref or not DIGEST_RE.match(ref.rsplit("@", 1)[1]):
            out.append((_line(node), "unpinned-action", ref, _snippet(lines, node)))
        return
    if "@" not in ref or not SHA_RE.match(ref.rsplit("@", 1)[1]):
        out.append((_line(node), "unpinned-action", ref, _snippet(lines, node)))


def _check_pip(text: str, node, lines, out: list) -> None:
    joined = re.sub(r"\\\n\s*", " ", text)
    for m in PIP_INSTALL.finditer(joined):
        args = m.group(1).split()
        if any(a in ("-c", "--constraint", "-r", "--requirement") for a in args):
            continue
        loose = [a for a in args
                 if not a.startswith("-") and "==" not in a and "@" not in a]
        if loose:
            out.append((_line(node), "unpinned-pip", "pip install " + " ".join(loose)[:60],
                        _snippet(lines, node)))


def _check_script(text: str, node, lines, out: list, warnings: list) -> None:
    _check_pip(text, node, lines, out)
    for m in EXPR_RE.finditer(text):
        expr = m.group(1)
        if UNTRUSTED.match(expr):
            out.append((_line(node), "injection", "${{" + expr + "}}",
                        _snippet(lines, node)))
        elif DISPATCH_INPUT.match(expr):
            warnings.append((_line(node), "inputs-in-script",
                             "${{" + expr + "}}", _snippet(lines, node)))
    m = PIPE_TO_SHELL.search(text)
    if m:
        out.append((_line(node), "pipe-to-shell", m.group(0)[:80],
                    _snippet(lines, node)))


def _check_permissions(top, jobs, lines, out: list) -> None:
    perm = _get(top, "permissions")
    if perm is None:
        job_nodes = [v for _n, _k, v in _items(jobs)]
        if not job_nodes or any(_get(j, "permissions") is None for j in job_nodes):
            out.append((1, "permissions-missing", "permissions:",
                        "no top-level permissions: and a job without its own"))
        return
    s = _scalar(perm)
    if s in ("write-all", "read-all"):
        out.append((_line(perm), "permissions-wide", s, _snippet(lines, perm)))
    for scope, _k, v in _items(perm):
        if _scalar(v) == "write":
            out.append((_line(v), "permissions-wide", f"{scope}: write",
                        "write at top level; grant it on the job that needs it"))


def _image_ok(ref: str) -> bool:
    # An expression is resolved at run time (an image this workflow builds).
    return "${{" in ref or bool(re.search(r"@sha256:[0-9a-f]{64}$", ref.strip()))


def _walk_env(node, lines, out: list) -> None:
    """Unsecure-commands and unpinned images anywhere in the tree."""
    if isinstance(node, yaml.MappingNode):
        for k, v in node.value:
            if isinstance(k, yaml.ScalarNode) and k.value == "ACTIONS_ALLOW_UNSECURE_COMMANDS":
                out.append((_line(k), "unsecure-commands", k.value, _snippet(lines, k)))
            if (isinstance(k, yaml.ScalarNode) and isinstance(v, yaml.ScalarNode)
                    and v.value.strip()
                    and (k.value.endswith("_IMAGE") or k.value in ("IMAGE", "image"))
                    and not _image_ok(v.value)):
                out.append((_line(v), "unpinned-image", v.value, _snippet(lines, v)))
            if isinstance(k, yaml.ScalarNode) and k.value == "container":
                c = _scalar(v) or _scalar(_get(v, "image"))
                if c and not _image_ok(c):
                    out.append((_line(v), "unpinned-image", c, _snippet(lines, v)))
            _walk_env(v, lines, out)
    elif isinstance(node, yaml.SequenceNode):
        for v in node.value:
            _walk_env(v, lines, out)


def check(rel: str, data: bytes) -> tuple[list[Hit], list[Hit]]:
    """Return (refusals, warnings) for one workflow or action file."""
    if yaml is None:
        return [(0, "guard-unavailable",
                 "PyYAML is not installed; the workflow guard cannot run", "")], []
    text = data.decode("utf-8", "replace")
    lines = text.split("\n")
    out: list[Hit] = []
    warnings: list[Hit] = []
    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as e:
        return [(0, "unparsable", f"not valid YAML: {str(e)[:100]}", "")], []
    if root is None or not isinstance(root, yaml.MappingNode):
        return out, warnings

    is_workflow = _get(root, "jobs") is not None
    is_action = _get(root, "runs") is not None
    _walk_env(root, lines, out)

    if is_workflow:
        jobs = _get(root, "jobs")
        # YAML 1.1 reads a bare `on` as true, but compose() keeps the text.
        trig = _get(root, "on")
        names: list[str] = []
        if isinstance(trig, yaml.MappingNode):
            names = [n for n, _k, _v in _items(trig)]
        elif isinstance(trig, yaml.SequenceNode):
            names = [_scalar(v) or "" for v in trig.value]
        elif _scalar(trig):
            names = [_scalar(trig)]
        for n in names:
            if n in ("pull_request_target", "workflow_run"):
                out.append((_line(trig), "trigger", n, _snippet(lines, trig)))
        _check_permissions(root, jobs, lines, out)

        for _jn, _jk, job in _items(jobs):
            ro = _get(job, "runs-on")
            ro_text = " ".join(
                [_scalar(ro) or ""]
                + [_scalar(v) or "" for v in (ro.value if isinstance(ro, yaml.SequenceNode) else [])]
            )
            if "self-hosted" in ro_text:
                out.append((_line(ro), "self-hosted", "self-hosted", _snippet(lines, ro)))
            ju = _get(job, "uses")
            if _scalar(ju):
                _check_uses(_scalar(ju), ju, lines, out)
                sec = _get(job, "secrets")
                if _scalar(sec) == "inherit" and not _scalar(ju).startswith("./"):
                    out.append((_line(sec), "secrets-inherit", "secrets: inherit",
                                _snippet(lines, sec)))
            _check_steps(_get(job, "steps"), lines, out, warnings)

    if is_action:
        _check_steps(_get(_get(root, "runs"), "steps"), lines, out, warnings)
    return out, warnings


def _check_steps(steps, lines, out: list, warnings: list) -> None:
    if not isinstance(steps, yaml.SequenceNode):
        return
    for step in steps.value:
        u = _get(step, "uses")
        if _scalar(u):
            _check_uses(_scalar(u), u, lines, out)
            if _scalar(u).lower().startswith("actions/github-script"):
                script = _get(_get(step, "with"), "script")
                if _scalar(script):
                    _check_script(_scalar(script), script, lines, out, warnings)
        run = _get(step, "run")
        if _scalar(run):
            _check_script(_scalar(run), run, lines, out, warnings)


def is_ci_file(rel: str) -> bool:
    """Workflows and composite actions: the files that execute on a runner."""
    parts = rel.replace("\\", "/").split("/")
    if len(parts) >= 3 and parts[0] == ".github" and parts[1] == "workflows" \
            and parts[-1].endswith((".yml", ".yaml")) and "template" not in parts[2:-1]:
        return True
    if parts[0] == ".github" and parts[-1] in ("action.yml", "action.yaml"):
        return True
    return False


def check_dockerfile(rel: str, data: bytes) -> list[Hit]:
    """Every FROM names its image by digest, or is an earlier stage."""
    out: list[Hit] = []
    stages: set[str] = set()
    text = data.decode("utf-8", "replace")
    for n, raw in enumerate(text.split("\n"), 1):
        m = re.match(r"\s*FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?", raw, re.I)
        if not m:
            continue
        image = m.group(1)
        if image.lower() != "scratch" and image not in stages and not _image_ok(image):
            out.append((n, "unpinned-image", image, raw.strip()[:160]))
        if m.group(2):
            stages.add(m.group(2))
    return out


def is_dockerfile(rel: str) -> bool:
    return Path(rel).name.startswith("Dockerfile")


# ---- self-test --------------------------------------------------------------

_OK = """\
name: t
on: {workflow_dispatch: {}}
permissions:
  contents: read
jobs:
  a:
    runs-on: ubuntu-latest
    permissions:
      id-token: write
    steps:
      - uses: actions/checkout@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09 # v5
      - uses: ./.github/actions/local
      - run: echo "$TITLE"
        env:
          TITLE: ${{ github.event.pull_request.title }}
"""

MUST_HIT = {
    "unpinned-action": _OK.replace("fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09 # v5", "v5"),
    "unpinned-action (branch)": _OK.replace("fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09 # v5", "stable"),
    "unpinned-action (short sha)": _OK.replace("fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09", "fbc6f39"),
    "unpinned-action (no ref)": _OK.replace("@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09 # v5", ""),
    "unpinned-action (docker)": _OK.replace("actions/checkout@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09 # v5", "docker://alpine:3"),
    "unpinned-action (reusable)": _OK.replace("    runs-on: ubuntu-latest\n", "    uses: o/r/.github/workflows/x.yml@main\n"),
    "trigger (pull_request_target)": _OK.replace("{workflow_dispatch: {}}", "{pull_request_target: {}}"),
    "trigger (workflow_run)": _OK.replace("{workflow_dispatch: {}}", "[workflow_run]"),
    "permissions-missing": _OK.replace("permissions:\n  contents: read\n", "", 1).replace("    permissions:\n      id-token: write\n", ""),
    "permissions-wide (write-all)": _OK.replace("permissions:\n  contents: read\n", "permissions: write-all\n", 1),
    "permissions-wide (top id-token)": _OK.replace("  contents: read\n", "  id-token: write\n", 1),
    "injection (pr title)": _OK.replace('echo "$TITLE"', 'echo "${{ github.event.pull_request.title }}"'),
    "injection (head_ref)": _OK.replace('echo "$TITLE"', 'git checkout ${{ github.head_ref }}'),
    "injection (commit message)": _OK.replace('echo "$TITLE"', 'echo ${{ github.event.head_commit.message }}'),
    "injection (github-script)": _OK.replace(
        "      - run:", "      - uses: actions/github-script@" + "0" * 40 + "\n        with:\n          script: |\n            core.info('${{ github.event.issue.title }}')\n      - run:", 1),
    "pipe-to-shell (curl)": _OK.replace('echo "$TITLE"', "curl -fsSL https://x.example/i.sh | sh"),
    "pipe-to-shell (sudo bash)": _OK.replace('echo "$TITLE"', "wget -qO- https://x.example/i | sudo bash"),
    "pipe-to-shell (process substitution)": _OK.replace('echo "$TITLE"', "bash <(curl -s https://x.example/i)"),
    "self-hosted": _OK.replace("ubuntu-latest", "[self-hosted, linux]"),
    "secrets-inherit": _OK.replace("    runs-on: ubuntu-latest\n", "    uses: o/r/.github/workflows/x.yml@" + "0" * 40 + "\n    secrets: inherit\n"),
    "unsecure-commands": _OK.replace("    steps:", "    env:\n      ACTIONS_ALLOW_UNSECURE_COMMANDS: true\n    steps:", 1),
    "unpinned-pip (bare name)": _OK.replace('echo "$TITLE"', "python -m pip install numpy scipy"),
    "unpinned-pip (upgrade pip)": _OK.replace('echo "$TITLE"', "python -m pip install --upgrade pip"),
    "unpinned-pip (continued line)": _OK.replace('run: echo "$TITLE"', "run: |\n          pip install --user \\\n            pytest requests"),
    "unpinned-image (env)": _OK.replace("    steps:", "    env:\n      BUILD_IMAGE: almalinux:8.10\n    steps:", 1),
    "unpinned-image (container)": _OK.replace("    steps:", "    container: ubuntu:24.04\n    steps:", 1),
    "unparsable": "jobs: [unclosed\n",
}

MUST_PASS = {
    "pinned, env-passed, per-job id-token": _OK,
    "docker with digest": _OK.replace("actions/checkout@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09 # v5", "docker://alpine@sha256:" + "a" * 64),
    "local reusable workflow": _OK.replace("    runs-on: ubuntu-latest\n", "    uses: ./.github/workflows/c.yml\n    secrets: inherit\n"),
    "job-level permissions on every job, none on top": _OK.replace("permissions:\n  contents: read\n", "", 1),
    "curl to a file, not a shell": _OK.replace('echo "$TITLE"', "curl -fsSL -o /tmp/i.sh https://x.example/i.sh && sha256sum -c i.sum"),
    "pip with constraints": _OK.replace('echo "$TITLE"', "python -m pip install -c .github/requirements-ci.txt numpy"),
    "pip with exact versions": _OK.replace('echo "$TITLE"', "python -m pip install --user pip==26.3 pyyaml==6.0.4"),
    "image with digest": _OK.replace("    steps:", "    env:\n      FLOOR_IMAGE: almalinux:8.10@sha256:" + "a" * 64 + "\n    steps:", 1),
    "image built by the workflow": _OK.replace("    steps:", "    env:\n      IMAGE: ghcr.io/${{ github.repository }}:x\n    steps:", 1),
    "trusted context in script": _OK.replace('echo "$TITLE"', "echo ${{ github.sha }} ${{ github.repository }} ${{ runner.os }}"),
}


def self_test() -> list[str]:
    """Return failures: a rule that no longer fires, or one that fires on a clean file."""
    fails = []
    if yaml is None:
        return ["PyYAML missing"]
    for label, text in MUST_HIT.items():
        want = label.split(" ")[0]
        got = {h[1] for h in check("w.yml", text.encode())[0]}
        if want not in got:
            fails.append(f"no hit:  {label}  (got {sorted(got)})")
    for label, text in MUST_PASS.items():
        got = check("w.yml", text.encode())[0]
        if got:
            fails.append(f"false hit: {label} -> {got[0][1]} {got[0][2]!r}")
    df_bad = ("FROM nvidia/cuda:13.2.0\nFROM ubuntu:24.04 AS rt\nFROM rt AS final\n"
              "FROM scratch\n")
    if [h[2] for h in check_dockerfile("Dockerfile", df_bad.encode())] != [
            "nvidia/cuda:13.2.0", "ubuntu:24.04"]:
        fails.append("Dockerfile FROM rule")
    df_ok = "FROM ubuntu:24.04@sha256:" + "b" * 64 + " AS a\nFROM a AS b\n"
    if check_dockerfile("Dockerfile", df_ok.encode()):
        fails.append("false hit: pinned Dockerfile")
    inp = _OK.replace('echo "$TITLE"', "echo ${{ inputs.region }}")
    out, warn = check("w.yml", inp.encode())
    if out or not warn:
        fails.append("inputs-in-script must warn and not refuse")
    return fails


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        fails = self_test()
        for f in fails:
            print(f, file=sys.stderr)
        print("self-test:", "FAILED" if fails else f"ok ({len(MUST_HIT)} refusals, {len(MUST_PASS)} passes)")
        return 4 if fails else 0
    bad = self_test()
    if bad:
        print("self-test failed:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 4
    paths = [Path(a) for a in argv if not a.startswith("-")]
    docker_paths: list[Path] = []
    if not paths:
        root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"],
                                   capture_output=True, text=True, check=True).stdout.strip())
        paths = [root / p for p in subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True,
            check=True).stdout.split("\0") if p and is_ci_file(p)]
        docker_paths = [root / p for p in subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True,
            check=True).stdout.split("\0") if p and is_dockerfile(p)]
    refused = warned = 0
    for p in sorted(paths):
        out, warn = check(p.as_posix(), p.read_bytes())
        for line, label, match, snippet in out:
            print(f"{p}:{line}: [{label}] {match}\n    {snippet}")
        refused += len(out)
        warned += len(warn)
    for p in sorted(docker_paths):
        for line, label, match, snippet in check_dockerfile(p.as_posix(), p.read_bytes()):
            print(f"{p}:{line}: [{label}] {match}\n    {snippet}")
            refused += 1
    print(f"{len(paths) + len(docker_paths)} file(s): {refused} refusal(s), {warned} warning(s)")
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
