# File: warmup.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

import os
import platform
import runpy
import shlex
import shutil
import subprocess
import sys
import time


def run(command, cwd="/tmp", use_sudo=False, check=True, attempts=1, limit=None):
    """Run a shell command. *attempts* tries it that many times, waiting longer
    between each, and *limit* ends one try after that many seconds.

    A step that downloads from the internet takes both: a connection that
    never completes sat for five minutes inside one `git clone`, and the one
    attempt failed the whole provisioning (run 50415591448, the nvm clone,
    "SSL connection timeout"). A short limit and a few tries turn that into a
    short delay.
    """
    if not os.path.exists("warmup.py"):
        print("Please run this script in the same directory as warmup.py")
        sys.exit(1)
    if use_sudo and shutil.which("sudo"):
        command = f"sudo {command}"
    if limit is not None:
        command = f"timeout {int(limit)} bash -c {shlex.quote(command)}"
    for attempt in range(1, attempts + 1):
        result = subprocess.run(command, shell=True, cwd=cwd, check=False)
        if result.returncode == 0 or not check:
            return result
        if attempt == attempts:
            raise subprocess.CalledProcessError(result.returncode, command)
        wait = 15 * attempt
        print(f"Attempt {attempt} of {attempts} failed (exit {result.returncode}); "
              f"trying again in {wait} s")
        time.sleep(wait)
    return result


def use_regional_security_mirror():
    """Serve the Ubuntu security pocket from the mirror the rest of apt uses.

    security.ubuntu.com is a pool of servers that do not always agree: one can
    list a package whose file another has not got (a 404 on a .deb the index
    names), which fails the whole install. On an EC2 box the distribution
    pocket already comes from the regional mirror
    (<region>.ec2.archive.ubuntu.com), which holds the security pocket too, so
    point the security source there. PPF_APT_MIRROR names the mirror outright
    (the Docker build passes it, since a container's own sources name
    archive.ubuntu.com). Where there is neither, nothing changes.
    """
    import glob
    import re

    files = ["/etc/apt/sources.list"]
    files += sorted(glob.glob("/etc/apt/sources.list.d/*.sources"))
    files += sorted(glob.glob("/etc/apt/sources.list.d/*.list"))
    texts = {}
    for f in files:
        try:
            with open(f) as fh:
                texts[f] = fh.read()
        except OSError:
            pass
    mirror = os.environ.get("PPF_APT_MIRROR", "").strip().rstrip("/")
    if not mirror:
        for text in texts.values():
            m = re.search(r"https?://[a-z0-9.-]+\.ec2\.archive\.ubuntu\.com/ubuntu", text)
            if m:
                mirror = m.group(0)
                break
    if not mirror:
        return
    pattern = re.compile(r"https?://security\.ubuntu\.com/ubuntu/?")
    for f, text in texts.items():
        if not pattern.search(text):
            continue
        new_text = pattern.sub(mirror + "/", text)
        print(f"Security pocket of {f} now served from {mirror}")
        cmd = ["sudo", "tee", f] if shutil.which("sudo") else ["tee", f]
        subprocess.run(cmd, input=new_text, text=True, check=True, stdout=subprocess.DEVNULL)


def get_venv_path():
    venv_dir = os.path.expanduser("~/.local/share/ppf-cts")
    os.makedirs(venv_dir, exist_ok=True)
    return os.path.join(venv_dir, "venv")


def create_venv():
    venv_path = get_venv_path()
    if not os.path.exists(venv_path):
        print(f"Creating virtual environment at {venv_path}")
        result = subprocess.run([sys.executable, "-m", "venv", venv_path])
        if result.returncode != 0:
            print("Failed to create virtual environment")
            print("Installing python3-venv...")
            install_result = run("apt install -y python3-venv", use_sudo=True, check=False)
            if install_result.returncode == 0:
                print("Retrying virtual environment creation...")
                result = subprocess.run([sys.executable, "-m", "venv", venv_path])
                if result.returncode != 0:
                    print("Failed to create virtual environment after installing python3-venv")
                    if os.path.exists(venv_path):
                        print(f"Cleaning up incomplete virtual environment at {venv_path}")
                        shutil.rmtree(venv_path)
                    sys.exit(1)
            else:
                print("Failed to install python3-venv")
                # Clean up partially created venv directory if it exists
                if os.path.exists(venv_path):
                    print(f"Cleaning up incomplete virtual environment at {venv_path}")
                    shutil.rmtree(venv_path)
                sys.exit(1)

        # Ensure pip is upgraded in the new venv
        venv_python = os.path.join(venv_path, "bin", "python")
        print("Upgrading pip in virtual environment...")
        result = subprocess.run(
            [venv_python, "-m", "pip", "install", "--upgrade", "pip"]
        )
        if result.returncode != 0:
            print("Failed to upgrade pip in virtual environment")
            # Clean up venv directory if pip upgrade fails
            if os.path.exists(venv_path):
                print(
                    f"Cleaning up virtual environment at {venv_path} due to pip failure"
                )
                shutil.rmtree(venv_path)
            sys.exit(1)
    else:
        print(f"Virtual environment already exists at {venv_path}")
    return venv_path


def get_venv_python():
    venv_path = get_venv_path()
    return os.path.join(venv_path, "bin", "python")


def get_venv_pip():
    venv_path = get_venv_path()
    return os.path.join(venv_path, "bin", "pip")


def run_in_venv(command):
    venv_path = get_venv_path()
    activate_cmd = f"source {venv_path}/bin/activate && {command}"
    return subprocess.run(activate_cmd, shell=True, executable="/bin/bash")


def create_clang_config():
    print("setting up clang config")
    script_dir = os.path.dirname(os.path.realpath(__file__))
    eigsys_dir = os.path.join(script_dir, "eigsys")
    clang_format = [
        "BasedOnStyle: LLVM",
        "IndentWidth: 4",
    ]
    clangd = [
        "CompileFlags:",
        "  Add:",
        '    - "-I/usr/include/eigen3"',
        '    - "-I/usr/local/cuda/include"',
        f'    - "-I{eigsys_dir}"',
        '    - "--no-cuda-version-check"',
        "Diagnostics:",
        "  UnusedIncludes: None",
        "  ClangTidy:",
        "    Remove: misc-definitions-in-headers",
    ]
    name_1, name_2 = ".clang-format", ".clangd"
    if not os.path.exists(name_1):
        with open(name_1, "w") as f:
            f.write("\n".join(clang_format))
            f.write("\n")
    if not os.path.exists(name_2):
        with open(name_2, "w") as f:
            f.write("\n".join(clangd))
            f.write("\n")


def create_vscode_ext_recommend():
    print("setting up vscode extension recommendation")
    text = """{
    "recommendations": [
        "llvm-vs-code-extensions.vscode-clangd"
    ]
}"""
    script_dir = os.path.dirname(os.path.realpath(__file__))
    path = os.path.join(script_dir, ".vscode", "extensions.json")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)


def list_packages():
    packages = [
        "curl",
        "git",
        "python3-pip",
        "python3-venv",
        "build-essential",
        "clang",
        "clangd",
        "wget",
        "zip",
        "unzip",
        "cmake",
        "libc++-dev",
        "libeigen3-dev",
        "ffmpeg",
    ]
    return packages


def cbor2_requirement():
    """Return the pinned cbor2 pip requirement, e.g. ``cbor2==6.0.1``.

    cbor2 is the only package here that is pinned, because it is the only
    one whose version is part of a contract: it is the codec on both sides
    of the addon-to-server wire, and the shipped addon bundles a fixed set
    of wheels. Floating it puts the server on whatever release PyPI serves
    the day an image is built, which is how a fresh build landed on 6.1.3
    while the addon shipped 6.0.1. Their decode costs differ (see
    ``PICKLE_CHUNK_BYTES`` in ``frontend/_cbor_bridge_.py``), so that skew
    is observable, not cosmetic.

    The version is declared once, in ``blender_addon/wheels/fetch.py``,
    which also names the wheels the addon bundles; a bump is one edit
    there. Missing file or constant raises rather than falling back to an
    unpinned install, which would restore the drift silently.
    """
    fetch = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "blender_addon",
        "wheels",
        "fetch.py",
    )
    if not os.path.isfile(fetch):
        raise FileNotFoundError(f"cannot pin cbor2: {fetch} does not exist")
    version = runpy.run_path(fetch).get("CBOR2_VERSION")
    if not version:
        raise RuntimeError(f"cannot pin cbor2: no CBOR2_VERSION in {fetch}")
    return f"cbor2=={version}"


def python_packages():
    return [
        "numpy",
        # frontend/_decoder_.py runs the two-stage Poisson pin diffusion for
        # partially pinned SOLID objects (_build_solid_pin_fields,
        # _build_harmonic_interior_operator) and carries material maps onto
        # tetrahedra on scipy.sparse solves, and refuses to build such a scene
        # without scipy, naming it. Every provisioning path installs it for
        # that reason; build-win-native/warmup.bat pins it against the numpy
        # ABI it is built for.
        "scipy",
        # frontend/_rasterizer_.py imports PIL at top level. matplotlib and
        # pyvista both depend on pillow, which is the only reason a set
        # without it would still import, so it is named rather than inherited:
        # build-win-native/warmup.bat's ARM64 set carries neither of the two.
        "pillow",
        "numba",
        "plyfile",
        "requests",
        "trimesh",
        "pywavefront",
        "matplotlib",
        "tqdm",
        "pythreejs",
        "ipywidgets",
        "fast-simplification",
        "tabulate",
        "triangle",
        "ruff",
        "black",
        "isort",
        "jupyterlab",
        "jupyterlab-lsp",
        "python-lsp-server",
        "python-lsp-ruff",
        "jupyterlab-code-formatter",
        "nbconvert",  # Required for fast_check to convert notebooks to Python scripts
        # The `_ppf_cts_py` cdylib is built by `cargo build --release`,
        # so this list carries no Python build backend.
        # frontend/_cbor_bridge_.py imports cbor2 at top level (the CBOR
        # envelope codec the addon uses), and ppf-cts-server's
        # build_worker subprocess pulls psutil for runtime metrics.
        # Without these, the very first `from frontend import ...`
        # raises ModuleNotFoundError. cbor2 carries a version pin; see
        # cbor2_requirement() for why it is the one entry that does.
        cbor2_requirement(),
        "psutil",
    ]


def tetra_packages():
    # pytetwild carries a version pin because a SOLID scene's tetrahedral mesh
    # is its output: two versions mesh the same surface differently, so hosts
    # on different releases run different scenes and a cross-backend figure
    # compares meshes rather than backends. Every provisioning path installs
    # this list, which makes it the one place the version is named.
    return ["pytetwild==0.4.2", "tetgen", "pyvista"]


# Packages a provisioned host cannot do without. Each name is an IMPORT
# name, and each is either imported by the frontend or is a tetrahedralizer
# backend, so a host missing one either cannot run a SOLID build at all or
# silently takes a different code path than the hosts that have it. This is
# a subset of what warmup installs, not a second install list:
# verify_required_packages() rejects a name this script never installs.
REQUIRED_PACKAGES = (
    "numpy",
    "scipy",
    "cbor2",
    "psutil",
    "pytetwild",
    "tetgen",
    "pyvista",
)


def verify_required_packages():
    """Fail the warmup when a required package did not survive the install.

    pip can report success overall and still leave a package out, through a
    partial index or a resolver backtrack, and every path that consumes one
    of these is far from here: a SOLID build, or a simulation whose result
    quietly differs from the other hosts. The check runs in the venv that
    was just provisioned, so it sees what a later run will see.
    """
    installed = {
        requirement.split("==")[0]
        for requirement in python_packages() + tetra_packages()
    }
    unknown = sorted(name for name in REQUIRED_PACKAGES if name not in installed)
    if unknown:
        raise SystemExit(
            "warmup: REQUIRED_PACKAGES names packages this script does not "
            "install: " + ", ".join(unknown)
        )
    missing = subprocess.run(
        [
            get_venv_python(),
            "-c",
            "import importlib.util as u;"
            f"print(' '.join(m for m in {list(REQUIRED_PACKAGES)!r}"
            " if u.find_spec(m) is None))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    if missing:
        raise SystemExit(
            "warmup: required packages are missing after install: "
            + ", ".join(missing)
            + ". Re-run warmup on a working network and pip index."
        )
    print(f"Verified {len(REQUIRED_PACKAGES)} required packages")


def dump_python_requirements(path):
    python_reqs = python_packages()
    with open(path, "w") as f:
        f.write("\n".join(python_reqs) + "\n")


def install_lazygit():
    home_bin = os.path.expanduser("~/.local/bin")
    os.makedirs(home_bin, exist_ok=True)
    lazygit_path = os.path.join(home_bin, "lazygit")

    if not os.path.exists(lazygit_path):
        print("installing lazygit")
        cmd = 'curl -s "https://api.github.com/repos/jesseduffield/lazygit/releases/latest" | grep -Po \'"tag_name": "v\\K[^"]*\''
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        latest_version = result.stdout.strip().replace("v", "")
        print(f"Latest version of lazygit: {latest_version}")
        url = f"https://github.com/jesseduffield/lazygit/releases/latest/download/lazygit_{latest_version}_Linux_x86_64.tar.gz"
        subprocess.run(["curl", "-Lo", "lazygit.tar.gz", url], cwd="/tmp")
        subprocess.run(["tar", "xf", "lazygit.tar.gz"], cwd="/tmp")
        shutil.copy("/tmp/lazygit", lazygit_path)
        os.chmod(lazygit_path, 0o755)


def install_nvim():
    local_opt = os.path.expanduser("~/.local/opt")
    local_bin = os.path.expanduser("~/.local/bin")
    nvim_link = os.path.join(local_bin, "nvim")

    # Check if nvim is already installed
    if os.path.exists(nvim_link) or shutil.which("nvim"):
        print("nvim is already installed, skipping...")
    else:
        print("installing nvim")
        os.makedirs(local_opt, exist_ok=True)
        os.makedirs(local_bin, exist_ok=True)

        run(
            "curl -LO https://github.com/neovim/neovim/releases/latest/download/nvim-linux-x86_64.tar.gz"
        )
        run(f"tar -C {local_opt} -xzf nvim-linux-x86_64.tar.gz")
        if not os.path.exists(nvim_link):
            os.symlink(f"{local_opt}/nvim-linux-x86_64/bin/nvim", nvim_link)

    # Install neovim dependencies
    print("Installing neovim dependencies...")
    nvim_deps = ["fzf", "fd-find", "bat", "ripgrep"]
    run(f"apt install -y {' '.join(nvim_deps)}", use_sudo=True)
    run("~/.cargo/bin/rustup component add rust-analyzer")

    # Create user-local symlinks if commands exist
    if shutil.which("fdfind"):
        fd_link = os.path.join(local_bin, "fd")
        if not os.path.exists(fd_link):
            fdfind = shutil.which("fdfind")
            if fdfind:
                os.symlink(fdfind, fd_link)
    if shutil.which("batcat"):
        bat_link = os.path.join(local_bin, "bat")
        if not os.path.exists(bat_link):
            batcat = shutil.which("batcat")
            if batcat:
                os.symlink(batcat, bat_link)


def install_lazyvim():
    nvim_config_dir = os.path.expanduser("~/.config/nvim")

    # Check if nvim config already exists
    if os.path.exists(nvim_config_dir):
        print(
            f"nvim config already exists at {nvim_config_dir}, skipping LazyVim installation..."
        )
        return

    print("installing lazyvim")
    run("git clone https://github.com/LazyVim/starter ~/.config/nvim")
    run("rm -rf ~/.config/nvim/.git")


def install_fish():
    # Install fish if not present
    if not shutil.which("fish"):
        print("Installing Fish shell...")
        run("apt install -y fish", use_sudo=True)

    print("After installation, run: chsh -s $(which fish)")

    config_dir = os.path.expanduser("~/.config/fish")
    os.makedirs(config_dir, exist_ok=True)
    config_file = os.path.join(config_dir, "config.fish")

    # Check if fish is installed
    if shutil.which("fish"):
        run("fish -c exit")

        # Check if config.fish is a symlink
        if os.path.islink(config_file):
            print(f"Warning: {config_file} is a symlink. Skipping fish configuration.")
        else:
            # Create config file if it doesn't exist
            if not os.path.exists(config_file):
                with open(config_file, "w") as f:
                    f.write("# Fish configuration\n")

            # Add paths to fish config
            with open(config_file, "a") as f:
                f.write("\n# Added by warmup.py\n")
                f.write("fish_add_path $HOME/.local/bin\n")
                f.write("fish_add_path $HOME/.cargo/bin\n")
                f.write("fish_add_path /usr/local/cuda/bin\n")


def install_oh_my_zsh():
    script_dir = os.path.dirname(os.path.realpath(__file__))

    # Install zsh if not present
    if not shutil.which("zsh"):
        print("Installing Zsh...")
        run("apt install -y zsh", use_sudo=True)

    if shutil.which("zsh"):
        print("installing oh-my-zsh")
        run(
            'sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended',
            cwd=script_dir,
        )
        run("zsh -c exit")

        zshrc = os.path.expanduser("~/.zshrc")
        venv_path = get_venv_path()
        with open(zshrc, "a") as f:
            f.write("\n# Added by warmup.py\n")
            f.write("export PATH=$HOME/.local/bin:$PATH\n")
            f.write("export PATH=$HOME/.cargo/bin:$PATH\n")
            f.write("export PATH=/usr/local/cuda/bin:$PATH\n")
            f.write(f"export PYTHONPATH={script_dir}:$PYTHONPATH\n")
            f.write("# Activate virtual environment\n")
            f.write(f"source {venv_path}/bin/activate\n")


def setup():
    script_dir = os.path.dirname(os.path.realpath(__file__))

    # Install system packages automatically
    print("Installing system packages...")
    packages = list_packages()
    if shutil.which("apt"):
        # Update the package list. apt exits 100 when ANY configured index
        # fails, including a third-party repo that momentarily serves an
        # index disagreeing with the hashes in its own Release file (the
        # NVIDIA CUDA repo does this mid mirror-sync). That is transient and
        # unrelated to the packages below, which all come from the
        # distribution archive, so retry before giving up on it.
        use_regional_security_mirror()
        attempts = 3
        print("Running: apt update")
        for attempt in range(1, attempts + 1):
            result = run("apt update", use_sudo=True, check=False)
            if result.returncode == 0:
                break
            print(
                f"apt update failed with exit {result.returncode} "
                f"(attempt {attempt} of {attempts})"
            )
            if attempt < attempts:
                time.sleep(15)
        else:
            # Not a silent fallback: the install below runs with check=True,
            # so a package that is genuinely unavailable still fails loudly.
            print("apt update did not succeed; the install below must still succeed")

        # Install packages
        print(f"Installing packages: {' '.join(packages)}")
        run(f"apt install -y {' '.join(packages)}", use_sudo=True)
        print("System packages installed successfully")
    else:
        print("Note: apt not found. Please install these packages manually:")
        sys.exit(1)

    print("")

    # Create virtual environment first
    venv_path = create_venv()

    # Verify pip exists after venv creation
    pip_path = get_venv_pip()
    if not os.path.exists(pip_path):
        print(f"Error: pip not found at {pip_path}")
        print("Trying to bootstrap pip...")
        venv_python = get_venv_python()
        result = subprocess.run([venv_python, "-m", "ensurepip", "--upgrade"])
        if result.returncode != 0 or not os.path.exists(pip_path):
            print("Failed to install pip in virtual environment")
            # Clean up venv directory if pip bootstrap fails
            if os.path.exists(venv_path):
                print(
                    f"Cleaning up virtual environment at {venv_path} due to pip bootstrap failure"
                )
                shutil.rmtree(venv_path)
            sys.exit(1)

    # Check if CUDA is installed
    if not os.path.exists("/usr/local/cuda/bin/nvcc"):
        print("CUDA toolkit not found at /usr/local/cuda")
        print("Installing CUDA toolkit...")
        if shutil.which("apt"):
            # Install CUDA toolkit
            cuda_packages = ["nvidia-cuda-toolkit", "nvidia-cuda-dev"]
            print(f"Installing CUDA packages: {' '.join(cuda_packages)}")
            run(f"apt install -y {' '.join(cuda_packages)}", use_sudo=True)
            print("CUDA packages installed successfully")
    else:
        # Report WHICH toolkit, not merely that one exists. A Deep Learning AMI
        # carries several at once and points /usr/local/cuda at whichever it
        # prefers, so a bare "found" message would read as reassurance right
        # before the solver's build refuses the toolkit it selected.
        try:
            banner = subprocess.run(
                ["/usr/local/cuda/bin/nvcc", "--version"],
                capture_output=True, text=True, check=True,
            ).stdout
            release = next(
                (ln.strip() for ln in banner.splitlines() if "release " in ln),
                "unknown version",
            )
        except (subprocess.CalledProcessError, OSError) as exc:
            release = f"unreadable ({exc})"
        print(f"CUDA toolkit found at /usr/local/cuda: {release}")
        if "release 13.2" not in release:
            print(
                "WARNING: this project builds against CUDA 13.2, and the "
                "solver build refuses any other release. The solver Makefile "
                "compiles through /usr/local/cuda/bin/nvcc by absolute path, "
                "so repoint that symlink at /usr/local/cuda-13.2."
            )

    # Install Python packages in virtual environment
    print("Installing Python packages in virtual environment...")
    subprocess.run([pip_path, "install", "--upgrade", "pip"], check=True)

    packages = python_packages()
    print(f"Installing {len(packages)} Python packages...")
    result = subprocess.run([pip_path, "install"] + packages, check=True)
    if result.returncode == 0:
        print(f"Successfully installed {len(packages)} packages")

    # Install the tetrahedralizers: pytetwild (fTetWild wrapper, default
    # backend) and tetgen (TetGen wrapper, surface-preserving backend).
    # pyvista rides along so the three provisioning paths carry one
    # dependency set; nothing in this repository imports it, and neither
    # tetrahedralizer needs it for the numpy entry points the frontend
    # calls. Dropping it means dropping it from build-win-native/warmup.bat
    # and .github/workflows/blender.yml in the same change, or the paths
    # disagree about what a provisioned host holds.
    print("Installing pytetwild and tetgen...")
    subprocess.run([pip_path, "install"] + tetra_packages(), check=True)

    verify_required_packages()

    # Node.js installation (user-level)
    print("Installing Node.js via nvm (Node Version Manager)...")
    run(
        "curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.0/install.sh | bash",
        attempts=4, limit=240,
    )

    # Rust installation (user-level)
    print("Installing Rust...")
    # The same version as RUST_VERSION in the native builds' downloads.txt and
    # the toolchain the workflows install.
    run(
        "curl https://sh.rustup.rs -sSf | sh -s -- -y --default-toolchain 1.100.1",
        attempts=4, limit=600,
    )
    # Note: rustup installer automatically adds . "$HOME/.cargo/env" to .bashrc

    # Update .bashrc with necessary paths (but NOT .venv)
    bashrc = os.path.expanduser("~/.bashrc")

    # Read existing bashrc content
    try:
        with open(bashrc) as f:
            bashrc_content = f.read()
    except FileNotFoundError:
        bashrc_content = ""

    paths_to_add = []

    # Check and add paths if not already present
    # Check for both variations of the local bin path
    if (
        "$HOME/.local/bin" not in bashrc_content
        and "~/.local/bin" not in bashrc_content
        and "${HOME}/.local/bin" not in bashrc_content
    ):
        paths_to_add.append("export PATH=$HOME/.local/bin:$PATH")

    # Check for PYTHONPATH
    if (
        f"PYTHONPATH={script_dir}" not in bashrc_content
        and f"PYTHONPATH={script_dir}:" not in bashrc_content
    ):
        paths_to_add.append(f"export PYTHONPATH={script_dir}:$PYTHONPATH")

    # Check for CUDA path
    if "/usr/local/cuda/bin" not in bashrc_content:
        paths_to_add.append("export PATH=/usr/local/cuda/bin:$PATH")

    if paths_to_add:
        with open(bashrc, "a") as f:
            f.write("\n# Added by warmup.py\n")
            for path in paths_to_add:
                f.write(f"{path}\n")
        print(f"Added {len(paths_to_add)} path(s) to .bashrc")
    else:
        print("All paths already present in .bashrc")

    # Make paths active in current session
    os.environ["PATH"] = (
        os.path.expanduser("~/.cargo/bin")
        + ":"
        + os.path.expanduser("~/.local/bin")
        + ":"
        + os.environ.get("PATH", "")
    )
    os.environ["PYTHONPATH"] = script_dir + ":" + os.environ.get("PYTHONPATH", "")
    print("Paths activated for current session")

    # Print instructions for .venv usage
    print("\n" + "=" * 60)
    print("PYTHON VIRTUAL ENVIRONMENT:")
    print("=" * 60)
    print(f"Virtual environment created at: {venv_path}")
    print("To use Python packages, always use explicit paths:")
    print(f"  Python: {venv_path}/bin/python")
    print(f"  Pip: {venv_path}/bin/pip")
    print("Or activate manually when needed:")
    print(f"  source {venv_path}/bin/activate")
    print("=" * 60 + "\n")


def set_tmux():
    # Install tmux if not present
    if not shutil.which("tmux"):
        print("Installing tmux...")
        run("apt install -y tmux", use_sudo=True)

    if not shutil.which("tmux"):
        print("tmux installation failed.")
        return

    tmux_config_file = os.path.expanduser("~/.tmux.conf")

    # Check if it's a symlink
    if os.path.islink(tmux_config_file):
        print(f"Warning: {tmux_config_file} is a symlink. Skipping tmux configuration.")
        return

    tmux_config_commands = [
        "set-option -g prefix C-t",
        "set-option -g status off",
        "set-option -sg escape-time 10",
        'set-option -g default-terminal "screen-256color"',
        "set-option -g focus-events on",
        "unbind-key C-b",
        "bind-key C-t send-prefix",
        "bind h select-pane -L",
        "bind j select-pane -D",
        "bind k select-pane -U",
        "bind l select-pane -R",
    ]
    with open(tmux_config_file, "w") as f:
        for command in tmux_config_commands:
            f.write(command + "\n")


def set_time():
    # Install NTP if not present
    print("Installing NTP...")
    run("apt install -y ntp", use_sudo=True)
    print("NTP service installed and configured")


def start_jupyter():
    import signal
    import time

    run("pkill jupyter-lab", check=False)
    script_dir = os.path.dirname(os.path.realpath(__file__))
    examples_dir = os.path.join(script_dir, "examples")

    lsp_symlink = os.path.join(examples_dir, ".lsp_symlink")
    if not os.path.exists(lsp_symlink):
        run(f"ln -s / {lsp_symlink}")

    config_path = os.path.expanduser("~/.ipython/profile_default/ipython_config.py")
    if not os.path.exists(config_path):
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, "w") as f:
            f.write("c = get_config()\n")
            f.write("c.Completer.use_jedi = False")

    # Use user-local Jupyter configuration directory instead of system-wide
    override_file = os.path.expanduser(
        "~/.jupyter/lab/user-settings/@jupyterlab/apputils-extension/themes.jupyterlab-settings"
    )
    if not os.path.exists(override_file):
        os.makedirs(os.path.dirname(override_file), exist_ok=True)
        with open(override_file, "w") as f:
            lines = """{
    "theme": "JupyterLab Dark"
}"""
            f.write(lines)

    # Get port from environment or default to 8080
    web_port = os.environ.get("WEB_PORT", "8080")

    # Setup log file
    log_file = "/tmp/jupyter.log"

    # Start JupyterLab in background.
    #
    # Bind 127.0.0.1 by default; only fall back to 0.0.0.0 when we're
    # inside a Docker container, where docker -p HOST:CONTAINER forwards
    # traffic to the container's external interface (eth0) and a
    # loopback bind would not be reachable from outside. On bare metal
    # the loopback bind keeps the unauthenticated JupyterLab off the
    # network; reach it via SSH port forwarding (`ssh -L 8080:localhost:8080`).
    venv_python = get_venv_python()
    in_docker = os.path.exists("/.dockerenv")
    bind_ip = "0.0.0.0" if in_docker else "127.0.0.1"
    command = f"{venv_python} -m jupyterlab -y --allow-root --no-browser --port={web_port} --ip={bind_ip} --NotebookApp.token='' --NotebookApp.password='' --NotebookApp.allow_origin='*'"
    env = os.environ.copy()
    env["PYTHONPATH"] = script_dir
    env["PYTHONUNBUFFERED"] = "1"

    # Open log file (keep it open for the subprocess, unbuffered)
    with open(log_file, "w", buffering=1) as log_f:
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=examples_dir,
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )

        # Signal handler for Ctrl-C
        def signal_handler(sig, frame):
            print("\n\nShutting down JupyterLab...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            print("JupyterLab shutdown complete")
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        # Monitor log and check for readiness
        jupyter_ready = False
        last_log_size = 0

        print("Starting JupyterLab...")
        sys.stdout.flush()

        try:
            while True:
                # Check if process is still running
                if process.poll() is not None:
                    print("\nJupyterLab process exited unexpectedly")
                    # Show the log file contents for debugging
                    if os.path.exists(log_file):
                        print("\nLog file contents:")
                        print("=" * 60)
                        with open(log_file) as f:
                            print(f.read())
                        print("=" * 60)
                    break

                # Check if jupyter is ready (only if not already confirmed)
                if not jupyter_ready:
                    # Read and display new log lines
                    if os.path.exists(log_file):
                        with open(log_file) as f:
                            f.seek(last_log_size)
                            new_lines = f.read()
                            if new_lines:
                                # Print new log output
                                print(new_lines, end="")
                                sys.stdout.flush()
                                last_log_size = f.tell()

                    try:
                        import urllib.request

                        urllib.request.urlopen(
                            f"http://localhost:{web_port}", timeout=1
                        )
                        jupyter_ready = True
                        # Show final message
                        print()
                        url = f"http://localhost:{web_port}"
                        title = "==== JupyterLab Launched! 🚀 ===="
                        shutdown = "Press Ctrl+C to shutdown"
                        separator = "=" * 32

                        # Calculate spacing to align all lines
                        max_len = max(
                            len(title), len(url), len(shutdown), len(separator)
                        )
                        print(" " * ((max_len - len(title)) // 2) + title)
                        print(" " * ((max_len - len(url)) // 2) + url)
                        print(" " * ((max_len - len(shutdown)) // 2) + shutdown)
                        print(separator)
                        sys.stdout.flush()
                    except (OSError, Exception):
                        pass  # Not ready yet, will try again next iteration

                time.sleep(1)

        except Exception as e:
            print(f"\nError: {e}")
            process.terminate()
            process.wait()


def show_help():
    """Show help message with available commands."""
    help_text = """
Usage: python3 warmup.py [command] [options]

Commands:
  (no command)     Run full environment setup (requires confirmation)

  Environment Setup:
    nvim           Install Neovim editor
    lazyvim        Install LazyVim configuration
    lazygit        Install Lazygit terminal UI for git
    fish           Install Fish shell
    ohmyzsh        Install Oh My Zsh
    tmux           Configure tmux
    clangd         Create clang configuration files
    vscode         Create VSCode extension recommendations
    time           Install and configure NTP
    all            Install all optional tools (nvim, lazyvim, fish, tmux, lazygit)

  Development:
    jupyter        Start JupyterLab server
    requirements   Generate requirements.txt

  Testing:
    run_tests      Run frontend unit tests (BVH, self-intersection, proximity)
    fast_check [N] Run unit tests and example notebooks (optional: limit notebooks to N)

  Maintenance:
    clear_cache    Clear ppf-cts cache directories
    clear_all      Full cleanup including session data (for release/Docker)

Options:
  --skip-confirmation   Skip confirmation prompt for full setup
  -h, --help, help      Show this help message
"""
    print(help_text)


def fast_check(limit=None, jobs=1):
    """Run fast check on all example notebooks.

    Args:
        limit: Optional maximum number of notebooks to test
        jobs: How many notebooks run at once. One by default, since a user's
            GPU may not hold several scenes. A fast check spends most of its
            time on CPU-side mesh setup before the first frame, which overlaps
            well, so CI passes 3. Each notebook is its own process tree, and
            PPF_SOLVER_SCAN_DESCENDANTS narrows the solver's host-wide
            "already running" check and kill to it.
    """
    import re
    import tempfile
    from datetime import datetime

    script_dir = os.path.dirname(os.path.realpath(__file__))
    examples_dir = os.path.join(script_dir, "examples")
    venv_python = get_venv_python()

    # Find examples.txt - try source location first, then local directory (for Docker)
    examples_txt = os.path.join(script_dir, ".github", "workflows", "scripts", "examples.txt")
    if not os.path.exists(examples_txt):
        examples_txt = os.path.join(script_dir, "examples.txt")

    # Verify examples.txt exists
    if not os.path.exists(examples_txt):
        print(f"ERROR: examples.txt not found at {script_dir}/.github/workflows/scripts/examples.txt")
        print(f"       or at {script_dir}/examples.txt")
        return 1

    # Verify Python exists
    if not os.path.exists(venv_python):
        print(f"ERROR: Python not found at {venv_python}")
        print("Please run 'python3 warmup.py' first to set up the environment.")
        return 1

    # Run unit tests first
    print("=== Running Unit Tests ===")
    print()
    from frontend.tests._runner_ import run_all_tests
    if not run_all_tests():
        print("Unit tests failed. Aborting fast_check.")
        return 1
    print()

    # Run fail-examples tests (these should all fail)
    print("=== Running Fail-Examples Tests ===")
    print("(These notebooks are designed to fail)")
    print()

    fail_examples_dir = os.path.join(examples_dir, "fail-examples")
    if os.path.exists(fail_examples_dir):
        fail_notebooks = [f[:-6] for f in os.listdir(fail_examples_dir) if f.endswith(".ipynb")]
        fail_notebooks.sort()

        if fail_notebooks:
            fail_temp_dir = tempfile.mkdtemp(prefix="fail_check_")
            env = os.environ.copy()
            env["PYTHONPATH"] = script_dir + ":" + env.get("PYTHONPATH", "")

            for notebook in fail_notebooks:
                notebook_path = os.path.join(fail_examples_dir, f"{notebook}.ipynb")
                print(f"[FAIL-TEST] {notebook}", flush=True)

                # Convert notebook to Python
                result = subprocess.run(
                    [venv_python, "-m", "nbconvert", "--to", "script",
                     notebook_path, "--output-dir", fail_temp_dir],
                    capture_output=True,
                    text=True
                )

                py_file = os.path.join(fail_temp_dir, f"{notebook}.py")
                if result.returncode != 0 or not os.path.exists(py_file):
                    print(f"           [ERROR] nbconvert failed", flush=True)
                    shutil.rmtree(fail_temp_dir, ignore_errors=True)
                    return 1

                # Inject App.set_fast_check() after App.create/load calls
                with open(py_file) as f:
                    content = f.read()

                pattern = r'(app = App\.(create|load)\([^)]+\))'
                replacement = r'\1; App.set_fast_check()'
                content = re.sub(pattern, replacement, content)

                with open(py_file, 'w') as f:
                    f.write(content)

                # Run the Python script - expect it to fail
                result = subprocess.run(
                    [venv_python, py_file],
                    cwd=examples_dir,
                    env=env,
                    capture_output=True
                )

                if result.returncode == 0:
                    print(f"           [ERROR] Expected to fail but passed!", flush=True)
                    shutil.rmtree(fail_temp_dir, ignore_errors=True)
                    return 1
                else:
                    print(f"           FAILED (as expected)", flush=True)

            shutil.rmtree(fail_temp_dir, ignore_errors=True)
            print()
            print(f"All {len(fail_notebooks)} fail-examples failed as expected.")
        else:
            print("No fail-example notebooks found.")
    else:
        print(f"fail-examples directory not found at {fail_examples_dir}")
    print()

    # Clear caches before running notebook tests
    _clear_cache_for_fast_check()
    print()

    # Read notebooks from examples.txt
    with open(examples_txt) as f:
        notebooks = [line.strip() for line in f if line.strip() and not line.startswith('#')]

    total = len(notebooks)

    # Apply limit if specified
    if limit is not None:
        notebooks = notebooks[:limit]
        total = len(notebooks)
        print(f"(Limited to first {limit} notebooks)")
        print()

    # Set up log file
    log_file = os.path.join(script_dir, "fast-check-results.log")
    with open(log_file, "w") as f:
        f.write("=== Fast Check Results ===\n")
        f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total tests: {total}\n\n")

    print("=== Fast Check All Examples ===")
    print(f"Using: {examples_txt}")
    print(f"Total tests to run: {total}")
    print(f"Log file: {log_file}")
    print()

    # Create temporary directory for converted scripts
    fast_check_dir = tempfile.mkdtemp(prefix="fast_check_")
    print(f"Working directory: {fast_check_dir}")
    print()

    print("Converting notebooks to Python and running tests...")
    print()

    import threading
    from concurrent.futures import ThreadPoolExecutor

    env = os.environ.copy()
    env["PYTHONPATH"] = script_dir + ":" + env.get("PYTHONPATH", "")
    if jobs > 1:
        env["PPF_SOLVER_SCAN_DESCENDANTS"] = "1"
        print(f"Running up to {jobs} notebooks at once.", flush=True)
        print()
    lock = threading.Lock()
    stop = threading.Event()
    outcome = {}

    def log_line(line):
        with open(log_file, "a") as f:
            f.write(line + "\n")

    def run_example(current, notebook):
        if stop.is_set():
            return
        notebook_path = os.path.join(examples_dir, f"{notebook}.ipynb")
        if not os.path.exists(notebook_path):
            with lock:
                print(f"[SKIP] {notebook} - notebook not found", flush=True)
            return
        with lock:
            print(f"[TEST {current}/{total}] {notebook}", flush=True)
            log_line(f"[TEST {current}/{total}] {notebook}")

        # Convert notebook to Python (use nbconvert directly to avoid shebang path issues)
        result = subprocess.run(
            [venv_python, "-m", "nbconvert", "--to", "script",
             notebook_path, "--output-dir", fast_check_dir],
            capture_output=True,
            text=True
        )
        py_file = os.path.join(fast_check_dir, f"{notebook}.py")
        if result.returncode != 0 or not os.path.exists(py_file):
            with lock:
                print(flush=True)
                print(f"=== FAILED: {notebook} [nbconvert error code: {result.returncode}] ===", flush=True)
                if result.stderr:
                    print(f"stderr: {result.stderr}", flush=True)
                if result.stdout:
                    print(f"stdout: {result.stdout}", flush=True)
            outcome[notebook] = False
            stop.set()
            return

        # Inject App.set_fast_check() after App.create/load calls
        with open(py_file) as f:
            content = f.read()
        pattern = r'(app = App\.(create|load)\([^)]+\))'
        replacement = r'\1; App.set_fast_check()'
        content = re.sub(pattern, replacement, content)
        with open(py_file, 'w') as f:
            f.write(content)

        # Run the Python script. Side by side, its output is held and printed
        # whole when it ends, so the log stays readable.
        if jobs == 1:
            result = subprocess.run([venv_python, py_file], cwd=examples_dir, env=env)
            text = ""
        else:
            result = subprocess.run(
                [venv_python, py_file], cwd=examples_dir, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace",
            )
            text = result.stdout or ""
        with lock:
            if text:
                print(f"----- {notebook} output -----\n{text.rstrip()}\n"
                      f"----- end of {notebook} -----", flush=True)
            if result.returncode == 0:
                line = f"       {notebook} PASSED" if jobs > 1 else "       PASSED"
                print(line, flush=True)
                log_line(line)
                outcome[notebook] = True
            else:
                print(flush=True)
                print(f"=== FAILED: {notebook} ===", flush=True)
                log_line(f"       {notebook} FAILED" if jobs > 1 else "       FAILED")
                outcome[notebook] = False
                stop.set()

    # A failure stops new notebooks from starting; those already running are
    # let finish. A fault in this harness is re-raised by .result() rather
    # than left in a future nobody reads, which would pass without the example.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_example, n, nb) for n, nb in enumerate(notebooks, 1)]
        for fut in futures:
            try:
                fut.result()
            except Exception as exc:
                with lock:
                    print(f"=== HARNESS ERROR: {exc!r} ===", flush=True)
                stop.set()
    if stop.is_set():
        # Clean up temp directory and caches
        shutil.rmtree(fast_check_dir, ignore_errors=True)
        _clear_cache_for_fast_check()
        return 1
    passed_list = [nb for nb in notebooks if outcome.get(nb)]
    passed = len(passed_list)

    # Clean up temp directory and caches
    shutil.rmtree(fast_check_dir, ignore_errors=True)
    _clear_cache_for_fast_check()

    # Print summary
    print()
    print("=" * 44)
    print(f"=== ALL {passed}/{total} TESTS PASSED ===")
    print("=" * 44)
    print()
    print("Passed tests:")
    for i, name in enumerate(passed_list, 1):
        print(f"  {i}. {name}")
    print()
    print(f"Log saved to: {log_file}")
    print()

    # Write summary to log file
    with open(log_file, "a") as f:
        f.write("\n")
        f.write("=" * 44 + "\n")
        f.write(f"=== ALL {passed}/{total} TESTS PASSED ===\n")
        f.write("=" * 44 + "\n")
        f.write("\n")
        f.write("Passed tests:\n")
        for i, name in enumerate(passed_list, 1):
            f.write(f"  {i}. {name}\n")
        f.write(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    return 0


def _clear_cache_for_fast_check():
    """Clear the caches around fast_check's notebook runs, unless told to keep them.

    fast_check clears ``~/.cache/ppf-cts`` before and after the notebooks, so
    each notebook fetches its meshes the way a fresh install does. A host with
    no network access cannot fetch, so it seeds the cache beforehand and sets
    ``PPF_CTS_KEEP_CACHE=1`` to have the notebooks read that cache instead.
    Any other non-empty value is refused rather than treated as unset.
    """
    keep = os.environ.get("PPF_CTS_KEEP_CACHE", "")
    if keep == "1":
        print("=== Keeping Caches (PPF_CTS_KEEP_CACHE=1) ===")
        return 0
    if keep:
        raise SystemExit(f"PPF_CTS_KEEP_CACHE must be 1 or unset, got {keep!r}")
    return clear_cache()


def clear_cache():
    """Clear ppf-cts cache directories (not session data)."""
    script_dir = os.path.dirname(os.path.realpath(__file__))
    has_error = False

    print("=== Clearing Caches ===\n")

    # 1. Clear cache directory (~/.cache/ppf-cts on Linux/Mac)
    cache_dir = os.path.expanduser("~/.cache/ppf-cts")
    if os.path.exists(cache_dir):
        print("Removing cache directory...")
        try:
            shutil.rmtree(cache_dir)
            print(f"  [OK] Removed {cache_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {cache_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] Cache directory not found")

    # 2. Clear project-relative cache (cache/ppf-cts)
    proj_cache_dir = os.path.join(script_dir, "cache", "ppf-cts")
    if os.path.exists(proj_cache_dir):
        print("Removing project cache directory...")
        try:
            shutil.rmtree(proj_cache_dir)
            print(f"  [OK] Removed {proj_cache_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {proj_cache_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] Project cache directory not found")

    # 3. Clear export directory in examples (legacy location cleanup)
    export_dir = os.path.join(script_dir, "examples", "export")
    if os.path.exists(export_dir):
        print("Removing export directory in examples...")
        try:
            shutil.rmtree(export_dir)
            print(f"  [OK] Removed {export_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {export_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] Export directory in examples not found")

    print()
    if has_error:
        print("=== [FAIL] Some caches could not be cleared ===")
        return 1
    else:
        print("=== [SUCCESS] Cache Cleared ===")
        return 0


def clear_all():
    """Clear all ppf-cts directories including session data. Used for release/Docker builds."""
    script_dir = os.path.dirname(os.path.realpath(__file__))
    has_error = False

    print("=== Clearing All (Full Cleanup) ===\n")

    # 1. Clear cache directory (~/.cache/ppf-cts)
    cache_dir = os.path.expanduser("~/.cache/ppf-cts")
    if os.path.exists(cache_dir):
        print("Removing cache directory...")
        try:
            shutil.rmtree(cache_dir)
            print(f"  [OK] Removed {cache_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {cache_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] Cache directory not found")

    # 2. Clear project-relative cache (cache/ppf-cts)
    proj_cache_dir = os.path.join(script_dir, "cache", "ppf-cts")
    if os.path.exists(proj_cache_dir):
        print("Removing project cache directory...")
        try:
            shutil.rmtree(proj_cache_dir)
            print(f"  [OK] Removed {proj_cache_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {proj_cache_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] Project cache directory not found")

    # 3. Clear local session data (local/share/ppf-cts)
    local_dir = os.path.join(script_dir, "local", "share", "ppf-cts")
    if os.path.exists(local_dir):
        print("Removing local session data...")
        try:
            shutil.rmtree(local_dir)
            print(f"  [OK] Removed {local_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {local_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] Local session data not found")

    # 4. Clear user session data (~/.local/share/ppf-cts) - including venv
    user_data_dir = os.path.expanduser("~/.local/share/ppf-cts")
    if os.path.exists(user_data_dir):
        print("Removing user session data...")
        try:
            shutil.rmtree(user_data_dir)
            print(f"  [OK] Removed {user_data_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {user_data_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] User session data not found")

    # 5. Clear export directory in examples (legacy location cleanup)
    export_dir = os.path.join(script_dir, "examples", "export")
    if os.path.exists(export_dir):
        print("Removing export directory in examples...")
        try:
            shutil.rmtree(export_dir)
            print(f"  [OK] Removed {export_dir}")
        except Exception as e:
            print(f"  [FAIL] Could not remove {export_dir}: {e}")
            has_error = True
    else:
        print("  [SKIP] Export directory in examples not found")

    print()
    if has_error:
        print("=== [FAIL] Some directories could not be cleared ===")
        return 1
    else:
        print("=== [SUCCESS] Full Cleanup Complete ===")
        return 0


if __name__ == "__main__":
    # Check architecture - only x86_64 is supported
    machine = platform.machine().lower()
    if machine not in ("x86_64", "amd64", "x64"):
        print(f"Error: Architecture '{machine}' is not supported.")
        print("This script only supports x86_64 architecture.")
        sys.exit(1)

    if not os.path.exists(os.path.expanduser("~/.config")):
        os.makedirs(os.path.expanduser("~/.config"))

    args = sys.argv[1:]
    skip_confirmation = False
    while "--skip-confirmation" in args:
        args.remove("--skip-confirmation")
        skip_confirmation = True

    if args:
        mode = args[0]
        if mode in ("help", "-h", "--help"):
            show_help()
            sys.exit(0)
        elif mode == "nvim":
            install_nvim()
        elif mode == "lazyvim":
            install_lazyvim()
        elif mode == "lazygit":
            install_lazygit()
        elif mode == "fish":
            install_fish()
        elif mode == "ohmyzsh":
            install_oh_my_zsh()
        elif mode == "tmux":
            set_tmux()
        elif mode == "clangd":
            create_clang_config()
        elif mode == "vscode":
            create_vscode_ext_recommend()
        elif mode == "time":
            set_time()
        elif mode == "jupyter":
            start_jupyter()
        elif mode == "requirements":
            dump_python_requirements("requirements.txt")
        elif mode == "clear_cache":
            sys.exit(clear_cache())
        elif mode == "clear_all":
            sys.exit(clear_all())
        elif mode == "run_tests":
            from frontend.tests._runner_ import run_all_tests

            success = run_all_tests()
            sys.exit(0 if success else 1)
        elif mode == "fast_check":
            # Parse optional limit argument (e.g., fast_check 3)
            # and `--jobs N` (e.g., fast_check --jobs 3) to run N at once.
            rest = list(args[1:])
            jobs = 1
            if "--jobs" in rest:
                k = rest.index("--jobs")
                jobs = int(rest[k + 1])
                del rest[k:k + 2]
                if jobs < 1:
                    print("--jobs must be at least 1")
                    sys.exit(2)
            limit = int(rest[0]) if rest else None
            sys.exit(fast_check(limit, jobs))
        elif mode == "all":
            create_clang_config()
            install_nvim()
            install_fish()
            set_tmux()
            install_lazygit()
            install_lazyvim()
    else:
        if not skip_confirmation:
            # Require confirmation before running the full environment setup.
            confirmation = (
                input(
                    "Are you running this in a disposable Docker container or a virtual server? [y/N] "
                )
                .strip()
                .lower()
            )
            if confirmation not in ("y", "yes"):
                print("Exiting without making changes.")
                sys.exit(1)

        create_venv()
        setup()
