# 🛠️ Install

Install the add-on, then point it at a solver (see
[Connections](../connections/index.md)).

## Prerequisites

You need these:

- **Blender 5.0 or newer.**
- **A supported platform:** Apple-silicon macOS, x86-64 or arm64 Linux, x64 or
  arm64 Windows. Blender itself needs no GPU.
- **A solver**, which the add-on does not include (see [The Solver](#the-solver)).
- **Internet access** for Option A and the module install buttons.

### The Solver

1. Unzip a distribution from
   [GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases),
   or build
   [st-tech/ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver).
2. For native connections (**Windows Native**, **macOS Native**, **Linux
   Native**), set **Solver Path** to that folder. For SSH and Docker, the
   solver lives on the host or in the container.

| Hardware | Build | Platforms |
| -------- | ----- | --------- |
| NVIDIA GPU (Turing or newer, driver 580+) | CUDA 13.2+ | Linux (x86_64, arm64), Windows (x64) |
| AMD GPU | ROCm | Linux (x86_64), Windows (x64) |
| Apple silicon | Metal | macOS |
| Any CPU | CPU | macOS, Windows, Linux |

- CPU is substantially slower.
- x64 Windows and x86_64 Linux distributions hold CUDA, ROCm, and CPU; see
  {ref}`Choosing the Build <choosing-the-build>`.
- `ppf-contact-solver --backend` prints `cuda`, `rocm`, `metal`, or `cpu`.
- The ROCm build has not been run on real AMD hardware.

### Python Modules

**paramiko and docker-py** are optional. When one is needed, **Backend
Communicator** shows a button to click once:

| Button | Connection types |
| ------ | ---------------- |
| **Install Paramiko to Add-on Directory** | **SSH**, **SSH Command**, **Docker over SSH**, **Docker over SSH Command** |
| **Install Docker-Py to Add-on Directory** | **Docker** |

Modules go into Blender's user `scripts/addons/modules`.

**cbor2** is bundled, and **Transfer** needs it. If it is missing (for example,
in a hand-copied add-on):

- The **Solver** panel shows *cbor2 is missing; Transfer and Run cannot
  encode*.
- Click **Install cbor2 to Add-on Directory** atop **Backend Communicator**. <!-- [feature] op:ssh.install_cbor2 -->

<!-- [feature] tool:get_install_status -->
[MCP](../integrations/mcp.md) agents can use `install_paramiko`,
`install_docker` and `install_cbor2`. Poll `get_install_status` until
`installing` is false.

:::{note}
The add-on looks for `ppf-cts-server` (`ppf-cts-server.exe` on Windows Native)
only under your path, in the
{ref}`build layouts <choosing-the-build>`.
:::

## Install the Add-on

| Option | Use when |
| ------ | -------- |
| A (recommended) | You want one-click upgrades. |
| B | No internet, or a specific release. |
| C | You work from a source checkout. |

### Option A: Add as a Remote Repository (recommended)

1. Open **Edit > Preferences > Get Extensions**.
2. Click **Repositories** at the top right, then **+** and **Add Remote
   Repository**.
3. Paste this into **URL** and click **Create**:

   ```
   https://github.com/st-tech/ppf-contact-solver/releases/download/addon-latest/index.json
   ```

4. With the repository enabled, search **Get Extensions** for `ZOZO` and click
   **Install** on **ZOZO's Contact Solver**.
5. Open the 3D Viewport sidebar (<kbd>N</kbd>) for the **ZOZO's Contact
   Solver** tab.

**Get Extensions** lists new releases; one click upgrades.

### Option B: Install from a Downloaded Zip

1. On [GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases),
   open an add-on release (tag `addon-YYYY-MM-DD-HHMM`, titled *Blender Add-on*
   and the version). Download its **Blender Extension Zip**
   (`ppf_contact_solver_<date>.zip`).
2. Open **Edit > Preferences > Get Extensions**.
3. In the top-right dropdown, pick **Install from Disk...** and choose the zip.
4. Open the sidebar (<kbd>N</kbd>) and find the **ZOZO's Contact Solver** tab.

The zip includes everything, cbor2 too. It does not update itself: to
upgrade, repeat with a newer zip.

### If the Sidebar Tab Does Not Appear

1. Check the extension is enabled in **Edit > Preferences > Add-ons**.
2. If it is, re-enable it and read the console error. On Windows use **Window >
   Toggle System Console**; elsewhere start Blender from a terminal.

See [Troubleshooting](../troubleshooting.md#installation).

### Option C: Install from a Source Checkout (for Contributors)

Use this for checkout work or unreleased builds. The script links
`blender_addon/` into Blender, so edits apply after a restart. The first run
needs `python3` (or `python`) on `PATH` and internet, to download cbor2. Later
runs work offline.

1. Clone the repository and `cd` into it.
2. Run the script from the repository root.

   On macOS or Linux:

   ```bash
   ./install-blender-addon.sh
   ```

   On Windows PowerShell:

   ```powershell
   .\install-blender-addon.ps1
   ```

   If PowerShell says *running scripts is disabled on this system*, run
   `powershell -ExecutionPolicy Bypass -File .\install-blender-addon.ps1`.

   The script detects your Blender version. If Blender has never been launched, point the script at its binary:

   ```bash
   PPF_BLENDER_BIN=/path/to/blender ./install-blender-addon.sh
   ```

   ```powershell
   $env:PPF_BLENDER_BIN = "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"
   .\install-blender-addon.ps1
   ```

3. Enable **ZOZO's Contact Solver** under **Edit > Preferences > Add-ons**, or
   pass `--addons bl_ext.user_default.ppf_contact_solver`.
4. Check for the sidebar tab, as in Option A.

To remove the link:

```bash
./install-blender-addon.sh --uninstall
```

```powershell
.\install-blender-addon.ps1 -Uninstall
```

Uninstall lists the packages in `scripts/addons/modules` and asks whether to
delete them. The default, also without a terminal, is to keep them.

:::{admonition} Under the hood
:class: toggle

The cbor2 files are named in `blender_manifest.toml` but absent from a fresh
clone. Without them **Transfer** would fail, so the script stops rather than
link an incomplete add-on. It skips downloading once they are present.

Without `python3` or `python` on `PATH`, set `PPF_PYTHON_BIN`
(`PPF_BUILD_PYTHON` on Windows) to an interpreter.
:::

## Interface Language

The add-on follows Blender's language for Japanese, Korean and Simplified
Chinese.

1. Open **Edit > Preferences > Interface**, section **Language**.
2. Choose the **Language**.
3. Tick **Interface** (labels) and **Tooltips**.

Other languages show English, as do these pages.
[MCP](../integrations/mcp.md) replies are always English.

## Video Walkthroughs

<figure style="text-align: center; margin: 1.5rem 0;">

[![Video: Windows Setup](../images/tutorials/windows-opt.jpg)](https://zozo.box.com/s/jhs75ddc3oihrl4bw4fa00hpi2dsjdrs){target="_blank" rel="noopener"}

<figcaption>Windows Setup: an end-to-end install walkthrough on Windows.</figcaption>
</figure>

<figure style="text-align: center; margin: 1.5rem 0;">

[![Video by Faebe Tutorials: setup and workflow walkthrough](https://img.youtube.com/vi/FfCDo5dDYro/maxresdefault.jpg)](https://www.youtube.com/watch?v=FfCDo5dDYro){target="_blank" rel="noopener"}

<figcaption>Watch this first to learn. Video tutorial by <a href="https://www.youtube.com/@faebetutorials" target="_blank" rel="noopener">Faebe Tutorials</a>: a full setup and workflow walkthrough.</figcaption>
</figure>

See also [Video Tutorials](../tutorial.md).
