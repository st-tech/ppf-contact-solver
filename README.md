# ZOZO's Contact Solver 🫶

A contact solver for physics-based simulations
involving 👚 shells, 🪵 solids, 🪢 rods, 🧱 rigid bodies and ⏳ sand. Started as an in-house physics engine at [ZOZO, Inc.](https://corp.zozo.com/en/), the largest fashion e-commerce company in Japan, and now evolving with the community [(Credits)](./articles/community_credits.md). All open-source.

[![Getting Started](https://github.com/st-tech/ppf-contact-solver/actions/workflows/getting-started.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/getting-started.yml)
[![All Examples](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once.yml)
[![All Examples (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once-win.yml)
[![Python API Docs](https://github.com/st-tech/ppf-contact-solver/actions/workflows/make-docs.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/make-docs.yml)
[![Docker Build](https://github.com/st-tech/ppf-contact-solver/actions/workflows/build-docker.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/build-docker.yml)
[![Build Release](https://github.com/st-tech/ppf-contact-solver/actions/workflows/release.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/release.yml)
[![Blender CI](https://github.com/st-tech/ppf-contact-solver/actions/workflows/blender.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/blender.yml)
![solver_logo](./asset/image/teaser-image.jpg)

> 🤖 **LLM Transparency:** We **highly** respect that readers expect human-written content. We work hard to keep the author's own voice, and our use of LLMs is clarified in [(Markdown)](./articles/llm_transparency.md).

> ⚖️ **Criticism for Fairness:** For fairness, we also share the criticism this solver has received [(Markdown)](./articles/criticism.md).

## 📌 TL;DR

If you use Blender, the easiest way in is to watch the [Faebe Tutorials walkthrough](https://www.youtube.com/watch?v=FfCDo5dDYro). The earlier [CGMatter walkthrough](https://www.youtube.com/watch?v=D0k6evTvJDg) is also good, although some of it is outdated now. Then grab the [release](https://github.com/st-tech/ppf-contact-solver/releases) and check our [video tutorials](https://st-tech.github.io/ppf-contact-solver/blender_addon/tutorial.html). Before using it, please read the [criticism](./articles/criticism.md) and the [Disclaimer and Limitations](#-disclaimer-and-limitations).

⚠️ Please disable or uninstall the add-on when you are not using it ([why](#-disclaimer-and-limitations)).

## 👀 Quick Look

🎨 Simulate remotely or locally from our [Blender add-on](https://st-tech.github.io/ppf-contact-solver) (screenshots taken on macOS)

<https://github.com/user-attachments/assets/2d012342-049f-4ce0-b6df-ad41961807d1>

<https://github.com/user-attachments/assets/f266111e-7380-428b-8a3c-25eac4f039e5>

🚀 Or run it locally: `./ppf-contact-solver` (macOS/Linux), double click `start.bat` (Windows), or a Docker command (Linux/Windows)

![glance-terminal](./asset/image/glance-terminal.webp)

🌐 Click the URL and explore our examples

![glance-jupyter](./asset/image/glance-jupyter.webp)

## 🚧 Disclaimer and Limitations

- **⏳ Offline use:** This solver is not real time, although some examples run at an interactive rate.
- **🧪 Not production ready (yet):** We still have many bugs, and surely some we have not found yet. The known ones are listed in [Issues](https://github.com/st-tech/ppf-contact-solver/issues).
- **🔌 Disable when not in use:** Please disable or uninstall the add-on when you are not using it. Undiscovered bugs may affect performance, auto-save, or other parts of Blender in unexpected ways (e.g., [#36](https://github.com/st-tech/ppf-contact-solver/issues/36) and [#145](https://github.com/st-tech/ppf-contact-solver/issues/145), both fixed).
- **🐌 CPU and Metal backends are slow:** They are meant for evaluation, learning, and small examples. For larger scenes, you will need a powerful GPU.
- **⚖️ Criticism exists:** Some community videos made critical comments, and we collected them [(Markdown)](./articles/criticism.md).

<details>
<summary><b>Show more limitations</b></summary>

- **🐢 Not the fastest:** Other recent work reports faster results. We keep making ours faster; see the [optimization history](#-optimization-history).
- **📉 Not differentiable:** There are no gradients, so inverse design and learning are out of scope.
- **👤 Development pace:** It is maintained by Ryoichi Ando alone, and the time is limited.
- **🟥 AMD GPUs not tested every version:** ROCm has been run on real hardware ([discussion](https://github.com/st-tech/ppf-contact-solver/discussions/131#discussioncomment-18525860)), but the author does not own any AMD GPU and relies on bug reports from the community.
- **🛠️ Add-on setup takes effort:** It is not a one-click setup. The solver backend has to be deployed separately, either locally or remotely.

</details>

## ✨ Highlights

- **💪 100% Penetration-Free Upon Success**: No snagging intersections [(Details)](#-our-penetration-free-guarantee).
- **🥼 Not Rubbery**: Any single triangle never extends beyond strict upper bounds (e.g., 1%).
- **🚀 Massively Parallel**: Both contact and elasticity solvers are run on the GPU.
- **⏲ Scalable**: An extreme case goes beyond 180M contacts, not just one million.
- **🎨 Blender Add-on**: Simulate remotely and fetch results locally, even on macOS.
- **🖥️ Cross Platform**: Both the add-on and the solver engine run natively on macOS, Windows, and Linux.
- **🎛️ Cross Architecture**: We natively support Apple silicon (Metal), NVIDIA (CUDA), and AMD (ROCm) GPUs.
- **📜 Permissive License**: Apache 2.0 allows commercial and proprietary use.

<details>
<summary><b>Show more highlights</b></summary>

- **📐 Finite Element Method**: We use FEM for deformables and symbolic force jacobians.
- **📊 Parameters Calibrated**: Fabric presets match real measurements [(Report)](https://st-tech.github.io/ppf-contact-solver/fabric-report/index.html).
- **🚲 Cache Efficient**: Everything on the GPU runs in single precision, never double.
- **🦀 Rust-First**: We minimize the use of C++ to maximize safety, without compromising performance.
- **🧮 SIMD-Optimized CPU Backend**: Our CPU code runs natively on both x86_64 and ARM64.
- **🤖 MCP Support**: Let a LLM run simulations for you using natural language.
- **🌐 JupyterLab Included**: Open your browser and run examples right away [(Video)](https://zozo.box.com/s/jgd6ijfmwee04vvnnfzapq7m2eq7cxy8).
- **🐍 Documented Python APIs**: Our Python code is fully [docstringed](https://st-tech.github.io/ppf-contact-solver/jupyterlab_api/module_reference.html) and lintable [(Video)](https://zozo.box.com/s/52atrfn70vn8u07iwzbyrrz5ameczo03).
- **🐳 Docker Sealed**: All can be deployed fast. The image is ~1GB.
- **☁️ Cloud-Ready**: Our solver can be deployed on major cloud platforms.
- **✨ Stay Clean**: You can remove all traces after use.
- **⚔️ Highly Stressed**: We use GitHub Actions to run stress tests [10 times in a row](#️-ten-consecutive-runs).
- **🐛 Community Tested**: Users report bugs and we fix them [(Issues)](https://github.com/st-tech/ppf-contact-solver/issues).
- **🙏 Community Shaped**: Reports and requests that improved the solver are credited by name [(Credits)](./articles/community_credits.md).

</details>

## 🔖 Table of Contents

- [📈 Optimization History](#-optimization-history)
- [📝 Change History](#-change-history)
- [🎓 Technical Materials](#-technical-materials)
- [⚡️ Requirements](#️-requirements)
- [💨 Getting Started](#-getting-started)
  - [🍎 macOS Native](#-macos-native)
  - [🪟 Windows Native Executable](#-windows-native-executable)
  - [🐧 Linux Native](#-linux-native)
  - [🐳 Docker (Linux and Windows)](#-docker-linux-and-windows)
- [🐍 How To Use](#-how-to-use)
  - [🎨 Blender Add-on](#-blender-add-on)
    - [🌏 Community Translations](#-community-translations)
  - [🌐 JupyterLab](#-jupyterlab)
    - [📚 Python APIs and Parameters](#-python-apis-and-parameters)
- [🤖 To AI Agents](#-to-ai-agents)
- [🔍 Obtaining Logs](#-obtaining-logs)
- [🖼️ Catalogue](#️-catalogue)
  - [🎨 Blender Add-on Examples](#-blender-add-on-examples)
  - [🌐 JupyterLab Examples](#-jupyterlab-examples)
  - [🏗️ Large Scale Examples](#️-large-scale-examples)
- [🚀 GitHub Actions](#-github-actions)
  - [⚔️ Ten Consecutive Runs](#️-ten-consecutive-runs)
  - [📦 Action Artifacts](#-action-artifacts)
- [📡 Deploying on Cloud Services](#-deploying-on-cloud-services)
- [🤝 Community Response](#-community-response)
  - [📺 YouTube](#-youtube)
  - [🎬 Shorts and Reels](#-shorts-and-reels)
  - [📰 Articles](#-articles)
  - [🧩 Blender Add-ons](#-blender-add-ons)
  - [📣 Sharing Your Work](#-sharing-your-work)
- [💼 Commercial Use and Beyond](#-commercial-use-and-beyond)
- [📬 Contributing](#-contributing)
- [💬 Participating Discussions](#-participating-discussions)
- [📨 Reaching the Author](#-reaching-the-author)
- [🔒 Our Penetration-free Guarantee](#-our-penetration-free-guarantee)
- [❓ Frequently Asked Questions](#-frequently-asked-questions)
- [⭐ Star History](#-star-history)
- [🙏 Acknowledgements](#-acknowledgements)

### 📚 Advanced Contents

- 🐞 Bug Fixes and Updates [(Markdown)](./articles/bug.md)
- 🙏 Community Credits [(Markdown)](./articles/community_credits.md)

## 📈 Optimization History

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./asset/image/simulation-time/sim-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./asset/image/simulation-time/sim-light.svg">
  <img alt="Optimization History" src="./asset/image/simulation-time/sim-light.svg">
</picture>

## 📝 Change History

- (2026.12.28) Added a [node interface](https://st-tech.github.io/ppf-contact-solver/blender_addon/workflow/node_editor.html) to the Blender Add-on: a node graph can hold the whole solver setup in place of the sidebar panels.
- (2026.12.28) Added a two-way coupled [fluid simulator](https://st-tech.github.io/ppf-contact-solver/blender_addon/workflow/params/fluid_simulator.html) for cloth and soft bodies.
- (2026.09.19) Added support for Apple (Metal) and AMD (ROCm) GPUs, and CPU support for x86_64 and aarch64 with SIMD optimization (AVX2 and NEON).
- (2026.07.09) Added a [performance article](./articles/performance.md) benchmarking the speedup across all examples.
- (2026.06.30) Added rigidbody support based on [Painless Differentiable Rotation Dynamics](https://dl.acm.org/doi/10.1145/3730944).
- (2026.06.30) Added sand support.
- (2026.06.30) Achieved 2x performance improvement [with help of feedback from @Hurleyworks](https://github.com/st-tech/ppf-contact-solver/discussions/86).
- (2026.04.30) Added a Blender Add-on support. See the [documentation](https://st-tech.github.io/ppf-contact-solver).

📚 For the complete change history, see [articles/changes.md](./articles/changes.md).

## 🎓 Technical Materials

#### 📘 **A Cubic Barrier with Elasticity-Inclusive Dynamic Stiffness**

<https://github.com/user-attachments/assets/ac104255-604e-4890-9fb1-59732f004f0a>

- 📚 Published in [ACM Transactions on Graphics (TOG) Vol.43, No.6](https://dl.acm.org/doi/abs/10.1145/3687908)
- 🎥 Main video [(Video)](https://zozo.box.com/s/ylyv8798ue38ra5vqo2dgjhx48edy6j9)
- 🎥 Additional video examples [(Directory)](https://zozo.box.com/s/inyyosspazk7z79zf9yeikt4xxy641g3)
- 🎥 Presentation videos [(Short)](https://zozo.box.com/s/fv07obu61ajn8s8s6ub9i7j9id5h4l2v) [(Long)](<https://zozo.box.com/s/3ewlqk47bss9v39g26nlsb99qhxsc50v>)
- 📃 Main paper [(PDF)](https://zozo.box.com/s/ckss1ejz0lbw848pg1qo7eqtvujsogy5) ([Hindsight)](./articles/hindsight.md)
- 📊 Supplementary PDF [(PDF)](https://zozo.box.com/s/ylqjobig0bq55eox5evjt49u2tcyqljm)
- 🤖 Supplementary scripts [(Directory)](https://zozo.box.com/s/m6h1t5eykdsuynx7kqr3wqi9789pfl9n)
- 🔍 Singular-value eigenanalysis [(Markdown)](./articles/eigensys.md)

##### 📌 Reference Implementation

The main branch is undergoing frequent updates and deviates from the paper.
To retain consistency with the paper, we have a separate branch ```sigasia-2024```.

- 🛠️ Only maintenance updates are planned for this branch.
- 🚫 General users *should not* use this branch as it is not optimized for best performance.
- 🚫 All algorithmic changes listed in this [(Markdown)](./articles/bug.md) are excluded from this branch.
- 📦 We also provide a pre-compiled Docker image of this branch: ```ghcr.io/st-tech/ppf-contact-solver-compiled-sigasia-2024:latest```
- 🌐 [Template Link for vast.ai](https://cloud.vast.ai?ref_id=85288&template_id=0c7544fb5eda5ac95bf945c6b1249175)

## ⚡️ Requirements

| Hardware | Backend | Runs on | Good to know |
| --- | --- | --- | --- |
| 🟩 NVIDIA GPU | CUDA 13.2+ | Linux (x86_64, arm64), Windows (x86_64) | Turing (RTX 20 / GTX 16 / T4) or newer with driver 580+; RTX 4090 / 5090 for large scenes; 3090 / 4070 / 5070 for small to medium ones |
| 🟥 AMD GPU | ROCm | Linux (x86_64), Windows (x86_64) | gfx9 through gfx12 |
| 🍎 Apple silicon | Metal | macOS | M1 / A14 generation or newer |
| 💻 Any CPU | CPU (x86_64, arm64) | macOS, Windows, Linux | SIMD-optimized using AVX2 and NEON instructions |

You will also need:

- 🐳 A Docker environment (see [below](#-docker-linux-and-windows)), supported only on x86_64 with an NVIDIA GPU (CUDA)
- 🎨 Blender 5+ (only if you intend to use the Blender add-on)

## 💨 Getting Started

Please deploy the solver engine first. This is needed for both the Blender add-on and JupyterLab.

> ⚠️ Do not run `warmup.py` locally. If you do, you are very likely to hit failures and find it difficult to clean up.

> 🤔 If you are cautious, you can review the [build workflow](https://github.com/st-tech/ppf-contact-solver/actions/workflows/release.yml) to verify safety yourself.
We try to maximize transparency; **we never build locally and upload.**

#### 🍎 macOS Native

For Apple silicon Mac users, a self-contained folder is available (Metal and CPU).
No Python, Homebrew, or Xcode installation is needed, and nothing is installed outside the folder.

1. Download the latest release from [GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases) and unzip
2. Open Terminal and change into the unzipped folder
3. Run `./ppf-contact-solver`

JupyterLab will auto-start, and you should be able to access it at <http://localhost:8080>.
Keep your terminal window open. To shut it down, just press `Ctrl+C`.

#### 🪟 Windows Native Executable

For Windows 10/11 users, a self-contained executable (several hundred MB) is available.
No Python, Docker, or CUDA Toolkit installation is needed.
All should simply work out of the box [(Video)](https://zozo.box.com/s/9rthkw122fyss5qxuf5mie9xywg7jzdz).
The x86_64 archive carries CUDA, ROCm, and CPU; Windows on ARM runs CPU.

1. Install the latest driver for your GPU: NVIDIA [(Link)](https://www.nvidia.com/en-us/drivers/) or AMD [(Link)](https://www.amd.com/en/support), skipped for a CPU-only run
2. Download the latest release from [GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases) and unzip
3. Double click `start.bat`

JupyterLab will auto-start. You should be able to access it at <http://localhost:8080>.

#### 🐧 Linux Native

For Linux users, a self-contained directory is available for x86_64 and aarch64 with glibc 2.28 or newer.
The x86_64 archive carries CUDA, ROCm, and CPU; aarch64 carries CUDA and CPU.
No Python, CUDA Toolkit, or ROCm installation is needed.

1. Install the latest driver for your GPU: NVIDIA [(Link)](https://www.nvidia.com/en-us/drivers/) or AMD [(Link)](https://www.amd.com/en/support), skipped for a CPU-only run
2. Download the latest release from [GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases) and unzip
3. Run `./ppf-contact-solver`

JupyterLab will auto-start, and you should be able to access it at <http://localhost:8080>.
Keep your terminal window open. To shut it down, just press `Ctrl+C`.

#### 🐳 Docker (Linux and Windows)

Install an NVIDIA driver [(Link)](https://www.nvidia.com/en-us/drivers/) on your host system, and follow the instructions below specific to your operating system to get Docker running:

🐧 Linux | 🪟 Windows
----|----
Install the Docker engine from here [(Link)](https://docs.docker.com/engine/install/). Also, install the NVIDIA Container Toolkit [(Link)](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Just to make sure that the Container Toolkit is loaded, run `sudo service docker restart`. | Install Docker Desktop [(Link)](https://docs.docker.com/desktop/setup/install/windows-install/). You may need to log out or reboot after the installation. After logging back in, launch Docker Desktop to ensure that Docker is running.

Next, run the following command to start the container. If no edits are needed, just copy and paste:

##### 🪟 Windows (PowerShell)

```bash
$MY_WEB_PORT = 8080      # JupyterLab port on your side
$MY_BLENDER_PORT = 9090  # Solver port for the Blender add-on
$IMAGE_NAME = "ghcr.io/st-tech/ppf-contact-solver-compiled:latest"
docker run --rm -it `
  --name ppf-contact-solver `
  --gpus all `
  -p ${MY_WEB_PORT}:${MY_WEB_PORT} `
  -p ${MY_BLENDER_PORT}:${MY_BLENDER_PORT} `
  -e WEB_PORT=${MY_WEB_PORT} `
  $IMAGE_NAME # Image size ~1GB
```

##### 🐧 Linux (Bash/Zsh)

```bash
MY_WEB_PORT=8080      # JupyterLab port on your side
MY_BLENDER_PORT=9090  # Solver port for the Blender add-on
IMAGE_NAME=ghcr.io/st-tech/ppf-contact-solver-compiled:latest
docker run --rm -it \
  --name ppf-contact-solver \
  --gpus all \
  -p ${MY_WEB_PORT}:${MY_WEB_PORT} \
  -p ${MY_BLENDER_PORT}:${MY_BLENDER_PORT} \
  -e WEB_PORT=${MY_WEB_PORT} \
  $IMAGE_NAME # Image size ~1GB
```

The image download shall start. Our image is hosted on [GitHub Container Registry](https://github.com/st-tech/ppf-contact-solver/pkgs/container/ppf-contact-solver-compiled) (~1GB).
JupyterLab will then auto-start. Eventually you should be seeing:

```
==== JupyterLab Launched! 🚀 ====
     http://localhost:8080
    Press Ctrl+C to shutdown
================================
```

Next, open your browser and navigate to <http://localhost:8080>. The port `8080` can change if you change the `MY_WEB_PORT` variable.
Keep your terminal window open. Now you are ready to go! 🎉

#### 🛑 Shutting Down

To shut down the container, just press `Ctrl+C` in the terminal.
The container will be removed and all traces will be cleaned up. 🧹

> If you wish to keep the container running in the background, replace `--rm` with `-d`. To shut down the container and remove it, run `docker stop ppf-contact-solver && docker rm ppf-contact-solver`.

#### 🔧 Advanced Installation

If you wish to build the Docker image from scratch, please refer to the cleaner installation guide [(Markdown)](./articles/install.md).

## 🐍 How To Use

We have two frontends sharing the same solver engine: a Blender add-on (inside Blender's UI) and JupyterLab (Python in your browser).

With either one, the actual simulation can run on a remote headless server over the internet.
This means that **you don't have to own NVIDIA hardware**, but can rent it at [vast.ai](https://vast.ai) for less than $0.5 per hour.
Actually, this [(Video)](https://zozo.box.com/s/jgd6ijfmwee04vvnnfzapq7m2eq7cxy8) was recorded on a [vast.ai](https://vast.ai) instance. The experience is good! 👍
Of course, a local NVIDIA GPU (Windows/Linux) or an Apple silicon Mac works too.

### 🎨 Blender Add-on

Our Blender add-on aims to offer a familiar UI that feels as if everything runs locally. Under the hood, it can run the simulations on a **remote** server and fetch the results back.
Remarkably, it works even on **macOS** 😊, and **you can work on a laptop without worrying about draining the battery fast**. 🔋

To get started, see [How to Install](https://st-tech.github.io/ppf-contact-solver/blender_addon/getting_started/install.html). The documentation below covers the full workflow:

<p align="center">
  <a href="https://st-tech.github.io/ppf-contact-solver"><img src="./asset/image/read-blender-addon-docs.svg" alt="Read Blender Add-on Documentation" height="35"></a>
</p>

> ⚠️ Please disable or uninstall the add-on when you are not using it ([why](#-disclaimer-and-limitations)).

🎬 Do you prefer video? [Faebe Tutorials](https://www.youtube.com/@faebetutorials) walks you through the full setup:

<p align="center"><a href="https://www.youtube.com/watch?v=FfCDo5dDYro"><img src="https://img.youtube.com/vi/FfCDo5dDYro/maxresdefault.jpg" alt="ZOZOs CLOTH SIMULATION TUTORIAL BLENDER!"></a></p>

An earlier walkthrough by [CGMatter](https://www.youtube.com/@CGMatter), [*ZoZos Contact Solver - The ultimate Blender cloth simulator*](https://www.youtube.com/watch?v=D0k6evTvJDg), is also good, though partly outdated now. Thank you, CGMatter!

<p align="center"><a href="https://www.youtube.com/watch?v=D0k6evTvJDg"><img src="https://img.youtube.com/vi/D0k6evTvJDg/maxresdefault.jpg" alt="ZoZos Contact Solver - The ultimate Blender cloth simulator"></a></p>

#### 📖 Docs Look

Our [docs site](https://st-tech.github.io/ppf-contact-solver) has workflow guides and recorded walkthroughs. Please take a look! 👀

<table>
<tr>
<td width="50%" valign="top"><img src="./docs/blender_addon/images/screenshots/documentation-dark-small.png" alt="Workflow documentation page on the docs site, showing the Blender / solver coordinate system explanation."></td>
<td width="50%" valign="top"><img src="./docs/blender_addon/images/screenshots/video-tutorials-dark-small.jpg" alt="Video Tutorials page on the docs site, showing a grid of recorded walkthroughs."></td>
</tr>
<tr>
<td valign="top">Workflow documentation page. <a href="https://st-tech.github.io/ppf-contact-solver/blender_addon/workflow/index.html">(Link)</a></td>
<td valign="top">Video tutorials page. <a href="https://st-tech.github.io/ppf-contact-solver/blender_addon/tutorial.html">(Link)</a></td>
</tr>
</table>

#### 🖼️ UI Look

<table>
<tr>
<td width="50%" valign="top"><img src="./docs/blender_addon/images/gallery/kite-ui-small.jpg" alt="The kite scene set up inside Blender using the add-on."></td>
<td width="50%" valign="top"><img src="./docs/blender_addon/images/gallery/zebra-ui-small.jpg" alt="The zebra scene set up inside Blender using the add-on."></td>
</tr>
<tr>
<td valign="top">Kite scene set up in Blender. <a href="https://zozo.box.com/s/dbtktx71fd0gb4z2trnvew7l3t8fuwxu">(full-size)</a></td>
<td valign="top">Zebra scene set up in Blender. <a href="https://zozo.box.com/s/bkt5uviyqx825os7r854xslurqpxcj2k">(full-size)</a></td>
</tr>
</table>

![Blender add-on overview](./docs/blender_addon/images/blender.webp)

#### 🤖 From Natural Language to Simulation (via MCP)

Every add-on tool is exposed through an MCP server. This means any LLM (Claude, Codex, etc.) can build a scene, tune it, and run it from just a prompt:

<table>
<tr>
<td width="50%" valign="top"><img src="./docs/blender_addon/images/gallery/mcp.webp" alt="Codex terminal on the left driving Blender on the right through the MCP server, building a bowl-and-spheres scene from a natural language prompt."></td>
<td width="50%" valign="top"><img src="./docs/blender_addon/images/gallery/drape-over-sphere.webp" alt="A cloth sheet draped over a sphere, produced from a single natural language prompt through the MCP server."></td>
</tr>
<tr>
<td valign="top">Codex (left) driving Blender (right) through the add-on's MCP server.</td>
<td valign="top">A prompt: drape a sheet over a sphere and make an animation video mp4 render 300 frames.</td>
</tr>
</table>

#### 🐍 From a Python Script to Simulation

You can also drive the whole pipeline from a script in Blender's scripting editor. This is handy for procedural setup and batch variants. Here is a sheet draping over a sphere:

```python
import addon_utils
import importlib
import bpy

# Look up the add-on module under whichever extension repository Blender
# installed it into and grab the public solver API.
addon = next(m for m in addon_utils.modules() if m.__name__.endswith(".ppf_contact_solver"))
solver = importlib.import_module(f"{addon.__name__}.ops.api").solver

# Reset any prior state.
solver.clear()

# Create a sphere (the static collider) at the origin.
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=0.5, location=(0, 0, 0))
bpy.context.object.name = "Sphere"

# Create a 2x2 sheet just above the sphere as a 64x64 grid.
bpy.ops.mesh.primitive_grid_add(x_subdivisions=64, y_subdivisions=64, size=2, location=(0, 0, 0.6))
sheet = bpy.context.object
sheet.name = "Sheet"

# Pin the two corners on the -x edge via a vertex group.
vg = sheet.vertex_groups.new(name="Corners")
corner_indices = [
    i for i, v in enumerate(sheet.data.vertices)
    if v.co.x < -0.99 and abs(abs(v.co.y) - 1.0) < 0.01
]
vg.add(corner_indices, 1.0, "REPLACE")

# Build solver groups.
cloth = solver.create_group("Cloth", type="SHELL")
cloth.add("Sheet")
cloth.param.enable_strain_limit = True
cloth.param.strain_limit_percent = 5.0
cloth.param.bend = 1

ball = solver.create_group("Ball", type="STATIC")
ball.add("Sphere")

# Pin the two sheet corners.
cloth.create_pin("Sheet", "Corners")

# Scene parameters.
solver.param.frame_count = 100
solver.param.step_size = 0.01
```

Here's how the script runs inside Blender [(full-size)](https://zozo.box.com/s/m86w3jyprvz5dug2pr7k73bozdbgldfl):

![python-scripting](./docs/blender_addon/images/screenshots/python-scripting.jpg)

For the full `solver.*` surface, see the [Blender Python API guide](https://st-tech.github.io/ppf-contact-solver/blender_addon/integrations/python_api.html).

#### 🌏 Community Translations

Our add-on ships with UI catalogs for 日本語, 简体中文, and 한국어. You can select them from **Edit → Preferences → Interface → Language**.
[narznarznarz](https://github.com/narznarznarz) polished our Korean catalog to match Blender's own Korean terminology [(Discussion)](https://github.com/st-tech/ppf-contact-solver/discussions/94):

- 🇰🇷 [`ko_KR.json`](https://github.com/narznarznarz/ppf-contact-solver/blob/narznarznarz-patch-1/blender_addon/i18n/ko_KR.json) by [narznarznarz](https://github.com/narznarznarz)

To install, [download it](https://raw.githubusercontent.com/narznarznarz/ppf-contact-solver/narznarznarz-patch-1/blender_addon/i18n/ko_KR.json) (keep the name `ko_KR.json`) and overwrite the `ko_KR.json` in the installed add-on's `i18n` directory, which this prints in Blender's **Python Console**:

```python
import addon_utils, os
addon = next(m for m in addon_utils.modules() if m.__name__.endswith(".ppf_contact_solver"))
print(os.path.join(os.path.dirname(addon.__file__), "i18n"))
```

Then restart Blender. Updating the add-on restores our catalog, so re-apply it after an update.

### 🌐 JupyterLab

Our frontend is accessible through a browser using our built-in JupyterLab interface.
All is set up when you open it for the first time. **No compilation is needed.**
Results can be interactively viewed through the browser and exported as needed.

Our Python interface is designed with the following principles in mind:

- **🛠️ In-Pipeline Tri/Tet Creation**: Depending on external 3D/CAD software for triangulation or tetrahedralization makes dynamic resolution changes cumbersome. We provide handy `.triangulate()` and `.tetrahedralize()` calls to keep everything in-pipeline, so you can skip explicit mesh exports.
- **🚫 No Mesh Data Included**: Preparing mesh data using external tools can be cumbersome. Our frontend minimizes this effort by allowing meshes to be created on the fly or downloaded when needed.
- **🔗 Method Chaining**: We adopt the method chaining style from JavaScript, making the API intuitive to understand and read smoothly.
- **📦 Single Import for Everything**: All frontend features are accessible by simply importing with `from frontend import App`.

Here's an example of draping five sheets over a sphere with two corners pinned.
We have more examples in the [examples](./examples/) directory. Please take a look! 👀

```python
# import our frontend
from frontend import App

# make an app
app = App.create("drape")

# create a square mesh resolution 128 spanning the xz plane
V, F = app.mesh.square(res=128, ex=[1, 0, 0], ey=[0, 0, 1])

# add to the asset and name it "sheet"
app.asset.add.tri("sheet", V, F)

# create an icosphere mesh radius 0.5
V, F = app.mesh.icosphere(r=0.5, subdiv_count=4)

# add to the asset and name it "sphere"
app.asset.add.tri("sphere", V, F)

# create a scene
scene = app.scene.create()

# define gap between sheets
gap = 0.01

for i in range(5):

    # add the sheet asset to the scene with an vertical offset
    obj = scene.add("sheet").at(0, gap * i, 0)

    # pick two corners
    corner = obj.grab([1, 0, -1]) + obj.grab([-1, 0, -1])

    # pin the corners
    obj.pin(corner)

    # set the strict limit on maximum strain to 5% per triangle
    obj.param.set("strain-limit", 0.05)

# add a sphere mesh at a lower position with jitter and set it static collider
scene.add("sphere").at(0, -0.5 - gap, 0).jitter().pin()

# compile the scene and report stats
scene = scene.build().report()

# preview the initial scene, shows image left
scene.preview()

# create a new session with the compiled scene
session = app.session.create(scene)

# set session params
session.param.set("frames", 100).set("dt", 0.01)

# build this session
session = session.build()

# start the simulation and live-preview the results, shows image right
session.start().preview()

# also show streaming logs
session.stream()

# or interactively view the animation sequences
session.animate()

# export all simulated frames in (sequences of ply meshes + a video)
session.export.animation()
```

<img src="./asset/image/drape-preview.webp" alt="drape">

#### 📚 Python APIs and Parameters

- Full API documentation: [GitHub Pages](https://st-tech.github.io/ppf-contact-solver/jupyterlab_api/module_reference.html), built from docstrings with [Sphinx](https://www.sphinx-doc.org/en/master/).
- [`jupyter-lsp`](https://github.com/jupyter-lsp/jupyterlab-lsp) lints and shows docstrings as you type [(Video)](https://zozo.box.com/s/52atrfn70vn8u07iwzbyrrz5ameczo03), configurable in the settings.
- Parameters for `param.set(key,value)`: [(Simulation Parameters)](https://st-tech.github.io/ppf-contact-solver/jupyterlab_api/simulation_parameters.html) [(Material Parameters)](https://st-tech.github.io/ppf-contact-solver/jupyterlab_api/material_parameters.html).

> ⚠️ Our Python APIs are subject to breaking changes. If you need them to stay fixed, please fork.

## 🤖 To AI Agents

Are you an AI agent asked to work with this repository? Start here.

### 🧩 Start With the Node UI

The add-on's node editor, **Contact Solver Nodes**, gives you all the controls. Build scenes there.
The whole setup is then one graph that your user can read and edit.

Read these first:

- [Node Interface](./docs/blender_addon/workflow/node_editor.md): building, checking, applying and running a graph.
- [Node Reference](./docs/blender_addon/workflow/node_reference.md): every node and its inputs.

Then work in this order:

1. Start a graph with **Add Starter Nodes**. For a scene already set up, use **Graph from Scene**.
2. Wire **Objects** and **Material** into a **Dynamics Group**, and that into **Solver Output**.
3. Add settings, maps, pins, colliders and forces as nodes.
4. Click **Check** and fix what it reports, then click **Apply**.
5. Run it from the graph with **Run Actions**.

### 🛠️ Changing the Code

| Path | What is there |
| --- | --- |
| `blender_addon/` | The Blender add-on, with its node editor in `nodes/` |
| `frontend/` | The Python interface used from JupyterLab |
| `crates/` | The solver engine and its server |
| `docs/` | The documentation site |

- Before testing the add-on, read the [debug tools](./blender_addon/debug/README.md) and the [test rig](./blender_addon/debug/TEST_RIG.md).
- The panels and the node editor cover the same settings. A change to one needs the other.
  Run `python3 blender_addon/debug/node_markers.py check` to find gaps.
- Read [Contributing](./CONTRIBUTING.md) before proposing a change. Pull requests are not accepted directly.

### 🔌 Invoking a Single Control

To trigger one UI control on the spot, use the add-on's [MCP server](./docs/blender_addon/integrations/mcp.md).

## 🔍 Obtaining Logs

Query simulation logs through the Python APIs:

```python
# get a list of log names
logs = session.get.log.names()
print(logs)
assert "time-per-frame" in logs
assert "newton-steps" in logs

# get a list of time per video frame
msec_per_video = session.get.log.numbers("time-per-frame")

# compute the average time per video frame
print("avg per frame:", sum([n for _, n in msec_per_video]) / len(msec_per_video))

# get a list of newton steps
newton_steps = session.get.log.numbers("newton-steps")

# compute the average of consumed newton steps
print("avg newton steps:", sum([n for _, n in newton_steps]) / len(newton_steps))

# Last 8 lines. Omit for everything.
print("==== log stream ====")
for line in session.get.log.stdout(n_lines=8):
    print(line)
```

Some representative logs, where `vid_time` is video time in seconds (`float`), `ms` is simulation time in milliseconds (`int`), and `vid_frame` is the video frame count (`int`):

| **Name** | **Description** | **Format**
|---------------|----------------|------------
| time-per-frame | Time per video frame | `list[(vid_frame,ms)]` |
| matrix-assembly | Matrix assembly time | `list[(vid_time,ms)]` |
| pcg-linsolve | Linear system solve time | `list[(vid_time,ms)]` |
| line-search | Line search time | `list[(vid_time,ms)]` |
| time-per-step | Time per step | `list[(vid_time,ms)]` |
| newton-steps | Newton iterations per step | `list[(vid_time,count)]` |
| num-contact | Contact count | `list[(vid_time,count)]` |
| max-sigma | Max stretch | `list(vid_time,float)` |

Full list of logs: [(GitHub Pages)](https://st-tech.github.io/ppf-contact-solver/jupyterlab_api/log_channels.html).

Some entries have several records at the same video time, since operations such as the linear solve repeat at each Newton step.

To get the raw log stream:

```python
# Last 8 lines. Omit for everything.
for line in session.get.log.stdout(n_lines=8):
    print(line)
```

Sample output:

```text
* dt: 1.000e-03
* max_sigma: 1.045e+00
* avg_sigma: 1.030e+00
------ newton step 1 ------
   ====== contact_matrix_assembly ======
   > dry_pass...0 msec
   > rebuild...7 msec
   > fillin_pass...0 msec
```

`session.get.log.stderr()` returns `stderr` as `list[str]` (if it exists).
Logs update in real time, so you can fetch them while the simulation runs.

## 🖼️ Catalogue

### 🎨 Blender Add-on Examples

All built with our [add-on](#-blender-add-on). Each saved `.blend` carries everything the add-on needs.

||||
|---|---|---|
|[kite.blend](https://zozo.box.com/s/j5tg9hy7nf1fdea1yg0s6holzwwus77t) [(Video)](https://zozo.box.com/s/7siwyp04s1vs48znwnt5vx1vhgodyr4h)|[crumple.blend](https://zozo.box.com/s/69ysygaqfud3bba8v3w33eqcbfn6l76u) [(Video)](https://zozo.box.com/s/ddrqqq87gpn0mekqx0yaukez87casten)|[puff.blend](https://zozo.box.com/s/mfc64djyjyunuhnmn51rm4jexxenx0si) [(Video)](https://zozo.box.com/s/8dpuoqbg80vxvxwsga36nz1633vx4k6u)|
|![](./docs/blender_addon/images/gallery/kite.webp)|![](./docs/blender_addon/images/gallery/crumple.webp)|![](./docs/blender_addon/images/gallery/puff.webp)|
|[press.blend](https://zozo.box.com/s/n1upezi7j0eufmrsief4qh252of7g1nq) [(Video)](https://zozo.box.com/s/nt8s46e6kke9poruvxmtxv5v56p2ysit)|[zebra.blend](https://zozo.box.com/s/qcos081dolarpczz8mheegvwqalxcnu2) [(Video)](https://zozo.box.com/s/rvcqynftqk27fczplafm0wgt95xmhb1k)|[curtain.blend](https://zozo.box.com/s/f8775589v2jd3nnmm7dzjrfy44xmbuhl) [(Video)](https://zozo.box.com/s/e558genjdno7jz9m0svojte5eco6q7tm)|
|![](./docs/blender_addon/images/gallery/press.webp)|![](./docs/blender_addon/images/gallery/zebra.webp)|![](./docs/blender_addon/images/gallery/curtain.webp)|

Each script below, run in Blender's Scripting editor, generates the simulated portion (objects, groups, pins, and parameters). Cameras, lighting, and props are set up in Blender's UI.

|||||
|---|---|---|---|
|[cards.py](./examples/blender/cards.py) [(Video)](https://zozo.box.com/s/3xihxxigc6atsoss4vrh72qppgdvihy5)|[five-twist.py](./examples/blender/five-twist.py) [(Video)](https://zozo.box.com/s/71a22jxs5r68wk08j283p4fwj1q4543u)|[noodle.py](./examples/blender/noodle.py) [(Video)](https://zozo.box.com/s/orx2xs715i15l4urmnxns8qs9djhntvs)|[woven.py](./examples/blender/woven.py) [(Video)](https://zozo.box.com/s/16pmmgkpk6r18ae90cwjaknod6cd7y2w)|
|![](./docs/blender_addon/images/gallery/cards.webp)|![](./docs/blender_addon/images/gallery/five-twist.webp)|![](./docs/blender_addon/images/gallery/noodle.webp)|![](./docs/blender_addon/images/gallery/woven.webp)|

Scripts with the [fluid simulator](https://st-tech.github.io/ppf-contact-solver/blender_addon/workflow/params/fluid_simulator.html): [fluid-flag.py](./examples/blender/fluid-flag.py) (a flag in the wind), [fluid-fan.py](./examples/blender/fluid-fan.py) (a fan and ribbons) and [fluid-papers.py](./examples/blender/fluid-papers.py) (paper blown by a fast ball).

### 🌐 JupyterLab Examples

All run on our Python frontend. Each has a notebook and a video.

|||||
|---|---|---|---|
|[woven.ipynb](./examples/woven.ipynb) [(Video)](https://zozo.box.com/s/0kgqmurmahwpvufuplbse9f83lsd7cjs)|[stack.ipynb](./examples/stack.ipynb) [(Video)](https://zozo.box.com/s/cy0pmlu5wwzmhri2qhrereqgobbv4eh6)|[trampoline.ipynb](./examples/trampoline.ipynb) [(Video)](https://zozo.box.com/s/syi5q1ywgtwrqx1f9xcjgz5m4jzagdra)|[needle.ipynb](./examples/needle.ipynb) [(Video)](https://zozo.box.com/s/zlrb6xk4gg4yjm2tspyv6u2n8vlo3dyb)|
|![](./asset/image/catalogue/woven.mp4.webp)|![](./asset/image/catalogue/stack.mp4.webp)|![](./asset/image/catalogue/trampoline.mp4.webp)|![](./asset/image/catalogue/needle.mp4.webp)|
|[cards.ipynb](./examples/cards.ipynb) [(Video)](https://zozo.box.com/s/7c114pua0107xkz4nc3bwfdzpkhgn1o9)|[codim.ipynb](./examples/codim.ipynb) [(Video)](https://zozo.box.com/s/o3en7lkzz2xhi0i9hzfdidau7pp7nco2)|[hang.ipynb](./examples/hang.ipynb) [(Video)](https://zozo.box.com/s/lcgnivq93ahvp1uccw91t13ht6qggopx)|[trapped.ipynb](./examples/trapped.ipynb) [(Video)](https://zozo.box.com/s/lnnyeqrvm86rxnwyjxhojfj0jgm5nphn)|
|![](./asset/image/catalogue/cards.mp4.webp)|![](./asset/image/catalogue/codim.mp4.webp)|![](./asset/image/catalogue/hang.mp4.webp)|![](./asset/image/catalogue/trapped.mp4.webp)|
|[domino.ipynb](./examples/domino.ipynb) [(Video)](https://zozo.box.com/s/p5ksfqja1ew3c6vntco5zq6g0kgf7xoo)|[noodle.ipynb](./examples/noodle.ipynb) [(Video)](https://zozo.box.com/s/wvsn7byr4yv80wixi5cs8mgoubco6kp4)|[drape.ipynb](./examples/drape.ipynb) [(Video)](https://zozo.box.com/s/fuisqc3wpnynd46mvdc7z2gat7mkjw07)|[five-twist.ipynb](./examples/five-twist.ipynb) [(Video)](https://zozo.box.com/s/36h8jpu5vcgc5t4xln2l68afj7izsx4h)|
|![](./asset/image/catalogue/domino.mp4.webp)|![](./asset/image/catalogue/noodle.mp4.webp)|![](./asset/image/catalogue/drape.mp4.webp)|![](./asset/image/catalogue/quintupletwist.mp4.webp)|
|[ribbon.ipynb](./examples/ribbon.ipynb) [(Video)](https://zozo.box.com/s/qxsx2it6kvd6p5ufqtmge6pd63lmhcny)|[curtain.ipynb](./examples/curtain.ipynb) [(Video)](https://zozo.box.com/s/ii938zyr4ytks5bnpbch3ystztuqq8mu)|[fishingknot.ipynb](./examples/fishingknot.ipynb) [(Video)](https://zozo.box.com/s/56dqf3fmnd0qr9pptqe8u8mw8vooh01p)|[friction.ipynb](./examples/friction.ipynb) [(Video)](https://zozo.box.com/s/15r5o7rrowwtbrsrjjpj35v8xt92ufhr)|
|![](./asset/image/catalogue/ribbon.mp4.webp)|![](./asset/image/catalogue/curtain.mp4.webp)|![](./asset/image/catalogue/fishingknot.mp4.webp)|![](./asset/image/catalogue/friction.mp4.webp)|
|[belt.ipynb](./examples/belt.ipynb) [(Video)](https://zozo.box.com/s/7ovalnjrptprcib7z0hj85lvr3yuhroz)|[fitting.ipynb](./examples/fitting.ipynb) [(Video)](https://zozo.box.com/s/pdcswk4ytzqgo98cjo91ensprgxz2umm)|[roller.ipynb](./examples/roller.ipynb) [(Video)](https://zozo.box.com/s/5156ez3b7rsvldqbgxsd7irhwp7mo2nc)|[yarn.ipynb](./examples/yarn.ipynb) [(Video)](https://zozo.box.com/s/3ly6riq5id8y9ukvbpnfnlro3qttylxw)|
|![](./asset/image/catalogue/belt.mp4.webp)|![](./asset/image/catalogue/fitting.mp4.webp)|![](./asset/image/catalogue/roller.mp4.webp)|![](./asset/image/catalogue/yarn.mp4.webp)|

#### 🏗️ Large Scale Examples

Run on a [vast.ai](https://vast.ai) RTX 4090. They can take days, so GitHub Actions skip them.

| | | |
|---|---|---|
| [large-twist.ipynb](./examples/large-twist.ipynb) [(Video)](https://zozo.box.com/s/awtqwo572t7ixuy04va478zn6f69djlr) | [large-five-twist.ipynb](./examples/large-five-twist.ipynb) [(Video)](https://zozo.box.com/s/v62q7cbfnpl3hufwwy2nmewyes2w1iw6) | [large-woven.ipynb](./examples/large-woven.ipynb) [(Video)](https://zozo.box.com/s/kc81msjfo4yw9eozn8i8bean0gbph0pj) |
| ![twist](./asset/image/large-scale/twist.jpg) | ![five-twist](./asset/image/large-scale/five-twist.jpg) | ![woven](./asset/image/large-scale/woven.jpg) |

| Example | Commit | #Vert | #Face | #Rod | #Contact | #Frame | Time/Frame |
|---|---|---|---|---|---|---|---|
| large-twist | [a93dab5](https://github.com/st-tech/ppf-contact-solver/commit/a93dab59641eab47d6e3b0f8faaa9afd7df3948f) | 3.2M | 6.4M | ```N/A``` | 56.7M | 2,000 | 46.4s |
| large-five-twist | [6ab6984](https://github.com/st-tech/ppf-contact-solver/commit/6ab6984d95f67673f1ebfdc996b0320123d88bed) | 8.2M | 16.4M | ```N/A``` | 184.1M | 2,413 | 144.5s |
| large-woven | [4c07b83](https://github.com/st-tech/ppf-contact-solver/commit/4c07b834b299e49bb08797940e9f0869789301b8) | 2.7M | ```N/A``` | 2.7M | 8.9M | 946 | 436.8s |

📝 You can close the browser or lose connection. Recover the session after reconnecting:

```python
# In case you shutdown the server (or kernel) and still want
# to restart, do this.
# Do not run other cells used to create this scene.
# You can also recover this way if you closed the browser.
# Just directly run this in a new cell or in a new notebook.

from frontend import App

# recover the session
session = App.recover("app-name")

# resume if not currently running
if not App.busy():
    session.resume()

# preview the current state
session.preview()

# stream the logs
session.stream()
```

## 🚀 GitHub Actions

We implemented GitHub Actions that test all of our examples except for the large scale ones, which take from days to weeks to finish.
We perform explicit intersection checks at the end of each step, which raises an error if an intersection is detected.
**This ensures that all steps are confirmed to be penetration-free if tests pass.**
The runner types are described as follows:

### [![Getting Started](https://github.com/st-tech/ppf-contact-solver/actions/workflows/getting-started.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/getting-started.yml)

This builds the solver and runs one headless example on a `g6e.2xlarge` AWS instance. It is not a self-hosted runner, meaning that each time it launches, all environments are fresh. 🌱

### [![All Examples](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once.yml) [![All Examples (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once-win.yml)

We use the GitHub-hosted runner, but the actual simulation runs on a `g6e.2xlarge` AWS instance.
Since we start with a fresh instance, the environment is clean every time.
Because we deploy on the cloud, this action runs in parallel, which reduces the total action time. 🌱

### [![Blender CI](https://github.com/st-tech/ppf-contact-solver/actions/workflows/blender.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/blender.yml)

This tests the [Blender add-on](#-blender-add-on) on Blender 5.2.0 across Linux, Windows, and macOS in parallel, against the real CUDA solver on fresh `g6e.2xlarge` AWS instances (macOS drives one over SSH). A headless rig runs the add-on UI scenarios, sharded across instances.

### 📦 Action Artifacts

We generate zipped action artifacts for each run. Please note that these artifacts will be deleted after a month. They include:

- **📝 Logs**: Detailed logs of the simulation runs.
- **📊 Metrics**: Performance metrics and statistics.
- **📹 Videos**: Simulated animations.

### ⚔️ Ten Consecutive Runs

We know that you can't judge the reliability of contact resolution by simply watching a single success video.
To ensure greater transparency, we run many of our examples through GitHub Actions not just once, but **10 times in a row** on both Linux and Windows.
This means that **a single failure out of 10 tests is considered a failure of the entire test suite!**
Also, we apply small jitters to the position of objects in the scene, so **at each run, the scene is slightly different.**

##### 🪟 Windows Native

[![drape.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/drape-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/drape-win.yml)
[![cards.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/cards-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/cards-win.yml)
[![curtain.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/curtain-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/curtain-win.yml)
[![friction.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/friction-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/friction-win.yml)
[![hang.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/hang-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/hang-win.yml)
[![needle.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/needle-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/needle-win.yml)
[![stack.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/stack-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/stack-win.yml)
[![trampoline.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trampoline-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trampoline-win.yml)
[![trapped.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trapped-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trapped-win.yml)
[![twist.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/twist-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/twist-win.yml)
[![five-twist.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/five-twist-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/five-twist-win.yml)
[![domino.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/domino-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/domino-win.yml)
[![belt.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/belt-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/belt-win.yml)
[![codim.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/codim-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/codim-win.yml)
[![fishingknot.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fishingknot-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fishingknot-win.yml)
[![fitting.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fitting-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fitting-win.yml)
[![noodle.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/noodle-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/noodle-win.yml)
[![ribbon.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/ribbon-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/ribbon-win.yml)
[![woven.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/woven-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/woven-win.yml)
[![yarn.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/yarn-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/yarn-win.yml)
[![roller.ipynb (Windows Native)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/roller-win.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/roller-win.yml)

##### 🐧 Linux

[![drape.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/drape.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/drape.yml)
[![cards.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/cards.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/cards.yml)
[![curtain.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/curtain.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/curtain.yml)
[![friction.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/friction.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/friction.yml)
[![hang.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/hang.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/hang.yml)
[![needle.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/needle.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/needle.yml)
[![stack.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/stack.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/stack.yml)
[![trampoline.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trampoline.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trampoline.yml)
[![trapped.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trapped.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/trapped.yml)
[![twist.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/twist.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/twist.yml)
[![five-twist.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/five-twist.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/five-twist.yml)
[![domino.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/domino.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/domino.yml)
[![belt.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/belt.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/belt.yml)
[![codim.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/codim.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/codim.yml)
[![fishingknot.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fishingknot.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fishingknot.yml)
[![fitting.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fitting.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/fitting.yml)
[![noodle.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/noodle.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/noodle.yml)
[![ribbon.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/ribbon.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/ribbon.yml)
[![woven.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/woven.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/woven.yml)
[![yarn.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/yarn.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/yarn.yml)
[![roller.ipynb](https://github.com/st-tech/ppf-contact-solver/actions/workflows/roller.yml/badge.svg)](https://github.com/st-tech/ppf-contact-solver/actions/workflows/roller.yml)

## 📡 Deploying on Cloud Services

Our solver is designed with cloud use in mind. We describe how to deploy it on vast.ai, Scaleway, Amazon Web Services and Google Compute Engine [(Markdown)](./articles/cloud_services.md).

## 🤝 Community Response

### 📺 YouTube

<table>
<tr>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=D0k6evTvJDg"><img src="https://img.youtube.com/vi/D0k6evTvJDg/maxresdefault.jpg" alt="ZoZos Contact Solver - The ultimate Blender cloth simulator"></a></td>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=dXfTz01Z-GM&t=616s"><img src="https://img.youtube.com/vi/dXfTz01Z-GM/maxresdefault.jpg" alt="Blender Gets Serious About Physics + Motion Designer Builds a Mograph App | Motion Mondays"></a></td>
</tr>
<tr>
<td valign="top"><a href="https://www.youtube.com/watch?v=D0k6evTvJDg"><em>ZoZos Contact Solver - The ultimate Blender cloth simulator</em></a> by <a href="https://www.youtube.com/@CGMatter">CGMatter</a>.</td>
<td valign="top"><a href="https://www.youtube.com/watch?v=dXfTz01Z-GM&t=616s"><em>Blender Gets Serious About Physics + Motion Designer Builds a Mograph App | Motion Mondays</em></a> by <a href="https://www.youtube.com/@SchoolofMotion">School of Motion</a>.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=VOORiyip4_c"><img src="https://img.youtube.com/vi/VOORiyip4_c/maxresdefault.jpg" alt="The Worst Bug In Games Is Now Gone Forever"></a></td>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=hM9vI36qXW0"><img src="https://img.youtube.com/vi/hM9vI36qXW0/maxresdefault.jpg" alt="NUEVA Simulacion de Telas PERFECTAS en Blender"></a></td>
</tr>
<tr>
<td valign="top"><a href="https://www.youtube.com/watch?v=VOORiyip4_c"><em>The Worst Bug In Games Is Now Gone Forever</em></a> by <a href="https://www.youtube.com/@TwoMinutePapers">Two Minute Papers</a>.</td>
<td valign="top"><a href="https://www.youtube.com/watch?v=hM9vI36qXW0"><em>NUEVA Simulacion de Telas PERFECTAS en Blender</em></a> by <a href="https://www.youtube.com/@MinerDesign">MinerDesign</a>.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=wPjqsq0N0ns"><img src="https://img.youtube.com/vi/wPjqsq0N0ns/maxresdefault.jpg" alt="Blender Now Has Mind-blowing Physics!"></a></td>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=0huIwBTcKHU&t=108s"><img src="https://img.youtube.com/vi/0huIwBTcKHU/maxresdefault.jpg" alt="Blender Physics Just Got Insane"></a></td>
</tr>
<tr>
<td valign="top"><a href="https://www.youtube.com/watch?v=wPjqsq0N0ns"><em>Blender Now Has Mind-blowing Physics!</em></a> by <a href="https://www.youtube.com/@DECODEDVFX">DECODED</a>.</td>
<td valign="top"><a href="https://www.youtube.com/watch?v=0huIwBTcKHU&t=108s"><em>Blender Physics Just Got Insane</em></a> by <a href="https://www.youtube.com/@CGDive">CGDive</a>.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=ivDtWRFewVM"><img src="https://img.youtube.com/vi/ivDtWRFewVM/maxresdefault.jpg" alt="Houdini Level Cloth Simulation in Blender?"></a></td>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=R-5sL80WKoc"><img src="https://img.youtube.com/vi/R-5sL80WKoc/hqdefault.jpg" alt="This Blender Addon Makes Cloth Simulation SO Much Better"></a></td>
</tr>
<tr>
<td valign="top"><a href="https://www.youtube.com/watch?v=ivDtWRFewVM"><em>Houdini Level Cloth Simulation in Blender?</em></a> by <a href="https://www.youtube.com/@InspirationTuts">InspirationTuts</a>.</td>
<td valign="top"><a href="https://www.youtube.com/watch?v=R-5sL80WKoc"><em>This Blender Addon Makes Cloth Simulation SO Much Better</em></a> by <a href="https://www.youtube.com/@Megani21">Megani</a>.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://youtu.be/ZagGwtRO3Ss?si=vbAPHeBAPhbqdemM&t=684"><img src="https://img.youtube.com/vi/ZagGwtRO3Ss/maxresdefault.jpg" alt="Blender 5.2 Cloth Simulation + The Secret to Better Collisions"></a></td>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=z5D5iCBqMKI"><img src="https://img.youtube.com/vi/z5D5iCBqMKI/maxresdefault.jpg" alt="This FREE Blender Add-on Could Solve Your Cloth Problems"></a></td>
</tr>
<tr>
<td valign="top"><a href="https://youtu.be/ZagGwtRO3Ss?si=vbAPHeBAPhbqdemM&t=684"><em>Blender 5.2 Cloth Simulation + The Secret to Better Collisions</em></a> by <a href="https://www.youtube.com/@styliz3d">Styliz 3D</a>.</td>
<td valign="top"><a href="https://www.youtube.com/watch?v=z5D5iCBqMKI"><em>This FREE Blender Add-on Could Solve Your Cloth Problems</em></a> by <a href="https://www.youtube.com/@blenderhub7">BlenderHub</a>.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=7BzCCpbpgKY&t=282s"><img src="https://img.youtube.com/vi/7BzCCpbpgKY/hqdefault.jpg" alt="These Blender Simulation Solvers Are Changing Everything"></a></td>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=eeYQ2qM3KPw"><img src="https://img.youtube.com/vi/eeYQ2qM3KPw/hqdefault.jpg" alt="I Tested &quot;Next-Gen&quot; Cloth Physics in Blender... Then It Stopped."></a></td>
</tr>
<tr>
<td valign="top"><a href="https://www.youtube.com/watch?v=7BzCCpbpgKY&t=282s"><em>These Blender Simulation Solvers Are Changing Everything</em></a> by <a href="https://www.youtube.com/@InspirationTuts">InspirationTuts</a>.</td>
<td valign="top"><a href="https://www.youtube.com/watch?v=eeYQ2qM3KPw"><em>I Tested "Next-Gen" Cloth Physics in Blender... Then It Stopped.</em></a> by <a href="https://www.youtube.com/@BracerJack">Bracer Jack</a>.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=FfCDo5dDYro"><img src="https://img.youtube.com/vi/FfCDo5dDYro/maxresdefault.jpg" alt="ZOZOs CLOTH SIMULATION TUTORIAL BLENDER!"></a></td>
<td width="50%" valign="top"><a href="https://www.youtube.com/watch?v=1anAYEKQjqE&t=133s"><img src="https://img.youtube.com/vi/1anAYEKQjqE/maxresdefault.jpg" alt="Amazing New Cloth Solvers Are Released"></a></td>
</tr>
<tr>
<td valign="top"><a href="https://www.youtube.com/watch?v=FfCDo5dDYro"><em>ZOZOs CLOTH SIMULATION TUTORIAL BLENDER!</em></a> by <a href="https://www.youtube.com/@faebetutorials">Faebe Tutorials</a>.</td>
<td valign="top"><a href="https://www.youtube.com/watch?v=1anAYEKQjqE&t=133s"><em>Amazing New Cloth Solvers Are Released</em></a> by <a href="https://www.youtube.com/@InspirationTuts">InspirationTuts</a>.</td>
</tr>
</table>

- [*Visual Components - ZOZO's Contact Solver Handshanking*](https://www.youtube.com/watch?v=k000SaPXK4Q) by [idkfa](https://www.youtube.com/@idkfa3).
- [*Blender 3D - ZOZO's Contact Solver Capability Test - Squished Cloths under Rubber Ball*](https://www.youtube.com/watch?v=emA3xxJjtOM) by [\[BH\]Lithium](https://www.youtube.com/@lithium820).
- [*Testing ZoZo's contact solver in blender*](https://www.youtube.com/watch?v=DkIWXsxFJLs) by [Colin T](https://www.youtube.com/@ManiacalV).
- [*Zozo's Contact Solver | Blender Test*](https://www.youtube.com/watch?v=EcTBUaeOu2U) by [YEETboys_666](https://www.youtube.com/@YEETboys_555).
- [*Zozo's Multi-Cloth Simulation | Blender Test*](https://www.youtube.com/watch?v=VVphAZokcjs) by [YEETboys_666](https://www.youtube.com/@YEETboys_555).
- [*Nedo, ZOZO の衣装シミュレーションを試す*](https://www.youtube.com/watch?v=hNYzc1h37f4) by [kiwi](https://www.youtube.com/@kiwi_10101).

### 🎬 Shorts and Reels

- [*Testing the new ZOZO Physics Contact Solver Addon for Blender*](https://www.youtube.com/shorts/50dQrbSYoWk) by [Max Grob](https://www.youtube.com/@maxgrob1412).
- [*Will the Steel Ball Pass Through?*](https://www.youtube.com/shorts/-s57o9FHM9c) by [ゴリランド](https://www.youtube.com/@%E3%82%B4%E3%83%AA%E3%83%A9%E3%83%B3%E3%83%89).
- [*Will the Minecraft Slime Block Drop?*](https://www.youtube.com/shorts/H2ncgaLnU6s) by [ゴリランド](https://www.youtube.com/@%E3%82%B4%E3%83%AA%E3%83%A9%E3%83%B3%E3%83%89).
- [*Will the Slime Block Make It Down?*](https://www.youtube.com/shorts/yPJKib9Smzc) by [ゴリランド](https://www.youtube.com/@%E3%82%B4%E3%83%AA%E3%83%A9%E3%83%B3%E3%83%89).
- [*Will the Squishy Balls Fit Through?*](https://www.youtube.com/shorts/qvGMO8czEAA) by [ゴリランド](https://www.youtube.com/@%E3%82%B4%E3%83%AA%E3%83%A9%E3%83%B3%E3%83%89).
- https://www.youtube.com/shorts/l84D9OJNJ8U by [Arslan Ashraf](https://www.youtube.com/@ArslanCreates3D).
- https://www.youtube.com/shorts/Pr5J5vSydvg by [Arthendo](https://www.youtube.com/@arthendo4175).
- https://www.youtube.com/shorts/3NTj1SCucQM by [Pedram](https://www.youtube.com/@Pedramai).
- https://www.instagram.com/reel/DdpRXR5SfSR/ by [avril.studios](https://www.instagram.com/avril.studios/).
- https://www.instagram.com/reel/DeRXEnVNqL2/ by [ohonkanen](https://www.instagram.com/ohonkanen/).
- https://www.instagram.com/reel/Debyir-oTZH/ by [fatdog3d](https://www.instagram.com/fatdog3d/).
- https://www.instagram.com/reel/DeWQeBZCf1y/ by [blenderhub7](https://www.instagram.com/blenderhub7/).
- https://www.instagram.com/reel/DY1RyzftwCC/ by [imhere_imj](https://www.instagram.com/imhere_imj/).
- https://www.instagram.com/reel/DYzoS9mRbHc/ by [alanmsyarif](https://www.instagram.com/alanmsyarif/).
- https://www.instagram.com/reel/DY9kzq6g7qk/ by [motionfig.studio](https://www.instagram.com/motionfig.studio/).
- https://www.instagram.com/reel/DZLNAgyP0GV/ by [4ntho3d](https://www.instagram.com/4ntho3d/).
- https://www.instagram.com/reel/DboXtShx8f1/ by [femto_gd](https://www.instagram.com/femto_gd/).
- https://www.instagram.com/reel/DbnwIr1KHBG/ by [mathisrigolle](https://www.instagram.com/mathisrigolle/).
- https://www.instagram.com/reel/DeIUtg1FcdB/ by [billy.coder](https://www.instagram.com/billy.coder/).

### 📰 Articles

- [*A New Open-Source Physics Engine for Blender - ZOZO's Contact Solver*](https://www.reddit.com/r/blender/comments/1ti5bbh/a_new_opensource_physics_engine_for_blender_zozos/) on [r/blender](https://www.reddit.com/r/blender/).
- [*New Simulation Method To Achieve Accuracy In Collision Physics*](https://80.lv/articles/new-simulation-method-to-achieve-accuracy-in-collision-physics) by Amber Rutherford on [80 Level](https://80.lv/).
- [*New Research Might Have Finally Solved the Clipping Bug*](https://www.live-laugh-love.world/blog/game-collision-bugs-solution/) by LLL Inc.
- [*New Open-Source Physics Engine For Blender Released*](https://80.lv/articles/new-open-source-physics-engine-for-blender-released) on [80 Level](https://80.lv/).
- [*Dancing Skeleton with Realistic Fabric Simulation in Blender*](https://80.lv/articles/dancing-skeleton-with-realistic-fabric-simulation-in-blender) on [80 Level](https://80.lv/).
- [*The Official Blender Add-on for ZOZO's Contact Solver - An Open-Source Physics Solver*](https://www.pixelsham.com/2026/05/20/the-official-blender-add-on-for-zozos-contact-solver-an-open-source-physics-solver/) on [PixelSham](https://www.pixelsham.com/).
- [*ZOZO's Contact Solver Blender Add-on 2026*](https://3dnchu.com/archives/zozos-contact-solver-b3d/) (Japanese article) on [3D人-3dnchu-](https://3dnchu.com/).
- [*ZOZO Releases Open-Source High-Precision Physics Simulation "ppf-contact-solver", Enabling Large-Scale Cloth Simulation from Blender*](https://modelinghappy.com/archives/68744) (Japanese article) on [MODELING HAPPY](https://modelinghappy.com/).
- [*ZOZO's Contact Solver: open-source physics simulation lands in Blender 5*](https://www.kabum.it/blog/zozo-ppfcontact-solver-for-blender/) on [Kabum](https://www.kabum.it/).
- [*The Polynomial That Fixed 30 Years of Cloth Simulation*](https://towardsdatascience.com/the-polynomial-that-fixed-30-years-of-cloth-simulation/) by Ferran Alia on [Towards Data Science](https://towardsdatascience.com/).
- [*GALAXY S26 ULTRA new colors*](https://blenderartists.org/t/galaxy-s26-ultra-new-colors/1643756) by NARZ.CG on [Blender Artists](https://blenderartists.org/).
- [*ZOZO's Contact Solver (ppf-contact-solver) Blender Add-on Installation Procedure*](https://note.com/mon38/n/n34b4687db39d?hl=en) (Japanese article) by [mon38](https://note.com/mon38) on [note](https://note.com/).

### 🧩 Blender Add-ons

Alongside our [official Blender add-on](#-blender-add-on), the following community add-ons are also available:

- [AndoSim](https://github.com/Slaymish/AndoSim)
- [ArzteZ-PPF-solver](https://github.com/tavcitavci-sys-tavci-ui/ArzteZ-PPF-solver)

### 📣 Sharing Your Work

Our docs and tutorials still need a lot of work. The author would greatly appreciate it if you shared your own videos, write-ups, or blog posts, anywhere you like.

If you post on [X.com](https://x.com), please consider tagging [**#ZOZOContactSolver**](https://x.com/hashtag/ZOZOContactSolver) so others can find it.

## 💼 Commercial Use and Beyond

This project is released under the [Apache License 2.0](./LICENSE), except the Blender add-on, which is licensed under GPL-3.0-or-later. Details, and how to build your own solver [(Markdown)](./articles/commercial_use.md).

## 📬 Contributing

We appreciate your interest in opening pull requests, but we are not ready to accept them directly. For the time being, please open an issue for bug reports and proposals [(Markdown)](./articles/contributing.md). Thank you!

## 💬 Participating Discussions

Questions, ideas and conversations are all welcome in [GitHub Discussions](https://github.com/st-tech/ppf-contact-solver/discussions) [(Markdown)](./articles/contact.md).

## 📨 Reaching the Author

How to reach the author, and how to share your work [(Markdown)](./articles/contact.md#-reaching-the-author).

## 🔒 Our Penetration-free Guarantee

We use Continuous Collision Detection (CCD), **not Discrete Collision Detection (DCD)**. Our [cubic barrier](#-technical-materials) theoretically guarantees penetration-free contact by construction, not heuristics, **only when a solution is found.** In extreme cases, or with bugs, the solver may crash, stall, or take nearly forever. **What we guarantee is that every step that succeeds is free of intersections.**

Why no intersections remain after a successful step, and why an intersection error can also mean an impossible setup [(Markdown)](./articles/penetration_free.md).

## ❓ Frequently Asked Questions

| Question | Answer |
| --- | --- |
| Why did ZOZO, Inc. make this? | To accelerate our internal R&D. Please read this article from [ZOZO, Inc.](https://corp.zozo.com/en/) (Japanese): <https://corp.zozo.com/topics/20241125-siggraphasia/> |
| A fashion company made this? | We started, and the community helped a lot [(Credits)](./articles/community_credits.md). |
| Is there any criticism of this solver? | Yes. See [Criticism for Fairness](./articles/criticism.md). |
| Why is this very slow? | We use a very different physics that guarantees strain limiting (e.g., no stretching over 2%) and penetration-free. That costs a lot. Other popularized solvers (e.g., XPBD) are much faster, but we don't know how to satisfy the two guarantees with them. We keep making it faster; see the [optimization history](#-optimization-history) timeline. |
| This paper &lt;XXX&gt; is faster than yours! | We are aware of that, so we never claim the state-of-the-art performance. We keep working on speed; see the [optimization history](#-optimization-history) timeline. |
| Then why not use &lt;XXX&gt;? | We need to check two things for &lt;XXX&gt;. First, whether it provides a strain limit guarantee, which is very important for us. Second, whether it runs entirely in single precision, since any use of double precision would prevent it from compiling on Apple Metal. |
| Then, if &lt;XXX&gt; can do all of that, will you adopt it? | The adoption cost is not free. Also, incorporating third-party techniques requires our internal legal review. |
| Should we use it? | Honestly, not yet for serious use. We still have many bugs, and performance is too slow. A lot needs to be fixed and improved. We are on it, and the [optimization history](#-optimization-history) timeline shows the speed-ups so far. |
| Why should I use this now that I can vibe-code everything you show me? | To save AI tokens. Yes, you can, but you don't want to drain tokens doing the same thing again. You can extend this, and that would be even better than this. |
| Is this QA tested? | Yes, through GitHub Actions, for both the [add-on](https://github.com/st-tech/ppf-contact-solver/actions/workflows/blender.yml) and the [solver](https://github.com/st-tech/ppf-contact-solver/actions/workflows/run-all-once.yml). However, this does not guarantee that all bugs are eliminated. |
| Can I leave the add-on enabled? | When not in use, disable or uninstall it. Undiscovered bugs may affect performance, auto-save, or other parts of Blender (e.g., [#36](https://github.com/st-tech/ppf-contact-solver/issues/36) and [#145](https://github.com/st-tech/ppf-contact-solver/issues/145), both fixed). |
| I bumped into a bug. | We kindly ask you to report it via [GitHub Issues](https://github.com/st-tech/ppf-contact-solver/issues). See [Contributing](#-contributing) for what to attach. |
| Is this better than &lt;Your Favorite Product&gt;? | Partly yes, partly no. ZOZO's Contact Solver is not a drop-in replacement for any commercial product. |
| So what is it good for? | See the [Catalogue](#️-catalogue) and the community [YouTube](#-youtube) videos. They show what we can do. |
| Why did you separate the backend communicator and the solver engine? I would prefer an all-in-one, single-click setup. | Our main target is cloud use, such as AWS, rather than running on a desktop computer. |
| Why did you make the setup this complicated? | For internal use reasons. For now, see the [Faebe Tutorials YouTube video](https://www.youtube.com/watch?v=FfCDo5dDYro) and our [video tutorials](https://st-tech.github.io/ppf-contact-solver/blender_addon/tutorial.html). They are much cleaner. |
| The UI is not very user friendly, either. | Due to internal reasons. We designed it that way to make debugging easier for us. |
| I don't have GPUs. Can I use this? | Yes, all the features run on the CPU backend (or Metal on Apple silicon), but it does not scale to large-scale scenes. See [Requirements](#️-requirements). |
| Does it run on AMD and Apple silicon (Metal) GPUs? | Yes. See [Requirements](#️-requirements). |
| Is it really intersection-free? | If the simulation does not crash or stall, yes, it is exactly 100% intersection-free. We never promise that the simulation will not crash or stall. |
| Why should I believe you? | We perform explicit intersection checks at the end of every step. See [How Do We Promise No Intersections?](./articles/penetration_free.md#-how-do-we-promise-no-intersections). |
| Overhyped? | Many people seem to think it runs in real time and are disappointed to learn that it does not. We have laid out clear limitations in [Disclaimer and Limitations](#-disclaimer-and-limitations). |
| I got an intersection error. Where is your guarantee? | In some situations, penetration is structurally unavoidable. See [Intersection Errors Can Also Indicate an Impossible Setup](./articles/penetration_free.md#-intersection-errors-can-also-indicate-an-impossible-setup). |
| Doesn't LLM-assisted coding compromise reliability? | The author can neither write code faster than an LLM nor write smarter or more polished code than the latest LLM models. We run extensive tests through [GitHub Actions](#-github-actions) to assure reliability as best we can. |
| But LLMs can make mistakes. | The author makes more mistakes. |
| Did you write everything using AI? | We try to let AI handle what it is reliable at. However, Claude Code did not exist when our [TOG paper (2024)](#-technical-materials) was published, and until it did, we wrote everything ourselves, except for completions suggested by Copilot. We know what we are doing. |
| Is this really free? | Yes. |
| How large is your team? | A single person (Ryoichi Ando). Security reviews and legal checks are done by responsible teams at ZOZO, Inc. |
| Is this really made by a single person? | The author is a single person backed by the support of the company, and heavily helped by the community [(Credits)](./articles/community_credits.md). |
| This README is TL;DR. | Just watch the [Faebe Tutorials YouTube video](https://www.youtube.com/watch?v=FfCDo5dDYro). That's the best starting point. |
| I can make this better! | Please do so. As long as you adhere to the [Apache License 2.0](./LICENSE) (and, for the Blender add-on, the [GPL-3.0-or-later](./blender_addon/LICENSE)), you are free to distribute and commercialize your own. |

## ⭐ Star History

<a href="https://www.star-history.com/?repos=st-tech%2Fppf-contact-solver&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=st-tech/ppf-contact-solver&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=st-tech/ppf-contact-solver&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=st-tech/ppf-contact-solver&type=date&legend=top-left" />
 </picture>
</a>

## 🙏 Acknowledgements

The author thanks [ZOZO, Inc.](https://corp.zozo.com/en/) for permitting the release of the code and the team members for assisting with the internal paperwork for this project.
The author also thanks the GitHub users whose [Issues](https://github.com/st-tech/ppf-contact-solver/issues), [Discussions](https://github.com/st-tech/ppf-contact-solver/discussions), and feature requests strengthened this solver ([Community Credits](./articles/community_credits.md)), and everyone who shared videos on YouTube.
This repository is owned by [ZOZO, Inc.](https://corp.zozo.com/en/)
