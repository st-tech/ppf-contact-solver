# Community Credits 🙏

This solver is better because people reported bugs, asked for features, shared scenes and tested fixes. Here we credit them by name, together with the place in the code that changed.

- `#N` is a [GitHub issue](https://github.com/st-tech/ppf-contact-solver/issues) and `DN` is a [discussion](https://github.com/st-tech/ppf-contact-solver/discussions).
- The code carries a matching comment starting with `Credit:`. List them all with `git grep -n "Credit:"`.
- Compiled by Claude Code from the threads as of 2026-12-27, so an entry may be misread or missing. Please open a discussion to correct it.

## 🧮 Solver Correctness and Stability

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="issue-154"></a>[keqingsdog](https://github.com/keqingsdog) | [#154](https://github.com/st-tech/ppf-contact-solver/issues/154) | Sand grains could pass into a rod's contact offset. The missing CCD sweep was added. | [`contact.rs`](../crates/ppf-cts-solver/src/driver/contact.rs)<br>[`ccd_sweep.kernel.cpp`](../crates/ppf-cts-solver/src/kernels/contact/ccd_sweep.kernel.cpp) |
| <a id="issue-170"></a>[keqingsdog](https://github.com/keqingsdog) | [#170](https://github.com/st-tech/ppf-contact-solver/issues/170) | Rigid bodies changed shape in dense contact. The best-fit rotation is now exact. | [`pdrd_polar.hpp`](../crates/ppf-cts-solver/src/kernels/energy/model/pdrd_polar.hpp) |
| <a id="issue-172"></a>[PhysicalTesting](https://github.com/PhysicalTesting) | [#172](https://github.com/st-tech/ppf-contact-solver/issues/172) | An animated rest shape collapsed tetrahedra when a cube rounded into a sphere. A flattening tetrahedron is now held at a minimum thickness. | [`params.py`](../blender_addon/core/encoder/params.py) |
| <a id="issue-78"></a>[EntityinArray](https://github.com/EntityinArray) | [#78](https://github.com/st-tech/ppf-contact-solver/issues/78) | A pinned sewing vertex with no face indexed out of bounds. | [`mesh.rs`](../crates/ppf-cts-solver/src/mesh.rs) |
| <a id="issue-18"></a>[MaxKruse](https://github.com/MaxKruse) | [#18](https://github.com/st-tech/ppf-contact-solver/issues/18) | A flat mesh assigned as a solid panicked. It now reports a clear error. | [`bvh.rs`](../crates/ppf-cts-core/src/kernels/bvh.rs) |
| <a id="issue-113"></a>[trinityss](https://github.com/trinityss) | [#113](https://github.com/st-tech/ppf-contact-solver/issues/113) | Soft bodies stuck to a collider edge. The friction Hessian was re-anchored. | [`friction.kernel.cpp`](../crates/ppf-cts-solver/src/kernels/energy/model/friction.kernel.cpp) |
| <a id="issue-124"></a>[ansorre](https://github.com/ansorre) | [#124](https://github.com/st-tech/ppf-contact-solver/issues/124) | A friction edge case crashed a simple pinned drape. | [`friction.kernel.cpp`](../crates/ppf-cts-solver/src/kernels/energy/model/friction.kernel.cpp) |
| <a id="issue-160"></a>[The-Real-Link](https://github.com/The-Real-Link) | [#160](https://github.com/st-tech/ppf-contact-solver/issues/160) | A pinched dress stopped with no useful message. The failure now names the pin or collider holding it. | [`pinch.rs`](../crates/ppf-cts-solver/src/driver/pinch.rs) |
| <a id="issue-1"></a>[zhenchen-jay](https://github.com/zhenchen-jay) | [#1](https://github.com/st-tech/ppf-contact-solver/issues/1) | Contact collection failed on a Windows driver. The thrust dependency was removed. | [`dispatcher.cu`](../crates/ppf-cts-compute/cuda/utility/dispatcher.cu) |
| <a id="issue-153"></a>[joshdroid123](https://github.com/joshdroid123) | [#153](https://github.com/st-tech/ppf-contact-solver/issues/153) | Scenes with many soft bodies stalled. Contact gaps now follow each object. | [`_scene_.py`](../frontend/_scene_.py) |
| <a id="issue-171"></a>[ebgenius](https://github.com/ebgenius) | [#171](https://github.com/st-tech/ppf-contact-solver/issues/171) | An independent FEM comparison found three elastic models departing from the authored material. They were fixed. | [`stvk.hpp`](../crates/ppf-cts-solver/src/kernels/energy/model/stvk.hpp)<br>[`snhk.hpp`](../crates/ppf-cts-solver/src/kernels/energy/model/snhk.hpp) |

## ⚡️ Performance and Platforms

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="issue-108"></a>[PhysicalTesting](https://github.com/PhysicalTesting) | [#108](https://github.com/st-tech/ppf-contact-solver/issues/108) | Pin setup became very slow on dense characters. | [`_decoder_.py`](../frontend/_decoder_.py) |
| <a id="issue-175"></a>[keqingsdog](https://github.com/keqingsdog) | [#175](https://github.com/st-tech/ppf-contact-solver/issues/175) | Proposed computing contact geometry once and reusing it, with a patch and benchmark scenes. Edge-edge contact on the CPU now caches its geometry in parallel and only deposits in order. Results match up to floating-point rounding. | [`contact.rs`](../crates/ppf-cts-solver/src/driver/contact.rs)<br>[`contact_narrow.kernel.cpp`](../crates/ppf-cts-solver/src/kernels/contact/contact_narrow.kernel.cpp) |
| <a id="discussion-176"></a>[PhysicalTesting](https://github.com/PhysicalTesting) | [D176](https://github.com/st-tech/ppf-contact-solver/discussions/176) | Noticed Transfer walking the animation several times with an animated rest shape. Shape keys are now read in one shared sweep. | [`mesh.py`](../blender_addon/core/encoder/mesh.py) |
| <a id="issue-174"></a>[keqingsdog](https://github.com/keqingsdog) | [#174](https://github.com/st-tech/ppf-contact-solver/issues/174) | A CCD early-out made CPU solves slower, shown with a replay that measured both builds. The early-out is now removed on every backend, with identical results. | [`accd.hpp`](../crates/ppf-cts-solver/src/kernels/contact/accd.hpp) |
| <a id="discussion-86"></a>[Hurleyworks](https://github.com/Hurleyworks) | [D86](https://github.com/st-tech/ppf-contact-solver/discussions/86) | Found large speedups in the CUDA backend, including the synchronization inside PCG, and kept benchmarking. | [`pcg.rs`](../crates/ppf-cts-solver/src/driver/pcg.rs) |
| <a id="issue-92"></a>[subfauna](https://github.com/subfauna) | [#92](https://github.com/st-tech/ppf-contact-solver/issues/92) | The solver failed to launch on an RTX 50-series GPU. | [`Makefile`](../crates/ppf-cts-compute/cuda/Makefile) |
| <a id="issue-141"></a>[Nimrod-Yohan](https://github.com/Nimrod-Yohan) | [#141](https://github.com/st-tech/ppf-contact-solver/issues/141) | Asked for older NVIDIA architectures and tested the builds. CUDA support for the oldest ones was later dropped in favor of the CPU backend. | [`Makefile`](../crates/ppf-cts-compute/cuda/Makefile) |
| <a id="discussion-131"></a>[rafrafek](https://github.com/rafrafek) | [D131](https://github.com/st-tech/ppf-contact-solver/discussions/131) | Asked for AMD GPU support and tried it on real hardware. | [`Makefile`](../crates/ppf-cts-compute/rocm/Makefile) |

## 🔌 Setup, Connection and Server

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="issue-18-2"></a><a id="issue-20"></a><a id="issue-83"></a>[MaxKruse](https://github.com/MaxKruse), [INdIEDeV016](https://github.com/INdIEDeV016), [MaxsonRichards](https://github.com/MaxsonRichards), [goldennboyy888](https://github.com/goldennboyy888) | [#18](https://github.com/st-tech/ppf-contact-solver/issues/18) [#20](https://github.com/st-tech/ppf-contact-solver/issues/20) [#83](https://github.com/st-tech/ppf-contact-solver/issues/83) | Solver paths containing spaces broke the add-on. | [`utils.py`](../blender_addon/core/utils.py) |
| <a id="discussion-122"></a><a id="issue-123"></a>[ansorre](https://github.com/ansorre) | [D122](https://github.com/st-tech/ppf-contact-solver/discussions/122) [#123](https://github.com/st-tech/ppf-contact-solver/issues/123) | Asked how to choose a GPU. The add-on now has a selector. | [`gpu_devices.py`](../blender_addon/core/gpu_devices.py) |
| <a id="issue-10"></a>[Revln9](https://github.com/Revln9) | [#10](https://github.com/st-tech/ppf-contact-solver/issues/10) | Diagnosed a Windows connect failure and pointed to Blender's bundled wheels. | [`server_kill.py`](../blender_addon/core/server_kill.py)<br>[`blender_manifest.toml`](../blender_addon/blender_manifest.toml) |
| <a id="issue-85"></a>[Duju606](https://github.com/Duju606) | [#85](https://github.com/st-tech/ppf-contact-solver/issues/85) | Long Windows paths broke Transfer. The add-on now warns first. | [`utils.py`](../blender_addon/core/utils.py) |
| <a id="issue-66"></a>[paulthien97-ai](https://github.com/paulthien97-ai) | [#66](https://github.com/st-tech/ppf-contact-solver/issues/66) | A missing Python module stopped Transfer. A one-click install was added. | [`install_ops.py`](../blender_addon/ui/install_ops.py) |
| <a id="discussion-105"></a>[mieshixiao](https://github.com/mieshixiao) | [D105](https://github.com/st-tech/ppf-contact-solver/discussions/105) | The Windows build worker exited with code 1. Native dependencies are now pinned. | [`warmup.bat`](../build-win-native/warmup.bat) |
| <a id="issue-106"></a>[tosroka](https://github.com/tosroka) | [#106](https://github.com/st-tech/ppf-contact-solver/issues/106) | Proposed Docker default values that work out of the box. | [`state.py`](../blender_addon/ui/state.py) |

## 🧹 Mesh Checks and Repair

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="issue-72"></a>[recappingdude-code](https://github.com/recappingdude-code) | [#72](https://github.com/st-tech/ppf-contact-solver/issues/72) | A vertex midway along a seam stopped the run silently. It is now reported. | [`mesh.py`](../blender_addon/core/encoder/mesh.py) |
| <a id="issue-144"></a>[recappingdude-code](https://github.com/recappingdude-code) | [#144](https://github.com/st-tech/ppf-contact-solver/issues/144) | Sliver triangles produced a PCG breakdown. They are rejected early and can be repaired. | [`utils.py`](../blender_addon/core/utils.py) |
| <a id="issue-64"></a>[SuvrangshuBarua](https://github.com/SuvrangshuBarua) | [#64](https://github.com/st-tech/ppf-contact-solver/issues/64) | Duplicate faces caused a bare panic. Transfer now explains them. | [`mesh.py`](../blender_addon/core/encoder/mesh.py) |
| <a id="issue-93"></a><a id="issue-157"></a>[The-Real-Link](https://github.com/The-Real-Link), [SuvrangshuBarua](https://github.com/SuvrangshuBarua) | [#93](https://github.com/st-tech/ppf-contact-solver/issues/93) [#157](https://github.com/st-tech/ppf-contact-solver/issues/157) | Asked for a way to fix intersecting cloth. Resolve All Intersections does it. | [`shell_untangle.py`](../blender_addon/core/shell_untangle.py) |
| <a id="issue-157-2"></a>[RathalosArt](https://github.com/RathalosArt) | [#157](https://github.com/st-tech/ppf-contact-solver/issues/157) | Asked to push apart intersecting chain links, then reported where it failed. | [`intersection_correction.py`](../blender_addon/core/intersection_correction.py) |
| <a id="issue-156"></a>[RathalosArt](https://github.com/RathalosArt) | [#156](https://github.com/st-tech/ppf-contact-solver/issues/156) | An inside-out mesh was refused as a rigid body. | [`_pdrd_mass_.py`](../frontend/_pdrd_mass_.py) |
| <a id="issue-138"></a>[kivig2](https://github.com/kivig2) | [#138](https://github.com/st-tech/ppf-contact-solver/issues/138) | Asked to let some intersections pass. The Allow Intersections options came from this. | [`object_group.py`](../blender_addon/ui/object_group.py)<br>[`intersect_policy.hpp`](../crates/ppf-cts-solver/src/kernels/contact/intersect_policy.hpp) |
| <a id="issue-46"></a>[VerMaxArts](https://github.com/VerMaxArts) | [#46](https://github.com/st-tech/ppf-contact-solver/issues/46) | Asked to highlight self-intersections in the viewport. | [`overlay.py`](../blender_addon/ui/dynamics/overlay.py) |
| <a id="issue-159"></a>[olliebarbs](https://github.com/olliebarbs) | [#159](https://github.com/st-tech/ppf-contact-solver/issues/159) | Diagnosed a Windows file race in the untangler. | [`shell_untangle.py`](../blender_addon/core/shell_untangle.py) |
| <a id="discussion-68"></a><a id="issue-69"></a>[heyitsmeniraj](https://github.com/heyitsmeniraj) | [D68](https://github.com/st-tech/ppf-contact-solver/discussions/68) [#69](https://github.com/st-tech/ppf-contact-solver/issues/69) | Isolated vertices froze a drape on the first frame. They are detected and can be removed. | [`mesh.py`](../blender_addon/core/encoder/mesh.py)<br>[`geometry_cleanup_ops.py`](../blender_addon/ui/geometry_cleanup_ops.py) |

## 📌 Pins, Animation and Playback

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="discussion-77"></a><a id="issue-80"></a>[kivig2](https://github.com/kivig2) | [D77](https://github.com/st-tech/ppf-contact-solver/discussions/77) [#80](https://github.com/st-tech/ppf-contact-solver/issues/80) | Asked for a simulation start frame. | [`__init__.py`](../blender_addon/core/encoder/__init__.py) |
| <a id="issue-100"></a>[kivig2](https://github.com/kivig2) | [#100](https://github.com/st-tech/ppf-contact-solver/issues/100) | Fetched motion jittered against the timeline. Frames are now written at their exact times. | [`backend.rs`](../crates/ppf-cts-solver/src/backend.rs) |
| <a id="issue-143"></a>[kivig2](https://github.com/kivig2) | [#143](https://github.com/st-tech/ppf-contact-solver/issues/143) | A leftover cache modifier greyed out Run with no explanation. | [`pc2.py`](../blender_addon/core/pc2.py) |
| <a id="issue-42"></a>[recappingdude-code](https://github.com/recappingdude-code) | [#42](https://github.com/st-tech/ppf-contact-solver/issues/42) | Pin vertices could not be removed. | [`pin_ops.py`](../blender_addon/ui/dynamics/pin_ops.py) |
| <a id="issue-79"></a>[recappingdude-code](https://github.com/recappingdude-code) | [#79](https://github.com/st-tech/ppf-contact-solver/issues/79) | Asked not to capture deformations one by one. | [`solver.py`](../blender_addon/ui/solver.py) |
| <a id="discussion-15"></a><a id="discussion-37"></a><a id="issue-67"></a>[EricW-cg](https://github.com/EricW-cg), [RathalosArt](https://github.com/RathalosArt) | [D15](https://github.com/st-tech/ppf-contact-solver/discussions/15) [D37](https://github.com/st-tech/ppf-contact-solver/discussions/37) [#67](https://github.com/st-tech/ppf-contact-solver/issues/67) | Asked for Capture Deformation on solid pins. | [`pin_capture_ops.py`](../blender_addon/ui/dynamics/pin_capture_ops.py) |
| <a id="issue-73"></a>[enuninstante4-prog](https://github.com/enuninstante4-prog), [RathalosArt](https://github.com/RathalosArt), [PhysicalTesting](https://github.com/PhysicalTesting) | [#73](https://github.com/st-tech/ppf-contact-solver/issues/73) | Solid pins were left behind on Windows only. | [`protocol_version.toml`](../blender_addon/protocol_version.toml) |
| <a id="issue-133"></a>[PhysicalTesting](https://github.com/PhysicalTesting) | [#133](https://github.com/st-tech/ppf-contact-solver/issues/133) | Deleting a group broke statistics for the next run. | [`statistics_cache.py`](../blender_addon/core/statistics_cache.py) |
| <a id="issue-140"></a>[EntityinArray](https://github.com/EntityinArray) | [#140](https://github.com/st-tech/ppf-contact-solver/issues/140) | Armature deformation was applied twice. | [`pc2.py`](../blender_addon/core/pc2.py) |
| <a id="issue-167"></a>[EntityinArray](https://github.com/EntityinArray) | [#167](https://github.com/st-tech/ppf-contact-solver/issues/167) | Fetched results ignored a moved parent. | [`client.py`](../blender_addon/core/client.py) |
| <a id="issue-55"></a>[ilisho](https://github.com/ilisho) | [#55](https://github.com/st-tech/ppf-contact-solver/issues/55) | Asked for armature-driven soft bodies that stay soft. | [`state_types.py`](../blender_addon/ui/state_types.py) |
| <a id="issue-177"></a>[Aaron-Fine](https://github.com/Aaron-Fine) | [#177](https://github.com/st-tech/ppf-contact-solver/issues/177) | A material map that changes over time was silently ignored in Python unless the scene had its own key times. The two sets of times are now joined. | [`_scene_.py`](../frontend/_scene_.py) |
| <a id="discussion-148"></a><a id="issue-149"></a>[11334464](https://github.com/11334464) | [D148](https://github.com/st-tech/ppf-contact-solver/discussions/148) [#149](https://github.com/st-tech/ppf-contact-solver/issues/149) | Flip Direction had no effect on solid spin pins. | [`_decoder_.py`](../frontend/_decoder_.py) |
| <a id="discussion-15-2"></a>[poomnatt](https://github.com/poomnatt), [carlosedubarreto](https://github.com/carlosedubarreto) | [D15](https://github.com/st-tech/ppf-contact-solver/discussions/15) | Asked for animated character colliders and supplied a test animation. | [`static_deform_ops.py`](../blender_addon/ui/dynamics/static_deform_ops.py) |
| <a id="issue-35"></a>[ZZtj12](https://github.com/ZZtj12) | [#35](https://github.com/st-tech/ppf-contact-solver/issues/35) | Asked for bone-driven pins. | [`pin_capture_ops.py`](../blender_addon/ui/dynamics/pin_capture_ops.py) |
| <a id="issue-49"></a>[c8ff](https://github.com/c8ff) | [#49](https://github.com/st-tech/ppf-contact-solver/issues/49) | The starting pose ignored the Armature modifier. | [`mesh.py`](../blender_addon/core/encoder/mesh.py) |
| <a id="issue-127"></a>[ysk424](https://github.com/ysk424) | [#127](https://github.com/st-tech/ppf-contact-solver/issues/127) | A short timeline truncated the result. | [`animation.py`](../blender_addon/core/animation.py) |

## ✨ Features That Started as Requests

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="issue-45"></a>[recappingdude-code](https://github.com/recappingdude-code), [Geetaur](https://github.com/Geetaur) | [#45](https://github.com/st-tech/ppf-contact-solver/issues/45) | Pleats, through a rest angle taken from reference geometry. | [`utils.py`](../blender_addon/core/utils.py) |
| <a id="issue-57"></a><a id="issue-70"></a>[ilisho](https://github.com/ilisho), [Geetaur](https://github.com/Geetaur) | [#57](https://github.com/st-tech/ppf-contact-solver/issues/57) [#70](https://github.com/st-tech/ppf-contact-solver/issues/70) | Snapping that keeps positions and works for solids and static objects. | [`snap_ops.py`](../blender_addon/mesh_ops/snap_ops.py) |
| <a id="issue-59"></a>[Geetaur](https://github.com/Geetaur) | [#59](https://github.com/st-tech/ppf-contact-solver/issues/59) | Resume from a saved checkpoint. | [`solver.py`](../blender_addon/ui/solver.py) |
| <a id="discussion-53"></a><a id="issue-60"></a>[Geetaur](https://github.com/Geetaur) | [D53](https://github.com/st-tech/ppf-contact-solver/discussions/53) [#60](https://github.com/st-tech/ppf-contact-solver/issues/60) | Young's modulus in true pascals, as an option. | [`object_group.py`](../blender_addon/ui/object_group.py) |
| <a id="discussion-61"></a><a id="issue-63"></a>[Geetaur](https://github.com/Geetaur) | [D61](https://github.com/st-tech/ppf-contact-solver/discussions/61) [#63](https://github.com/st-tech/ppf-contact-solver/issues/63) | Material damping. | [`object_group.py`](../blender_addon/ui/object_group.py) |
| <a id="issue-47"></a><a id="issue-48"></a><a id="issue-54"></a><a id="issue-120"></a><a id="issue-142"></a>[VerMaxArts](https://github.com/VerMaxArts), [Geetaur](https://github.com/Geetaur), [ilisho](https://github.com/ilisho), [polyworks-art](https://github.com/polyworks-art), [recappingdude-code](https://github.com/recappingdude-code) | [#47](https://github.com/st-tech/ppf-contact-solver/issues/47) [#48](https://github.com/st-tech/ppf-contact-solver/issues/48) [#54](https://github.com/st-tech/ppf-contact-solver/issues/54) [#120](https://github.com/st-tech/ppf-contact-solver/issues/120) [#142](https://github.com/st-tech/ppf-contact-solver/issues/142) | Painted and animated material parameters, including pressure. | [`material_maps.py`](../blender_addon/core/encoder/material_maps.py) |
| <a id="issue-74"></a><a id="issue-139"></a>[SuvrangshuBarua](https://github.com/SuvrangshuBarua) | [#74](https://github.com/st-tech/ppf-contact-solver/issues/74) [#139](https://github.com/st-tech/ppf-contact-solver/issues/139) | Translation and rotation locks. | [`state_types.py`](../blender_addon/ui/state_types.py) |
| <a id="issue-75"></a>[SuvrangshuBarua](https://github.com/SuvrangshuBarua) | [#75](https://github.com/st-tech/ppf-contact-solver/issues/75) | Per-frame object statistics. | [`statistics.py`](../blender_addon/ui/dynamics/statistics.py) |
| <a id="issue-76"></a>[SuvrangshuBarua](https://github.com/SuvrangshuBarua) | [#76](https://github.com/st-tech/ppf-contact-solver/issues/76) | Velocity override for static and rigid objects. | [`params.py`](../blender_addon/core/encoder/params.py) |
| <a id="issue-56"></a>[ilisho](https://github.com/ilisho) | [#56](https://github.com/st-tech/ppf-contact-solver/issues/56) | Native rigid bodies. | [`pdrd.rs`](../crates/ppf-cts-solver/src/driver/pdrd.rs) |
| <a id="issue-178"></a>[Aaron-Fine](https://github.com/Aaron-Fine) | [#178](https://github.com/st-tech/ppf-contact-solver/issues/178) | Repeatable runs: the same scene gives the same result every time on a CUDA GPU. | [`repeatable.cuh`](../crates/ppf-cts-compute/cuda/repeatable.cuh) |
| <a id="issue-179"></a><a id="issue-180"></a>[Aaron-Fine](https://github.com/Aaron-Fine) | [#179](https://github.com/st-tech/ppf-contact-solver/issues/179) [#180](https://github.com/st-tech/ppf-contact-solver/issues/180) | Bending that recovers towards its original shape, and a speed limit so that cloth takes a set only where it is nearly at rest. | [`plasticity.kernel.cpp`](../crates/ppf-cts-solver/src/kernels/plasticity/plasticity.kernel.cpp) |
| <a id="issue-151"></a><a id="issue-155"></a>[polyworks-art](https://github.com/polyworks-art) | [#151](https://github.com/st-tech/ppf-contact-solver/issues/151) [#155](https://github.com/st-tech/ppf-contact-solver/issues/155) | Scripted force fields and one-way fluid coupling. | [`force_field.py`](../blender_addon/core/force_field.py) |
| <a id="discussion-112"></a><a id="issue-114"></a>[trinityss](https://github.com/trinityss), [kivig2](https://github.com/kivig2) | [D112](https://github.com/st-tech/ppf-contact-solver/discussions/112) [#114](https://github.com/st-tech/ppf-contact-solver/issues/114) | Blender force fields. | [`force_field.py`](../blender_addon/core/force_field.py) |
| <a id="issue-146"></a>[RathalosArt](https://github.com/RathalosArt) | [#146](https://github.com/st-tech/ppf-contact-solver/issues/146) | Hair Curves simulation with weighted pins. | [`hair_curves.py`](../blender_addon/core/hair_curves.py) |
| <a id="discussion-168"></a><a id="issue-169"></a>[PhysicalTesting](https://github.com/PhysicalTesting), [Fancy2424](https://github.com/Fancy2424) | [D168](https://github.com/st-tech/ppf-contact-solver/discussions/168) [#169](https://github.com/st-tech/ppf-contact-solver/issues/169) | Animated rest shapes and a taut skin for soft solids. Fancy2424 asked for a strain limit on the skin, for a solid with a very low Young's modulus. | [`params.py`](../blender_addon/core/encoder/params.py) |
| <a id="issue-158"></a>[olliebarbs](https://github.com/olliebarbs) | [#158](https://github.com/st-tech/ppf-contact-solver/issues/158) | Rest angles from shape keys. | [`mesh.py`](../blender_addon/core/encoder/mesh.py) |
| <a id="issue-161"></a>[11334464](https://github.com/11334464) | [#161](https://github.com/st-tech/ppf-contact-solver/issues/161) | Restitution for rigid bodies. | [`object_group.py`](../blender_addon/ui/object_group.py) |
| <a id="issue-71"></a><a id="discussion-87"></a>[logan683](https://github.com/logan683), [KFIflex](https://github.com/KFIflex) | [#71](https://github.com/st-tech/ppf-contact-solver/issues/71) [D87](https://github.com/st-tech/ppf-contact-solver/discussions/87) | Material presets. | [`object_group.py`](../blender_addon/ui/object_group.py)<br>[`material_presets.py`](../blender_addon/core/material_presets.py) |
| <a id="issue-129"></a>[a-gostynski](https://github.com/a-gostynski) | [#129](https://github.com/st-tech/ppf-contact-solver/issues/129) | Spring-held static colliders, from a reported crash. | [`object_group.py`](../blender_addon/ui/object_group.py) |
| <a id="issue-162"></a>[OOPotato](https://github.com/OOPotato) | [#162](https://github.com/st-tech/ppf-contact-solver/issues/162) | Keyframeable shrink. | [`_scene_.py`](../frontend/_scene_.py) |

## 🌏 Interface and Language

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="issue-145"></a>[kivig2](https://github.com/kivig2) | [#145](https://github.com/st-tech/ppf-contact-solver/issues/145) | Blender's auto-save stopped while the add-on was enabled. | [`frame_pump.py`](../blender_addon/core/frame_pump.py) |
| <a id="discussion-94"></a><a id="issue-97"></a><a id="issue-137"></a>[narznarznarz](https://github.com/narznarznarz) | [D94](https://github.com/st-tech/ppf-contact-solver/discussions/94) [#97](https://github.com/st-tech/ppf-contact-solver/issues/97) [#137](https://github.com/st-tech/ppf-contact-solver/issues/137) | Asked for Korean and a language setting, and polished the Korean catalog. | [`__init__.py`](../blender_addon/i18n/__init__.py) |
| <a id="issue-107"></a>[utagestudio](https://github.com/utagestudio) | [#107](https://github.com/st-tech/ppf-contact-solver/issues/107) | Japanese vertex group names garbled a dropdown. | [`enum_props.py`](../blender_addon/models/enum_props.py) |
| <a id="issue-115"></a>[AngryDraconequus](https://github.com/AngryDraconequus) | [#115](https://github.com/st-tech/ppf-contact-solver/issues/115) | Viewport object colors were forced back to white. | [`overlay.py`](../blender_addon/ui/dynamics/overlay.py) |

## 📚 Published Comparisons

<a id="issue-117"></a>Zheng, Luo and Li, [Robust and Efficient Penetration-Free Elastodynamics without Barriers](https://dl.acm.org/doi/10.1145/3811035) (SIGGRAPH 2026), reported that this solver crashed on their scenes. Reproducing them led to fixes and speedups ([#117](https://github.com/st-tech/ppf-contact-solver/issues/117)), including the distance and CCD routines in [`distance.hpp`](../crates/ppf-cts-solver/src/kernels/contact/distance.hpp).

## 🔍 Closed Reports Whose Concern Was Later Addressed

These were closed without review. The code has since changed in the places they pointed at.

| By | Thread | Change | Code |
|---|---|---|---|
| <a id="issue-27"></a>[xiaolai](https://github.com/xiaolai) | [#27](https://github.com/st-tech/ppf-contact-solver/issues/27) | Conditioning of a 2x2 solve in the distance routines. | [`distance.hpp`](../crates/ppf-cts-solver/src/kernels/contact/distance.hpp) |
| <a id="issue-28"></a>[xiaolai](https://github.com/xiaolai) | [#28](https://github.com/st-tech/ppf-contact-solver/issues/28) | An upload size was reserved up front before any byte arrived. | [`protocol.rs`](../crates/ppf-cts-server/src/protocol.rs) |

## 🤝 Other Help

- <a id="issue-44"></a>[recappingdude-code](https://github.com/recappingdude-code) ([#44](https://github.com/st-tech/ppf-contact-solver/issues/44)): Reported slow long renders, which led to a [documented workaround](https://github.com/st-tech/ppf-contact-solver/discussions/51).
- <a id="discussion-132"></a>[PhysicalTesting](https://github.com/PhysicalTesting) ([D132](https://github.com/st-tech/ppf-contact-solver/discussions/132)): Wrote up what the fTetWild epsilon parameter does.
- <a id="issue-50"></a>[EntityinArray](https://github.com/EntityinArray) ([#50](https://github.com/st-tech/ppf-contact-solver/issues/50)): Reported a body freezing midair, which led to a [documented workaround](https://github.com/st-tech/ppf-contact-solver/discussions/52).
- <a id="discussion-98"></a>[Hurleyworks](https://github.com/Hurleyworks) ([D98](https://github.com/st-tech/ppf-contact-solver/discussions/98)): Showed sand trickling endlessly on a slope, filed as an issue.
- <a id="issue-2"></a>[brianbooth](https://github.com/brianbooth) ([#2](https://github.com/st-tech/ppf-contact-solver/issues/2)): Reported a broken link to the supplementary scripts.
- <a id="issue-7"></a>[eddiejohnston](https://github.com/eddiejohnston) ([#7](https://github.com/st-tech/ppf-contact-solver/issues/7)): Questioned unclear wording about the tetrahedralization tools, which was rewritten.
- <a id="issue-110"></a>[amourakyn](https://github.com/amourakyn), [crifce](https://github.com/crifce) ([#110](https://github.com/st-tech/ppf-contact-solver/issues/110)): Supplied character scenes that exposed a visualization bug and the limits of animated colliders.
- <a id="issue-128"></a>[a277-ui](https://github.com/a277-ui) ([#128](https://github.com/st-tech/ppf-contact-solver/issues/128)): Sent detailed Windows logs until a later release worked.
- <a id="issue-9"></a>[blendertree9](https://github.com/blendertree9) ([#9](https://github.com/st-tech/ppf-contact-solver/issues/9)): Documented where an old GPU stops working.
- <a id="issue-39"></a>[cgmatter](https://github.com/cgmatter) ([#39](https://github.com/st-tech/ppf-contact-solver/issues/39)): Showed that pins following modifiers needed to be explained better.
- <a id="discussion-119"></a><a id="discussion-121"></a>[TheWanderer45](https://github.com/TheWanderer45) ([D119](https://github.com/st-tech/ppf-contact-solver/discussions/119) [D121](https://github.com/st-tech/ppf-contact-solver/discussions/121)): Asked how to use a rented GPU from Blender.
- <a id="issue-173"></a>[thomasboni](https://github.com/thomasboni) ([#173](https://github.com/st-tech/ppf-contact-solver/issues/173)): Proposed locking the GitHub workflow actions to exact commits, and sent a reference implementation. Earlier, security patch support was reported by email.
