# Questions for the owner

What the run wants the owner to look at, and the work only the owner can do. The run never waits for
an answer: each question has the default the run took. Write an answer under a question and the next
task applies it. Choices the run made are in [decisions.md](decisions.md).

## Questions

- **Review the decisions.** Every entry in [decisions.md](decisions.md) is a path the run took on
  its own. Default: they stand.
- **The godot-rust notice's wording** (`wave_forge_godot/godot/addons/wave_forge/LICENSE_godot-rust.txt`,
  #459). Default: merged as written, with gdextension-api added; read it before a release.
- **A screen saver repository** (#498): a new repository with a screen saver that places a city
  block by block. Creating a repository is the owner's (through voice Claude), not the run's.
  Default: left open; `wfc-solve-video`'s frames (`wfc_devtools::solve_frames`) are what it would
  build on.
- **The faults in `bevy_seedling`**: two are bugs, one of them in the audio engine underneath, and
  the rest are limits of the crate ([bevy-seedling.md](../research/bevy-seedling.md)). Default, and
  the owner's answer of 2026-12-27: not reported, no contact with the project, and the example keeps
  its workarounds until he has read the page.
- **The crates' public metadata.** `repository`, `documentation` and `keywords` are left out of the
  manifests while the project is unannounced. Default: added before the first release, as the
  release checklist in [contributing.md](../guides/contributing.md#release-checklist) says.

## For the owner

Work that needs the owner's machines or a person. Each line names the issue and what to run.

- **The continent's town models** (#310, M1, M2): the 255 models from the Design 3D prompts in the
  issue, saved as `examples/continent/kits/<batch>/<piece>.glb`; the binding tool, the render of each
  culture and the playback with towns drawn follow when they arrive.
- **The shader baker's export** (#277): the desktop script's `baker` part (`-Only baker`); the
  shaders ship as files and the export flow runs end to end in the container.
- **Another vendor's GPU** (#39): the desktop script's device measurement on an AMD or Intel GPU
  ([desktop-measurements.md](../guides/desktop-measurements.md)).
- **The maximal continent on the reference desktop** (#319, M1, M2): the whole-world time against
  10 minutes (`-Only m1,m2`). In the container the whole continent runs in 222 s and the node's
  bake in 158 s (L60, L61), against 708 to 723 s on the desktop before the work on all cores.
- **Flying over the playback** (#442, M1): the desktop script's playback part (`-Only m1`), whose
  node times say whether the slowest frames are the node's. On the container's GTX 1080
  every frame is under the bar, the slowest flying 14.5 ms (E87), so the run may simply confirm it;
  Direct3D 12, the worse of the two, can only be measured on the desktop.
- **An integrated GPU** (P5): the desktop script's `p5` part on a machine with an integrated GPU,
  `-Only p5 -IntegratedGpu <index>`, the index Godot lists it under with `--verbose`.
- **Bevy on Direct3D 12** (#318): a frame-time run on the reference desktop.
- **The time into a new world** (P3): the walkthrough from pressing play in the editor, timed on the
  reference desktop.
- **The view distance** (P2): the frame rate flying over the hills preset with its far ground out
  to 2 km, `measure_view.gd` in the desktop script's `preset` part (`-Only preset`). On the
  container's GTX 1080 every frame of it is above 60 a second (E84).
- **The editor preview** (#224, N2, P6): the preview measured against P6's bar on a desktop, in the
  same `preset` part.
- **Walkthroughs by people** (#190): N1's five newcomers, N11's afternoon from a clean checkout,
  near the release. Agents' walkthroughs ran first ([walkthroughs.md](../research/walkthroughs.md)).
- **A release candidate** (release checklist): the workflow "Release candidate" run by hand on
  `develop`, and the addon assembled from the three platforms' libraries, when a release is near.
