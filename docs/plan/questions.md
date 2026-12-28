# Questions for the owner

What the run wants the owner to look at, and the work only the owner can do. The run never waits for
an answer: each question has the default the run took. Write an answer under a question and the next
task applies it. Choices the run made are in [decisions.md](decisions.md).

## Questions

- **Review the decisions.** Every entry in [decisions.md](decisions.md) is a path the run took on
  its own. Default: they stand.
- **The godot-rust notice's wording** (`wave_forge_godot/godot/addons/wave_forge/LICENSE_godot-rust.txt`,
  #459). Default: merged as written, with gdextension-api added; read it before a release.
- **The faults in `bevy_seedling`**: two are bugs, one of them in the audio engine underneath, and
  the rest are limits of the crate ([bevy-seedling.md](../research/bevy-seedling.md)). Default, and
  the owner's answer of 2026-12-27: not reported, no contact with the project, and the example keeps
  its workarounds until he decides otherwise.
- **The crates' public metadata.** `repository`, `documentation` and `keywords` are left out of the
  manifests while the project is unannounced. Default: added before the first release, as the
  release checklist in [contributing.md](../guides/contributing.md#release-checklist) says.

## For the owner

Work that needs a person. Each line names the issue and what to do. Benchmarks are not on it: they
run on the development machine ([measuring.md](../guides/measuring.md)).

- **The continent's town models** (#310, M1, M2): the 255 models from the Design 3D prompts in the
  issue, saved as `examples/continent/kits/<batch>/<piece>.glb`; the binding tool, the render of each
  culture and the playback with towns drawn follow when they arrive.
- **The screen saver on Windows** (`examples/screensaver`): build it, install it as a `.scr` as its
  README says, and see that it runs full screen and ends on a key or the mouse.
- **Walkthroughs by people** (#190): N1's five newcomers, N11's afternoon from a clean checkout,
  near the release. Agents' walkthroughs ran first ([walkthroughs.md](../research/walkthroughs.md)).
- **A release candidate** (release checklist): the workflow "Release candidate" run by hand on
  `develop`, and the addon assembled from the three platforms' libraries, when a release is near.
- **The measurements on the Windows desktop, once before a release** (release checklist): about 90
  minutes unattended ([measuring.md](../guides/measuring.md#on-the-owners-desktop)). Nothing waits for it
  until then; a run at any earlier time counts too if the code has not changed much since.
