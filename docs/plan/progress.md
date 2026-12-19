# Progress

Where the continuous run stands. Rewritten at the end of each session, and as the final summary
when the definition of done in [todo.md](todo.md) holds.

## 2026-12-19

The run protocol and its queue are in [todo.md](todo.md). It runs in the owner's Proxmox
container: GTX 1080 on NVIDIA's Vulkan, llvmpipe, Godot 4.8 stable, the repository's GitHub token,
which may push workflows.

Done this session:

- The godot-rust licence notice is merged (#459), and Windows and macOS builds run on every push to
  `develop` (#461, option B; `platforms.yml`).
- G5, a world of zones, is verified. A Wfc stage solves a plane of tiles a region at a time on the
  town solver, a template per segment learnt as the overlapping model learns (#440, option B), and
  both engines draw it. Passages stages stack as levels with stairs that meet the level below.
- G4, a 2D cave world from painted tiles, is verified. A Wang stage lays painted tiles by their
  edges' colours with no solve, marker colours become points through Scatter stages, and a pixel
  scene is stamped by a Painted stage.
- A checkpoint ran every suite (the root workspace, Bevy, and `verify.sh release` in Godot 4.8 on
  the GTX 1080) green, and brought status.md and the roadmap up to date.

Each decision taken on the owner's behalf, with the paths not taken, is in
[decisions.md](decisions.md); what waits on the owner is in [questions.md](questions.md). Next in
the queue: shaders as files (#277). The continent's look (#310) waits on the owner's models, and
its time (#319) and flight (#442) on the owner's desktop runs.
