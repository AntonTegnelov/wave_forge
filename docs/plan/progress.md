# Progress

Where the continuous run stands. Rewritten at the end of each session, and as the final summary
when the definition of done in [todo.md](todo.md) holds.

## 2026-12-19: the run's summary

The continuous run worked the queue in [todo.md](todo.md) to its end in one day, from #513 to the
final checkpoint, in the owner's Proxmox container: a GTX 1080 on NVIDIA's Vulkan until the
container's restart on 2026-12-19 and llvmpipe after it, Godot 4.8 stable, and the repository's
GitHub token. All day the host's disk was saturated by load from
outside the container (I/O pressure 86 to 99 %), so builds and checks ran slowly. Nothing was
published.

### What was built

- **CI on every platform.** Windows and macOS (universal) builds of the extension on each push to
  `develop` (#461, `platforms.yml`), and the godot-rust licence notice shipped with the addon (#459).
- **G5, a world of zones**, verified. A Wfc stage solves a plane of tiles a region at a time,
  learning a template per segment (#440); Passages stages stack as levels with stairs that meet the
  level below; both engines draw it.
- **G4, a 2D cave world from painted tiles**, verified. A Wang stage lays painted tiles by their
  edges' colours with no solve, marker colours become points, and a Painted stage stamps a pixel
  scene.
- **Painted maps in the editor (#48, N4).** The Map brush paints a Painted stage's categories onto
  the ground, undoable and saved with the scene, and the node's `paint_map` does the same for a game.
- **A video of a solve (#499).** `wfc-solve-video` writes a chunk's solve round by round as pictures
  and, with ffmpeg, as a video.
- **Every preset walked (N1).** `verify_walk.gd` stands a walker in each of the six presets and walks
  it 12 units.
- **P5's measurement.** The small city preset reduced for an integrated GPU, as the desktop script's
  `p5` part.
- **Newcomers' walkthroughs (#190).** Three agents with no context followed the README and the
  history and new-world examples from clean checkouts, and what stopped them is fixed, among it an
  `install.sh` that never copied the `.gdextension`
  ([walkthroughs.md](../research/walkthroughs.md)).
- **Release candidates.** `release-candidate.yml` builds the addon with each platform's library and
  packages the four library crates, uploading nothing. The yanked serde and pin-project-lite are
  gone from the lockfiles, and contributing.md has the owner's release checklist.

### The definition of done

- **The queue** is empty.
- **The stories.** G1 to G8, N3, N4 and N6 to N9 are verified, and P4 is verified by measurement in
  the dev container. N1, N2, N11, P1 to P3, P5, P6, M1 and M2 are in progress, each waiting only on
  the owner's machines, a person or the town models (#310). N5 holds its criterion in Godot, and its
  Bevy half waits on Bevy having an editor, as #48 records. No story has a criterion the run could
  not meet ([story-coverage.md](story-coverage.md)).
- **The suites.** On `develop` at b154622, run in the container on llvmpipe (see below): the root
  workspace's 863 tests, Bevy's 69 and the Godot extension's 19 pass, `verify.sh release` passes,
  and of the opt-in slow suites all 26 of Bevy's pass and 23 of the root workspace's 24, the
  streaming walk failing. Bevy's `shared_device` asked for wgpu's experimental features, which llvmpipe reports and
  wgpu refuses without `unsafe`; it now leaves them out. The streaming walk missed its 500 ms tick
  budget twice (busiest ticks 1 134 and 1 156 ms, median 439 ms): on the GTX 1080 the same walk's
  median is 53 ms with every tick inside the budget (measurements.md L29), so it waits for the GPU
  to come back.
- **The GPU.** The container lost `/dev/nvidia-modeset` when it restarted on 2026-12-19, and the
  owner's Proxmox configuration has it again since 2026-12-20. `mise.toml` also hid the EGL vendors,
  which stops NVIDIA's Vulkan driver loading even with every device node present; it now probes only
  Vulkan, and the runs demand the GTX 1080 (`WGPU_ADAPTER_NAME=1080`), so a lost GPU fails them
  ([environment.md](../guides/environment.md)).
- **Release candidates** are prepared and unpublished: the workflow ran green on Linux, Windows and
  macOS on #532, and `cargo package` passes for `wfc-rules`, `wfc-core`, `wfc-gpu` and `wave_forge`.
- **For the owner.** [questions.md](questions.md) lists the desktop runs, another vendor's GPU, the
  town models, the walkthroughs by people and a release candidate run by hand, and four questions
  with the defaults the run took. Every decision taken on the owner's behalf, with the path not
  taken, is in [decisions.md](decisions.md).
- **The documents** were read against the code: every stage kind has its section in packs.md, every
  Godot method and property is in godot.md, and story-coverage.md gained its missing P2 and P6 rows.
