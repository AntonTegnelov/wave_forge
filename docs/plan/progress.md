# Progress

Where the continuous run stands. Rewritten at the end of each session, and as the final summary
when the definition of done in [todo.md](todo.md) holds.

## 2027-01-01: the misses of the benchmarks

Nothing was published. Since 2026-12-28:

- **Frames without spikes (#563, #442).** The Godot node splits and spreads its work, and a solver
  batch is split so Godot draws between its parts. The playback's slowest frame is 8 to 10 ms (E106).
  Walking, the slowest is 11 to 17 ms on a busy host, the same as standing still (E105).
- **The editor's preview (#562).** A changed height shows in 163 to 196 ms (E107).
- **Direct3D 12 compiles with DXC (#566).** The first solve starts in about 1 to 2 s on a machine
  without a GPU, where it took 83 to 133 (E103). A real GPU on Direct3D 12 is not measured.
- **The far ground's gap pixel (#567).** It was a crack between two groups of far ground, and a skirt
  covers it (E108).
- **Quitting a played world (#561)** no longer hangs on a slow disk.

## 2026-12-28: benchmarks on the development machine

The owner's desktop is no longer asked for. `mise run measure` takes every measurement on the
development machine, which is now the reference the stories are judged on
([decisions.md](decisions.md), [measuring.md](../guides/measuring.md)), and its first three passes are
in [measurements.md](../research/measurements.md) (E90 to E102):

- **Held:** M1's and M2's 10 minutes (#319), and P3's 5 seconds with kernels cached.
- **Missed:** P1's slowest frame (#563), P6's preview (#562) and M1's slowest frame in playback (#442).
- **Near its bar:** P2's flight, at most about one frame in a hundred under 60 a second.
- **Found on the way:** P2's measurement had not worked since the hills' trees reach farther, now
  fixed, and quitting a played world can hang on a slow disk (#561).

## 2026-12-23: the far view, worn mountains, and the suites on the GPU

The queue is empty again, and nothing was published. Since 2026-12-19:

- **Worn mountains (#534).** Ranges with branching valleys, ice that rounds them, rock of varying
  softness, and a mountains preset.
- **A view to the horizon (#535).** The far ground comes in levels of falling resolution, out to
  50 km and beyond, and the ground and the sea curve away with the planet, in both engines.
- **Forests to the horizon (#536).** Trees reach far in few draws, their meshes have levels of detail,
  and a canopy on the far ground goes on where they end.
- **Faster samples (#514, #545).** A Field skips the terms of a wide Max that cannot win, and a
  sample keeps what its neighbourhoods read.
- **Rooms that reverb in Bevy (#195).** The sound example plays through `bevy_seedling`. Its tests
  check the mix; nobody has listened to it on speakers.
- **The playback on the GTX 1080 (#442).** No frame over 16.7 ms in two runs (E87).
- **The suites, on the GTX 1080.** The root workspace's 896 tests, the Godot extension's 19, Bevy's
  102 with the ones that need a device, and `verify.sh release` pass. So do the streaming walk
  (median tick 51 ms, busiest 175 ms, budget 500 ms), the game session and the solver's benchmarks.
  The hole census and the continent's measurements were not run again. Three faults showed only on
  this GPU, and all were in how the checks run: the game session left its worker's device running at
  exit, `verify_follow` imported tiles while their neighbours were still generating, and Bevy's
  rendering tests need one thread ([environment.md](../guides/environment.md)).

What waits on the owner is in [questions.md](questions.md).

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
- **P5's measurement.** The small city preset reduced for an integrated GPU, as the measuring script's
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
