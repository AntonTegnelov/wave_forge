# Status

Where Wave Forge stands, area by area, as of 2026-12-19. Where it is heading is in
[roadmap.md](roadmap.md), and how far each user story has got is in
[story-coverage.md](story-coverage.md). Update this page in the pull request that changes what it
says.

Nothing is published. Phase 0 (reviving the project) and Phase 1 (the standalone WFC library) are
done, the MVP's engine integrations work and are verified in real engines, and Phase 2 (packs of
stages) has its runtime and a first slice.

## By area

**Build.** The workspace builds on Rust 1.98.1 (edition 2024) with wgpu 30. No library crate needs
an async runtime. Continuous integration on GitHub Actions runs formatting, clippy with warnings as
errors, every test including the GPU tests on Mesa's lavapipe, the per-crate feature builds, the
Godot checks in a real Godot and the Bevy tests, on every pull request; every push to `develop`
also builds the Godot extension for Windows and macOS and runs the solver's tests there
([environment.md](../guides/environment.md)).

**Solver.** One workgroup solves one region per dispatch with the region resident in workgroup
memory: gather propagation, every local minimum collapsed per round, checkpoint undo and restarts,
all on the device ([solver.md](../architecture/solver.md)). Up to 256 tiles, integer weights, rule
sets wider than one mask word (the city's 81 tiles need three). The CPU reference solver is the
oracle and the yardstick.

**World.** `WorldGenerator` streams chunks around focus points with a parity schedule, a halo on the
first parity, and repairs of 32 seeds side by side that go by class, so the world is the same in any
generation order and on any device ([world.md](../architecture/world.md)). Every chunk of the
reference worlds is placed. `Worker` runs it on a thread.

**Rules.** Tile sets and module sets in RON; module sets derive rotations and adjacency from
connectors, and the city (`examples/city.ron`) is one. A `Prior` carries masks per layer, bans per
world face and per-cell overrides.

**Stages.** `wave_forge::stages` loads a pack of stages (fields and filters, rules, sites and
location tables, towns, assemblies of pieces, scatter chains, region jobs and rivers, curves drawn
into the ground), checks it, and generates any stage around focus points, providers first, through
reads bounded by each stage's reach, the same in any order. Towns are bounded WFC worlds per site
behind the `TownSolver` seam, solved on the GPU, and a Wfc stage solves a plane of tiles a region at
a time through the same seam, as categories other stages read. Edits and saves with persistence per stage keep
what a player changed. `StageWorker` runs it on a thread. The valley test pack
(`examples/valley.world.ron`) generates rolling ground, towns on levelled sites and trees kept apart,
and the ring world (`examples/rings.world.ron`) a bounded island that verifies G7; the zone test
pack (`tests/fixtures/zones.world.ron`) verifies G5 with zones of segments laid out by templates,
joined by passages and by stairs to the level below, and the tiled caves
(`tests/fixtures/tiled_caves.world.ron`) verify G4 with painted Wang tiles, markers and a pixel scene
([reference/packs.md](../reference/packs.md)). The stage runtime runs on the CPU. A chunk's ground
comes as a mesh and a height grid from any height field stage, seamless across chunks.

**Terrain.** Height fields are shaped by warped and ridged noise, by gullies from the Erode stage,
and on finite worlds by droplets of water run a region at a time (Droplets), which the continent
runs over its whole coarse map. Lakes fill hollows by priority flood, and rivers follow the flood's
flow through hollows, flats and, if a pack says so, lakes, carrying on across region borders through
crossings both regions find from the border's heights ([packs.md](../reference/packs.md#rivers)).
Both engines draw lakes and rivers as water surfaces, and sound running water along the rivers,
louder where they flow faster. Their reference ground shaders draw the palette procedurally: borders
broken by noise, rock in strata, gullies down steep ground, a broad colour variation, cavity,
wetness and cover from field stages, and the ground tinted toward the grass where its blades fade
out ([terrain-look.md](../research/terrain-look.md)). A material can be drawn with a texture set
instead, triplanar on steep ground; the Godot addon ships eight CC0 sets, which four of its presets
draw their ground with ([godot.md](../reference/godot.md#ground-and-colliders)).

**Products.** Instance sets in Godot's MultiMesh layout with positional `InstanceId`s, for streamed
worlds and towns; navigation source geometry with a border into the neighbours; `YUpSpace` for
where a cell is in a Y-up engine ([engine-integration.md](../architecture/engine-integration.md#products)).

**Godot.** `WaveForgeWorld` streams the city with multimesh buffers, colliders on a ring near the
player and navigation baked off Godot's thread; `WaveForgeStages` serves a pack's fields, sites,
towns and points, and builds the ground's meshes and, near the player, bodies for the ground and
the towns, which a walker crosses without falling through. Both are checked in headless Godot 4.8 by `verify.sh`
([reference/godot.md](../reference/godot.md)).

**Bevy.** `WaveForgePlugin` generates on Bevy's own device; `WaveForgeStagesPlugin` serves a pack
and its ground as meshes and height grids.
Headless apps with the real `DefaultPlugins` test both ([reference/bevy.md](../reference/bevy.md)).

**Examples.** Two Godot projects in `examples/` run on the extension and its addon as a game
installs them, each with a check `verify.sh` runs: `history` puts a GDScript history into a
continent as tables of facts (N11), and `new_world` generates the maximal continent whole when a
player starts a new world, with the game's history, a progress screen, stopping and resuming, and
then plays it from its folder (M2). The maximal continent itself is `examples/continent` (M1). On
the development machine both hold their 10 minutes, and M1's playback has single frames over its
bar ([#442](https://github.com/AntonTegnelov/wave_forge/issues/442); [measurements.md](../research/measurements.md) E90 to E92).

**Tooling.** The `wave-forge` CLI, PNG and isometric renderers, frames and a video of a chunk's
solve round by round (`wfc-solve-video`), a screen saver that places a city block by block as the
solver does (`examples/screensaver`), glTF model export for the city's modules, an invariant
checker, the streaming, game-session, order-diff and golden-world tests
([testing.md](../guides/testing.md)).

**Release.** Nothing is published. A release candidate is built by hand on Linux, Windows and macOS
(`release-candidate.yml`): the addon assembled with each platform's library and the four library
crates packaged, uploading nothing. The owner's steps from there are the release checklist in
[contributing.md](../guides/contributing.md#release-checklist). Newcomers' walkthroughs have run
with agents ([walkthroughs.md](../research/walkthroughs.md)); the ones with people wait for the
release ([#190](https://github.com/AntonTegnelov/wave_forge/issues/190)).

## Headline numbers

Release builds of the city rule set unless a row says otherwise, on the earlier dev container's
NVIDIA RTX 3070 through Mesa's dozen (Vulkan on Direct3D 12) unless a row names the GTX 1080.
Protocols and history are in [measurements.md](../research/measurements.md).

| What | Result | Test |
|---|---|---|
| A batch of 256 city chunks (8×8×8, halo 1) | 0.18 ms per chunk, against 3.9 ms on one CPU thread | `wfc-gpu/tests/block_solver_bench.rs` |
| Streaming 24×8 chunks in front of a focus walking 1.4 m/s, 0.5 s ticks | median tick 53 to 54 ms, p90 128 to 130 ms, 0 of 192 chunks unplaced | `wfc-devtools/tests/streaming.rs` |
| A 230 s walk and run through an unbounded city, in wall-clock time, on a GTX 1080 with native Vulkan (L67) | 0 frames with a chunk near the player missing; main thread p99 0.005 ms; at most 123 chunks held; 55 chunks walked back to, all identical; 0 violations in 2 511 seam checks | `wfc-devtools/tests/game_session.rs` |
| Five census worlds | 0 of 1 772 chunks given up on, 181 repairs, 4.0 s in the solver | `wfc-devtools/tests/hole_census.rs` |
| Order independence, 4×4-chunk city, seeds 8 and 11 | tile for tile the same all at once and chunk by chunk in either raster order, repairs included | `wfc-devtools/tests/order_diff.rs` |
| The same city on two GPUs | tile for tile the same on the RTX 3070 and on lavapipe | `wfc-devtools/tests/golden_world.rs` |
| Godot, a focus running at 4.2 units/s over a small band rule set, with colliders and navigation | Godot's slowest frame 3.4 ms, the node's own time 0.56 ms per frame at p99 | `wave_forge_godot/godot/verify.gd` |
| Godot, the valley pack's 49 chunks around a town from a cold start | about 16 s, towns included; the node's own time 0.02 ms per frame at p99 | `wave_forge_godot/godot/verify_stages.gd` |

## Known limits

Each is a gap between the code and the design or the stories, with where it is tracked.

- **Godot generates on a device of its own**, not on Godot's `RenderingDevice`. It works and keeps
  Godot's frame loop free; a backend over Godot's device would have to be built to be compared
  ([engine-integration.md](../architecture/engine-integration.md#godot-the-solver-stays-on-its-own-device),
  [#39](https://github.com/AntonTegnelov/wave_forge/issues/39)).
- **Two bars are missed on the development machine.** The slowest frame walking is 11 to 37 ms where P1
  asks for 8 ([#563](https://github.com/AntonTegnelov/wave_forge/issues/563)), and the editor's preview shows a changed height in about 0.45 s
  where P6 asks for 0.2 ([#562](https://github.com/AntonTegnelov/wave_forge/issues/562)).
- **Quitting a played world can hang on a slow disk**, since it reads every queued chunk first
  ([#561](https://github.com/AntonTegnelov/wave_forge/issues/561)).
- **Every number is from an NVIDIA GPU**, the development machine's GTX 1080 or the owner's RTX 3070
  ([measurements.md](../research/measurements.md) E90 to E102, D1 to D28)
  ([#39](https://github.com/AntonTegnelov/wave_forge/issues/39)).
- **Order independence has a limit:** worlds more than one chunk tall
  ([world.md](../architecture/world.md#what-determinism-means-here)). The city needs a repair in
  about one chunk in ten.
- **A region must fit the device's workgroup memory.** At 81 tiles an 8×8×8 chunk fits a halo of 1
  or 2, not 3 (38 288 B against 32 768 B), so a repair's halo stops at 2. A rule set of 135 tiles
  fits an 8×8 chunk with a halo of 1 by reading its rule table from storage, a quarter slower
  ([solver.md](../architecture/solver.md)). Bigger regions would need domains in a storage buffer,
  which nothing needs yet.
- **3D only, six fixed axes.** 2D is a world one cell deep; other topologies wait for a game that
  needs one.
- **No GPU timestamp queries and no `tracing` spans.** Host wall-clock time and the counters a solve
  reports are all the observability there is.
- **Kernel internals have no unit tests.** The kernel is checked through whole-region results, the
  CPU oracle and the golden world; its generated source and workgroup budget are unit tested.
- **Golden records cover tiles and products, not images.** The golden world pins the streamed
  city's tiles, and golden chunk hashes pin stage worlds' products, towns solved on the GPU included
  (`golden_stages.rs`, `golden_chunks.rs`, `colony.rs`); no rendered picture is a golden record.
- **The stage runtime is a first slice.** Fields are one `f32` per column, at a scale per stage,
  and volumes one `f32` per voxel between two levels, whose surface both engines draw and collide
  with, materials included; Carve stages cut tunnels and rooms into them, and a player digs and
  fills them through the edits log. Godot meshes surfaces on a thread of their own and holds P1's
  bars on the owner's desktop (D21) but not its slowest frame on the development machine (E100), and Bevy still meshes on its
  main thread;
  curves from region jobs, networks between sites and tables are drawn into height fields; tables of facts reach stages through a focused row, sites, towns and
  roads
  ([#72](https://github.com/AntonTegnelov/wave_forge/issues/72)); a frozen chunk no request needs
  leaves memory only for a store the game gives ([packs.md](../reference/packs.md#persistence-and-saves));
  stages read the library's value noise in 2D and Godot's FastNoiseLite in 2D, and in 3D in a
  volume ([#71](https://github.com/AntonTegnelov/wave_forge/issues/71)). Each has an issue
  ([story-coverage.md](story-coverage.md)).
- **The ground is one mesh per chunk at the field's resolution**, with levels of detail and skirts
  that Godot and Bevy draw by distance; both draw its materials and grass and sway plants in the
  wind; on Forward+ the grass costs less than its measurement varies (D17, E101).
  Beyond it, a far ground from a coarse height stage meets it without a gap
  ([packs.md](../reference/packs.md#far-ground)). Scattered points stand at their
  column's height, which can differ from the mesh between column centres by up to half a column's
  slope; `ground_height` gives the mesh's own height for what a game places itself.
- **No levels of detail** for the exported module meshes; they wait for authored models
  ([#202](https://github.com/AntonTegnelov/wave_forge/issues/202)).
- **Scenes bound to points are pooled only when they reset themselves**
  ([godot.md](../reference/godot.md#scenes)). The authoring tools are Godot's: presets, the stage
  stack, brushes for the world and for a Painted stage's map, the bake, the kit import and the
  candidate viewer in its editor
  ([godot.md](../reference/godot.md#editor)); Bevy's wait for Bevy's editor
  ([#48](https://github.com/AntonTegnelov/wave_forge/issues/48)). Far proxies, occluders and GI by
  content class are built ([#47](https://github.com/AntonTegnelov/wave_forge/issues/47)); occluders
  pay only from street level (E50, E80). A Bevy example maps region tags to `bevy_seedling`,
  rooms that reverb on a bus of their own included, and place names to Fluent
  ([bevy.md](../reference/bevy.md#sound-and-names)).
- **No sediment transport.** The droplets are the continent's erosion. A prototype stage that
  carries sediment down rivers is parked on the branch `feat/transport`: its look did not beat the
  droplets' at nine times their cost, and no story needs deltas or braided channels yet. If a game
  does, a GPU port of the MIT transport kernel is the path, not the LGPL simulation
  ([#348](https://github.com/AntonTegnelov/wave_forge/issues/348)).
- **Licences for a distributed build.** Everything in both integrations' dependency trees is MIT,
  Apache-2.0, Zlib or Unlicense except godot-rust (0.5.6), which is MPL-2.0: compatible, but a
  distributed extension binary has to say where the MPL-covered source can be obtained, which the
  addon's `LICENSE_godot-rust.txt` does. The addon also carries its CC0 assets' licences
  (`ground_textures/LICENSE_ambientCG.txt`, `nature/LICENSE_Quaternius.txt`). The Bevy sound
  example alone uses `bevy_seedling`, which brings the MPL-2.0 crate `triple_buffer`; the plugin does
  not depend on either.
