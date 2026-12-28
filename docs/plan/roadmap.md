# Roadmap

Where Wave Forge is heading, and in what order. The order of tasks is kept in [todo.md](todo.md);
design pages say what and why, and link here for the phases. Phases come from
[vision.md](../product/vision.md), where things stand now is in [status.md](status.md), and a phase
is done when its exit criteria hold, not when its task list is empty.

## Phases

**Phase 0, revive the project: done.** The abandoned code base builds, produces valid output, and
runs on current dependencies ([#3](https://github.com/AntonTegnelov/wave_forge/issues/3),
[#4](https://github.com/AntonTegnelov/wave_forge/issues/4)).

**Phase 1, a standalone 2D and 3D WFC library: done.** Tooling and tests came first
([#6](https://github.com/AntonTegnelov/wave_forge/issues/6)); profiling then chose the block kernel
and the chunked, streamed world ([#7](https://github.com/AntonTegnelov/wave_forge/issues/7)). Its
exit criteria hold: a documented library API, identical output across runs and thread counts, 2D and
3D end-to-end tests, benchmarks behind every placement decision, and streaming with seamless
borders inside a 0.5 s tick.

**MVP, engine integrations and a walkable city: integrations done, the walk moves to its game.** The
success criterion is walking around in a Godot game inside an infinite city generated continuously
at run time, in the spirit of marian42's city. The library side is done: module sets, tile
metadata, every chunk placed, exported models, instance sets, colliders and navigation, in a Godot
extension and a Bevy plugin that are verified in real engines. The walk itself is the first
proof-of-concept game, in its own repository
([#76](https://github.com/AntonTegnelov/wave_forge/issues/76)). What remains here is levels of
detail for module meshes, once authored models exist
([#38](https://github.com/AntonTegnelov/wave_forge/issues/38)).

**Phase 2, generation as a pack of stages: in progress.** A developer can build the kind of world
the games in [user-stories.md](../product/user-stories.md) generate, and a newcomer still reaches a
walkable world of their own in minutes. The design is [stages.md](../architecture/stages.md). Done
so far:

- positional placement ids ([#64](https://github.com/AntonTegnelov/wave_forge/issues/64));
- the stage runtime on the CPU and the order-diff test
  ([#67](https://github.com/AntonTegnelov/wave_forge/issues/67),
  [#65](https://github.com/AntonTegnelov/wave_forge/issues/65));
- repairs as a pure level of the WFC stage, so a city is the same in any order
  ([#66](https://github.com/AntonTegnelov/wave_forge/issues/66));
- a first slice towards G7's island world: height, towns on levelled sites, trees kept apart, and
  a Godot node and a Bevy plugin serving it ([#68](https://github.com/AntonTegnelov/wave_forge/issues/68),
  [#85](https://github.com/AntonTegnelov/wave_forge/pull/85),
  [#86](https://github.com/AntonTegnelov/wave_forge/pull/86));
- G7 itself ([#104](https://github.com/AntonTegnelov/wave_forge/issues/104)): Godot's
  FastNoiseLite in 2D, the same on every platform ([#45](https://github.com/AntonTegnelov/wave_forge/issues/45)), neighbourhood filters, a Scatter modifier chain, blocking across Scatter stages, a
  location table, curves drawn into the ground, lakes, a world bound, an edits log, persistence
  modes, a radius per target stage, dungeons through Assemble and paths between sites, with ground
  meshes and colliders ([#88](https://github.com/AntonTegnelov/wave_forge/issues/88)); the ring
  world meets every criterion of G7 and verifies it;
- tables of facts ([#72](https://github.com/AntonTegnelov/wave_forge/issues/72)): rows a game
  gives or a parent table generates, read by stages as a focused row, sites, towns and roads
  ([#98](https://github.com/AntonTegnelov/wave_forge/issues/98)), with N11's example project
  (`examples/history`); its first town arrives in about 5 to 6 s, most of it compiling the town's
  kernels ([measurements.md](../research/measurements.md) E39, E42). With region jobs
  ([#69](https://github.com/AntonTegnelov/wave_forge/issues/69)) the strategy game is possible;
- zones and 2D worlds ([#440](https://github.com/AntonTegnelov/wave_forge/issues/440)): a Wfc stage
  solving a plane a region at a time with a template per segment, Passages levels with stairs, and
  a Wang stage laying painted tiles; the zone test pack verifies G5 and the tiled caves verify G4.

[story-coverage.md](story-coverage.md) has what each story still lacks.

## Open work

The order of open work is the queue in [todo.md](todo.md), which a continuous run works from the
top. Since 2026-12-19 the owner has delegated the open decisions to that run, which records each
with the path not taken in [decisions.md](decisions.md). In outline: G5's and G4's WFC regions
([#440](https://github.com/AntonTegnelov/wave_forge/issues/440)), the maximal continent's look, time
and playback ([#310](https://github.com/AntonTegnelov/wave_forge/issues/310),
[#319](https://github.com/AntonTegnelov/wave_forge/issues/319),
[#442](https://github.com/AntonTegnelov/wave_forge/issues/442)), the editor's remaining authoring
pieces ([#48](https://github.com/AntonTegnelov/wave_forge/issues/48)), the stories still in
progress, approachability ([#190](https://github.com/AntonTegnelov/wave_forge/issues/190)) and
release candidates that are prepared and never published.

**Waiting on other hardware:** the frame-time measurement of own against shared devices on a GPU
of another vendor than NVIDIA ([#39](https://github.com/AntonTegnelov/wave_forge/issues/39)), which
with the owner's NVIDIA runs ([measurements.md](../research/measurements.md) D1, D12) decides the
device policy in both engines and whether a backend over Godot's `RenderingDevice` is worth
building. `tools/measure.ps1` takes it on such a machine ([measuring.md](../guides/measuring.md)).

**Before a release, once:** the measurements on the owner's Windows desktop, a step of the
[release checklist](../guides/contributing.md#release-checklist). Until then performance is measured
and judged on the development machine, and no work waits for the desktop.

**Before any release:** builds for every desktop platform the Godot Asset Store expects (Windows,
macOS, Linux), packaged by a manual workflow the owner runs. CI builds the extension for Windows and
macOS on each push to `develop` ([environment.md](../guides/environment.md#ci)). The note on where godot-rust's MPL-2.0 source can be obtained is in the addon
(`addons/wave_forge/LICENSE_godot-rust.txt`).

## Games, packs and repositories

Three proof-of-concept games consume Wave Forge, each kept simple at first; any that proves fun can
grow.

| Game | Engine | What it needs from Wave Forge | Repository |
|---|---|---|---|
| Parkour hide-and-seek and tag in an infinite WFC city, in the style of marian42's city | Godot | the streamed city with colliders and navigation | `city-tag`, private |
| Survival and crafting on a generated island with biome rings (G7) | Godot | the stages, with ground meshes and colliders; then G7 | `island-survival`, private |
| Grand strategy inspired by Europa Universalis, on a world and history generated once per new game in the manner of Dwarf Fortress | Bevy | region jobs, levels, the atlas and tables of facts ([#69](https://github.com/AntonTegnelov/wave_forge/issues/69), [#93](https://github.com/AntonTegnelov/wave_forge/issues/93), [#100](https://github.com/AntonTegnelov/wave_forge/issues/100), [#72](https://github.com/AntonTegnelov/wave_forge/issues/72)); the history simulation is the game's, given as facts | `grand-strategy`, private |

**Each game lives in its own private repository.** They are not open source. They depend on Wave
Forge by a pinned commit, and moving the pin is a deliberate change in the game's repository, which
is also the best test of whether the public API is enough.

**This repository keeps** the library, the integrations, their verification projects, tests and
manual experiments in Godot and Bevy, and two kinds of packs:

| Kind | Where | Purpose |
|---|---|---|
| **Game packs** | each game's repository | the game's world, tuned for play; smoke tests for Wave Forge |
| **Test packs** | here | edge cases, stress tests, and one pack per user story exercising its techniques; the evidence for the [verification gate](../product/user-stories.md#the-verification-gate) |
| **Presets** | here | the product's out-of-the-box worlds (N1, N2) |

**Smoke tests run downstream.** Each game's CI builds it against Wave Forge's latest `develop` every
night and on every change of its pin, and runs its packs, so nothing here needs access to a private
repository and no private pack reaches a public log. A failure comes back as an issue here with a
public reproduction ([template](../../.github/ISSUE_TEMPLATE/from-a-game.md)): the game's pack is
reduced to a test pack in this repository, which then stays as a regression test.

**Access.** This repository is public, so the games read it without a token. A game's environment
may open issues here (a token with issue access only), and this repository's environment may read
the games' repositories (read-only). Nothing from a private game (code, assets, design text, pack
contents) is ever copied into this repository, its issues or its commits; a report reproduces the
problem in Wave Forge's own terms.

## Release gate

Nothing is done or published until every story in [user-stories.md](../product/user-stories.md) is
verified by repeated, recorded checks, with the evidence linked from the story. Publishing, and
anything like it, is the owner's alone ([contributing.md](../guides/contributing.md#publishing-is-human-only)).

## Deferred

| Item | Why it waits |
|---|---|
| Other topologies (hex, triangle, irregular) | No consumer needs one; 2D works as a world one cell deep. |
| GPU timestamp queries and `tracing` spans | Worth it when a performance question needs them. |
| A backend over Godot's `RenderingDevice` | The solver's own device meets the frame times measured so far ([engine-integration.md](../architecture/engine-integration.md#godot-the-solver-stays-on-its-own-device)). |
| Global and statistical constraints (`GlobalConstraint`, `TileWeighting`, a path constraint) | Documented as future capabilities in [constraints.md](../architecture/constraints.md); revisited if a game shows disconnected street networks. |
| A SAT (CDCL) solver, sparse voxel DAGs, 64-bit world coordinates with a floating origin | None solves a problem the current games have. Chunk coordinates are 32-bit and products are chunk-local, and `f32` positions stay millimetre-precise within several kilometres of the origin. |
| Spheres, galaxies, `f64` | wgpu has no portable `f64`; the types allow them later ([stages.md](../architecture/stages.md#scope)). |
| Kernel unit tests | The kernel is checked through whole regions, the CPU oracle and golden worlds; unit tests of its internals wait for a bug they would have caught. |
