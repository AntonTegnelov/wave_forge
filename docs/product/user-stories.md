# User stories

What people want to do with Wave Forge, written so a check can decide whether they can. The stories
guide the design ([stages.md](../architecture/stages.md)), which guides the architecture, which
guides the implementation: a design choice names the stories it serves, and a story that no design
serves is a gap.

There are four groups. **G** stories replicate the world generation of a well-known game, **N**
stories are newcomers and beginners who want something simple but their own, or something impressive
without effort, **P** stories need performance, and **M** stories combine nearly every technique at
a scale no game would generate while the player plays.

## The verification gate

**Extensive verification of every story is a mandatory gate.** Wave Forge is not done, and nothing
of it is published, until every story below is shown to be possible by repeated, recorded
verification:

- an automated check wherever the story allows one (a Godot `verify.gd` check, the order-diff test,
  a benchmark with a bar), run in CI where the hardware allows and on the reference machine where
  it does not;
- a written walkthrough with evidence wherever the story needs a person (screenshots, a recording,
  numbers with the build, driver and hardware they were measured on), repeated after changes that
  touch the story.

Checks of how approachable a story is (a README followed from a clean checkout, a world made in
minutes) run together near the release, once the features they exercise stop changing, mostly by AI
agents that follow the documentation as a newcomer would
([#190](https://github.com/AntonTegnelov/wave_forge/issues/190)). Until then every change is written
for that newcomer: names, errors, defaults, examples and READMEs.

The **reference machine** is the development machine, a GeForce GTX 1080 on NVIDIA's own Vulkan
driver ([environment.md](../guides/environment.md#the-development-machines-gpu)), measured as
[measuring.md](../guides/measuring.md) says. The owner's faster Windows desktop (RTX 3070) is measured
once before a release, to catch what Vulkan on Linux cannot show; a story does not wait for it, and
a bar that fails there reopens the story.

A story counts as **verified** only when every acceptance criterion passes on the reference stacks
and the evidence is linked from the story. The evidence comes from this repository's test packs,
presets and examples, so it can be linked and rerun by anyone; the proof-of-concept games in their
private repositories are downstream smoke tests that find problems, not evidence
([roadmap.md](../plan/roadmap.md#games-packs-and-repositories)). Each story carries a status (not started, in progress,
verified), the date it last changed and a link to its evidence. A story that regresses goes back to
in progress.

**Publishing is a human-only task,** and so is anything like it: releasing to the Godot Asset Store
or crates.io, creating a release or a release tag, announcing, and promoting `develop` to `main`. An
agent prepares all of it and never does any of it
([contributing.md](../guides/contributing.md#publishing-is-human-only)).
The proof-of-concept games mark milestones on the way; the public release waits until every story is
verified.

Where each story stands against the code, with the issues that close its gaps, is in
[story-coverage.md](../plan/story-coverage.md).

## How a story is written

- **Who, what and why**, in one or two sentences.
- **Context**: for a G story, how the game generates its world, with sources; for the others, what
  the person already knows and expects.
- **Acceptance criteria** a check can decide, and the one that needs a person, if any.
- **Needs**: the stages, tools and measurements it implies, linked to
  [stages.md](../architecture/stages.md).
- **Status**.

A G story asks for the techniques a game uses, not a bit-for-bit copy of its worlds
([stages.md](../architecture/stages.md#scope)).

## G: replicate a game's generation

### G1. A Minecraft-like voxel world

*A developer making a block survival game wants terrain with continents, mountains, caves, rivers,
villages and ores, and wants to tune it the way datapack authors tune Minecraft.*

**Context.** Minecraft's world is infinite horizontally and 384 blocks tall. Six climate noises
(temperature, humidity, continentalness, erosion, weirdness, depth) are sampled per 4×4×4 cell and a
multi-noise biome source picks the nearest biome in that six-dimensional space. Terrain is a DAG of
density functions defined in JSON; caves are more density terms (cheese, spaghetti, noodle),
aquifers decide fluid per jittered cell, surface rules are a first-match decision tree, carvers
replay worm tunnels from neighbouring chunks, and features are placed by a chain of placement
modifiers in eleven ordered steps. Structures start on a jittered grid (`random_spread`) and jigsaw
structures grow from template pools with a bounded extent. Chunks advance through ordered statuses
with bounded neighbour requirements. Everything is exposed as datapack JSON
([World generation](https://minecraft.wiki/w/World_generation), [Noise router](https://minecraft.wiki/w/Noise_router),
[Density function](https://minecraft.wiki/w/Density_function), [Jigsaw structure](https://minecraft.wiki/w/Jigsaw_structure),
[Placed feature](https://minecraft.wiki/w/Placed_feature)). Features writing into neighbours make a
world depend on the travel route, a flaw Wave Forge must not copy.

**Acceptance criteria.**
- A test pack in this repository generates an unbounded voxel world with climate-driven biomes, 3D density terrain
  with overhangs and caves, aquifers, surface materials by rule, ores, trees and a jigsaw village.
- Changing one number in the pack (a noise amplitude, a feature's rarity) changes only what depends
  on it, shown by the order-diff test and a diff of product hashes.
- Two travel orders give the same world (order-diff test).
- Needs a person: a Minecraft player recognises the kinds of landforms in a walkthrough.

**Needs.** Field (climate, density with splines), Rules (biomes by nearest point, surface rules),
3D density volumes, Sites and Assemble (jigsaw), Scatter chains, Apply, the order-diff test.
**Status:** automated criteria verified (2026-09-29), in the library's CI job
([#219](https://github.com/AntonTegnelov/wave_forge/issues/219)); the walkthrough needs a person
([#190](https://github.com/AntonTegnelov/wave_forge/issues/190)). The voxel pack
(`examples/voxel.world.ron`) generates an unbounded world whose biomes are the nearest points to
three climate noises, with 3D density terrain that has overhangs and caves, snow, sand and grass by
first-match rules, aquifers that pool water and lava in the caves and leave some dry, coal and iron
in the rock, trees on the ground's top and villages of streets and houses on levelled ground. The
same area generated at once and walked backwards chunk by chunk gives every stage's products bit
for bit, and a changed ore spacing or overhang strength changes only the stages downstream of it
(`tests/voxel_world.rs`). Godot and Bevy draw and collide with such a volume, and draw its water
and lava see-through beside it, never collided with (`verify_volume.gd`,
`wave_forge_bevy/tests/stages.rs`).

### G2. A Dwarf Fortress-like finite world with history

*A developer making a colony simulation wants a finite world of mountains, rivers, biomes and
geology, with sites and a history their own simulation fills in.*

**Context.** Dwarf Fortress generates a finite world up front on a grid of 17 to 257 world tiles per
side. Base fields (elevation, rainfall, temperature, drainage, volcanism, savagery) are seeded on a
mesh and filled fractally; peaks are placed and altitudes fixed up, with whole-world rejection when
parameters are not met; test rivers erode mountainsides; rain shadows are swept; biomes come from
threshold rules and are labelled into connected regions; geology is layered underground; then
civilisations are placed and a history simulation of thousands of agents runs. When the player
embarks, a local 3D map is generated from the world tile's fields. Players tune all of it through
named parameter sets ([World generation](https://dwarffortresswiki.org/index.php/World_generation),
[Advanced world generation](https://dwarffortresswiki.org/index.php/Advanced_world_generation),
[Simulation principles, Game AI Pro 2](https://www.gameaipro.com/GameAIPro2/GameAIPro2_Chapter41_Simulation_Principles_from_Dwarf_Fortress.pdf)).

**Acceptance criteria.**
- A test pack in this repository generates a finite world as one region job on a coarse grid: fields, eroded rivers
  as curves, biomes and connected regions, geology strata, with a rejection log when a retry is
  needed.
- The game's own history, simulated before play over the world's atlas, is given as tables of facts
  (sites with their culture, size and fate; roads as curves), and the local stages realise them:
  towns of each culture's rule set, ruins where a site fell, roads carved into the ground.
- A local area generated from a world tile matches its coarse fields at the edges.
- The same seed and parameters give the same world on every run and GPU (a golden world).

**Needs.** Region jobs with hashed retries, Field and Filter at coarse scale, CurveSet, an atlas and
point queries, tables of facts ([#72](https://github.com/AntonTegnelov/wave_forge/issues/72)), a local level reading its parent. History simulation is the
game's; tables of facts are the seam, and N11 is the check that the seam is approachable.
**Status:** verified by automated checks (2026-10-12), with the test pack
`wfc-devtools/tests/fixtures/colony.world.ron` and its checks in `wfc-devtools/tests/colony.rs`:
- A world map of 32 by 32 tiles, generated whole before play inside its bound, is one region: coarse
  elevation, rainfall and temperature; ground worn by droplets and drained by rivers as curves over
  the whole world; biomes by rules and their connected regions (a [Connected](../reference/packs.md#connected)
  stage), more regions than biomes; strata of soil, sandstone, limestone and granite in order
  under the ground; and a region job of the game's that turned down attempts before accepting one,
  its reasons kept (`Runtime::region_log`).
- A history made before play over the world map's samples, given as tables, stands as towns of
  each culture's module set, ruins where a place fell, and a road from each place to the next,
  levelled into the ground.
- A local area generated from a tile meets the world map along the tile's edges, within 0.05 cells,
  and has detail of its own inside.
- The same seed gives the same world on every GPU: the hashes of all 1 024 chunks of ground, towns
  and peaks match a record made on NVIDIA through dozen, and CI checks them on lavapipe.

### G3. A No Man's Sky-like planet

*A developer making an exploration game wants planets whose parameters come from a seed, with
deformable 3D terrain, buildings that sit on flattened ground, and flora and creatures per biome.*

**Context.** No Man's Sky addresses a universe with 64-bit integers. A positional seed yields the
solar system and each planet's parameters, chosen from data-driven presets. Terrain is continuous
3D density from a stack of "uber noise" layers with analytic derivatives, over a column pass that
blocks out mountains, plains and water, on a cube-sphere. Buildings come from an offset grid across
the planet, so the nearest one can be queried from anywhere, and they flatten the terrain around
them. Props are scattered per detail level, creatures by spawn rules per biome, and player edits are
kept as a capped log in the save
([Continuous World Generation in No Man's Sky, GDC 2017](https://www.gdcvault.com/play/1024265/Continuous_World_Generation_in__No_Man_s_Sky_),
[Building Worlds Using Math(s), GDC 2017](https://www.gdcvault.com/play/1024514/Building-Worlds-Using)).

**Acceptance criteria.**
- A test pack in this repository generates a planet section from a planet's row in a generated table: 3D density with overhangs, sites
  on an offset grid that flatten the ground under them, and props scattered by biome.
- `locate(kind)` finds the nearest site from any position without generating the chunks between.
- Terrain edits are kept in the edits log and survive leaving and returning.

**Needs.** Generated tables, Field with derivatives, density volumes, Sites with point queries, Apply
(flatten), Scatter, Edits. The spherical domain and the universe scale are deferred
([stages.md](../architecture/stages.md#scope)). **Status:** verified by automated checks (2026-09-29), in the library's CI job
([#221](https://github.com/AntonTegnelov/wave_forge/issues/221)). The planet pack
(`examples/planet.world.ron`) generates a section from a planet's row in generated tables of systems
and planets: a row decides its section and the same row gives the same one; its terrain is a volume
of 3D noise with overhangs, carved so every outpost of an offset grid of sites stands on level
ground under open sky; plants grow in its jungles and rocks in its deserts, standing on the volume's
top; the nearest outpost is located without generating the chunks between; and a dig is kept in the
edits log and survives leaving and returning (`tests/planet.rs`). Godot draws and collides with
such a volume and digs into it (`verify_volume.gd`).

### G4. A Noita-like cave world from painted tiles

*A developer making a 2D action game wants hand-painted tiles recombined into caves that are always
passable, inside biomes laid out on a painted map, with hand-made set pieces.*

**Context.** Noita's world is a 2D grid of simulated pixels. A hand-painted biome map assigns a
biome to each 512×512 chunk, with noisy edges. Each biome region is filled with Sean Barrett's
herringbone Wang tiles, painted as images whose colours stand for materials and spawn markers; a
path search checks the region is passable and rerolls it if not; "maybe" pixels resolve by coin
flip. Hand-painted pixel scenes are stamped in, and marker colours call spawn functions
([Exploring the Tech and Design of Noita, GDC 2019](https://www.gdcvault.com/play/1025695/Exploring-the-Tech-and-Design),
[herringbone Wang tiles](https://nothings.org/gamedev/herringbone/herringbone_tiles.html),
[Noita wiki, world generation](https://noita.wiki.gg/wiki/World_generation)). The region-by-region
order and the reroll are known from community reverse engineering (unverified from Nolla).

**Acceptance criteria.**
- A test pack in this repository takes a painted biome map and painted tiles, and generates a 2D world in which every
  biome region is passable from its entry to its exit, checked by a path search in the test.
- Marker colours in tiles become spawn points with stable ids; pixel scenes are stamped at their
  places.
- The simulation of materials stays the engine's; the world is handed over as data.

**Needs.** Import (images), Region jobs with retries, Solve with Wang tiles, Apply (stamps), Scatter
from markers. **Status:** verified by automated checks (2026-12-19). The test pack
(`tests/fixtures/tiled_caves.world.ron`, `tests/tiled_caves.rs`) generates 4 by 3 biome regions of
a map imported through a [Painted](../reference/packs.md#painted) stage, each filled with its
biome's painted tiles laid as Wang tiles by a [Wang](../reference/packs.md#wang) stage, with a
pixel scene stamped at its place by a second Painted stage and laid over the tiles by a Rules
stage. A [Passages](../reference/packs.md#passages) stage makes every region passable, which a path
search checks from each of its entries to every exit. Marker colours in the tiles and the scene
become a point on each marked column through Scatter stages at spacing 1, with ids that are the
same whatever order the chunks come in. The world is handed over as categories and points, and the
simulation of its materials stays the game's.

### G5. A Caves of Qud-like world of zones

*A developer making a roguelike wants a hand-made world map whose zones are generated on first visit
from layered builders, with WFC ruins, guaranteed connectivity and populations from tables.*

**Context.** Caves of Qud's world map is a fixed 80×25 grid of parasangs, each a 3×3 grid of zones
of 80×25 cells. Sultan histories come from a grammar and a state machine; a world builder places
villages and historic sites on the map. A zone is built on first visit by a chain of builders:
coarse layout, overlapping-model WFC inside segmented regions with their own templates, a pass that
connects every open area, then populations from weighted XML tables and hand-made templates
([End-to-End Procedural Generation in Caves of Qud, GDC 2019](https://media.gdcvault.com/gdc2019/presentations/Grinblat_Jason_End-to-End_Procedural_Generation.pdf),
[Zones and worlds](https://wiki.cavesofqud.com/wiki/Modding:Intro_-_Zones_and_Worlds)).

**Acceptance criteria.**
- A test pack in this repository generates zones from an authored map: segments, WFC per segment with its own
  template, every open cell reachable (checked), populations from weighted tables.
- Stairs and paths between neighbouring zones line up, from edge-keyed hashes.
- A zone visited, left and revisited is identical, or restored from its snapshot when set to freeze
  on first emit.

**Needs.** Import (maps and templates), Region jobs per zone, Filter (segmentation, connectivity),
Solve inside masks, Scatter from tables, per-stage persistence. **Status:** verified by automated checks
(2026-12-19). The test pack
(`tests/fixtures/zones.world.ron`, `tests/zones.rs`) generates 4 by 3 zones of an authored map
imported through a [Painted](../reference/packs.md#painted) stage: each zone cut into segments along
the cells of a jittered grid with warped borders (Cellular noise's cell value through a Rules and a
Connected stage), each segment laid out by a [Wfc](../reference/packs.md#wfc) stage from its kind's
template, learnt as WFC's overlapping model learns ([constraints.md](../architecture/constraints.md#what-adjacency-can-express)),
every window of a segment one of its template's, every open column reaching every other within its
zone and across the world through a [Passages](../reference/packs.md#passages) stage, the paths of
neighbouring zones meeting at their shared edge, each zone's stair down meeting the stair up of the
caverns below it, which are a level of their own, every stair reached from all the open ground of its
level, each zone's people drawn from its kind's table by
weight on open ground, the same world whatever order its chunks come in, and a zone frozen on first
emit coming back from its snapshot unchanged under a changed pack. Both engines draw a Wfc stage
(`verify_wfc.gd` on the GPU solver in Godot, and Bevy's stages test).

### G6. An Elite Dangerous-like galaxy of systems and planets

*A developer making a space game wants star systems whose bodies follow from a seed and a few
authored real systems, and planets whose surfaces follow from each body's parameters.*

**Context.** Elite's Stellar Forge models the Milky Way with about 400 billion systems in an octree
of sectors, each layer handling stars of one mass range from a budget handed down by its parent.
Authored systems from real catalogues are injected. Each system forms by an accretion simulation,
and each body's parameters drive its surface: GPU-generated patches on a cube-sphere, coarse-to-fine
zones since Odyssey, scatter through noise graphs, and hand-built settlements placed on top
([Generating the Universe in Elite: Dangerous](https://80.lv/articles/generating-the-universe-in-elite-dangerous),
[How Frontier rebuilt the planets for Odyssey](https://www.pcgamer.com/heres-how-frontier-rebuilt-a-galaxys-worth-of-planets-for-elite-dangerous-odyssey/)).
Inserting authored bodies shifted procedural ids, which is why ids here are positional.

**Acceptance criteria.**
- A test pack in this repository produces a hierarchy of generated tables (sector, system, body) where each level reads only
  its parent and its budget, with authored rows that do not shift any procedural id.
- A body's row drives a surface section: fields, zones, scatter with spacing, and an authored
  site placed on flattened ground.
- Two runs, and two travel orders, give the same systems and surfaces.

**Needs.** Generated tables with parent-level reads, Field, Scatter, Sites and Apply, positional ids. Galaxy
scale, spheres and `f64` are deferred. **Status:** verified by automated checks (2026-10-13), with
the test pack `tests/fixtures/galaxy.world.ron` and its checks in `tests/galaxy.rs`. Sixteen sectors
share their stellar mass out among their generated systems to the last unit, and every body's size
follows its own system's radius alone. Two authored systems from a catalogue and an authored outpost
join the generated rows ([packs.md](../reference/packs.md#tables-of-facts)) and leave every generated
system and body as it was without them. Focused on a body, the surface follows its row: the
roughest body's relief more than twice the smoothest's, the coldest all ice and the hottest all
dunes, more rocks on the driest than on the wettest and never two within three cells, and the
authored outpost standing on ground flattened to its site's height. The same tables come from two
runs, and every chunk of the surface hashes alike generated at once, one chunk at a time and in the
reverse order.

### G7. A Valheim-like island world

*A developer making a survival game wants a world whose biomes get harder away from the centre,
with rivers, points of interest placed by a table with quotas, vegetation by rules, dungeons made of
prefab rooms, and terrain the player can dig and raise.*

**Context.** Valheim's world is a flat disk of radius 10 km. A base height from Perlin octaves falls
off towards the edge; biomes are chosen per point by an ordered first-match list over distance from
the centre and noise; lakes and rivers come from a global pass; each biome has its own height
function. A location table places dungeons, altars and traders by priority with quotas and minimum
distances, levelling the ground under them. Vegetation is placed per zone by rules, dungeons are
room graphs of prefabs, clutter is never saved, and player terrain edits are stored per zone
([Valheim interview](https://www.gaisciochmagazine.com/articles/valheim_interview.html),
[vegvisr, a community port](https://github.com/aritropaul/vegvisr); the algorithms come from the port
and are unverified from Iron Gate).

**Acceptance criteria.**
- A test pack in this repository generates a disk world with biomes by distance and noise, per-biome height, rivers,
  a location table honouring quotas and spacing, vegetation rules and a prefab-room dungeon.
- Placements have stable ids; removing one or editing terrain persists across eviction and
  regeneration.
- Clutter is regenerated, never saved.

**Needs.** Field, Rules, Region jobs (rivers, the location table), Network, Sites, Apply, Scatter,
Assemble, Edits, per-stage persistence. The gap, feature by feature, is in
[story-coverage.md](../plan/story-coverage.md#g7-a-valheim-like-island-world) and tracked by
[#104](https://github.com/AntonTegnelov/wave_forge/issues/104). **Status:** verified by automated checks (2026-09-25), in the library's CI job and, for edits, saves and pieces in Godot, the Godot job of every pull request's CI. The ring world (`examples/rings.world.ron`) is a bounded disk island with biomes by distance and noise, per-biome height, lakes in its hollows and rivers that run to the sea or a lake, carved into its ground, a location table of shrines and crypts per ring with quotas and spacing, ore and birch groves placed by rules, and a dungeon of prefab rooms grown above every crypt, rerolled until it has eight pieces, each the same in any order (`tests/bound.rs`, `tests/rules.rs`, `tests/blend.rs`, `tests/rivers.rs`, `tests/lakes.rs`, `tests/locations.rs`, `tests/scatter_chain.rs`, `tests/assemble.rs`). Placements have stable ids, and felling one or editing terrain persists across eviction and regeneration (`tests/edits.rs`, `verify_edits.gd`). Its grass is clutter, regenerated and never saved, and its locations are frozen in a save (`tests/save.rs`, `verify_edits.gd`). The valley pack adds towns on levelled sites, served to a game by a Godot node and a Bevy plugin with ground a walker crosses ([testing.md](../guides/testing.md)). Valheim's features beyond the criteria, paths between sites, lakes and scenes bound to points, are in [story-coverage.md](../plan/story-coverage.md#g7-a-valheim-like-island-world).

### G8. A Deep Rock Galactic-like cave level

*A developer making a co-op mining game wants a cave level built from authored room shapes, joined
by tunnels, carved into destructible terrain, with resources and enemies placed by budget.*

**Context.** Each mission in Deep Rock Galactic is a finite 3D cave generated from scratch. A mission
template chooses a cave graph pattern (linear, star or hub) of rooms; each room is expanded from an
authored room generator into carving shapes; a noise-costed pathfinder finds tunnels between room
entrances; everything is carved as CSG into solid rock; resources and encounters are placed by
counts and difficulty budgets per room, and the terrain stays destructible during play
([Procedural level generation, Ghost Ship blog](https://web.archive.org/web/2017/http://www.ghostship.dk/blog/procedural-level-generation);
names from community header dumps, unverified).

**Acceptance criteria.**
- A test pack in this repository generates a cave level as one region job: a room graph from authored patterns,
  rooms expanded into stamps, tunnels as curves, carved into a density volume.
- Resource totals meet the level's quota exactly; enemy budgets hold per room.
- Carving at runtime goes through the edits log and survives reload.

**Needs.** Region jobs, Assemble, Network, Apply into density volumes, Scatter with budgets, Edits.
**Status:** verified by automated checks (2026-09-29), in the library's CI job
([#220](https://github.com/AntonTegnelov/wave_forge/issues/220)). The cave level pack
(`examples/cave_level.world.ron`) is a finite level that one region plans whole: a pattern of
rooms (a chain, a star or a hub) drawn by hash, caverns, halls and shafts placed at their depths as
stamps, tunnels found through 3D noise between linked rooms as curves, both carved into solid rock.
Its crystal meets the level's quota of thirty exactly in the rock around the rooms, every room
spends its budget of twelve on enemies, the level is the same in any order, and a dig goes through
the edits log and survives a save and a reload without moving the crystal
(`tests/cave_level.rs`). The stages are checked on their own in `tests/caves.rs` and
`tests/cave_budgets.rs`. Engines draw the carved rock as any volume, and bind scenes to its rooms,
crystal and enemies (`verify_cave_scenes.gd`, `wave_forge_bevy/tests/stages.rs`).

## N: newcomers and beginners

These stories are about staying intuitive: defaults that look good, few words to learn, and a tool
that explains itself. Where a story says "without code", adding code must not be the fix.

### N1. Press play and see a world

*Someone new to Godot drags the Wave Forge node into a scene with a camera, presses play and sees a
good-looking world come in around the camera, without code, ready for a player of their own.*

**Acceptance criteria.** A new project with the node, its default preset and a camera shows a
textured world around the camera on the first play, with colliders and navigation a game's player
can use; no error or warning in the output; the node's inspector shows three to six parameters.
Needs a person: five people new to the plugin reach a generated world in under five minutes, timed.
The player itself, and the scene's light, are the game's
([vision.md](vision.md#non-goals)). **Needs.** Tier 0 presets, Emit, the defaults.
**Status:** in progress (2026-10-10). The node warns in the editor of a scene with no sun or sky,
which the owner chose over the node adding them itself (#48), and of settings that would leave the
world without bodies or name no fitting stage, and has inspector buttons to start or regenerate,
reroll the seed, bake the view and add a plain sun and sky to the scene in one undo step
(`verify_inspector.gd`, [#273](https://github.com/AntonTegnelov/wave_forge/issues/273),
[#370](https://github.com/AntonTegnelov/wave_forge/issues/370)). A running game with neither warns
once, and the addon's demo scene shows the hills preset under the same sun and sky with a fly
camera (`verify_demo.gd`). A node added with nothing set
takes the default preset, islands: its ground with sand, grass and rock, its sea, broadleaf trees
of five variants, bushes and rocks from the plugin's nature kit
([#372](https://github.com/AntonTegnelov/wave_forge/issues/372)), bodies and navigation; given to a fresh node in a lit scene, it starts on its
own, stands that world and prints no error or warning (`verify_presets.gd`). The node follows the camera
with no code, and a walker standing in for a game's player (the checks' own, `walker.tscn` in the
verification project) walks every preset, standing on its ground, with nothing printed
(`verify_walk.gd`). The ground is drawn asset free by the procedural reference shader, its
materials meeting along broken lines and steep ground turning to rock, on every renderer
(`render_presets.sh`'s contact sheets, [#322](https://github.com/AntonTegnelov/wave_forge/issues/322)).
A category can instead be drawn with one of eight CC0 texture sets the addon ships, or a game's
own, seen from the sides on steep ground and with no seam between chunks, its grass and far ground
in the set's mean colour (`verify_ground.gd`, `verify_far.gd`, `render_ground.gd -- textured` on
both renderers, Bevy's `ground_material_render`, [#323](https://github.com/AntonTegnelov/wave_forge/issues/323)).
The default preset and the hills, archipelago, mountains and small city draw their grass, sand, rock and
forest floor with them, each as bright as measured ground of its kind (`verify_presets.gd`), and an
editor preview starting again keeps the sets it stacked (`verify_ground.gd`,
[#405](https://github.com/AntonTegnelov/wave_forge/issues/405)).
`render_views.sh` shows every preset from eye level, oblique and top-down under the sun and sky a
game gets from the inspector, on Compatibility and Forward+, for judging the look
([testing.md](../guides/testing.md#the-engine-integrations),
[#357](https://github.com/AntonTegnelov/wave_forge/issues/357)). Every preset with a ground draws a far
ground out to about 1 km, so at eye level its horizon is terrain, not sky; its far height stands
where the ground does (`tests/presets.rs`, [#358](https://github.com/AntonTegnelov/wave_forge/issues/358)).
Every preset's ground fills its view, and its colours are as bright as measured ground of their
kind (`verify_presets.gd`, [#359](https://github.com/AntonTegnelov/wave_forge/issues/359)). The
islands' and the archipelago's sea and the mountains' lakes are drawn near the player as water tinted by its depth and fading
in at the shore, with wet banks, the sea's plane leaving those chunks to it (`verify_presets.gd`,
`render_presets.sh`'s views, [#389](https://github.com/AntonTegnelov/wave_forge/issues/389)).
Grass grows in clumps that share a height, a lean and a colour between healthy and dry, each
blade's base in the colour of the ground under it, on both renderers and in Bevy; it thins with
distance, so the hills preset draws grass out to three chunks for fewer blades than two chunks of
every blade (`verify_ground.gd`, `grass_render.rs`, [measurements.md](../research/measurements.md)
E65, [#361](https://github.com/AntonTegnelov/wave_forge/issues/361)).
Up close each of the ground's materials has a micro-height of its own, the presets' sand a few
stones, their rock plates and cracks and their grass tufts, which bumps the ground near the camera
and decides where materials meet, in both engines and on both renderers (`verify_ground.gd`,
`ground_material_render.rs`, [measurements.md](../research/measurements.md) E66,
[#360](https://github.com/AntonTegnelov/wave_forge/issues/360)).
Lakes and rivers are drawn by their depth, light where shallow and dark where deep, fading out at
the shore, with their banks wet, in both engines and on both renderers (`verify_water.gd`,
`render_water.gd -- look`, `water_render.rs`,
[#365](https://github.com/AntonTegnelov/wave_forge/issues/365)).
The far ground is drawn with the near ground's material where it has one, so at their edge their
colours, borders and rock meet: from the top the far ground is within 5 % of the near ground's
brightness without shadows, where it was 18 % lighter on Compatibility
(`verify_far.gd`, [measurements.md](../research/measurements.md) E67,
[#376](https://github.com/AntonTegnelov/wave_forge/issues/376)).
Steep ground sheds debris that settles in aprons at its foot (a Talus stage): the canyon's cliffs
keep their faces with scree below them, and the continent's boulders stand wherever the debris lies
deep, where its rocky biomes alone placed none (`tests/talus.rs`,
[measurements.md](../research/measurements.md) L52,
[#363](https://github.com/AntonTegnelov/wave_forge/issues/363)). From eye level in the continent's
hill pasture at (2640, 1608), five boulders gather in a rocky gully at the foot of its walls
(`render_continent_boulders.gd` on a bake,
[#403](https://github.com/AntonTegnelov/wave_forge/issues/403)).
The water a land drains by darkens and wets its ground along the lines it runs, and willows follow
it: a Droplets stage gives the flow of its droplets as well as the ground they wore
(`tests/droplets.rs`, [measurements.md](../research/measurements.md) L53,
[#362](https://github.com/AntonTegnelov/wave_forge/issues/362)).
An agent with no context reached the default preset's world in its own new project from the README
in about 6 minutes, and what stopped it is fixed
([walkthroughs.md](../research/walkthroughs.md)). Left: the timed walkthrough with five newcomers, near the release
([#190](https://github.com/AntonTegnelov/wave_forge/issues/190)).

### N2. Pick a preset and tweak it with a live preview

*A hobbyist picks "islands" from a preset list and moves three sliders (land amount, roughness, tree
density) while the editor preview updates.*

**Acceptance criteria.** Each preset's exposed parameters have ranges that never produce a broken
world (swept by a seed and parameter contact sheet); the preview updates within the P6 target;
undo works for every change. **Needs.** Tier 0, preview in the editor, P6. **Status:** in progress
(2026-10-04): packs declare parameters with ranges that stages read, and the presets in
`examples/presets` tune three each: islands its land amount, roughness and tree density; hills and
forests its relief, woods and meadow grass; canyon desert its canyons' width, its terraces and its
cacti; the archipelago its islands' size, its reefs and its palms; the mountains, worn by rivers and
then by ice, their peaks, how low the ice reached and their woods; the cave level, a volume, its
caves, how often they open to the sky and its crystal; and the small city, solved by WFC from the
city module set beside the world's centre and drawn from the plugin's city kit with no code, in
grass that stops at its edge, how much of it is built, its hills and its woods. A sweep of every range over a grid of values and
seeds finds a sound world at each, more land as `land` or `islands` rises, more trees as `trees` or
`forest` does, more relief as `hills` does, more sand as `canyons` does, more level ground as
`strata` does, more shallow water as `reefs` does, higher summits as `peaks` does and more of the
range worn away as `ice` does, more hollow rock, openings and crystal as
`caves`, `openings` and `crystals` do and more buildings as `density` does, and a changed parameter
regenerates only what reads it (`tests/presets.rs`, `verify_params.gd`). The hills are shaped
rather than evenly bumpy: they run along ridgelines over flat valley floors, about a fifth of their
land against a thirtieth before, with outcrops stepped in rock bands that shed scree, and wet lines
where droplets drain the land, lower than its median; the islands rise from shelves through a
narrow beach and coastal plains, about a quarter of their land, to rough hills whose spines shed
scree, wet where they drain; the archipelago's islands are gullied and shed scree from their
crags; the canyon's floors carry dry washes where the desert drains; and the small city stands in
countryside of valley floors and gullied hills, wet where it drains; and the cave level's hills
rise from valley floors, a quarter of their surface against a fiftieth before (`tests/presets.rs`,
[#366](https://github.com/AntonTegnelov/wave_forge/issues/366)). Where a preset's terrain cannot
carry one of the three processes it is left out, by the owner's decision: no gullies cut across the
canyon's terraced mesas, no drainage on the archipelago's islands, which are too small to drain
anywhere but straight into the sea, and no talus on the small city's countryside or the cave
level's surface, whose slopes are too gentle to shed
([#415](https://github.com/AntonTegnelov/wave_forge/issues/415)). The inspector shows each parameter as a slider over its
range that changes the running stages as it moves, reads its default until set and reverts to it
(`verify_params.gd`), and Godot's inspector makes each change undoable. The editor plugin's dock
lists the shipped presets, each a scene of a configured node, and copies the chosen one's settings
onto the node as one undo action; the node previews in the editor (`verify_presets.gd` takes each
preset as a fresh node and checks it stands a lit world). `render_presets.sh` renders a contact
sheet of each preset, every parameter at its minimum, default and maximum, for judging its look,
and `wfc-relief` draws a preset's height from above for judging its landforms, which are warped
and, on hills and islands, ridged noise ([#324](https://github.com/AntonTegnelov/wave_forge/issues/324)). Picking a preset and moving sliders with the mouse is not automated, and the preview's
speed on the reference machine is P6's
([#224](https://github.com/AntonTegnelov/wave_forge/issues/224)).

### N3. Place my own scene by dragging it in

*A beginner drags their tree scene onto a "grass" rule and sets density and spacing; trees appear on
grass, never floating, never overlapping.*

**Acceptance criteria.** Dropping a `PackedScene` onto a rule creates a Scatter stage bound to it;
Auto mode picks MultiMesh for a plain mesh scene and nodes for a scene with scripts or bodies; no
two trees are closer than the spacing, across chunk seams too (checked); every tree stands on its
anchor's surface (checked). **Needs.** Scatter, Emit, the Godot rule resources. **Status:**
verified by automated checks (2026-10-04), in the Godot CI job. The dock lists the categories of the
pack's Rules stages, and a scene dragged from the FileSystem dock onto one adds a Scatter stage to
the node's stack placing it there, standing on the node's ground, bound to the scene and generated,
as one undo action. The check makes the same stage on the islands' grass: every point stands on a
grass column on the ground there, and each is drawn from the bound scene (`verify_stack.gd`).
Auto mode draws a plain mesh scene as MultiMeshes and any other as nodes (`verify_scenes.gd`), and
no two points are closer than `apart` across chunk seams (`tests/scatter.rs`). The drag itself, with
the mouse in the editor, is not automated.

### N4. Paint where the town goes

*A designer paints a mask in the editor where a town should be, and the generator builds the town
there and nowhere else.*

**Acceptance criteria.** A painted mask becomes Edits that a Rules stage reads; the town's WFC
stage only fills the masked area; repainting regenerates only the affected chunks (checked by
product hashes). **Needs.** Edits, Rules, Solve inside masks, invalidation. **Status:** verified by
automated checks (2026-09-29), in the library's CI job. A raise brush paints a field that a Rules
stage reads into town and wild districts; a location is placed on the town district, and its Solve
stage's mask keeps the town inside the painted columns, every other column of the site open
ground under air. Erasing part of the mask solves that town again, the site staying where it was,
while every chunk the eraser does not reach keeps its districts exactly (`tests/masks.rs`). The
editor's plugin paints with the same brushes, and rings the ground a brush reaches with a decal
cursor (`verify_paint.gd`); its Map brush paints a Painted stage's map, a district or biome map,
in the legend's colours, and the scene saves it (`verify_paint_map.gd`). Painting with the mouse
in the editor is not automated.

### N5. Understand why nothing spawned

*A beginner's rule places nothing; the viewer shows the candidates and which modifier removed each
one.*

**Acceptance criteria.** Selecting a Scatter stage shows its candidate points in the viewport,
coloured by the modifier that rejected them, with a legend and counts; hovering a point shows its
attributes. **Needs.** Point viewer with rejection reasons. **Status:** in progress (2026-10-03):
`Runtime::scatter_report` gives every candidate of a chunk with the modifier that rejected it, the
kept ones exactly the chunk's points, and what the modifiers read there, every verdict agreeing
with its readings (`tests/scatter_report.rs`). The Godot node draws a Scatter stage's candidates
coloured by what became of each, with a legend of colours and counts, and the editor dock shows the
candidate under the mouse with its readings (`candidate_near`, `verify_candidates.gd`). The same in
Bevy waits on Bevy's editor ([#48](https://github.com/AntonTegnelov/wave_forge/issues/48)).

### N6. Turn my building kit into a city

*An artist has a modular building kit and wants a WFC city from it, without writing a rule file by
hand.*

**Acceptance criteria.** A guided import reads a `MeshLibrary` or a folder of scenes, proposes
connectors from matching face shapes, lets the artist confirm or rename them, and writes a module
set that generates a city with no unplaced chunk in the test world. **Needs.** Import, module-set
authoring tools, Solve. **Status:** verified by automated checks (2026-10-03), in the library's and
the Godot extension's CI jobs. `wfc_rules::import::propose` proposes connectors from matching face
shapes and writes the module set, and the set proposed from the city's own voxel models generates a
city with no unplaced chunk (`wfc-devtools/tests/import.rs`); `connectors` lists what it finds and
`propose_named` writes it under the artist's names with walkable sides, refusing a naming that
would lose or merge connectors (`wfc-rules/src/import.rs`). In Godot the dock's kit import reads a
`MeshLibrary` or a folder of scenes (`mesh_library_from_scenes`), lists the proposed connectors with
a field to rename each and a walkable tick for a side, and saves the named set as a rule file that
loads; the kit's static bodies come with it, and a world of the module set with them as colliders
(`set_collision_shapes`) has a body under every walkable cell (`verify_import.gd`).

### N7. Use my own noise

*A developer who already tuned a `FastNoiseLite` resource wants that exact noise as the terrain.*

**Acceptance criteria.** Assigning a `FastNoiseLite` to a Field stage produces heights equal to
Godot's own sampling of it within a stated tolerance (golden test against Godot's C++ output).
**Needs.** Field, the FastNoiseLite port ([#45](https://github.com/AntonTegnelov/wave_forge/issues/45)).
**Status:** verified by automated checks (2026-09-23), with a tolerance of zero. The port gives every
one of 2 560 samples Godot 4.7 computed over 80 configurations exactly (`tests/fastnoise.rs`, in the
library's CI job), and `wave_forge_godot/godot/verify_noise.gd`, in the Godot job of every pull
request's CI, assigns a cellular, ridged, warped `FastNoiseLite` to a pack's noise and finds the
field equal to the resource's `get_noise_2d` at every column.

### N8. Bake an area to hand-edit

*A level designer generates an area, bakes it into an ordinary scene, and edits it by hand for a
story mission.*

**Acceptance criteria.** Baking writes a scene of plain nodes and resources that opens without the
plugin; a linked bake can be regenerated with the designer's edits kept. **Needs.** Bake, Edits
([#48](https://github.com/AntonTegnelov/wave_forge/issues/48)). **Status:** verified by automated
checks (2026-09-29), in the Godot job of every pull request's CI. `WaveForgeStages.bake(from, to)`
writes an area as a scene of plain nodes, ground, volume, fluid and placed scenes with their bodies
and materials; saved, it names no Wave Forge class, opens in a second Godot project that has no
extension, and loads back as the node drew it. A designer then moves one ore, deletes another and
adds a node of their own; `keep_bake_edits` makes the moves and deletions edits of the world, and
`bake_keeping` regenerates the bake with the moved ore where it was put, without the deleted one,
and with the designer's node (`verify_bake.gd`).

### N9. Share a world by seed

*Two friends play the same world by sharing a seed and a pack, alone or together in multiplayer.*

**Acceptance criteria.** The same seed and pack give identical product hashes on two machines with
GPUs from different vendors; a chunk hash lets peers confirm they agree. **Needs.** Determinism
across GPUs (the golden world test), chunk hashes. **Status:** verified by automated checks
(2026-10-12). Every stage's product for a chunk has a hash over its every bit, and a chunk a hash of
its stages', in the library and in both engines ([packs.md](../reference/packs.md#hashes)). The
same seed and pack hash every chunk alike whatever order it is generated in, and another seed or an
edit hashes it otherwise (`tests/hashes.rs`). 64 chunks of ground, sites, towns solved on the GPU and
trees hash alike on NVIDIA through dozen and on Mesa's lavapipe (`golden_chunks.rs`, which CI runs on
lavapipe against the fixture recorded on NVIDIA, as `golden_world.rs` does for a city's tiles). A
Godot node given another's edits log hashes its chunk alike (`verify_edits.gd`), and Bevy's
resource hashes as the runtime does (`wave_forge_bevy/tests/stages.rs`)
([#431](https://github.com/AntonTegnelov/wave_forge/pull/431)). A streamed WFC world hashes a
chunk's tiles too (`tiles_hash`, `chunk_hash` in both engines), and a chunk whose hashes differ
can be sent and imported (`import_tiles`, `import`).

### N11. Put my own history into the world

*A developer making a colony or strategy game wants the villages, roads and ruins of a history their
game simulates to be in the world the player walks, without learning a new language or writing Rust.*

**Acceptance criteria.** An example project in this repository takes a continent preset, reads its
world map through the atlas, and runs a toy history of about 100 lines of GDScript: villages founded
along rivers, grown over the years, joined to their nearest neighbours by roads, and some of them
burned. It gives the result to the stages as tables of facts, and the player walks through the
villages, the roads between them and the ruins. The same seed and history give the same world, and
a save that holds only the history restores it. Needs a person, near the release
([#190](https://github.com/AntonTegnelov/wave_forge/issues/190)): the example's README is followed
from a clean checkout in an afternoon, and extending the toy history (a new kind of site, say) needs
no Rust. **Needs.** Tables of facts ([#72](https://github.com/AntonTegnelov/wave_forge/issues/72)), the atlas and point queries
([#100](https://github.com/AntonTegnelov/wave_forge/issues/100)), levels
([#93](https://github.com/AntonTegnelov/wave_forge/issues/93)), rasterised curves
([#98](https://github.com/AntonTegnelov/wave_forge/issues/98)). **Status:** in progress (2026-09-23): the example project is
`examples/history`: a continent preset, a toy history of 102 lines of GDScript (`history.gd`) with
rivers, villages that grow and burn and roads to nearest neighbours, and a scene to walk through the
result. Its headless check (`check.gd`, run by `wave_forge_godot/verify.sh`) passed on the dev
container: one seed gives one history, which ran in 5 ms and made 112 river stretches, 8 villages and
6 roads; a standing village and a burned one got their sites and towns 5 to 7 s after they were asked
for; a road levels the ground; and a history saved to JSON and read back gives the same ground in a
fresh node. The walk was looked at in rendered pictures only. The afternoon from a clean checkout,
and extending the history without Rust, still need a person.
An agent with no context ran the example from its README in 4.5 minutes and added monasteries
without Rust in about 3 more, and what slowed it is fixed
([walkthroughs.md](../research/walkthroughs.md)).

## P: performance

Each target is checked by a benchmark or a Godot check with its build, stack and hardware
recorded.

### P1. Live generation at run speed without hitches

*A player runs through the world and never sees a hitch or an empty chunk.*

**Acceptance criteria.** At 4.2 m/s through the reference world with every enabled stage: 60 frames
per second, Godot's slowest frame under 8 ms, the node's own time under 2 ms at the 99th percentile,
and no frame with a chunk missing within the ready radius. **Status:** in progress (2026-09-23): the Godot check
meets these for a streamed WFC world (a small band rule set) with colliders and navigation (slowest frame 3.4 ms, node p99 0.56 ms,
[measurements.md](../research/measurements.md)), on the dev container's RTX 3070
through dozen. On the owner's desktop, walking through a cave volume at 4.2 m/s holds the node's
bar and Godot's (the node's p99 0.11 to 0.14 ms, the slowest frame 5.5 to 6.0 ms), and the city
streamed in Godot runs at p99 5.4 to 7.0 ms with a slowest frame of 22 to 23 ms
([measurements.md](../research/measurements.md) D3, D8). Walking a camera into the small city
preset at 4.2 m/s, its town, grass, bodies and navigation built around it, the desktop holds the
node's bar on both APIs, its p99 0.37 to 0.42 ms, at p99 1.57 to 1.85 ms a frame, the slowest frame
8.4 to 10.0 ms (`measure_city_preset.gd`, D27). In the dev
container the node's own time over that walk was 10 ms at the 99th percentile in frames that built 8
grounds at once, 8 ms once ground was given 2 ms a frame
([measurements.md](../research/measurements.md) E55, E56,
[#307](https://github.com/AntonTegnelov/wave_forge/issues/307)). With the valley pack's stages, the stages node's own time while a capsule walks through a town at 4 m/s is 0.31 to 0.38 ms at the 99th percentile, on dozen and on lavapipe ([measurements.md](../research/measurements.md) E57), and no frame emits more than 256 signals (E31); that walk is at 4 m/s, not 4.2. With collider bodies bounded per frame, twenty runs of the city check stayed under Godot's 8 ms bar, the slowest at 7.0 ms (E43), but a later run went over it at 11.8 ms, a host stall landing in the start of a navigation bake (E46, [#157](https://github.com/AntonTegnelov/wave_forge/issues/157)). Walking at 4.2 m/s through density volumes (a cave pack) with surfaces meshed on a thread of their own, the slowest frame is 5.6 ms and the node's own time 0.07 ms at the 99th percentile (E54); on the owner's desktop both bars hold (D21). On the development machine the node's own time holds its
bar but in one run on a busy CPU, 1.44 to 2.10 ms at the 99th percentile walking the small city preset
and 0.71 to 0.85 in the caves, and the slowest frame does not: 16 to 24 and 11 to 17 ms, and 34 to 37
walking the streamed city (E94, E98, E100). Since the node splits its work over frames and the solver
its batches into short dispatches, the node takes at most 6 ms and a frame while the city streams is no
slower than one while nothing does; what stays over 8 ms, 10.6 to 16.8 on a busy host, is drawing
(E104, E105, [decisions.md](../plan/decisions.md)).

### P2. Long view distance

*An open-world game shows mountains and towns far away without generating everything at full
detail.*

**Acceptance criteria.** Coarse levels (fields and proxies) reach a view distance of at least 2 km
on a mid-range desktop GPU at 60 frames per second, with the chunks per second each level generates
recorded. **Needs.** Levels and scales, far proxies ([#47](https://github.com/AntonTegnelov/wave_forge/issues/47)),
a far ground from a coarse height stage ([#183](https://github.com/AntonTegnelov/wave_forge/issues/183)).
**Status:** in progress (2026-09-25): coarse stages, ground levels of detail, far proxies and a far
ground from a coarse height stage are built in both engines (in Godot a far chunk of the city is
one draw call, `render_proxies.sh` in [testing.md](../guides/testing.md), and the far ground meets
the near ground without a gap pixel in any view, `render_far.gd`, E52, where the coarse stage
generates about 58 000 chunks a second of its own time, each covering 64 of the lattice). The far
ground meets the near ground's edge at its height, so where the coarse ground disagrees with the
full detail the step slopes across the far squares beside it instead of standing as a wall: the
canyon's near square no longer reads as a pit in its oblique view (`tests/far_ground.rs`,
`render_presets.gd -- views canyon`, [#401](https://github.com/AntonTegnelov/wave_forge/issues/401)). P2's own
measurement flies a camera at 30 m/s over the hills preset generated live with its far levels out
to 2 km (`measure_view.gd`): in the dev container its near and far levels generate 139 000 and
155 000 chunks a second of their own time, 40 and 25 a second of the flight (E75), and on the
reference machine, with the trees out to 160 m the preset has since, a frame takes 7.4 ms at the
median, 11.5 to 17.7 at the 99th percentile and 17 to 27 at most, so at most about one frame in a
hundred falls under 60 a second (E93). In Godot a
far ground whose resolution falls with distance reaches 71 km in nine levels, at 2.4 ms a frame at
the median and about 7 at the 99th percentile on a GTX 1080 (E83,
[#535](https://github.com/AntonTegnelov/wave_forge/issues/535)).
The continent played back from its bake
with its far ground out to about 2 km runs at p99 1.6 to 1.8 ms a frame at 1080p on the owner's
desktop, and the hills preset's far ground costs its GPU about 1.8 ms a frame
([measurements.md](../research/measurements.md) D18, D25). Beyond the 100 m Godot's shadows reach by default, the far ground's valleys darken by how much of the sky the land around hides, a Horizon stage over its coarse height given to the far and near ground alike, in both engines (`tests/horizon.rs`, `verify_far.gd`, Bevy's `stages.rs`; 0.155 ms a coarse chunk and no seam where they meet, E72, [#367](https://github.com/AntonTegnelov/wave_forge/issues/367)). Measured so far: a field stage costs 0.02 ms per chunk of 64 columns on the CPU in release (valley pack, dozen on the RTX 3070, [measurements.md](../research/measurements.md) E29), so fields are not what limits view distance.

### P3. Fast into a new world

*A player starts a new world and is walking quickly.*

**Acceptance criteria.** Time from pressing play to a playable area around the player under 5 s on the
reference machine with compiled kernels cached, and the first-run time recorded. **Status:** in progress (2026-10-14): the
small city preset is playable around the camera 1.3 to 1.5 s after its node enters the tree, and
its first town arrives after 8.6 to 9.1 s with no kernels cached and 1.4 to 1.5 s with them, in the
dev container through dozen (`measure_first_play.gd`, [measurements.md](../research/measurements.md)
E74). On the reference machine it is playable in 2.0 to 3.2 s with kernels cached, under the 5 s in
each of six runs, and in 12.8 s on the first start with none (E96); the walkthrough
from pressing play in the editor is still to time. The valley pack's first town arrives 8.0 to 8.2 s after it is asked for on a cold start, almost all of it compiling its kernels, and 3.9 to 4.0 s with the kernels cached from an earlier run; towns are solved on a thread of their own, so every other stage, which together takes 72 ms, never waits for one ([measurements.md](../research/measurements.md) E29, E34, E42). A streamed `WaveForgeWorld` keeps its kernels in `kernel_cache` too: the city's world warms in 11.3 to 11.9 s cold and 3.9 to 4.4 s from the cache (E63). Compiling a pack's kernels before its first town was measured and does not do better ([solver.md](../architecture/solver.md#alternatives-that-were-measured-or-read-and-not-taken)). The story still needs its whole walkthrough from pressing play.

### P4. Memory that stays bounded

*A long session does not grow in memory.*

**Acceptance criteria.** Over a 30-minute scripted walk, process memory and GPU memory stay within 5%
of their level after the first minute, with every cache and timing window bounded. **Status:**
verified by measurement in the dev container (2026-10-12). Two 30-minute walks through the small
city preset, 7.5 km each with its towns, grass and navigation coming and going, kept resident memory
within 1.5 %, Godot's static memory within 2.2 % and video memory within 2.9 % of their level after
the first minute (`measure_memory.gd`, [measurements.md](../research/measurements.md) L58). The
first walk found navigation never baking while the player kept moving, now fixed. Every collection
the Godot node, the stage runtime and worker and Bevy's resource keep is dropped with its chunks,
keyed by something finite or capped, the frame times among them (`RECENT_FRAMES`); the audit found
Bevy keeping a dropped chunk's ground materials, now fixed (`wave_forge_bevy/tests/stages.rs`). Two
stay bounded by what the game does: frozen chunks without a store, which a save holds by design
([packs.md](../reference/packs.md#persistence-and-saves)), and the Godot node's queue of stage
signals, drained 256 a frame within its budget, which grows only if the game's handlers fall behind.
The walk reads `/proc`, so it runs on Linux only.

### P5. Usable on an integrated GPU

*A player on a laptop with integrated graphics can still play with reduced settings.*

**Acceptance criteria.** On a reference integrated GPU, a reduced preset (smaller view radius,
fewer stages near the player) keeps 30 frames per second and P1's hitch bars. Mobile is out of
scope. **Status:** in progress (2026-12-19): the reduced preset is the small city preset at a view
of 3 chunks, navigation 2 and grass 1 out and no far ground, walked at 4.2 m/s into its town as
P1's measurement walks the full one (`measure_city_preset.gd --reduced`); the measuring script runs
it on an integrated GPU with `-Only p5 -IntegratedGpu <index>`
([measuring.md](../guides/measuring.md)). Left: that run on a reference
integrated GPU.

### P6. Interactive editing

*A designer changes a stage's parameter and sees the result immediately.*

**Acceptance criteria.** Changing a parameter regenerates only the stages downstream of it and
updates a 3×3-chunk preview within 200 ms on the reference machine, measured per stage.
**Needs.** Cache keyed by stage parameters, invalidation of dependants. **Status:** in progress
(2026-09-29): a changed pack parameter regenerates only the stages that read it and what reads
them (`tests/presets.rs`), and in the dev container the islands preset's 3×3-chunk preview is
generated again in about 2 ms, per stage in [measurements.md](../research/measurements.md) L33.
On the owner's desktop, with the erosion stages the preset has gained since, a changed `land` or
`roughness` regenerates the preview in 67 to 72 ms, half of it the `eroded` stage, within the
200 ms ([measurements.md](../research/measurements.md) D22). Shown in Godot, a changed `land` or
`roughness` drops 1 161 chunks of the near stages, since the erosion the height reads spans far
beyond the 3 by 3 chunks, and the preview shows it in 193 to 199 ms in the dev container through
dozen, and 2 474 to 2 481 ms with the preset's far ground, which the editor's preview of the
preset draws too (`measure_preview.gd`, E79). The far ground is a known cost outside the 200 ms,
which are for the 3 by 3 preview: a changed `land` drops 5 413 chunks out to about 1 km, which
alone take 1.3 to 1.7 s to generate again on the Proxmox container's CPU, and their far ground is
then built within 1 ms of Godot's thread a frame, about 0.9 s more there, 2.2 to 2.4 s in all
(E82). Drawn there by its GTX 1080 while other containers load the host, the 3 by 3 preview shows
a changed `land` or `roughness` in 163 to 196 ms at the median and 198 at most, under the bar, with
the stages generated on every core as the editor does and the regions water drains over at the same
time (E107). The far ground's millisecond a frame stays because the same code builds far ground during play, inside the node's
2 ms frame bar (P1).

## M: maximal worlds

A maximal world uses nearly every technique the G stories name, together, with far more rules,
pieces, biomes and variation than any one of them. It is not generated at run time: it is generated
ahead of time, in the editor before the game is built or once before play as Dwarf Fortress does,
and what that generation hands the engine must then play smoothly. Runtime simulation and spheres or
galaxies at full scale stay outside it, as in [vision.md](vision.md#phase-2-generation-as-a-pack-of-stages).
The bars are judged on the reference machine, as for the P stories.

### M1. Bake a maximal world in the editor

*A studio making an open-world game wants a continent richer than they could build by hand,
generated in the editor before the game is built, and shipped as content that plays at a steady
frame rate.*

**Context.** Studios that ship generated worlds as content generate them offline and hand-edit the
result (the bake of N8 is the small version of this). What an offline run allows is scale and
richness, not speed: every stage the pack declares, at full detail, over the whole world. What the
game needs is what the engine would have built at run time, ready on disk: meshes with levels of
detail, far proxies, occluders, colliders and navigation.

**Acceptance criteria.**
- A maximal preset in this repository generates a finite continent of 4 by 4 km at full detail. Its
  pack has at least 100 stages, at least 40 biomes chosen by rules, per-biome height, rivers, lakes
  and roads between sites, caves and overhangs in density volumes, a history of settlements given as
  tables of facts, towns of at least 8 cultures, each culture a WFC module set of at least 60 modules,
  at least 200 Assemble pieces in dungeons and buildings, at least 30 location kinds with quotas and
  spacing, and vegetation and clutter by rule chains.
- The bake runs in the Godot editor, reports its progress by stage, can be cancelled, and resumes
  after an interruption from what it had written. Its memory stays bounded however large the world:
  finished chunks go to disk.
- The same pack and seed give the same baked content, byte for byte.
- Generation finishes within 10 minutes on the reference machine.
- The baked world plays without generating anything: walking at 4.2 m/s and flying at 30 m/s over
  it, at 60 frames per second at 1080p on the reference machine, with a view distance of 2 km (P2),
  the slowest frame under 16.7 ms, and memory that stays bounded (P4).

**Needs.** Every stage kind, levels, density volumes
([#71](https://github.com/AntonTegnelov/wave_forge/issues/71)), tables of facts, a store for
chunks outside memory ([#142](https://github.com/AntonTegnelov/wave_forge/issues/142)), the bake
([#48](https://github.com/AntonTegnelov/wave_forge/issues/48)), a far ground
([#183](https://github.com/AntonTegnelov/wave_forge/issues/183)), and an offline run with progress,
cancelling and resuming, and streaming baked content from disk
([#197](https://github.com/AntonTegnelov/wave_forge/issues/197)). **Status:** in progress
(2026-09-30): the library's whole-world run writes every chunk of a finite world to a store as it is
done, reports its progress by chunk and by stage, stops when told, resumes from the store, holds no more for a world four
times as large, and writes the same bytes stopped and resumed as at once, and a world it wrote plays
back with nothing generated, holding what a runtime would (`tests/world_run.rs`). The Godot node
runs a world into a directory on a thread of its own, from the editor dock's World run too,
reporting each chunk and what each stage has generated, cancels and resumes,
and plays it back, its fields and trees those a generating node makes, no stage run, and a path
across its navigation the generated world's (`verify_world.gd`). The Bevy plugin plays such a world too, its ground and trees those the
runtime generates and no stage run (`wave_forge_bevy/tests/stages.rs`). The maximal preset is
[#247](https://github.com/AntonTegnelov/wave_forge/issues/247): so far its terrain
(`examples/continent/continent.world.ron`), a continent of 2 048 by 2 048 cells that falls into the
ocean before its bound, 50 biomes by rules of which a survey finds 48, per-biome height, lakes and
rivers, rock as a density volume with caves, overhangs on cliffs and four ores, and a location
table of 33 kinds with quotas and spacing whose footprints are levelled and joined by roads, and a
history of settlements of eight cultures that a game gives as a table of facts, each levelled into
the ground with a town of its culture, each culture a WFC module set of 61 modules
(`examples/continent/cultures`), 209 Assemble pieces in eleven stages of dungeons and buildings
grown on the larger places, 59 stages of vegetation and clutter by rule chains, and a coarse height
and coarse biomes an engine draws and colours its far ground from, out to about 2 km in
`continent.tscn` and `render_continent_far.gd`,
106 stages in all, in chunks of 8 by 8 columns
(`wfc-devtools/tests/continent.rs` and `cultures.rs`, [measurements.md](../research/measurements.md)
L34 to L41). The whole continent runs ahead of time in 526 s in the dev container, into 0.61 GB
kept as compressed binary, an entry per chunk (L47). In Godot the preset is a scene set up for the dock's World
run, `continent.tscn`, whose script gives the node the history; the first settlement's town arrives
of its culture's module set in 25 to 31 s (`verify_continent.gd`, L44). Baked from that scene
through the node's world run, the whole continent takes 579 s in the dev container, holds at most
1.86 GB, and fills 65 536 files of 729 MB on disk; a bake stopped and resumed gives the same bytes
as one made at once, and it stops cleanly part way or after (L45, L47), Godot then exiting with
status 0 (`verify_run_exit.gd`, [#393](https://github.com/AntonTegnelov/wave_forge/issues/393)). With its far ground out to about
2 km the bake takes 866 s and holds at most 2.08 GB, and the baked world plays walking and flying
at 1080p with no stage run, at p50 21 and 13 ms a frame in the dev container
(`measure_world_run.gd`, `measure_playback.gd`, L48 at 500 m, L50, L51). On the owner's desktop
the library's whole run took 676 s, over the 10 minutes
([measurements.md](../research/measurements.md) D10,
[#319](https://github.com/AntonTegnelov/wave_forge/issues/319)). Since then the stages that read a
square of an input around each column read it once per chunk, and a Volume its inputs once over its
chunk's columns, and in the dev container the whole run fell from 729 to 418 s (L55, L56); on
today's pack it takes 476 s on one stage thread and 266 s on every core, as the Godot node's run now
generates (L59), and 222 s with each block's chunks encoded on every core too (L60). The node's
own bake of `continent.tscn`, far ground included, takes 158 s there (L61), against 628 to 866 s on
one stage thread before (L48 to L54). On the owner's desktop that bake took 708 and 723 s on one
stage thread, over the 10 minutes, its `rock` stage the costliest at 111 s of L34's part (D23, D24).
On the reference machine, on every core, it takes 348 to 413 s in three runs, under the 10 minutes
(E90). Played
back at 1080p it walks and flies at p99 1.6 to 1.8 ms a frame with no stage run, but flying meets
single frames of 267 ms on Vulkan and 1 124 ms on Direct3D 12, over the 16.7 ms bar (D25). On the
reference machine it runs at p99 3.8 to 6.2 ms, and single frames still miss the bar: 17 to 27 ms
walking and 16 to 23 flying, nearly all of it the node's own time, and once in seven runs 2.8 s
outside the node (E92). Reading the directory a file at a time, its slowest frame is 7.8 to 10.4 ms in
three runs, walking and flying, under the bar (E106).

### M2. Generate a maximal world once before play

*A player starting a new world in a colony or strategy game waits once, watching a progress bar, for
a world and its history as rich as M1's, then plays it without further waits.*

**Context.** Dwarf Fortress generates a world and centuries of its history before play, which takes
minutes and is part of the ritual; the world is then saved and only read. Here the history is the
game's ([stages.md](../architecture/stages.md#history-and-other-facts-from-the-game)), written
between terrain and realisation, and the world is generated at full detail rather than on demand.

**Acceptance criteria.**
- M1's maximal preset, run by a game at the start of a new world: terrain, then the game's history
  over the atlas, then everything the history realises, over the whole continent.
- It reports progress by stage, can be cancelled, keeps its memory bounded, and resumes after the
  game is closed mid-way.
- Generation finishes within 10 minutes on the reference machine.
- The result is kept as frozen chunks in the game's store, and loading the world reads them rather
  than generating them again; the same pack, seed and history give the same world.
- It then plays as M1's baked world does, at the same bars.

**Needs.** What M1 needs, less the editor, plus per-stage persistence (`Frozen`) through the game's
store ([#142](https://github.com/AntonTegnelov/wave_forge/issues/142)). **Status:** in progress
(2026-10-04): `examples/new_world` is a game that does this with M1's continent. It simulates its
history over the map in GDScript with `sample` before anything is generated, gives it to the
stages as the `settlements` table and saves it, and runs the whole world into its folder with a
progress screen by stage and a button that stops it. Stopped or closed part way, it resumes with
the saved history from what it wrote; with every chunk there it plays the world from the folder,
generating nothing. Its `check.gd` checks the history repeats for its seed, the progress, stopping
and resuming. Made from nothing in the dev container, the history takes 0.5 s and the whole
world 664 s, holding at most 1.87 GB, and the world then plays with no stage run
([measurements.md](../research/measurements.md) L49). On the owner's desktop the history takes
3.1 s and the whole world 645.8 s on one stage thread, over the 10 minutes (D26). On the reference
machine, on every core, it takes 316 to 391 s in three runs, under them (E91). The playback is M1's (E92).
An agent with no context followed the example's README to a world playing in 28 minutes, and what
slowed it is fixed ([walkthroughs.md](../research/walkthroughs.md)).
