# Decisions

Choices the run made where the owner had not decided, newest last, each with the path not taken.
The owner delegated these on 2026-12-19 and reviews them once the queue in [todo.md](todo.md) is
empty; any can be changed then. Decisions the owner made are recorded in the documents that
own their topics.

The owner confirmed on 2026-12-27 that the run goes on this way: a choice stands until he reverts it.

## 2026-12-19: how CI covers Windows and macOS before a release (#461)

**Problem.** CI builds and tests on Ubuntu only, so a change that breaks the Windows or macOS build
of the extension would go unseen until a release is prepared.

**Choice: B.** A workflow on each push to `develop` builds the extension in release for Windows and
both macOS architectures and runs the non-GPU tests there, uploading nothing. It catches a platform
break on the merge that causes it, keeps pull requests as fast as they are, and stays clear of
distributing builds. It runs on no schedule, because GitHub runs scheduled workflows only from the
default branch, which only the owner updates. A manual release-build workflow (C) comes with the
release candidates, the last step of the queue.

**Not taken.** A, the same check on every pull request, would show a break on the pull request that
causes it, at the cost of slower pull requests and more jobs to keep green. D, nothing until the
release, would let platform breaks pile up.

## 2026-12-19: how masks and maps are painted in the editor (#48)

**Problem.** #48's done-when paints masks with `DrawableTexture2D`. Since the Painted stage, a
painted map is what a mask or a zone map feeds, and that stage refuses any colour its legend does not
name, which a GPU blit's filtered edge produces.

**Choice: B,** the same tool on the CPU: the dock paints a Painted stage's map into an `Image` in the
legend's exact colours with a round hard brush, gives it to the stage, keeps it with the scene, and
undoes a stroke at a time. It is exact and checked headless; G4's and G5's maps are a few hundred
pixels, so the CPU is fast enough.

**Not taken.** A, `DrawableTexture2D` as written: an experimental API whose filtering fights exact
colours, and which only a display can check. C, no new tool: the field brushes already paint masks
(N4), but a designer could then not hand-paint a Painted stage's map in the editor.

## 2026-12-19: how G4's painted tiles are laid

**Problem.** G4 fills each biome of a painted map with hand-painted tiles recombined into caves,
as Noita does with Sean Barrett's herringbone Wang tiles. The library's WFC solves one cell per
column, so a tile many pixels wide is no module of it.

**Choice:** a Wang stage. Each edge between two square tiles takes one of two colours from a hash
of the edge, and each tile is the one the game painted for its four edges' colours, from a sheet of
16 tiles per variant. With a complete sheet no solve is needed: a column depends on its tile alone,
so the stage generates in any order and can be sampled, as Barrett's method does. Marker colours
are categories a Scatter stage at spacing 1 turns into points, pixel scenes are Painted stages at
their places, and Passages makes a biome passable, as for G5.

**Not taken.** Herringbone layout, Noita's own: rectangles of two squares in a staggered lattice,
which hides the grid better but needs a second lattice and sheet layout; square tiles meet the
criteria and can grow into it. Whole tiles as modules of a coarse Wfc solve expanded to pixels:
the solver's plane is in whole chunks, which would tie a tile's size to the region's. Tiles cut
into single-cell modules: within the 256 modules a cell holds, only four tiles of 8 by 8. The
overlapping model over painted tiles, already built: keeps small motifs but loses whole rooms. A
path check with rerolls per region, as Noita's: Passages digs a deterministic passage instead, with
nothing to retry.

## 2026-12-19: how G5's levels and stairs are expressed

**Problem.** G5's stairs join a zone to the zone below it at places both find from edge-keyed
hashes. A stage's fields are two-dimensional and a region has no level, so there is nothing below a
zone to join.

**Choice:** a level is a Passages stage of its own, and `stairs: Some((level, levels))` makes it one
level of a stack. Each region's shaft to the level below lies where a hash of the world, the region
and the shaft puts it, which both levels compute, and the field marks a stair up with 2 and a stair
down with 3, so the readers of open ground (`> 0.5`) keep working. Shafts alternate between the
region's west and east halves, so a level's two stairs never share a column.

**Not taken.** Shafts named by the pack: two names can hash to one column, and a level cannot move
one aside without the other level knowing. A separate Stairs stage of points that Passages reads:
more machinery for the same columns, and the field already carries them. Levels as chunk layers in
z: fields are planes, and making them volumes is a rewrite for one story.

## 2026-12-19: where G5's per-segment template WFC runs (#440)

**Problem.** G5 solves each segment of a zone with WFC from its own template, then joins the open
areas. Wave Forge's WFC runs only as towns, which are at least three layers deep, two chunks apart
and unreadable by other stages.

**Choice: B,** a 2D region WFC stage solved through the `TownSolver` seam on the GPU, its prior built
from a categories stage (a template per category), giving tiles and a field other stages read, with
templates learnt from images by the overlapping model. It is the general form stages.md already
plans ("WFC inside masks"), the only option where zones touch and the connect pass runs after the
WFC, and it serves G4's Wang tiles too.

**Not taken.** A, zones as towns, needs little new code but leaves a strip between zones, fake
layers and no WFC-then-connect order. C, hand-written module sets per segment, saves only the
learner, which is built already. D, deferring, leaves G5 unverified, and every story gates the
release.

## 2026-12-19: the godot-rust licence notice (#459)

**Problem.** The pull request with the notice of where godot-rust's MPL-2.0 source can be obtained
waited on the owner's reading of its wording.

**Choice:** merge it after checking it against `Cargo.lock`. It only states facts (crate names,
version, licence, where the source is) and ships nothing; the owner reads it before a release
([questions.md](questions.md)).

**Not taken:** keeping it open until the owner reads it, which holds a finished change out of
`develop` for no gain, since nothing is released before that reading.

## 2026-12-20: how ground is worn by ice (#534)

**Problem.** A game wants mountains shaped by ice: U-shaped troughs, cirques, arêtes and hanging
valleys. Erode, Droplets and Talus are fluvial or thermal, and a trough drawn as a Field expression
reads as placed rather than worn.

**Choice: B,** two stages. An Uplift stage raises ground while rivers wear it by the stream power law
(Braun and Willett, 2013; Cordonnier and others, 2016), which gives a range whose valleys branch. A
Glacier stage then gathers snow above a snowline, runs it down those valleys as ice until it has
melted, and wears a trough under every column that carries ice. The trough's depth and width come
from measured landforms: they grow as the 0.36 power of the snowfield (Bahr and others, 1997), with a
flat-floored, near-parabolic section (Svensson, 1959). The ground is the lowest of the troughs, so
aretes, cirques and hanging tributaries follow from where the ice runs. Both run over a region and
keep Droplets' guarantees: any order, no seams, sampled, and coarse for the far ground.

**Not taken.** A, a recipe from existing stages: the issue's own finding is that shapes placed by
expression read as placed. C, the ice's flow and its sliding solved for the wear, which the Glacier
stage did first: with the walls' drag spread over a coupling length it widened a V valley's floor to
4 columns, but over a range with real valleys it cut narrow slots, and took 6 s where the troughs
take about 1 s. D, that flow solved in time as Cordonnier and others do: truer transients, but
explicit shallow-ice flow at 30 to 60 m columns needs time steps of about 10⁻⁴ years, millions per
region, and their solver is a trained network on a GPU. E, sediment laid down by the rivers and the
ice (moraines, valley fill): waits for a game that needs it, as #348 does. A snowline varying over
the map, a field rather than a height, waits for a pack that needs it.

## 2026-12-22: the planet's curvature is drawn, not generated (#535)

**Problem.** At 50 km the Earth's ground lies 171 m below a flat world's, so on a flat world far
mountains stand too tall and nothing ever sinks under the horizon.

**Choice: A,** the reference ground and water shaders drop each vertex by the square of its distance
from the camera over twice the planet's radius, which the node's `planet_radius` sets. The world, its
bodies and every height a game asks for stay flat. It is off by default, since a game's own ground
shader has to drop its vertices too. Water takes the value per instance, so the material a game
gives stays the one it can change while it is drawn.

**Not taken.** B, the drop as part of the meshes: every mesh would have to be built again as the
player moves. C, a world on a sphere: heights, gravity, physics and navigation would all have to
follow, for a look that shows only from afar. D, the drop for scattered things as well: they stand
within a few hundred metres, where it is millimetres; their far form ([#536]) takes it if it reaches
kilometres.

## 2026-12-22: a far ground whose resolution falls with distance (#535)

**Problem.** A view of 50 km needs columns of 8 m where the far ground begins and of 1 km at its end.
One coarse stage at one scale is too coarse near and has dozens of times too many vertices far away.

**Choice: B,** a quadtree over the chunks of several coarse stages (CDLOD, Strugar, 2009). A chunk is
drawn whole or replaced by the finer chunks over it, and the vertices of each level move onto the
next one's surface before the level ends. Which chunks are drawn, their meshes and where their
vertices move to are the library's, tested without an engine; an engine draws meshes it already
knows how to draw, and moves vertices with two lines in its ground shader.

**Not taken.** A, a geometry clipmap (nested rings that follow the camera, displaced on the GPU from
height textures): the fewest triangles, but its rings share no vertices with the chunks, so meeting
the near ground, colouring by category, and every engine's culling and shadows need a second way of
drawing the ground, in each engine. C, levels averaged from the finest stage (mips): a coarse level
would then need the whole finest one generated out to its reach, millions of columns, where a stage
of its own computes only its own. D, skirts and no movement, as the near ground's levels of detail
have: no crack, but a visible jump of a whole ridge line as a chunk is replaced.

The coarser levels need the reference ground material, or a shader with its `vertex()`: with vertex
colours or a material of a game's own they would crack where they meet. They take no cavity stage, so
the shading a Horizon stage gives the first level ends with it; the coarser levels get one when a view
shows it missing.

## 2026-12-22: forests that reach the horizon (#536)

**Problem.** Trees stand only within their stage's radius, a forest of a tree every 4 m has 62,500 a
square kilometre, and a view reaches 50 km. Beyond the radius a forest was bare ground.

**Choice: A,** trees with levels of detail out to a few hundred metres, drawn per block of chunks and
shrinking into the ground at the end of their reach, and from there the far ground itself risen by a
canopy's height on the categories a forest covers. The far ground's categories already say where the
woods are, at every level, so a pack needs no new stage and a game gives one height per category.

**Not taken.** B, impostors out to a few kilometres: they keep single trees recognisable between
200 m and 2 km, but need an atlas baked per kind, light that matches the mesh's, and still hundreds of
thousands of quads at 2 km. They can go between the two forms if a view shows the step from trees to
canopy too plainly. C, each kind's density as a coarse field, as the issue proposes: woods that thin
gradually would show it, but each pack would need its density written again at every coarse scale. D,
the canopy's height in the pack's far height: no code, but the far ground would stand above the near
ground where they meet, and everything else that reads the far height would read treetops. E, crossed
fades by dithering instead of shrinking: both forms are drawn while they fade, and the
Compatibility renderer shows the dither's pattern.

Only the hills and mountains presets have woods as a category. The islands' and the archipelago's
trees stand scattered, so they get no canopy.

## 2026-12-23: walls of more than one steepness (#534)

**Problem.** A range worn by rivers and ice measured like Sarek and still read as made: its troughs
were ribbons of one width between rims of one height, and the mountains preset's massifs stood on a
grid, one in the middle of each region.

**Choice: A,** rock of varying softness, as an optional field that scales an Uplift stage's wear, with
a rounder trough: its section rises by the cube of the distance from its middle, and a shoulder joins
it to the slope above. The preset also scales the distance from its region's edge by noise instead of
adding noise to it, so ranges bend, stand apart or miss, and lifts the snowline with its peaks, which
the ice otherwise saws down to one height. Its rock varies only from 0.7 to 1.6 times: from a third to
three times, seen in Godot, hard rock as wide as a mountain kept the smooth top it rose with and stood
as a dome.

**Not taken.** B, a steepness of the troughs' own walls that varies with the rock: tried, and it
changed almost nothing, since a trough meets the slope above before its walls reach their steepest. C,
rock in layers with dips and faults: benches and scarps, but it needs a volume of rock where a field
does; it waits for a pack that needs it. D, larger regions with several massifs each: the grid grows
coarser rather than going away, and a region's cost grows with its area.

## 2026-12-23: the Bevy example's audio crate (#195)

**Problem.** The sound and names example could not reverb a room: `bevy_kira_audio` had no effects or
buses when it was written, and `bevy_seedling`, the owner's choice of 2026-10-03, had no release for
Bevy 0.20. Both have changed.

**Choice: A,** `bevy_seedling` 0.9.0, as the owner chose. A room's sounds play into a bus of their
own, one reverb listens to that bus, and a wall muffles a sound with a low-pass filter. Its mix can be
rendered without a device, so the example's tests listen to it. The example works around a bug in it,
a bug in the audio engine under it, and two of its limits
([bevy-seedling.md](../research/bevy-seedling.md)). None is reported upstream: the owner decided on
2026-12-27 to wait and to have no contact with the project.

**Not taken.** B, `bevy_kira_audio` 0.27.1, whose channels can now play through a reverb: no crate to
change, but it has no low-pass filter per sound, so a wall could only shorten a sound's reach, and a
channel's effects are fixed when it is made.

[#536]: https://github.com/AntonTegnelov/wave_forge/issues/536

## 2026-12-27: where the screen saver lives (#498)

**Problem.** #498 asks for a new repository with a screen saver that places a city block by block.
The owner approved building it and asked whether it needs a repository of its own.

**Choice: an example here,** `examples/screensaver`. It builds on the city's models, the rasteriser
and the solve frames of `wfc-devtools`, which is not published, so CI here checks it against every
change to them. It is open source like the rest, and a window and a CPU picture are all it adds
(winit and softbuffer).

**Not taken.** A repository of its own would copy those parts or depend on an internal crate by a
pinned commit, and would need its own CI with a GPU stack. The games have their own repositories
because they are closed source, which this is not.

## 2026-12-28: where performance is measured (#39)

**Problem.** The stories' bars and five issues waited for runs on the owner's Windows desktop, a rule
from when the development container reached its GPU through a translated driver or not at all. Since
December it draws on a GTX 1080 through NVIDIA's own Vulkan driver. The owner decided on 2026-12-27
that the project benchmarks on its own, and that his desktop is measured rarely, perhaps as a gate
before the release. How was left to the run.

**Choice.**

- **The development machine is the reference machine.** The stories' bars are judged on it with their
  numbers unchanged. Its GPU is slower than the desktop's RTX 3070, so this is no easier.
- **One script for both machines,** `tools/measure.ps1`, which on the shared machine waits for the GPU
  to be idle and records what others used around each run. A conclusion takes three runs.
- **The desktop is measured once, as a step of the release checklist,** and nothing waits for it. It
  covers what Vulkan on Linux cannot show: Direct3D 12 and Windows.
- **#319 and #277 are closed on the development machine's numbers** (E90, E91, E99), though they were
  written for the desktop. What Direct3D 12 would add to #277 is part of the release's desktop run.
- **Another vendor's GPU and an integrated GPU** are asked of nobody. #39 and P5 stay open for
  whoever has one.

**Not taken.** Keeping the RTX 3070 as the reference and scaling the GTX 1080's numbers to it: the ratio
differs by workload, so a scaled number would be a guess. A second script in Bash for the container:
two lists of the same runs, which would drift apart. A desktop run every few months on a schedule: a
standing request the owner asked not to get. Dropping the desktop altogether: Direct3D 12 is
Godot's default on Windows, and nothing else here measures it.

## 2027-01-01: what bounds P1's slowest frame (#563)

**Problem.** P1 asks for no frame over 8 ms on the development machine. Three walks had frames of 11 to
37 ms. What the node and the solver did in them is now split: bodies and grounds over frames, and a
batch over short dispatches that Godot draws between. Frames over 8 ms are left: 10.6 to 16.8 ms on a
busy host and 7.0 to 12.8 on a quieter one (E104, E105).

**Choice.** #563 closes on the node's share. Streaming, the city's slowest frame is the same as
standing still with nothing to generate, 16.1 to 17.4 ms under load and 9 to 10 without, so what is
left is Godot drawing 81 chunks with shadows on a GTX 1080 beside other containers. The bar stays as it
is, and it is judged again by the release's desktop run.

**Not taken.** Raising the bar to what this machine draws: the story is about what generating costs a
player, and the desktop measured 8.4 to 10.0 ms before this (D27). Drawing less in the walk, by a shorter view
or no shadows, would pass the bar and measure something a game does not do. Splitting batches finer:
256 dispatches cost a batch another tenth and a streaming frame has nothing left to win.

## 2027-01-01: who splits its batches

**Problem.** Splitting a batch into dispatches lets an engine draw in between, and makes the batch a third
to three quarters slower (E104).

**Choice.** `SolverConfig::beside_rendering` is asked for, and Godot's nodes ask. The library's default,
a bake with the library alone and Bevy's plugin on Bevy's device solve in one dispatch: nothing draws
beside the first two, and in the third one queue runs the whole batch before the next frame either
way.

**Not taken.** Splitting always: slower bakes, and longer waits behind a batch in Bevy. An inspector
property: a choice nobody can make without measuring. A low-priority queue for the solver's device,
which changed nothing (E104). To switch, change `beside_rendering`'s two numbers or pass another
config where the nodes build their solver.
