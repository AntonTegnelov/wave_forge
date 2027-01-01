# Bevy plugin

What `wave_forge_bevy` gives a Bevy 0.20 app, as built. Why it is shaped this way is in
[engine-integration.md](../architecture/engine-integration.md). The crate tracks the Bevy release
that uses the library's wgpu version, because sharing Bevy's device needs both to agree.

## A streamed WFC world

`WaveForgePlugin` generates a world in chunks around every entity with a `GenerationFocus`, on the
GPU device Bevy renders with. Add it after the plugin that creates Bevy's renderer (`DefaultPlugins`,
or `RenderPlugin` alone), because the shared device exists only once that has run; the generator is
built in `Plugin::finish`.

| Constructor | Use |
|---|---|
| `WaveForgePlugin::new(ruleset, prior, settings)` | generate on Bevy's device |
| `WaveForgePlugin::from_rules(file, prior, settings)` | the same from a rule file, and insert `WaveForgeTiles` so systems can ask what each tile is |
| `WaveForgePlugin::on_own_device(ruleset, prior, settings)` | a device of its own, for a Bevy build on another wgpu version or to isolate generation from rendering |
| `.solver_config(config)` | how the GPU solver runs a region (`SolverConfig`); on a device of its own, `SolverConfig::beside_rendering()` lets frames in between the parts of a batch; a smaller `max_batch` makes each dispatch hold the device for less of a frame and fills the world more slowly. Which setting a game should use is measured by `examples/frame_times.rs` ([measuring.md](../guides/measuring.md)) |
| `.frozen(store)` | freeze the world: a chunk it evicts goes to the `FrozenStore` as it is and comes back from it rather than being generated, even after the rule set changes ([world.md](../architecture/world.md#regenerating-exactly)) |
| `.warm(radius)` | compile every kernel a focus of up to `radius` can dispatch, repairs included, while the plugin builds, instead of at the first dispatch |
| `WaveForgeSolverPlugin::new(ruleset, prior, settings, solver)` | generate on a solver the game built: another backend, or the CPU reference in a test |

**Settings** (`WaveForgeSettings`): `seed`; `extent`, the world in chunks, which carries the chunk
shape; `halo`; `repair`, a `RepairPolicy`; `cell_size` in Bevy's units; `evict_margin`, chunks
beyond a focus's radius plus this are dropped (keep it at one or more, because a request reaches one
chunk beyond its radius). It also converts between spaces: `chunk_at`, `translation_of`,
`cell_translation`, `chunk_size`.

**Components, resources and messages:**

- `GenerationFocus`, a component: generate around this entity, within its radius.
- `WaveForgeWorld<S>`, a resource: `chunk(coord)`, `chunk_hash(coord)`, a 64-bit hash of its tiles
  ([packs.md](packs.md#hashes)), `is_idle`, `pending_chunks`, `import(chunk)`,
  which puts a chunk's tiles in place of what was generated there, another peer's say, and the next
  frame reports it as `ChunkUpdated`, and from a module
  set's `surface`, `indoor` and `sounds` ([godot.md](godot.md#sound-and-surfaces) has what they
  mean): `surface_at(translation, tiles)`, what walkers stand on at a point, for footsteps, and
  `region_tags(coord, tiles)`, a chunk's `interiors` (boxes of indoor cells) and `emitters` (sounds
  at points) in Bevy's world. A game gives them to its own audio crate; the plugin depends on none
  ([Sound and names](#sound-and-names) shows one mapping).
  `proxy_levels(coord, tiles, colour, detail, begin)` gives a chunk's far stand-in
  ([Far proxies](#far-proxies)).
- `WaveForgeTiles`, a resource: the rule file, and `rotation_of(tile)`.
- `ChunkUpdated`, `ChunkFailed`, `ChunkEvicted`: messages per chunk.
- `WaveForgeSystems`: the system set, to order a game's systems around the plugin's.

The plugin asks for new chunks, starts batches and collects results in two systems per frame, and
nothing blocks.

On Windows, stay on Vulkan, which wgpu tries first and so Bevy picks where the driver has it. On
Direct3D 12 (`WGPU_BACKEND=dx12`) Bevy's frames stall even with nothing generating: on the same RTX
3070, the slowest in a hundred took 13 to 25 ms or more, and on Vulkan 3 ms. wgpu alone draws a like scene evenly on both, so the stalls come from how Bevy drives
Direct3D 12 and not from the solver, whichever device it runs on
([measurements.md](../research/measurements.md) D29 to D31,
[#318](https://github.com/AntonTegnelov/wave_forge/issues/318)).

## Packs of stages

`WaveForgeStagesPlugin::new(targets, settings, build)` runs a pack of stages
([packs.md](packs.md)) on a thread of its own through `StageWorker`. `build` is a closure that makes
the `Runtime` on that thread. Solve and [Wfc](packs.md#wfc) stages need a town solver, given with
`Runtime::with_towns`, which builds its GPU device there: a device of its own, not Bevy's. Whether
towns should share Bevy's device is the same measurement as the solver's
([#39](https://github.com/AntonTegnelov/wave_forge/issues/39)). A Region stage's job is registered
there too, with `Runtime::with_region_job`. To sample a stage, read an atlas or locate a site
without chunks, a game builds a `Runtime` of the same pack and seed and calls `sample`, `atlas` or
`locate` on it, on any thread.

`WaveForgeStagesPlugin::play(targets, settings, pack, store)` plays instead a world
`Runtime::run_world` wrote to `store` ahead of time
([packs.md](packs.md#a-whole-world-ahead-of-time)): the targets' chunks come from the store, no
stage runs, and the plugin builds the ground, surfaces and entities from them as it does from
generated ones. A chunk the store lacks, or an edit, stops the stages with a failure.

`WaveForgeStages::nav_source(chunk, in_world, border, cell_height)` gives what a game's navigation
crate bakes a chunk's navigation mesh from, as `wave_forge::surface_nav_source` gathers it: the
triangles of the chunk's ground and volume surface and of its neighbours', out to `border`, in
Bevy's world, with bounds on a whole `cell_height` so neighbouring meshes meet. `in_world` says
which chunks the world holds, all of them without the pack's bound. The plugin bakes no navigation
itself, and holds no shapes for a town's modules: a game adds its towns' collider shapes with
`InstanceSet::placed`.

- `StagesSettings`: `chunk`, columns per chunk as the runtime was built with, and `cell_size`.
- `WaveForgeStages`, a resource: `field`, `categories`, `curves`, `sites`, `tiles`, `points` and `stamps` per stage and chunk, `product_hash` per stage and chunk and `chunk_hash` per chunk ([packs.md](packs.md#hashes)), `timings()` per stage,
  `translation_of(point)` and `transform_of(point)` (turned, leant and scaled) in Bevy's world,
  `stamp_transform(stamp)`, where a scene of an assembled piece goes
  ([packs.md](packs.md#assemble)), and
  `failure()`. `set_facts(facts)` and `focus(table,
  id)` hand the stages new tables of facts and a focused row ([packs.md](packs.md#tables-of-facts)):
  a game keeps its own `Facts`, gives it rows, and hands a copy here; the runtime `build` makes is
  given its first facts and focus there. `give_painting(name, painting)` gives the Painted and Wang
  stages that read `name` a map the game paints or a sheet of tiles ([packs.md](packs.md#painted)), which `build` can give its
  runtime first too. A location's `Site::name()` is a translation key with
  arguments ([packs.md](packs.md#locations)), for a game's localisation, a Fluent bundle say
  ([Sound and names](#sound-and-names)). The
  pack's water is the game's own `Pack::water()` ([packs.md](packs.md#water)). A frozen stage's
  store is given where the runtime is built, `Runtime::with_store`, in the plugin's `build` closure
  ([packs.md](packs.md#persistence-and-saves)). Dropping the resource, as the app ends, waits for
  the stages' thread, so the runtime's devices are gone before the process exits.
- `StageReady { stage, chunk }`, `StageDropped { stage, chunk }`, `StagesFailed(reason)`: messages.
- `WaveForgeStagesSystems`: the system set.
- `WaveForgeStages::set_edits(edits)` hands the stages the player's edits
  ([packs.md](packs.md#edits)). `request_save()` asks for a save, which arrives as a
  `StagesSaved(save)` message, and `load(save)` brings a world back from one
  ([packs.md](packs.md#persistence-and-saves)).
- `StagePlacements`, a resource: `StagePlacements::default().bind(kind, |entity| ...)` binds a
  kind, a Scatter, Embed, Deposit or Spawn point's kind or an Assemble piece's or Cave room's name,
  to what its entities hold: a `SceneRoot` of a glTF scene, a mesh and a material, anything. Every point or piece of a bound kind
  in a chunk that arrives gets an entity with its `Transform` (`transform_of` or `stamp_transform`)
  and a `Placed { stage, chunk, id }` component, announced by an `InstanceSpawned { entity, placed }`
  message, and despawned when its chunk is dropped. A piece overlapping several chunks gets one
  entity, from the chunk holding its footprint's centre. Binding a kind again adds a variant: a
  point takes the binding its `variant` names, counting round the bindings again past the last
  ([packs.md](packs.md#scatter)), so a game's own models bind as variants as any do. A point's
  entity also gets a `MeshTag` of its look (`Point::look`), which the vegetation shader reads
  ([Wind](#wind)). Insert it before the stages it binds arrive.
- `.with_ground_materials(stage)` gives the ground the categories of a Rules, Nearest, Painted,
  Wfc, Wang or Area stage as materials ([Ground materials](#ground-materials)); `WaveForgeStages::ground_materials(chunk)`
  gives them per ground vertex, and `settings()` how chunks and cells sit in Bevy's world.
- `.with_radius(stage, radius)` generates one target within a radius of its own around every
  `GenerationFocus`, the others keeping each focus's radius.
- `.with_far_ground(stage, scale)` builds a far ground beyond the ground from a coarse field stage
  of that scale ([packs.md](packs.md#far-ground)), on square chunks only, one mesh per coarse chunk.
  Give the stage a radius of its own with `.with_radius`; the plugin panics when built without.
  `FarGroundReady` announces a chunk to draw, again whenever ground comes or goes on or beside it,
  and `FarGroundDropped` one to take away, both by a `FarChunk`, its level and the chunk of that
  level's stage: `far_ground_mesh(stages, at)` makes the chunk's mesh to spawn at
  `far_ground_corner(at)`, and `WaveForgeStages::far_ground(at)` gives what it is made of.
  `.with_far_ground_materials(stage)` after it names a Rules stage at the same scale with the same
  radius, which the chunks then wait for, and `materials::far_ground_material(stages, at,
  palette_index, base, palette, images)` draws a chunk by it as the near ground is drawn: its
  categories per vertex of its grid of coarse columns, each mapped by `palette_index` to a colour of
  the near ground's palette (by category name, as the Godot node maps them), so the near ground's
  ramps and reliefs serve it too, its cells the coarse columns and the noise breaking its borders
  as coarse ([Ground materials](#ground-materials)). `materials::far_ground_channels(stages, at,
  cavity)` gives it channels to set as `extension.channels`: each vertex's cavity the value of
  `cavity`, a field stage at the same scale and radius, under it, a Horizon stage over the far
  height say ([packs.md](packs.md#horizon)), so its valleys darken as the near ground's hollows do
  (as Godot's `far_ground_cavity_stage`). A game that colours the mesh's vertices itself gives
  `wave_forge::far_ground_categories` the far ground and `far_ground_categories(at)`.
- `.with_far_ground` again adds a coarser level beyond the last, so the ground coarsens with
  distance and reaches tens of kilometres ([Far ground in levels](#far-ground-in-levels)).
- `.with_ground(stage)` builds each chunk's ground from a field stage once the fields around it
  have arrived ([packs.md](packs.md#ground)): `WaveForgeStages::ground(chunk)` returns the
  `GroundMesh`, relative to `chunk_corner(chunk)`, `GroundReady(chunk)` and `GroundDropped(chunk)`
  announce it, again when a field or material around it is generated again after a raise,
  `ground_mesh(&ground)` turns it into a Bevy `Mesh` at full detail, skirt included,
  or `ground_levels` into one per level of detail ([Ground levels of detail](#ground-levels-of-detail)),
  and its `heights` are the grid a physics crate's height-field collider takes (the plugin depends
  on no physics crate). `WaveForgeStages::ground_height(translation)` gives the height of the
  ground's surface above a point, what a game stands a player or an object on; without a ground,
  the highest point of the volume's surface there (`volume_height`, [packs.md](packs.md#volume)).
- `.with_volume(stage)` builds each chunk's surface from a Volume or Carve stage at scale 1 once the volumes
  around it have arrived ([packs.md](packs.md#volume)): `WaveForgeStages::surface(chunk)` returns the
  `VolumeMesh`, relative to `chunk_corner(chunk)`, `VolumeReady(chunk)` and `VolumeDropped(chunk)`
  announce it, `surface_mesh(&surface)` turns it into a Bevy `Mesh`, and its positions and indices
  are what a physics crate's trimesh collider takes, since a height field cannot hold an overhang.
  `WaveForgeStages::volume(stage, chunk)` gives a chunk's values. A player digs with
  `Edit::Dig` and `Edit::Fill` through `set_edits` ([packs.md](packs.md#edits)); every surface that
  reads a volume dropped for it is dropped with `VolumeDropped` and built again. For a stage with materials,
  `materials::coloured_surface_mesh(&surface, &palette)` makes the mesh with each vertex in its
  material's colour, which a `StandardMaterial` multiplies its base colour by.
- `.with_fluid(stage)` builds a fluid's surface from a Volume, Carve or Aquifer stage at scale 1 the
  same way, the water and lava of an [Aquifer](packs.md#aquifer) stage say:
  `WaveForgeStages::fluid(chunk)` returns it, and `FluidReady(chunk)` and `FluidDropped(chunk)`
  announce it. A game draws it with `coloured_surface_mesh` and a palette whose alphas are each
  fluid's opacity, under a `StandardMaterial` with `AlphaMode::Blend`, and gives it no collider.
- A pack's noises are given where the runtime is built, `Runtime::with_noise(name, config)`. The
  plugin registers `NoiseConfig` for reflection, so a game edits one as it edits its own
  components.

The plugin asks for the chunks around every `GenerationFocus`, drains the worker each frame and
sends a message per product.

## Checking it

`wave_forge_bevy/tests/` runs headless apps with the real `DefaultPlugins`: a city generated on
Bevy's device matches what the library generates on a device of its own, and a small pack's
products arrive as messages equal to what the runtime generates, placed where the lattice puts
them and dropped when the focus moves away, and its ground equals the library's for the same
fields. New facts drop the stages that read them and regenerate them with the new rows. See [testing.md](../guides/testing.md).

## First look

Bevy has no sun or sky of its own, and the plugin owns no lighting: a world drawn with no
`DirectionalLight` shows only the flat ambient light. The stages plugin warns once, when the first
ground or volume surface arrives, if no `DirectionalLight` exists. The `first_look` example draws
the hills preset under a sun with shadows and an `Atmosphere` for the sky, which is the setup a game
copies:

```text
cargo run -p wave_forge_bevy --release --example first_look
```

## Sound and names

`wave_forge_bevy/examples/sound_and_names.rs` is the mapping a game writes from region tags and
place names to `bevy_seedling` and Fluent, neither of which the plugin depends on.

- Each of a chunk's emitters becomes a looped `SamplePlayer` at its place, for its key, spawned on
  `ChunkUpdated` and despawned on `ChunkEvicted` or when the chunk is generated again. The example
  also gives each chunk's first room a hum. A pool plays at most 32 sounds at a time by default and
  drops the rest for good, looped ones too, so a game with a sound in every room chooses the nearest.
- A sound in a room plays in a `SamplerPool` of the rooms' own, whose bus goes on to
  `bevy_seedling`'s `SoundEffectsBus` and to one `FreeverbNode` beside it, so rooms ring and a game
  sets their volume or effects in one place. A sound outdoors plays in `bevy_seedling`'s
  `SpatialPool`, dry. For rooms that sound different, a hall and a cave say, give each kind a bus and
  a reverb: reverbs are dear, so not one per room.
- A sound on the other side of a wall from the listener, one indoors and the other not, is muffled:
  its `SpatialBasicNode` takes away what lies above 400 Hz.
- Four things of `bevy_seedling` 0.9.0 to know, which the example works around
  ([bevy-seedling.md](../research/bevy-seedling.md) has the cause of each and whether it is a bug):
  - `EffectsQuery::get_effect_mut` fails for a sound with more than one effect, which every sound in
    `SpatialPool` has; the example finds a sound's effect by its `EffectOf`.
  - Without an audio output, starting the stream fails a system, which ends the app under Bevy's
    default error handler, and a sound played after that panics. The example logs errors instead, and
    its sound systems run only once the `SampleRate` resource exists.
  - Only loaded files are resampled; the example makes its tones at the output's `SampleRate`.
  - An `InterleavedResourceF32` falls silent after its first block, unless it has two channels and
    plays into at least two: a bug of `firewheel-core` 0.15.0 underneath. The example gives its
    generated tones as a list of channels.
- A location's `Site::name()` is formatted by a thread-safe Fluent bundle
  (`fluent::concurrent::FluentBundle`, so it can be a resource) from its key and arguments, the
  isolation marks off, and a key without a translation falls back to the key.

`bevy_seedling` links ALSA on Linux, so building the example there needs `libasound2-dev`, as
the Bevy CI job installs. Its tests run with `cargo test`; running it needs a compute device, and
without an audio output it logs an error and plays nothing.

## Far proxies

`WaveForgeWorld::proxy_levels(coord, &tiles, colour, detail, begin)` gives a generated chunk's far
stand-in, the library's `proxy_mesh`, as one `ProxyLevelMesh` per level: its `cells`, a `mesh` of
boxes whose vertex colours come from `colour`, each module's colour seen from afar (a module
without one is left out), and the `VisibilityRange` it is drawn in. The finest level is drawn from
`begin` on and each coarser one from where its error spans `detail`'s pixels
([Ground levels of detail](#ground-levels-of-detail) has the rule); each goes on an entity of its
own at the chunk's corner, `settings().translation_of(coord)`, with a `StandardMaterial`, which
draws the colours. A game ends its own drawing of the chunk at `begin` with a `VisibilityRange`, so
the chunk costs one draw call from there on where its modules cost one per module. An empty list
means the chunk has nothing to stand in for.

## Ground levels of detail

`ground_levels(&ground, detail)` gives a chunk's ground as one `GroundLevelMesh` per level of detail
([packs.md](packs.md#ground)): its `step`, a `mesh` with the full positions and normals and the
level's triangles, skirt included, and the abrupt `VisibilityRange` it is drawn in, measured from
the centre of the mesh's bounds. Each goes on an entity of its own at the chunk's corner.
`LevelDetail { pixels, height, fov }` (in `wave_forge_bevy::levels`) says how many pixels a level's
error may span in a viewport `height` pixels tall under a vertical field of view of `fov` radians: a
coarser level is drawn from where its error spans that many pixels, pushed out by half the diagonal
of the chunk's bounds so no point of the chunk is nearer, and a level's error counts as at least
every finer level's. A level no distance would draw is left out. Bevy chooses no mesh's level on its
own, so a game that wants the levels spawns these instead of `ground_mesh`.

## Far ground in levels

Several coarse stages, each a whole multiple of the scale of the one before it, make one far ground
([packs.md](packs.md#far-ground)), laid around the first `GenerationFocus`:

```rust
WaveForgeStagesPlugin::new(&["height", "far8", "far8_surface", "far16", "far16_surface"], settings, build)
    .with_ground("height")
    .with_far_ground("far8", 8).with_far_ground_materials("far8_surface")
    .with_far_ground("far16", 16).with_far_ground_materials("far16_surface")
    // and a radius for each of the four, the same for a level's two stages
```

The plugin panics when built if the levels leave no room between them, and says what radius would.
The messages keep every place under one level: a chunk that others take the place of is dropped in
the frame they are ready.

Each level's vertices move onto the next one's surface before the level ends, so nothing jumps and
no crack opens. `far_ground_material` does it from two things a game keeps up:

- **`GroundView`**, a resource with the player's place on the ground plane (`focus`), a chunk's
  width (`span`) and the planet's radius, set every frame. One buffer holds it for every material, so
  it costs the same however much ground is drawn.
- **Bounds.** Spawn the chunk with `far_ground_bounds(stages, at, planet_radius)` and Bevy's
  `NoAutoAabb`, or it is culled by where its vertices were before they moved.

`GroundView::planet_radius` curves the ground, the far ground and the water away from the player, so
distant land sinks under the horizon: 0, the default, is a flat world, and 7 320 000 m has the
Earth's look, more than its 6 371 000 because air bends light along the ground. Only what is drawn
moves, by 7 mm at 320 m and 171 m at 50 km. On a planet of a few kilometres the near
ground and the water sink by metres too: widen their entities' `Aabb` down by the same square of the
distance over twice the radius, or Bevy culls them by where they stood.

## Water

`WaveForgeStagesPlugin::with_water(stage)` gives the ground its lakes and rivers from a field stage
holding the water's level at the ground's scale ([packs.md](packs.md#water-surfaces)), as Godot's
`water_stage` does: a chunk's ground also waits for it, generated one chunk beyond the ground with
`.with_radius`, and `WaveForgeStages::water(chunk)` gives the chunk's `WaterMesh`, built with the
ground and dropped with it, with no triangles where the chunk has no water. `water_mesh(water)` makes
a Bevy mesh of it to spawn at `chunk_corner(chunk)`, each vertex's depth over the ground in its
first UV's x. `water_material()` gives the reference water material, a blended `StandardMaterial`
whose `WaterLook` tints the water from `shallow_colour` to `deep_colour` and from `opacity.x` to
`opacity.y` over `clarity` world units of depth and fades it in over `shore`, as Godot's reference
water shader does; a game may draw it with a material of its own. With a ground material stage,
the ground's wetness channel also takes the water's banks, wet out to two columns from the water
(`wave_forge::water_banks`), and a chunk's ground waits for the water of the chunks around it.
The plugin draws no sea plane of its own and passes no sea to `water_surface`: a water stage that
holds the sea's level, a constant field at the pack's water level say, draws the sea within the
ground's radius as this water, tinted by its depth and fading in at the shore, and a game covers the
sea beyond with a plane of its own.

## Ambience

`WaveForgeStages::ambience(chunk, pack.ambience())` gives the sounds the terrain makes in a chunk,
as the pack declares them ([packs.md](packs.md#ambience)): an `Emitter` each with its position in
Bevy's world, its key and its volume from 0 to 1. The plugin does not keep the pack, so the game
hands its ambience in; it is `None` until the curves and fields it reads have arrived, one chunk
beyond the chunk. A game plays them as it plays a module set's emitters, mapping the keys to its
sounds and the volume to the emitter's.

## Ground materials

`WaveForgeMaterialsPlugin`, which a game that renders adds after Bevy's own plugins, registers the
reference materials and embeds their WESL shaders. `GroundMaterial` is an `ExtendedMaterial` over
`StandardMaterial`: everything but the base colour is the `StandardMaterial`'s, and the base colour
comes from the chunk's materials. `ground_material(stages, chunk, base, palette, images)` makes a
chunk's, once its ground is built with materials, and `ground_material_of(mesh, ids, corner, cell,
base, palette, images)` makes one for a ground built some other way. Its id image holds a texel per
ground vertex, the category / 255 in red; `palette_image(colours)` makes the 256 by 1 palette,
categories past the colours given taking colours of their own. The fragment shader is the Godot
reference ground shader's ([godot.md](godot.md#ground-and-colliders)): materials meeting along a
noise-broken line and each material's micro-height, rock on steep ground, a broad colour variation
and the micro-height's bump and grain near the camera, then Bevy's lighting, or none for an unlit
base. Its `look`, a `GroundLook`, holds the
Godot shader's parameters under the same names; `GroundLook::default()` is what both makers give,
and `GroundLook::flat()` the palette's colours alone, blended between the vertices. A chunk's ground reads the materials of the
chunks beyond its far edges, so the material stage has to be generated one chunk beyond the ground,
with `.with_radius` say.

`WaveForgeStagesPlugin::with_ground_cavity(stage)`, `with_ground_wetness(stage)` and
`with_ground_cover(stage)` give the ground channels from field stages, as Godot's
`ground_cavity_stage`, `ground_wetness_stage` and `ground_cover_stage` do
([godot.md](godot.md#ground-and-colliders)): a chunk's ground waits for them too, generated one
chunk beyond it as the materials are, and `WaveForgeStages::ground_channels(chunk)` gives them per
vertex, cavity, wetness and cover. `ground_material` puts them in `GroundMaterials::channels`, a
texture `ground_channels_image(size, channels)` makes of four floats a texel, the fourth unused,
since a texture has no format of three; a ground built some other way sets that field itself, and
without channels it is a single texel of zeros. `GroundLook`'s `cavity_darkening`, `wet_darkening`
and `wet_roughness` say how far they darken and smooth the ground, and `cover_tint` and
`cover_colour` how far covered ground tints toward the grass, coming in where the grass fades out
([Grass](#grass)), so the ground is as it is where the blades stand; without a fade nothing is
tinted.

`GroundMaterials::layout` says where a mesh's first vertex stands from `grid`'s corner, in cells,
and how many fine cells wide one of its cells is: `GroundMaterials::NEAR_LAYOUT` for a chunk's
ground, and `far_ground_material`'s for the far ground, whose cells are coarse columns.

`GroundMaterials::relief` gives each palette colour a micro-height, as Godot's `ground_relief`
does ([godot.md](godot.md#ground-and-colliders)): `relief_image(reliefs)` makes it from a
`wave_forge::GroundRelief` per colour by index, how much of it is pebbles, cracks and tufts and how
wide one feature is, colours past the reliefs given taking `GroundRelief::DEFAULT`, fine tufts.
Both makers give every colour the default. `GroundLook::relief_blend` says how far the
micro-heights move the line where materials meet; `GroundLook::flat()` sets it to zero.

`GroundMaterials::ramps` gives each palette colour a ramp, as Godot's `ground_ramp_colours` and
`ground_ramp_drivers` do ([godot.md](godot.md#ground-and-colliders)): `ramp_image(ramps)` makes it
from a `GroundRamp` per colour by index, the colour it runs toward and a `Vec4` of how far the
ground's height (0 to 1 over `GroundLook::ramp_heights`), slope, cavity and wetness each move it,
from -1 to 1. Both makers give a single texel of zeros, no ramp; a game sets the field, one image
shared by every chunk.

`GroundMaterials::texture_layers` draws palette colours with texture sets instead, as Godot's
`ground_texture_layers` does ([godot.md](godot.md#ground-and-colliders)): `texture_layer_image(layers)`
makes it from an `Option<u8>` per colour by index, the layer of the set it is drawn with, or none
for its colour, as for a colour past the layers given. The sets are layers of two 2D arrays a game
loads, a KTX2 array with mipmaps say, with a repeating sampler: `albedo_height`, the colour in an
sRGB format with the height in alpha, and `normal_roughness`, the OpenGL normal with the roughness
in alpha. The plugin's own sets ship with the Godot addon, from ambientCG's CC0 sources a game can
load as well. Both makers give no layers and `no_texture_sets()`, a one-texel array, so a game sets
all three fields, one image each shared by every chunk; `far_ground_material` always draws colours,
so a game gives a textured colour its set's mean colour in the palette, which the far ground and
the grass draw it in, and which a ramp's tint of the set is measured against. `GroundLook`'s `texture_size`, `texture_normal` and `texture_roughness` are
the Godot shader's. The shader samples the sets with explicit derivatives, taken before the
per-material branch, since WGSL samples with implicit ones only in uniform control flow.

## Grass

`GrassMaterial` is an `ExtendedMaterial` over `StandardMaterial` with a vertex shader of its own.
Every chunk draws the same mesh, `grass_mesh(columns, per_column)`: `per_column` blades for each
column, each a triangle carrying nothing but its index, in its second UV channel.
`grass_material(stages, chunk, cover, per_column, base, images)` makes a chunk's, once its ground
is built and `cover`, a field stage's product for the chunk, has arrived; `grass_material_of(mesh,
cover, cell, per_column, base, images)` makes one for a ground built some other way. It holds the
ground's height per vertex (one float each) and the cover per column (one byte each) as images. The
grass shader gives blade *b* its column and its rank in it, a hashed place, and shows it only where
a hash is below the column's cover; it stands on the ground's heights, blended between vertices,
and sways in the wind. As the Godot shader does ([godot.md](godot.md#grass)), it grows the blades in
clumps of one height, lean and colour between healthy and dry (`settings.clump`, `dry_colour`),
rounds their normals, widens a blade seen edge-on, and thins them with distance from the camera,
a column's first by rank, each wider (`settings.thinning`, `wave_forge::GrassThinning::REFERENCE`
by default). `GrassMaterials::take_ground_colours(&ground)` gives the blades' bases the colours of
the chunk's ground material, its material per vertex and its palette. A chunk far away needs fewer
blades: `wave_forge::grass_blades_needed(chunk, camera, room, span, thinning, per_column)` says
how many while the camera stays within `room` of `camera`, and an app draws it from a `grass_mesh`
of that many per column with `GrassMaterials::draw_blades(blades)`, the same blades, a column's
first, at less cost, choosing again once the camera has moved farther. Blades shrink away where the `GrassFade` resource says: by how
many chunks they lie from `focus` along the farther axis, between `band.x` and `band.y`, so the fade
follows the square of chunks that have grass wherever the camera is. An app that gives grass to the
chunks within `radius` of the player's sets it to `GrassFade::of_radius(radius, chunk, span)` when
the player's chunk changes, as the Godot node does with `grass_radius`; the plugin hands it to
every grass material and to every ground material's `cover_fade`, so the grass thins out before
its edge and the ground beyond takes its colour. By default it is farther than any view. A blade is drawn from both sides, casts
no shadow and has no prepass.

The shader moves the blades far from where the mesh has them, so a chunk's grass needs the bounds
`grass_bounds(stages, chunk)` gives, or `grass_bounds_of(mesh, cell)`: an `Aabb` over the chunk and
its heights, and `NoAutoAabb`. Both go on the grass's entity, since without `NoAutoAabb` Bevy
replaces the bounds with the mesh's own whenever the entity's mesh changes, and culls the chunk's
grass wherever the chunk's corner is out of view.

## Wind

The `Wind` resource is a `Vec4`: a direction along x and z, a strength in world units at a blade's
or a plant's tip, and a speed. It blows gently along +x unless a game sets it. A change reaches
every grass and vegetation material in the next frame, and a material added later gets the wind as
it is.

`VegetationMaterial` is an `ExtendedMaterial` over `StandardMaterial` whose vertex shader bends a
plant's mesh in the wind, after GPU Gems 3, chapter 16, while the `StandardMaterial` gives its
looks. `vegetation_material(base, bend_height, flutter)` makes one. It leans the plant downwind,
more the higher up a vertex is (fully at `bend_height`, in the mesh's own units) and the less stiff
the plant, keeping each vertex's distance from the root, and flutters its outer parts out from the
plant's axis by `flutter`. A plant's phase in the wind is hashed from where it stands, and its
stiffness is its scale, so every plant's top sways by about the wind's strength in world units, a
larger plant leaning less, and no two move alike. The same vertex shader runs in the prepass, so
depth, shadows and motion vectors follow the swaying plant; that is why the flutter goes out from
the axis rather than along the normals, which Bevy's prepass has only when a normal prepass runs.
A plant's mesh stands on its origin with +y up, and is neither skinned nor morphed. Its fragment
shader varies the plant's colour by the look in its `MeshTag`, as the Godot shader does: brighter
and warmer or darker and cooler by its random, as far as `settings.look.x` (0.15), and toward
`settings.dry_albedo`, a measured dry grass, by its first appearance value, as far as
`settings.look.y` (0.6).
