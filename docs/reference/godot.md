# Godot extension

What `wave_forge_godot` gives a Godot 4.8 project, as built. Why it is shaped this way is in
[engine-integration.md](../architecture/engine-integration.md). Every item below also shows in
Godot's own help and tooltips, generated from the doc comments in `wave_forge_godot/src/`.

The extension adds two nodes. `WaveForgeWorld` streams one WFC world, the infinite city of the MVP.
`WaveForgeStages` generates a pack of stages ([packs.md](packs.md)). Both generate on a thread of
their own, with a GPU device of their own, so nothing on Godot's thread waits for the device and the
extension needs none of godot-rust's thread-safety features.

## Getting started

On Linux, with Godot 4.8 and Rust (<https://rustup.rs>; `rust-toolchain.toml` pins the version):

1. Make a Godot 4.8 project in Godot's project manager, if you have none.
2. From the repository root, run `bash wave_forge_godot/install.sh <your project folder> release`.
   It builds the extension, which takes a few minutes the first time, and copies into the project
   the library (`bin/`), the `wave_forge.gdextension` that loads it, and the Wave Forge addon
   (`addons/wave_forge`, with its presets and nature kit).
3. Open the project and turn the addon on in Project Settings, Plugins. The Wave Forge dock
   appears.
4. Add a `WaveForgeStages` node to a 3D scene and select it: a node with nothing set takes the
   default preset, islands. Pick another in the dock's Preset list.
5. Add a camera, and press the node's "Add sun and sky" in the inspector if the scene has no light.
   Press play: the world generates around the camera, which the node follows.

The node lists what is missing in the scene tree's warnings: a sun or sky, or Jolt Physics, which
the bodies it builds need (Project Settings, Physics, 3D, Physics Engine). A game script hears of
the world through `stage_ready` and reads `stats()`. godot-rust's start-up line names API 4.7: that is
the API its bindings were generated from, the newest godot-rust has, while the extension itself asks
for Godot 4.8 (`compatibility_minimum`) ([#271](https://github.com/AntonTegnelov/wave_forge/issues/271)).

## WaveForgeWorld

### Properties

| Group | Property | Meaning |
|---|---|---|
| Rules | `rules_file` | a rule file (tile set or module set) to load on start |
| | `start_on_ready` | load `rules_file` and start when the node enters the tree |
| World | `seed` | every choice derives from it |
| | `chunk_cells` | cells per chunk, along the lattice's axes (x and y across the ground, z up) |
| | `cell_size` | one cell in Godot's world units, along Godot's axes |
| | `world_chunks` | the world's size in chunks along each lattice axis; 0 is unbounded |
| Streaming | `view_radius` | chunks kept generated around the followed position |
| | `follow_camera` | follow the viewport's current camera each frame while the game runs (the default), so a world generates around the player with no code; a script that calls `follow` takes over, turning it off. A game that follows from a script turns it off in the scene, or the world generates around the camera until the script's first `follow` |
| | `evict_margin` | chunks further than `view_radius` plus this are dropped |
| Physics | `collider_radius` | chunks around the player that get colliders |
| Navigation | `navigation_radius` | chunks around the player that get navigation meshes |
| | `navigation_template` | the `NavigationMesh` settings chunks are baked with |
| Audio | `audio_radius` | chunks around the player that sound ([Sound and surfaces](#sound-and-surfaces)); below zero, none |
| | `sounds` | the stream each sound key plays, a `Dictionary[StringName, AudioStream]` ([Typed maps](#typed-maps)) |
| | `interior_reverb_bus` | the audio bus interiors reverb the sounds inside them on; empty for none |
| | `interior_audio_bus` | the audio bus sounds inside interiors play on instead of their own; empty for none, and with both empty, no interiors |
| | `emitter_bus` | the audio bus the emitters' players play on, for the game's own volume and effects; empty for the master bus. An interior with `interior_audio_bus` set still reroutes the emitters inside it |
| | `emitter_max_distance` | how far an emitter is heard, in the world's units, as `AudioStreamPlayer3D.max_distance`; zero, the default, for no limit, so every emitter within `audio_radius` is heard |
| | `emitter_unit_size` | how fast an emitter fades with distance, as `AudioStreamPlayer3D.unit_size`; 10, Godot's default |
| Occlusion | `occluder_radius` | chunks around the player that get occluders of their solid cells ([Occlusion](#occlusion)); below zero, none |
| Far | `proxy_distance` | from this distance on, each generated chunk is drawn as its far proxy ([Far proxies](#far-proxies)); below zero, never |
| | `proxy_colours` | each module's colour seen from afar, a `Dictionary[StringName, Color]` of module names ([Typed maps](#typed-maps)); a module without one is left out |
| Advanced | `halo` | the first parity's halo, in cells |
| | `warm_kernels` | compile the kernels a run needs when generation starts |
| | `kernel_cache` | where compiled GPU kernels are kept across runs (default `user://wave_forge/kernels`, shared with `WaveForgeStages`), so a world started at boot compiles them once per machine rather than on every launch; each kernel has a file of its own, so worlds, stage nodes and processes sharing it never overwrite each other's; empty keeps none. wgpu caches pipelines on Vulkan only, so on Direct3D 12 or Metal it keeps nothing. A cache the driver fails on, one an older driver wrote that it does not refuse, stops generation with an error that says so and is deleted, so the next start compiles afresh |
| | `frozen_directory` | freezes the world: where the chunks it evicts are kept as they are, a file each, and come back from rather than being generated, even after the rule set changes ([world.md](../architecture/world.md#regenerating-exactly)); `user://` paths are resolved, and the game keeps the directory with its saves. Empty generates an evicted chunk again, tile for tile |

### Functions

- **Starting:** `load_rules(text)`, `start()`, `is_generating()`.
- **A kit's rules:** `WaveForgeWorld.propose_module_set(library, cell_size)`, a static function,
  proposes a module set from a `MeshLibrary`: a module per item, whose faces get connectors from the
  shapes of the item's mesh on them, taken as a `GridMap` centres it in cells of `cell_size`
  ([constraints.md](../architecture/constraints.md#what-adjacency-can-express)). It returns the set
  as text for `load_rules`, for an artist to confirm, rename and mark walkable first. The proposal
  has the modules the kit has and no more: a kit whose walls have no corner or end piece gives
  worlds with chunks that cannot be placed ([world.md](../architecture/world.md#repairs)).
  `kit_connectors(library, cell_size)` lists the connectors it finds, each with its `name`
  (`"side n"` or `"top n"`), whether it joins tops (`top`) and the `modules` that have it, and
  `name_module_set(library, cell_size, names, walkable)` writes the set with the connectors `names`
  maps under their new names and walkable sides on the connectors `walkable` lists; a naming that
  would lose or merge connectors is refused with an error and an empty result.
  `WaveForgeWorld.learn_module_set(template, n, wrap)`, a static function, learns a module set from
  an `Image`'s patterns of `n` by `n` pixels, as WFC's overlapping model does
  ([constraints.md](../architecture/constraints.md#what-adjacency-can-express)), as text for
  `load_rules`: each module carries its first pixel's colour as a tag, `value <n>`, `n` the colour
  as the RGBA32 integer `Color.hex` reads. Saved to a file named in `WaveForgeStages`'
  `rules_files`, it is what a [Wfc](packs.md#wfc) stage solves, whose legend gives each colour's
  integer a category (`verify_wfc.gd`). Mipmaps are not read; a VRAM-compressed image, a pattern
  larger than the image and more than 256 patterns are refused with an error and an empty result.
  `mesh_library_from_scenes(directory)` makes a `MeshLibrary` of a kit that comes as a folder of
  scenes: an item per `.tscn`, `.scn`, `.glb` or `.gltf` file, named as the file, whose mesh is
  every `MeshInstance3D` of the scene merged where the scene places them, and whose shapes are the
  `CollisionShape3D`s under its `StaticBody3D`s, where it places them, as Godot 4.8's
  scene-to-MeshLibrary import takes them. The dock's kit import does all three ([Editor](#editor)).
  `set_collision_shapes(library)`, on both nodes, gives every module the collider of its item's
  shapes in the kit's library: an item's only shape if it has one at no offset, or else all of them
  as one concave shape, where a `GridMap` would place them in the cell; a module whose item has no
  shapes keeps what it has.
- **The prior:** `set_layer_tiles(layers)`, `ban_tiles_on_face(axis, tiles)`.
- **Streaming:** `follow(position)` asks for the chunks around a position in Godot's world space;
  `generated_chunks()`.
- **Tiles:** `tiles_at(chunk)`, `tile_count()`, `tile_name(tile)`, `tile_rotation(tile)`,
  `tile_basis(tile)`, `tiles_named(name)`, `tiles_tagged(tag)`. `import_tiles(chunk, tiles)` puts
  tiles in `tiles_at`'s order in place of a chunk's own, taken as they are: another peer's when two
  disagree about the chunk's hash, or a chunk the game kept. `chunk_updated` then fires for it, and
  its bodies, navigation, proxies, occluders and sound are built again from them. A neighbour
  repaired later may rewrite the cells next to it, as in any chunk, and the signal fires again. Tiles of another
  count than a chunk's cells, a tile the rule set lacks, a chunk outside the world and a node that
  has not started are refused with an error and change nothing. `chunk_hash(chunk)` is a 64-bit hash
  of a generated chunk's tiles as 16 hexadecimal digits, empty before it is generated
  ([packs.md](packs.md#hashes)), the same on every machine with the same seed and rule set.
- **Space:** `chunk_at(position)`, `position_of(chunk)`, `cell_position(chunk, cell)`,
  `chunk_size()`.
- **Drawing:** `instance_sets(chunk, names)` gives one dictionary per module with its `name`, its
  `transforms` as a MultiMesh buffer (twelve floats per instance, for
  `RenderingServer.multimesh_set_buffer` on a `TRANSFORM_3D` multimesh), and each instance's stable
  `ids`. An instance is known by its chunk and its id, the same in every run and session.
- **Colliders:** `set_collision_shape(module, shape)` gives every cell of a module a collider, in
  the chunks within `collider_radius`, at most three chunks' bodies per frame, nearest first; `collider_chunks()`; `collider_instance(rid, shape)` maps a
  ray or shape query's hit back to `{chunk, id}`.
- **Navigation:** `navigation_chunks()` lists the chunks whose mesh is in the map, and
  `navigation_ready(chunk)` names each once the map has taken it in, so a path asked for on the
  signal finds it ([Navigation](#navigation)). The node bakes one region per chunk from the
  collider shapes and the library's navigation source, off Godot's thread.
- **Sound and surfaces:** `surface_at(position)`, `region_tags(chunk)`
  ([Sound and surfaces](#sound-and-surfaces)).
- **Occlusion:** `occluders(chunk)` ([Occlusion](#occlusion)).
- **Far proxies:** `proxy_instance(chunk)`, `proxy_chunks()` ([Far proxies](#far-proxies)).
- **Cost:** `stats()`, below.

### Signals

`chunk_updated(chunk)`, `chunk_evicted(chunk)`, `chunk_failed(chunk, status)`,
`navigation_ready(chunk)`, `generation_failed(reason)`.

### stats()

- **Generation:** `batches`, `solved`, `repaired`, `rewritten_by_repair`, `failed`, `solver_ms`,
  `repair_batches`, `repair_ms`, `replayed`, repairs run again to rewrite a chunk generated again,
  and `restored`, chunks a frozen world brought back from its directory
  ([world.md](../architecture/world.md#regenerating-exactly)).
- **Waiting:** `pending_colliders`, the chunks within `collider_radius` still waiting for a body, and
  `pending_signals`, the arrived chunks whose signal a later frame emits: a frame emits for half a
  millisecond, connected handlers included, and at least one.
- **Navigation:** `navigation_baked`, `navigation_polygons`.
- **The slowest frame since the start:** `slowest_frame_ms` in all, `slowest_frame_events` signalled
  and `slowest_frame_signals_ms` emitting them (connected handlers included),
  `slowest_frame_colliders` chunks given bodies in `slowest_frame_colliders_ms`, and
  `slowest_frame_navigation_ms`.
- **Recent timings**, each as `_median`, `_p99` and `_max` in milliseconds: `process_ms` (the node's
  own time on Godot's thread per frame), `navigation_bake_ms` (from asking for a bake to its mesh
  being in place), `navigation_start_ms` and `navigation_finish_ms` (Godot's thread preparing a bake
  and putting its mesh in place), and `navigation_source_ms` (the part of a start that gathers the
  source triangles, the rest being their handover to Godot).

The node times itself because Godot's `Performance.TIME_PROCESS` is the slowest frame of the last
second, published once a second, not the last frame's time. `last_frame_ms()`, on this node and on
`WaveForgeStages`, gives the node's own time in its last frame alone, cheap enough for a script that
measures to read every frame, which building all of `stats()` is not.

### Sound and surfaces

A module set's modules may say what walkers in their cell stand on (`surface`), that the cell is
inside (`indoor`) and where sounds play in it (`sounds`); the city example says all three
(`examples/city.ron`, and the format in `wfc-rules/src/formats/module_format.rs`).
`surface_at(position)` gives the surface of the module in the cell holding a position, or an empty
string, which is what a game's footsteps ask. `region_tags(chunk)` gives a generated chunk's
`interiors`, an `AABB` per box of indoor cells, the boxes together covering each indoor cell once,
and its `emitters`, a dictionary per sound with its `position` in Godot's world and its `key`.

Within `audio_radius` of the followed chunk, the node gives each chunk's interiors an `Area3D`, on
collision layer 1, which its emitters' `area_mask` holds, that reverbs the sounds inside it on
`interior_reverb_bus` and plays them on `interior_audio_bus` (a muffled indoor mix, say), each when
set, and each emitter whose key `sounds` maps an `AudioStreamPlayer3D`, playing on `emitter_bus`
and heard as far as `emitter_max_distance` and `emitter_unit_size` say,
all as children of the node; a key `sounds` does not map plays nothing, with a warning once per key.
At most three chunks get their sound per frame, nearest first, and again when their tiles change.
Since Godot 4.7 an `AudioStreamPlayer3D`'s default `area_mask` is empty, so a game's own players
need layer 1 in theirs for the interiors to reverb them. A chunk leaving the radius frees its areas and stops its players, which a pool keeps for the next
chunk, and the node stops them all when it leaves the tree. A game that wants its own mapping
leaves `audio_radius` below zero and reads `region_tags`.

### Occlusion

A module set's modules may say they fill their cell with opaque geometry (`solid`), which the city
example says of its closed buildings. `occluders(chunk)` gives a generated chunk's solid cells as
an `AABB` per box, the boxes together covering each solid cell once. Within `occluder_radius` of
the followed chunk, the node gives each chunk with a solid cell one `OccluderInstance3D` holding an
`ArrayOccluder3D` of its boxes, a child of the node, at most three chunks a frame, nearest first,
again when its tiles change, and frees it when the chunk leaves the radius. Godot's occlusion
culling uses them once the viewport's `use_occlusion_culling` is on.

Whether they pay depends on the view and on how the game draws
([measurements.md](../research/measurements.md) E50, E80). From a street they hid half of what the
city draws and saved several milliseconds; from above the roofs they hid under 1%, because a
chunk's MultiMesh of a module is culled only when all of it is hidden, and culling cost more than it
saved. Rebuilding three chunks' occluders costs Godot one to several milliseconds on the frames
after the player crosses into a chunk, about 4 ms from above the roofs (E80). `occluder_radius` is below zero until a game turns it on.

### Far proxies

With `proxy_distance` at zero or more, the node draws each generated chunk as one mesh of boxes
coloured by `proxy_colours`, the library's `proxy_mesh`: a box per cell of a coloured module, and coarser levels of boxes standing for two,
four and more cells a side as the surface's `lods`. It shows from `proxy_distance` on, as a
visibility range with no end, takes static global illumination and casts no shadow, and is built
at most three chunks a frame, nearest first, again when the chunk's tiles change, and freed when
the chunk is dropped or `proxy_distance` goes below zero.

A far chunk then costs one draw call where its modules cost one per module. The game draws the
chunk near the player as before and hands it over by giving each of its instances the chunk's
proxy as parent: `RenderingServer.instance_set_visibility_parent(instance,
world.proxy_instance(chunk))`, or a node's `visibility_parent`. The game's drawing of the chunk then
hides wherever its proxy shows, and the switch is exact per chunk. `proxy_instance(chunk)` is an
invalid RID until the chunk's proxy is built, so a game sets the parent once it is, and a chunk
with no coloured module has none. `proxy_chunks()` lists the chunks given their proxy.

## WaveForgeStages

### Properties

| Group | Property | Meaning |
|---|---|---|
| Pack | `pack_file` | the pack, a `*.world.ron` file |
| | `stack` | the pack as a stack of stages the inspector edits, a `WaveForgeStack` ([Stacks](#stacks)), generated instead of `pack_file` when set |
| | `rules_files` | the rule sets Solve and Wfc stages name, as name to rule file path |
| | `targets` | the stages to generate; what they read comes with them |
| | `params/<name>` | a slider per parameter of the pack over its range, listed from `pack_file`, which the scene saves, `start` gives the stages and moving it changes them while they run; reverting gives the pack's default ([packs.md](packs.md#parameters)). From code, `params` is the same values as name to number |
| | `start_on_ready` | start when the node enters the tree, when the game runs |
| | `preview_in_editor` | start in the editor too, as a preview the editor plugin follows with the editor's camera and brushes paint on ([Editor](#editor)) |
| | `edits_text` | the edits of the world as text, `edits_log`'s, which the scene saves and `start` applies: what brushes painted in the editor |
| | `paintings` | painting names to `Image`s, which the scene saves and `start` gives the stages that read them, as `give_painting` does: the maps the Map brush painted in the editor; setting it while the world runs gives each again, and one taken away starts the world again |
| World | `seed` | every choice derives from it |
| | `chunk_cells` | columns per chunk along the lattice's x and y, and a town chunk's height along z |
| | `cell_size` | one cell in Godot's world units, positive along every axis, which `start` checks |
| Streaming | `view_radius` | chunks kept generated around the followed position; the ground is drawn on each of them, its height, material, channel and water stages generated a chunk further, since a chunk's ground reads the chunks beyond its +x and +y edges |
| | `follow_camera` | follow the viewport's current camera each frame while the game runs (the default), so a world generates around the player with no code; a script that calls `follow` takes over, turning it off. In the editor the plugin follows the editor's camera instead |
| Ground | `ground_stage` | the field stage the ground is built from, a height in cells per column; empty for none |
| | `ground_material` | the material the ground is drawn with |
| | `ground_material_stage` | a Rules, Nearest, Painted, Wfc, Wang or Area stage whose categories are the ground's materials ([Ground and colliders](#ground-and-colliders)); empty for none |
| | `ground_palette` | a colour per category of `ground_material_stage`, for the reference ground shader |
| | `ground_ramp_colours`, `ground_ramp_drivers`, `ground_ramp_heights` | a ramp per category, by index as `ground_palette`, along which the reference ground shader moves the category's colour: the colour it runs toward, and a `Vector4` of how far the ground's height (0 to 1 over `ground_ramp_heights`, in world units), its slope (0 flat to 1 sheer), its cavity and its wetness each move it, from -1 to 1, summed and clamped to the ramp. A category past either array's end has none. Handed to the shader as `wave_forge_ramps` and `ramp_heights` |
| | `ground_relief` | a micro-height per category, by index as `ground_palette`: a `Vector4` of how much of it is pebbles, cracks and tufts, and how wide one feature is in world units (`wave_forge::GroundRelief`); a category past its end has fine tufts. The reference ground shader bumps the ground near the camera by it and lets the material standing higher win where materials meet. Handed to the shader as `wave_forge_relief` |
| | `ground_texture_layers`, `ground_albedo_height`, `ground_normal_roughness` | a texture set per category, by index as `ground_palette`: the layer of the set the reference ground shader draws it with instead of its colour and relief, or -1, as for a category past its end, for its colour. The layers are those of the two texture arrays given, the colour with its height in alpha and the OpenGL normal with its roughness in alpha, or with neither given the plugin's own eight sets ([Ground and colliders](#ground-and-colliders)); `start` refuses a layer past the sets or one array without the other. Handed to the shader as `wave_forge_texture_layers`, `wave_forge_albedo_height` and `wave_forge_normal_roughness` |
| | `ground_cavity_stage`, `ground_wetness_stage`, `ground_cover_stage` | field stages whose values, 0 to 1, the reference ground shader takes as channels: a cavity that darkens hollows, a wetness that darkens and smooths the ground, and a cover that tints it toward the grass where the grass fades out |
| | `sea_material` | the material the pack's sea is drawn with: a plane at the pack's water level ([packs.md](packs.md#water)) under the followed chunk, as wide as the view or, when it reaches further, the far ground, each vertex carrying a depth of 1000 units in its second UV's x, so the reference water shader draws it as open sea. With `water_stage` set, the chunks with ground draw their own water, the sea's level counting as water in it whatever the stage holds (`wave_forge::water_surface`'s `sea`), so the plane leaves a hole over them, half a cell on from their corners as their meshes are: the sea near the player is water tinted by its depth over the ground and fading in at the shore, with wet banks, and the plane is the sea beyond, where the coasts still meet it along a line. `stats()` gives the hole as `sea_hole`. Empty, or a pack without water, draws none |
| | `water_stage`, `water_material` | a field stage at the ground's scale holding the level of the lakes' and rivers' water ([packs.md](packs.md#water-surfaces)): each chunk whose ground is drawn also gets its water, drawn with `water_material`, or `sea_material` when that is empty, and with neither, as with the sea, not drawn. Each vertex of the water carries how deep it stands over the ground in its second UV's x; `addons/wave_forge/water.tres`, the reference water shader (`shaders/water.gdshader`), tints the water from a light shallow colour to a dark deep one by it and fades it out toward the shore, on every renderer. With `ground_material_stage` set, the ground's wetness channel also takes the water's banks, wet out to two columns from the water (`wave_forge::water_banks`), and a chunk's ground waits for the water of the chunks around it. `water_chunks()` lists the chunks with water drawn and `water_surface_of(chunk)` gives one's `positions`, `depths` and `indices`; loading refuses a water stage that is no field |
| | `far_ground_stage` | a coarse field stage the far ground beyond the ground is drawn from ([packs.md](packs.md#far-ground)), with `ground_material`; give it a radius of its own in `target_radii`, as far as the ground should reach. It needs square chunks, as many `chunk_cells` along x as along y, which `start` checks. Each group of 4 by 4 of its coarse chunks is drawn as one mesh with one material, so a far ground out to 2 km is a few hundred draws rather than thousands ([measurements.md](../research/measurements.md) L51). Empty for none |
| | `far_ground_material_stage` | a Rules stage at `far_ground_stage`'s scale whose categories colour the far ground, each vertex by the coarse column under it: in the colour `ground_palette` gives the category of `ground_material_stage` of the same name, or in a colour of its own for a category that stage does not name. With `ground_material_stage` set too, the far ground is drawn with copies of the ground material, the reference ground shader say, holding its categories per vertex of its grid of coarse columns and each category's ramp and relief from the near category of the same name, so its colours, borders, variation and rock meet the near ground's; the noise breaking its borders is as coarse as its columns. Without it, the far ground takes the colours per vertex. It has to be a target with the far ground's radius in `target_radii`, which `start` checks, since a far chunk is drawn only once its colours are there. Empty to draw the far ground with `ground_material` alone |
| | `far_ground_cavity_stage` | a field stage at `far_ground_stage`'s scale whose values, 0 to 1, darken the far ground as `ground_cavity_stage`'s darken the ground: with `far_ground_material_stage` and a ground material, each far group's copy of it takes them per vertex of its grid, the coarse column's under each, as the cavity in red of its `wave_forge_channels`, with no wetness or cover. A Horizon stage over the far height ([packs.md](packs.md#horizon)) shades its valleys and the feet of its slopes, which Godot's shadows, ending at 100 m by default, leave flat. Like the material stage it has to be a target with the far ground's radius in `target_radii`. Empty for none |
| | `far_ground_coarser_stages`, `far_ground_coarser_material_stages` | coarser height stages the far ground goes on from beyond `far_ground_stage`, finest first, each at a scale a whole multiple of the one before it, and the Rules stage colouring each as `far_ground_material_stage` does the first: the ground coarsens with distance, so it reaches tens of kilometres ([packs.md](packs.md#far-ground)). Each has to be a target with a radius in `target_radii`, the same for its two stages, and a level ends one of its own chunks and one of the next level's short of it; `start` says what does not fit. The reference ground shader moves each level's vertices onto the next one's surface by their distance from the followed position, so nothing jumps and no crack opens; a ground shader of a game's own needs its `vertex()`, which reads the next level's height and normal from `CUSTOM0`. Needs `ground_material_stage` and `far_ground_material_stage`. Set the camera's `far` to the distance drawn. Empty for one level |
| | `canopy_heights`, `canopy_stage` | how high the trees stand, in world units, on each category of the far ground's material stages that a forest covers, by its name, and the Scatter stage whose trees the canopy goes on from: the far ground rises into a forest where those trees end ([Trees that reach far](#trees-that-reach-far)). Needs `ground_material_stage` and `far_ground_material_stage`; `start` refuses a category no far stage has and a `canopy_stage` that is no Scatter stage among the targets. Empty for none |
| | `planet_radius` | the planet's radius in world units, for a view long enough to show it: the ground, the far ground, the water and the sea drop below the flat world by the square of the distance from the camera over twice the radius, so distant land sinks under the horizon. 0, the default, is a flat world. The Earth's look has 7 320 000 m, more than its 6 371 000 because air bends light along the ground: 7 mm at 320 m, 15 m at 15 km, 171 m at 50 km. Only what is drawn moves: bodies, navigation and `ground_height` stay on the flat world, and the node's scattered things and buildings are not dropped, which shows only on a planet of a few kilometres. Drawn by the reference ground and water shaders, so the ground needs `ground_material_stage`, and a far ground `far_ground_material_stage`; a ground shader of a game's own takes the uniform `wave_forge_curvature`, one over twice the radius, a water shader the same as an `instance uniform`, and both drop their vertices as `vertex()` in the reference ones does |
| Volume | `volume_stage` | a Volume or Carve stage at scale 1 whose surface is drawn and collided with, for overhangs and caves ([packs.md](packs.md#volume)); empty for none |
| | `volume_material` | the material the volume's surface is drawn with; empty for Godot's default, or for a stage with materials one that takes its albedo from the vertices' colours |
| | `volume_budget_ms` | how long a frame may spend drawing volume surfaces, which are meshed on a thread of their own; one is drawn a frame whatever it costs (default 2 ms) |
| | `volume_palette` | a colour per material of `volume_stage`, by index, which each vertex of the surface carries, drawn as the colour the inspector shows (sRGB, as `ground_palette`'s); materials past its end take colours of their own from their index |
| | `fluid_stage` | a Volume, Carve or Aquifer stage at scale 1 whose surface is drawn as fluid and never collided with, the water and lava of an [Aquifer](packs.md#aquifer) stage say; meshed and drawn as the volume's, within the same `volume_budget_ms`; empty for none |
| | `fluid_material` | the material the fluid's surface is drawn with; empty for one that takes its albedo and opacity from the vertices' colours, seen from both sides |
| | `fluid_palette` | a colour per material of `fluid_stage`, by index, its alpha the fluid's opacity, as `volume_palette` is for the volume |
| | `fluid_glow` | how brightly each material of `fluid_stage` glows, by index, as a multiple of its colour, lava's say; materials past its end do not glow. The reference fluid shader reads it from each vertex's first UV (`fluid_shader_code()`) |
| Grass | `grass_stage` | a field stage whose value per column, 0 to 1, is how much of it grass covers ([Grass](#grass)); empty for none |
| | `grass_per_cell` | blades per column where the cover is 1 (default 8) |
| | `grass_radius` | chunks around the followed position that get grass (default 1) |
| | `grass_material` | a `ShaderMaterial` taking the reference grass shader's parameters; empty for that shader |
| Physics | `collider_radius` | chunks around the followed position that get a body; below zero, none |
| Navigation | `navigation_radius` | chunks around the followed position that get a navigation region ([Navigation](#navigation)); below zero, none (the default) |
| | `navigation_template` | the `NavigationMesh` settings chunks are baked with |
| Occlusion | `occluder_radius` | chunks around the followed position whose towns get occluders of their solid cells, for Godot's occlusion culling; below zero, none (the default) |
| Audio | `audio_radius` | chunks around the followed position that play the terrain's sounds, the pack's ambience ([packs.md](packs.md#ambience)): each chunk with ground gets an `AudioStreamPlayer3D` per emitter whose key `sounds` maps to a stream, at the emitter's position and volume, from a pool as the world node's are ([Sound and surfaces](#sound-and-surfaces)); below zero, none (the default). `ambience(chunk)` gives a chunk's emitters, a dictionary each with its `position`, `key` and `volume`, for a game that maps them itself |
| | `sounds` | the stream each sound key plays: `water_river` and `water_lake` for the continent's rivers and lakes |
| | `emitter_bus` | the audio bus the emitters' players play on, for the game's own volume and effects; empty for the master bus. |
| | `emitter_max_distance` | how far an emitter is heard, in the world's units, as `AudioStreamPlayer3D.max_distance`; zero, the default, for no limit, so every emitter within `audio_radius` is heard |
| | `emitter_unit_size` | how fast an emitter fades with distance, as `AudioStreamPlayer3D.unit_size`; 10, Godot's default |
| Decals | `curve_decals` | a Region, Rivers, Network or TableCurves stage to a scene whose root is a `Decal`, laid along its curves on the ground ([Road decals](#road-decals)) |
| | `decal_radius` | chunks around the followed position that get their curves' decals; below zero, none (default 2) |
| Scenes | `scenes` | a kind (a Scatter, Embed, Deposit or Spawn point's kind, an Assemble piece's or Cave room's name, or a Solve stage's module) to a `PackedScene` or a path to one, or an array of them, its variants ([Scenes](#scenes)) |
| | `placement_budget_ms` | how long a frame may spend placing scenes (default 2 ms) |
| | `promotion_radius` | chunks around the followed position within which a node scene is placed as nodes; beyond, its first mesh stands in for it (default -1, always nodes) |
| Advanced | `kernel_cache` | where compiled GPU kernels are kept across runs (default `user://wave_forge/kernels`); empty keeps none |
| | `generation_threads` | how many threads generate the stages at once; 0, the default, is one in a game, which leaves the other cores to it, and every core in the editor, where a designer waits for a change to show. The world is the same on any number |
| | `frozen_directory` | where frozen stages' chunks the request no longer needs are kept, a file each, so they leave memory and come back unchanged ([packs.md](packs.md#persistence-and-saves)); `user://` paths are resolved, and the game keeps the directory with its saves. Empty keeps every frozen chunk in memory, and in the save |
| | `play_directory` | a directory `run_world` wrote the pack's whole world to, which the node plays instead of generating: its targets' chunks come from there, and no stage runs ([packs.md](packs.md#a-whole-world-ahead-of-time)); empty generates as usual. The stages read it on their own thread, where Godot's file API cannot be called, so it has to be a directory in the file system: in an exported game a `res://` directory is looked for beside the executable, and a game ships the run's directory there, outside the exported pack |
| Debug | `candidates_stage` | a Scatter stage whose candidates are drawn as small boxes over the ground, each coloured by what became of it, kept or the modifier that rejected it ([packs.md](packs.md#scatter)); empty draws none |

### Functions

- `noises`: a `Dictionary[StringName, FastNoiseLite]` of a pack's noise names to resources ([Typed maps](#typed-maps)); each replaces the
  pack's noise of that name, so a Field reading `FastNoise(name)` holds exactly what the
  resource's `get_noise_2d` gives at each column's centre in cells.
- `update_params(values)` sets the pack's parameters named in a Dictionary of names to numbers
  while the stages run, generating again only what reads a changed one; `pack_params()` lists them,
  each with its `name`, `default`, `min`, `max` and `value` now ([packs.md](packs.md#parameters)).
- `remove_point(stage, chunk, id)` takes away a Scatter stage's point by the id `point_sets` gave
  it, `raise(stage, position, by)` raises a field stage at the column under a position in
  Godot's world space, and `dig(stage, position, radius)` and `fill(stage, position, radius)` dig a
  ball of `radius` cells out of a Volume or Carve stage around a position or fill one in
  ([packs.md](packs.md#edits)); every volume surface that reads a chunk an edit changed is built
  again, its body too. `edits_log()` gives the player's edits as text
  for a save, and `set_edits_log(text)` restores them. A refused edit is reported as an error,
  returns false and changes nothing.
- `request_save()` asks the stages' thread for a save ([packs.md](packs.md#persistence-and-saves)),
  which arrives as the `saved` signal's text a game writes to disk; `load_save(text)` brings a world
  back from it. A text that is not a save, or holds an edit the pack refuses, is reported as an
  error, returns false and changes nothing.
- `target_radii`: a `Dictionary[StringName, int]` of target stage names to a radius in chunks of the
  WFC lattice, whatever the stage's scale: a coarse stage generates the chunks of its own that
  cover them (`Runtime::request_each`). The other targets keep `view_radius`.
- `start()` loads the pack and the rule sets and starts the stages' thread, where a town solver
  builds its device. Called again, it replaces the running world and everything drawn from it. A
  pack, rule set, noise, fact, parameter, edit or scene it refuses leaves the running world as it
  was; ground textures, materials or grass it refuses leave the node stopped. Changing `chunk_cells`, `cell_size` or a ground, far ground, volume, fluid or grass stage
  while the world runs starts it again, so nothing drawn mixes the old settings with the new.
- `follow(position)` generates around a position in Godot's world space, asking again only when it
  enters another chunk.
- `field_values(stage, chunk)`: a field's values, column by column, x fastest.
- `product_hash(stage, chunk)` and `chunk_hash(chunk)`: a 64-bit hash of what a stage holds for a
  chunk, and of every one of `targets` in their order, as 16 hexadecimal digits, empty until it has
  arrived; the same on every machine given the same seed, pack and edits
  ([packs.md](packs.md#hashes)).
- `categories(stage, chunk)`: a Rules stage's categories, a byte per column, as indices into
  `category_names(stage)`.
- `sites(stage, chunk)`: the sites overlapping a chunk, each with what names it (its `region` for
  a Sites stage, its `row` for a TableSites stage, its `region` and `index` and its `kind` for a
  Locations stage), footprint `min` and `max` in chunks, and levelled `height`. A location's name
  is its `name_key` with its `name_args` ([packs.md](packs.md#locations)), which a game turns into
  words with `tr(site.name_key, "wave_forge").format(site.name_args)` and a translation of that key
  in the `wave_forge` context. `pack_name_keys(text)`, static, lists every key a pack's sites can
  be named by ([Place names in translation templates](#place-names-in-translation-templates)).
- `water()`: the pack's water ([packs.md](packs.md#water)), its `level` in cells of height, or an
  empty dictionary if the pack declares none.
- `occluder_chunks()` and `town_occluders(chunk)`: the chunks within `occluder_radius` that have
  an `OccluderInstance3D` of their towns' solid cells, as `WaveForgeWorld` gives its city's
  ([Occlusion](#occlusion)), and a chunk's boxes as `AABB`s, each town's raised to its site; a few
  chunks are built a frame, nearest first, and again when a town arrives anew.
- `town(stage, chunk)`: a town's `region` or `row`, `height`, `rules` (the rule set it was solved
  with, whose modules its `tiles` index) and `tiles` in a chunk. `town_instance_sets`, colliders
  and navigation read a town's tiles with that rule set.
- `town_instance_sets(stage, chunk, names)`: a town chunk's placements in the layout of
  `WaveForgeWorld.instance_sets`, raised to the site's height.
- `point_sets(stage, chunk)`: a Scatter stage's points, one dictionary per kind, with `transforms`
  as a MultiMesh buffer standing on the field, turned, leant and scaled as each point is, and each
  point's `ids`, `variants` and `looks` (`Point::look`: its random and appearance values packed in
  255ths, [packs.md](packs.md#scatter)).
- `stamps(stage, chunk)`: an Assemble stage's pieces overlapping a chunk, one dictionary each, with
  the `piece` name, what names its site (as `sites` gives it), its `id`, its `transform` in Godot's
  world space, where a scene of the piece authored at turn 0 with its footprint centred on its
  origin goes, and the cells it covers from `min` to `max` ([packs.md](packs.md#assemble)).
- `set_collision_shape(module, shape)` gives every cell of a town's module a collider in the
  chunks within `collider_radius`, for every Solve stage; `modules_tagged(rules, tag)` names the
  modules of a rule set that carry a tag, to assign shapes by tag.
- `ground_height(position)`: the height of the ground's surface at full detail above a position,
  from `ground_stage`'s fields ([packs.md](packs.md#ground)), what a game stands a player or an
  object on; NaN until the fields around it have arrived. Without a `ground_stage` it is the
  highest point of `volume_stage`'s surface there (`volume_height`, [packs.md](packs.md#volume)),
  the top of the ground over a cave, NaN until the surfaces within a cell of it are built.
- `ground_under(from, along)`: where a ray from `from` along `along` first meets the ground
  `ground_height` gives, within 2 000 units, or null; what the editor's brushes paint at, from the
  camera through the mouse.
- `sample(stage, position)` and `atlas(stage, min, size)`: a stage's value at a position on the
  ground plane, and a world map of its own columns, computed on Godot's thread without chunks, for
  Field, Rules, Nearest, Painted, Blur, Delta, Horizon, Erode, Area, Lakes, Droplets, Talus, Uplift, Glacier,
  Connected and Passages stages (a Lakes, Droplets, Talus, Uplift, Glacier, Connected or Passages stage computed once over the
  region a position lies in). An error, and NaN or an empty array, for another stage.
- `locate(stage, position, within)`: the site of a Sites stage nearest a position, as `sites`
  gives a site, found on Godot's thread without chunks ([packs.md](packs.md#sites)); empty if none
  lies within `within` regions.
- `give_table(table, rows)` replaces a given table of facts ([packs.md](packs.md#tables-of-facts)):
  an Array of Dictionaries, typed or not, each with an `id`, a whole number from 0 (a float such as
  JSON reads back is taken if it is whole), and a number or, for a names column, a
  name per column. `focus_row(table, id)` focuses the stages on a row, and `table_rows(table)`
  returns a table's rows in the order of their ids, each with its `id` as a PackedInt64Array and
  its columns, names as names. Give tables and focus a row after `start` and before `follow`, since
  a stage that reads a row with none focused stops generation. A refused give or focus is reported
  as an error, returns false and changes nothing; the stages that read a changed table are
  generated again, with `stage_dropped` and `stage_ready` for their chunks.
- `give_painting(name, image)` gives the Painted and Wang stages that read `name` a map the game
  paints or a sheet of tiles, an `Image` in any uncompressed format ([packs.md](packs.md#painted),
  [Wang](packs.md#wang)), laid on the ground as the top
  view shows it: the image's x along +x and its rows along +z. Mipmaps are not read, and a
  VRAM-compressed import is refused, since compression changes the colours the legend names. Give it
  after `start` and before `follow`, as a table; a refused painting is reported as an error, returns
  false and changes nothing.
- `paint_map(stage, category, radius, path)` paints a stroke into the map of Painted stage `stage`,
  in the colour its legend gives `category`, with a round hard brush of `radius` cells along `path`,
  points in Godot's world space: each pixel whose centre lies within the radius of the path takes
  the colour whole, so the map keeps to the legend's colours. The map is `paintings`' image of the
  stage's painting; when there is none, one is made to cover the pack's bound in the colour of
  `otherwise`, or the legend's first colour if `otherwise` has none. The stages that read it are
  generated again, and an editor undoes a stroke by setting `paintings` back. A category the legend
  does not name, a stage that is not Painted, or no map and no bound is reported as an error,
  returns false and changes nothing.
- `curves(stage, chunk)`: a Region or TableCurves stage's curves through a chunk, each with what
  names it (its `region` and `index`, or its `row`), `points` on the ground plane in Godot's world
  space, and `values`.
- `ground_mesh_of(chunk)` is the `RenderingServer` mesh a chunk's ground is drawn with. A chunk's
  ground reads the fields and materials of the chunks around it, so when one of them is dropped and
  generated again, after a raise say, every ground that reads it is built again, its grass and
  body too.
- `ground_chunks()` and `collider_chunks()` list the chunks with ground and with a body,
  `far_ground_chunks()` the chunks of `far_ground_stage` whose far ground is drawn,
  `far_ground_level_chunks(level)` those of a coarser level from 1, with
  `far_ground_surface(chunk)` one's vertex `positions` and their `colours` and
  `far_ground_material_of(chunk)` the copy of the ground material its group is drawn with, null
  without one, and
  `volume_chunks()` the chunks of `volume_stage` whose surface is built. `volume_surface(chunk)`
  gives one: its `positions`, `normals`, `indices` in Godot's winding and each vertex's material in
  `materials`, relative to the chunk's corner; `volume_mesh_of(chunk)` is the `RenderingServer` mesh
  it is drawn with. A chunk's surface is drawn with `volume_material`, and within `collider_radius` its body holds it as a
  `ConcavePolygonShape3D`, whose front faces, the ones that collide, face from solid to empty:
  a ray from inside a cave meets its ceiling as it meets the ground from the sky.
  `fluid_chunks()`, `fluid_surface(chunk)` and `fluid_mesh_of(chunk)` give the same of
  `fluid_stage`, which has no body, and `fluid_shader_code()` the reference fluid shader's code.
- `bake(from, to)` returns a `PackedScene` of plain nodes holding what the node draws over the
  chunks from `from` to `to`, both included, for a game to save as `.tscn` and open without the
  extension. It has a node per chunk (`Chunk x y`) holding:
  - its ground (`Ground`, with its levels of detail and material) and a `GroundBody` with its
    `HeightMapShape3D`;
  - its volume surface (`Surface`) and a `SurfaceBody` with its `ConcavePolygonShape3D`;
  - its fluid (`Fluid`);
  - every bound scene its stages placed: a kind drawn as a MultiMesh as a `MultiMeshInstance3D`,
    any other as an instance of its scene, which the saved file refers to by path if the scene has
    one.

  A material drawn with one of the addon's reference shaders is baked as a copy holding its own
  copy of the shader, so the scene opens in a project without the addon. Grass and the far ground
  are left out. It returns null, with an error, while a chunk's ground or
  surfaces are not built, or while a scene is still loading. Its nodes carry metadata a linked
  bake reads, all plain Godot values:
  - a chunk's node has `wave_forge_chunk` and the list of its points in `wave_forge_points`;
  - a point placed as a node has `wave_forge_point`, its stage, the chunk and id of its positional
    id, where it stood and its transform;
  - everything else the generator made has `wave_forge_generated`.
- `candidate_legend()` gives what the drawn candidates of `candidates_stage` came to, over every
  chunk drawn: each verdict's `name` (`"kept"`, or `"chance"`, `"density"`, `"height"`, `"slope"`,
  `"condition n"`, `"water"`, `"sites"`, `"blocked"` or `"spacing"`), the `colour` it is drawn in
  and its `count`; `candidate_chunks()` lists the chunks drawn. The node asks the stages' thread
  for each chunk's `scatter_report` as the chunk arrives. `candidate_near(position, radius)` gives
  the drawn candidate nearest a point in world space, no farther than `radius` along the ground:
  its `verdict` and `colour`, its `position`, and what the stage's modifiers read there, `height`,
  `slope`, `water_depth` and `density` when the stage has those modifiers, and `conditions`, each with the
  `value` it tests and whether it `holds` ([packs.md](packs.md#scatter)); empty when none lies that
  near. `candidate_under(from, along)` gives the same for the candidate under a ray, within a cell
  of where the ray first meets the ground the candidates stand on, the Scatter stage's height
  field, whatever `ground_stage` is.
- `run_world(directory)` generates the pack's whole finite world ahead of time on threads of its
  own, as many as the machine has cores, the node's `targets` over every chunk of the bound, keeping each chunk's products under
  `directory` as it is done; `world_run_progress(done, total, stages)` reports each chunk, and
  every second while a block generates, with what each stage has generated so far in the form of
  `stats()["stages"]`, `world_run_finished(done, total)` the end, and `cancel_world_run()` stops
  it within about a second, which running again resumes. A run that fails, its thread's panic
  included, logs why and finishes with `world_run_finished(0, 0)`. `is_world_running()` says
  whether a run is under way, from `run_world` until `world_run_finished`. The process waits for a
  run under way,
  and for the node's generating thread, before it exits. It runs as the node generates, with the tables given, the edits made and the parameters set since it started, so the node has to have started; in the editor,
  with `preview_in_editor`, it is the bake of M1. A node whose `play_directory` is that directory
  then plays the world with nothing generated.
- `keep_bake_edits(baked)` turns what a designer changed in a bake, as instanced, into edits:
  - a point node moved or turned is moved there with `Edit::Move`;
  - a point node deleted is removed.

  The world is generated again with them. Pieces, the ground, surfaces and MultiMeshes are the
  generator's, and changes to them are not carried. `bake_keeping(from, to, old)` then bakes again,
  copying every node the designer added under a chunk of `old`, so a linked bake is regenerated
  with the designer's edits kept.
- `stage_names()`, and `stats()`: `process_ms_median`, `_p99` and `_max`, and what the slowest frame
  since the start spent its time on, each part as `last_frame_cost()` names it after
  `slowest_frame_`, `navigation_baked`, the navigation bakes gone into their regions, and
  `stages`, each stage's cost on
  the stages' thread by name (`products`, `ms`, `slowest_ms`); `last_frame_ms`, the node's own time
  in its last frame, which `last_frame_ms()` gives alone and `last_frame_cost()` by part; and `volume_surfaces` and `volume_surfaces_ms`, the surfaces drawn so far and
  the milliseconds drawing them took on Godot's thread, fluid included; `pending_volumes` counts
  those due, those being meshed and those meshed and waiting to be drawn.
- `last_frame_cost()`, what the node's last frame spent Godot's thread on: `ms` in all; `events`
  signalled in `signals_ms`, connected handlers included; `grounds` and volume surfaces built in
  `grounds_ms`; `far_grounds_ms`; `bodies` finished and `bodies_ms`, which a body still growing
  spends too; `navigation_ms`; `dressing_ms` for occluders, grass, sound and
  decals; chunks `placed` in `placements_ms`; and `rest_ms`, mostly taking what the stages' thread
  finished.

### Signals

`stage_ready(stage, chunk)`, `stage_dropped(stage, chunk)`, `generation_failed(reason)`,
`saved(text)`, `instance_spawned(node, chunk, id)`, `navigation_ready(chunk)`.

At most 256 `stage_ready` and `stage_dropped` signals are emitted per frame, fewer once the frame
has spent half a millisecond emitting them with the handlers a game connected, in the order the
products arrived (nearest first), so after a wide request some come a few frames later; by then a
product can have been dropped again, and its `stage_dropped` follows. Ground is built for at most
8 chunks and 2 ms per frame, since uploading a ground costs a millisecond and more on some drivers
([measurements.md](../research/measurements.md) E55), volume surfaces for `volume_budget_ms`, far ground for 1 ms of building coarse chunks and 1 ms of drawing their groups,
again when ground comes or goes on or beside one, and bodies for at most 3 and 1 ms, since a
volume's collider takes milliseconds ([measurements.md](../research/measurements.md) E53), nearest
the player first, each at least one in the frames that do it. A cave's surface joins its body a piece of at most 512
triangles at a time, and the chunk counts as having its body, in `collider_chunks()` and
`pending_colliders`, once the last piece is in; a body built again stays as it was until then. Once a
frame has spent 2 ms, far ground, bodies, grass and placements take turns, one a frame, so a player
entering a chunk does not pay for all of them at once. `stats()` reports what waits as `pending_signals`,
`pending_grounds`, `pending_volumes`,
`pending_far_grounds`, `pending_colliders` and
`pending_placements`, and
what is placed as `placed_nodes` and `placed_instances`, and the nodes of pooled scenes waiting to
be placed again as `pooled_nodes` ([Scenes](#scenes)).

### First look

Wave Forge owns no lighting: a sun and a sky are the engine's, and the presets carry none. Godot's
editor lights its viewport with a preview sun and sky while the scene has none of its own, and a
running game has neither, so a preset dropped into an empty scene looks lit in the editor and dark
when it runs. Three things close that gap without the addon growing a lighting system:
- both nodes warn in the editor when the scene has no `DirectionalLight3D` or no
  `WorldEnvironment` (and no project default), judged as the editor's preview judges it, so a lamp
  is no sun ([Editor](#editor));
- both nodes' inspector has **Add sun and sky**, which copies the addon's `sun_and_sky.tscn` into
  the scene: a `DirectionalLight3D` 35 degrees up with shadows, and a `WorldEnvironment` with a
  procedural sky for background, ambient and reflections and a filmic tonemap. It adds each only
  when the scene lacks one, as one undo action, at the top of the scene; they are plain nodes the
  scene owns, with an environment of its own, to change or delete;
- a running game prints a warning once, when the node first draws its ground, surface or chunks,
  if the scene has no sun or no sky; a headless run, which draws nothing, does not.

The addon's optional `demo/demo.tscn` lights the hills preset with `sun_and_sky.tscn` and has a fly
camera (right mouse button to look, WASD, Q and E, Shift); delete the folder when it is not
wanted.

### Editor

Both nodes are tool classes and show configuration warnings in the editor's scene tree, refreshed
about twice a second, for settings that would leave the world dark, without bodies, occluders or
sound, or that name no fitting stage; `configuration_warnings()` gives the same list to a script.
`WaveForgeStages` warns when:
- the scene has no `DirectionalLight3D`, or no `WorldEnvironment` and no default environment (the
  editor lights its viewport with a preview sun and sky that a running game has not; [First
  look](#first-look));
- `pack_file` is empty or not a pack;
- a target names no stage, or a stage setting (`ground_stage`, `grass_stage`, `candidates_stage`,
  `ground_material_stage`, `far_ground_stage`, `far_ground_material_stage`, `fluid_stage`,
  `volume_stage`) names no stage of the kind it needs, or `far_ground_material_stage` is no target
  with the far ground's radius, which `start` refuses with the same words.

`WaveForgeStages`' inspector has three buttons: Start or regenerate, the same as `start`; Reroll
seed, which takes a new `seed` at random and starts again if the node is running; and Bake the view,
which bakes the chunks within `view_radius` of the followed one, as `bake` does, into a scene saved
at `bake_path` (`res://wave_forge_bake.tscn` unless changed).

`WaveForgeWorld` warns when `start_on_ready` is set with no `rules_file`, or when an interior bus it
names is not in the project's bus layout. Both warn when the scene has no sun or no sky, and `collider_radius` builds bodies while the
project's 3D physics is not Jolt, and when `occluder_radius` builds occluders while occlusion culling
is off. `WaveForgeWorld` never starts in the editor.

`WaveForgeStages` is a tool class, so it runs in the editor where `preview_in_editor` is on,
generating around the editor's camera. The editor plugin (`addons/wave_forge`, enabled in the
project's plugins) adds a Wave Forge dock, an `EditorDock` the editor lays out, floats and saves
under the key `wave_forge`, on the right by default:
- a Preset list of the presets shipped in `addons/wave_forge/presets`, each a scene of a
  configured `WaveForgeStages` node beside its pack: choosing one copies its settings onto the
  selected node as one undo action (its pack, targets, ground, palette, sea, bodies, navigation and
  scenes, its parameters back to the pack's defaults, showing as sliders). A preset is copied, never
  shared, so changing the node changes no other scene. A node added with nothing set (no pack, no
  targets, no ground) takes the default preset, islands, when it is first selected. The copying is
  `addons/wave_forge/presets.gd`. Below it, Edit as a stack turns the node's `pack_file` into a
  stack the scene holds ([Stacks](#stacks)), and the Rules panel lists the categories of the
  pack's Rules stages at scale 1: a scene dragged from the FileSystem dock onto one adds a Scatter stage
  placing it on that category, standing on `ground_stage`, at least 2 cells apart and off steep
  ground, named after the scene (a number added if taken), bound to the scene in `scenes` and
  added to `targets`, as one undo action that makes the node's pack a stack if it was a file and
  starts a preview again (`rule_drop.gd`, N3). The hills, islands, mountains and city bind their trees,
  undergrowth and rocks to the plugin's nature kit, several variants a kind
  ([Scenes](#scenes)): `pine` and `broadleaf` trees of five variants each, `bush` of two, `fern` of
  three and `rock` of three, a curated subset of Quaternius's Stylized Nature MegaKit (CC0,
  `addons/wave_forge/nature/LICENSE_Quaternius.txt`). Each is a lone-mesh scene drawn with the
  vegetation shader, swaying and varying by its look, or a plain material for a rock, its textures
  shrunk to 512 texels a side and kept losslessly compressed in resources of their own, and its
  colour scaled to the measured brightness of its class
  ([terrain-look.md](../research/terrain-look.md#measured-albedo)); `tools/make_nature_kit.gd`
  writes the kit from the kit's Standard download, and `tools/level_nature_kit.gd` gives its meshes
  levels of detail: trunks and rocks simplified, and crowns of many small leaves drawn with fewer,
  larger ones. The kit is 2.9 MB; a game that binds its own
  models can leave it out of an export with `addons/wave_forge/nature/*` in the export preset's
  filters to exclude, as long as it uses none of the presets that bind it. The canyon and the
  archipelago bind `cactus` and `palm` to the plugin's built-in props (`addons/wave_forge/cactus.tscn`
  and `palm.tscn`, each one vertex-coloured mesh written by `tools/make_props.gd`), the cave its
  trees to the kit's as the hills do, and the presets draw the sea with
  `addons/wave_forge/sea.tres`, or the archipelago's and the mountains' clearer `lagoon.tres`, both the reference water
shader, and draw their sea near the player as water by its depth through a water stage at the sea's
level. The small city binds
  the city module set's modules to the plugin's city kit (`addons/wave_forge/city/`, the module set
  and a lone-mesh scene per module, written from its models by `tools/make_city_kit.gd`), so its
  city is drawn and collided with no code ([Scenes](#scenes)). Every preset but the cave draws a far
ground from its pack's `far_height` and `far_surface` out to about 1 km beyond the view, so its
horizon is terrain, and the islands' and archipelago's sea and the mountains' lakes reach as far. The presets' colours are
measured ground's ([terrain-look.md](../research/terrain-look.md#measured-albedo)); they darken
their hollows through a cavity channel, wet their shores and tint covered ground toward the grass.
The hills' and islands' meadows dry toward a measured dry grass up the hills and on slopes, and
stay lush in the hollows, through a ramp. The hills run along ridgelines over flat valley floors, their crowns
stepped in rock bands that shed scree, and darken with wetness where the land drains (a Droplets
flow over their far height). The islands rise from shallow shelves through a narrow beach and
coastal plains to rough hills, gullied, their spines shedding scree, and wet where they drain as
along their shores. The archipelago's islands are gullied, shedding scree from their crags, and the
canyon's floors carry dry washes of gravel where the desert drains. The mountains are
massifs an Uplift and a Glacier stage wear over their far height
([packs.md](packs.md#glacier)): troughs and cirques between snowy crests, scree under their walls,
lakes in the troughs' mouths and pines on the low ground. The woods of the hills and of the mountains
stand as trees out to 160 m and go on as a canopy on the far ground. The small city's countryside lies
on valley floors between gullied hills, wet where it drains, and the cave level's hills rise from
valley floors over its caves. The hills, islands, canyon, mountains
and small city darken their
valleys near and far by how much of the sky the land around hides, a Horizon stage over their far
height given as the far ground's cavity and to the near ground's (`far_ground_cavity_stage`). The hills, islands, archipelago, mountains and small city draw their
grass, sand, rock, snow and forest floor with the plugin's texture sets
([Ground and colliders](#ground-and-colliders)), their ramps tinting them; the canyon keeps its
colours, since no set is red rock. The node follows the current camera,
  so a game's own player, or any camera, sees the world come in around it; a player is the game's
  (the checks and examples use a walker of their own, `wave_forge_godot/godot/walker.tscn`, which
  waits until the ground and its body are under it before it stands, as a game's player has to);
- a Paint toggle;
- a brush (Raise, Lower, Smooth, Dig, Fill or Remove);
- the stage it paints, or the point stages Remove takes from;
- a radius in cells, and a strength;
- with Paint off, the candidate of the node's `candidates_stage` under the mouse, what became of it
  and what its stage's modifiers read there, as `candidate_under` gives it for the ray under the
  mouse; the panel is `addons/wave_forge/candidate_panel.gd`, which only renders
  that Dictionary;
- a Kit import: a `MeshLibrary` path, or a folder of scenes, and a cell size, which list the connectors the library's meshes
  propose, each with a field for a new name and, for a side, a walkable tick, and a path the named
  set is saved to as a rule file (`res://kit.ron` unless changed); the panel is
  `addons/wave_forge/kit_import_panel.gd`, which calls `mesh_library_from_scenes`,
  `kit_connectors` and `name_module_set`;
- a World run: a directory (`res://wave_forge_world` unless changed, so the result ships with the
  game), Run world and Cancel buttons, a progress bar of chunks, and what each stage has generated
  so far or how the run ended. Run world is the node's `run_world`, so the node has to have started,
  with `preview_in_editor` on; running again after a cancel resumes. The panel is
  `addons/wave_forge/world_run_panel.gd`, which only renders the node's `world_run_progress` and
  `world_run_finished`.

The project's `continent.tscn` is the maximal preset set up to bake this way
([M1](../product/user-stories.md#m1-bake-a-maximal-world-in-the-editor)). Its `WaveForgeStages` node
holds the continent's pack, its eight cultures as `rules_files` and the 81 targets a game draws, and
the scene's script (`continent.gd`) gives the node the history a game would simulate,
`continent/history.json`, as its `settlements` table whenever it has started without one.
`prepare.sh` copies the pack, the cultures and the history into `continent/`.

Its towns are drawn with authored models, one per module with something to draw: 31 pieces every
culture shares and 28 of each culture's own, as `examples/continent/kits/<batch>/<piece>.glb`, the
batch `shared` or the culture's file name. `tools/make_continent_kits.gd` checks each model against
its module's faces in every culture it belongs to (`WaveForgeWorld.check_kit_model`): it holds one
unmoved mesh object, stays inside its cell from -0.5 to 0.5 with Y up (a stair rising into the cell
above), has a surface at Y = -0.25 just inside every walkable side, and keeps 0.02 clear of every
side that faces air but at a roof's foot. Each model that passes becomes
`continent_kits/<batch>/<piece>.tscn`, a lone `MeshInstance3D`, and `continent.tscn` binds every
module to its scene in `scenes`, each scene an external resource of the scene file, so it loads
with the scene on Godot's main thread as the small city preset's kit does. The tool prints why each
refused model was refused and which modules still have no model.

Paint and each brush have a shortcut under `wave_forge/` in the editor settings, which a user
rebinds there: P toggles Paint, and 1 to 7 pick Raise, Lower, Smooth, Dig, Fill, Remove and Map, while
the 3D viewport has focus and a `WaveForgeStages` node is selected.

With Paint on and the node selected, a ring on the ground under the mouse shows how far the brush
reaches (`addons/wave_forge/brush_cursor.gd`, a `Decal`), and a drag in the 3D viewport paints a
stroke along the ground, as one undo action that restores `edits_text`. The ring draws on every
renderer. The ground comes from `ground_height`, so painting needs `ground_stage`. What a stroke does is the node's own `paint(brush, path)`:
- `brush` is a Dictionary with `brush` (`"raise"`, `"smooth"`, `"dig"`, `"fill"` or `"remove"`),
  `stage` or `stages`, `radius` in cells, and `strength` for raise and smooth;
- `path` holds points in Godot's world space.

It adds the edits `stages::brushes::stroke` gives ([packs.md](packs.md#edits)), so a game's own
tools paint the same way.

The Map brush paints a Painted stage's map instead, a biome or zone map: the dock's Stage names the
stage and Map category the legend's category to paint, and a stroke is the node's
`paint_map(stage, category, radius, path)`, one undo action that restores `paintings`. The map
paints in the legend's exact colours on the CPU (`Painting::paint_stroke`), so the stage never
refuses a stroke's pixels, and the scene saves the maps with the node.

### Place names in translation templates

The editor plugin lists the place names of pack files when Godot generates a translation template
(Project Settings, Localization, Template Generation, with the pack files added there): every key
`pack_name_keys` gives for a `*.world.ron` file, each in the `wave_forge` context, so a translator
gets every place a pack can name without reading it. A rule set shares the `.ron` extension and
lists nothing. The parser is `addons/wave_forge/translation_parser.gd`; the entries it lists come
from `translation_keys.gd`, which a game or a check can call outside the editor.

### Reference shaders

The shaders the nodes draw with when a game gives no material of its own, the ground's, the
grass's, the fluid's and the plants' in the wind, ship as files in `addons/wave_forge/shaders/`,
which the nodes load by path. Godot's shader baker (Godot 4.5) finds them there when a game is
exported, so the export compiles them ahead of time on Forward+ and Mobile rather than on its first
frames; the `*_shader_code()` functions give the same code. A project that has moved those files
gets the same shaders built from the extension's own code, with a warning, which an export cannot
bake. On an NVIDIA GPU
under Vulkan the baker saves nothing measurable of the demo's first frames, since what is left is the
driver's own compiling ([measurements.md](../research/measurements.md) E99); Direct3D 12, where the
baker does more, is not measured.

### Typed maps

`WaveForgeStages`' `target_radii` and `noises`, and `WaveForgeWorld`'s `sounds` and
`proxy_colours`, are typed Dictionaries, so the inspector edits their keys and values as what they
are. A scene saved while they were untyped Dictionaries loads into them. A script gives them a
typed Dictionary: a typed variable or constant, `var radii: Dictionary[StringName, int] = {"far":
6}`, which takes plain String keys, or an assignment to a node whose class the script names. An
untyped Dictionary given through an untyped variable, `ClassDB.instantiate`'s say, is refused with
an error. `rules_files` and `scenes` stay untyped, since `scenes` takes a path or a `PackedScene`.

### Packs as data

`WaveForgeStages.pack_dictionary(text)` gives a pack as the plain data GDScript edits:
- a Dictionary of the pack file's fields (`version`, `stages`, `params`, `noises`, `water` and
  the rest);
- each stage a Dictionary of its `name`, `scale`, `persist` and `kind`;
- a kind a Dictionary of one key, the kind's name, holding its fields as a pack file writes them,
  so a Field is `{"Field": {"Add": [{"FastNoise": "hills"}, {"Constant": 1}]}}`;
- `None` a null, a tuple an Array, and a whole number an int.

`WaveForgeStages.pack_text(data)` writes such data back as the text of a pack file, which the node
loads as any other; a whole number may be an int or a float. Both are static and check the pack as
loading does. On data no pack holds, which they name by its place (`pack.stages[0].kind.Field`), or
a pack the library refuses, they report the reason as an error and give an empty result. A stack of
stages edited in the editor saves itself this way, so it holds nothing the library could not read
(`src/pack_data.rs`).

### Stacks

A `WaveForgeStack` (`addons/wave_forge/stack.gd`, a GDScript resource) is a pack as a stack of
stages the inspector edits: `stages`, an Array of `WaveForgeStackStage`s top to bottom, which the
inspector reorders by dragging, and `rest`, the pack's other fields as plain data. A stage
(`stack_stage.gd`) has its `name`, its `kind` as a pack names it, its `settings` (the kind's fields
as plain data, [Packs as data](#packs-as-data)), its `scale` and its `persist`. `read_pack_text`
makes a stack of a pack's text and `to_pack_text` saves the pack it holds; `rule_categories` lists
its Rules stages' categories at scale 1 and `add_scatter_on` adds the Scatter stage a scene dropped onto one
makes. A node given one in
`stack` generates that pack instead of `pack_file`, reading it again on every `start`, so a stack
edited in place and started again generates the edited pack; it warns when both are set. The
dock's Edit as a stack turns the selected node's `pack_file` into a stack the scene holds, as one
undo action. A script that runs before the editor has listed the project's classes, a headless
check say, preloads `stack.gd` and `stack_stage.gd` rather than naming their classes.

### Scenes

`scenes` binds a kind to a scene: a Scatter, Embed, Deposit or Spawn point's kind, an Assemble
piece's or Cave room's name, or a module of a Solve stage's rule set, so a dungeon's rooms and a
town's buildings bind the same way as trees. A module's scene is drawn in every cell of a town that
holds it, turned by the tile's rotation, a unit model scaled to the cell as `town_instance_sets`
gives it, so a town is drawn with no code. A module drawn from a lone mesh collides with that mesh
too, its triangles scaled to the cell as a concave shape, unless `set_collision_shape` gives it a
shape of its own, so a town drawn with no code is walked on and into as it is drawn. A value is a
`PackedScene`, or a path the node loads on Godot's loader threads when it starts (in a headless
Godot on its main thread, whose dummy renderer cannot create meshes and materials on several threads
at once), or an array of them: the kind's variants, of which each point takes the one its `variant` names
([packs.md](packs.md#scatter)), counting round the array again past its end, so a kind whose stage
draws four variants may be bound to two scenes. Placing waits until every scene has loaded. A
user's own models bind as variants exactly as the plugin's do. A scene holding
another extension's Rust resource has to be given as a `PackedScene`, since such a resource aborts
the process when loaded on a loader thread
([engine-integration.md](../architecture/engine-integration.md#godot-tiers-of-disclosure)).

Each scene is drawn one of two ways, chosen when it is bound:

- **A lone mesh:** a scene whose root is a `MeshInstance3D` without children or a script is drawn as
  one `RenderingServer` MultiMesh per chunk and kind, never as nodes (per block of 8 by 8 chunks
  for a stage that reaches 16 chunks or more, [Trees that reach far](#trees-that-reach-far)), with the instance's material
  override or surface override materials on a copy of its mesh. A point's MultiMesh takes no
  global illumination, as a prop's; an Assemble piece's, Cave room's or town module's is static, as a building's, so
  SDFGI and baked lighting take it in ([Global illumination](#global-illumination)).
- **Nodes:** any other scene is instantiated as nodes under the `WaveForgeStages` node, at the
  point's, piece's or town module's transform, and `instance_spawned(node, chunk, id)` names each,
  with the id `point_sets`, `stamps` or `town_instance_sets` gives it. A piece overlapping several chunks
  is placed once, by the chunk holding its footprint's centre. This is how a game hangs its own
  behaviour on generated content: a house module bound to a scene of the house's mesh and the
  game's own `Area3D` plays the game's sound when a player walks in, with no code in Wave Forge.

With `promotion_radius` at zero or more, a scene placed as nodes is so only in chunks within that
many chunks of the followed position. Farther out it is drawn as a MultiMesh of its first mesh,
depth first, where that mesh sits in the scene, or not at all if it has none, which suits a spawner
that should act only near the player. A chunk that crosses the radius as the player moves is placed
again, under the same budget, and `instance_spawned` names its nodes again.

#### Trees that reach far

A Scatter stage reaches as far as its radius in `target_radii` says, a few hundred metres for trees
in a view of open land. From 16 chunks on its MultiMeshes are drawn per block of 8 by 8 chunks, so
trees 320 m out on chunks of 8 m take some dozens of draws a kind rather than thousands; a block is
made again when a chunk of it arrives or goes. `stats()` counts them as `placed_draws`.

The reference vegetation shader shrinks a plant into the ground over the last quarter of its
stage's reach, measured on the ground plane from the followed position, so none appears or vanishes
at once and a camera high above sees the same trees as the player. It shrinks a vertex toward its
mesh's origin, which belongs at the plant's root. The node draws a plant whose shader has the uniform
`wave_forge_shrinks` with copies of its mesh and that material, on which it sets the two distances and
the followed position, `wave_forge_focus`; a material changed after a plant is first drawn does not
change the copy. A plant's own shader that wants it declares both and scales its vertices the same
way; without them a plant appears and goes with its chunk.

Beyond the trees the far ground draws the forest itself. `canopy_heights` gives a category that woods
cover a height, `{"forest_floor": 5.0}` say, and `canopy_stage` names the trees' stage. Over the
distance those trees shrink, the far ground rises to that height wherever its own category is one of
them, and takes the colour and the crowns of a canopy, `canopy_colour` in the reference ground shader.
So a forest reaches the horizon for no measurable frame time beyond the far ground's own
([measurements.md](../research/measurements.md), E86). Every level of the far ground
rises by its own categories and moves onto the next one's height, so no crack opens between them.
The canopy comes down to the ground along the edge of near ground, which carries none. It is a tone and
an outline, without single trees or a shadow on the ground beside it, so give the trees a reach at
which a tree is small on the screen: the hills and mountains presets use 20 chunks, 160 m. A ground
shader of a game's own reads the height from `CUSTOM1`, its own level's and the next one's, and the
uniforms `wave_forge_canopy` and `wave_forge_focus`.

**Pooling.** A scene whose root script defines `_wave_forge_reset()` is pooled. When its chunk is
dropped or crosses the promotion radius, each of its nodes is reset by that method, while still in
the tree, then taken out of the tree and kept for the next placement of the same kind, which moves
it and announces it with `instance_spawned` as if it were new. A scene without the method is always
instantiated fresh, so a node's script state (a chest opened, a timer running) never carries into
another place unless the scene clears it itself. A pool only holds nodes that were placed at the
same time before, so it never outgrows the most its kind has had placed; the pools are freed with
the node. A node the game frees itself is forgotten, never reused. Reusing a node is cheaper than
instantiating one, though placing either one is cheap next to the placing budget
([measurements.md](../research/measurements.md), E44 and E51).

Chunks are placed nearest the followed position first, each whole, until `placement_budget_ms` is
spent, so a frame can go over by one chunk's placing. Everything a chunk placed is freed when the
chunk is dropped; a point removed by an edit is gone from its chunk, so its scene is never placed
again. Every chunk the stages hold is placed, those generated beyond the view for a stage that reads
them included.

### Road decals

`curve_decals` lays a decal along the curves of a Region, Rivers, Network or TableCurves stage,
roads say: a stage name to a scene whose root is a `Decal`. Each curve is cut into pieces from its
start, each as long as the curve is wide where it begins, its values being its radius in cells as an
Apply stage reads them, so a square texture stays square (`wave_forge::decals::curve_decals`). Every
piece gets an instance of the scene, turned along the curve, as wide as the piece (`size.z`) and a
fiftieth longer (`size.x`), standing on the ground of `ground_stage` at its middle: a texture
filtered at a decal's very end fades toward its border, so neighbours overlap by a hair rather
than leave a hairline between them. The scene's own
`Decal` keeps its textures, modulate, fades and projection depth (`size.y`), so the depth is what
covers a road climbing or falling within a piece. A chunk keeps the pieces whose middle stands in
it, so neighbouring chunks meet without a gap or a doubled decal, and the chunks with ground within
`decal_radius` of the followed position get theirs, a few a frame, nearest first.

`start` refuses a stage that makes no curves, one that is not a target, and decals with no
`ground_stage` to stand on. Decals draw on every renderer.

### Global illumination

What the node draws itself takes the global illumination of its content class, as
`GeometryInstance3D`'s `gi_mode` would set it
([engine-integration.md](../architecture/engine-integration.md#content-classes)): the ground and
Assemble pieces drawn as MultiMeshes are static, so SDFGI and baked lighting take them in; grass
and Scatter points drawn as MultiMeshes take none, being many, small and swaying. Scenes placed as
nodes keep their own `gi_mode`, and `WaveForgeWorld` leaves drawing, and so this, to the game: a
city's modules are buildings, static.

### Ground and colliders

With `ground_stage` set, the node builds each chunk's ground once the fields of the chunk and the
eight around it have arrived ([packs.md](packs.md#ground)): a mesh through the `RenderingServer`,
drawn with `ground_material`, whose surface holds full detail and the coarser levels as its `lods`,
skirts included. Godot draws a coarser level once its error, seen from the camera, shrinks below
the viewport's `mesh_lod_threshold` in pixels (1 by default), and ends at the first level that does
not, in order of key; so a level's key is its error in world units, or a finer level's when that
is larger, and the smallest positive float for a level that strays nowhere, since Godot skips a key
that is not positive. Of levels with the same key, the coarsest is drawn. Within `collider_radius` of the
followed chunk, each chunk gets one static body holding its ground as a `HeightMapShape3D` and its
towns' modules as the shapes `set_collision_shape` assigned, every shape added before the body
joins the space. A height map's
samples are one unit apart, so it is scaled by the cell's width, which needs cells as wide as they
are deep. Ground and bodies go when their chunk's field is dropped or the player moves away.

With `ground_material_stage` set, a chunk's ground also waits for that stage's categories of
itself and of the chunks beyond its far edges ([packs.md](packs.md#ground)), and gets a copy of
its material of its own. The copy takes three shader parameters: `wave_forge_materials`, a texture
of one texel per ground vertex holding its category in the red channel as id / 255;
`wave_forge_cell`, the cell's width along x and z; and `wave_forge_palette`, a 256 by 1 texture of
a colour per category from `ground_palette`, categories past its end taking colours of their own.
With `ground_material` empty, the copy is of the reference ground shader
(`addons/wave_forge/shaders/ground.gdshader`, [Reference shaders](#reference-shaders)), which draws
the materials of the four vertices around every fragment, asset free and on every renderer,
Compatibility included. Each material is weighted by how near its vertices are plus a noise of its
own, so materials meet along a broken line rather than the grid's. Each material also has a
micro-height of its own, from `ground_relief` (per category, by index as `ground_palette`: how much
of it is pebbles, round stones in about half the cells of a grid; cracks, plates parted by narrow
cracks along the edges of a cellular noise; and tufts, fine bumps; and how wide one feature is in world units,
`wave_forge::GroundRelief`), fine tufts for a category given none. Where materials meet, the
micro-height raises each by up to `relief_blend` (0.6) and the one standing higher wins, so sand
settles between pebbles and rock plates stand out of their cracks; near the camera it bumps the
surface and grains its colour. Steep ground turns to rock by
its slope: the ground's own colour muted and banded in strata, with a soft border on walls, where
the per-column materials would otherwise streak down. Gullies run down steep ground along its fall
line, from a ridged noise over the ground plane that changes little down a slope and much along it,
each groove darker and leaning the normal into it: finer than a column, so a wall too narrow for
the Erode stage, the canyon's mesas say, still shows them. A broad noise varies the colour across
the land. Its parameters set
the look: `rock_colour` (whose alpha, above zero, replaces the muted colour with its own),
`rock_slope` (the slopes, one minus the normal's height, where rock starts and has taken over),
`strata`, `gullies`, `edge_noise`, `macro_variation`, `relief_blend` and `detail`, all on by
default; zero noise and
`rock_slope` beyond 1 draw the palette's colours alone. A game sets them on a `ShaderMaterial` of
the reference shader given as `ground_material`, whose parameters every chunk's copy keeps. What
the shader costs is in [measurements.md](../research/measurements.md) (E58, and E66 and E69 for
the micro-heights).

A category can be drawn with a texture set instead of its colour and relief.
`ground_texture_layers` gives each category the layer of a set in two texture arrays,
`ground_albedo_height` (the colour, sRGB, with the height in alpha) and `ground_normal_roughness`
(the OpenGL normal with the roughness in alpha), or, with neither given, in the plugin's own eight:
0 grass, 1 dirt, 2 gravel, 3 sand, 4 rock, 5 cliff, 6 snow and 7 mud, ambientCG's CC0 Grass004,
Ground106, Gravel022, Ground080, Rock060, Rock051, Snow010A and Ground071, kept in
`addons/wave_forge/ground_textures/` with their licence (`LICENSE_ambientCG.txt`) and written at
1024 texels a side by `tools/make_ground_textures.gd`. The shader samples a set in world space, so
it runs on across chunks with no seam: from above, and on steep ground from the sides as well,
weighted by the normal, each sample blended by a broad noise with a second one turned and scaled,
so its tiles do not repeat. Where materials meet, the set's height takes the relief's place; its
normal leans the ground at every distance, its mipmaps fading it; and its roughness moves the
material's `roughness` by `texture_roughness` (0.25), since photographed sets read glossier than
ground does in sunlight. `texture_size` (3 world units a tile) and `texture_normal` (1) set the
rest. Steep ground does not turn a textured category to rock, so a cliff set draws its own cliff;
the channels, the gullies and the broad variation darken and tint it as they do a colour. A
textured category's palette colour, which its grass and the far ground draw it in, is its set's
mean colour, and the far ground draws no textures. Its ramp tints the set by as much as it moves
that mean, so a meadow's grass set dries up the hills as a meadow's colour does, and the near
ground seen from afar meets the far ground's ramped colour. The node stacks the plugin's sets into texture
arrays with mipmaps when it first starts, and keeps them when it starts again, as an editor preview
does on every change. Stacking takes about half a second, and the arrays hold about 89 MB of
video memory ([measurements.md](../research/measurements.md) E70, where the textured shader also costs
no more than the procedural one). Without a renderer, as headless, a given array keeps no data to
take a mean from, and its categories keep their palette colours. The sets are 12 MB; a game that
draws no textures, or brings its own arrays (imported as VRAM-compressed `Texture2DArray`s, say),
can leave them out of an export with `addons/wave_forge/ground_textures/*` in the export preset's
filters to exclude. `render_ground.gd -- textured` draws the ground check's pack with the sand,
rock and grass sets.

With `ground_cavity_stage`, `ground_wetness_stage` or `ground_cover_stage` set to field stages at
the ground's scale, a chunk's ground also waits for their values at its vertices, those beyond its
far edges included, and its copy takes them as `wave_forge_channels`: three floats a vertex, the
cavity in red, the wetness in green and the cover in blue, laid out as the material ids and shared
exactly along chunk edges (`wave_forge::ground_values`, `ground_channels`). The reference shader
blends them between the vertices as it blends the materials: a cavity darkens the ground by up to
`cavity_darkening`, and wetness darkens it by up to `wet_darkening` and smooths it toward
`wet_roughness`. The cover, the grass's own cover stage say, tints the ground toward `cover_colour`
by up to `cover_tint`, coming in where the grass's blades shrink away ([Grass](#grass)): where the blades stand the ground is as it is, and beyond
them covered ground reads as the same meadow, so the grass's edge leaves no ring. Without grass
the cover tints nothing. Compatibility has
no screen-space ambient occlusion, so a cavity stage is how its ground gets darker hollows; one is a
field like `Clamp(Mul(Sub(Input("around"), Input("height")), Constant(0.5)), 0.0, 1.0)` over a Blur
of the height named `around`. Without either, the texture is black and changes nothing. Loading
refuses a channel stage that is no field.
`ground_shader_code()` gives its code, to start a game's own shader from; a game's
`ground_material` has to be a `ShaderMaterial` taking the same parameters. `ground_material_of(chunk)` gives a chunk's copy. Loading refuses a
`ground_material_stage` that is no Rules, Nearest, Painted, Wfc, Wang or Area stage, and a `ground_material` that is no
`ShaderMaterial` beside it.

### Navigation

Within `navigation_radius` of the followed chunk, each chunk gets a navigation region in the
viewport's navigation map, baked on the navigation server's threads from what its body would hold:
its ground at full detail, its volume's surface, and its towns' modules with the shapes
`set_collision_shape` assigned. The source (`wave_forge::surface_nav_source`) holds the chunk's
triangles and its neighbours' out to a border, the agent's radius in cells and three more, so
regions baked apart meet on the same vertices, and starts on a whole number of the map's cell
height for the same reason. A chunk is baked once it and every neighbour inside the world have
their ground and surface, so navigation reaches a chunk less far than the ground, and again when
any of them changes, keeping its last mesh until the new one is in. One bake is started a frame,
nearest first, and only on a frame that has spent under 0.5 ms of Godot's thread so far, since
starting one costs up to a millisecond and P1 bounds the node's own time at 2 ms a frame
([measurements.md](../research/measurements.md) E71). If no frame has been that quiet for a quarter
of a second, the next starts one however busy it is, so navigation keeps up with a player who never
stops even where every frame brings new ground (L58). `navigation_template` gives the agent's size, climb and
slope; its cell size and height are replaced by the map's. `navigation_chunks()` lists the chunks
whose mesh is in the map, and `navigation_ready(chunk)` names each as it goes in. Since Godot 4.4 a
map takes a region's new mesh in some frames after it is set, so both are reported only once the
map owns a point of the new mesh, and a path asked for on the signal itself finds it; a chunk baked
again keeps its old mesh, listed, until then. A played world
(`play_directory`) gets the same navigation as a generated one. The regions take no asynchronous
iterations: a region given new meshes while one was under way stopped the map synchronising in
Godot 4.7.2.

### Grass

With `grass_stage` set, every chunk within `grass_radius` of the followed position whose ground is
built gets grass, a few chunks a frame, nearest first, and loses it when it leaves the radius. All
chunks share a few MultiMeshes of blades, each blade with the identity transform, so their buffers
are uploaded once: one of `grass_per_cell` blades per column, and smaller ones of a half, a quarter
and an eighth of them, a column's first by rank. Each chunk draws, as an instance of its own, the
smallest that holds every blade the shader shows on it while the viewport's camera stays within a
metre of where it stood (`wave_forge::grass_blades_needed`), and moves to another once the camera
has gone farther; the blades are the same in each, so a chunk far away costs less and looks the
same.
Its copy of the grass material holds `wave_forge_cover` (the chunk's cover per column, one byte
each), `wave_forge_heights` (the ground's height per vertex, one float each), `wave_forge_cell`,
`wave_forge_per_column` (its MultiMesh's blades per column), `wave_forge_blades` (a full one's) and
`wave_forge_chunk`, and, when the ground has materials, the ground material's
`wave_forge_materials` and `wave_forge_palette`. The reference grass shader
(`addons/wave_forge/shaders/grass.gdshader`; `grass_shader_code()` gives its code) gives a blade its
column and its rank in it, a hashed place, and shows it only where a hash is below the column's
cover. Blades grow in clumps, the cells of a cellular noise `clump_size` wide (1.5): a clump's
blades share a height, a lean its way (`clump_lean`, 0.15) and a colour, a share of the clumps
(`dry_clumps`, 0.2) dry toward `dry_colour`, a measured dry grass. A blade's base takes the ground's
colour under it, as far as `ground_tint` (0.6); its normal is mostly the sky's, rounded across it,
so a meadow is lit evenly; and a blade seen edge-on widens by half, to keep its cover. From
`thin_distance.x` to `thin_distance.y` from the camera (4 to 14 units) fewer blades show, a column's
first by rank, down to `thin_keep` (0.12) of them, each wider by as much as their number fell. A
blade stands on the ground's heights, blended between vertices, and sways in the global shader parameter
`wave_forge_wind` (a direction along x and z, a strength at the tip, a speed), which the node
registers blowing gently along +x unless the project's settings declare it. Blades shrink away by
how many chunks they lie from the followed chunk's centre along the farther axis, so the fade
follows the square of chunks that have grass wherever the camera is: over the outer chunk of that
square, or the outer half of it with a `grass_radius` of 0. The node hands every grass and ground
copy the band (`wave_forge_fade`, in chunks), a chunk's width (`wave_forge_span`) and that centre
(`wave_forge_focus`), and moves the centre when the followed chunk changes, so the grass thins out
before its edge rather than stopping at it; the ground's cover channel tints in over the same
band. Grass casts no shadow,
takes no GI, and is bounded by its chunk rather than by its blades, which the shader moves. It
draws on every renderer, Compatibility included. `grass_chunks()` lists the chunks with grass and
`grass_material_of(chunk)` gives a chunk's material. Loading refuses a `grass_stage` the pack does
not have, or grass without `ground_stage`. What it costs is in
[measurements.md](../research/measurements.md) (E45, and E65 for the thinning).

### Wind

`wave_forge_wind` is a global shader parameter, a `vec4`: a direction along x and z, a strength
in world units, and a speed. The extension registers it as it loads, before any scene, blowing
gently along +x, unless the project's settings declare it (Project Settings, Shader Globals); a game
changes it with `RenderingServer.global_shader_parameter_set`. The grass shader reads it, and so does
the reference vegetation shader, which `vegetation_shader_code()` gives: on a plant's mesh bound in
`scenes`, it bends the plant downwind, more the higher up a vertex is (up to `bend_height`) and the
less stiff the plant, keeping each vertex's distance from the root, and flutters its outer parts
along their normals, after GPU Gems 3, chapter 16. Every MultiMesh the node places, one per chunk,
kind and variant or per block of them, carries each instance's custom data: its phase in the wind, as a fraction of a turn
hashed from its id, and its stiffness, a point's scale, so every plant's top sways by about the
wind's strength in world units, a larger plant leaning less, and no two move alike; then the
point's random and its first appearance value, as floats, since Compatibility keeps custom data at
half precision. Its colour is white. The vegetation shader varies a plant's colour by its random,
brighter and warmer or darker and cooler, as far as `variation` (0.15), and takes it toward
`dry_albedo`, a measured dry grass, as its first appearance value rises, as far as `dryness` (0.6).

## Checking it

`wave_forge_godot/verify.sh` builds the extension and runs `godot/verify.gd` (the WFC world, with
colliders and navigation), `godot/verify_stages.gd` (the valley pack, its ground, and a walk
through a town), `godot/verify_tables.gd` (tables of facts given from GDScript),
`godot/verify_painted.gd` (a painted map given from GDScript), `godot/verify_wfc.gd` (a Wfc stage
solving a template learnt from an image) and
`godot/verify_noise.gd` (a `FastNoiseLite` resource read through a pack), `godot/verify_edits.gd`
(a felled tree and raised ground through an edits log and a save, and cut grass growing back) and
`godot/verify_assemble.gd` (a village's pieces placed by their transforms) and
`godot/verify_scenes.gd` (scenes bound to trees and pieces, as MultiMeshes and as nodes),
`godot/verify_pooling.gd` (pooled scenes reused and reset, others never) and
`godot/verify_ground.gd` (the ground's materials per category, and grass) and
`godot/verify_sound.gd` (the city's surfaces, interiors, emitters and the node's sound) and
`godot/verify_names.gd` (a location's name through a translation) and `godot/verify_occlusion.gd`
(the city's occluders, and the node's) and `godot/verify_proxies.gd` (a proxy for every generated
chunk) in a real headless Godot. `render_occlusion.sh` measures what occluders cull and cost from
above the city and from a street, and `render_proxies.sh` checks that a chunk's modules draw near
and its proxy far, never both. `render_ground.sh` renders the ground's materials and grass to pictures, to look at, times
grass and the ground shader, and checks that trees drawn with the vegetation shader move in the wind and stand still
without it.
How to run it in the dev container and in CI is in [environment.md](../guides/environment.md), and
what the checks assert is in [testing.md](../guides/testing.md).
