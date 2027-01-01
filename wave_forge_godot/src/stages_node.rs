//! A world generated from a pack of stages (docs/reference/godot.md), for Godot.
//!
//! The node is a thin surface over [`wave_forge::stages::StageWorker`]: it loads a pack and the
//! rule sets its Solve stages name, runs the stages on a thread of their own around the position
//! the game hands it, and gives each product to the game as Godot data: a field's values, a town
//! chunk's tiles and height, points as MultiMesh buffers per kind.
//!
//! It also builds the ground a player walks on: a mesh per chunk from a height field stage, drawn
//! through the `RenderingServer`, and near the player one static body per chunk holding the ground
//! as a height map and the town's modules as the shapes the game assigned them, built through the
//! `PhysicsServer3D` with every shape added before the body joins the space.

use crate::audio::{EmitterPlayers, InteriorBuses, RegionAudio};
use crate::concave::Triangle;
use crate::decals::RegionDecals;
use crate::gi::Gi;
use crate::grass::{Grass, GrassFade};
use crate::lods::{add_far_surface, add_levelled_surface, godot_triangles, levelled_mesh};
use crate::occlusion::Occluders;
use crate::placements::{Item, Placements};
use crate::radius;
use crate::stage_navigation::StageNavigation;
use crate::timings::Timings;
use crate::turns::{Turns, Work};
use crate::{BODIES_PER_FRAME, RECENT_FRAMES, SIGNALS_BUDGET_MS, from_vector, local_id, to_vector};
use godot::builtin::math::ApproxEq;
use godot::classes::base_material_3d::{Flags, ShadingMode};
use godot::classes::image::Format as ImageFormat;
use godot::classes::physics_server_3d::BodyMode;
use godot::classes::rendering_server::ArrayType;
use godot::classes::rendering_server::MultimeshTransformFormat;
use godot::classes::rendering_server::PrimitiveType;
use godot::classes::{
    ArrayMesh, AudioStream, BoxMesh, CollisionShape3D, ConcavePolygonShape3D, Engine,
    FastNoiseLite, FileAccess, HeightMapShape3D, INode, Image, ImageTexture, Material,
    MeshInstance3D, MeshLibrary, NavigationMesh, NavigationServer3D, Node, Node3D, PhysicsServer3D,
    RenderingServer, ResourceSaver, ShaderMaterial, Shape3D, StandardMaterial3D, StaticBody3D,
    Texture2D, Texture2DArray,
};
use godot::global::Error;
use godot::obj::EngineEnum;
use godot::prelude::*;
use godot::register::info::{PropertyHint, PropertyHintInfo, PropertyInfo};
use std::collections::HashSet;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::Arc;
use wave_forge::DirectoryStore;
use wave_forge::ambience::chunk_ambience;
use wave_forge::decals::curve_decals;
use wave_forge::loader::{RuleFile, parse_rule_file};
use wave_forge::noise::{
    CellularDistanceFunction, CellularReturnType, DomainWarpFractalType, DomainWarpType,
    FractalType, NoiseConfig, NoiseType,
};
use wave_forge::stages::brushes::{Brush, Canvas, stroke};
use wave_forge::stages::regions::CurveId;
use wave_forge::stages::{
    AmbienceKind, Column, Edit, Edits, Facts, Field, GivenRow, Judgement, MAX_CATEGORIES, Pack,
    Painting, ParamDef, Point, PointId, Rejection, RowId, RunProgress, Runtime, Save, Site, SiteId,
    StageError, StageEvent, StageKind, StageTiming, StageWorker, TableKind, Value,
};
use wave_forge::towns::WfcTowns;
use wave_forge::{
    Chunk, ChunkCoord, ChunkShape, FarGround, FarLevel, FocusPoint, GroundMesh, GroundRelief,
    InstanceSet, RegionTags, SurfaceWorker, VolumeMesh, WaterMesh, YUpSpace, far_chunks_drawn,
    far_chunks_reading, far_ground, far_ground_categories, far_ground_coarser, far_ground_values,
    far_level_ground, far_levels, far_morphs, far_skirt, far_steps, ground, ground_channels,
    ground_height, ground_materials, ground_readers, ground_values, volume_height, water_banks,
    water_surface,
};

/// Generates a world from a pack of stages around a position the game keeps handing it.
///
/// Set `pack_file`, the rule files its Solve stages name and the stages to generate, call
/// [`WaveForgeStages::start`], then [`WaveForgeStages::follow`] as the player moves, and read each
/// chunk the `stage_ready` signal names.
#[derive(GodotClass)]
#[class(tool, base = Node)]
pub struct WaveForgeStages {
    base: Base<Node>,

    /// The pack of stages to generate: a `*.world.ron` file.
    #[export_group(name = "Pack")]
    #[export(file = "*.ron")]
    pack_file: GString,
    /// The pack as a stack of stages the inspector edits, a `WaveForgeStack` of the plugin, which
    /// the node generates instead of `pack_file` when set.
    #[export]
    stack: Option<Gd<Resource>>,
    /// The rule sets Solve stages name, as name to rule file path.
    #[export]
    rules_files: VarDictionary,
    /// The stages to generate around the followed position; what they read comes with them.
    #[export]
    targets: PackedStringArray,
    /// Noises that replace the ones the pack names, as name to `FastNoiseLite` resource: a Field
    /// stage reading `FastNoise(name)` then gives exactly what the resource's `get_noise_2d` gives
    /// at each column's centre in cells.
    #[export]
    noises: Dictionary<StringName, Option<Gd<FastNoiseLite>>>,
    /// Values of the pack's parameters, as name to number, which `start` gives the stages; a
    /// parameter left out keeps its default ([packs.md](packs.md#parameters)). The inspector shows
    /// each as a slider over its range, `params/<name>`, which the scene saves and which changes
    /// the running stages as it moves; `update_params` does the same from code.
    #[var]
    params: VarDictionary,
    /// The pack file whose parameters the inspector lists, and them, read when it asks.
    listed_params: Option<(GString, BTreeMap<String, ParamDef>)>,
    /// Whether to start as soon as the node enters the scene tree, when the game runs.
    #[export]
    start_on_ready: bool,
    /// Whether to start in the editor too, as a preview a brush paints on; the editor plugin
    /// follows the editor's camera with it.
    #[export]
    preview_in_editor: bool,
    /// The edits of the world as text, `edits_log`'s: what brushes painted in the editor, which
    /// the scene saves and `start` applies. Setting it replaces the edits, as `set_edits_log` does.
    #[export(multiline)]
    #[var(get = edits_log, set = set_edits_text)]
    edits_text: PhantomVar<GString>,
    /// Maps painted in the editor, painting names to `Image`s, which the scene saves and `start`
    /// gives the Painted stages that read them, as `give_painting` does. `paint_map` paints into
    /// them, and setting it while the world runs gives each again.
    #[export]
    #[var(get = get_paintings, set = set_paintings)]
    paintings: VarDictionary,
    /// Starts the node, or starts it again with its settings as they are now: in the editor, the
    /// preview. The same as `start`.
    #[export_tool_button(fn = Self::regenerate, name = "Start or regenerate", icon = "Reload")]
    regenerate_button: PhantomVar<Callable>,
    /// Takes a new `seed` at random, and starts again if the node is running.
    #[export_tool_button(fn = Self::reroll_seed, name = "Reroll seed", icon = "RandomNumberGenerator")]
    reroll_button: PhantomVar<Callable>,
    /// Bakes the chunks within `view_radius` of the followed one, as `bake` does, into a scene saved
    /// at `bake_path`.
    #[export_tool_button(fn = Self::bake_view, name = "Bake the view", icon = "PackedScene")]
    bake_button: PhantomVar<Callable>,
    /// Adds a sun and a sky to the scene, each only if it has none: plain Godot nodes copied from the
    /// addon's `sun_and_sky.tscn`, which the scene then owns, as Godot's own "Add Sun to Scene"
    /// does (docs/reference/godot.md, "First look").
    #[export_tool_button(fn = Self::add_sun_and_sky, name = "Add sun and sky", icon = "DirectionalLight3D")]
    sun_and_sky_button: PhantomVar<Callable>,
    /// Where "Bake the view" saves the scene it bakes.
    #[export(file = "*.tscn")]
    bake_path: GString,

    /// Every choice in the world derives from this.
    #[export_group(name = "World")]
    #[export]
    seed: i64,
    /// The cells of one chunk: columns along the lattice's x and y, and the height of a town's
    /// chunks along z.
    #[export]
    chunk_cells: Vector3i,
    /// How large one cell is in Godot's world units, along Godot's axes.
    #[export]
    cell_size: Vector3,

    /// How many chunks to keep generated around the followed position.
    #[export_group(name = "Streaming")]
    #[export]
    view_radius: i32,
    /// Whether to follow the viewport's current camera each frame while the game runs, so a world
    /// generates around the player with no code. A script that calls `follow` takes over, turning
    /// it off; in the editor the plugin follows the editor's camera instead.
    #[export]
    follow_camera: bool,
    /// A radius of its own for some targets, as stage name to chunks, the others keeping
    /// `view_radius`: ground far out, locations nearer and clutter nearest, say.
    #[export]
    target_radii: Dictionary<StringName, i32>,

    /// The field stage the ground is built from, a height in cells per column; empty for no
    /// ground. It has to be generated, as a target or as what a target reads. A chunk's ground
    /// needs the fields of the chunks around it, so it reaches one chunk less than the view.
    #[export_group(name = "Ground")]
    #[export]
    ground_stage: GString,
    /// The material the ground is drawn with; none draws it with Godot's default.
    #[export]
    ground_material: Option<Gd<Material>>,
    /// A Rules, Nearest, Painted, Wfc, Wang or Area stage at the ground's scale whose categories
    /// are the ground's materials; empty for none. Each chunk's ground then gets its own copy of
    /// `ground_material`, which has to be a `ShaderMaterial` taking `wave_forge_materials`,
    /// `wave_forge_cell` and `wave_forge_palette`, or of the reference ground shader when
    /// `ground_material` is empty.
    #[export]
    ground_material_stage: GString,
    /// A colour per category of `ground_material_stage`, by index; categories past its end take
    /// colours of their own from their index.
    #[export]
    ground_palette: PackedColorArray,
    /// Per category of `ground_material_stage`, by index as `ground_palette`: the colour its ramp
    /// runs toward from its palette colour. A category past its end has no ramp.
    #[export]
    ground_ramp_colours: PackedColorArray,
    /// Per category, by index: how far the ground's height (0 to 1 over `ground_ramp_heights`),
    /// its slope (0 flat to 1 sheer), its cavity and its wetness each move the category's colour
    /// along its ramp, from -1 to 1, summed and clamped to the ramp. A category past its end has no
    /// ramp.
    #[export]
    ground_ramp_drivers: PackedVector4Array,
    /// The heights, in Godot's world units, over which a ramp's height runs from 0 to 1.
    #[export]
    ground_ramp_heights: Vector2,
    /// Per category, by index: its micro-height in the reference ground shader, how much of it is
    /// pebbles, cracks and tufts, and how wide one of its features is in world units
    /// (`wave_forge::GroundRelief`). A category past its end has the default, fine tufts.
    #[export]
    ground_relief: PackedVector4Array,
    /// Per category, by index: the layer of the texture set the reference ground shader draws it
    /// with instead of its colour and relief, or -1 for its colour, as for a category past its end.
    /// Without `ground_albedo_height` the layers are the plugin's own sets: 0 grass, 1 dirt,
    /// 2 gravel, 3 sand, 4 rock, 5 cliff, 6 snow, 7 mud. Its palette colour, which its grass and
    /// the far ground draw it in, is the set's mean, and its ramp tints the set.
    #[export]
    ground_texture_layers: PackedInt32Array,
    /// The texture sets of `ground_texture_layers`, one layer each: its colour with its height in
    /// alpha. Empty for the plugin's own sets; given, `ground_normal_roughness` is given too, with
    /// as many layers.
    #[export]
    ground_albedo_height: Option<Gd<Texture2DArray>>,
    /// The texture sets' OpenGL normals with their roughness in alpha, by layer as
    /// `ground_albedo_height`.
    #[export]
    ground_normal_roughness: Option<Gd<Texture2DArray>>,
    /// A field stage at the ground's scale whose values, 0 to 1, darken the ground's hollows: its
    /// cavity, handed to the ground material with `ground_material_stage`'s categories, in the red
    /// channel of `wave_forge_channels`. Empty for none.
    #[export]
    ground_cavity_stage: GString,
    /// A field stage at the ground's scale whose values, 0 to 1, darken and smooth wet ground, in
    /// the green channel of `wave_forge_channels`. Empty for none.
    #[export]
    ground_wetness_stage: GString,
    /// A field stage at the ground's scale whose values, 0 to 1, tint the ground toward its grass's
    /// colour where the grass fades out, in the blue channel of `wave_forge_channels`: the grass's
    /// cover, so covered ground beyond the grass's radius reads as the same meadow. Empty for none.
    #[export]
    ground_cover_stage: GString,
    /// The material the pack's sea is drawn with: a plane at its water level under the followed
    /// chunk, as wide as the view. Empty, or a pack without water, draws no sea.
    #[export]
    sea_material: Option<Gd<Material>>,
    /// A field stage at the ground's scale holding the level of the lakes' and rivers' water, in
    /// cells like `ground_stage`'s: each chunk whose ground is drawn also gets its water, where the
    /// level stands above the ground (`wave_forge::water_surface`). Empty for none.
    #[export]
    water_stage: GString,
    /// The material the lakes and rivers are drawn with; empty draws them with `sea_material`, and
    /// with neither, as with the sea, they are not drawn.
    #[export]
    water_material: Option<Gd<Material>>,
    /// A coarse field stage the far ground is drawn from beyond the near ground, a height in cells
    /// per column like `ground_stage`'s; empty for none. Give it a radius of its own in
    /// `target_radii`, as far as the ground should reach; a coarse chunk's far ground needs the
    /// fields around it, so it reaches one coarse chunk less. It is drawn with `ground_material`,
    /// or with `far_ground_material_stage`'s colours.
    #[export]
    far_ground_stage: GString,
    /// A Rules stage at `far_ground_stage`'s scale whose categories colour the far ground: each
    /// vertex in the colour `ground_palette` gives the category of `ground_material_stage` of the
    /// same name, or in a colour of its own for a category that stage does not name; empty to draw
    /// the far ground with `ground_material` alone. Give it the far ground's radius in
    /// `target_radii`.
    #[export]
    far_ground_material_stage: GString,
    /// A field stage at `far_ground_stage`'s scale whose values, 0 to 1, darken the far ground as
    /// `ground_cavity_stage`'s darken the ground: its copies of the ground material, with
    /// `far_ground_material_stage`, take them per vertex as the cavity of their channels. A Horizon
    /// stage over the far height shades its valleys. Give it the far ground's radius in
    /// `target_radii`; empty for none.
    #[export]
    far_ground_cavity_stage: GString,
    /// How high the trees stand, in world units, on each category of `far_ground_material_stage`
    /// and its coarser ones that a forest covers, by its name: beyond the trees `canopy_stage`
    /// places, the far ground rises by it and takes `ground_material`'s `canopy_colour`, so the
    /// forest goes on to the horizon. Empty for none.
    #[export]
    canopy_heights: Dictionary<StringName, f32>,
    /// The stage whose trees `canopy_heights` goes on from: the far ground rises over the distances
    /// they shrink into the ground at, the last quarter of its radius. Needs `canopy_heights`.
    #[export]
    canopy_stage: GString,
    /// Coarser field stages the far ground goes on from beyond `far_ground_stage`, finest first,
    /// each a height in cells at a scale that is a whole multiple of the one before it: the further
    /// away, the coarser the ground, so it reaches tens of kilometres. Give each its radius in
    /// `target_radii`; a level ends a chunk of its own and one of the next level's short of it. The
    /// ground moves smoothly from each level to the next. Needs `ground_material_stage`, and a
    /// stage in `far_ground_coarser_material_stages` for each.
    #[export]
    far_ground_coarser_stages: PackedStringArray,
    /// For each of `far_ground_coarser_stages`, the Rules stage at its scale that colours it, as
    /// `far_ground_material_stage` colours the first level. Give each its level's radius in
    /// `target_radii`.
    #[export]
    far_ground_coarser_material_stages: PackedStringArray,
    /// The planet's radius in world units, which the ground, the far ground and the sea curve away
    /// by, so distant land sinks below the horizon; 0 for a flat world. The Earth's look has 7 320 000 m,
    /// more than its 6 371 000 since air bends light along the ground. It moves what is drawn, by a
    /// millimetre at 120 m: bodies and heights stay on the flat plane. Drawn by the reference ground and
    /// water shaders; a shader of a game's own reads `wave_forge_curvature`.
    #[export]
    planet_radius: f32,

    /// A Volume or Carve stage at scale 1 whose surface is drawn and, within `collider_radius`,
    /// collided with, for overhangs and caves; empty for none. It has to be generated, as a target or as
    /// what a target reads. A chunk's surface needs the volumes of the chunks around it, so it
    /// reaches one chunk less than the view.
    #[export_group(name = "Volume")]
    #[export]
    volume_stage: GString,
    /// The material the volume's surface is drawn with; none draws it with Godot's default, or,
    /// for a stage with materials, with each vertex in its material's colour.
    #[export]
    volume_material: Option<Gd<Material>>,
    /// How long a frame may spend drawing volume surfaces meshed on the surface thread, in
    /// milliseconds; one is drawn a frame whatever it costs.
    #[export]
    volume_budget_ms: f64,
    /// A colour per material of `volume_stage`, by index, which each vertex of its surface carries
    /// as its colour; materials past its end take colours of their own from their index.
    #[export]
    volume_palette: PackedColorArray,
    /// A Volume, Carve or Aquifer stage at scale 1 whose surface is drawn as fluid, never collided
    /// with: water and lava in the caves of `volume_stage`, say; empty for none. Its surfaces are
    /// meshed and drawn as the volume's are, within the same `volume_budget_ms`.
    #[export]
    fluid_stage: GString,
    /// The material the fluid's surface is drawn with; none draws it with the reference fluid
    /// shader, each vertex in its material's colour from `fluid_palette`, its alpha the fluid's
    /// opacity, glowing as `fluid_glow` says, seen from both sides.
    #[export]
    fluid_material: Option<Gd<Material>>,
    /// A colour per material of `fluid_stage`, by index, as `volume_palette` is for the volume.
    #[export]
    fluid_palette: PackedColorArray,
    /// How brightly each material of `fluid_stage` glows, by index, as a multiple of its colour:
    /// lava's glow, say. Each vertex carries its material's in its first UV; materials past its
    /// end do not glow.
    #[export]
    fluid_glow: PackedFloat32Array,

    /// A field stage whose value per column, from 0 to 1, is how much of it grass covers; empty for
    /// no grass. Grass stands on the ground, so it needs `ground_stage`.
    #[export_group(name = "Grass")]
    #[export]
    grass_stage: GString,
    /// Blades per column where the cover is 1.
    #[export]
    grass_per_cell: i32,
    /// How many chunks around the followed position get grass.
    #[export]
    grass_radius: i32,
    /// The material grass is drawn with: a `ShaderMaterial` taking the reference grass shader's
    /// parameters, or empty for the reference grass shader itself.
    #[export]
    grass_material: Option<Gd<Material>>,

    /// How many chunks around the followed position get colliders: the ground, and every town's
    /// modules that have a shape (`set_collision_shape`). Below zero, none.
    #[export_group(name = "Physics")]
    #[export]
    collider_radius: i32,

    /// How many chunks around the followed position get a navigation region, baked on the
    /// navigation server's threads from what their colliders hold: the ground, the volume's
    /// surface, and every town's modules that have a shape. A chunk is baked once it and its
    /// neighbours inside the world have all of that, so navigation reaches a chunk less far than
    /// the ground. Below zero, none.
    #[export_group(name = "Navigation")]
    #[export]
    navigation_radius: i32,
    /// The settings chunks are baked with: agent size, climb, slope, partitioning. Its cell size
    /// and height are replaced by the navigation map's, which they must match to merge.
    #[export]
    navigation_template: Option<Gd<NavigationMesh>>,

    /// How many chunks around the followed position get occluders of their towns' solid cells, as
    /// the rule sets' `solid` modules say, for Godot's occlusion culling. Below zero, none.
    #[export_group(name = "Occlusion")]
    #[export]
    occluder_radius: i32,

    /// How many chunks around the followed position play the terrain's sounds, the pack's
    /// `ambience`: running water along its rivers and lapping at its lakes' shores, a player for
    /// each emitter whose key `sounds` maps to a stream, as loud as the emitter says. Below zero,
    /// none do.
    #[export_group(name = "Audio")]
    #[export]
    audio_radius: i32,
    /// The stream each sound key plays, as key to `AudioStream`: `water_river` and `water_lake`
    /// for the presets' rivers and lakes.
    #[export]
    sounds: Dictionary<StringName, Option<Gd<AudioStream>>>,
    /// The audio bus the emitters' players play on, for the game's own volume and effects; empty
    /// for the master bus.
    #[export]
    emitter_bus: StringName,
    /// How far an emitter is heard, in the world's units, as `AudioStreamPlayer3D.max_distance`;
    /// zero for no limit, so every emitter within `audio_radius` is heard.
    #[export]
    emitter_max_distance: f32,
    /// How fast an emitter fades with distance, as `AudioStreamPlayer3D.unit_size`: larger is
    /// heard further.
    #[export]
    emitter_unit_size: f32,

    /// Decals along the curves of Region and TableCurves stages, roads say, as a stage's name to a
    /// scene whose root is a `Decal`. Each curve is cut into pieces as long as it is wide, and
    /// every piece gets an instance of the scene, turned along the curve, as long and as wide as
    /// the piece and standing on the ground of `ground_stage`. The scene's own `Decal` gives the
    /// textures, the fades and the projection depth (`size.y`). Decals draw on every renderer from
    /// Godot 4.8, and on Forward+ and Mobile before it.
    #[export_group(name = "Decals")]
    #[export]
    curve_decals: Dictionary<StringName, Option<Gd<PackedScene>>>,
    /// How many chunks around the followed position get their curves' decals. Below zero, none do.
    #[export]
    decal_radius: i32,

    /// Scenes placed where Scatter and Assemble stages put things, as a kind (a point's kind or a
    /// piece's name) to a `PackedScene` or a path to one, loaded on Godot's loader threads (headless,
    /// on its main thread); give a
    /// scene holding another extension's Rust resource as a `PackedScene`, since such a resource
    /// aborts the process when loaded on a loader thread. A
    /// scene whose root is a lone `MeshInstance3D` without a script is drawn as one MultiMesh per
    /// chunk; any other is instantiated as nodes under this one, and `instance_spawned` names each.
    #[export_group(name = "Scenes")]
    #[export]
    scenes: VarDictionary,
    /// How long each frame may spend placing scenes, in milliseconds; chunks still due wait for
    /// the next frames, nearest the followed position first. A chunk is placed whole, and a frame
    /// places at least one, so a frame can go over by one chunk's placing.
    #[export]
    placement_budget_ms: f64,
    /// Chunks around the followed position within which a scene placed as nodes is so; farther
    /// out it is drawn as a MultiMesh of its first mesh, or not at all without one, and a chunk
    /// crossing the radius is placed again. Below zero, such scenes are always nodes.
    #[export]
    promotion_radius: i32,

    /// Where compiled GPU kernels are kept across runs, so a town's first solve does not compile
    /// them every time the game starts; `user://` paths are resolved. Empty keeps none.
    #[export_group(name = "Advanced")]
    #[export]
    kernel_cache: GString,
    /// How many threads generate the stages at once, or 0 for one in a game, which leaves the other
    /// cores to it, and every core in the editor, where a designer waits for a change to show. What
    /// is generated is the same on any number. Read by `start`.
    #[export(range = (0.0, 64.0, 1.0))]
    generation_threads: i32,

    /// A directory `run_world` wrote the pack's whole world to, which the node plays instead of
    /// generating: its targets' chunks come from there, and nothing is generated. Empty
    /// generates as usual.
    #[export(dir)]
    play_directory: GString,

    /// Where the chunks of frozen stages that the request no longer needs are kept, one file each,
    /// so they leave memory and come back unchanged; `user://` paths are resolved. The game keeps
    /// the directory with its saves, since a save then holds only the frozen chunks in memory.
    /// Empty keeps every frozen chunk in memory, and in the save.
    #[export]
    frozen_directory: GString,

    /// A Scatter stage whose candidates are drawn as small boxes over the ground, each coloured by
    /// what became of it: kept, or the modifier that rejected it ([`WaveForgeStages::candidate_legend`]),
    /// to see why a rule places what it places. Empty draws none.
    #[export_group(name = "Debug")]
    #[export]
    candidates_stage: GString,

    /// What builds the runtime the node generates with, from its settings when it started.
    builder: Option<Builder>,
    /// The settings the running world was started with and reads while it runs: one changed while
    /// it runs, in the inspector say, starts it again rather than mixing with what `start` built.
    started_with: Option<StartedWith>,
    /// The world run under way, if one is.
    world_run: Option<WorldRunning>,
    /// When the editor's configuration warnings were last looked at.
    refresh: crate::warnings::Refresh,
    /// The candidates drawn, by chunk: the MultiMesh, its instance, and each verdict's count.
    candidates: HashMap<ChunkCoord, (Rid, Rid, BTreeMap<String, i64>)>,
    /// The box every candidate is drawn with, kept while any is drawn.
    candidate_box: Option<Gd<BoxMesh>>,

    pack: Option<Arc<Pack>>,
    /// The pack's tables of facts for the seed, as the game last gave them; the sampler and the
    /// stages' thread each hold a copy.
    facts: Option<Facts>,
    /// The player's edits, as the game last gave or made them; the sampler and the stages' thread
    /// each hold them too.
    edits: Edits,
    /// A runtime that only samples, on Godot's thread: it never generates a chunk.
    sampler: Option<Runtime>,
    /// The rule sets Solve stages name, kept here too, to say what a town's tiles are.
    rules: BTreeMap<String, RuleFile>,
    worker: Option<crate::ending::Ending<StageWorker>>,
    followed: Option<ChunkCoord>,
    /// The sea's plane, once there is a followed chunk to draw it under.
    sea: Option<crate::sea::Sea>,
    process_ms: Timings,
    /// Each town module's collision shape, by module name, for every Solve stage.
    collision_shapes: HashMap<String, Gd<Shape3D>>,
    /// The modules whose shape in `collision_shapes` is their bound mesh's, not one a script set;
    /// none until the bound scenes have loaded and the shapes are made.
    mesh_shapes: Option<BTreeSet<String>>,
    /// Chunks whose ground may be buildable: a field around them arrived since they were last
    /// looked at.
    ground_due: std::collections::BTreeSet<ChunkCoord>,
    /// The chunks whose ground is built: its mesh, and its `RenderingServer` mesh and instance.
    grounds: HashMap<ChunkCoord, (GroundMesh, Rid, Rid)>,
    /// Whether a running game has looked, once its first ground or surface was drawn, for a sun
    /// and a sky to draw it under.
    unlit_checked: bool,
    /// Each drawn ground's water, with water in it, and its mesh and instance.
    waters: HashMap<ChunkCoord, (WaterMesh, Rid, Rid)>,
    /// The revision each built ground was built as, so a chunk's body tells a ground built again
    /// from the one it holds.
    ground_revisions: HashMap<ChunkCoord, u64>,
    /// How many grounds have been built, which numbers each one's revision.
    ground_builds: u64,
    /// The far ground's levels, finest first: `far_ground_stage`, then the coarser stages.
    far_levels: Vec<FarLayer>,
    /// The followed chunk the far ground stands around with nothing left to draw or to take away.
    far_settled: Option<ChunkCoord>,
    /// The followed position, which the far ground's levels move onto each other by.
    followed_at: Vector2,
    /// The texture sets `ground_texture_layers` names, while it names any.
    ground_textures: Option<GroundTextures>,
    /// The plugin's own texture sets, once stacked.
    plugin_sets: Option<GroundTextures>,
    /// The surfaces of `volume_stage`, while there is one.
    rock: Option<VolumeLayer>,
    /// The surfaces of `fluid_stage`, while there is one.
    fluid: Option<VolumeLayer>,
    /// How many surfaces have been built, which numbers each one's revision, so a chunk's body
    /// tells a surface built again from the one it holds.
    volume_revisions: u64,
    /// The milliseconds drawing every surface so far has taken on Godot's thread; meshing them
    /// takes place on the surface thread.
    volume_ms: f64,
    /// The material a volume with materials is drawn with when `volume_material` is empty: its
    /// vertices' colours as albedo.
    vertex_colours: Option<Gd<StandardMaterial3D>>,
    /// The material the fluid is drawn with when `fluid_material` is empty: the reference fluid
    /// shader.
    fluid_colours: Option<Gd<ShaderMaterial>>,
    /// Each chunk's copy of the ground material, holding its material ids, while its ground is
    /// built; none without `ground_material_stage`.
    chunk_materials: HashMap<ChunkCoord, Gd<ShaderMaterial>>,
    /// The grass: its shared blades and each chunk's instance; none without `grass_stage`.
    grass: Option<Grass>,
    /// `ground_palette` as the texture the ground material reads, and the material every chunk's
    /// is copied from, made when the node starts.
    palette: Option<(Gd<ImageTexture>, Gd<ShaderMaterial>)>,
    /// What the node's slowest frame since the start spent Godot's thread on.
    slowest_frame: FrameCost,
    /// The most any frame has spent keeping navigation regions, in milliseconds.
    slowest_navigation_ms: f64,
    /// How long the node's last frame took on Godot's thread, in milliseconds.
    last_frame: FrameCost,
    /// Signals not yet emitted, in the order their events arrived.
    pending: VecDeque<StageEvent>,
    /// Each chunk's static body, with everything it holds.
    bodies: HashMap<ChunkCoord, Body>,
    /// The body being built, over as many frames as its volume's surface takes.
    growing: Option<GrowingBody>,
    /// The collision shapes the physics server has built ([`Self::build_shapes`]).
    built_shapes: HashSet<Rid>,
    /// Whose turn it is on a busy frame.
    turns: Turns,
    /// Chunks within `collider_radius` still waiting for a body after the last frame.
    bodies_pending: usize,
    /// Each chunk's navigation region, and what the colliders of the chunk and its neighbours
    /// held when it was baked.
    navigation: StageNavigation<Vec<BodyContents>>,
    /// When a frame last might start a navigation bake; none before the first frame.
    navigation_chance: Option<std::time::Instant>,
    /// Each chunk's walkable triangles for its navigation source, with what the chunk held when
    /// they were worked out: derived one chunk a frame, so starting a bake only joins them.
    walkable: HashMap<ChunkCoord, (BodyContents, Vec<[f32; 3]>)>,
    /// The triangles of each module's collision shape, counter-clockwise seen from outside as the
    /// navigation bake reads them.
    shape_faces: HashMap<String, Vec<[f32; 3]>>,
    /// The occluders of the town chunks within `occluder_radius`, and the chunks whose towns
    /// arrived since they were built.
    occluders: Occluders,
    /// The players of the chunks within `audio_radius`.
    audio: RegionAudio,
    /// Chunks within `audio_radius` whose sounds wait for what they read.
    audio_due: std::collections::BTreeSet<ChunkCoord>,
    /// The decals of the chunks within `decal_radius`.
    decals: RegionDecals,
    /// Chunks within `decal_radius` whose decals wait for what they read.
    decals_due: std::collections::BTreeSet<ChunkCoord>,
    occluders_due: std::collections::BTreeSet<ChunkCoord>,
    /// The scenes bound to kinds, and what each stage's chunk placed.
    placements: Placements,
}

/// A chunk's volume surface as the node holds it.
struct Surface {
    mesh: VolumeMesh,
    /// Its `RenderingServer` mesh and instance, which a surface without triangles has none of.
    drawn: Option<(Rid, Rid)>,
    /// The revision it was built as, so a body tells a surface built again from the one it holds.
    revision: u64,
}

/// A volume stage drawn as surfaces meshed on a thread of their own: the rock of `volume_stage`,
/// or the fluid of `fluid_stage`.
struct VolumeLayer {
    stage: String,
    /// Chunks whose surface may be buildable: a volume around them arrived since they were last
    /// looked at.
    due: std::collections::BTreeSet<ChunkCoord>,
    /// The chunks whose surface is built.
    built: HashMap<ChunkCoord, Surface>,
    /// The thread its surfaces are meshed on.
    surfaces: SurfaceWorker,
    /// Surfaces meshed and waiting to be drawn, a frame's budget at a time.
    meshed: Vec<VolumeMesh>,
}

impl VolumeLayer {
    fn new(stage: String) -> Self {
        Self {
            stage,
            due: std::collections::BTreeSet::new(),
            built: HashMap::new(),
            surfaces: SurfaceWorker::spawn(),
            meshed: Vec::new(),
        }
    }

    /// How many chunks wait for their surface: due, meshing, or meshed and not drawn yet.
    fn pending(&self) -> usize {
        self.due.len() + self.surfaces.building() + self.meshed.len()
    }

    /// Frees every surface it drew and forgets what waits.
    fn clear(&mut self) {
        let mut rendering = RenderingServer::singleton();
        self.due.clear();
        self.meshed.clear();
        for (_, surface) in self.built.drain() {
            if let Some((mesh, instance)) = surface.drawn {
                rendering.free_rid(instance);
                rendering.free_rid(mesh);
            }
        }
    }
}

/// The most `stage_ready` and `stage_dropped` signals one frame emits. A wide request can bring
/// thousands of products at once, and emitting each costs a microsecond or two before any handler
/// a game connected runs, so the rest wait for the next frames.
const SIGNALS_PER_FRAME: usize = 256;

/// The most chunks one frame gives ground. A wide request makes dozens buildable at once, and
/// building each takes tenths of a millisecond on Godot's thread, so the rest wait for the next
/// frames, nearest the followed position first.
const GROUNDS_PER_FRAME: usize = 8;
/// How long one frame may spend giving chunks ground, in milliseconds, after its first. Uploading
/// a ground's surface and its material costs a millisecond and more on some drivers
/// (measurements.md E55).
const GROUNDS_BUDGET_MS: f64 = 2.0;
/// How much of [`GROUNDS_BUDGET_MS`] may go to meshing grounds, which leaves the rest to draw them.
const GROUNDS_MESHING_MS: f64 = 1.0;
/// How long one frame may spend building bodies, in milliseconds, after its first: half the node's
/// whole frame bar of 2 ms at the 99th percentile (measurements.md, the stages check, E64), so a
/// frame that builds bodies leaves room for the rest of its work.
const BODIES_BUDGET_MS: f64 = 1.0;

/// How long building coarse chunks' far ground may take Godot's thread in a frame, after the
/// first: a time and not a count, so that a faster machine catches up sooner when thousands are
/// due at once, after a parameter changes (measurements.md, E82).
const FAR_GROUNDS_BUILD_BUDGET_MS: f64 = 1.0;

/// How long drawing groups of far ground again may take Godot's thread in a frame, after the
/// first: a group is one mesh of up to 16 coarse chunks, rebuilt whole when one of them changes,
/// which near ground coming and going does every few frames while the player moves.
const FAR_GROUNDS_BUDGET_MS: f64 = 1.0;

/// How many coarse chunks of far ground, along each side, one mesh draws with one material: a
/// far ground out to 2 km has thousands of coarse chunks, and a mesh and a material each would cost
/// a draw call each and stop the renderer batching them (measurements.md, L50).
const FAR_GROUP: i32 = 4;

/// The most chunks one frame gives grass: each uploads two small textures.
const GRASS_PER_FRAME: usize = 4;

/// What one frame of `process` cost Godot's thread, and what it spent it on.
#[derive(Clone, Copy, Debug, Default)]
struct FrameCost {
    ms: f64,
    /// Events drained, and the milliseconds spent emitting them as signals, the handlers a game
    /// connected to them included.
    events: usize,
    signals_ms: f64,
    /// Chunks whose ground or volume surface was built, and the milliseconds that took.
    grounds: usize,
    grounds_ms: f64,
    /// The milliseconds spent building and drawing the far ground, which `grounds_ms` leaves out.
    far_grounds_ms: f64,
    /// Chunks whose body was built, and the milliseconds that took.
    bodies: usize,
    bodies_ms: f64,
    /// The milliseconds spent keeping navigation regions: finished bakes put in place, and a bake
    /// prepared.
    navigation_ms: f64,
    /// Nodes placed from bound scenes, and the milliseconds placing took, MultiMeshes included.
    placed: usize,
    placements_ms: f64,
    /// The milliseconds spent on occluders, grass, sound and decals.
    dressing_ms: f64,
}

impl FrameCost {
    /// Each part by name, for scripts.
    fn parts(&self) -> [(&'static str, Variant); 13] {
        [
            ("ms", self.ms.to_variant()),
            ("events", (self.events as i64).to_variant()),
            ("signals_ms", self.signals_ms.to_variant()),
            ("grounds", (self.grounds as i64).to_variant()),
            ("grounds_ms", self.grounds_ms.to_variant()),
            ("far_grounds_ms", self.far_grounds_ms.to_variant()),
            ("bodies", (self.bodies as i64).to_variant()),
            ("bodies_ms", self.bodies_ms.to_variant()),
            ("navigation_ms", self.navigation_ms.to_variant()),
            ("dressing_ms", self.dressing_ms.to_variant()),
            ("placed", (self.placed as i64).to_variant()),
            ("placements_ms", self.placements_ms.to_variant()),
            (
                "rest_ms",
                (self.ms
                    - self.signals_ms
                    - self.grounds_ms
                    - self.far_grounds_ms
                    - self.bodies_ms
                    - self.navigation_ms
                    - self.dressing_ms
                    - self.placements_ms)
                    .to_variant(),
            ),
        ]
    }
}

/// A Godot `FastNoiseLite` resource as the library's noise configuration, every property read as
/// the resource holds it.
fn noise_config(noise: &Gd<FastNoiseLite>) -> Result<NoiseConfig, String> {
    fn pick<T: Copy>(options: &[T], ord: i32, what: &str) -> Result<T, String> {
        usize::try_from(ord)
            .ok()
            .and_then(|at| options.get(at).copied())
            .ok_or_else(|| format!("{what} {ord} is not one Wave Forge knows"))
    }
    let offset = noise.get_offset();
    Ok(NoiseConfig {
        noise_type: pick(
            &[
                NoiseType::Simplex,
                NoiseType::SimplexSmooth,
                NoiseType::Cellular,
                NoiseType::Perlin,
                NoiseType::ValueCubic,
                NoiseType::Value,
            ],
            noise.get_noise_type().ord(),
            "noise type",
        )?,
        seed: noise.get_seed(),
        frequency: noise.get_frequency(),
        offset: [offset.x, offset.y, offset.z],
        fractal_type: pick(
            &[
                FractalType::None,
                FractalType::Fbm,
                FractalType::Ridged,
                FractalType::PingPong,
            ],
            noise.get_fractal_type().ord(),
            "fractal type",
        )?,
        fractal_octaves: noise.get_fractal_octaves(),
        fractal_lacunarity: noise.get_fractal_lacunarity(),
        fractal_gain: noise.get_fractal_gain(),
        fractal_weighted_strength: noise.get_fractal_weighted_strength(),
        fractal_ping_pong_strength: noise.get_fractal_ping_pong_strength(),
        cellular_distance_function: pick(
            &[
                CellularDistanceFunction::Euclidean,
                CellularDistanceFunction::EuclideanSquared,
                CellularDistanceFunction::Manhattan,
                CellularDistanceFunction::Hybrid,
            ],
            noise.get_cellular_distance_function().ord(),
            "cellular distance function",
        )?,
        cellular_return_type: pick(
            &[
                CellularReturnType::CellValue,
                CellularReturnType::Distance,
                CellularReturnType::Distance2,
                CellularReturnType::Distance2Add,
                CellularReturnType::Distance2Sub,
                CellularReturnType::Distance2Mul,
                CellularReturnType::Distance2Div,
            ],
            noise.get_cellular_return_type().ord(),
            "cellular return type",
        )?,
        cellular_jitter: noise.get_cellular_jitter(),
        domain_warp_enabled: noise.is_domain_warp_enabled(),
        domain_warp_type: pick(
            &[
                DomainWarpType::Simplex,
                DomainWarpType::SimplexReduced,
                DomainWarpType::BasicGrid,
            ],
            noise.get_domain_warp_type().ord(),
            "domain warp type",
        )?,
        domain_warp_amplitude: noise.get_domain_warp_amplitude(),
        domain_warp_frequency: noise.get_domain_warp_frequency(),
        domain_warp_fractal_type: pick(
            &[
                DomainWarpFractalType::None,
                DomainWarpFractalType::Progressive,
                DomainWarpFractalType::Independent,
            ],
            noise.get_domain_warp_fractal_type().ord(),
            "domain warp fractal type",
        )?,
        domain_warp_fractal_octaves: noise.get_domain_warp_fractal_octaves(),
        domain_warp_fractal_lacunarity: noise.get_domain_warp_fractal_lacunarity(),
        domain_warp_fractal_gain: noise.get_domain_warp_fractal_gain(),
    })
}

/// Puts what names a site in `out`: its `region` for a Sites stage's, its `row` for a TableSites
/// stage's, its `region` and `index` for a Locations stage's.
fn name_site(out: &mut VarDictionary, site: &SiteId) {
    match site {
        SiteId::Region(x, y) => {
            out.set(&"region".to_variant(), &Vector2i::new(*x, *y).to_variant())
        }
        SiteId::Location { region, index } => {
            out.set(
                &"region".to_variant(),
                &Vector2i::new(region.0, region.1).to_variant(),
            );
            out.set(&"index".to_variant(), &i64::from(*index).to_variant());
        }
        SiteId::Row(row) => {
            let row: PackedInt64Array = row.0.iter().map(|&part| part as i64).collect();
            out.set(&"row".to_variant(), &row.to_variant());
        }
    }
}

/// A row a game gives from GDScript, checked into the library's form: an `id`, a whole number from
/// 0, and every other key a column with a number or a name.
/// A site as `sites` and `locate` give it to GDScript.
fn site_dictionary(site: &Site) -> VarDictionary {
    let mut out = VarDictionary::new();
    name_site(&mut out, &site.id);
    if let Some(kind) = &site.kind {
        out.set(&"kind".to_variant(), &GString::from(&**kind).to_variant());
    }
    if let Some(name) = site.name() {
        let mut args = VarDictionary::new();
        for (arg, value) in &name.args {
            args.set(&arg.to_variant(), &value.to_variant());
        }
        out.set(
            &"name_key".to_variant(),
            &GString::from(name.key.as_str()).to_variant(),
        );
        out.set(&"name_args".to_variant(), &args.to_variant());
    }
    out.set(
        &"min".to_variant(),
        &Vector2i::new(site.min.0, site.min.1).to_variant(),
    );
    out.set(
        &"max".to_variant(),
        &Vector2i::new(site.max.0, site.max.1).to_variant(),
    );
    out.set(&"height".to_variant(), &site.height.to_variant());
    out
}

fn given_row(row: &VarDictionary) -> Result<GivenRow, String> {
    let id = row
        .get("id")
        .ok_or_else(|| format!("a row without an id: {row:?}"))?;
    // JSON reads every number back as a float, so a history saved as JSON has whole float ids.
    let whole = match id.get_type() {
        VariantType::INT => Some(id.to::<i64>()),
        VariantType::FLOAT => Some(id.to::<f64>())
            .filter(|id| id.fract() == 0.0)
            .map(|id| id as i64),
        _ => None,
    };
    let id = whole
        .and_then(|id| u64::try_from(id).ok())
        .ok_or_else(|| format!("a row id that is not a whole number from 0: {id:?}"))?;
    let mut values = BTreeMap::new();
    for (key, value) in row.iter_shared() {
        let key = key.to_string();
        if key == "id" {
            continue;
        }
        let value = match value.get_type() {
            VariantType::INT => Value::Number(value.to::<i64>() as f32),
            VariantType::FLOAT => Value::Number(value.to::<f64>() as f32),
            VariantType::STRING | VariantType::STRING_NAME => Value::Name(value.to_string()),
            other => {
                return Err(format!(
                    "row {id} gives {key:?} as a {other:?}; a column takes a number or a name"
                ));
            }
        };
        values.insert(key, value);
    }
    Ok(GivenRow { id, values })
}

fn elapsed_ms(since: std::time::Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// How long a frame may already have spent on Godot's thread, in milliseconds, for a navigation
/// bake to be started in it. P1 bounds the node's own time at 2 ms a frame, and gathering a bake's
/// source and starting it has taken up to 1.2 ms on the CI runner (measurements.md E71), so a start
/// after 1 ms carried frames past the bound; most frames spend a tenth of a millisecond, so bakes still start.
const NAVIGATION_START_MS: f64 = 0.5;

/// How long, in milliseconds, navigation waits for a frame quiet enough to start a bake before it
/// starts one on a busy frame anyway. While the player moves, every frame can bring grounds, bodies
/// and placements, and on a slow machine none stays under `NAVIGATION_START_MS`; without this no
/// bake would ever start (measurements.md L58). A quarter of a second is 15 frames at 60 frames a
/// second, so a busy start stays rare where quiet frames come at all.
const NAVIGATION_PATIENCE_MS: f64 = 250.0;

/// Whether a frame that has already spent `spent_ms` on Godot's thread may start a navigation bake,
/// when the last frame that might start one was `waited_ms` ago.
fn may_start_navigation(spent_ms: f64, waited_ms: f64) -> bool {
    spent_ms < NAVIGATION_START_MS || waited_ms >= NAVIGATION_PATIENCE_MS
}

/// The names of the pack's Solve stages, in the pack's order.
fn solve_stages(pack: &Pack) -> Vec<String> {
    pack.stage_names()
        .filter(|name| matches!(pack.kind(name), Some(StageKind::Solve { .. })))
        .map(ToOwned::to_owned)
        .collect()
}

/// A chunk's static body.
struct Body {
    body: Rid,
    /// The shapes of its ground and its volume's surface, which the body does not own.
    shapes: Vec<Rid>,
    /// What it holds, to tell when it has to be built again.
    held: BodyContents,
}

impl Body {
    fn free(self, physics: &mut Gd<PhysicsServer3D>) {
        physics.free_rid(self.body);
        for shape in self.shapes {
            physics.free_rid(shape);
        }
    }
}

/// A chunk's body that still lacks pieces of its volume's surface. It stands in the world already,
/// but the chunk counts as having no body, or its old one, until it is whole.
struct GrowingBody {
    chunk: ChunkCoord,
    body: Body,
    missing: Vec<Vec<Triangle>>,
}

/// What a chunk's body was built from: whether it has the ground, and which Solve stages' towns.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BodyContents {
    /// The revision of the chunk's ground, if it has one.
    ground: Option<u64>,
    /// The revision of the chunk's volume surface, if it has triangles.
    volume: Option<u64>,
    towns: Vec<String>,
}

impl BodyContents {
    const fn is_empty(&self) -> bool {
        self.ground.is_none() && self.volume.is_none() && self.towns.is_empty()
    }
}

#[godot_api]
impl INode for WaveForgeStages {
    fn init(base: Base<Node>) -> Self {
        Self {
            base,
            pack_file: GString::new(),
            stack: None,
            regenerate_button: PhantomVar::default(),
            reroll_button: PhantomVar::default(),
            bake_button: PhantomVar::default(),
            sun_and_sky_button: PhantomVar::default(),
            unlit_checked: false,
            started_with: None,
            bake_path: GString::from("res://wave_forge_bake.tscn"),
            rules_files: VarDictionary::new(),
            noises: Dictionary::new(),
            target_radii: Dictionary::new(),
            targets: PackedStringArray::new(),
            params: VarDictionary::new(),
            listed_params: None,
            start_on_ready: false,
            preview_in_editor: false,
            edits_text: PhantomVar::default(),
            paintings: VarDictionary::new(),
            seed: 0,
            chunk_cells: Vector3i::new(8, 8, 8),
            cell_size: Vector3::ONE,
            view_radius: 2,
            follow_camera: true,
            pack: None,
            facts: None,
            edits: Edits::default(),
            sampler: None,
            rules: BTreeMap::new(),
            worker: None,
            followed: None,
            sea: None,
            sea_material: None,
            water_stage: GString::new(),
            water_material: None,
            process_ms: Timings::new(RECENT_FRAMES),
            ground_stage: GString::new(),
            far_ground_stage: GString::new(),
            far_ground_material_stage: GString::new(),
            far_ground_cavity_stage: GString::new(),
            canopy_heights: Dictionary::new(),
            canopy_stage: GString::new(),
            far_ground_coarser_stages: PackedStringArray::new(),
            far_ground_coarser_material_stages: PackedStringArray::new(),
            planet_radius: 0.0,
            kernel_cache: GString::from("user://wave_forge/kernels"),
            frozen_directory: GString::new(),
            play_directory: GString::new(),
            builder: None,
            world_run: None,
            refresh: crate::warnings::Refresh::default(),
            candidates_stage: GString::new(),
            candidates: HashMap::new(),
            candidate_box: None,
            ground_material: None,
            ground_material_stage: GString::new(),
            grass_stage: GString::new(),
            grass_per_cell: 8,
            grass_radius: 1,
            grass_material: None,
            grass: None,
            ground_palette: PackedColorArray::new(),
            ground_ramp_colours: PackedColorArray::new(),
            ground_ramp_drivers: PackedVector4Array::new(),
            ground_ramp_heights: Vector2::new(0.0, 1.0),
            ground_relief: PackedVector4Array::new(),
            ground_texture_layers: PackedInt32Array::new(),
            ground_albedo_height: None,
            ground_normal_roughness: None,
            ground_textures: None,
            plugin_sets: None,
            ground_cavity_stage: GString::new(),
            ground_wetness_stage: GString::new(),
            ground_cover_stage: GString::new(),
            chunk_materials: HashMap::new(),
            palette: None,
            collider_radius: 1,
            collision_shapes: HashMap::new(),
            mesh_shapes: None,
            grounds: HashMap::new(),
            waters: HashMap::new(),
            ground_revisions: HashMap::new(),
            ground_builds: 0,
            far_levels: Vec::new(),
            far_settled: None,
            followed_at: Vector2::ZERO,
            volume_stage: GString::new(),
            volume_material: None,
            volume_palette: PackedColorArray::new(),
            volume_budget_ms: 2.0,
            vertex_colours: None,
            fluid_stage: GString::new(),
            fluid_material: None,
            fluid_palette: PackedColorArray::new(),
            fluid_glow: PackedFloat32Array::new(),
            fluid_colours: None,
            rock: None,
            fluid: None,
            volume_revisions: 0,
            volume_ms: 0.0,
            last_frame: FrameCost::default(),
            ground_due: std::collections::BTreeSet::new(),
            bodies: HashMap::new(),
            growing: None,
            built_shapes: HashSet::new(),
            turns: Turns::default(),
            bodies_pending: 0,
            navigation_radius: -1,
            navigation_template: None,
            navigation: StageNavigation::new(),
            navigation_chance: None,
            walkable: HashMap::new(),
            shape_faces: HashMap::new(),
            occluder_radius: -1,
            occluders: Occluders::default(),
            audio_radius: -1,
            sounds: Dictionary::new(),
            emitter_bus: StringName::default(),
            emitter_max_distance: 0.0,
            // Godot's own default.
            emitter_unit_size: 10.0,
            audio: RegionAudio::default(),
            audio_due: std::collections::BTreeSet::new(),
            curve_decals: Dictionary::new(),
            decal_radius: 2,
            decals: RegionDecals::default(),
            decals_due: std::collections::BTreeSet::new(),
            occluders_due: std::collections::BTreeSet::new(),
            scenes: VarDictionary::new(),
            placement_budget_ms: 2.0,
            generation_threads: 0,
            promotion_radius: -1,
            placements: Placements::default(),
            slowest_frame: FrameCost::default(),
            slowest_navigation_ms: 0.0,
            pending: VecDeque::new(),
        }
    }

    /// A slider per parameter of the pack, `params/<name>`, over its range.
    fn on_get_property_list(&mut self) -> Vec<PropertyInfo> {
        self.pack_param_defs()
            .iter()
            .map(|(name, param)| {
                PropertyInfo::new_export::<f32>(&format!("{PARAMS}{name}")).with_hint_info(
                    PropertyHintInfo {
                        hint: PropertyHint::RANGE,
                        hint_string: GString::from(
                            format!("{},{},0.01", param.range.0, param.range.1).as_str(),
                        ),
                    },
                )
            })
            .collect()
    }

    fn on_get(&self, property: StringName) -> Option<Variant> {
        let name = property.to_string().strip_prefix(PARAMS)?.to_owned();
        let (_, defs) = self.listed_params.as_ref()?;
        let default = defs.get(&name)?.default;
        Some(
            self.params
                .get(name.as_str())
                .unwrap_or_else(|| default.to_variant()),
        )
    }

    fn on_set(&mut self, property: StringName, value: Variant) -> bool {
        let Some(name) = property
            .to_string()
            .strip_prefix(PARAMS)
            .map(ToOwned::to_owned)
        else {
            return false;
        };
        self.params.set(name.as_str(), &value);
        if self.worker.is_some() {
            let mut change = VarDictionary::new();
            change.set(name.as_str(), &value);
            self.update_params(change);
        }
        true
    }

    fn on_property_get_revert(&self, property: StringName) -> Option<Variant> {
        let name = property.to_string().strip_prefix(PARAMS)?.to_owned();
        let (_, defs) = self.listed_params.as_ref()?;
        Some(defs.get(&name)?.default.to_variant())
    }

    /// Frees the ground's meshes and the bodies, which belong to the rendering and physics
    /// servers rather than to the node. What was drawn is drawn again, from the products the
    /// stages' thread still holds, if the node comes back into the tree.
    fn exit_tree(&mut self) {
        let grounds: Vec<ChunkCoord> = self.grounds.keys().copied().collect();
        let far: Vec<Vec<ChunkCoord>> = self
            .far_levels
            .iter()
            .map(|level| level.built.keys().copied().collect())
            .collect();
        let surfaces = [&self.rock, &self.fluid].map(|layer| {
            layer
                .as_ref()
                .map(|layer| layer.built.keys().copied().collect::<Vec<_>>())
        });
        let placed = self.placements.held();
        self.clear_ground_and_bodies();
        self.audio.stop();
        self.ground_due.extend(grounds);
        for (level, chunks) in self.far_levels.iter_mut().zip(far) {
            level.due.extend(chunks);
        }
        for (layer, chunks) in [&mut self.rock, &mut self.fluid].into_iter().zip(surfaces) {
            if let (Some(layer), Some(chunks)) = (layer, chunks) {
                layer.due.extend(chunks);
            }
        }
        for (stage, chunk) in placed {
            self.placements.arrived(&stage, chunk);
        }
    }

    fn get_configuration_warnings(&self) -> PackedStringArray {
        self.configuration_warnings()
    }

    fn ready(&mut self) {
        let starts = if Engine::singleton().is_editor_hint() {
            self.preview_in_editor
        } else {
            self.start_on_ready
        };
        if starts {
            self.start();
        }
    }

    /// Hands the frame whatever the stages' thread finished, as signals.
    fn process(&mut self, _delta: f64) {
        if self.refresh.due() {
            let warnings = self.warnings();
            if self.refresh.changed(warnings) {
                self.base_mut().update_configuration_warnings();
            }
        }
        self.update_world_run();
        if self
            .started_with
            .as_ref()
            .is_some_and(|started| *started != StartedWith::of(self))
            && self.worker.is_some()
            && !self.start()
        {
            // Started again with settings it refuses: stopped, rather than running on with them.
            self.worker = None;
            self.started_with = None;
            self.clear_ground_and_bodies();
        }
        if !self.unlit_checked && (!self.grounds.is_empty() || !self.volume_chunks().is_empty()) {
            self.unlit_checked = true;
            crate::first_look::warn_if_unlit(&self.to_gd().upcast());
        }
        if self.follow_camera && !Engine::singleton().is_editor_hint() {
            let camera = self
                .base()
                .get_viewport()
                .and_then(|viewport| viewport.get_camera_3d());
            if let Some(camera) = camera {
                self.follow_position(camera.get_global_position());
            }
        }
        let processing = std::time::Instant::now();
        let Some(worker) = &mut self.worker else {
            return;
        };
        let events = worker.drain();
        let save = if events.contains(&StageEvent::Saved) {
            worker.take_save()
        } else {
            None
        };
        if let Some(reason) = worker.failure().map(ToOwned::to_owned) {
            self.worker = None;
            godot_error!("wave forge: stages stopped: {reason}");
            self.signals()
                .generation_failed()
                .emit(&GString::from(&reason));
            return;
        }
        // The chunks whose towns arrived this frame, which get their occluders built again.
        let towns: Vec<ChunkCoord> = events
            .iter()
            .filter_map(|event| match event {
                StageEvent::Generated { stage, chunk }
                    if matches!(
                        self.pack.as_ref().and_then(|pack| pack.kind(stage)),
                        Some(StageKind::Solve { .. })
                    ) =>
                {
                    Some(*chunk)
                }
                _ => None,
            })
            .collect();
        let ground_stage = self.ground_stage.to_string();
        let (mut arrived, mut gone) = (Vec::new(), Vec::new());
        if self.placements.any() {
            let placing = |stage: &str| {
                matches!(
                    self.pack.as_ref().and_then(|pack| pack.kind(stage)),
                    Some(
                        StageKind::Scatter { .. }
                            | StageKind::Embed { .. }
                            | StageKind::Deposit { .. }
                            | StageKind::Spawn { .. }
                            | StageKind::Assemble { .. }
                            | StageKind::Cave { .. }
                            | StageKind::Solve { .. }
                    )
                )
            };
            for event in &events {
                match event {
                    StageEvent::Generated { stage, chunk } if placing(stage) => {
                        self.placements.arrived(stage, *chunk);
                    }
                    StageEvent::Dropped { stage, chunk } if placing(stage) => {
                        self.placements.dropped(stage, *chunk);
                    }
                    StageEvent::Generated { .. }
                    | StageEvent::Dropped { .. }
                    | StageEvent::Saved
                    | StageEvent::Judged { .. } => {}
                }
            }
        }
        let read = [
            ground_stage.clone(),
            self.ground_material_stage.to_string(),
            self.ground_cavity_stage.to_string(),
            self.ground_wetness_stage.to_string(),
            self.ground_cover_stage.to_string(),
            self.water_stage.to_string(),
        ];
        for event in &events {
            match event {
                // A chunk's ground reads the materials and channels of itself and of the chunks
                // beyond its far edges, which are among the chunks whose ground reads a field of
                // this chunk.
                StageEvent::Generated { stage, chunk } if read.contains(stage) => {
                    arrived.push(*chunk);
                }
                StageEvent::Dropped { stage, chunk } if read.contains(stage) => {
                    gone.push(*chunk);
                }
                StageEvent::Generated { .. }
                | StageEvent::Dropped { .. }
                | StageEvent::Saved
                | StageEvent::Judged { .. } => {}
            }
        }
        // What arrived and went of each volume stage drawn: the rock's, then the fluid's.
        let mut layers: [(Vec<ChunkCoord>, Vec<ChunkCoord>); 2] = Default::default();
        let stages = [self.volume_stage.to_string(), self.fluid_stage.to_string()];
        for event in &events {
            for (layer, stage_drawn) in stages.iter().enumerate() {
                match event {
                    StageEvent::Generated { stage, chunk } if stage == stage_drawn => {
                        layers[layer].0.push(*chunk);
                    }
                    StageEvent::Dropped { stage, chunk } if stage == stage_drawn => {
                        layers[layer].1.push(*chunk);
                    }
                    StageEvent::Generated { .. }
                    | StageEvent::Dropped { .. }
                    | StageEvent::Saved
                    | StageEvent::Judged { .. } => {}
                }
            }
        }
        for event in &events {
            for index in 0..self.far_levels.len() {
                self.note_far_event(index, event);
            }
        }
        // Decals and sounds are built from curve and field stages, which can be generated again,
        // a road given anew say, while the ground under them stays: those chunks are built again
        // too. A sound's emitters read the field around their chunk, so its neighbours with it.
        let decal_stages: Vec<String> = self
            .curve_decals
            .keys_shared()
            .map(|stage| stage.to_string())
            .collect();
        let sound_stages: Vec<String> = self
            .pack
            .as_ref()
            .map(|pack| {
                pack.ambience()
                    .iter()
                    .flat_map(|def| match &def.kind {
                        AmbienceKind::River { curves, height } => [curves.clone(), height.clone()],
                        AmbienceKind::Lake { lakes, height } => [lakes.clone(), height.clone()],
                    })
                    .collect()
            })
            .unwrap_or_default();
        let (mut decals_changed, mut sounds_changed) = (Vec::new(), Vec::new());
        for event in &events {
            let (StageEvent::Generated { stage, chunk } | StageEvent::Dropped { stage, chunk }) =
                event
            else {
                continue;
            };
            if decal_stages.contains(stage) {
                decals_changed.push(*chunk);
            }
            if sound_stages.contains(stage) {
                sounds_changed.extend((-1..=1).flat_map(|dy| {
                    (-1..=1).map(move |dx| ChunkCoord::new(chunk.x + dx, chunk.y + dy, chunk.z))
                }));
            }
        }
        if let Some(save) = save {
            self.signals()
                .saved()
                .emit(&GString::from(save.to_ron().as_str()));
        }
        self.update_candidates(&events);
        // A save is signalled as it arrives, and a report is drawn as it arrives.
        self.pending.extend(
            events
                .into_iter()
                .filter(|event| !matches!(event, StageEvent::Saved | StageEvent::Judged { .. })),
        );
        let mut frame = FrameCost::default();
        self.turns.begin();
        let signalling = std::time::Instant::now();
        while frame.events < SIGNALS_PER_FRAME
            && (frame.events == 0 || elapsed_ms(signalling) < SIGNALS_BUDGET_MS)
        {
            let Some(event) = self.pending.pop_front() else {
                break;
            };
            frame.events += 1;
            match event {
                StageEvent::Generated { stage, chunk } => self
                    .signals()
                    .stage_ready()
                    .emit(&GString::from(&stage), to_vector(chunk)),
                StageEvent::Dropped { stage, chunk } => self
                    .signals()
                    .stage_dropped()
                    .emit(&GString::from(&stage), to_vector(chunk)),
                StageEvent::Saved | StageEvent::Judged { .. } => {
                    unreachable!("a save and a report are handled as they arrive")
                }
            }
        }
        frame.signals_ms = elapsed_ms(signalling);
        let grounding = std::time::Instant::now();
        let near_before: std::collections::BTreeSet<ChunkCoord> =
            self.grounds.keys().copied().collect();
        frame.grounds = self.update_ground(&arrived, &gone);
        let near_changed: Vec<ChunkCoord> = self
            .grounds
            .keys()
            .copied()
            .filter(|chunk| !near_before.contains(chunk))
            .chain(
                near_before
                    .iter()
                    .copied()
                    .filter(|chunk| !self.grounds.contains_key(chunk)),
            )
            .collect();
        frame.grounds_ms = elapsed_ms(grounding);
        let reaching = std::time::Instant::now();
        self.note_near_changes(&near_changed);
        self.update_far_ground(processing);
        frame.far_grounds_ms = elapsed_ms(reaching);
        let drawing = std::time::Instant::now();
        frame.grounds +=
            self.update_layer(false, &layers[0].0, &layers[0].1, self.volume_budget_ms);
        let left = self.volume_budget_ms - elapsed_ms(drawing);
        frame.grounds += self.update_layer(true, &layers[1].0, &layers[1].1, left);
        frame.grounds_ms += elapsed_ms(drawing);
        let building = std::time::Instant::now();
        if self.turns.take(Work::Bodies, elapsed_ms(processing)) {
            frame.bodies = self.update_colliders();
        } else {
            // What this frame made due is not counted yet.
            self.bodies_pending = self.bodies_pending.max(1);
        }
        frame.bodies_ms = elapsed_ms(building);
        let navigating = std::time::Instant::now();
        // A bake is started only on a frame that has not already spent much of Godot's time, so
        // it does not land on one that built grounds or bodies, unless none has been for a while.
        let chance = *self
            .navigation_chance
            .get_or_insert_with(std::time::Instant::now);
        let may_start = may_start_navigation(elapsed_ms(processing), elapsed_ms(chance));
        if may_start {
            self.navigation_chance = Some(std::time::Instant::now());
        }
        for chunk in self.update_navigation(may_start) {
            self.signals().navigation_ready().emit(to_vector(chunk));
        }
        frame.navigation_ms = elapsed_ms(navigating);
        self.slowest_navigation_ms = self.slowest_navigation_ms.max(frame.navigation_ms);
        let dressing = std::time::Instant::now();
        self.update_occluders(&towns);
        if self.turns.take(Work::Grass, elapsed_ms(processing)) {
            self.update_grass();
        }
        sounds_changed.extend_from_slice(&near_changed);
        decals_changed.extend_from_slice(&near_changed);
        self.update_audio(&sounds_changed);
        self.update_decals(&decals_changed);
        frame.dressing_ms = elapsed_ms(dressing);
        let placing = std::time::Instant::now();
        self.give_mesh_shapes();
        if self.turns.take(Work::Placements, elapsed_ms(processing)) {
            frame.placed = self.update_placements();
        }
        frame.placements_ms = elapsed_ms(placing);
        frame.ms = elapsed_ms(processing);
        self.process_ms.push(frame.ms);
        self.last_frame = frame;
        if frame.ms > self.slowest_frame.ms {
            self.slowest_frame = frame;
        }
    }
}

#[godot_api]
impl WaveForgeStages {
    /// What the editor shows as the node's configuration warnings, each a sentence: settings that
    /// would leave its world dark, without bodies, occluders or sound, or that name no fitting
    /// stage (docs/reference/godot.md, "Editor"). Empty when there is nothing to warn of.
    #[func]
    fn configuration_warnings(&self) -> PackedStringArray {
        self.warnings().iter().map(GString::from).collect()
    }

    /// A stage's product for a chunk is ready to read. At most 256 of these and `stage_dropped`
    /// together are emitted per frame, fewer once a frame has spent half a millisecond emitting
    /// them with the handlers connected, in the order the products arrived, so after a wide request
    /// some come a few frames later; by then a product can have been dropped again, and its
    /// `stage_dropped` follows.
    #[signal]
    fn stage_ready(stage: GString, chunk: Vector3i);

    /// A stage's product for a chunk is no longer needed and was dropped.
    #[signal]
    fn stage_dropped(stage: GString, chunk: Vector3i);

    /// A node of a bound scene was placed under this node, at the point or piece of `chunk` whose
    /// id is `id`, as `point_sets` and `stamps` give ids. It is freed when its chunk is dropped.
    #[signal]
    fn instance_spawned(node: Gd<Node3D>, chunk: Vector3i, id: i64);

    /// Generation stopped, and why.
    #[signal]
    fn generation_failed(reason: GString);

    /// The save `request_save` asked for, as text `load_save` takes: the player's edits, less
    /// those of ephemeral stages, and every chunk of a frozen stage, with the Wave Forge version
    /// and the pack's digest.
    #[signal]
    fn saved(save: GString);

    /// A world run got one chunk further: `done` of `total`. `stages` is what each stage has
    /// generated so far and what that cost, as `stats()` gives it.
    #[signal]
    fn world_run_progress(done: i64, total: i64, stages: VarDictionary);

    /// A world run ended, finished if `done` is `total`, stopped or failed if not; a failure is
    /// reported as an error too.
    #[signal]
    fn world_run_finished(done: i64, total: i64);

    /// A chunk's navigation mesh is baked and the navigation map has taken it in, so a path asked
    /// for now finds it; agents can path across it and into its neighbours that have theirs.
    #[signal]
    fn navigation_ready(chunk: Vector3i);

    /// Loads the pack, `stack`'s or `pack_file`'s, and the rule sets its Solve stages name, and
    /// starts the stages' thread. Returns whether it could start; why not is reported as an
    /// error. A setting the pack, its rules, noises, facts, parameters, edits or scenes refuse
    /// leaves a running world as it was; one the ground's textures, materials or grass refuse
    /// leaves the node stopped. A town solver builds its device on the stages' thread, so a
    /// failure there arrives as `generation_failed`.
    #[func]
    fn start(&mut self) -> bool {
        let text = match self.pack_source() {
            Ok(text) => text,
            Err(error) => {
                godot_error!("wave forge: {error}");
                return false;
            }
        };
        let pack = match Pack::parse(&text) {
            Ok(pack) => Arc::new(pack),
            Err(error) => {
                godot_error!("wave forge: {}: {error}", self.pack_name());
                return false;
            }
        };
        let mut rules: BTreeMap<String, RuleFile> = BTreeMap::new();
        for (name, path) in self.rules_files.iter_shared() {
            let path = path.to::<GString>();
            match parse_rule_file(&FileAccess::get_file_as_string(&path).to_string()) {
                Ok(file) => {
                    rules.insert(name.to::<GString>().to_string(), file);
                }
                Err(error) => {
                    godot_error!("wave forge: {path}: {error}");
                    return false;
                }
            }
        }
        if let Some(problem) = self.stage_setting_problems(&pack).first() {
            godot_error!("wave forge: {problem}");
            return false;
        }
        let solves = pack.stage_names().any(|name| {
            matches!(
                pack.kind(name),
                Some(StageKind::Solve { .. } | StageKind::Wfc { .. })
            )
        });
        let cells = self.chunk_cells;
        let shape = ChunkShape {
            x: cells.x.max(1) as u32,
            y: cells.y.max(1) as u32,
            z: cells.z.max(1) as u32,
        };
        let seed = self.seed as u64;
        let cache = (!self.kernel_cache.is_empty())
            .then(|| std::path::PathBuf::from(crate::paths::directory_path(&self.kernel_cache)));
        let frozen = (!self.frozen_directory.is_empty()).then(|| {
            std::path::PathBuf::from(crate::paths::directory_path(&self.frozen_directory))
        });
        let mut noises = Vec::new();
        for (name, noise) in self.noises.iter_shared() {
            let name = name.to_string();
            let Some(noise) = noise else {
                godot_error!("wave forge: noise {name:?} has no FastNoiseLite");
                return false;
            };
            match noise_config(&noise) {
                Ok(config) => noises.push((name, config)),
                Err(message) => {
                    godot_error!("wave forge: noise {name:?}: {message}");
                    return false;
                }
            }
        }
        let with_noises = move |mut runtime: Runtime| -> Result<Runtime, String> {
            for (name, config) in &noises {
                runtime = runtime
                    .with_noise(name, *config)
                    .map_err(|error| error.to_string())?;
            }
            Ok(runtime)
        };
        let facts = match Facts::new(Arc::clone(&pack), seed) {
            Ok(facts) => facts,
            Err(error) => {
                godot_error!("wave forge: {}: {error}", self.pack_name());
                return false;
            }
        };
        let mut sampler =
            match with_noises.clone()(Runtime::new(Arc::clone(&pack), seed, [shape.x, shape.y])) {
                Ok(sampler) => sampler,
                Err(error) => {
                    godot_error!("wave forge: {}: {error}", self.pack_name());
                    return false;
                }
            };
        sampler
            .set_facts(facts.clone())
            .expect("facts made for the sampler's pack and seed");
        let Some(values) = param_values(&self.params) else {
            godot_error!(
                "wave forge: params holds a name or value that is not a string and a number"
            );
            return false;
        };
        if let Err(error) = sampler.set_params(&values) {
            godot_error!("wave forge: {error}");
            return false;
        }
        // The edits `edits_text` gave, painted in the editor say.
        if let Err(error) = sampler.set_edits(&self.edits) {
            godot_error!("wave forge: {error}");
            return false;
        }
        // The maps `paintings` holds, painted in the editor say.
        let mut paintings = Vec::new();
        for (name, image) in self.paintings.iter_shared() {
            let (Some(name), Ok(image)) = (painting_name(&name), image.try_to::<Gd<Image>>())
            else {
                godot_error!(
                    "wave forge: paintings holds {name} as {image}, not a name and an Image"
                );
                return false;
            };
            let Some(painting) = painting_of(&name, &image) else {
                return false;
            };
            if let Err(error) = sampler.give_painting(&name, painting.clone()) {
                godot_error!("wave forge: {error}");
                return false;
            }
            paintings.push((name, painting));
        }
        let thread_params = values.clone();
        let thread_edits = self.edits.clone();
        let for_thread = Arc::clone(&pack);
        let thread_facts = facts.clone();
        let chunk_width = (self.chunk_cells.x.max(1) as f32 * self.cell_size.x)
            .min(self.chunk_cells.y.max(1) as f32 * self.cell_size.z);
        let placements = match Placements::new(&self.scenes, chunk_width) {
            Ok(placements) => placements,
            Err(error) => {
                godot_error!("wave forge: {error}");
                return false;
            }
        };
        // Everything above only checked the settings, so a failure left the running world as it
        // was. From here on the old world goes first, its drawn ground and volumes with it, and a
        // failure leaves the node stopped rather than half replaced.
        self.worker = None;
        self.clear_ground_and_bodies();
        self.ground_textures = None;
        if !self.ground_material_stage.is_empty()
            && self
                .ground_texture_layers
                .as_slice()
                .iter()
                .any(|&layer| layer >= 0)
        {
            match self.load_ground_textures() {
                Ok(textures) => self.ground_textures = Some(textures),
                Err(error) => {
                    godot_error!("wave forge: {error}");
                    return false;
                }
            }
        }
        if !self.ground_material_stage.is_empty() {
            match self.materials_template() {
                Ok(template) => self.palette = Some(template),
                Err(error) => {
                    godot_error!("wave forge: {error}");
                    return false;
                }
            }
        } else {
            self.palette = None;
        }
        match self.far_layers(&pack) {
            Ok(levels) => self.far_levels = levels,
            Err(error) => {
                godot_error!("wave forge: {error}");
                return false;
            }
        }
        if self
            .far_levels
            .iter()
            .any(|level| !level.colours.is_empty())
        {
            self.ensure_vertex_colours();
        }
        self.rock = None;
        self.fluid = None;
        if !self.fluid_stage.is_empty() {
            let stage = self.fluid_stage.to_string();
            self.fluid = Some(VolumeLayer::new(stage));
            if self.fluid_colours.is_none() {
                let mut material = ShaderMaterial::new_gd();
                material.set_shader(&crate::shaders::reference(
                    "fluid.gdshader",
                    crate::shaders::FLUID,
                ));
                self.fluid_colours = Some(material);
            }
        }
        if !self.volume_stage.is_empty() {
            let stage = self.volume_stage.to_string();
            self.rock = Some(VolumeLayer::new(stage));
            self.ensure_vertex_colours();
        }
        if self.grass_stage.is_empty() {
            self.grass = None;
        } else {
            if pack.kind(&self.grass_stage.to_string()).is_none() || self.ground_stage.is_empty() {
                godot_error!(
                    "wave forge: grass_stage {} is no stage of the pack, or there is no ground_stage                      for grass to stand on",
                    self.grass_stage
                );
                return false;
            }
            let columns = [
                self.chunk_cells.x.max(1) as u32,
                self.chunk_cells.y.max(1) as u32,
            ];
            // Blades shrink away before the edge of the square of chunks that have grass, so no
            // edge shows.
            let span = Vector2::new(
                columns[0] as f32 * self.cell_size.x,
                columns[1] as f32 * self.cell_size.z,
            );
            let fade = GrassFade::of_radius(self.grass_radius.max(0) as u32, span);
            match Grass::new(
                self.grass_material.as_ref(),
                self.grass_per_cell.max(1) as u32,
                columns,
                fade,
            ) {
                Ok(grass) => self.grass = Some(grass),
                Err(error) => {
                    godot_error!("wave forge: {error}");
                    return false;
                }
            }
        }
        self.rules = rules.clone();
        self.sampler = Some(sampler);
        self.facts = Some(facts);
        self.pack = Some(pack);
        self.followed = None;
        self.pending.clear();
        self.ground_due.clear();
        self.placements = placements;
        for module in self.mesh_shapes.take().into_iter().flatten() {
            self.collision_shapes.remove(&module);
        }
        let threads = self.threads();
        // The towns' device is built on the stages' thread, which is where it is used.
        // The runtime the stages' thread generates with, and a world run too.
        let build: Builder = Arc::new(move || {
            let mut runtime = with_noises.clone()(Runtime::new(
                Arc::clone(&for_thread),
                seed,
                [shape.x, shape.y],
            ))?
            .with_threads(threads);
            if let Some(directory) = &frozen {
                runtime = runtime.with_store(Box::new(DirectoryStore::new(directory.clone())));
            }
            runtime
                .set_facts(thread_facts.clone())
                .map_err(|error| error.to_string())?;
            runtime
                .set_params(&thread_params)
                .map_err(|error| error.to_string())?;
            runtime
                .set_edits(&thread_edits)
                .map_err(|error| error.to_string())?;
            if !solves {
                return Ok(runtime);
            }
            let solver = wave_forge::SolverConfig::beside_rendering();
            let mut towns = WfcTowns::new(shape);
            for (name, file) in &rules {
                towns = match &cache {
                    Some(dir) => towns.with_rules(name, file.clone(), |rules| {
                        wave_forge::towns::gpu_solver_cached(rules, solver, dir)
                    }),
                    None => towns.with_rules(name, file.clone(), |rules| {
                        wave_forge::towns::gpu_solver(rules, solver)
                    }),
                }
                .map_err(|error| error.to_string())?;
            }
            runtime
                .with_towns(Box::new(towns))
                .map_err(|error| error.to_string())
        });
        self.builder = Some(Arc::clone(&build));
        self.worker = Some(crate::ending::Ending::new(
            if self.play_directory.is_empty() {
                StageWorker::spawn(move || build())
            } else {
                let directory = crate::paths::directory_path(&self.play_directory);
                StageWorker::play(
                    Arc::clone(self.pack.as_ref().expect("set above")),
                    [shape.x, shape.y],
                    Box::new(DirectoryStore::new(directory)),
                )
            },
        ));
        let worker = self.worker.as_ref().expect("set above");
        for (name, painting) in paintings {
            worker.give_painting(&name, painting);
        }
        self.started_with = Some(StartedWith::of(self));
        true
    }

    /// Generates around `position`, in Godot's world space. Call it as the player moves; it asks
    /// for new chunks only when the position enters another chunk. Called while the game runs, it
    /// turns `follow_camera` off: the script follows from then on.
    #[func]
    fn follow(&mut self, position: Vector3) {
        if !Engine::singleton().is_editor_hint() {
            self.follow_camera = false;
        }
        self.follow_position(position);
    }

    /// What `follow` does, without turning `follow_camera` off.
    fn follow_position(&mut self, position: Vector3) {
        let Some(worker) = &self.worker else {
            return;
        };
        let size = [
            self.chunk_cells.x.max(1) as f32 * self.cell_size.x,
            self.chunk_cells.y.max(1) as f32 * self.cell_size.z,
        ];
        self.followed_at = Vector2::new(position.x, position.z);
        self.placements.follow(self.followed_at);
        for level in &mut self.far_levels {
            level.follow(self.followed_at);
        }
        let chunk = ChunkCoord::new(
            (position.x / size[0]).floor() as i32,
            (position.z / size[1]).floor() as i32,
            0,
        );
        if self.followed == Some(chunk) {
            return;
        }
        self.followed = Some(chunk);
        // The view's chunks without ground may have had their fields all along, out past the old
        // view, where no ground is drawn.
        let view = self.view_radius.max(0);
        for y in -view..=view {
            for x in -view..=view {
                let near = ChunkCoord::new(chunk.x + x, chunk.y + y, 0);
                if !self.grounds.contains_key(&near) {
                    self.ground_due.insert(near);
                }
            }
        }
        // The grass, and the ground's tint toward it, fade about the followed chunk's centre.
        if let Some(grass) = &mut self.grass {
            let focus = Vector2::new(
                (chunk.x as f32 + 0.5) * size[0],
                (chunk.y as f32 + 0.5) * size[1],
            );
            grass.set_focus(focus);
            let fade = grass.fade();
            for material in self.chunk_materials.values_mut() {
                fade.apply(material);
            }
        }
        // A chunk's ground reads its heights, materials, channels and water from the chunks beyond
        // its +x and +y edges too, so those stages reach a chunk past the view, or the view's outer
        // ring would have no ground.
        let ground_inputs = [
            &self.ground_stage,
            &self.ground_material_stage,
            &self.ground_cavity_stage,
            &self.ground_wetness_stage,
            &self.ground_cover_stage,
            &self.water_stage,
        ];
        let beyond = self.view_radius.max(0) as u32 + 1;
        let targets: Vec<(String, Option<u32>)> = self
            .targets
            .as_slice()
            .iter()
            .map(|target| {
                let radius = self
                    .target_radii
                    .get(&StringName::from(target))
                    .map(|radius| radius.max(0) as u32);
                let radius = if ground_inputs.contains(&target) {
                    Some(radius.map_or(beyond, |radius| radius.max(beyond)))
                } else {
                    radius
                };
                (target.to_string(), radius)
            })
            .collect();
        let targets: Vec<(&str, Option<u32>)> = targets
            .iter()
            .map(|(target, radius)| (target.as_str(), *radius))
            .collect();
        let view = self.view_radius.max(0) as u32;
        worker.request_each(&[FocusPoint::new(chunk, view)], &targets);
        // A stage reaches as far as whatever reads it needs it, whether it is a target or not.
        let pack = self.pack.as_ref().expect("a worker runs a pack");
        let columns = [
            self.chunk_cells.x.max(1) as u32,
            self.chunk_cells.y.max(1) as u32,
        ];
        let mut reaches: HashMap<String, i32> = HashMap::new();
        for (target, radius) in &targets {
            let read = pack
                .reach(target, columns)
                .expect("a target is a stage of the pack");
            for (stage, cells) in read {
                let beyond = cells[0]
                    .div_ceil(columns[0])
                    .min(cells[1].div_ceil(columns[1]));
                let reach = (radius.unwrap_or(view) + beyond) as i32;
                let furthest = reaches.entry(stage).or_default();
                *furthest = reach.max(*furthest);
            }
        }
        self.placements.set_reaches(reaches);
        let canopy = self.canopy_rises();
        for level in &mut self.far_levels {
            level.rise(canopy);
        }
        self.place_sea(chunk, size);
    }

    /// A 64-bit hash of what `stage` holds for `chunk`, over its every bit, as 16 hexadecimal digits;
    /// empty until it has arrived. It is the same on every machine given the same seed, pack and
    /// edits, so players sharing a world compare it to confirm they agree.
    #[func]
    fn product_hash(&self, stage: GString, chunk: Vector3i) -> GString {
        self.worker
            .as_ref()
            .and_then(|worker| worker.product_hash(&stage.to_string(), from_vector(chunk)))
            .map_or_else(GString::new, |hash| {
                GString::from(format!("{hash:016x}").as_str())
            })
    }

    /// A 64-bit hash of what `chunk` holds of each of `targets`, in their order, as 16 hexadecimal
    /// digits; empty until every one has arrived. Two players with the same seed, pack, edits and
    /// targets get the same hash for every chunk.
    #[func]
    fn chunk_hash(&self, chunk: Vector3i) -> GString {
        let targets: Vec<String> = self
            .targets
            .as_slice()
            .iter()
            .map(GString::to_string)
            .collect();
        let stages: Vec<&str> = targets.iter().map(String::as_str).collect();
        self.worker
            .as_ref()
            .and_then(|worker| worker.chunk_hash(from_vector(chunk), &stages))
            .map_or_else(GString::new, |hash| {
                GString::from(format!("{hash:016x}").as_str())
            })
    }

    /// A field stage's values for a chunk, column by column with the lattice's x fastest; empty if
    /// it is not a field stage or the chunk has not arrived.
    #[func]
    fn field_values(&self, stage: GString, chunk: Vector3i) -> PackedFloat32Array {
        self.worker
            .as_ref()
            .and_then(|worker| worker.field(&stage.to_string(), from_vector(chunk)))
            .map_or_else(PackedFloat32Array::new, |field| {
                PackedFloat32Array::from(field.values.as_slice())
            })
    }

    /// A Rules stage's categories for a chunk, column by column with the lattice's x fastest, as
    /// indices into `category_names(stage)`; empty if it is not a Rules stage or the chunk has not
    /// arrived.
    #[func]
    fn categories(&self, stage: GString, chunk: Vector3i) -> PackedByteArray {
        self.worker
            .as_ref()
            .and_then(|worker| worker.categories(&stage.to_string(), from_vector(chunk)))
            .map_or_else(PackedByteArray::new, |categories| {
                PackedByteArray::from(categories.values.as_slice())
            })
    }

    /// A Region or TableCurves stage's curves that pass through a chunk: what names each one, its
    /// `region` (Vector2i) and `index` for a region job's, its `row` (PackedInt64Array) for a
    /// table's, its `points` in Godot's world space on the ground plane (y is 0), and its
    /// `values`. Empty if it is neither or the chunk has not arrived.
    #[func]
    fn curves(&self, stage: GString, chunk: Vector3i) -> Array<VarDictionary> {
        let Some(curves) = self
            .worker
            .as_ref()
            .and_then(|worker| worker.curves(&stage.to_string(), from_vector(chunk)))
        else {
            return Array::new();
        };
        let cell = self.cell_size;
        curves
            .iter()
            .map(|curve| {
                let points: PackedVector3Array = curve
                    .points
                    .iter()
                    .map(|&[x, y]| Vector3::new(x * cell.x, 0.0, y * cell.z))
                    .collect();
                let mut out = VarDictionary::new();
                match &curve.id {
                    CurveId::Region { region, index } => {
                        out.set(
                            &"region".to_variant(),
                            &Vector2i::new(region.0, region.1).to_variant(),
                        );
                        out.set(&"index".to_variant(), &i64::from(*index).to_variant());
                    }
                    CurveId::Row(row) => {
                        let row: PackedInt64Array = row.0.iter().map(|&part| part as i64).collect();
                        out.set(&"row".to_variant(), &row.to_variant());
                    }
                }
                out.set(&"points".to_variant(), &points.to_variant());
                out.set(
                    &"values".to_variant(),
                    &PackedFloat32Array::from(curve.values.as_slice()).to_variant(),
                );
                out
            })
            .collect()
    }

    /// The height of the ground at a position in Godot's world space, where its mesh at full detail
    /// stands above that point of the ground plane ([`ground_height`]): what a game stands a
    /// player or an object on. Without a `ground_stage`, the highest point of `volume_stage`'s
    /// surface there ([`volume_height`]), the top of the ground over a cave. NaN until the fields
    /// of `ground_stage` around it have arrived, or the surfaces within a cell of it are built, and
    /// without either stage.
    #[func]
    fn ground_height(&self, position: Vector3) -> f32 {
        self.ground_heights()
            .and_then(|height| height([position.x, position.z]))
            .unwrap_or(f32::NAN)
    }

    /// Where the ray from `from` along `along` first meets the ground `ground_height` gives, within
    /// 2 000 units, or null: what the editor's brush paints at. It steps half a cell at a time and
    /// halves the last step until the hit is within a hundredth of a cell.
    #[func]
    fn ground_under(&self, from: Vector3, along: Vector3) -> Variant {
        let Some(height) = self.ground_heights() else {
            return Variant::nil();
        };
        let along = along.normalized();
        let step = 0.5 * self.cell_size.x.min(self.cell_size.z);
        if step.is_nan() || step <= 0.0 || !along.is_finite() {
            return Variant::nil();
        }
        let below = |at: Vector3| height([at.x, at.z]).is_some_and(|ground| at.y <= ground);
        let mut travelled = 0.0;
        while travelled < 2000.0 {
            let at = from + along * travelled;
            if below(at) {
                // The surface lies within the last step: halve it until it is close enough.
                let (mut above, mut under) = ((travelled - step).max(0.0), travelled);
                while under - above > 0.01 * step {
                    let middle = 0.5 * (above + under);
                    if below(from + along * middle) {
                        under = middle;
                    } else {
                        above = middle;
                    }
                }
                return (from + along * under).to_variant();
            }
            travelled += step;
        }
        Variant::nil()
    }

    /// The ground's height at a point of the ground plane, in Godot's world, from `ground_stage`
    /// or else the volume's surface, as `ground_height` gives it; `None` without a running world.
    fn ground_heights(&self) -> Option<impl Fn([f32; 2]) -> Option<f32> + '_> {
        let worker = self.worker.as_ref()?;
        let columns = [
            self.chunk_cells.x.max(1) as u32,
            self.chunk_cells.y.max(1) as u32,
        ];
        let cell = self.cell_size.to_array();
        let stage = self.ground_stage.to_string();
        let rock = self.rock.as_ref();
        Some(move |at: [f32; 2]| {
            if stage.is_empty() {
                volume_height(
                    at,
                    columns,
                    |chunk| rock?.built.get(&chunk).map(|built| &built.mesh),
                    cell,
                )
            } else {
                ground_height(at, columns, |chunk| worker.field(&stage, chunk), cell)
            }
        })
    }

    /// A stage's value at a position in Godot's world space, on the ground plane, computed on the
    /// spot without generating chunks: a field's value, or a category's index. Field, Rules,
    /// Nearest, Blur, Delta, Horizon, Erode and Area stages can be sampled, with whatever they read; another stage
    /// is reported as an error and gives NaN.
    #[func]
    fn sample(&self, stage: GString, position: Vector3) -> f32 {
        let Some(sampler) = &self.sampler else {
            godot_error!("wave forge: sample before start");
            return f32::NAN;
        };
        let at = [position.x / self.cell_size.x, position.z / self.cell_size.z];
        match sampler.sample(&stage.to_string(), at) {
            Ok(value) => value,
            Err(error) => {
                godot_error!("wave forge: {error}");
                f32::NAN
            }
        }
    }

    /// A world map: a stage's values over `size` of its own columns from `min`, row by row with x
    /// fastest, one value per column of a coarse stage. Computed on Godot's thread without
    /// generating chunks, for a game to read before play, a history's say. Empty, with an error
    /// reported, for a stage that cannot be sampled.
    #[func]
    fn atlas(&self, stage: GString, min: Vector2i, size: Vector2i) -> PackedFloat32Array {
        let Some(sampler) = &self.sampler else {
            godot_error!("wave forge: atlas before start");
            return PackedFloat32Array::new();
        };
        let area = [size.x.max(0) as u32, size.y.max(0) as u32];
        match sampler.atlas(
            &stage.to_string(),
            [i64::from(min.x), i64::from(min.y)],
            area,
        ) {
            Ok(values) => PackedFloat32Array::from(values.as_slice()),
            Err(error) => {
                godot_error!("wave forge: {error}");
                PackedFloat32Array::new()
            }
        }
    }

    /// Replaces the rows of a given table of facts, a history's villages say: an Array, typed or
    /// not, of Dictionaries, each with an `id`, a whole number from 0 that the game chooses, and a
    /// value for every column of the table, a number or, for a column of names, one of its names. Every generated table below
    /// it is computed again, and the stages that read any of them are generated again, with
    /// `stage_dropped` and `stage_ready` for their chunks. Returns whether the rows were taken; why
    /// not is reported as an error, and nothing changes.
    #[func]
    fn give_table(&mut self, table: GString, rows: AnyArray) -> bool {
        let (Some(facts), Some(sampler), Some(worker)) =
            (&self.facts, &mut self.sampler, &self.worker)
        else {
            godot_error!("wave forge: give_table before start");
            return false;
        };
        let mut given = Vec::with_capacity(rows.len());
        for row in rows.iter_shared() {
            let Ok(row) = row.try_to::<VarDictionary>() else {
                godot_error!("wave forge: table {table:?}: a row that is not a Dictionary: {row}");
                return false;
            };
            match given_row(&row) {
                Ok(row) => given.push(row),
                Err(message) => {
                    godot_error!("wave forge: table {table:?}: {message}");
                    return false;
                }
            }
        }
        let mut next = facts.clone();
        if let Err(error) = next
            .give(&table.to_string(), given)
            .and_then(|()| sampler.set_facts(next.clone()).map(|_| ()))
        {
            godot_error!("wave forge: {error}");
            return false;
        }
        worker.set_facts(next.clone());
        self.facts = Some(next);
        true
    }

    /// Gives the Painted and Wang stages that read painting `name` its pixels, a map the game
    /// paints or a sheet of tiles say, laid on the ground as the top view shows it: the image's x
    /// along +x and its rows along +z.
    /// Its colours have to be the ones painted, so a VRAM-compressed import is refused; mipmaps
    /// are not read. The stages that read the painting are generated again, with `stage_dropped`
    /// and `stage_ready` for their chunks. Returns whether it was taken; why not, a colour a legend
    /// does not name say, is reported as an error, and nothing changes.
    #[func]
    fn give_painting(&mut self, name: GString, image: Gd<Image>) -> bool {
        let (Some(sampler), Some(worker)) = (&mut self.sampler, &self.worker) else {
            godot_error!("wave forge: give_painting before start");
            return false;
        };
        let name = name.to_string();
        let Some(painting) = painting_of(&name, &image) else {
            return false;
        };
        if let Err(error) = sampler.give_painting(&name, painting.clone()) {
            godot_error!("wave forge: {error}");
            return false;
        }
        worker.give_painting(&name, painting);
        true
    }

    /// `paintings`.
    #[func]
    fn get_paintings(&self) -> VarDictionary {
        self.paintings.clone()
    }

    /// Sets `paintings`, giving each to the running world, if one runs. A running world cannot
    /// forget a painting, so one that `paintings` no longer holds starts the world again, as an
    /// editor's undo of a map's first stroke does.
    #[func]
    fn set_paintings(&mut self, paintings: VarDictionary) {
        let dropped = self
            .paintings
            .keys_array()
            .iter_shared()
            .any(|name| !paintings.contains_key(&name));
        self.paintings = paintings;
        if self.worker.is_none() {
            return;
        }
        if dropped {
            self.start();
            return;
        }
        for (name, image) in self.paintings.clone().iter_shared() {
            let (Some(name), Ok(image)) = (painting_name(&name), image.try_to::<Gd<Image>>())
            else {
                godot_error!(
                    "wave forge: paintings holds {name} as {image}, not a name and an Image"
                );
                continue;
            };
            self.give_painting(GString::from(name.as_str()), image);
        }
    }

    /// Paints a stroke along `path`, points in Godot's world space, into the map of Painted stage
    /// `stage`, in the colour its legend gives `category`, with a round hard brush of `radius`
    /// cells: each pixel whose centre lies within the radius of the path takes the colour whole.
    /// The map is `paintings`' image of the stage's painting, made when it has none to cover the
    /// pack's bound in the colour of the stage's `otherwise`, or its legend's first. The stages
    /// that read it are generated again. An editor undoes a stroke by setting `paintings` back.
    /// Returns whether the stroke painted; if not, why is reported as an error and nothing
    /// changes.
    #[func]
    fn paint_map(
        &mut self,
        stage: GString,
        category: GString,
        radius: f32,
        path: PackedVector3Array,
    ) -> bool {
        let Some(pack) = &self.pack else {
            godot_error!("wave forge: paint_map before start");
            return false;
        };
        let stage_name = stage.to_string();
        let Some(StageKind::Painted {
            painting,
            origin,
            cell,
            legend,
            otherwise,
        }) = pack.kind(&stage_name)
        else {
            godot_error!("wave forge: {stage_name} is no Painted stage");
            return false;
        };
        let category = category.to_string();
        let Some(&(colour, _)) = legend.iter().find(|(_, name)| *name == category) else {
            godot_error!("wave forge: stage {stage_name}'s legend has no colour for {category:?}");
            return false;
        };
        let held = self
            .paintings
            .iter_shared()
            .find(|(name, _)| painting_name(name).as_ref() == Some(painting));
        // The map keeps the key it is held under, a String or a StringName.
        let key = held.as_ref().map_or_else(
            || GString::from(painting.as_str()).to_variant(),
            |(name, _)| name.clone(),
        );
        let mut picture = match held.map(|(_, image)| image.try_to::<Gd<Image>>()) {
            Some(Ok(image)) => match painting_of(painting, &image) {
                Some(picture) => picture,
                None => return false,
            },
            Some(Err(_)) => {
                godot_error!("wave forge: paintings holds {painting:?} as no Image");
                return false;
            }
            None => {
                let Some(bound) = pack.bound() else {
                    godot_error!(
                        "wave forge: paintings holds no {painting:?} and the pack has no bound \
                         to size it by; give it an image first"
                    );
                    return false;
                };
                let (_, max) = bound.extent();
                let side = |axis: usize, from: f32| ((max[axis] - from) / cell).ceil().max(1.0);
                let (width, height) = (side(0, origin.0) as u32, side(1, origin.1) as u32);
                let fill = legend
                    .iter()
                    .find(|(_, name)| name == otherwise)
                    .unwrap_or(&legend[0])
                    .0;
                Painting {
                    width,
                    height,
                    pixels: vec![[fill[0], fill[1], fill[2], 255]; (width * height) as usize],
                }
            }
        };
        let pixels: Vec<[f32; 2]> = path
            .as_slice()
            .iter()
            .map(|&at| {
                let [x, y, _] = self.cells_at(at);
                [(x - origin.0) / cell, (y - origin.1) / cell]
            })
            .collect();
        picture.paint_stroke(
            &pixels,
            radius / cell,
            [colour[0], colour[1], colour[2], 255],
        );
        let bytes: Vec<u8> = picture.pixels.iter().flatten().copied().collect();
        let Some(image) = Image::create_from_data(
            picture.width as i32,
            picture.height as i32,
            false,
            ImageFormat::RGBA8,
            &PackedByteArray::from(bytes.as_slice()),
        ) else {
            godot_error!("wave forge: the painted map could not be made into an image");
            return false;
        };
        let painting = painting.clone();
        if !self.give_painting(GString::from(painting.as_str()), image.clone()) {
            return false;
        }
        // A new dictionary, so one an editor kept for undo still holds the map as it was.
        let mut next = self.paintings.duplicate_shallow();
        next.set(&key, &image.to_variant());
        self.paintings = next;
        true
    }

    /// Takes away a point a Scatter stage placed, a felled tree say: the point with the id
    /// `point_sets` gave it, in the chunk it arrived in. The chunk is generated again without it,
    /// and stays so through eviction; `edits_log` saves it. Returns whether the chunk holds such a
    /// point; if not, that is reported as an error and nothing changes.
    #[func]
    fn remove_point(&mut self, stage: GString, chunk: Vector3i, id: i64) -> bool {
        let Some(point) = self.worker.as_ref().and_then(|worker| {
            worker
                .points(&stage.to_string(), from_vector(chunk))?
                .iter()
                .find(|point| local_id(point.id.local) == id)
                .cloned()
        }) else {
            godot_error!("wave forge: {stage} holds no point {id} in chunk {chunk}");
            return false;
        };
        self.edit(Edit::Remove {
            point: PointId::from(point.id),
            at: [point.position[0], point.position[1]],
        })
    }

    /// Paints a stroke of `brush` along `path`, points in Godot's world space, as edits of the
    /// world ([packs.md](packs.md#edits)): what they reach is generated again, and `edits_log`
    /// saves them. `brush` is a Dictionary: its `brush` is `"raise"`, `"smooth"`, `"dig"`, `"fill"`
    /// or `"remove"`; `stage` names the field or volume it paints, or `stages` the point stages a
    /// remove takes points of; `radius` is in cells; and `strength`, for raise and smooth, is how
    /// many cells a raise lifts the path by, negative to lower, or from 0 to 1 how far a smooth
    /// pulls. An editor undoes a stroke by giving back the `edits_log` it had before. Returns
    /// whether the stroke painted; if not, why is reported as an error and nothing changes.
    #[func]
    fn paint(&mut self, brush: VarDictionary, path: PackedVector3Array) -> bool {
        let Some(brush) = brush_of(&brush) else {
            godot_error!("wave forge: a brush of {brush}");
            return false;
        };
        let (Some(sampler), Some(worker)) = (&self.sampler, &self.worker) else {
            godot_error!("wave forge: paint before start");
            return false;
        };
        let cells: Vec<[f32; 3]> = path
            .as_slice()
            .iter()
            .map(|&at| self.cells_at(at))
            .collect();
        let edits = match stroke(&NodeCanvas { sampler, worker }, &brush, &cells) {
            Ok(edits) => edits,
            Err(error) => {
                godot_error!("wave forge: {error}");
                return false;
            }
        };
        let mut next = self.edits.clone();
        next.log.extend(edits);
        self.set_edits(next)
    }

    /// Raises a field stage's value, the ground's height in cells say, by `by` at the column under
    /// `position` in Godot's world space; a negative `by` digs. Readers of the field within their
    /// reach are generated again, and the raise stays through eviction; `edits_log` saves it.
    /// Returns whether the stage is a field; if not, that is reported as an error.
    #[func]
    fn raise(&mut self, stage: GString, position: Vector3, by: f32) -> bool {
        let Some(scale) = self
            .pack
            .as_ref()
            .and_then(|pack| pack.scale(&stage.to_string()))
        else {
            godot_error!("wave forge: no stage is named {stage}");
            return false;
        };
        let cell = [
            self.cell_size.x * scale as f32,
            self.cell_size.z * scale as f32,
        ];
        self.edit(Edit::Raise {
            stage: stage.to_string(),
            column: (
                (position.x / cell[0]).floor() as i64,
                (position.z / cell[1]).floor() as i64,
            ),
            by,
        })
    }

    /// Digs a ball of `radius` cells out of a Volume or Carve stage around `position` in Godot's
    /// world space ([packs.md](packs.md#edits)): the chunks it reaches are generated again with it,
    /// and it stays through eviction; `edits_log` saves it. Returns whether the stage is a volume;
    /// if not, that is reported as an error.
    #[func]
    fn dig(&mut self, stage: GString, position: Vector3, radius: f32) -> bool {
        let at = self.cells_at(position);
        self.edit(Edit::Dig {
            stage: stage.to_string(),
            at,
            radius,
        })
    }

    /// Fills a ball of `radius` cells into a Volume or Carve stage around `position`, as `dig`
    /// digs one.
    #[func]
    fn fill(&mut self, stage: GString, position: Vector3, radius: f32) -> bool {
        let at = self.cells_at(position);
        self.edit(Edit::Fill {
            stage: stage.to_string(),
            at,
            radius,
        })
    }

    /// Asks the stages' thread for a save of the world, which arrives as the `saved` signal.
    #[func]
    fn request_save(&self) {
        match &self.worker {
            Some(worker) => worker.request_save(),
            None => godot_error!("wave forge: request_save before start"),
        }
    }

    /// Brings the world back from a save `saved` gave: the edits, and every chunk of a frozen
    /// stage as it was first generated, even if the pack has changed since. Returns whether the
    /// text is a save the pack takes; if not, that is reported as an error and nothing changes.
    #[func]
    fn load_save(&mut self, text: GString) -> bool {
        let (Some(sampler), Some(worker)) = (&mut self.sampler, &self.worker) else {
            godot_error!("wave forge: load_save before start");
            return false;
        };
        let save = match Save::from_ron(&text.to_string()) {
            Ok(save) => save,
            Err(error) => {
                godot_error!("wave forge: {error}");
                return false;
            }
        };
        if let Err(error) = sampler.load(&save) {
            godot_error!("wave forge: {error}");
            return false;
        }
        self.edits = save.edits.clone();
        worker.load(save);
        true
    }

    /// The player's edits as text, for a save: a world is its pack, seed, facts and edits.
    #[func]
    fn edits_log(&self) -> GString {
        GString::from(self.edits.to_ron().as_str())
    }

    /// Sets `edits_text`: before `start`, the edits `start` applies; after, as `set_edits_log`.
    #[func]
    fn set_edits_text(&mut self, text: GString) {
        match Edits::from_ron(&text.to_string()) {
            Ok(edits) if self.worker.is_none() => self.edits = edits,
            Ok(edits) => {
                self.set_edits(edits);
            }
            Err(error) => godot_error!("wave forge: edits_text: {error}"),
        }
    }

    /// Replaces the player's edits with a log `edits_log` gave, from a save. Returns whether the
    /// text is such a log for this pack; if not, that is reported as an error and nothing
    /// changes.
    #[func]
    fn set_edits_log(&mut self, text: GString) -> bool {
        match Edits::from_ron(&text.to_string()) {
            Ok(edits) => self.set_edits(edits),
            Err(error) => {
                godot_error!("wave forge: {error}");
                false
            }
        }
    }

    /// Focuses the stages on one row of a table, a planet's say, whose columns stages read through
    /// `Row`; `id` is the row's id as `table_rows` gives it. The stages that read the table are
    /// generated again. Returns whether the table has the row; if not, that is reported as an
    /// error and nothing changes.
    #[func]
    fn focus_row(&mut self, table: GString, id: PackedInt64Array) -> bool {
        let (Some(sampler), Some(worker)) = (&mut self.sampler, &self.worker) else {
            godot_error!("wave forge: focus_row before start");
            return false;
        };
        let Ok(parts) = id
            .as_slice()
            .iter()
            .map(|&part| u64::try_from(part))
            .collect::<Result<Vec<u64>, _>>()
        else {
            godot_error!("wave forge: a row id of negative numbers, {id:?}");
            return false;
        };
        let id = RowId(parts);
        if let Err(error) = sampler.focus(&table.to_string(), id.clone()) {
            godot_error!("wave forge: {error}");
            return false;
        }
        worker.focus(&table.to_string(), id);
        true
    }

    /// The pack's parameters as `stack` or `pack_file` declares them, read again when the stack's
    /// pack or the file named changes; none if they hold no pack that loads.
    fn pack_param_defs(&mut self) -> BTreeMap<String, ParamDef> {
        // A file is read again when another is named, and a stack's text each time, since the
        // inspector edits it in place.
        let (source, text) = match &self.stack {
            Some(_) => {
                let text = self.pack_source().unwrap_or_default();
                (GString::from(text.as_str()), Some(text))
            }
            None => (self.pack_file.clone(), None),
        };
        let fresh = !matches!(&self.listed_params, Some((listed, _)) if *listed == source);
        if fresh {
            let text = text.unwrap_or_else(|| FileAccess::get_file_as_string(&source).to_string());
            let defs = Pack::parse(&text)
                .map(|pack| pack.params().clone())
                .unwrap_or_default();
            self.listed_params = Some((source, defs));
        }
        self.listed_params
            .as_ref()
            .map(|(_, defs)| defs.clone())
            .unwrap_or_default()
    }

    /// Sets the pack's parameters named in `values`, name to number, while the stages run: what
    /// reads a changed one is generated again, and nothing else. Returns whether every name is a
    /// parameter of the pack and every value in its range; if not, that is reported as an error
    /// and nothing changes.
    #[func]
    fn update_params(&mut self, values: VarDictionary) -> bool {
        let (Some(sampler), Some(worker)) = (&mut self.sampler, &self.worker) else {
            godot_error!("wave forge: update_params before start");
            return false;
        };
        let Some(parsed) = param_values(&values) else {
            godot_error!("wave forge: update_params takes names and numbers, not {values}");
            return false;
        };
        if let Err(error) = sampler.set_params(&parsed) {
            godot_error!("wave forge: {error}");
            return false;
        }
        worker.set_params(parsed);
        for (name, value) in values.iter_shared() {
            self.params.set(&name, &value);
        }
        true
    }

    /// The pack's parameters, in the order of their names: each a Dictionary with its `name`, its
    /// `default`, its range as `min` and `max`, and its `value` now. Empty before `start`.
    #[func]
    fn pack_params(&self) -> Array<VarDictionary> {
        let (Some(pack), Some(sampler)) = (&self.pack, &self.sampler) else {
            return Array::new();
        };
        pack.params()
            .iter()
            .map(|(name, param)| {
                let mut out = VarDictionary::new();
                out.set(&"name".to_variant(), &name.to_variant());
                out.set(&"default".to_variant(), &param.default.to_variant());
                out.set(&"min".to_variant(), &param.range.0.to_variant());
                out.set(&"max".to_variant(), &param.range.1.to_variant());
                out.set(&"value".to_variant(), &sampler.params()[name].to_variant());
                out
            })
            .collect()
    }

    /// A table's rows, in the order of their ids: each a Dictionary with its `id`, a
    /// PackedInt64Array (the game's id for a given row; the parent row's id and the row's index
    /// among its siblings for a generated one), and a value for every column, a float or, for a
    /// column of names, the name. Empty, with an error reported, for a table the pack does not name.
    #[func]
    fn table_rows(&self, table: GString) -> Array<VarDictionary> {
        let name = table.to_string();
        let (Some(pack), Some(facts)) = (&self.pack, &self.facts) else {
            godot_error!("wave forge: table_rows before start");
            return Array::new();
        };
        let (Some(kind), Some(rows)) = (pack.table(&name), facts.table(&name)) else {
            godot_error!("wave forge: no table is named {name:?}");
            return Array::new();
        };
        let names: Vec<Option<&[String]>> = match kind {
            TableKind::Given { columns } => columns
                .iter()
                .map(|(_, column)| match column {
                    Column::Number => None,
                    Column::Names(names) => Some(names.as_slice()),
                })
                .collect(),
            TableKind::Generated { columns, .. } => vec![None; columns.len()],
        };
        rows.rows
            .iter()
            .map(|row| {
                let mut out = VarDictionary::new();
                let id: PackedInt64Array = row.id.0.iter().map(|&part| part as i64).collect();
                out.set(&"id".to_variant(), &id.to_variant());
                for ((column, value), names) in rows.columns.iter().zip(&row.values).zip(&names) {
                    let value = match names {
                        Some(names) => GString::from(names[*value as usize].as_str()).to_variant(),
                        None => value.to_variant(),
                    };
                    out.set(&column.to_variant(), &value);
                }
                out
            })
            .collect()
    }

    /// The pack `text` holds as plain data, the shape GDScript edits it in: a Dictionary of its
    /// `version`, `stages`, `params`, `noises` and the rest, each stage a Dictionary of its `name`,
    /// `scale`, `persist` and `kind`, and a kind a Dictionary of one key, the kind's name, holding
    /// its fields as a pack file writes them. Whole numbers are ints. Empty, with the library's
    /// reason as an error, if `text` is no valid pack.
    #[func]
    fn pack_dictionary(text: GString) -> VarDictionary {
        crate::pack_data::pack_data(&text.to_string()).unwrap_or_else(|error| {
            godot_error!("wave forge: not a pack: {error}");
            VarDictionary::new()
        })
    }

    /// Every translation key a site of the pack `text` can be named by, sorted: `wf-place-<kind>`
    /// for each kind of its location tables, which a game translates in the `wave_forge` context
    /// (docs/reference/godot.md, "Place names in translation templates"). Empty, with the library's
    /// reason as an error, if `text` is no valid pack.
    #[func]
    fn pack_name_keys(text: GString) -> PackedStringArray {
        match Pack::parse(&text.to_string()) {
            Ok(pack) => pack.name_keys().iter().map(GString::from).collect(),
            Err(error) => {
                godot_error!("wave forge: not a pack: {error}");
                PackedStringArray::new()
            }
        }
    }

    /// The text of the pack `data` holds, in the shape `pack_dictionary` gives, written as a pack
    /// file is: what a stack of stages edited in the editor saves. A whole number may be an int or
    /// a float. Empty, with the reason as an error, where `data` holds something no pack holds,
    /// or is no valid pack.
    #[func]
    fn pack_text(data: VarDictionary) -> GString {
        crate::pack_data::pack_text(&data).map_or_else(
            |error| {
                godot_error!("wave forge: not a pack: {error}");
                GString::new()
            },
            |text| GString::from(text.as_str()),
        )
    }

    /// The categories a Rules stage names, in the order of their indices; empty for another stage.
    #[func]
    fn category_names(&self, stage: GString) -> PackedStringArray {
        self.pack
            .as_ref()
            .and_then(|pack| pack.kind(&stage.to_string()))
            .map_or_else(PackedStringArray::new, |kind| {
                kind.categories().into_iter().map(GString::from).collect()
            })
    }

    /// A Solve stage's town in a chunk: its site's `region` (Vector2i) or `row` (PackedInt64Array)
    /// as `sites` gives them, the site's levelled `height`, in
    /// cells, and the chunk's `tiles` as the rule set's tile indices, x fastest, then y, then z.
    /// Empty outside every site or before the chunk arrives.
    #[func]
    fn town(&self, stage: GString, chunk: Vector3i) -> VarDictionary {
        let mut out = VarDictionary::new();
        let Some(town) = self
            .worker
            .as_ref()
            .and_then(|worker| worker.tiles(&stage.to_string(), from_vector(chunk)))
        else {
            return out;
        };
        let tiles: PackedInt32Array = town.tiles.iter().map(|&tile| i32::from(tile)).collect();
        name_site(&mut out, &town.site);
        out.set(&"height".to_variant(), &town.height.to_variant());
        out.set(
            &"rules".to_variant(),
            &GString::from(town.rules.as_ref()).to_variant(),
        );
        out.set(&"tiles".to_variant(), &tiles.to_variant());
        out
    }

    /// A town chunk's placements of the modules named in `names` (every module if it is empty),
    /// ready to draw, as [`crate::WaveForgeWorld`]'s `instance_sets` gives a city's: one dictionary
    /// per module with its `name`, its `transforms` as a MultiMesh buffer (each module's unit model
    /// turned by its tile, scaled to the cell, at the cell's centre, raised to the site's height),
    /// and each instance's `ids`. Empty outside every site or before the chunk arrives.
    #[func]
    fn town_instance_sets(
        &self,
        stage: GString,
        chunk: Vector3i,
        names: PackedStringArray,
    ) -> Array<VarDictionary> {
        let wanted: Vec<String> = names.as_slice().iter().map(ToString::to_string).collect();
        let drawn = |name: &str| wanted.is_empty() || wanted.iter().any(|w| w == name);
        let Some((sets, lift)) = self.town_sets(&stage.to_string(), from_vector(chunk), drawn)
        else {
            return Array::new();
        };
        sets.into_iter()
            .map(|set| {
                let mut transforms = set.transforms(self.cell_size.to_array());
                for row in transforms.chunks_mut(12) {
                    row[7] += lift;
                }
                let ids: PackedInt64Array = set.ids.iter().map(|id| local_id(id.local)).collect();
                let mut out = VarDictionary::new();
                out.set(&"name".to_variant(), &GString::from(&set.name).to_variant());
                out.set(
                    &"transforms".to_variant(),
                    &PackedFloat32Array::from(transforms.as_slice()).to_variant(),
                );
                out.set(&"ids".to_variant(), &ids.to_variant());
                out
            })
            .collect()
    }

    /// Gives every module a collider of its item's shapes in `library`, the kit a module set was
    /// imported from, as `set_collision_shape` gives one: an item's only shape if it has one at no
    /// offset, or else all of them as one concave shape, where a `GridMap` would place them in the
    /// item's cell. A module whose item has no shapes keeps what it has.
    #[func]
    fn set_collision_shapes(&mut self, library: Gd<MeshLibrary>) {
        for (module, shape) in crate::kit::item_shapes(&library) {
            self.set_collision_shape(GString::from(module.as_str()), Some(shape));
        }
    }

    /// Gives every cell of a town's `module` a collider of `shape` in the chunks within
    /// `collider_radius`, turned by the tile's rotation and centred on the cell, for every Solve
    /// stage. The shape is sized for one cell in Godot's world units. Null takes it away.
    #[func]
    fn set_collision_shape(&mut self, module: GString, shape: Option<Gd<Shape3D>>) {
        match shape {
            Some(shape) => self.collision_shapes.insert(module.to_string(), shape),
            None => self.collision_shapes.remove(&module.to_string()),
        };
        self.free_bodies();
        // Navigation is baked again with the new shapes over the next frames.
        self.shape_faces.clear();
        self.navigation.clear();
        self.walkable.clear();
    }

    /// The chunks within `occluder_radius` that have occluders, of their towns' solid cells.
    #[func]
    fn occluder_chunks(&self) -> Array<Vector3i> {
        self.occluders.chunks().map(to_vector).collect()
    }

    /// The boxes that occlude for a chunk: an `AABB` per box of its towns' solid cells in Godot's
    /// world, raised to each town's site, the boxes together covering each solid cell once. Empty
    /// for a chunk without a town.
    #[func]
    fn town_occluders(&self, chunk: Vector3i) -> Array<Aabb> {
        self.town_occluder_boxes(from_vector(chunk))
            .iter()
            .map(|cell_box| {
                let min = Vector3::from_array(cell_box.min);
                Aabb::new(min, Vector3::from_array(cell_box.max) - min)
            })
            .collect()
    }

    /// The chunks whose navigation mesh is in the map. A chunk being baked again keeps its last
    /// mesh until the new one is in.
    #[func]
    fn navigation_chunks(&self) -> Array<Vector3i> {
        self.navigation.chunks().map(to_vector).collect()
    }

    /// The names of the modules in the rule set `rules` (as `rules_files` names it) that carry
    /// `tag`, each once: what a game assigns shapes and scenes by. Empty for a tile set, which has
    /// no tags, or a rule set the node has not loaded.
    #[func]
    fn modules_tagged(&self, rules: GString, tag: GString) -> PackedStringArray {
        let Some(file) = self.rules.get(&rules.to_string()) else {
            return PackedStringArray::new();
        };
        let mut names: Vec<&str> = file
            .tiles_tagged(&tag.to_string())
            .into_iter()
            .map(|tile| file.name(tile))
            .collect();
        names.sort_unstable();
        names.dedup();
        names.into_iter().map(GString::from).collect()
    }

    /// The material a chunk's ground is drawn with, when `ground_material_stage` gives it one of
    /// its own; null otherwise or before the chunk's ground is built.
    #[func]
    fn ground_material_of(&self, chunk: Vector3i) -> Option<Gd<ShaderMaterial>> {
        self.chunk_materials.get(&from_vector(chunk)).cloned()
    }

    /// The material a coarse chunk's far ground is drawn with, when `ground_material_stage` and
    /// `far_ground_material_stage` give it a copy of the ground material of its own; null otherwise
    /// or before its far ground is drawn.
    #[func]
    fn far_ground_material_of(&self, chunk: Vector3i) -> Option<Gd<ShaderMaterial>> {
        let chunk = from_vector(chunk);
        let level = self.far_levels.first()?;
        if !level.shown.contains(&chunk) {
            return None;
        }
        level
            .grounds
            .get(&far_group_of(chunk))
            .and_then(|drawn| drawn.material.clone())
    }

    /// The reference ground shader's code, to copy into a shader of a game's own.
    #[func]
    fn ground_shader_code(&self) -> GString {
        GString::from(crate::shaders::GROUND)
    }

    /// The chunks that have grass.
    #[func]
    fn grass_chunks(&self) -> Array<Vector3i> {
        self.grass
            .iter()
            .flat_map(Grass::chunks)
            .map(to_vector)
            .collect()
    }

    /// A chunk's copy of the grass material, holding its cover and ground heights; null without
    /// grass there.
    #[func]
    fn grass_material_of(&self, chunk: Vector3i) -> Option<Gd<ShaderMaterial>> {
        self.grass.as_ref()?.material_of(from_vector(chunk))
    }

    /// The reference vegetation shader's code: give it to the material of a plant's mesh bound in
    /// `scenes`, and the plant bends in the global wind by the phase and stiffness its MultiMesh
    /// carries per instance.
    #[func]
    fn vegetation_shader_code(&self) -> GString {
        GString::from(crate::shaders::VEGETATION)
    }

    /// The reference fluid shader's code, to copy into a shader of a game's own.
    #[func]
    fn fluid_shader_code(&self) -> GString {
        GString::from(crate::shaders::FLUID)
    }

    /// The reference grass shader's code, to copy into a shader of a game's own.
    #[func]
    fn grass_shader_code(&self) -> GString {
        GString::from(crate::shaders::GRASS)
    }

    /// The chunks whose ground is built.
    #[func]
    fn ground_chunks(&self) -> Array<Vector3i> {
        self.grounds.keys().map(|&chunk| to_vector(chunk)).collect()
    }

    /// The `RenderingServer` mesh a chunk's ground is drawn with; an invalid RID if it is not.
    #[func]
    fn ground_mesh_of(&self, chunk: Vector3i) -> Rid {
        self.grounds
            .get(&from_vector(chunk))
            .map_or(Rid::Invalid, |&(_, mesh, _)| mesh)
    }

    /// The chunks of `far_ground_stage` whose far ground is drawn.
    #[func]
    fn far_ground_chunks(&self) -> Array<Vector3i> {
        self.far_ground_level_chunks(0)
    }

    /// The chunks of a level of the far ground that are drawn: 0 for `far_ground_stage`, then the
    /// stages of `far_ground_coarser_stages`. Empty for a level there is none of.
    #[func]
    fn far_ground_level_chunks(&self, level: i64) -> Array<Vector3i> {
        usize::try_from(level)
            .ok()
            .and_then(|level| self.far_levels.get(level))
            .map(|level| level.shown.iter().map(|&chunk| to_vector(chunk)).collect())
            .unwrap_or_default()
    }

    /// A coarse chunk's far ground: `positions` (PackedVector3Array) relative to the corner of the
    /// first chunk of the WFC lattice it covers, and `colours` (PackedColorArray), each vertex's
    /// colour from `far_ground_material_stage`, empty without one. Empty if it is not drawn.
    #[func]
    fn far_ground_surface(&self, chunk: Vector3i) -> VarDictionary {
        let mut out = VarDictionary::new();
        let chunk = from_vector(chunk);
        let drawn = self
            .far_levels
            .first()
            .filter(|level| level.shown.contains(&chunk))
            .and_then(|level| level.built.get(&chunk));
        if let Some(built) = drawn {
            let positions: PackedVector3Array = built
                .far
                .positions
                .iter()
                .map(|&[x, y, z]| Vector3::new(x, y, z))
                .collect();
            let colours: PackedColorArray = built.colours.iter().copied().collect();
            out.set(&"positions".to_variant(), &positions.to_variant());
            out.set(&"colours".to_variant(), &colours.to_variant());
        }
        out
    }

    /// The sounds the terrain makes in a chunk, as the pack's `ambience` declares them: a
    /// dictionary per emitter with its `position` in Godot's world, its `key` and its `volume`,
    /// from 0 to 1. Empty until what it reads has arrived. A game that maps the keys itself leaves
    /// `audio_radius` below zero and reads these.
    #[func]
    fn ambience(&self, chunk: Vector3i) -> Array<VarDictionary> {
        let (Some(worker), Some(pack)) = (&self.worker, &self.pack) else {
            return Array::new();
        };
        let size = [
            self.chunk_cells.x.max(1) as u32,
            self.chunk_cells.y.max(1) as u32,
        ];
        let emitters = chunk_ambience(
            pack.ambience(),
            from_vector(chunk),
            size,
            |stage, at| worker.curves(stage, at),
            |stage, at| worker.field(stage, at),
            self.cell_size.to_array(),
        );
        emitters
            .unwrap_or_default()
            .iter()
            .map(|emitter| {
                let mut out = VarDictionary::new();
                out.set(
                    &"position".to_variant(),
                    &Vector3::from_array(emitter.at).to_variant(),
                );
                out.set(&"key".to_variant(), &emitter.key.to_variant());
                out.set(&"volume".to_variant(), &emitter.volume.to_variant());
                out
            })
            .collect()
    }

    /// The chunks whose lakes and rivers are drawn: those with water in them.
    #[func]
    fn water_chunks(&self) -> Array<Vector3i> {
        self.waters.keys().map(|&chunk| to_vector(chunk)).collect()
    }

    /// A chunk's water, relative to the chunk's corner on the ground plane: `positions`
    /// (PackedVector3Array) on the ground's grid, `depths` (PackedFloat32Array, how deep the water
    /// stands over the ground at each vertex, 0 where it is dry, as the water's mesh holds it in its
    /// second UV's x) and `indices` (PackedInt32Array, three per triangle, clockwise seen from
    /// above as Godot's front faces are, as drawn). Empty if the chunk has no water drawn.
    #[func]
    fn water_surface_of(&self, chunk: Vector3i) -> VarDictionary {
        let mut out = VarDictionary::new();
        if let Some((water, _, _)) = self.waters.get(&from_vector(chunk)) {
            let positions: PackedVector3Array = water
                .positions
                .iter()
                .map(|&[x, y, z]| Vector3::new(x, y, z))
                .collect();
            out.set(&"positions".to_variant(), &positions.to_variant());
            out.set(
                &"depths".to_variant(),
                &PackedFloat32Array::from(water.depths.as_slice()).to_variant(),
            );
            out.set(
                &"indices".to_variant(),
                &godot_triangles(&water.indices).to_variant(),
            );
        }
        out
    }

    /// The chunks of `volume_stage` whose surface is built, those without triangles included.
    #[func]
    fn volume_chunks(&self) -> Array<Vector3i> {
        layer_chunks(self.rock.as_ref())
    }

    /// A chunk's volume surface, relative to the chunk's corner on the ground plane: `positions`
    /// and `normals` (PackedVector3Array), `indices` (PackedInt32Array, three per triangle,
    /// clockwise seen from the empty side as Godot's front faces are) and `materials`
    /// (PackedByteArray, each vertex's material, empty for a stage without materials). Empty if the
    /// surface is not built.
    #[func]
    fn volume_surface(&self, chunk: Vector3i) -> VarDictionary {
        layer_surface(self.rock.as_ref(), chunk)
    }

    /// The `RenderingServer` mesh a chunk's volume surface is drawn with; an invalid RID if it is
    /// not drawn.
    #[func]
    fn volume_mesh_of(&self, chunk: Vector3i) -> Rid {
        layer_mesh(self.rock.as_ref(), chunk)
    }

    /// The chunks of `fluid_stage` whose surface is built, those without triangles included.
    #[func]
    fn fluid_chunks(&self) -> Array<Vector3i> {
        layer_chunks(self.fluid.as_ref())
    }

    /// A chunk's fluid surface, as `volume_surface` gives the volume's.
    #[func]
    fn fluid_surface(&self, chunk: Vector3i) -> VarDictionary {
        layer_surface(self.fluid.as_ref(), chunk)
    }

    /// The `RenderingServer` mesh a chunk's fluid surface is drawn with; an invalid RID if it is
    /// not drawn.
    #[func]
    fn fluid_mesh_of(&self, chunk: Vector3i) -> Rid {
        layer_mesh(self.fluid.as_ref(), chunk)
    }

    /// A scene of plain nodes holding what the node draws over the chunks from `from` to `to`,
    /// both included, for a game to save and open without the extension. Under a node per chunk:
    /// its ground as a `MeshInstance3D` and a `StaticBody3D` holding its `HeightMapShape3D`; its
    /// volume surface and a body holding its `ConcavePolygonShape3D`; its fluid's surface; and
    /// every bound scene its stages placed, a kind drawn as a MultiMesh as a
    /// `MultiMeshInstance3D`, any other as an instance of its scene. Each keeps its material.
    /// Grass and the far ground are left out. Null, with an error, if a chunk's ground or surfaces
    /// are not built yet, or a scene is still loading.
    #[func]
    fn bake(&self, from: Vector3i, to: Vector3i) -> Option<Gd<PackedScene>> {
        match self.baked(from_vector(from), from_vector(to)) {
            Ok(scene) => Some(scene),
            Err(error) => {
                godot_error!("wave forge: cannot bake: {error}");
                None
            }
        }
    }

    /// Turns what a designer changed in a scene [`Self::bake`] gave, `baked` as instanced, into
    /// edits of the world: a point placed as a node that was moved or turned is moved there, and
    /// one that was deleted is removed, as `remove_point` removes one. Pieces, the ground, surfaces
    /// and MultiMeshes are the generator's, and changes to them are not carried. The world is
    /// generated again with the edits, and a bake after it holds them; `bake_keeping` carries over
    /// the nodes the designer added as well. Returns whether the edits were taken; if not, that is
    /// reported as an error.
    #[func]
    fn keep_bake_edits(&mut self, baked: Gd<Node3D>) -> bool {
        let cell = self.cell_size;
        let mut edits = self.edits.clone();
        for holder in baked.get_children().iter_shared() {
            if !holder.has_meta(BAKED_CHUNK) {
                continue;
            }
            // The points still there, by the stage and chunk their id names and their id.
            let mut present: HashMap<(String, Vector3i, i64), Gd<Node3D>> = HashMap::new();
            for child in holder.get_children().iter_shared() {
                if let (true, Ok(node)) = (
                    child.has_meta(BAKED_POINT),
                    child.clone().try_cast::<Node3D>(),
                ) {
                    let mark: VarDictionary = child.get_meta(BAKED_POINT).to();
                    present.insert(point_key(&mark), node);
                }
            }
            let listed: VarArray = holder.get_meta(BAKED_POINTS).to();
            for mark in listed.iter_shared() {
                let mark: VarDictionary = mark.to();
                let (_, chunk, id) = point_key(&mark);
                let point = PointId {
                    chunk: (chunk.x, chunk.y),
                    local: u64::try_from(id).expect("an id `bake` gave"),
                };
                let at: Vector2 = mark.at("at").to();
                let placed: Transform3D = mark.at("transform").to();
                match present.get(&point_key(&mark)) {
                    None => edits.push(Edit::Remove {
                        point,
                        at: [at.x, at.y],
                    }),
                    Some(node) if !node.get_transform().approx_eq(&placed) => {
                        let now = node.get_transform();
                        let x = now.basis.col_a();
                        edits.push(Edit::Move {
                            point,
                            from: [at.x, at.y],
                            to: [
                                now.origin.x / cell.x,
                                now.origin.z / cell.z,
                                now.origin.y / cell.y,
                            ],
                            // A point's basis turns it about Godot's +Y, taking +X toward -Z.
                            turn: ((-x.z).atan2(x.x) / std::f32::consts::TAU).rem_euclid(1.0),
                        });
                    }
                    Some(_) => {}
                }
            }
        }
        self.set_edits(edits)
    }

    /// A bake of the chunks from `from` to `to`, as [`Self::bake`] gives, that keeps the nodes a
    /// designer added under the chunks of `old`, an earlier bake as instanced: every node there
    /// that `bake` did not make is copied under the same chunk. With `keep_bake_edits` first, a
    /// linked bake is regenerated with the designer's edits kept. Null, with an error, as `bake`.
    #[func]
    fn bake_keeping(
        &self,
        from: Vector3i,
        to: Vector3i,
        old: Gd<Node3D>,
    ) -> Option<Gd<PackedScene>> {
        let scene = self.bake(from, to)?;
        let root = scene.instantiate_as::<Node3D>();
        for holder in old.get_children().iter_shared() {
            if !holder.has_meta(BAKED_CHUNK) {
                continue;
            }
            let Some(mut target) =
                root.get_node_or_null(&NodePath::from(holder.get_name().to_string().as_str()))
            else {
                continue;
            };
            for child in holder.get_children().iter_shared() {
                if child.has_meta(BAKED_PART) || child.has_meta(BAKED_POINT) {
                    continue;
                }
                target.add_child(&child.duplicate_node());
            }
        }
        own(&root.clone().upcast(), &root.clone().upcast());
        let mut kept = PackedScene::new_gd();
        let packed = kept.pack(&root);
        root.free();
        if packed != Error::OK {
            godot_error!("wave forge: cannot bake: packing the scene failed: {packed:?}");
            return None;
        }
        Some(kept)
    }

    /// The chunks whose candidates of `candidates_stage` are drawn.
    #[func]
    fn candidate_chunks(&self) -> Array<Vector3i> {
        self.candidates
            .keys()
            .map(|&chunk| to_vector(chunk))
            .collect()
    }

    /// What the drawn candidates of `candidates_stage` came to, over every chunk drawn: each
    /// verdict's `name` (`"kept"`, or the modifier that rejected it, as `"chance"`, `"density"`,
    /// `"height"`, `"slope"`, `"condition 0"`, `"water"`, `"sites"`, `"blocked"` or `"spacing"`), the `colour`
    /// its candidates are drawn in, and their `count`.
    #[func]
    fn candidate_legend(&self) -> Array<VarDictionary> {
        let mut totals: BTreeMap<String, i64> = BTreeMap::new();
        for (_, _, counts) in self.candidates.values() {
            for (name, count) in counts {
                *totals.entry(name.clone()).or_default() += count;
            }
        }
        totals
            .into_iter()
            .map(|(name, count)| {
                let mut out = VarDictionary::new();
                out.set(
                    &"colour".to_variant(),
                    &verdict_colour_of(&name).to_variant(),
                );
                out.set(&"name".to_variant(), &name.to_variant());
                out.set(&"count".to_variant(), &count.to_variant());
                out
            })
            .collect()
    }

    /// The drawn candidate of `candidates_stage` nearest `position`, in Godot's world space, no
    /// farther than `radius` along the ground, for a viewer to say why it went as it did: its
    /// `verdict` and `colour` as [`WaveForgeStages::candidate_legend`] names them, its `position` on
    /// the ground, and what the stage's modifiers read there
    /// ([packs.md](packs.md#scatter)): the ground's `height` in cells, its `slope`, the
    /// `water_depth` and the `density` for a stage with those modifiers, and `conditions`, each condition of `when`
    /// in order with the `value` it tests and whether it `holds`. Empty when none lies that near.
    #[func]
    fn candidate_near(&self, position: Vector3, radius: f32) -> VarDictionary {
        let stage = self.candidates_stage.to_string();
        let mut out = VarDictionary::new();
        let Some(worker) = &self.worker else {
            return out;
        };
        let cell = self.cell_size;
        let mut nearest: Option<(f32, &Judgement)> = None;
        for chunk in self.candidates.keys() {
            for judged in worker.scatter_report(&stage, *chunk).unwrap_or_default() {
                let distance =
                    (judged.at[0] * cell.x - position.x).hypot(judged.at[1] * cell.z - position.z);
                if distance <= radius && nearest.is_none_or(|(best, _)| distance < best) {
                    nearest = Some((distance, judged));
                }
            }
        }
        let Some((_, judged)) = nearest else {
            return out;
        };
        let readings = &judged.readings;
        out.set(
            &"verdict".to_variant(),
            &verdict_name(judged.verdict).to_variant(),
        );
        out.set(
            &"colour".to_variant(),
            &verdict_colour(judged.verdict).to_variant(),
        );
        out.set(
            &"position".to_variant(),
            &Vector3::new(
                judged.at[0] * cell.x,
                (readings.height + 0.5) * cell.y,
                judged.at[1] * cell.z,
            )
            .to_variant(),
        );
        out.set(&"height".to_variant(), &readings.height.to_variant());
        if let Some(slope) = readings.slope {
            out.set(&"slope".to_variant(), &slope.to_variant());
        }
        if let Some(depth) = readings.water_depth {
            out.set(&"water_depth".to_variant(), &depth.to_variant());
        }
        if let Some(density) = readings.density {
            out.set(&"density".to_variant(), &density.to_variant());
        }
        let conditions: Array<VarDictionary> = readings
            .conditions
            .iter()
            .map(|&(value, holds)| {
                let mut condition = VarDictionary::new();
                condition.set(&"value".to_variant(), &value.to_variant());
                condition.set(&"holds".to_variant(), &holds.to_variant());
                condition
            })
            .collect();
        out.set(&"conditions".to_variant(), &conditions.to_variant());
        out
    }

    /// The drawn candidate of `candidates_stage` under a ray from `from` along `along`, both in
    /// Godot's world space, as [`WaveForgeStages::candidate_near`] gives it within a cell of where
    /// the ray first meets the ground the candidates stand on, the field the Scatter stage reads
    /// as its height: what the editor dock shows under the mouse. Empty when the ray meets that
    /// ground nowhere generated within 2 000 units, or no candidate lies near where it does.
    #[func]
    fn candidate_under(&self, from: Vector3, along: Vector3) -> VarDictionary {
        let (Some(worker), Some(pack)) = (&self.worker, &self.pack) else {
            return VarDictionary::new();
        };
        let Some(StageKind::Scatter { height, .. }) = pack.kind(&self.candidates_stage.to_string())
        else {
            return VarDictionary::new();
        };
        let columns = [
            self.chunk_cells.x.max(1) as u32,
            self.chunk_cells.y.max(1) as u32,
        ];
        let cell = self.cell_size;
        let along = along.normalized();
        let step = 0.5 * cell.x.min(cell.z);
        // `start` refuses such a cell, but the setting can change after it.
        if step.is_nan() || step <= 0.0 {
            return VarDictionary::new();
        }
        let mut travelled = 0.0;
        while travelled < 2000.0 {
            let at = from + along * travelled;
            let ground = ground_height(
                [at.x, at.z],
                columns,
                |chunk| worker.field(height, chunk),
                cell.to_array(),
            );
            if ground.is_some_and(|ground| at.y <= ground) {
                return self.candidate_near(at, cell.x);
            }
            travelled += step;
        }
        VarDictionary::new()
    }

    /// Generates the whole world of the pack's bound ahead of time, on threads of its own, as many
    /// as the machine has cores: the node's `targets` over every chunk, each chunk's products kept under `directory` the moment
    /// it is done, which `play_directory` then plays ([packs.md](packs.md#a-whole-world-ahead-of-time)).
    /// Progress arrives as `world_run_progress`, the end as `world_run_finished`;
    /// `cancel_world_run` stops it, and running it again resumes from what `directory` holds. The
    /// node has to have started, since the run generates as the node does. Returns whether it
    /// started; not if the node has not, or a run is under way.
    #[func]
    fn run_world(&mut self, directory: GString) -> bool {
        let Some(build) = self.builder.clone() else {
            godot_error!("wave forge: run_world before start");
            return false;
        };
        if self.world_run.is_some() {
            godot_error!("wave forge: a world run is under way");
            return false;
        }
        let directory = crate::paths::directory_path(&directory);
        let targets: Vec<String> = self
            .targets
            .as_slice()
            .iter()
            .map(ToString::to_string)
            .collect();
        // The world as the node has it now: the tables given, the edits made and the parameters
        // set since it started, which the builder, made at the start, does not hold.
        let facts = self.facts.clone().expect("set when the node started");
        let edits = self.edits.clone();
        let params = self
            .sampler
            .as_ref()
            .expect("set when the node started")
            .params()
            .clone();
        let (sent, progress) = std::sync::mpsc::channel();
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        let thread = std::thread::Builder::new()
            .name("wave forge world run".to_owned())
            .spawn(move || {
                let run = build().and_then(|runtime| {
                    // Ahead of time, before play, the run can take every core.
                    let threads = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
                    let mut runtime = runtime.with_threads(threads);
                    runtime
                        .set_facts(facts)
                        .and_then(|_| runtime.set_params(&params))
                        .and_then(|_| runtime.set_edits(&edits))
                        .map_err(|error| error.to_string())?;
                    let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
                    let mut store = DirectoryStore::new(directory);
                    runtime
                        .run_world(&targets, &mut store, |state| {
                            let _ = sent.send(RunEvent::Progress(state));
                            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                                std::ops::ControlFlow::Break(())
                            } else {
                                std::ops::ControlFlow::Continue(())
                            }
                        })
                        .map_err(|error| error.to_string())
                });
                let _ = sent.send(RunEvent::Ended(run));
            })
            .expect("a thread");
        crate::ending::join_before_exit(thread);
        self.world_run = Some(WorldRunning { progress, cancel });
        true
    }

    /// Signals what the world run under way reported since the last frame, and forgets it once
    /// it has ended.
    fn update_world_run(&mut self) {
        let Some(run) = &self.world_run else {
            return;
        };
        let events = received(&run.progress);
        for event in events {
            match event {
                RunEvent::Progress(state) => {
                    self.signals().world_run_progress().emit(
                        state.done as i64,
                        state.total as i64,
                        &stage_costs(&state.stages),
                    );
                }
                RunEvent::Ended(result) => {
                    self.world_run = None;
                    let state = result.unwrap_or_else(|reason| {
                        godot_error!("wave forge: the world run failed: {reason}");
                        RunProgress {
                            done: 0,
                            total: 0,
                            skipped: 0,
                            held: 0,
                            stages: Vec::new(),
                        }
                    });
                    self.signals()
                        .world_run_finished()
                        .emit(state.done as i64, state.total as i64);
                }
            }
        }
    }

    /// Whether a world run is under way, from `run_world` until `world_run_finished`.
    #[func]
    fn is_world_running(&self) -> bool {
        self.world_run.is_some()
    }

    /// Stops the world run under way after the chunk it is on; `run_world` again resumes it.
    #[func]
    fn cancel_world_run(&mut self) {
        if let Some(run) = &self.world_run {
            run.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The chunks that have a static body: their ground, their volume's surface, and their towns'
    /// modules.
    #[func]
    fn collider_chunks(&self) -> Array<Vector3i> {
        self.bodies.keys().map(|&chunk| to_vector(chunk)).collect()
    }

    /// A Sites, TableSites or Locations stage's sites that overlap a chunk: what names each one,
    /// its `region` (Vector2i), the `row` (PackedInt64Array) of its table it stands for, or its
    /// `region` and `index` in a location table along with its `kind`, and then its name as a
    /// translation key `name_key` (`wf-place-<kind>`) with the arguments `name_args` a translation
    /// may use (`region_x`, `region_y`, `index`), for `tr(name_key, "wave_forge")` and `format`;
    /// the chunks it covers from `min` up to but not including `max` (Vector2i, along the
    /// lattice's x and y); and its levelled `height` in cells. Empty if there are none or the
    /// chunk has not arrived.
    #[func]
    fn sites(&self, stage: GString, chunk: Vector3i) -> Array<VarDictionary> {
        let Some(sites) = self
            .worker
            .as_ref()
            .and_then(|worker| worker.sites(&stage.to_string(), from_vector(chunk)))
        else {
            return Array::new();
        };
        sites.iter().map(site_dictionary).collect()
    }

    /// The site of a Sites stage nearest a position in Godot's world space, on the ground plane,
    /// found on Godot's thread without generating chunks ([packs.md](packs.md#sites)), as `sites`
    /// gives a site; its regions up to `within` regions from the position's are searched. Empty if
    /// none of them holds a site, or, with an error reported, for a stage that is no Sites stage.
    #[func]
    fn locate(&self, stage: GString, position: Vector3, within: i32) -> VarDictionary {
        let Some(sampler) = &self.sampler else {
            godot_error!("wave forge: locate before start");
            return VarDictionary::new();
        };
        let at = [position.x / self.cell_size.x, position.z / self.cell_size.z];
        match sampler.locate(&stage.to_string(), at, within.max(0) as u32) {
            Ok(site) => site
                .as_ref()
                .map_or_else(VarDictionary::new, site_dictionary),
            Err(error) => {
                godot_error!("wave forge: {error}");
                VarDictionary::new()
            }
        }
    }

    /// An Assemble stage's pieces overlapping a chunk, one dictionary each: its `piece` name, what
    /// names its site (as `sites` gives it), its `id` among the chunk's instances, its `transform`
    /// in Godot's world space (at the centre of its footprint on its floor, turned about +Y, where
    /// a scene of the piece authored at turn 0 with its footprint centred on its origin goes), and
    /// the cells it covers from `min` up to but not including `max`.
    #[func]
    fn stamps(&self, stage: GString, chunk: Vector3i) -> Array<VarDictionary> {
        let Some(stamps) = self
            .worker
            .as_ref()
            .and_then(|worker| worker.stamps(&stage.to_string(), from_vector(chunk)))
        else {
            return Array::new();
        };
        let cell = self.cell_size;
        stamps
            .iter()
            .map(|stamp| {
                let [row_x, row_y, row_z] = stamp.y_up_basis().map(Vector3::from_array);
                let [x, y, floor] = stamp.position;
                let transform = Transform3D::new(
                    Basis::from_rows(row_x, row_y, row_z),
                    Vector3::new(x * cell.x, floor * cell.y, y * cell.z),
                );
                let columns = |at: [i64; 2]| {
                    Vector2i::new(
                        i32::try_from(at[0]).expect("a cell in Godot's range"),
                        i32::try_from(at[1]).expect("a cell in Godot's range"),
                    )
                };
                let mut out = VarDictionary::new();
                out.set(
                    &"piece".to_variant(),
                    &GString::from(&*stamp.piece).to_variant(),
                );
                name_site(&mut out, &stamp.site);
                out.set(&"id".to_variant(), &local_id(stamp.id.local).to_variant());
                out.set(&"transform".to_variant(), &transform.to_variant());
                out.set(&"min".to_variant(), &columns(stamp.min).to_variant());
                out.set(&"max".to_variant(), &columns(stamp.max).to_variant());
                out
            })
            .collect()
    }

    /// A Scatter stage's points in a chunk, one dictionary per kind: its `kind`, its `transforms`
    /// as a MultiMesh buffer of twelve floats per point in Godot's world space (turned about +Y,
    /// unscaled, standing on the field), and each point's `ids` within the chunk, `variants` and
    /// `looks` (`Point::look`, the random and the appearance packed in 255ths).
    #[func]
    fn point_sets(&self, stage: GString, chunk: Vector3i) -> Array<VarDictionary> {
        let Some(points) = self
            .worker
            .as_ref()
            .and_then(|worker| worker.points(&stage.to_string(), from_vector(chunk)))
        else {
            return Array::new();
        };
        let cell = self.cell_size;
        let mut kinds: BTreeMap<&str, PointSet> = BTreeMap::new();
        for point in points {
            let PointSet {
                transforms,
                ids,
                variants,
                looks,
            } = kinds.entry(&point.kind).or_default();
            let [row_x, row_y, row_z] = point.y_up_basis();
            let [x, y, height] = point.position;
            transforms.extend(row_x);
            transforms.push(x * cell.x);
            transforms.extend(row_y);
            transforms.push(height * cell.y);
            transforms.extend(row_z);
            transforms.push(y * cell.z);
            ids.push(local_id(point.id.local));
            variants.push(point.variant);
            looks.push(i32::try_from(point.look()).expect("a look below 2^24"));
        }
        kinds
            .into_iter()
            .map(|(kind, set)| {
                let PointSet {
                    transforms,
                    ids,
                    variants,
                    looks,
                } = set;
                let mut out = VarDictionary::new();
                out.set(&"kind".to_variant(), &GString::from(kind).to_variant());
                out.set(
                    &"transforms".to_variant(),
                    &PackedFloat32Array::from(transforms.as_slice()).to_variant(),
                );
                out.set(
                    &"ids".to_variant(),
                    &PackedInt64Array::from(ids.as_slice()).to_variant(),
                );
                out.set(
                    &"variants".to_variant(),
                    &PackedByteArray::from(variants.as_slice()).to_variant(),
                );
                out.set(
                    &"looks".to_variant(),
                    &PackedInt32Array::from(looks.as_slice()).to_variant(),
                );
                out
            })
            .collect()
    }

    /// The stage names of the loaded pack.
    #[func]
    fn stage_names(&self) -> PackedStringArray {
        self.pack
            .as_ref()
            .map_or_else(PackedStringArray::new, |pack| {
                pack.stage_names().map(GString::from).collect()
            })
    }

    /// The loaded pack's water: its `level`, the sea's height in cells of height, below which a
    /// game draws water. Empty if the pack declares none.
    #[func]
    fn water(&self) -> VarDictionary {
        let mut out = VarDictionary::new();
        if let Some(water) = self.pack.as_ref().and_then(|pack| pack.water()) {
            out.set("level", water.level);
        }
        out
    }

    /// The milliseconds of Godot's thread the node's last frame took, cheap enough for a script to
    /// read every frame, which building all of `stats()` is not.
    #[func]
    fn last_frame_ms(&self) -> f64 {
        self.last_frame.ms
    }

    /// What the node's last frame spent its time on: `ms` in all, and of it `signals_ms` emitting
    /// `events` signals, `grounds_ms` building `grounds` near grounds and volume surfaces,
    /// `far_grounds_ms`, `bodies_ms` building `bodies`, `navigation_ms`, `placements_ms` placing
    /// `placed` nodes, `dressing_ms` on occluders, grass, sound and decals, and `rest_ms` taking in
    /// what the stages' thread sent. A game that logs it for its slow frames sees what they were.
    #[func]
    fn last_frame_cost(&self) -> VarDictionary {
        let mut out = VarDictionary::new();
        for (part, value) in self.last_frame.parts() {
            out.set(&part.to_variant(), &value);
        }
        out
    }

    /// What the node has cost Godot's thread: `process_ms_median`, `_p99` and `_max` over recent
    /// frames, once there are some; and what its slowest frame since the start spent the time on:
    /// `slowest_frame_ms` in all, `slowest_frame_events` signals emitted in
    /// `slowest_frame_signals_ms` (the handlers connected to them included),
    /// `slowest_frame_grounds` chunks given ground in `slowest_frame_grounds_ms`, and
    /// `slowest_frame_bodies` chunks given a body in `slowest_frame_bodies_ms`, and
    /// `slowest_frame_navigation_ms` keeping navigation regions; and `slowest_navigation_ms`, the
    /// most any frame has spent keeping them. And `stages`: what
    /// each stage has cost on the stages' thread, by name, as `products`, `ms` in all and
    /// `slowest_ms` for one product. And `pending_signals`, `pending_grounds` and
    /// `pending_colliders`: the signals, grounds and bodies waiting for a later frame. And
    /// `navigation_baked`, how many navigation bakes have gone into their regions. And
    /// `sea_drawn`, whether the sea's plane is drawn, and `sea_hole`, the hole it leaves over the
    /// chunks that draw their own water, along x and z, zero for none.
    #[func]
    fn stats(&self) -> VarDictionary {
        let mut out = VarDictionary::new();
        out.set(&"sea_drawn".to_variant(), &self.sea.is_some().to_variant());
        let hole = self.sea.as_ref().map_or([0.0, 0.0], |sea| sea.hole);
        out.set(
            &"sea_hole".to_variant(),
            &Vector2::new(hole[0], hole[1]).to_variant(),
        );
        let stages = stage_costs(self.worker.iter().flat_map(|worker| worker.timings()));
        out.set(&"stages".to_variant(), &stages.to_variant());
        out.set(
            &"pending_signals".to_variant(),
            &(self.pending.len() as i64).to_variant(),
        );
        out.set(
            &"pending_grounds".to_variant(),
            &(self.ground_due.len() as i64).to_variant(),
        );
        let pending = [&self.rock, &self.fluid]
            .into_iter()
            .flatten()
            .map(VolumeLayer::pending)
            .sum::<usize>();
        out.set(
            &"pending_volumes".to_variant(),
            &(pending as i64).to_variant(),
        );
        out.set(
            &"last_frame_ms".to_variant(),
            &self.last_frame.ms.to_variant(),
        );
        out.set(
            &"volume_surfaces".to_variant(),
            &(self.volume_revisions as i64).to_variant(),
        );
        out.set(
            &"volume_surfaces_ms".to_variant(),
            &self.volume_ms.to_variant(),
        );
        out.set(
            &"pending_far_grounds".to_variant(),
            &(self
                .far_levels
                .iter()
                .map(|level| level.due.len() + level.redraw.len())
                .sum::<usize>() as i64)
                .to_variant(),
        );
        out.set(
            &"pending_colliders".to_variant(),
            &(self.bodies_pending as i64).to_variant(),
        );
        out.set(
            &"navigation_baked".to_variant(),
            &self.navigation.baked.to_variant(),
        );
        out.set(
            &"pending_placements".to_variant(),
            &(self.placements.pending() as i64).to_variant(),
        );
        let (nodes, instances) = self.placements.counts();
        out.set(&"placed_nodes".to_variant(), &(nodes as i64).to_variant());
        out.set(
            &"placed_instances".to_variant(),
            &(instances as i64).to_variant(),
        );
        out.set(
            &"placed_draws".to_variant(),
            &(self.placements.draws() as i64).to_variant(),
        );
        out.set(
            &"pooled_nodes".to_variant(),
            &(self.placements.pooled() as i64).to_variant(),
        );
        for (part, value) in self.slowest_frame.parts() {
            out.set(&format!("slowest_frame_{part}").to_variant(), &value);
        }
        out.set(
            &"slowest_navigation_ms".to_variant(),
            &self.slowest_navigation_ms.to_variant(),
        );
        if let Some([median, p99, max]) = self.process_ms.summary() {
            out.set(&"process_ms_median".to_variant(), &median.to_variant());
            out.set(&"process_ms_p99".to_variant(), &p99.to_variant());
            out.set(&"process_ms_max".to_variant(), &max.to_variant());
        }
        out
    }
}

impl WaveForgeStages {
    /// Adds `edit` to the player's edits and hands them on.
    fn edit(&mut self, edit: Edit) -> bool {
        let mut next = self.edits.clone();
        next.push(edit);
        self.set_edits(next)
    }

    /// Hands `edits` to the sampler and the stages' thread, if the pack takes them.
    fn set_edits(&mut self, edits: Edits) -> bool {
        let (Some(sampler), Some(worker)) = (&mut self.sampler, &self.worker) else {
            godot_error!("wave forge: an edit before start");
            return false;
        };
        if let Err(error) = sampler.set_edits(&edits) {
            godot_error!("wave forge: {error}");
            return false;
        }
        worker.set_edits(edits.clone());
        self.edits = edits;
        true
    }

    /// How many threads the stages are generated on, as `generation_threads` says.
    fn threads(&self) -> NonZeroUsize {
        let given = usize::try_from(self.generation_threads)
            .ok()
            .and_then(NonZeroUsize::new);
        given.unwrap_or_else(|| {
            if Engine::singleton().is_editor_hint() {
                std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
            } else {
                NonZeroUsize::MIN
            }
        })
    }

    fn chunk_shape(&self) -> ChunkShape {
        let cells = self.chunk_cells;
        ChunkShape {
            x: cells.x.max(1) as u32,
            y: cells.y.max(1) as u32,
            z: cells.z.max(1) as u32,
        }
    }

    /// A town chunk's placements of the modules `wanted` names, unscaled, and how far to raise
    /// them: the site's height in Godot's units. `None` for a stage that is not a Solve stage, or
    /// a chunk outside every site or not yet arrived.
    fn town_sets(
        &self,
        stage: &str,
        chunk: ChunkCoord,
        wanted: impl Fn(&str) -> bool,
    ) -> Option<(Vec<InstanceSet>, f32)> {
        town_sets(
            self.worker.as_ref()?,
            &self.rules,
            self.chunk_shape(),
            self.cell_size,
            stage,
            chunk,
            wanted,
        )
    }

    /// A position in Godot's world space in cells, along the lattice's x and y and up.
    fn cells_at(&self, position: Vector3) -> [f32; 3] {
        [
            position.x / self.cell_size.x,
            position.z / self.cell_size.z,
            position.y / self.cell_size.y,
        ]
    }

    /// Where a chunk's corner sits on Godot's ground plane.
    fn chunk_corner(&self, chunk: ChunkCoord) -> Vector3 {
        let shape = self.chunk_shape();
        Vector3::new(
            chunk.x as f32 * shape.x as f32 * self.cell_size.x,
            0.0,
            chunk.y as f32 * shape.y as f32 * self.cell_size.z,
        )
    }

    /// Keeps the terrain's sounds playing on every chunk with ground within `audio_radius` of the
    /// followed chunk, a few a frame, nearest first, once what they read has arrived; drops them
    /// from the chunks out of range or without ground.
    fn update_audio(&mut self, changed: &[ChunkCoord]) {
        let (Some(worker), Some(pack), Some(focus)) = (&self.worker, &self.pack, self.followed)
        else {
            return;
        };
        let grounded: HashSet<ChunkCoord> = self.grounds.keys().copied().collect();
        let built: HashSet<ChunkCoord> = self.audio.chunks().collect();
        let plan = radius::plan(
            self.audio_radius,
            focus,
            &grounded,
            &built,
            &mut self.audio_due,
            changed,
            BODIES_PER_FRAME,
        );
        let size = [
            self.chunk_cells.x.max(1) as u32,
            self.chunk_cells.y.max(1) as u32,
        ];
        let cell = self.cell_size.to_array();
        let mut ready = Vec::new();
        for chunk in plan.build {
            let emitters = chunk_ambience(
                pack.ambience(),
                chunk,
                size,
                |stage, at| worker.curves(stage, at),
                |stage, at| worker.field(stage, at),
                cell,
            );
            match emitters {
                Some(emitters) => ready.push(RegionTags {
                    chunk,
                    interiors: Vec::new(),
                    emitters,
                }),
                None => {
                    self.audio_due.insert(chunk);
                }
            }
        }
        for chunk in plan.gone {
            self.audio.drop_chunk(chunk);
        }
        let sounds = self.sounds.clone();
        let buses = InteriorBuses {
            reverb: StringName::default(),
            audio: StringName::default(),
        };
        let emitters = EmitterPlayers {
            bus: self.emitter_bus.clone(),
            max_distance: self.emitter_max_distance,
            unit_size: self.emitter_unit_size,
        };
        let mut owner = self.base().clone().upcast::<Node>();
        for tags in ready {
            self.audio
                .build(&mut owner, &tags, &sounds, &buses, &emitters);
        }
    }

    /// Keeps the decals of `curve_decals` on every chunk with ground within `decal_radius` of the
    /// followed chunk, a few a frame, nearest first, once its curves and its ground have arrived;
    /// drops them from the chunks out of range or without ground.
    fn update_decals(&mut self, changed: &[ChunkCoord]) {
        let (Some(worker), Some(focus)) = (&self.worker, self.followed) else {
            return;
        };
        if self.curve_decals.is_empty() {
            return;
        }
        let grounded: HashSet<ChunkCoord> = self.grounds.keys().copied().collect();
        let built: HashSet<ChunkCoord> = self.decals.chunks().collect();
        let plan = radius::plan(
            self.decal_radius,
            focus,
            &grounded,
            &built,
            &mut self.decals_due,
            changed,
            BODIES_PER_FRAME,
        );
        let size = [
            self.chunk_cells.x.max(1) as u32,
            self.chunk_cells.y.max(1) as u32,
        ];
        let cell = self.cell_size.to_array();
        let ground = self.ground_stage.to_string();
        let mut ready = Vec::new();
        'chunks: for chunk in plan.build {
            let mut pieces = Vec::new();
            for (stage, scene) in self.curve_decals.iter_shared() {
                let Some(scene) = scene else {
                    continue;
                };
                let found = worker
                    .curves(&stage.to_string(), chunk)
                    .zip(worker.field(&ground, chunk))
                    .and_then(|(curves, field)| {
                        let (low_x, low_y) = (
                            i64::from(chunk.x) * i64::from(size[0]),
                            i64::from(chunk.y) * i64::from(size[1]),
                        );
                        curve_decals(
                            curves,
                            chunk,
                            size,
                            |x, y| Some(field.get((x - low_x) as u32, (y - low_y) as u32)),
                            cell,
                        )
                    });
                let Some(found) = found else {
                    self.decals_due.insert(chunk);
                    continue 'chunks;
                };
                pieces.push((stage, scene, found));
            }
            ready.push((chunk, pieces));
        }
        for chunk in plan.gone {
            self.decals.drop_chunk(chunk);
        }
        let mut owner = self.base().clone().upcast::<Node>();
        for (chunk, pieces) in ready {
            self.decals.build(&mut owner, chunk, &pieces);
        }
    }

    /// Builds the ground of up to [`GROUNDS_PER_FRAME`] chunks a newly arrived field may have
    /// completed, within [`GROUNDS_BUDGET_MS`] after the first, nearest the followed position
    /// first, and frees the ground of chunks whose own field was dropped.
    ///
    /// Returns how many chunks got ground.
    fn update_ground(&mut self, arrived: &[ChunkCoord], gone: &[ChunkCoord]) -> usize {
        let mut rendering = RenderingServer::singleton();
        // A chunk's ground reads the fields and materials of the chunks around it, so it goes with
        // any of them, its grass with it, and is built again when they have all arrived again.
        for reader in gone.iter().copied().flat_map(ground_readers) {
            self.free_ground(reader);
        }
        self.end_near_ground();
        let Some(worker) = &self.worker else {
            return 0;
        };
        let Some(scenario) = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_scenario())
        else {
            return 0;
        };
        let stage = self.ground_stage.to_string();
        let material_stage = self.ground_material_stage.to_string();
        let cavity_stage = self.ground_cavity_stage.to_string();
        let wetness_stage = self.ground_wetness_stage.to_string();
        let cover_stage = self.ground_cover_stage.to_string();
        let water_stage = self.water_stage.to_string();
        // The sea counts as water in the chunks' water, so the chunks the sea's plane leaves to
        // their own water draw the sea there whatever the water's stage holds.
        let sea = self
            .pack
            .as_ref()
            .and_then(|pack| pack.water())
            .map(|water| water.level);
        let cell = self.cell_size.to_array();
        // Drops first: a raise drops a chunk and generates it again in one frame, and it is due.
        for chunk in gone {
            self.ground_due.remove(chunk);
        }
        self.ground_due
            .extend(arrived.iter().copied().flat_map(ground_readers));
        let focus = self.followed.unwrap_or(ChunkCoord::new(0, 0, 0));
        let mut due: Vec<ChunkCoord> = self.ground_due.iter().copied().collect();
        due.sort_by_key(|chunk| {
            (
                (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs()),
                *chunk,
            )
        });
        let building = std::time::Instant::now();
        let mut built = Vec::new();
        let view = self.view_radius.max(0);
        for chunk in due {
            // A mesh built past the budget would be thrown away and built again on a later frame.
            if built.len() == GROUNDS_PER_FRAME
                || (!built.is_empty() && elapsed_ms(building) >= GROUNDS_MESHING_MS)
            {
                break;
            }
            // Looked at now: built, already built, or waiting for a field around it, whose arrival
            // makes it due again. The ground's inputs reach a chunk past the view, where no ground
            // is drawn; the view reaching it makes it due again.
            self.ground_due.remove(&chunk);
            if (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs()) > view {
                continue;
            }
            if self.grounds.contains_key(&chunk) {
                continue;
            }
            // The ground's mesh is the costly part, so it is built last, once every other input
            // has arrived, rather than built and thrown away while one is missing.
            let mesh = || ground(chunk, |at| worker.field(&stage, at), cell);
            // The chunk's lakes and rivers, or wait for the water's field.
            let water = if water_stage.is_empty() {
                None
            } else {
                let surface = water_surface(
                    chunk,
                    |at| worker.field(&water_stage, at),
                    |at| worker.field(&stage, at),
                    cell,
                    sea,
                );
                let Some(surface) = surface else {
                    continue;
                };
                Some(surface)
            };
            if self.palette.is_none() {
                let Some(mesh) = mesh() else {
                    continue;
                };
                built.push((chunk, mesh, None, water));
                continue;
            }
            let Some(ids) = ground_materials(chunk, |at| worker.categories(&material_stage, at))
            else {
                continue;
            };
            // A channel's values, none for a channel not set, or wait for its stage.
            let channel = |stage: &str| {
                if stage.is_empty() {
                    Some(None)
                } else {
                    ground_values(chunk, |at| worker.field(stage, at)).map(Some)
                }
            };
            let (Some(cavity), Some(wetness), Some(cover)) = (
                channel(&cavity_stage),
                channel(&wetness_stage),
                channel(&cover_stage),
            ) else {
                continue;
            };
            // The water's banks are wet too, or wait for the water around the chunk.
            let wetness = if water_stage.is_empty() {
                wetness
            } else {
                let Some(banks) = water_banks(
                    chunk,
                    |at| worker.field(&water_stage, at),
                    |at| worker.field(&stage, at),
                    sea,
                ) else {
                    continue;
                };
                Some(match wetness {
                    Some(wetness) => wetness.iter().zip(&banks).map(|(a, b)| a.max(*b)).collect(),
                    None => banks,
                })
            };
            let Some(mesh) = mesh() else {
                continue;
            };
            built.push((
                chunk,
                mesh,
                Some((ids, ground_channels([cavity, wetness, cover]))),
                water,
            ));
        }
        let mut count = 0;
        for (chunk, mesh, ids, water) in built {
            if count > 0 && elapsed_ms(building) >= GROUNDS_BUDGET_MS {
                self.ground_due.insert(chunk);
                continue;
            }
            count += 1;
            let rid = rendering.mesh_create();
            let mut arrays = ground_arrays(&mesh);
            let (finest, coarser) = ground_levels(&mesh);
            add_levelled_surface(rid, &mut arrays, finest, &coarser);
            match (ids, &self.palette) {
                (Some((ids, channels)), Some((palette, template))) => {
                    let fade = self.grass.as_ref().map(Grass::fade);
                    let material = chunk_material(
                        template,
                        palette,
                        &mesh,
                        &ids,
                        channels.as_deref(),
                        fade,
                        cell,
                    );
                    rendering.mesh_surface_set_material(rid, 0, material.get_rid());
                    self.chunk_materials.insert(chunk, material);
                }
                _ => {
                    if let Some(material) = &self.ground_material {
                        rendering.mesh_surface_set_material(rid, 0, material.get_rid());
                    }
                }
            }
            let instance = rendering.instance_create2(rid, scenario);
            rendering.instance_set_transform(
                instance,
                Transform3D::new(Basis::IDENTITY, self.chunk_corner(chunk)),
            );
            Gi::Static.apply(instance);
            let drop = self.drop_at(self.view_radius);
            rendering.instance_set_extra_visibility_margin(instance, drop);
            self.grounds.insert(chunk, (mesh, rid, instance));
            let material = self.water_material.as_ref().or(self.sea_material.as_ref());
            if let (Some(water), Some(material)) =
                (water.filter(|water| !water.indices.is_empty()), material)
            {
                let rid = rendering.mesh_create();
                let mut arrays = water_arrays(&water);
                arrays.set(
                    ArrayType::INDEX.ord() as usize,
                    &godot_triangles(&water.indices).to_variant(),
                );
                rendering.mesh_add_surface_from_arrays(rid, PrimitiveType::TRIANGLES, &arrays);
                rendering.mesh_surface_set_material(rid, 0, material.get_rid());
                let instance = rendering.instance_create2(rid, scenario);
                rendering.instance_set_transform(
                    instance,
                    Transform3D::new(Basis::IDENTITY, self.chunk_corner(chunk)),
                );
                if self.planet_radius > 0.0 {
                    crate::sea::curve_water(instance, self.curvature());
                    rendering.instance_set_extra_visibility_margin(instance, drop);
                }
                self.waters.insert(chunk, (water, rid, instance));
            }
            self.ground_builds += 1;
            self.ground_revisions.insert(chunk, self.ground_builds);
        }
        count
    }

    /// The scene [`Self::bake`] gives for the chunks from `from` to `to`, or why there is none.
    fn baked(&self, from: ChunkCoord, to: ChunkCoord) -> Result<Gd<PackedScene>, String> {
        let (Some(worker), Some(pack)) = (&self.worker, &self.pack) else {
            return Err("the node has not started".to_owned());
        };
        let mut root = Node3D::new_alloc();
        root.set_name("Baked");
        let result = self.bake_chunks(worker, pack, &mut root, from, to);
        let scene = result.and_then(|()| {
            own(&root.clone().upcast(), &root.clone().upcast());
            let mut scene = PackedScene::new_gd();
            match scene.pack(&root) {
                Error::OK => Ok(scene),
                error => Err(format!("packing the scene failed: {error:?}")),
            }
        });
        root.free();
        scene
    }

    /// Adds under `root` a node per chunk from `from` to `to` holding what [`Self::bake`] bakes.
    fn bake_chunks(
        &self,
        worker: &StageWorker,
        pack: &Pack,
        root: &mut Gd<Node3D>,
        from: ChunkCoord,
        to: ChunkCoord,
    ) -> Result<(), String> {
        let instance = |mesh: Gd<ArrayMesh>, name: &str, at: Vector3| {
            let mut instance = MeshInstance3D::new_alloc();
            instance.set_name(name);
            instance.set_mesh(&mesh);
            instance.set_position(at);
            instance
        };
        let body = |name: &str, shape: Gd<Shape3D>, at: Transform3D| {
            let mut body = StaticBody3D::new_alloc();
            body.set_name(name);
            let mut collision = CollisionShape3D::new_alloc();
            collision.set_shape(&shape);
            collision.set_transform(at);
            body.add_child(&collision);
            body
        };
        // The reference shaders the bake's materials carry, one copy of each for the whole bake.
        let mut shaders = HashMap::new();
        let bound = self.placements.kinds();
        let placing = Placing {
            worker,
            pack,
            rules: &self.rules,
            shape: self.chunk_shape(),
            cell: self.cell_size,
            bound: &bound,
        };
        for y in from.y..=to.y {
            for x in from.x..=to.x {
                let chunk = ChunkCoord::new(x, y, 0);
                let corner = self.chunk_corner(chunk);
                let mut holder = Node3D::new_alloc();
                holder.set_name(&format!("Chunk {x} {y}"));
                root.add_child(&holder);
                if !self.ground_stage.is_empty() {
                    let (ground, _, _) = self
                        .grounds
                        .get(&chunk)
                        .ok_or_else(|| format!("the ground of {chunk:?} is not built"))?;
                    let material = self
                        .chunk_materials
                        .get(&chunk)
                        .map(|material| material.clone().upcast::<Material>())
                        .or_else(|| self.ground_material.clone());
                    let (finest, coarser) = ground_levels(ground);
                    let mesh = levelled_mesh(
                        &mut ground_arrays(ground),
                        finest,
                        &coarser,
                        material
                            .map(|material| crate::shaders::self_contained(material, &mut shaders))
                            .as_ref(),
                    );
                    holder.add_child(&instance(mesh, "Ground", corner));
                    if let Some((width, depth, heights, at)) = self.ground_height_map(chunk) {
                        let mut map = HeightMapShape3D::new_gd();
                        map.set_map_width(width);
                        map.set_map_depth(depth);
                        map.set_map_data(&heights);
                        holder.add_child(&body("GroundBody", map.upcast(), at));
                    }
                }
                for (layer, fluid) in [(&self.rock, false), (&self.fluid, true)] {
                    let Some(layer) = layer else {
                        continue;
                    };
                    let surface = layer
                        .built
                        .get(&chunk)
                        .ok_or_else(|| format!("the surface of {chunk:?} is not built"))?;
                    if surface.mesh.indices.is_empty() {
                        continue;
                    }
                    let mesh = levelled_mesh(
                        &mut self.surface_arrays(&surface.mesh, fluid),
                        &surface.mesh.indices,
                        &[],
                        self.surface_material(&surface.mesh, fluid)
                            .map(|material| crate::shaders::self_contained(material, &mut shaders))
                            .as_ref(),
                    );
                    let name = if fluid { "Fluid" } else { "Surface" };
                    holder.add_child(&instance(mesh, name, corner));
                    if !fluid {
                        let mut faces = ConcavePolygonShape3D::new_gd();
                        faces.set_faces(&surface_triangles(&surface.mesh).flatten().collect());
                        let at = Transform3D::new(Basis::IDENTITY, corner);
                        holder.add_child(&body("SurfaceBody", faces.upcast(), at));
                    }
                }
                // Everything so far is the generator's; a point placed as a node is the stage's.
                for mut part in holder.get_children().iter_shared() {
                    part.set_meta(BAKED_PART, &true.to_variant());
                }
                let mut listed = VarArray::new();
                if !bound.is_empty() {
                    for stage in pack.stage_names() {
                        let Some(items) = placement_items(&placing, stage, chunk) else {
                            continue;
                        };
                        let points = worker.points(stage, chunk).unwrap_or_default();
                        for (mut node, item) in self.placements.baked(&items)? {
                            let point = item.and_then(|item| {
                                points
                                    .iter()
                                    .find(|point| local_id(point.id.local) == item.id)
                            });
                            match point {
                                Some(point) => {
                                    let mut mark = VarDictionary::new();
                                    mark.set(&"stage".to_variant(), &stage.to_variant());
                                    mark.set(
                                        &"chunk".to_variant(),
                                        &to_vector(point.id.chunk).to_variant(),
                                    );
                                    mark.set(
                                        &"id".to_variant(),
                                        &local_id(point.id.local).to_variant(),
                                    );
                                    mark.set(
                                        &"at".to_variant(),
                                        &Vector2::new(point.position[0], point.position[1])
                                            .to_variant(),
                                    );
                                    mark.set(
                                        &"transform".to_variant(),
                                        &node.get_transform().to_variant(),
                                    );
                                    node.set_meta(BAKED_POINT, &mark.to_variant());
                                    listed.push(&mark.to_variant());
                                }
                                None => node.set_meta(BAKED_PART, &true.to_variant()),
                            }
                            holder.add_child(&node);
                        }
                    }
                }
                holder.set_meta(BAKED_CHUNK, &to_vector(chunk).to_variant());
                holder.set_meta(BAKED_POINTS, &listed.to_variant());
            }
        }
        Ok(())
    }

    /// Asks the stages' thread for the report of every chunk of `candidates_stage` that arrived,
    /// draws each report that arrived, and frees those of chunks dropped.
    fn update_candidates(&mut self, events: &[StageEvent]) {
        let stage = self.candidates_stage.to_string();
        if stage.is_empty() {
            return;
        }
        let (Some(worker), Some(pack)) = (&self.worker, &self.pack) else {
            return;
        };
        let Some(StageKind::Scatter { height, .. }) = pack.kind(&stage) else {
            return;
        };
        let Some(scenario) = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_scenario())
        else {
            return;
        };
        let mut rendering = RenderingServer::singleton();
        for event in events {
            match event {
                StageEvent::Generated {
                    stage: arrived,
                    chunk,
                } if *arrived == stage => {
                    worker.request_scatter_report(&stage, *chunk);
                }
                StageEvent::Dropped { stage: gone, chunk } if *gone == stage => {
                    if let Some((multimesh, instance, _)) = self.candidates.remove(chunk) {
                        rendering.free_rid(instance);
                        rendering.free_rid(multimesh);
                    }
                }
                StageEvent::Judged {
                    stage: judged,
                    chunk,
                } if *judged == stage => {
                    let (Some(report), Some(heights)) = (
                        worker.scatter_report(&stage, *chunk),
                        worker.field(height, *chunk),
                    ) else {
                        continue;
                    };
                    let [sx, sy] = [self.chunk_cells.x as f32, self.chunk_cells.y as f32];
                    let cell = self.cell_size;
                    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
                    let mut buffer: Vec<f32> = Vec::with_capacity(report.len() * 16);
                    for judged in report {
                        let name = verdict_name(judged.verdict);
                        let colour = verdict_colour(judged.verdict);
                        *counts.entry(name).or_default() += 1;
                        let local = [
                            (judged.at[0] - chunk.x as f32 * sx).floor() as u32,
                            (judged.at[1] - chunk.y as f32 * sy).floor() as u32,
                        ];
                        let at = Vector3::new(
                            judged.at[0] * cell.x,
                            (heights.get(local[0], local[1]) + 0.5) * cell.y,
                            judged.at[1] * cell.z,
                        );
                        let size = 0.3 * cell.x;
                        buffer.extend_from_slice(&[
                            size, 0.0, 0.0, at.x, 0.0, size, 0.0, at.y, 0.0, 0.0, size, at.z,
                            colour.r, colour.g, colour.b, colour.a,
                        ]);
                    }
                    let multimesh = rendering.multimesh_create();
                    let mesh = self
                        .candidate_box
                        .get_or_insert_with(candidate_mesh)
                        .get_rid();
                    rendering.multimesh_set_mesh(multimesh, mesh);
                    rendering
                        .multimesh_allocate_data_ex(
                            multimesh,
                            report.len() as i32,
                            MultimeshTransformFormat::TRANSFORM_3D,
                        )
                        .color_format(true)
                        .done();
                    rendering.multimesh_set_buffer(
                        multimesh,
                        &PackedFloat32Array::from(buffer.as_slice()),
                    );
                    let instance = rendering.instance_create2(multimesh, scenario);
                    if let Some((old, old_instance, _)) = self
                        .candidates
                        .insert(*chunk, (multimesh, instance, counts))
                    {
                        rendering.free_rid(old_instance);
                        rendering.free_rid(old);
                    }
                }
                StageEvent::Generated { .. }
                | StageEvent::Dropped { .. }
                | StageEvent::Saved
                | StageEvent::Judged { .. } => {}
            }
        }
    }

    /// Updates the rock's surfaces, or the fluid's with `fluid`, from the chunks of its stage
    /// that `arrived` and are `gone`, drawing for `budget_ms` ([`Self::update_surfaces`]).
    ///
    /// Returns how many chunks got a surface.
    fn update_layer(
        &mut self,
        fluid: bool,
        arrived: &[ChunkCoord],
        gone: &[ChunkCoord],
        budget_ms: f64,
    ) -> usize {
        let taken = if fluid {
            self.fluid.take()
        } else {
            self.rock.take()
        };
        let Some(mut layer) = taken else {
            return 0;
        };
        let count = self.update_surfaces(&mut layer, fluid, arrived, gone, budget_ms);
        if fluid {
            self.fluid = Some(layer);
        } else {
            self.rock = Some(layer);
        }
        count
    }

    /// Meshes the surface of the chunks a newly arrived volume of `layer` may have completed on
    /// its surface thread, and draws those meshed, nearest the followed position first, for
    /// `budget_ms` and at least one, and frees the surface of every chunk that reads a volume that
    /// was dropped, which an edit's regeneration builds again.
    ///
    /// Returns how many chunks got a surface.
    fn update_surfaces(
        &mut self,
        layer: &mut VolumeLayer,
        fluid: bool,
        arrived: &[ChunkCoord],
        gone: &[ChunkCoord],
        budget_ms: f64,
    ) -> usize {
        let mut rendering = RenderingServer::singleton();
        for reader in gone.iter().copied().flat_map(ground_readers) {
            if let Some((mesh, instance)) = layer.built.remove(&reader).and_then(|s| s.drawn) {
                rendering.free_rid(instance);
                rendering.free_rid(mesh);
            }
            layer.surfaces.cancel(reader);
            layer.meshed.retain(|mesh| mesh.chunk != reader);
        }
        let Some(scenario) = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_scenario())
        else {
            return 0;
        };
        let Some(worker) = &self.worker else {
            return 0;
        };
        let voxel = self.cell_size.to_array();
        // Drops first: an edit drops a chunk and generates it again in one frame, and it is due.
        for chunk in gone {
            layer.due.remove(chunk);
        }
        layer
            .due
            .extend(arrived.iter().copied().flat_map(ground_readers));
        let focus = self.followed.unwrap_or(ChunkCoord::new(0, 0, 0));
        let distance = |chunk: ChunkCoord| (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs());
        let mut due: Vec<ChunkCoord> = layer.due.iter().copied().collect();
        due.sort_by_key(|&chunk| (distance(chunk), chunk));
        for chunk in due {
            // Looked at now: meshing, built, or waiting for a volume around it, whose arrival
            // makes it due again.
            layer.due.remove(&chunk);
            if layer.built.contains_key(&chunk) || layer.surfaces.is_building(chunk) {
                continue;
            }
            let around: Option<Vec<_>> = (0..9)
                .map(|i| {
                    let at = ChunkCoord::new(chunk.x + i % 3 - 1, chunk.y + i / 3 - 1, chunk.z);
                    worker.shared(&layer.stage, at)
                })
                .collect();
            if let Some(around) = around.and_then(|around| around.try_into().ok()) {
                layer.surfaces.build(chunk, around, voxel);
            }
        }
        layer.meshed.extend(layer.surfaces.drain());
        layer
            .meshed
            .sort_by_key(|mesh| std::cmp::Reverse((distance(mesh.chunk), mesh.chunk)));
        let drawing = std::time::Instant::now();
        let mut count = 0;
        while let Some(mesh) = layer.meshed.pop() {
            let chunk = mesh.chunk;
            self.volume_revisions += 1;
            let drawn =
                (!mesh.indices.is_empty()).then(|| self.draw_surface(&mesh, scenario, fluid));
            let surface = Surface {
                mesh,
                drawn,
                revision: self.volume_revisions,
            };
            layer.built.insert(chunk, surface);
            count += 1;
            if elapsed_ms(drawing) >= budget_ms {
                break;
            }
        }
        self.volume_ms += elapsed_ms(drawing);
        count
    }

    /// Draws a chunk's surface of the rock, or of the fluid with `fluid`, in `scenario`, in its
    /// materials' colours for a stage with materials, and returns its `RenderingServer` mesh and
    /// instance.
    fn draw_surface(&self, mesh: &VolumeMesh, scenario: Rid, fluid: bool) -> (Rid, Rid) {
        let mut rendering = RenderingServer::singleton();
        let rid = rendering.mesh_create();
        let mut arrays = self.surface_arrays(mesh, fluid);
        add_levelled_surface(rid, &mut arrays, &mesh.indices, &[]);
        if let Some(material) = self.surface_material(mesh, fluid) {
            rendering.mesh_surface_set_material(rid, 0, material.get_rid());
        }
        let instance = rendering.instance_create2(rid, scenario);
        rendering.instance_set_transform(
            instance,
            Transform3D::new(Basis::IDENTITY, self.chunk_corner(mesh.chunk)),
        );
        // Fluid is see-through and moves with the rock it fills, so global illumination leaves
        // it out.
        if fluid { Gi::Off } else { Gi::Static }.apply(instance);
        (rid, instance)
    }

    /// A chunk's rock surface, or with `fluid` its fluid's, as a surface's arrays without its
    /// triangles: its vertices and normals, each vertex's material's colour from the palette for
    /// a stage with materials, and for fluid each vertex's glow in its first UV.
    fn surface_arrays(&self, mesh: &VolumeMesh, fluid: bool) -> VarArray {
        let palette = if fluid {
            &self.fluid_palette
        } else {
            &self.volume_palette
        };
        let mut arrays = VarArray::new();
        arrays.resize(ArrayType::MAX.ord() as usize, &Variant::nil());
        let vertices: PackedVector3Array = mesh
            .positions
            .iter()
            .map(|&[x, y, z]| Vector3::new(x, y, z))
            .collect();
        let normals: PackedVector3Array = mesh
            .normals
            .iter()
            .map(|&[x, y, z]| Vector3::new(x, y, z))
            .collect();
        arrays.set(ArrayType::VERTEX.ord() as usize, &vertices.to_variant());
        arrays.set(ArrayType::NORMAL.ord() as usize, &normals.to_variant());
        if !mesh.materials.is_empty() {
            let colours: PackedColorArray = mesh
                .materials
                .iter()
                .map(|&material| palette_colour(palette, usize::from(material)))
                .collect();
            arrays.set(ArrayType::COLOR.ord() as usize, &colours.to_variant());
        }
        // A fluid without materials glows nowhere, and its vertices carry no UV.
        if fluid && !mesh.materials.is_empty() {
            let glows: PackedVector2Array = mesh
                .materials
                .iter()
                .map(|&material| {
                    let glow = self.fluid_glow.get(usize::from(material)).unwrap_or(0.0);
                    Vector2::new(glow, 0.0)
                })
                .collect();
            arrays.set(ArrayType::TEX_UV.ord() as usize, &glows.to_variant());
        }
        arrays
    }

    /// The material a chunk's rock surface, or with `fluid` its fluid's, is drawn with: the one
    /// given, or else the vertex colours for fluid or rock with materials; none for Godot's
    /// default.
    fn surface_material(&self, mesh: &VolumeMesh, fluid: bool) -> Option<Gd<Material>> {
        if fluid {
            (self.fluid_material.clone()).or_else(|| self.fluid_colours.clone().map(Gd::upcast))
        } else {
            (self.volume_material.clone()).or_else(|| {
                (!mesh.materials.is_empty())
                    .then(|| self.vertex_colours.clone().map(Gd::upcast))
                    .flatten()
            })
        }
    }

    /// Takes in what `event` means for a level of the far ground. A coarse chunk is due when a
    /// field around it arrives, when a field of the next level around the chunk over it arrives,
    /// and when its own chunk of the stages that colour and shade it arrives; one whose field is
    /// dropped is freed.
    fn note_far_event(&mut self, index: usize, event: &StageEvent) {
        let next = self
            .far_levels
            .get(index + 1)
            .map(|next| (next.stage.clone(), next.material.clone(), next.level.scale));
        let level = &mut self.far_levels[index];
        match event {
            StageEvent::Generated { stage, chunk } => {
                if *stage == level.stage {
                    level.due.extend(ring(*chunk));
                }
                if (!level.material.is_empty() && *stage == level.material)
                    || (!level.cavity.is_empty() && *stage == level.cavity)
                {
                    level.due.insert(*chunk);
                    // Its canopy is read from the categories around it.
                    if !level.canopy.is_empty() && *stage == level.material {
                        level.due.extend(ring(*chunk));
                    }
                }
                if let Some((next, next_material, scale)) = next
                    && (*stage == next || (!level.canopy.is_empty() && *stage == next_material))
                {
                    let split = (scale / level.level.scale) as i32;
                    let under = ring(*chunk).flat_map(|over| {
                        (0..split * split).map(move |k| {
                            ChunkCoord::new(
                                over.x * split + k % split,
                                over.y * split + k / split,
                                0,
                            )
                        })
                    });
                    // One that is built had all nine, so this one was generated again and the
                    // heights it holds are old.
                    level.due.extend(under);
                }
            }
            StageEvent::Dropped { stage, chunk } if *stage == level.stage => {
                level.due.remove(chunk);
                if level.built.remove(chunk).is_some() {
                    level.redraw.insert(far_group_of(*chunk));
                }
            }
            StageEvent::Dropped { .. } | StageEvent::Saved | StageEvent::Judged { .. } => {}
        }
    }

    /// Makes the far ground due that leaves out or meets the near ground of the chunks
    /// `near_changed`, which came or went.
    fn note_near_changes(&mut self, near_changed: &[ChunkCoord]) {
        if let Some(finest) = self.far_levels.first_mut() {
            for &fine in near_changed {
                finest
                    .due
                    .extend(far_chunks_reading(fine, finest.level.scale));
            }
        }
    }

    /// Draws the far ground of the coarse chunks that are due, nearest the followed position first
    /// and within [`FAR_GROUNDS_BUILD_BUDGET_MS`] a frame, the finest level's leaving out the chunks
    /// whose near ground is drawn and walled off where it meets them ([`far_ground`]). Each
    /// chunk built, freed or taken over by another level draws its group again, once none of the
    /// group's chunks is still due, so that a group whose chunks are all due is drawn once and not
    /// once for each; the groups waiting are drawn nearest first within [`FAR_GROUNDS_BUDGET_MS`],
    /// at least one a frame that draws them. Either waits for its turn on a `frame` already busy.
    fn update_far_ground(&mut self, frame: std::time::Instant) {
        let mut levels = std::mem::take(&mut self.far_levels);
        let scenario = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_scenario());
        if let Some(scenario) = scenario {
            if self.turns.take(Work::FarChunks, elapsed_ms(frame)) {
                self.build_far_chunks(&mut levels);
            }
            let focus = self.followed.unwrap_or(ChunkCoord::new(0, 0, 0));
            // A chunk built or dropped has its group drawn again, so without any the same chunks
            // are drawn until the player reaches another one.
            let unchanged = levels.iter().all(|level| level.redraw.is_empty());
            if (!unchanged || self.far_settled != Some(focus))
                && self.turns.take(Work::FarGroups, elapsed_ms(frame))
            {
                let settled = self.draw_far_groups(&mut levels, focus, scenario);
                self.far_settled = settled.then_some(focus);
            }
        }
        self.far_levels = levels;
    }

    /// Builds the chunks of `levels` that are due and whose fields have arrived.
    fn build_far_chunks(&self, levels: &mut [FarLayer]) {
        let focus = self.followed.unwrap_or(ChunkCoord::new(0, 0, 0));
        let mut due: Vec<(u32, usize, ChunkCoord)> = levels
            .iter()
            .enumerate()
            .flat_map(|(index, level)| {
                let scale = level.level.scale as i32;
                level
                    .due
                    .iter()
                    .map(move |&chunk| (lattice_distance(focus, chunk, scale), index, chunk))
            })
            .collect();
        due.sort_unstable();
        let building = std::time::Instant::now();
        let mut any = false;
        for (_, index, chunk) in due {
            if any && elapsed_ms(building) >= FAR_GROUNDS_BUILD_BUDGET_MS {
                break;
            }
            // Looked at now: built, or waiting for a field around it, whose arrival makes it due
            // again.
            levels[index].due.remove(&chunk);
            if let Some(built) = self.build_far_chunk(levels, index, chunk) {
                any = true;
                levels[index].redraw.insert(far_group_of(chunk));
                levels[index].built.insert(chunk, built);
            }
        }
    }

    /// The far ground of one chunk of a level, once everything it reads has arrived.
    fn build_far_chunk(
        &self,
        levels: &[FarLayer],
        index: usize,
        chunk: ChunkCoord,
    ) -> Option<FarBuilt> {
        let worker = self.worker.as_ref()?;
        let level = &levels[index];
        let scale = level.level.scale;
        let cell = self.cell_size.to_array();
        // The colours and the cavity have to be there before the far ground is meshed, or the mesh
        // is thrown away and built again when they arrive.
        let categories = if level.material.is_empty() {
            None
        } else {
            Some(worker.categories(&level.material, chunk)?)
        };
        let shade = if level.cavity.is_empty() {
            None
        } else {
            Some(worker.field(&level.cavity, chunk)?)
        };
        let columns = worker.field(&level.stage, chunk)?.size[0];
        let field = |at| worker.field(&level.stage, at);
        let (far, side) = if index == 0 {
            let far = far_ground(chunk, scale, field, cell, |fine| {
                self.grounds.get(&fine).map(|(mesh, _, _)| mesh)
            })?;
            (far, scale * far_steps(columns, scale) + 1)
        } else {
            (far_level_ground(chunk, scale, field, cell)?, columns + 1)
        };
        let coarser = match levels.get(index + 1) {
            Some(next) => far_ground_coarser(
                &far,
                scale,
                next.level.scale,
                |at| worker.field(&next.stage, at),
                cell,
            )?,
            None => Vec::new(),
        };
        // How high the canopy stands at each vertex, and where the next level has it there: both
        // from the triangles of their own level's grid, so they agree where the levels meet.
        let canopy = if level.canopy.is_empty() {
            Vec::new()
        } else {
            let own = self.canopy_over(&far, scale, level)?;
            let next = match levels.get(index + 1) {
                Some(next) => self.canopy_over(&far, scale, next)?,
                None => own.clone(),
            };
            let mut canopy: Vec<[f32; 2]> =
                own.into_iter().zip(next).map(<[f32; 2]>::from).collect();
            if index == 0 {
                // Near ground carries no canopy, and stays drawn for a while behind a player who
                // walks away, so the canopy comes down to the ground wherever the two meet.
                for (rise, &position) in canopy.iter_mut().zip(&far.positions) {
                    if self.touches_near_ground(chunk, scale, columns, position) {
                        *rise = [0.0; 2];
                    }
                }
            }
            canopy
        };
        let categories = categories.map_or_else(Vec::new, |categories| {
            far_ground_categories(&far, categories, scale, cell)
        });
        let colours = categories
            .iter()
            .map(|&category| level.colours[usize::from(category)])
            .collect();
        // The categories and the cavity of its grid of coarse columns, for its group's copy of the
        // ground material.
        let grid = categories
            .get(..(side * side) as usize)
            .map(<[u8]>::to_vec)
            .unwrap_or_default();
        let mut cavity = shade.map_or_else(Vec::new, |field| {
            far_ground_values(&far, field, scale, cell)
        });
        cavity.truncate((side * side) as usize);
        Some(FarBuilt {
            far,
            colours,
            grid,
            cavity,
            coarser,
            canopy,
            side,
        })
    }

    /// Whether a vertex of the far ground of `chunk`, at `position` from its corner, stands on a drawn
    /// near ground or its edge; `columns` is a lattice chunk's along each side.
    fn touches_near_ground(
        &self,
        chunk: ChunkCoord,
        scale: u32,
        columns: u32,
        position: [f32; 3],
    ) -> bool {
        // In columns from the chunk's first, whose centres the ground's vertices stand on. A vertex on
        // an edge belongs to the chunks on both sides of it.
        let sides = |along: f32, cell: f32| {
            let column = along / cell - 0.5;
            [-0.01, 0.01].map(|aside| ((column + aside) / columns as f32).floor() as i32)
        };
        let across = sides(position[0], self.cell_size.x);
        let down = sides(position[2], self.cell_size.z);
        let first = [chunk.x, chunk.y].map(|at| at * scale as i32);
        across.iter().any(|x| {
            down.iter().any(|y| {
                let fine = ChunkCoord::new(first[0] + x, first[1] + y, chunk.z);
                self.grounds.contains_key(&fine)
            })
        })
    }

    /// How high the canopy of `level` stands at each vertex of `far`, a far ground at `scale`, once
    /// the categories around it have arrived.
    fn canopy_over(&self, far: &FarGround, scale: u32, level: &FarLayer) -> Option<Vec<f32>> {
        let worker = self.worker.as_ref()?;
        let split = (level.level.scale / scale) as i32;
        let over = ChunkCoord::new(
            far.chunk.x.div_euclid(split),
            far.chunk.y.div_euclid(split),
            0,
        );
        let fields: HashMap<ChunkCoord, Field> = ring(over)
            .map(|chunk| {
                let categories = worker.categories(&level.material, chunk)?;
                let values = categories.values.iter();
                let field = Field {
                    chunk,
                    size: categories.size,
                    values: values.map(|&id| level.canopy[usize::from(id)]).collect(),
                };
                Some((chunk, field))
            })
            .collect::<Option<_>>()?;
        let unit = [self.cell_size.x, 1.0, self.cell_size.z];
        let canopy = far_ground_coarser(
            far,
            scale,
            level.level.scale,
            |chunk| fields.get(&chunk),
            unit,
        )?;
        Some(canopy.into_iter().map(|[height, ..]| height).collect())
    }

    /// The distances from the followed position the far ground's canopy starts to rise at and has
    /// risen at, those the trees of `canopy_stage` shrink over.
    fn canopy_rises(&self) -> Vector2 {
        self.placements
            .shrinks(&self.canopy_stage.to_string())
            .unwrap_or(Vector2::new(1e9, 2e9))
    }

    /// Draws the groups of `levels` that changed. A chunk that takes over from another level's is
    /// drawn before that one goes, so the ground never shows a hole between the two. Returns whether
    /// everything to draw around `focus` now is, and nothing else.
    fn draw_far_groups(&self, levels: &mut [FarLayer], focus: ChunkCoord, scenario: Rid) -> bool {
        if let [only] = levels {
            only.wanted = only.built.keys().copied().collect();
        } else {
            let reaches: Vec<FarLevel> = levels.iter().map(|level| level.level).collect();
            let wanted = far_chunks_drawn(focus, &reaches, |index, chunk| {
                levels[index].built.contains_key(&chunk)
            });
            for (level, wanted) in levels.iter_mut().zip(wanted) {
                // The chunks beside one that comes or goes gain or lose the skirt between them.
                let beside: BTreeSet<ChunkCoord> = level
                    .wanted
                    .symmetric_difference(&wanted)
                    .flat_map(|&chunk| ring(chunk))
                    .map(far_group_of)
                    .collect();
                level.redraw.extend(beside);
                level.wanted = wanted;
            }
        }
        for level in &mut *levels {
            let missing: Vec<ChunkCoord> = level
                .wanted
                .difference(&level.shown)
                .copied()
                .filter(|&chunk| level.has_geometry(chunk))
                .collect();
            level.redraw.extend(missing.into_iter().map(far_group_of));
        }
        let coming = levels.iter().any(|level| {
            level
                .wanted
                .difference(&level.shown)
                .any(|&chunk| level.has_geometry(chunk))
        });
        if !coming {
            for level in &mut *levels {
                let over: Vec<ChunkCoord> =
                    level.shown.difference(&level.wanted).copied().collect();
                level.redraw.extend(over.into_iter().map(far_group_of));
            }
        }
        let mut waiting: Vec<(u32, usize, ChunkCoord)> = Vec::new();
        for (index, level) in levels.iter().enumerate() {
            let still_due: BTreeSet<ChunkCoord> =
                level.due.iter().copied().map(far_group_of).collect();
            let scale = level.level.scale as i32 * FAR_GROUP;
            waiting.extend(
                level
                    .redraw
                    .difference(&still_due)
                    .map(|&group| (lattice_distance(focus, group, scale), index, group)),
            );
        }
        waiting.sort_unstable();
        let drawing = std::time::Instant::now();
        for (_, index, group) in waiting {
            if elapsed_ms(drawing) >= FAR_GROUNDS_BUDGET_MS {
                break;
            }
            let level = &mut levels[index];
            level.redraw.remove(&group);
            let mut members = level.wanted.clone();
            if coming {
                members.extend(level.shown.iter().copied());
            }
            self.draw_far_group(level, group, &members, scenario);
        }
        !coming && levels.iter().all(|level| level.redraw.is_empty())
    }

    /// Draws the far ground of the coarse chunks `shown` of `group` of `level` as one mesh with one
    /// material, or frees it when none of them has any: their meshes side by side from the group's first, and
    /// with a ground material, a copy of it holding all their categories on one grid.
    fn draw_far_group(
        &self,
        level: &mut FarLayer,
        group: ChunkCoord,
        shown: &BTreeSet<ChunkCoord>,
        scenario: Rid,
    ) {
        let scale = level.level.scale as i32;
        let mut rendering = RenderingServer::singleton();
        if let Some(old) = level.grounds.remove(&group) {
            rendering.free_rid(old.instance);
            rendering.free_rid(old.mesh);
        }
        let lattice = |coarse: ChunkCoord| ChunkCoord::new(coarse.x * scale, coarse.y * scale, 0);
        let first = ChunkCoord::new(group.x * FAR_GROUP, group.y * FAR_GROUP, 0);
        let origin = self.chunk_corner(lattice(first));
        let members: Vec<(ChunkCoord, &FarBuilt)> = (0..FAR_GROUP)
            .flat_map(|y| (0..FAR_GROUP).map(move |x| (x, y)))
            .filter_map(|(x, y)| {
                let chunk = ChunkCoord::new(first.x + x, first.y + y, 0);
                level.built.get(&chunk).map(|built| (chunk, built))
            })
            // The near ground may cover a coarse chunk whole, and then there is nothing of it to
            // draw.
            .filter(|(chunk, built)| shown.contains(chunk) && !built.far.indices.is_empty())
            .collect();
        level.shown.retain(|&chunk| far_group_of(chunk) != group);
        level.shown.extend(members.iter().map(|&(chunk, _)| chunk));
        let Some(&(_, any)) = members.first() else {
            return;
        };
        let side = any.side;
        let mut vertices = PackedVector3Array::new();
        let mut normals = PackedVector3Array::new();
        let mut colours = PackedColorArray::new();
        let mut coarser = PackedFloat32Array::new();
        let mut canopy = PackedFloat32Array::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut bounds: Option<Aabb> = None;
        // One grid of categories for the group, the members' side by side, sharing their edges.
        let group_side = FAR_GROUP as u32 * (side - 1) + 1;
        let several = !self.far_ground_coarser_stages.is_empty();
        // Deep enough to cover the pixel where two levels' or two groups' edges meet.
        let skirt_depth = 0.1 * scale as f32 * self.cell_size.x;
        let mut grid = vec![0u8; (group_side * group_side) as usize];
        let mut cavity = vec![0.0_f32; (group_side * group_side) as usize];
        for &(chunk, built) in &members {
            let offset = self.chunk_corner(lattice(chunk)) - origin;
            let base = vertices.len() as u32;
            for &[x, y, z] in &built.far.positions {
                let at = Vector3::new(x, y, z) + offset;
                vertices.push(at);
                bounds = Some(match bounds {
                    Some(bounds) => bounds.expand(at),
                    None => Aabb::new(at, Vector3::ZERO),
                });
            }
            // A vertex may be drawn anywhere between its own height and the next level's.
            for (&[x, _, z], next) in built.far.positions.iter().zip(&built.coarser) {
                coarser.extend(next.iter().copied());
                let at = Vector3::new(x, next[0], z) + offset;
                bounds = bounds.map(|bounds| bounds.expand(at));
            }
            for &[x, y, z] in &built.far.normals {
                normals.push(Vector3::new(x, y, z));
            }
            for &colour in &built.colours {
                colours.push(colour);
            }
            canopy.extend(built.canopy.iter().copied().flatten());
            indices.extend(built.far.indices.iter().map(|&index| index + base));
            // A level's skirt hangs where it ends, and where two groups meet, one of them has one: each
            // is drawn from a corner of its own, so the edge they share is rounded apart and a pixel
            // between them may show what is behind.
            let ends = [(-1, 0), (1, 0), (0, -1), (0, 1)].map(|(dx, dy)| {
                let beside = ChunkCoord::new(chunk.x + dx, chunk.y + dy, 0);
                let lower_group = dx + dy < 0 && far_group_of(beside) != group;
                lower_group || (several && !level.wanted.contains(&beside))
            });
            if ends.contains(&true) {
                let far = &built.far;
                let (hung, skirt) = far_skirt(side, far.positions.len() as u32, &far.indices, ends);
                indices.extend(skirt.into_iter().map(|index| index + base));
                for top in hung {
                    let top = top as usize;
                    let [x, y, z] = built.far.positions[top];
                    vertices.push(Vector3::new(x, y - skirt_depth, z) + offset);
                    let [x, y, z] = built.far.normals[top];
                    normals.push(Vector3::new(x, y, z));
                    if let Some(&colour) = built.colours.get(top) {
                        colours.push(colour);
                    }
                    if let Some(&[y, nx, ny, nz]) = built.coarser.get(top) {
                        coarser.extend([y - skirt_depth, nx, ny, nz]);
                    }
                    if let Some(&heights) = built.canopy.get(top) {
                        canopy.extend(heights);
                    }
                }
            }
            let (at_x, at_y) = (
                (chunk.x - first.x) as u32 * (side - 1),
                (chunk.y - first.y) as u32 * (side - 1),
            );
            for j in 0..side {
                for i in 0..side {
                    let (to, from) = (
                        ((at_y + j) * group_side + at_x + i) as usize,
                        (j * side + i) as usize,
                    );
                    if let Some(&category) = built.grid.get(from) {
                        grid[to] = category;
                    }
                    if let Some(&value) = built.cavity.get(from) {
                        cavity[to] = value;
                    }
                }
            }
        }
        let coloured = colours.len() == vertices.len();
        // The group's own copy of the ground material.
        let copy = match (&level.look, &self.palette) {
            (Some(look), Some((_, template)))
                if members.iter().all(|(_, built)| !built.grid.is_empty()) =>
            {
                let cell = self.cell_size;
                let spacing = Vector2::new(
                    self.chunk_cells.x.max(1) as f32 * cell.x,
                    self.chunk_cells.y.max(1) as f32 * cell.z,
                ) * (scale as f32 / (side - 1) as f32);
                let first_vertex = Vector2::new(0.5 * cell.x, 0.5 * cell.z) / spacing;
                let coarseness = spacing.x / cell.x;
                let mut copy = far_material(
                    template,
                    look,
                    &grid,
                    group_side,
                    spacing,
                    first_vertex,
                    coarseness,
                );
                if let Some([from, to]) = level.morph {
                    copy.set_shader_parameter(
                        "wave_forge_morph",
                        &Vector2::new(from, to).to_variant(),
                    );
                    copy.set_shader_parameter(
                        "wave_forge_span",
                        &Vector2::new(
                            self.chunk_cells.x.max(1) as f32 * cell.x,
                            self.chunk_cells.y.max(1) as f32 * cell.z,
                        )
                        .to_variant(),
                    );
                }
                copy.set_shader_parameter("wave_forge_focus", &self.followed_at.to_variant());
                copy.set_shader_parameter("wave_forge_canopy", &self.canopy_rises().to_variant());
                if !level.cavity.is_empty() {
                    copy.set_shader_parameter(
                        "wave_forge_channels",
                        &far_channels(&cavity, group_side).to_variant(),
                    );
                }
                Some(copy)
            }
            _ => None,
        };
        let rid = rendering.mesh_create();
        let mut arrays = VarArray::new();
        arrays.resize(ArrayType::MAX.ord() as usize, &Variant::nil());
        arrays.set(ArrayType::VERTEX.ord() as usize, &vertices.to_variant());
        arrays.set(ArrayType::NORMAL.ord() as usize, &normals.to_variant());
        if coloured {
            arrays.set(ArrayType::COLOR.ord() as usize, &colours.to_variant());
        }
        let moves = coarser.len() == 4 * vertices.len();
        if moves {
            arrays.set(ArrayType::CUSTOM0.ord() as usize, &coarser.to_variant());
        }
        let rises = canopy.len() == 2 * vertices.len();
        if rises {
            arrays.set(ArrayType::CUSTOM1.ord() as usize, &canopy.to_variant());
        }
        add_far_surface(rid, &mut arrays, &indices, moves, rises);
        let material = match (&copy, &self.ground_material, coloured) {
            (Some(copy), _, _) => Some(copy.get_rid()),
            (None, Some(material), _) => Some(material.get_rid()),
            (None, None, true) => self
                .vertex_colours
                .as_ref()
                .map(|colours| colours.get_rid()),
            (None, None, false) => None,
        };
        if let Some(material) = material {
            rendering.mesh_surface_set_material(rid, 0, material);
        }
        let instance = rendering.instance_create2(rid, scenario);
        rendering.instance_set_transform(instance, Transform3D::new(Basis::IDENTITY, origin));
        if let (true, Some(bounds)) = (moves, bounds) {
            rendering.instance_set_custom_aabb(instance, bounds);
        }
        let margin = self.drop_at(self.drawn_reach()) + level.tallest();
        rendering.instance_set_extra_visibility_margin(instance, margin);
        Gi::Static.apply(instance);
        level.grounds.insert(
            group,
            FarDrawn {
                mesh: rid,
                instance,
                material: copy,
            },
        );
    }

    /// Keeps one static body on every chunk within `collider_radius` of the followed chunk that
    /// has ground or a town with shapes, building it again when what it would hold changes, and
    /// frees the others.
    ///
    /// Returns how many chunks got a body.
    fn update_colliders(&mut self) -> usize {
        let (Some(pack), Some(focus)) = (self.pack.clone(), self.followed) else {
            return 0;
        };
        let radius = self.collider_radius;
        let within = |chunk: ChunkCoord| {
            radius >= 0 && (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs()) <= radius
        };
        let solves = solve_stages(&pack);
        let contents = |this: &Self, chunk: ChunkCoord| this.body_contents(&solves, chunk);
        let mut physics = PhysicsServer3D::singleton();
        // A body whose contents changed stays until the new one is whole, so nothing standing on it
        // falls through meanwhile; one that would hold nothing goes at once.
        let gone: Vec<ChunkCoord> = self
            .bodies
            .keys()
            .copied()
            .filter(|&chunk| !within(chunk) || contents(self, chunk).is_empty())
            .collect();
        for chunk in gone {
            if let Some(body) = self.bodies.remove(&chunk) {
                body.free(&mut physics);
            }
        }
        if let Some(growing) = self.growing.take() {
            if within(growing.chunk) && growing.body.held == contents(self, growing.chunk) {
                self.growing = Some(growing);
            } else {
                growing.body.free(&mut physics);
            }
        }
        let Some(space) = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_space())
        else {
            return 0;
        };
        let range = focus.x - radius.max(0)..=focus.x + radius.max(0);
        let mut wanted: Vec<(ChunkCoord, BodyContents)> = range
            .flat_map(|x| {
                (focus.y - radius.max(0)..=focus.y + radius.max(0))
                    .map(move |y| ChunkCoord::new(x, y, 0))
            })
            .filter(|_| radius >= 0)
            .map(|chunk| (chunk, contents(self, chunk)))
            .filter(|(chunk, held)| {
                !held.is_empty() && self.bodies.get(chunk).is_none_or(|body| body.held != *held)
            })
            .collect();
        // Nearest first, and a few a frame, as the city node does; the one being built before any.
        let growing = self.growing.as_ref().map(|growing| growing.chunk);
        wanted.sort_by_key(|(chunk, _)| {
            (
                Some(*chunk) != growing,
                (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs()),
                *chunk,
            )
        });
        let waiting = wanted.len();
        wanted.truncate(BODIES_PER_FRAME);
        let owner = u64::from_ne_bytes(self.base().instance_id().to_i64().to_ne_bytes());
        let building = std::time::Instant::now();
        let mut count = 0;
        // A volume's surface is thousands of triangles, milliseconds to build, so a body takes it a
        // piece at a time and stops at a time budget.
        let mut any = self.build_shapes(&mut physics, space);
        let spent = |any: bool| any && elapsed_ms(building) >= BODIES_BUDGET_MS;
        for (chunk, held) in wanted {
            if spent(any) {
                break;
            }
            let mut growing = match self.growing.take() {
                Some(growing) => growing,
                None => {
                    any = true;
                    self.start_body(&mut physics, chunk, held, space, owner)
                }
            };
            while !spent(any)
                && let Some(piece) = growing.missing.pop()
            {
                any = true;
                let shape = self.add_piece(&mut physics, growing.body.body, chunk, &piece);
                growing.body.shapes.push(shape);
            }
            if !growing.missing.is_empty() {
                self.growing = Some(growing);
                break;
            }
            count += 1;
            if let Some(old) = self.bodies.insert(chunk, growing.body) {
                old.free(&mut physics);
            }
        }
        self.bodies_pending = waiting - count;
        count
    }

    /// Has the physics server build the modules' collision shapes that it has not, within the
    /// bodies' budget after the first, and returns whether it built any. It builds a shape when the
    /// first body holding it enters a space, and a town's first body, holding dozens of meshes'
    /// shapes, took 4 ms for it, so each is built ahead on a body of its own.
    fn build_shapes(&mut self, physics: &mut Gd<PhysicsServer3D>, space: Rid) -> bool {
        let building = std::time::Instant::now();
        let unbuilt: Vec<Rid> = self
            .collision_shapes
            .values()
            .map(|shape| shape.get_rid())
            .filter(|shape| !self.built_shapes.contains(shape))
            .collect();
        let any = !unbuilt.is_empty();
        for shape in unbuilt {
            let body = physics.body_create();
            physics.body_set_mode(body, BodyMode::STATIC);
            physics.body_set_collision_layer(body, 0);
            physics.body_set_collision_mask(body, 0);
            physics.body_add_shape(body, shape);
            physics.body_set_space(body, space);
            physics.free_rid(body);
            self.built_shapes.insert(shape);
            if elapsed_ms(building) >= BODIES_BUDGET_MS {
                break;
            }
        }
        any
    }

    /// A body for `chunk` in `space` with its ground and its towns' shapes, and the pieces of its
    /// volume's surface it still lacks.
    fn start_body(
        &self,
        physics: &mut Gd<PhysicsServer3D>,
        chunk: ChunkCoord,
        held: BodyContents,
        space: Rid,
        owner: u64,
    ) -> GrowingBody {
        let body = physics.body_create();
        physics.body_set_mode(body, BodyMode::STATIC);
        let mut shapes: Vec<Rid> = Vec::new();
        if held.ground.is_some() {
            shapes.extend(self.add_ground_shape(physics, body, chunk));
        }
        for stage in &held.towns {
            let shapes = &self.collision_shapes;
            let Some((sets, lift)) = self.town_sets(stage, chunk, |name| shapes.contains_key(name))
            else {
                continue;
            };
            for set in sets {
                let shape = shapes[&set.name].get_rid();
                for row in set.transforms([1.0; 3]).chunks(12) {
                    let basis = Basis::from_rows(
                        Vector3::new(row[0], row[1], row[2]),
                        Vector3::new(row[4], row[5], row[6]),
                        Vector3::new(row[8], row[9], row[10]),
                    );
                    let at = Transform3D::new(basis, Vector3::new(row[3], row[7] + lift, row[11]));
                    physics.body_add_shape_ex(body, shape).transform(at).done();
                }
            }
        }
        let missing = match (&self.rock, held.volume) {
            (Some(rock), Some(_)) => {
                crate::concave::pieces(surface_triangles(&rock.built[&chunk].mesh).collect())
            }
            _ => Vec::new(),
        };
        physics.body_attach_object_instance_id(body, owner);
        physics.body_set_space(body, space);
        GrowingBody {
            chunk,
            body: Body { body, shapes, held },
            missing,
        }
    }

    /// A chunk's ground as a height map: its vertices along x and z, each vertex's height in cells
    /// of the cell's width, and where the map stands in Godot's world, since a height map is
    /// centred on its origin and spaced a unit apart. None, with an error, for cells not as wide
    /// as they are deep, which a height map cannot hold.
    fn ground_height_map(
        &self,
        chunk: ChunkCoord,
    ) -> Option<(i32, i32, PackedFloat32Array, Transform3D)> {
        let (mesh, _, _) = &self.grounds[&chunk];
        let width = self.cell_size.x;
        if (self.cell_size.z - width).abs() > f32::EPSILON * width {
            godot_error!(
                "wave forge: a ground collider needs cells as wide as they are deep, not {}",
                self.cell_size
            );
            return None;
        }
        let heights: PackedFloat32Array = mesh.heights.iter().map(|h| h / width).collect();
        // The first vertex stands over the first column's centre.
        let centre = Vector3::new(
            (0.5 + (mesh.size[0] - 1) as f32 / 2.0) * width,
            0.0,
            (0.5 + (mesh.size[1] - 1) as f32 / 2.0) * width,
        );
        let at = Transform3D::new(
            Basis::from_scale(Vector3::ONE * width),
            self.chunk_corner(chunk) + centre,
        );
        Some((mesh.size[0] as i32, mesh.size[1] as i32, heights, at))
    }

    /// Adds a chunk's ground to `body` as a height map and returns the shape, which the caller
    /// frees with the body; none for cells a height map cannot hold.
    fn add_ground_shape(
        &self,
        physics: &mut Gd<PhysicsServer3D>,
        body: Rid,
        chunk: ChunkCoord,
    ) -> Option<Rid> {
        let (width, depth, heights, at) = self.ground_height_map(chunk)?;
        let (low, high) = heights
            .as_slice()
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &h| {
                (low.min(h), high.max(h))
            });
        let mut data = VarDictionary::new();
        data.set(&"width".to_variant(), &width.to_variant());
        data.set(&"depth".to_variant(), &depth.to_variant());
        data.set(&"heights".to_variant(), &heights.to_variant());
        data.set(&"min_height".to_variant(), &low.to_variant());
        data.set(&"max_height".to_variant(), &high.to_variant());
        let shape = physics.heightmap_shape_create();
        physics.shape_set_data(shape, &data.to_variant());
        physics.body_add_shape_ex(body, shape).transform(at).done();
        Some(shape)
    }

    /// Adds a piece of a chunk's volume surface to `body` as a concave polygon and returns the
    /// shape, which the caller frees with the body. Only its front faces collide, which face from
    /// solid to empty.
    fn add_piece(
        &self,
        physics: &mut Gd<PhysicsServer3D>,
        body: Rid,
        chunk: ChunkCoord,
        piece: &[Triangle],
    ) -> Rid {
        let mut data = VarDictionary::new();
        data.set(
            &"faces".to_variant(),
            &crate::concave::faces(piece).to_variant(),
        );
        data.set(&"backface_collision".to_variant(), &false.to_variant());
        let shape = physics.concave_polygon_shape_create();
        physics.shape_set_data(shape, &data.to_variant());
        let at = Transform3D::new(Basis::IDENTITY, self.chunk_corner(chunk));
        physics.body_add_shape_ex(body, shape).transform(at).done();
        shape
    }

    /// What a chunk's body holds: its ground and volume surface as built, and which of `solves`
    /// have a town there that the node has shapes for.
    fn body_contents(&self, solves: &[String], chunk: ChunkCoord) -> BodyContents {
        BodyContents {
            ground: self.ground_revisions.get(&chunk).copied(),
            volume: self
                .rock
                .as_ref()
                .and_then(|rock| rock.built.get(&chunk))
                .filter(|surface| !surface.mesh.indices.is_empty())
                .map(|surface| surface.revision),
            towns: if self.collision_shapes.is_empty() {
                Vec::new()
            } else {
                solves
                    .iter()
                    .filter(|stage| {
                        self.worker
                            .as_ref()
                            .is_some_and(|worker| worker.tiles(stage, chunk).is_some())
                    })
                    .cloned()
                    .collect()
            },
        }
    }

    /// Keeps a navigation region on every chunk within `navigation_radius` of the followed chunk,
    /// baked from the triangles its colliders hold and its neighbours', and baked again when
    /// what they hold changes; a bake is started only if `may_start`. Returns the chunks whose
    /// mesh went into the map this frame.
    fn update_navigation(&mut self, may_start: bool) -> Vec<ChunkCoord> {
        let (Some(pack), Some(focus)) = (self.pack.clone(), self.followed) else {
            return Vec::new();
        };
        let Some(map) = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_navigation_map())
        else {
            return Vec::new();
        };
        let radius = self.navigation_radius;
        let wanted: Vec<ChunkCoord> = (-radius..=radius)
            .flat_map(|dy| {
                (-radius..=radius).map(move |dx| ChunkCoord::new(focus.x + dx, focus.y + dy, 0))
            })
            .collect();
        let ready = self.navigation.settle(&wanted, map);
        if !may_start {
            return ready;
        }
        for (name, shape) in &self.collision_shapes {
            if self.shape_faces.contains_key(name) {
                continue;
            }
            // A shape's filled debug mesh is the one triangle form every Shape3D offers. Godot's
            // faces are clockwise seen from outside, and Recast's counter-clockwise, as the
            // ground's and the volume's are.
            let faces: Vec<[f32; 3]> = shape
                .get_debug_mesh()
                .map(|mesh| {
                    mesh.get_faces()
                        .as_slice()
                        .chunks(3)
                        .flat_map(|corners| [corners[0], corners[2], corners[1]])
                        .map(|corner| corner.to_array())
                        .collect()
                })
                .unwrap_or_default();
            if faces.is_empty() {
                godot_error!(
                    "wave forge: the collision shape of {name} has no faces to bake navigation \
                     from; is its debug_fill off?"
                );
            }
            self.shape_faces.insert(name.clone(), faces);
        }
        let solves = solve_stages(&pack);
        let shape = self.chunk_shape();
        let chunk_size = [
            shape.x as f32 * self.cell_size.x,
            shape.y as f32 * self.cell_size.z,
        ];
        // The ground and the volume's surface of a chunk are built from its neighbours' too, so a
        // chunk has them only where the world's bound holds every chunk around it.
        let in_world = |chunk: ChunkCoord| {
            pack.bound().is_none_or(|bound| {
                (-1..=1).all(|dy| {
                    (-1..=1).all(|dx| {
                        let min = [
                            (chunk.x + dx) as f32 * shape.x as f32,
                            (chunk.y + dy) as f32 * shape.y as f32,
                        ];
                        bound.meets(min, [min[0] + shape.x as f32, min[1] + shape.y as f32])
                    })
                })
            })
        };
        self.derive_walkable(&solves, &wanted, focus);
        let cell_height = NavigationServer3D::singleton().map_get_cell_height(map);
        let mut navigation = std::mem::replace(&mut self.navigation, StageNavigation::new());
        let result = navigation.start_bake(
            map,
            self.navigation_template.as_ref(),
            wanted,
            focus,
            |chunk| {
                (-1..=1)
                    .flat_map(|dy| {
                        (-1..=1).map(move |dx| ChunkCoord::new(chunk.x + dx, chunk.y + dy, 0))
                    })
                    .map(|around| self.body_contents(&solves, around))
                    .collect()
            },
            |chunk, border| {
                wave_forge::surface_nav_source(
                    chunk,
                    chunk_size,
                    in_world,
                    |around| self.cached_walkable(&solves, around),
                    border,
                    cell_height,
                )
            },
        );
        self.navigation = navigation;
        if let Err(error) = result {
            godot_error!("wave forge: navigation turned off: {error}");
            self.navigation_radius = -1;
        }
        ready
    }

    /// The boxes of a chunk's towns' solid cells in Godot's world, each town's raised to its site.
    fn town_occluder_boxes(&self, chunk: ChunkCoord) -> Vec<wave_forge::CellBox> {
        let (Some(pack), Some(worker)) = (&self.pack, &self.worker) else {
            return Vec::new();
        };
        let space = YUpSpace::new(self.chunk_shape(), self.cell_size.to_array());
        let mut boxes = Vec::new();
        for stage in solve_stages(pack) {
            let Some(town) = worker.tiles(&stage, chunk) else {
                continue;
            };
            let file = self
                .rules
                .get(town.rules.as_ref())
                .expect("the node loaded every rule set its Solve stages use");
            let tiles = Chunk {
                coord: chunk,
                tiles: town.tiles.to_vec().into_boxed_slice(),
                version: 1,
            };
            let lift = town.height * self.cell_size.y;
            boxes.extend(wave_forge::occluders(&tiles, file, &space).into_iter().map(
                |mut cell_box| {
                    cell_box.min[1] += lift;
                    cell_box.max[1] += lift;
                    cell_box
                },
            ));
        }
        boxes
    }

    /// Keeps occluders on every town chunk within `occluder_radius` of the followed chunk, building
    /// a few a frame, nearest first, and again when a chunk's town arrives anew; frees the others.
    fn update_occluders(&mut self, towns: &[ChunkCoord]) {
        let (Some(pack), Some(worker), Some(focus)) = (&self.pack, &self.worker, self.followed)
        else {
            return;
        };
        let radius = self.occluder_radius;
        let solves = solve_stages(pack);
        let held: std::collections::HashSet<ChunkCoord> = (-radius.max(0)..=radius.max(0))
            .flat_map(|dy| {
                (-radius.max(0)..=radius.max(0))
                    .map(move |dx| ChunkCoord::new(focus.x + dx, focus.y + dy, 0))
            })
            .filter(|&chunk| {
                solves
                    .iter()
                    .any(|stage| worker.tiles(stage, chunk).is_some())
            })
            .collect();
        let built: std::collections::HashSet<ChunkCoord> = self.occluders.chunks().collect();
        let plan = crate::radius::plan(
            radius,
            focus,
            &held,
            &built,
            &mut self.occluders_due,
            towns,
            BODIES_PER_FRAME,
        );
        let boxes: Vec<(ChunkCoord, Vec<wave_forge::CellBox>)> = plan
            .build
            .iter()
            .map(|&chunk| (chunk, self.town_occluder_boxes(chunk)))
            .collect();
        for chunk in plan.gone {
            self.occluders.drop_chunk(chunk);
        }
        let mut owner = self.base().clone();
        for (chunk, boxes) in boxes {
            self.occluders.build(&mut owner, chunk, &boxes);
        }
    }

    /// The triangles a chunk's colliders hold in Godot's world, counter-clockwise seen from where
    /// agents walk: its ground, its volume's surface, and its towns' shapes. None while its ground
    /// or surface is not built.
    /// Works out the walkable triangles of one chunk a bake of `wanted` reads, the nearest to
    /// `focus` whose triangles are missing or out of date, and forgets those of chunks no bake of
    /// `wanted` reads. Deriving a town chunk's triangles is the dear part of a bake's source, a
    /// millisecond or more of Godot's thread, and every bake reads nine chunks.
    fn derive_walkable(&mut self, solves: &[String], wanted: &[ChunkCoord], focus: ChunkCoord) {
        let read: HashSet<ChunkCoord> = wanted
            .iter()
            .flat_map(|chunk| {
                (-1..=1).flat_map(move |dy| {
                    (-1..=1).map(move |dx| ChunkCoord::new(chunk.x + dx, chunk.y + dy, 0))
                })
            })
            .collect();
        self.walkable.retain(|chunk, _| read.contains(chunk));
        let mut due: Vec<ChunkCoord> = read
            .into_iter()
            .filter(|chunk| {
                self.walkable
                    .get(chunk)
                    .is_none_or(|(contents, _)| *contents != self.body_contents(solves, *chunk))
            })
            .collect();
        due.sort_by_key(|chunk| {
            (
                (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs()),
                *chunk,
            )
        });
        for chunk in due {
            if let Some(triangles) = self.walkable_triangles(solves, chunk) {
                let contents = self.body_contents(solves, chunk);
                self.walkable.insert(chunk, (contents, triangles));
                return;
            }
        }
    }

    /// The walkable triangles of `chunk` worked out for what it holds now, if they have been.
    fn cached_walkable(&self, solves: &[String], chunk: ChunkCoord) -> Option<Vec<[f32; 3]>> {
        let (contents, triangles) = self.walkable.get(&chunk)?;
        (*contents == self.body_contents(solves, chunk)).then(|| triangles.clone())
    }

    fn walkable_triangles(&self, solves: &[String], chunk: ChunkCoord) -> Option<Vec<[f32; 3]>> {
        let corner = self.chunk_corner(chunk).to_array();
        let mut triangles = Vec::new();
        if !self.ground_stage.is_empty() {
            let (ground, _, _) = self.grounds.get(&chunk)?;
            triangles.extend(ground.surface_triangles(corner));
        }
        if let Some(rock) = &self.rock {
            triangles.extend(rock.built.get(&chunk)?.mesh.triangles(corner));
        }
        let faces = &self.shape_faces;
        for stage in solves {
            let Some((sets, lift)) = self.town_sets(stage, chunk, |name| faces.contains_key(name))
            else {
                continue;
            };
            for set in sets {
                triangles.extend(set.placed(&faces[&set.name], lift));
            }
        }
        Some(triangles)
    }

    fn free_bodies(&mut self) {
        let mut physics = PhysicsServer3D::singleton();
        let growing = self.growing.take().map(|growing| growing.body);
        for body in self.bodies.drain().map(|(_, body)| body).chain(growing) {
            body.free(&mut physics);
        }
    }

    /// Once the bound scenes have loaded, gives every town module drawn from a lone mesh and given
    /// no shape by `set_collision_shape` its mesh as its collision shape, scaled to the cell, so a
    /// town drawn with no code is walked on and into as it is drawn.
    fn give_mesh_shapes(&mut self) {
        if self.mesh_shapes.is_some() {
            return;
        }
        let Some(meshes) = self.placements.lone_meshes() else {
            return;
        };
        let module = |name: &str| {
            self.rules
                .values()
                .any(|file| (0..file.num_tiles()).any(|tile| file.name(tile) == name))
        };
        let cell = self.cell_size;
        let mut given = BTreeSet::new();
        for (name, mesh) in meshes {
            if !module(&name) || self.collision_shapes.contains_key(&name) {
                continue;
            }
            let faces: PackedVector3Array = mesh
                .get_faces()
                .as_slice()
                .iter()
                .map(|&corner| corner * cell)
                .collect();
            let mut shape = ConcavePolygonShape3D::new_gd();
            shape.set_faces(&faces);
            self.collision_shapes.insert(name.clone(), shape.upcast());
            given.insert(name);
        }
        if !given.is_empty() {
            self.free_bodies();
            self.shape_faces.clear();
            self.navigation.clear();
            self.walkable.clear();
        }
        self.mesh_shapes = Some(given);
    }

    /// Places the chunks of bound scenes that are due, within the frame's budget, and signals
    /// each node placed. Returns how many nodes were placed.
    fn update_placements(&mut self) -> usize {
        let (Some(worker), Some(pack)) = (&self.worker, &self.pack) else {
            return 0;
        };
        let Some(scenario) = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_scenario())
        else {
            return 0;
        };
        let bound: Vec<String> = self.placements.kinds();
        let placing = Placing {
            worker,
            pack,
            rules: &self.rules,
            shape: self.chunk_shape(),
            cell: self.cell_size,
            bound: &bound,
        };
        let items = |stage: &str, chunk: ChunkCoord| placement_items(&placing, stage, chunk);
        let focus = self.followed.unwrap_or(ChunkCoord::new(0, 0, 0));
        let budget = self.placement_budget_ms;
        let radius = self.promotion_radius;
        let near = |chunk: ChunkCoord| {
            radius < 0 || (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs()) <= radius
        };
        let mut holder = self.base().clone();
        let (spawned, failed) =
            self.placements
                .place(&mut holder, scenario, focus, budget, near, items);
        for error in failed {
            godot_error!("wave forge: {error}");
        }
        let count = spawned.len();
        for (node, chunk, id) in spawned {
            self.signals()
                .instance_spawned()
                .emit(&node, to_vector(chunk), id);
        }
        count
    }

    /// Grows grass on the chunks within `grass_radius` of the followed one whose ground is built,
    /// nearest first and a few a frame, and frees the grass of the others; each draws as many
    /// blades as the shader shows at its distance from the viewport's camera.
    fn update_grass(&mut self) {
        let Some(scenario) = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.find_world_3d())
            .map(|world| world.get_scenario())
        else {
            return;
        };
        let camera = self
            .base()
            .get_viewport()
            .and_then(|viewport| viewport.get_camera_3d())
            .map(|camera| camera.get_global_position());
        let (Some(worker), Some(grass)) = (&self.worker, &mut self.grass) else {
            return;
        };
        // The shader thins blades by their distance from the camera, so the tiers follow it.
        if let Some(camera) = camera {
            grass.set_camera(Vector2::new(camera.x, camera.z));
        }
        let focus = self.followed.unwrap_or(ChunkCoord::new(0, 0, 0));
        let radius = self.grass_radius;
        let distance = |chunk: ChunkCoord| (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs());
        let grounds = &self.grounds;
        let keep = |chunk: ChunkCoord| distance(chunk) <= radius && grounds.contains_key(&chunk);
        let mut candidates: Vec<ChunkCoord> = grounds
            .keys()
            .copied()
            .filter(|&chunk| keep(chunk))
            .collect();
        candidates.sort_by_key(|&chunk| (distance(chunk), chunk));
        let (cell, chunk_cells) = (self.cell_size, self.chunk_cells);
        let corner = |chunk: ChunkCoord| {
            Vector3::new(
                chunk.x as f32 * chunk_cells.x.max(1) as f32 * cell.x,
                0.0,
                chunk.y as f32 * chunk_cells.y.max(1) as f32 * cell.z,
            )
        };
        let stage = self.grass_stage.to_string();
        let chunk_materials = &self.chunk_materials;
        grass.update(
            scenario,
            cell,
            corner,
            keep,
            &candidates,
            GRASS_PER_FRAME,
            |chunk| grounds.get(&chunk).map(|(mesh, _, _)| mesh),
            |chunk| worker.field(&stage, chunk),
            |chunk| chunk_materials.get(&chunk),
        );
    }

    /// The inspector's "Start or regenerate".
    fn regenerate(&mut self) {
        self.start();
    }

    /// The inspector's "Add sun and sky".
    fn add_sun_and_sky(&mut self) {
        let node: Gd<Node> = self.to_gd().upcast();
        if let Some(scene) = crate::warnings::scene_of(&node) {
            crate::first_look::add_sun_and_sky(&scene);
        }
    }

    /// The inspector's "Reroll seed".
    fn reroll_seed(&mut self) {
        self.seed = i64::from(godot::global::randi() as u32);
        if self.worker.is_some() {
            self.start();
        }
    }

    /// The inspector's "Bake the view": the chunks within `view_radius` of the followed one, saved
    /// at `bake_path`, with an error if there is nothing followed or the bake fails.
    fn bake_view(&mut self) {
        let Some(followed) = self.followed else {
            godot_error!("wave forge: nothing is followed yet, so there is no view to bake");
            return;
        };
        let radius = self.view_radius.max(0);
        let from = Vector3i::new(followed.x - radius, followed.y - radius, 0);
        let to = Vector3i::new(followed.x + radius, followed.y + radius, 0);
        let Some(scene) = self.bake(from, to) else {
            return;
        };
        let saved = ResourceSaver::singleton()
            .save_ex(&scene)
            .path(&self.bake_path)
            .done();
        if saved == godot::global::Error::OK {
            godot_print!(
                "wave forge: baked chunks {from} to {to} into {}",
                self.bake_path
            );
        } else {
            godot_error!(
                "wave forge: the bake could not be saved at {}: {saved:?}",
                self.bake_path
            );
        }
    }

    /// Draws the sea under `chunk`, of `size` along Godot's x and z, making it the first time
    /// there is a material, a pack with water and a world to draw in.
    fn place_sea(&mut self, chunk: ChunkCoord, size: [f32; 2]) {
        if self.sea.is_none() {
            let level = self
                .pack
                .as_ref()
                .and_then(|pack| pack.water())
                .map(|water| water.level);
            let scenario = self
                .base()
                .get_viewport()
                .and_then(|viewport| viewport.find_world_3d())
                .map(|world| world.get_scenario());
            let (Some(material), Some(level), Some(scenario)) =
                (&self.sea_material, level, scenario)
            else {
                return;
            };
            // As wide as the view or the far ground, whichever reaches further, in chunks of the
            // lattice, and a chunk more on each side so its edge is never in it.
            let reach = self.drawn_reach();
            let side = (2 * reach + 3) as f32 * size[0].max(size[1]);
            // With a water stage the chunks with ground draw their own water, the sea's level
            // among it, so the plane leaves them out: their meshes stand on the columns' centres,
            // half a cell on from the chunks' corners.
            let hole = if self.water_stage.is_empty() {
                [0.0, 0.0]
            } else {
                let across = (2 * self.view_radius.max(0) + 1) as f32;
                [across * size[0], across * size[1]]
            };
            self.sea = Some(crate::sea::Sea::new(
                material,
                side,
                hole,
                [0.5 * self.cell_size.x, 0.5 * self.cell_size.z],
                level * self.cell_size.y,
                self.curvature(),
                scenario,
            ));
        }
        if let Some(sea) = &self.sea {
            sea.place(Vector3::new(
                (chunk.x as f32 + 0.5) * size[0],
                0.0,
                (chunk.y as f32 + 0.5) * size[1],
            ));
        }
    }

    /// What is wrong with the node's stage settings for `pack`, each a sentence: a target or a
    /// setting naming no stage of the pack, or a stage of the wrong kind for the setting. `start`
    /// refuses to start with any, and the editor shows them as configuration warnings.
    fn stage_setting_problems(&self, pack: &Pack) -> Vec<String> {
        let mut problems = Vec::new();
        for target in self.targets.as_slice() {
            if pack.kind(&target.to_string()).is_none() {
                problems.push(format!(
                    "targets names {target}, which is no stage of the pack"
                ));
            }
        }
        let at_scale_one = |stage: &str| pack.scale(stage) == Some(1);
        let far_scale = pack.scale(&self.far_ground_stage.to_string());
        let settings: [(&str, &GString, &str, Fits<'_>); 13] = [
            ("ground_stage", &self.ground_stage, "", &|_, _| true),
            ("grass_stage", &self.grass_stage, "", &|_, _| true),
            (
                "candidates_stage",
                &self.candidates_stage,
                "Scatter ",
                &|_, kind| matches!(kind, StageKind::Scatter { .. }),
            ),
            (
                "ground_material_stage",
                &self.ground_material_stage,
                "Rules, Nearest, Painted, Wfc, Wang or Area ",
                &|_, kind| {
                    matches!(
                        kind,
                        StageKind::Rules { .. }
                            | StageKind::Nearest { .. }
                            | StageKind::Painted { .. }
                            | StageKind::Wfc { .. }
                            | StageKind::Wang { .. }
                            | StageKind::Area { .. }
                    )
                },
            ),
            (
                "ground_cavity_stage",
                &self.ground_cavity_stage,
                "field ",
                &|stage, _| pack.is_field(stage),
            ),
            (
                "ground_wetness_stage",
                &self.ground_wetness_stage,
                "field ",
                &|stage, _| pack.is_field(stage),
            ),
            (
                "ground_cover_stage",
                &self.ground_cover_stage,
                "field ",
                &|stage, _| pack.is_field(stage),
            ),
            ("water_stage", &self.water_stage, "field ", &|stage, _| {
                pack.is_field(stage)
            }),
            (
                "far_ground_stage",
                &self.far_ground_stage,
                "field ",
                &|_, kind| matches!(kind, StageKind::Field(_)),
            ),
            (
                "far_ground_material_stage",
                &self.far_ground_material_stage,
                "Rules ",
                &|stage, kind| {
                    far_scale.is_some()
                        && pack.scale(stage) == far_scale
                        && matches!(kind, StageKind::Rules { .. })
                },
            ),
            (
                "far_ground_cavity_stage",
                &self.far_ground_cavity_stage,
                "field ",
                &|stage, _| {
                    far_scale.is_some() && pack.scale(stage) == far_scale && pack.is_field(stage)
                },
            ),
            (
                "fluid_stage",
                &self.fluid_stage,
                "Volume, Carve or Aquifer ",
                &|stage, kind| {
                    at_scale_one(stage)
                        && matches!(
                            kind,
                            StageKind::Volume { .. }
                                | StageKind::Carve { .. }
                                | StageKind::Aquifer { .. }
                        )
                },
            ),
            (
                "volume_stage",
                &self.volume_stage,
                "Volume or Carve ",
                &|stage, kind| {
                    at_scale_one(stage)
                        && matches!(kind, StageKind::Volume { .. } | StageKind::Carve { .. })
                },
            ),
        ];
        for (setting, value, kinds, fits) in settings {
            if value.is_empty() {
                continue;
            }
            let stage = value.to_string();
            if !pack.kind(&stage).is_some_and(|kind| fits(&stage, kind)) {
                let scale = if kinds.starts_with("Volume") {
                    " at scale 1"
                } else if setting.starts_with("far_ground_") && setting != "far_ground_stage" {
                    " at far_ground_stage's scale"
                } else {
                    ""
                };
                problems.push(format!(
                    "{setting} {stage:?} is no {kinds}stage of the pack{scale}"
                ));
            }
        }
        let cell = self.cell_size;
        if [cell.x, cell.y, cell.z]
            .iter()
            .any(|side| side.is_nan() || *side <= 0.0)
        {
            problems.push(format!(
                "cell_size {} has a side that is not positive",
                self.cell_size
            ));
        }
        if !self.far_ground_stage.is_empty() && self.chunk_cells.x != self.chunk_cells.y {
            problems.push(format!(
                "far_ground_stage needs chunks of as many cells along x as along y, not {} by {}",
                self.chunk_cells.x, self.chunk_cells.y
            ));
        }
        // A far chunk is drawn only once its colours and its cavity have arrived, so the stages
        // giving them have to reach as far as the far ground.
        let radius = |stage: &GString| self.target_radii.get(&StringName::from(stage));
        for (setting, value, gives) in [
            (
                "far_ground_material_stage",
                &self.far_ground_material_stage,
                "colours",
            ),
            (
                "far_ground_cavity_stage",
                &self.far_ground_cavity_stage,
                "cavity",
            ),
        ] {
            if value.is_empty() {
                continue;
            }
            let stage = value.to_string();
            if !self.targets.as_slice().contains(value) {
                problems.push(format!(
                    "{setting} {stage:?} is no target, so the far ground never gets its {gives}"
                ));
            } else if radius(value) != radius(&self.far_ground_stage) {
                problems.push(format!(
                    "{setting} {stage:?} needs far_ground_stage's radius in target_radii, or the far ground ends where its {gives} do"
                ));
            }
        }
        self.far_level_problems(pack, &mut problems);
        self.canopy_problems(pack, &mut problems);
        if self.planet_radius > 0.0
            && ((!self.ground_stage.is_empty() && self.ground_material_stage.is_empty())
                || (!self.far_ground_stage.is_empty() && self.far_ground_material_stage.is_empty()))
        {
            problems.push(
                "planet_radius needs ground_material_stage, and far_ground_material_stage with a far ground, whose material curves the ground away as the water curves"
                    .to_owned(),
            );
        }
        for (stage, _) in self.curve_decals.iter_shared() {
            let curves = matches!(
                pack.kind(&stage.to_string()),
                Some(
                    StageKind::Region { .. }
                        | StageKind::Rivers { .. }
                        | StageKind::Network { .. }
                        | StageKind::TableCurves { .. }
                )
            );
            if !curves {
                problems.push(format!(
                    "curve_decals names \"{stage}\", which is no Region, Rivers, Network or TableCurves stage of the pack"
                ));
            } else if !self.targets.as_slice().contains(&GString::from(&stage)) {
                problems.push(format!(
                    "curve_decals names \"{stage}\", which is no target, so its decals never arrive"
                ));
            } else if self.ground_stage.is_empty() {
                problems.push(format!(
                    "curve_decals names \"{stage}\", but there is no ground_stage for its decals to stand on"
                ));
            }
        }
        problems
    }

    /// The text of the pack the node generates: its `stack`'s, written as a pack file is, when it
    /// has one, otherwise `pack_file`'s.
    ///
    /// # Errors
    /// Why there is none: a stack that holds no valid pack, or a pack file that could not be read.
    fn pack_source(&self) -> Result<String, String> {
        match &self.stack {
            Some(stack) => {
                let text = stack
                    .clone()
                    .call("to_pack_text", &[])
                    .try_to::<GString>()
                    .map_err(|_| "the stack is no WaveForgeStack".to_owned())?
                    .to_string();
                if text.is_empty() {
                    return Err("the stack holds no valid pack".to_owned());
                }
                Ok(text)
            }
            None => {
                let text = FileAccess::get_file_as_string(&self.pack_file).to_string();
                if text.is_empty() {
                    return Err(format!("pack_file {} could not be read", self.pack_file));
                }
                Ok(text)
            }
        }
    }

    /// What the node's pack is called in a message: the stack, or `pack_file`'s path.
    fn pack_name(&self) -> String {
        match &self.stack {
            Some(_) => "the stack".to_owned(),
            None => self.pack_file.to_string(),
        }
    }

    /// The node's configuration warnings: its settings for its pack, and the project's and the
    /// scene's that would leave the world dark or without bodies ([`crate::warnings`]).
    fn warnings(&self) -> Vec<String> {
        let mut warnings = crate::warnings::lighting(&self.to_gd().upcast());
        if self.pack_file.is_empty() && self.stack.is_none() {
            warnings.push(
                "No pack_file: set one (*.world.ron), or choose a preset in the Wave Forge dock."
                    .to_owned(),
            );
        } else {
            if self.stack.is_some() && !self.pack_file.is_empty() {
                warnings.push(format!(
                    "Both a stack and pack_file {} are set: the stack is generated.",
                    self.pack_file
                ));
            }
            match self.pack_source() {
                Ok(text) => match Pack::parse(&text) {
                    Ok(pack) => warnings.extend(self.stage_setting_problems(&pack)),
                    Err(error) => warnings.push(format!("{}: {error}", self.pack_name())),
                },
                Err(error) => warnings.push(error),
            }
        }
        warnings.extend(crate::warnings::physics(self.collider_radius));
        warnings.extend(crate::warnings::occlusion(self.occluder_radius));
        if self.audio_radius >= 0 {
            warnings.extend(crate::warnings::buses(&[(
                "emitter_bus",
                &self.emitter_bus,
            )]));
        }
        if self.follow_camera {
            warnings.extend(crate::warnings::camera(&self.to_gd().upcast()));
        }
        warnings
    }

    /// Makes the material that draws a surface in its vertices' colours, once.
    fn ensure_vertex_colours(&mut self) {
        if self.vertex_colours.is_none() {
            let mut colours = StandardMaterial3D::new_gd();
            colours.set_flag(Flags::ALBEDO_FROM_VERTEX_COLOR, true);
            // Palettes hold colours as the inspector picks them, in sRGB.
            colours.set_flag(Flags::SRGB_VERTEX_COLOR, true);
            self.vertex_colours = Some(colours);
        }
    }

    /// The stages of the far ground's levels, finest first: each one's height, colouring and shading
    /// stage, empty for none.
    fn far_stages(&self) -> Vec<[String; 3]> {
        if self.far_ground_stage.is_empty() {
            return Vec::new();
        }
        let first = [
            &self.far_ground_stage,
            &self.far_ground_material_stage,
            &self.far_ground_cavity_stage,
        ]
        .map(ToString::to_string);
        let coarser = self
            .far_ground_coarser_stages
            .as_slice()
            .iter()
            .zip(self.far_ground_coarser_material_stages.as_slice())
            .map(|(stage, material)| [stage.to_string(), material.to_string(), String::new()]);
        std::iter::once(first).chain(coarser).collect()
    }

    /// The far ground's levels as `pack` and `target_radii` give them, or why they do not fit
    /// together.
    fn far_reaches(&self, pack: &Pack) -> Result<Vec<FarLevel>, String> {
        let stages: Vec<(u32, u32)> = self
            .far_stages()
            .iter()
            .filter_map(|[stage, ..]| {
                let radius = self
                    .target_radii
                    .get(&StringName::from(stage.as_str()))
                    .unwrap_or(self.view_radius);
                Some((pack.scale(stage)?, radius.max(0) as u32))
            })
            .collect();
        far_levels(&stages)
    }

    /// The far ground's levels, with nothing built.
    fn far_layers(&self, pack: &Pack) -> Result<Vec<FarLayer>, String> {
        let levels = self.far_reaches(pack)?;
        let morphs = far_morphs(self.near_reach() as u32, &levels);
        self.far_stages()
            .into_iter()
            .zip(levels)
            .enumerate()
            .map(|(index, ([stage, material, cavity], level))| {
                let colours = self.far_category_colours(pack, &material);
                // With a ground material, the far ground is drawn with copies of it, so its
                // colours, borders and rock match the near ground's where they meet.
                let look = if self.palette.is_some() && !colours.is_empty() {
                    Some(self.far_look(pack, &material, &colours)?)
                } else {
                    None
                };
                let categories = pack.kind(&material).map(StageKind::categories);
                let canopy = if self.canopy_heights.is_empty() {
                    Vec::new()
                } else {
                    categories
                        .unwrap_or_default()
                        .iter()
                        .map(|&category| {
                            let height = self.canopy_heights.get(&StringName::from(category));
                            height.unwrap_or(0.0)
                        })
                        .collect()
                };
                Ok(FarLayer {
                    stage,
                    canopy,
                    material,
                    cavity,
                    level,
                    morph: morphs.get(index).copied(),
                    colours,
                    look,
                    due: BTreeSet::new(),
                    redraw: BTreeSet::new(),
                    built: HashMap::new(),
                    wanted: BTreeSet::new(),
                    shown: BTreeSet::new(),
                    grounds: HashMap::new(),
                })
            })
            .collect()
    }

    /// How far from the followed chunk near ground is drawn beside a far ground, in chunks.
    fn near_reach(&self) -> i32 {
        let kept = self.target_radii.get(&StringName::from(&self.ground_stage));
        kept.unwrap_or(0).max(self.view_radius).max(0)
    }

    /// Frees the near ground past [`Self::near_reach`] where the far ground can take its place. A
    /// stage that reaches further than the ground, trees say, holds the fields under it that far, so
    /// the ground would stay behind a walking player, bare where the trees have ended.
    fn end_near_ground(&mut self) {
        let (Some(focus), Some(finest)) = (self.followed, self.far_levels.first()) else {
            return;
        };
        let (reach, scale) = (self.near_reach() as u32, finest.level.scale as i32);
        let past: Vec<ChunkCoord> = self
            .grounds
            .keys()
            .copied()
            .filter(|chunk| {
                let under =
                    ChunkCoord::new(chunk.x.div_euclid(scale), chunk.y.div_euclid(scale), 0);
                lattice_distance(focus, *chunk, 1) > reach && finest.built.contains_key(&under)
            })
            .collect();
        for chunk in past {
            self.free_ground(chunk);
        }
    }

    /// Frees the ground of `chunk`, and the water and grass on it.
    fn free_ground(&mut self, chunk: ChunkCoord) {
        let mut rendering = RenderingServer::singleton();
        let ground = self.grounds.remove(&chunk).map(|(_, mesh, at)| (mesh, at));
        let water = self.waters.remove(&chunk).map(|(_, mesh, at)| (mesh, at));
        for (mesh, instance) in ground.into_iter().chain(water) {
            rendering.free_rid(instance);
            rendering.free_rid(mesh);
        }
        self.ground_revisions.remove(&chunk);
        self.chunk_materials.remove(&chunk);
        if let Some(grass) = &mut self.grass {
            grass.remove(chunk);
        }
    }

    /// What the shaders drop the ground by, times the square of its distance from the camera.
    fn curvature(&self) -> f32 {
        if self.planet_radius > 0.0 {
            0.5 / self.planet_radius
        } else {
            0.0
        }
    }

    /// How far below the flat world the shaders draw what stands `reach` lattice chunks from the
    /// followed position, at most, seen from anywhere the near ground reaches. An instance is
    /// culled by where its mesh was, so its bounds have to be this much wider.
    fn drop_at(&self, reach: i32) -> f32 {
        let span = (self.chunk_cells.x.max(1) as f32 * self.cell_size.x)
            .max(self.chunk_cells.y.max(1) as f32 * self.cell_size.z);
        let chunks = (reach.max(0) + self.view_radius.max(0) + 1) as f32;
        let corner = std::f32::consts::SQRT_2 * chunks * span;
        corner * corner * self.curvature()
    }

    /// How far the near or the far ground is drawn, whichever reaches further, in chunks of the
    /// lattice.
    fn drawn_reach(&self) -> i32 {
        std::iter::once(&self.far_ground_stage)
            .chain(self.far_ground_coarser_stages.as_slice())
            .filter_map(|stage| self.target_radii.get(&StringName::from(stage)))
            .max()
            .unwrap_or(0)
            .max(self.view_radius)
    }

    /// Adds to `problems` what keeps the far ground from rising into a forest's canopy.
    fn canopy_problems(&self, pack: &Pack, problems: &mut Vec<String>) {
        if self.canopy_heights.is_empty() {
            return;
        }
        if self.ground_material_stage.is_empty() || self.far_ground_material_stage.is_empty() {
            problems.push(
                "canopy_heights needs ground_material_stage and far_ground_material_stage, whose material raises the canopy"
                    .to_owned(),
            );
        }
        let trees = self.canopy_stage.to_string();
        if !matches!(pack.kind(&trees), Some(StageKind::Scatter { .. }))
            || !self.targets.as_slice().contains(&self.canopy_stage)
        {
            problems.push(format!(
                "canopy_heights needs canopy_stage to be a Scatter stage among the targets, whose trees it goes on from, not {trees:?}"
            ));
        }
        let named: BTreeSet<&str> = std::iter::once(&self.far_ground_material_stage)
            .chain(self.far_ground_coarser_material_stages.as_slice())
            .filter_map(|stage| pack.kind(&stage.to_string()))
            .flat_map(StageKind::categories)
            .collect();
        for (category, _) in self.canopy_heights.iter_shared() {
            if !named.contains(category.to_string().as_str()) {
                problems.push(format!(
                    "canopy_heights names {:?}, which is no category of far_ground_material_stage",
                    category.to_string()
                ));
            }
        }
    }

    /// Adds to `problems` what keeps the far ground's coarser levels from being drawn.
    fn far_level_problems(&self, pack: &Pack, problems: &mut Vec<String>) {
        let (stages, materials) = (
            self.far_ground_coarser_stages.as_slice(),
            self.far_ground_coarser_material_stages.as_slice(),
        );
        if stages.is_empty() && materials.is_empty() {
            return;
        }
        if self.ground_material_stage.is_empty() || self.far_ground_material_stage.is_empty() {
            problems.push(
                "far_ground_coarser_stages needs ground_material_stage and far_ground_material_stage, whose material moves each level onto the next"
                    .to_owned(),
            );
        }
        if stages.len() != materials.len() {
            problems.push(format!(
                "far_ground_coarser_stages names {} stages and far_ground_coarser_material_stages {}: each level needs one of either",
                stages.len(),
                materials.len()
            ));
        }
        let before = problems.len();
        let radius = |stage: &GString| self.target_radii.get(&StringName::from(stage));
        for (setting, names) in [
            ("far_ground_coarser_stages", stages),
            ("far_ground_coarser_material_stages", materials),
        ] {
            for (index, value) in names.iter().enumerate() {
                let stage = value.to_string();
                let height = stages.get(index).map(ToString::to_string);
                let fits = if setting == "far_ground_coarser_stages" {
                    matches!(pack.kind(&stage), Some(StageKind::Field(_)))
                } else {
                    matches!(pack.kind(&stage), Some(StageKind::Rules { .. }))
                        && height.is_some_and(|height| pack.scale(&height) == pack.scale(&stage))
                };
                if !fits {
                    let kind = if setting == "far_ground_coarser_stages" {
                        "field stage of the pack"
                    } else {
                        "Rules stage of the pack at its level's scale"
                    };
                    problems.push(format!("{setting} {stage:?} is no {kind}"));
                } else if !self.targets.as_slice().contains(value) {
                    problems.push(format!("{setting} {stage:?} is no target"));
                } else if radius(value) != stages.get(index).and_then(radius) {
                    problems.push(format!(
                        "{setting} {stage:?} needs its level's radius in target_radii"
                    ));
                }
            }
        }
        if problems.len() > before {
            return;
        }
        match self.far_reaches(pack) {
            Err(error) => problems.push(format!("far_ground_coarser_stages: {error}")),
            Ok(levels) => {
                let nearest = self.view_radius.max(0) as u32 + 2;
                if let Some(first) = levels.first().filter(|first| first.reach < nearest) {
                    problems.push(format!(
                        "far_ground_stage has to reach past the near ground before the next level takes over: its radius in target_radii has to be {} more",
                        nearest - first.reach
                    ));
                }
            }
        }
    }

    /// The colour of each category of the far material stage `stage`, by index: the colour
    /// `ground_palette` gives the category of `ground_material_stage` of the same name, or a colour
    /// of its own. Empty without a stage.
    fn far_category_colours(&self, pack: &Pack, stage: &str) -> Vec<Color> {
        self.far_category_near(pack, stage)
            .into_iter()
            .enumerate()
            .map(|(index, near)| match near {
                Some(near) => self.ground_colour(near),
                None => palette_colour(&PackedColorArray::new(), index),
            })
            .collect()
    }

    /// For each category of the far material stage `stage`, by index, the category of
    /// `ground_material_stage` of the same name, if it has one. Empty without a stage.
    fn far_category_near(&self, pack: &Pack, stage: &str) -> Vec<Option<usize>> {
        let Some(far) = pack.kind(stage) else {
            return Vec::new();
        };
        let near: Vec<&str> = pack
            .kind(&self.ground_material_stage.to_string())
            .map(StageKind::categories)
            .unwrap_or_default();
        far.categories()
            .iter()
            .map(|name| near.iter().position(|near| near == name))
            .collect()
    }

    /// What the materials of the far ground `stage` colours, its categories in `colours`, are copied
    /// from when the near ground is drawn with a ground material: the far categories' palette, ramps
    /// and reliefs, each that of the near category of the same name.
    fn far_look(&self, pack: &Pack, stage: &str, colours: &[Color]) -> Result<FarLook, String> {
        let near = self.far_category_near(pack, stage);
        let near_of = |index: usize| near.get(index).copied().flatten();
        Ok(FarLook {
            palette: palette_texture(|index| {
                colours
                    .get(index)
                    .copied()
                    .unwrap_or_else(|| palette_colour(&PackedColorArray::new(), index))
            })?,
            ramps: self.ramps_texture(near_of)?,
            relief: self.relief_texture(near_of)?,
        })
    }

    /// The palette texture and the material each chunk's ground material is copied from.
    fn materials_template(&self) -> Result<(Gd<ImageTexture>, Gd<ShaderMaterial>), String> {
        let template = match &self.ground_material {
            None => {
                let mut material = ShaderMaterial::new_gd();
                material.set_shader(&crate::shaders::reference(
                    "ground.gdshader",
                    crate::shaders::GROUND,
                ));
                material
            }
            // A copy, since the ramps go into it.
            Some(material) => material
                .duplicate_resource()
                .try_cast::<ShaderMaterial>()
                .map_err(|_| {
                    "ground_material must be a ShaderMaterial when ground_material_stage is set"
                        .to_owned()
                })?,
        };
        let mut template = template;
        let own = |index: usize| Some(index);
        template.set_shader_parameter("wave_forge_ramps", &self.ramps_texture(own)?.to_variant());
        template.set_shader_parameter("ramp_heights", &self.ground_ramp_heights.to_variant());
        template.set_shader_parameter("wave_forge_curvature", &self.curvature().to_variant());
        template.set_shader_parameter("wave_forge_relief", &self.relief_texture(own)?.to_variant());
        if let Some(textures) = &self.ground_textures {
            let layers: Vec<u8> = (0..MAX_CATEGORIES)
                .map(|index| self.texture_layer(index).map_or(0, |layer| layer + 1))
                .collect();
            let image = Image::create_from_data(
                MAX_CATEGORIES as i32,
                1,
                false,
                ImageFormat::R8,
                &PackedByteArray::from(layers.as_slice()),
            )
            .ok_or("the ground's texture layers could not be made")?;
            let layers = ImageTexture::create_from_image(&image)
                .ok_or("the ground's texture layers could not be made")?;
            template.set_shader_parameter("wave_forge_texture_layers", &layers.to_variant());
            template.set_shader_parameter(
                "wave_forge_albedo_height",
                &textures.albedo_height.to_variant(),
            );
            template.set_shader_parameter(
                "wave_forge_normal_roughness",
                &textures.normal_roughness.to_variant(),
            );
        }
        let palette = palette_texture(|index| self.ground_colour(index))?;
        Ok((palette, template))
    }

    /// The layer of the texture set category `index` of `ground_material_stage` is drawn with, if
    /// any.
    fn texture_layer(&self, index: usize) -> Option<u8> {
        self.ground_textures.as_ref()?;
        self.ground_texture_layers
            .get(index)
            .and_then(|layer| u8::try_from(layer).ok())
    }

    /// The colour category `index` of `ground_material_stage` is drawn in where it is not drawn
    /// with its texture set: its palette colour, or its set's mean colour.
    fn ground_colour(&self, index: usize) -> Color {
        self.texture_layer(index)
            .zip(self.ground_textures.as_ref())
            .and_then(|(layer, textures)| textures.means[usize::from(layer)])
            .unwrap_or_else(|| palette_colour(&self.ground_palette, index))
    }

    /// The texture sets `ground_texture_layers` names: those given, or the plugin's own.
    fn load_ground_textures(&mut self) -> Result<GroundTextures, String> {
        let (albedo_height, normal_roughness, means) =
            match (&self.ground_albedo_height, &self.ground_normal_roughness) {
                (Some(albedo_height), Some(normal_roughness)) => {
                    // Without a renderer, as headless, a texture keeps no data to take means of.
                    let means = (0..albedo_height.get_layers())
                        .map(|layer| {
                            albedo_height
                                .get_layer_data(layer)
                                .map(|image| mean_colour(&image))
                        })
                        .collect();
                    (albedo_height.clone(), normal_roughness.clone(), means)
                }
                (None, None) => {
                    // Stacked once a node: a preview starts again on every change in the editor.
                    let sets = match &self.plugin_sets {
                        Some(sets) => sets.clone(),
                        None => {
                            let (albedo_height, means) = plugin_texture_sets("albedo_height")?;
                            let (normal_roughness, _) = plugin_texture_sets("normal_roughness")?;
                            let sets = GroundTextures {
                                albedo_height,
                                normal_roughness,
                                means,
                            };
                            self.plugin_sets = Some(sets.clone());
                            sets
                        }
                    };
                    (sets.albedo_height, sets.normal_roughness, sets.means)
                }
                _ => {
                    return Err(
                        "ground_albedo_height and ground_normal_roughness are given \
                                together or not at all"
                            .to_owned(),
                    );
                }
            };
        let count = albedo_height.get_layers();
        if normal_roughness.get_layers() != count {
            return Err(format!(
                "ground_albedo_height has {count} layers but ground_normal_roughness {}",
                normal_roughness.get_layers()
            ));
        }
        if let Some((index, layer)) = self
            .ground_texture_layers
            .as_slice()
            .iter()
            .enumerate()
            .find(|&(_, &layer)| layer >= count.min(255))
        {
            return Err(format!(
                "ground_texture_layers gives category {index} layer {layer}, but the texture sets \
                 have {count}"
            ));
        }
        Ok(GroundTextures {
            albedo_height,
            normal_roughness,
            means,
        })
    }

    /// The ramps' texture for a ground material: per category, the colour its ramp runs toward,
    /// linear, in row 0, and its drivers in row 1, those of the category of `ground_material_stage`
    /// `near_of` names; zero, no ramp, for one it names none of or past the ramps given.
    fn ramps_texture(
        &self,
        near_of: impl Fn(usize) -> Option<usize>,
    ) -> Result<Gd<ImageTexture>, String> {
        let toward = (0..MAX_CATEGORIES).flat_map(|index| {
            let colour = near_of(index)
                .and_then(|near| self.ground_ramp_colours.get(near))
                .map_or(Color::from_rgba(0.0, 0.0, 0.0, 0.0), |colour| {
                    colour.srgb_to_linear()
                });
            [colour.r, colour.g, colour.b, 1.0]
        });
        let drivers = (0..MAX_CATEGORIES).flat_map(|index| {
            let by = near_of(index)
                .and_then(|near| self.ground_ramp_drivers.get(near))
                .unwrap_or(Vector4::ZERO);
            [by.x, by.y, by.z, by.w]
        });
        let bytes: Vec<u8> = toward.chain(drivers).flat_map(f32::to_le_bytes).collect();
        let image = Image::create_from_data(
            MAX_CATEGORIES as i32,
            2,
            false,
            ImageFormat::RGBAF,
            &PackedByteArray::from(bytes.as_slice()),
        )
        .ok_or("the ground ramps could not be made")?;
        ImageTexture::create_from_image(&image)
            .ok_or_else(|| "the ground ramps could not be made".to_owned())
    }

    /// The reliefs' texture for a ground material: per category, the pebbles, cracks, tufts and
    /// feature size of the category of `ground_material_stage` `near_of` names; the default for one
    /// it names none of or past the reliefs given.
    fn relief_texture(
        &self,
        near_of: impl Fn(usize) -> Option<usize>,
    ) -> Result<Gd<ImageTexture>, String> {
        let reliefs: Vec<GroundRelief> = (0..MAX_CATEGORIES)
            .map(|index| {
                near_of(index)
                    .and_then(|near| self.ground_relief.get(near))
                    .map_or(GroundRelief::DEFAULT, |relief| GroundRelief {
                        pebbles: relief.x,
                        cracks: relief.y,
                        tufts: relief.z,
                        size: relief.w,
                    })
            })
            .collect();
        let bytes: Vec<u8> = GroundRelief::texels(&reliefs, MAX_CATEGORIES)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let image = Image::create_from_data(
            MAX_CATEGORIES as i32,
            1,
            false,
            ImageFormat::RGBAF,
            &PackedByteArray::from(bytes.as_slice()),
        )
        .ok_or("the ground reliefs could not be made")?;
        ImageTexture::create_from_image(&image)
            .ok_or_else(|| "the ground reliefs could not be made".to_owned())
    }

    fn clear_ground_and_bodies(&mut self) {
        self.sea = None;
        if let Some(grass) = &mut self.grass {
            grass.clear();
        }
        let mut rendering = RenderingServer::singleton();
        for (_, (multimesh, instance, _)) in self.candidates.drain() {
            rendering.free_rid(instance);
            rendering.free_rid(multimesh);
        }
        for level in &mut self.far_levels {
            level.due.clear();
            level.redraw.clear();
            for (_, FarDrawn { mesh, instance, .. }) in level.grounds.drain() {
                rendering.free_rid(instance);
                rendering.free_rid(mesh);
            }
            level.built.clear();
            level.wanted.clear();
            level.shown.clear();
        }
        for (_, (_, mesh, instance)) in self.grounds.drain() {
            rendering.free_rid(instance);
            rendering.free_rid(mesh);
        }
        for (_, (_, mesh, instance)) in self.waters.drain() {
            rendering.free_rid(instance);
            rendering.free_rid(mesh);
        }
        self.ground_revisions.clear();
        for layer in [&mut self.rock, &mut self.fluid].into_iter().flatten() {
            layer.clear();
        }
        // Freed after the meshes that draw with them.
        self.chunk_materials.clear();
        self.free_bodies();
        self.navigation.clear();
        self.walkable.clear();
        for chunk in self.occluders.chunks().collect::<Vec<_>>() {
            self.occluders.drop_chunk(chunk);
        }
        self.placements.clear();
    }
}

/// The settings a running world was started with that it reads while it runs.
#[derive(Clone, Debug, PartialEq)]
struct StartedWith {
    chunk_cells: Vector3i,
    cell_size: Vector3,
    stages: [GString; 8],
    coarser: [PackedStringArray; 2],
    canopy: (Dictionary<StringName, f32>, GString),
}

impl StartedWith {
    fn of(node: &WaveForgeStages) -> Self {
        Self {
            chunk_cells: node.chunk_cells,
            cell_size: node.cell_size,
            stages: [
                node.ground_stage.clone(),
                node.ground_material_stage.clone(),
                node.far_ground_stage.clone(),
                node.far_ground_material_stage.clone(),
                node.far_ground_cavity_stage.clone(),
                node.volume_stage.clone(),
                node.fluid_stage.clone(),
                node.grass_stage.clone(),
            ],
            coarser: [
                node.far_ground_coarser_stages.clone(),
                node.far_ground_coarser_material_stages.clone(),
            ],
            // A copy, since the node's own changes in place.
            canopy: (
                node.canopy_heights.duplicate_shallow(),
                node.canopy_stage.clone(),
            ),
        }
    }
}

/// The chunks of `layer` whose surface is built; none without the layer.
fn layer_chunks(layer: Option<&VolumeLayer>) -> Array<Vector3i> {
    layer.map_or_else(Array::new, |layer| {
        layer.built.keys().map(|&chunk| to_vector(chunk)).collect()
    })
}

/// A chunk's surface in `layer` for GDScript (`WaveForgeStages::volume_surface`); empty if it is
/// not built.
fn layer_surface(layer: Option<&VolumeLayer>, chunk: Vector3i) -> VarDictionary {
    let mut out = VarDictionary::new();
    let Some(Surface { mesh, .. }) = layer.and_then(|layer| layer.built.get(&from_vector(chunk)))
    else {
        return out;
    };
    let vectors = |values: &[[f32; 3]]| -> PackedVector3Array {
        values
            .iter()
            .map(|&[x, y, z]| Vector3::new(x, y, z))
            .collect()
    };
    let indices: PackedInt32Array = mesh
        .indices
        .chunks(3)
        .flat_map(|triangle| [triangle[0], triangle[2], triangle[1]])
        .map(|index| index as i32)
        .collect();
    out.set(
        &"positions".to_variant(),
        &vectors(&mesh.positions).to_variant(),
    );
    out.set(
        &"normals".to_variant(),
        &vectors(&mesh.normals).to_variant(),
    );
    out.set(&"indices".to_variant(), &indices.to_variant());
    out.set(
        &"materials".to_variant(),
        &PackedByteArray::from(mesh.materials.as_slice()).to_variant(),
    );
    out
}

/// The `RenderingServer` mesh a chunk's surface in `layer` is drawn with; an invalid RID if it is
/// not drawn.
fn layer_mesh(layer: Option<&VolumeLayer>, chunk: Vector3i) -> Rid {
    layer
        .and_then(|layer| layer.built.get(&from_vector(chunk)))
        .and_then(|surface| surface.drawn)
        .map_or(Rid::Invalid, |(mesh, _)| mesh)
}

/// A chunk's ground as a surface's arrays without its triangles: its vertices and normals.
/// A chunk's water's vertices and normals as a surface's arrays, its triangles to be added.
fn water_arrays(water: &WaterMesh) -> VarArray {
    let mut arrays = VarArray::new();
    arrays.resize(ArrayType::MAX.ord() as usize, &Variant::nil());
    let vertices: PackedVector3Array = water
        .positions
        .iter()
        .map(|&[x, y, z]| Vector3::new(x, y, z))
        .collect();
    let normals: PackedVector3Array = water
        .normals
        .iter()
        .map(|&[x, y, z]| Vector3::new(x, y, z))
        .collect();
    // Each vertex's depth in the second UV's x, which a water shader tints and fades the water by.
    let depths: PackedVector2Array = water
        .depths
        .iter()
        .map(|&depth| Vector2::new(depth, 0.0))
        .collect();
    arrays.set(ArrayType::VERTEX.ord() as usize, &vertices.to_variant());
    arrays.set(ArrayType::NORMAL.ord() as usize, &normals.to_variant());
    arrays.set(ArrayType::TEX_UV2.ord() as usize, &depths.to_variant());
    arrays
}

fn ground_arrays(mesh: &GroundMesh) -> VarArray {
    let mut arrays = VarArray::new();
    arrays.resize(ArrayType::MAX.ord() as usize, &Variant::nil());
    let vertices: PackedVector3Array = mesh
        .positions
        .iter()
        .map(|&[x, y, z]| Vector3::new(x, y, z))
        .collect();
    let normals: PackedVector3Array = mesh
        .normals
        .iter()
        .map(|&[x, y, z]| Vector3::new(x, y, z))
        .collect();
    arrays.set(ArrayType::VERTEX.ord() as usize, &vertices.to_variant());
    arrays.set(ArrayType::NORMAL.ord() as usize, &normals.to_variant());
    arrays
}

/// A chunk's ground's finest triangles, and its coarser levels with how far each strays.
fn ground_levels(mesh: &GroundMesh) -> (&[u32], Vec<(&[u32], f32)>) {
    let [finest, coarser @ ..] = mesh.levels.as_slice() else {
        unreachable!("a ground has full detail at least");
    };
    let coarser = coarser
        .iter()
        .map(|level| (level.indices.as_slice(), level.error))
        .collect();
    (&finest.indices, coarser)
}

/// What a stroke reads in the node: the runtime it samples with, and the products its stages'
/// thread sent.
struct NodeCanvas<'a> {
    sampler: &'a Runtime,
    worker: &'a StageWorker,
}

impl Canvas for NodeCanvas<'_> {
    fn pack(&self) -> &Pack {
        self.sampler.pack()
    }

    fn chunk_size(&self) -> [u32; 2] {
        self.sampler.chunk_size()
    }

    fn sample(&self, stage: &str, at: [f32; 2]) -> Result<f32, StageError> {
        self.sampler.sample(stage, at)
    }

    fn points(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Point]> {
        self.worker.points(stage, chunk)
    }
}

/// A key of `paintings` as a painting's name, if it is a String or a StringName.
fn painting_name(key: &Variant) -> Option<String> {
    matches!(
        key.get_type(),
        VariantType::STRING | VariantType::STRING_NAME
    )
    .then(|| key.to_string())
}

/// `image`'s pixels as the library reads a painting named `name`, or `None` for a VRAM-compressed
/// image, whose colours compression changed, which is reported as an error.
fn painting_of(name: &str, image: &Gd<Image>) -> Option<Painting> {
    if image.is_compressed() {
        godot_error!(
            "wave forge: painting {name:?} is compressed, which changes its colours; import it \
             lossless"
        );
        return None;
    }
    let mut rgba = Image::new_gd();
    rgba.copy_from(image);
    rgba.clear_mipmaps();
    rgba.convert(ImageFormat::RGBA8);
    Some(Painting {
        width: u32::try_from(rgba.get_width()).expect("an image's width is positive"),
        height: u32::try_from(rgba.get_height()).expect("an image's height is positive"),
        pixels: rgba.get_data().as_slice().as_chunks::<4>().0.to_vec(),
    })
}

/// The brush a GDScript Dictionary describes ([`WaveForgeStages::paint`]); none if it names no
/// brush or lacks what its brush needs.
fn brush_of(brush: &VarDictionary) -> Option<Brush> {
    let text = |key: &str| Some(brush.get(key)?.try_to::<GString>().ok()?.to_string());
    let number = |key: &str| {
        let value = brush.get(key)?;
        value
            .try_to::<f64>()
            .ok()
            .or_else(|| value.try_to::<i64>().ok().map(|whole| whole as f64))
            .map(|value| value as f32)
    };
    Some(match text("brush")?.as_str() {
        "raise" => Brush::Raise {
            stage: text("stage")?,
            radius: number("radius")?,
            strength: number("strength")?,
        },
        "smooth" => Brush::Smooth {
            stage: text("stage")?,
            radius: number("radius")?,
            strength: number("strength")?,
        },
        "dig" => Brush::Dig {
            stage: text("stage")?,
            radius: number("radius")?,
        },
        "fill" => Brush::Fill {
            stage: text("stage")?,
            radius: number("radius")?,
        },
        "remove" => Brush::Remove {
            stages: brush
                .get("stages")?
                .try_to::<PackedStringArray>()
                .ok()?
                .as_slice()
                .iter()
                .map(ToString::to_string)
                .collect(),
            radius: number("radius")?,
        },
        _ => return None,
    })
}

/// The box a candidate is drawn with: unshaded, in each instance's colour.
fn candidate_mesh() -> Gd<BoxMesh> {
    let mut material = StandardMaterial3D::new_gd();
    material.set_shading_mode(ShadingMode::UNSHADED);
    material.set_flag(Flags::ALBEDO_FROM_VERTEX_COLOR, true);
    let mut mesh = BoxMesh::new_gd();
    mesh.set_material(&material);
    mesh
}

/// What a candidate came to, by name ([`WaveForgeStages::candidate_legend`]).
fn verdict_name(verdict: Result<(), Rejection>) -> String {
    match verdict {
        Ok(()) => "kept".to_owned(),
        Err(Rejection::Chance) => "chance".to_owned(),
        Err(Rejection::Density) => "density".to_owned(),
        Err(Rejection::Height) => "height".to_owned(),
        Err(Rejection::Slope) => "slope".to_owned(),
        Err(Rejection::Condition(number)) => format!("condition {number}"),
        Err(Rejection::Water) => "water".to_owned(),
        Err(Rejection::Sites) => "sites".to_owned(),
        Err(Rejection::Blocked) => "blocked".to_owned(),
        Err(Rejection::Spacing) => "spacing".to_owned(),
    }
}

/// The colour a candidate is drawn in, by what it came to.
fn verdict_colour(verdict: Result<(), Rejection>) -> Color {
    verdict_colour_of(&verdict_name(verdict))
}

/// The colour of a verdict by its name: kept green, each modifier its own.
fn verdict_colour_of(name: &str) -> Color {
    match name {
        "kept" => Color::from_rgb(0.2, 0.9, 0.2),
        "chance" => Color::from_rgb(0.5, 0.5, 0.5),
        "density" => Color::from_rgb(0.75, 0.75, 0.75),
        "height" => Color::from_rgb(0.2, 0.4, 1.0),
        "slope" => Color::from_rgb(1.0, 0.55, 0.1),
        "water" => Color::from_rgb(0.1, 0.9, 0.9),
        "sites" => Color::from_rgb(0.9, 0.1, 0.1),
        "blocked" => Color::from_rgb(0.55, 0.35, 0.15),
        "spacing" => Color::from_rgb(1.0, 0.9, 0.1),
        // Every condition of `when`.
        _ => Color::from_rgb(0.6, 0.2, 0.9),
    }
}

/// Parameter values from GDScript, name to number; none if any name is not a string or any value
/// not a number.
fn param_values(values: &VarDictionary) -> Option<BTreeMap<String, f32>> {
    values
        .iter_shared()
        .map(|(name, value)| {
            let name = name.try_to::<GString>().ok()?.to_string();
            let value = value
                .try_to::<f64>()
                .ok()
                .or_else(|| value.try_to::<i64>().ok().map(|whole| whole as f64))?;
            Some((name, value as f32))
        })
        .collect()
}

/// What builds the runtime a node generates with, on whatever thread calls it.
type Builder = Arc<dyn Fn() -> Result<Runtime, String> + Send + Sync>;

/// What each stage has generated and cost, by name: `products`, `ms` in all and `slowest_ms` for
/// one product.
fn stage_costs<'a>(timings: impl IntoIterator<Item = &'a (String, StageTiming)>) -> VarDictionary {
    let mut stages = VarDictionary::new();
    for (name, timing) in timings {
        let mut cost = VarDictionary::new();
        cost.set(
            &"products".to_variant(),
            &(timing.products as i64).to_variant(),
        );
        cost.set(&"ms".to_variant(), &timing.ms.to_variant());
        cost.set(&"slowest_ms".to_variant(), &timing.slowest_ms.to_variant());
        stages.set(
            &GString::from(name.as_str()).to_variant(),
            &cost.to_variant(),
        );
    }
    stages
}

/// Whether a stage, by name and kind, fits a setting ([`WaveForgeStages::stage_setting_problems`]).
type Fits<'a> = &'a dyn Fn(&str, &StageKind) -> bool;

/// A world run on a thread of its own ([`WaveForgeStages::run_world`]): what it reports, and the
/// flag that stops it. The thread is joined before the process exits.
struct WorldRunning {
    progress: std::sync::mpsc::Receiver<RunEvent>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

// Nothing reads a dropped run's progress, and the process waits for its thread before exiting.
impl Drop for WorldRunning {
    fn drop(&mut self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// What a world run's thread has reported since the last look. A thread that stopped without
/// reporting its end, as a panic stops it, ends the run as failed, so the node does not wait on it.
fn received(progress: &std::sync::mpsc::Receiver<RunEvent>) -> Vec<RunEvent> {
    let mut events = Vec::new();
    loop {
        match progress.try_recv() {
            Ok(event) => events.push(event),
            Err(std::sync::mpsc::TryRecvError::Empty) => return events,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                if !matches!(events.last(), Some(RunEvent::Ended(_))) {
                    events.push(RunEvent::Ended(Err(
                        "its thread stopped without finishing; the panic above says why".to_owned(),
                    )));
                }
                return events;
            }
        }
    }
}

/// What a world run's thread reports.
enum RunEvent {
    /// One more chunk done.
    Progress(RunProgress),
    /// The run is over: where it got to, or why it failed.
    Ended(Result<RunProgress, String>),
}

/// The prefix of the properties the inspector shows a pack's parameters as.
const PARAMS: &str = "params/";

/// The metadata [`WaveForgeStages::bake`] leaves on a chunk's node: the chunk.
const BAKED_CHUNK: &str = "wave_forge_chunk";
/// On a chunk's node: every point it placed as a node, as each one's [`BAKED_POINT`].
const BAKED_POINTS: &str = "wave_forge_points";
/// On a node a stage placed as a point: its `stage`, the `chunk` and `id` of its positional id,
/// where it stood in cells (`at`) and its `transform`.
const BAKED_POINT: &str = "wave_forge_point";
/// On every other node the generator made.
const BAKED_PART: &str = "wave_forge_generated";

/// What names a baked point: its stage, and the chunk and id of its positional id.
fn point_key(mark: &VarDictionary) -> (String, Vector3i, i64) {
    (
        mark.at("stage").to::<GString>().to_string(),
        mark.at("chunk").to(),
        mark.at("id").to(),
    )
}

/// Makes `root` the owner of every node under `node`, so packing `root` keeps them. An instance of
/// a saved scene is kept as a reference to that scene, so its own nodes are left to it; an
/// instance of a scene made in memory is kept node by node.
fn own(node: &Gd<Node>, root: &Gd<Node>) {
    for mut child in node.get_children().iter_shared() {
        child.set_owner(root);
        if child.get_scene_file_path().is_empty() {
            own(&child, root);
        }
    }
}

/// A volume surface's triangles in Godot's winding: its front faces wind clockwise, the library's
/// counter-clockwise.
fn surface_triangles(mesh: &VolumeMesh) -> impl Iterator<Item = Triangle> {
    mesh.indices.chunks(3).map(|triangle| {
        [triangle[0], triangle[2], triangle[1]].map(|index| {
            let [x, y, z] = mesh.positions[index as usize];
            Vector3::new(x, y, z)
        })
    })
}

/// A town chunk's module instances of the modules `wanted` keeps, in chunks of `shape` with cells
/// of `cell`, from the rule set in `rules` it was solved with, and how far its site lifts them in
/// Godot's units; none outside every town or before the chunk arrives.
fn town_sets(
    worker: &StageWorker,
    rules: &BTreeMap<String, RuleFile>,
    shape: ChunkShape,
    cell: Vector3,
    stage: &str,
    chunk: ChunkCoord,
    wanted: impl Fn(&str) -> bool,
) -> Option<(Vec<InstanceSet>, f32)> {
    let town = worker.tiles(stage, chunk)?;
    // The rule set the town was solved with, which its row may have chosen over the stage's.
    let file = rules.get(town.rules.as_ref())?;
    let space = YUpSpace::new(shape, cell.to_array());
    let tiles = Chunk {
        coord: chunk,
        tiles: town.tiles.to_vec().into_boxed_slice(),
        version: 1,
    };
    let sets = wave_forge::instance_sets(&tiles, file, &space, wanted);
    Some((sets, town.height * cell.y))
}

/// What placements read a stage's chunk from: the stages and their pack, the rule sets towns are
/// solved with, the chunks' shape and cells, and the kinds bound to a scene.
struct Placing<'a> {
    worker: &'a StageWorker,
    pack: &'a Pack,
    rules: &'a BTreeMap<String, RuleFile>,
    shape: ChunkShape,
    cell: Vector3,
    bound: &'a [String],
}

/// What `stage` placed in `chunk` of the kinds `placing` binds, where each stands in Godot's
/// world: a point's kind, a piece's name, or a town's module, from the rule set its town was
/// solved with. None for a stage that places nothing or a chunk not generated.
fn placement_items(placing: &Placing, stage: &str, chunk: ChunkCoord) -> Option<Vec<Item>> {
    let &Placing {
        worker,
        pack,
        rules,
        shape,
        cell,
        bound,
    } = placing;
    let binds = |kind: &str| bound.iter().any(|known| known == kind);
    let place = |rows: [[f32; 3]; 3], [x, y, height]: [f32; 3]| {
        Transform3D::new(
            Basis::from_rows(
                Vector3::from_array(rows[0]),
                Vector3::from_array(rows[1]),
                Vector3::from_array(rows[2]),
            ),
            Vector3::new(x * cell.x, height * cell.y, y * cell.z),
        )
    };
    let items: Vec<Item> = match pack.kind(stage)? {
        StageKind::Scatter { .. }
        | StageKind::Embed { .. }
        | StageKind::Deposit { .. }
        | StageKind::Spawn { .. } => worker
            .points(stage, chunk)?
            .iter()
            .filter(|point| binds(&point.kind))
            .map(|point| Item {
                kind: point.kind.to_string(),
                variant: point.variant,
                look: [point.random, point.appearance[0]],
                transform: place(point.y_up_basis(), point.position),
                id: local_id(point.id.local),
                // The shader bends a plant by the wind over its stiffness in the mesh's
                // own units, which its scale then enlarges: a stiffness of its scale moves
                // every plant's tip the wind's strength, and a larger plant leans less.
                sway: [phase(point.id.local), point.scale],
                gi: Gi::Off,
            })
            .collect(),
        StageKind::Assemble { .. } | StageKind::Cave { .. } => worker
            .stamps(stage, chunk)?
            .iter()
            // A piece overlapping several chunks is placed by the one its id names.
            .filter(|stamp| stamp.id.chunk == chunk && binds(&stamp.piece))
            .map(|stamp| Item {
                kind: stamp.piece.to_string(),
                variant: 0,
                look: [0.0; 2],
                transform: place(stamp.y_up_basis(), stamp.position),
                id: local_id(stamp.id.local),
                sway: [phase(stamp.id.local), 1.0],
                gi: Gi::Static,
            })
            .collect(),
        StageKind::Solve { .. } => {
            let (sets, lift) = town_sets(worker, rules, shape, cell, stage, chunk, binds)?;
            sets.iter()
                .flat_map(|set| {
                    let transforms = set.transforms(cell.to_array());
                    let rows: Vec<[f32; 12]> = transforms
                        .chunks(12)
                        .map(|row| row.try_into().expect("twelve floats per instance"))
                        .collect();
                    rows.into_iter().zip(&set.ids).map(move |(row, id)| Item {
                        kind: set.name.clone(),
                        variant: 0,
                        look: [0.0; 2],
                        transform: Transform3D::new(
                            Basis::from_rows(
                                Vector3::new(row[0], row[1], row[2]),
                                Vector3::new(row[4], row[5], row[6]),
                                Vector3::new(row[8], row[9], row[10]),
                            ),
                            Vector3::new(row[3], row[7] + lift, row[11]),
                        ),
                        id: local_id(id.local),
                        sway: [0.0, 1.0],
                        gi: Gi::Static,
                    })
                })
                .collect()
        }
        _ => return None,
    };
    Some(items)
}
/// A group of coarse chunks' far ground as drawn.
struct FarDrawn {
    mesh: Rid,
    instance: Rid,
    /// The group's own copy of the ground material, which the drawn mesh refers to by its RID.
    material: Option<Gd<ShaderMaterial>>,
}

/// A coarse chunk's far ground as built: its mesh, each vertex's colour from
/// `far_ground_material_stage` (empty without one), and the category and cavity of each vertex of
/// its grid, `side` by `side`, for its group's copy of the ground material.
struct FarBuilt {
    far: FarGround,
    colours: Vec<Color>,
    grid: Vec<u8>,
    /// The cavity of each vertex of its grid from `far_ground_cavity_stage`, empty without one.
    cavity: Vec<f32>,
    /// The height and normal the next level has at each vertex, empty for the last level.
    coarser: Vec<[f32; 4]>,
    /// How high the canopy stands at each vertex, and where the next level has it there; empty
    /// without `canopy_heights`.
    canopy: Vec<[f32; 2]>,
    side: u32,
}

/// One level of the far ground: its stages, how far it is drawn, and what is built and drawn of it.
struct FarLayer {
    stage: String,
    /// The Rules stage colouring it and the field stage shading it, empty for none.
    material: String,
    cavity: String,
    level: FarLevel,
    /// Between which distances from the followed position, in lattice chunks, its vertices move
    /// onto the next level; none for the last.
    morph: Option<[f32; 2]>,
    /// The colour of each category of `material`, by index, from `ground_palette`.
    colours: Vec<Color>,
    /// How high the canopy stands on each category of `material`, by index; empty without
    /// `canopy_heights`.
    canopy: Vec<f32>,
    /// The categories' palette, ramps and reliefs, with a ground material stage.
    look: Option<FarLook>,
    /// Chunks whose far ground may have to be built again: a field around them arrived, or near
    /// ground came or went on or beside them.
    due: BTreeSet<ChunkCoord>,
    /// Groups whose mesh has to be drawn again, which a frame draws within
    /// [`FAR_GROUNDS_BUDGET_MS`], nearest the followed position first.
    redraw: BTreeSet<ChunkCoord>,
    /// Each chunk's far ground as built, with what colours it; drawn by its group.
    built: HashMap<ChunkCoord, FarBuilt>,
    /// The built chunks to draw from the followed position: all of them, unless another level is
    /// drawn over some.
    wanted: BTreeSet<ChunkCoord>,
    /// The chunks its groups' meshes hold.
    shown: BTreeSet<ChunkCoord>,
    /// Each group of [`FAR_GROUP`] by [`FAR_GROUP`] chunks with far ground drawn, by the group's
    /// coordinates: one mesh and one material for all of them.
    grounds: HashMap<ChunkCoord, FarDrawn>,
}

impl FarLayer {
    /// How high the tallest canopy of its categories stands.
    fn tallest(&self) -> f32 {
        self.canopy.iter().copied().fold(0.0, f32::max)
    }

    /// Has its canopy rise over `distances` from the followed position.
    fn rise(&mut self, distances: Vector2) {
        for material in self
            .grounds
            .values_mut()
            .filter_map(|drawn| drawn.material.as_mut())
        {
            material.set_shader_parameter("wave_forge_canopy", &distances.to_variant());
        }
    }

    /// Moves its vertices onto the next level, and its canopy up, by their distance from
    /// `position`.
    fn follow(&mut self, position: Vector2) {
        if self.morph.is_none() && self.canopy.is_empty() {
            return;
        }
        for drawn in self.grounds.values_mut() {
            if let Some(material) = &mut drawn.material {
                material.set_shader_parameter("wave_forge_focus", &position.to_variant());
            }
        }
    }

    /// Whether a chunk's mesh has nothing left to wait for but being drawn.
    fn has_geometry(&self, chunk: ChunkCoord) -> bool {
        self.built
            .get(&chunk)
            .is_some_and(|built| !built.far.indices.is_empty())
    }
}

/// `chunk` and the eight chunks around it.
fn ring(chunk: ChunkCoord) -> impl Iterator<Item = ChunkCoord> {
    (-1..=1)
        .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
        .map(move |(dx, dy)| ChunkCoord::new(chunk.x + dx, chunk.y + dy, 0))
}

/// How many lattice chunks lie from `focus` to the first corner of `block`, `scale` of them wide,
/// along the farther axis.
fn lattice_distance(focus: ChunkCoord, block: ChunkCoord, scale: i32) -> u32 {
    (block.x * scale - focus.x)
        .unsigned_abs()
        .max((block.y * scale - focus.y).unsigned_abs())
}

/// The group of [`FAR_GROUP`] by [`FAR_GROUP`] coarse chunks `chunk` is drawn with.
fn far_group_of(chunk: ChunkCoord) -> ChunkCoord {
    ChunkCoord::new(
        chunk.x.div_euclid(FAR_GROUP),
        chunk.y.div_euclid(FAR_GROUP),
        0,
    )
}

/// The texture sets the reference ground shader draws categories with.
#[derive(Clone)]
struct GroundTextures {
    albedo_height: Gd<Texture2DArray>,
    normal_roughness: Gd<Texture2DArray>,
    /// Per layer, its colour's mean, which its grass and the far ground draw it in; none where the
    /// renderer keeps no texture data, which draws its category in its palette colour.
    means: Vec<Option<Color>>,
}

/// Where the plugin keeps its own texture sets (`tools/make_ground_textures.gd`).
const PLUGIN_TEXTURES: &str = "res://addons/wave_forge/ground_textures";
/// The plugin's own texture sets' names, in the order of their layers.
const PLUGIN_TEXTURE_SETS: [&str; 8] = [
    "grass", "dirt", "gravel", "sand", "rock", "cliff", "snow", "mud",
];

/// The plugin's own texture sets' `kind`, `albedo_height` or `normal_roughness`, stacked in a
/// texture array with mipmaps, and each set's mean colour.
fn plugin_texture_sets(kind: &str) -> Result<(Gd<Texture2DArray>, Vec<Option<Color>>), String> {
    let mut images: Array<Gd<Image>> = Array::new();
    let mut means = Vec::new();
    for (index, name) in PLUGIN_TEXTURE_SETS.iter().enumerate() {
        let path = format!("{PLUGIN_TEXTURES}/{index}_{name}_{kind}.res");
        let texture = try_load::<Texture2D>(&path).map_err(|error| {
            format!("{path}: {error}; the plugin's ground textures are not in the project")
        })?;
        let mut image = texture
            .get_image()
            .ok_or_else(|| format!("{path} has no image"))?;
        image.decompress();
        means.push(Some(mean_colour(&image)));
        image.generate_mipmaps();
        images.push(&image);
    }
    let mut array = Texture2DArray::new_gd();
    match array.create_from_images(&images) {
        Error::OK => Ok((array, means)),
        error => Err(format!(
            "the plugin's ground textures could not be stacked: {error:?}"
        )),
    }
}

/// The mean of `image`'s colour, averaged in linear light, in sRGB.
fn mean_colour(image: &Gd<Image>) -> Color {
    let mut image = image.duplicate_resource();
    image.decompress();
    image.clear_mipmaps();
    image.convert(ImageFormat::RGBA8);
    let data = image.get_data();
    let (texels, _) = data.as_slice().as_chunks::<4>();
    let count = texels.len().max(1) as f32;
    let linear = |byte: u8| Color::from_rgba8(byte, 0, 0, 255).srgb_to_linear().r;
    let table: Vec<f32> = (0..=255).map(linear).collect();
    let mut sum = [0.0_f32; 3];
    for texel in texels {
        for (total, &byte) in sum.iter_mut().zip(texel) {
            *total += table[usize::from(byte)];
        }
    }
    Color::from_rgb(sum[0] / count, sum[1] / count, sum[2] / count).linear_to_srgb()
}

/// The far categories' palette, ramps and reliefs for the far ground's copies of the ground
/// material.
struct FarLook {
    palette: Gd<ImageTexture>,
    ramps: Gd<ImageTexture>,
    relief: Gd<ImageTexture>,
}

/// One kind's points of a chunk as `point_sets` gives them, in parallel.
#[derive(Default)]
struct PointSet {
    transforms: Vec<f32>,
    ids: Vec<i64>,
    variants: Vec<u8>,
    looks: Vec<i32>,
}

/// The colour of category `index` from `palette`, the categories past its end taking colours of
/// their own from their index.
fn palette_colour(palette: &PackedColorArray, index: usize) -> Color {
    palette
        .get(index)
        .unwrap_or_else(|| Color::from_hsv(index as f64 * 0.618_034 % 1.0, 0.45, 0.6))
}

/// A placement's phase in the wind as a fraction of a turn, from its id, so neighbours sway apart.
fn phase(local: u64) -> f32 {
    let mixed = (local ^ (local >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (mixed >> 40) as f32 / (1u64 << 24) as f32
}

/// A chunk's copy of `template` holding the material `ids` of its ground's vertices, one texel each,
/// its `channels`, and the grass's `fade`, over which its cover's tint comes in as the blades go.
/// A ground palette's texture, 256 by 1: `colour` of each category by index, in sRGB as the
/// inspector picks them.
fn palette_texture(colour: impl Fn(usize) -> Color) -> Result<Gd<ImageTexture>, String> {
    let colours: Vec<u8> = (0..MAX_CATEGORIES)
        .flat_map(|index| {
            let colour = colour(index);
            [colour.r8(), colour.g8(), colour.b8(), 255]
        })
        .collect();
    let image = Image::create_from_data(
        MAX_CATEGORIES as i32,
        1,
        false,
        ImageFormat::RGBA8,
        &PackedByteArray::from(colours.as_slice()),
    )
    .ok_or("the ground palette could not be made")?;
    ImageTexture::create_from_image(&image)
        .ok_or_else(|| "the ground palette could not be made".to_owned())
}

/// A far chunk's copy of the ground material `template`: its categories per vertex of its grid,
/// `side` vertices each way `spacing` apart in world units, `coarseness` fine cells, with the first
/// `first` spacings from the mesh's origin, drawn in the far categories' palette, ramps and reliefs
/// from `look`.
fn far_material(
    template: &Gd<ShaderMaterial>,
    look: &FarLook,
    categories: &[u8],
    side: u32,
    spacing: Vector2,
    first: Vector2,
    coarseness: f32,
) -> Gd<ShaderMaterial> {
    let image = Image::create_from_data(
        side as i32,
        side as i32,
        false,
        ImageFormat::R8,
        &PackedByteArray::from(categories),
    )
    .expect("an image of one byte per vertex");
    let materials = ImageTexture::create_from_image(&image).expect("a texture of the image");
    let mut material = template.duplicate_resource();
    material.set_shader_parameter("wave_forge_materials", &materials.to_variant());
    material.set_shader_parameter("wave_forge_palette", &look.palette.to_variant());
    material.set_shader_parameter("wave_forge_ramps", &look.ramps.to_variant());
    material.set_shader_parameter("wave_forge_relief", &look.relief.to_variant());
    // The far ground draws every category in its colour.
    material.set_shader_parameter("wave_forge_texture_layers", &Variant::nil());
    material.set_shader_parameter("wave_forge_cell", &spacing.to_variant());
    material.set_shader_parameter("wave_forge_first", &first.to_variant());
    material.set_shader_parameter("wave_forge_coarseness", &coarseness.to_variant());
    material
}

/// The channels of a far group's copy of the ground material, `side` by `side` vertices: each
/// one's `cavity` in red, as a near ground's channels hold it, and no wetness or cover.
fn far_channels(cavity: &[f32], side: u32) -> Gd<ImageTexture> {
    let bytes: Vec<u8> = cavity
        .iter()
        .flat_map(|&value| [value, 0.0, 0.0])
        .flat_map(f32::to_le_bytes)
        .collect();
    let image = Image::create_from_data(
        side as i32,
        side as i32,
        false,
        ImageFormat::RGBF,
        &PackedByteArray::from(bytes.as_slice()),
    )
    .expect("an image of three floats per vertex");
    ImageTexture::create_from_image(&image).expect("a texture of the image")
}

fn chunk_material(
    template: &Gd<ShaderMaterial>,
    palette: &Gd<ImageTexture>,
    mesh: &GroundMesh,
    ids: &[u8],
    channels: Option<&[f32]>,
    fade: Option<GrassFade>,
    cell: [f32; 3],
) -> Gd<ShaderMaterial> {
    let image = Image::create_from_data(
        mesh.size[0] as i32,
        mesh.size[1] as i32,
        false,
        ImageFormat::R8,
        &PackedByteArray::from(ids),
    )
    .expect("an image of one byte per vertex");
    let materials = ImageTexture::create_from_image(&image).expect("a texture of the image");
    let mut material = template.duplicate_resource();
    material.set_shader_parameter("wave_forge_materials", &materials.to_variant());
    material.set_shader_parameter("wave_forge_palette", &palette.to_variant());
    material.set_shader_parameter(
        "wave_forge_cell",
        &Vector2::new(cell[0], cell[2]).to_variant(),
    );
    if let Some(channels) = channels {
        let bytes: Vec<u8> = channels
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let image = Image::create_from_data(
            mesh.size[0] as i32,
            mesh.size[1] as i32,
            false,
            ImageFormat::RGBF,
            &PackedByteArray::from(bytes.as_slice()),
        )
        .expect("an image of three floats per vertex");
        let texture = ImageTexture::create_from_image(&image).expect("a texture of the image");
        material.set_shader_parameter("wave_forge_channels", &texture.to_variant());
    }
    if let Some(fade) = fade {
        fade.apply(&mut material);
    }
    material
}

#[cfg(test)]
mod tests {
    use super::{
        NAVIGATION_PATIENCE_MS, NAVIGATION_START_MS, RunEvent, may_start_navigation, received,
    };

    #[test]
    fn a_busy_frame_starts_a_bake_only_once_no_frame_could_for_a_while() {
        let busy = NAVIGATION_START_MS * 4.0;

        let soon = may_start_navigation(busy, NAVIGATION_PATIENCE_MS / 2.0);
        let late = may_start_navigation(busy, NAVIGATION_PATIENCE_MS);
        let quiet = may_start_navigation(NAVIGATION_START_MS / 2.0, 0.0);

        assert!(!soon && late && quiet);
    }
    use wave_forge::stages::RunProgress;

    fn progress(done: usize) -> RunProgress {
        RunProgress {
            done,
            total: 4,
            skipped: 0,
            held: 0,
            stages: Vec::new(),
        }
    }

    #[test]
    fn a_world_run_whose_thread_stops_without_an_end_ends_failed() {
        let (sent, progress_events) = std::sync::mpsc::channel();
        sent.send(RunEvent::Progress(progress(1)))
            .expect("the receiver is alive");

        drop(sent);
        let events = received(&progress_events);

        assert!(matches!(events.first(), Some(RunEvent::Progress(_))));
        assert!(
            matches!(events.last(), Some(RunEvent::Ended(Err(_)))),
            "the run did not end"
        );
    }

    #[test]
    fn a_world_run_that_ended_ends_once() {
        let (sent, progress_events) = std::sync::mpsc::channel();
        sent.send(RunEvent::Ended(Ok(progress(4))))
            .expect("the receiver is alive");

        drop(sent);
        let events = received(&progress_events);

        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], RunEvent::Ended(Ok(_))));
    }
}
