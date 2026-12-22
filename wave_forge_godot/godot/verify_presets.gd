## Every preset the plugin ships, taken as a node added with nothing set takes it (N1, N2).
##
## Run by `../verify.sh` after `verify_inspector.gd`, which also fails if this prints an error or
## a warning. For each preset: a fresh WaveForgeStages node is given the preset's settings and
## added to a scene with a sun and an environment, and it starts on its own, as on a first play.
## Once nothing is pending around the followed point it warns of nothing, draws ground on every
## chunk of the view, stands ground there (its ground's, or the top of its volume for a preset drawn
## from a volume alone), has bodies and navigation, draws its sea when it has one, draws its far ground when it has one, draws its props
## (trees, cacti, palms) as MultiMesh instances, draws its sea near the player as chunks' water,
## leaving the sea's plane a hole there, when it has a water stage, and has a palette colour per
## material of its ground
## or volume, each drawn as bright as the measured ground of its class: for a ground, the colour its
## material's palette holds, a textured material's its texture set's mean.
extends SceneTree

const Presets := preload("res://addons/wave_forge/presets.gd")
const Generated := preload("res://generated.gd")
const TIMEOUT_S := 120.0
const AT := Vector3(1, 0, 1)
## The measured range of linear luminance of each class of ground, lowest and highest
## (docs/research/terrain-look.md, "Measured albedo").
const ALBEDO := {
	"grass": Vector2(0.074, 0.168),
	"foliage": Vector2(0.062, 0.156),
	"rock": Vector2(0.095, 0.344),
	"sand": Vector2(0.24, 0.45),
	"soil": Vector2(0.03, 0.17),
}
## The class of ground of each material the presets name.
const CLASSES := {
	"meadow": "grass", "grass": "grass", "fell": "grass", "forest_floor": "foliage", "jungle": "foliage",
	"rock": "rock", "stone": "rock", "cliff": "rock", "pale_cliff": "rock", "pale_rock": "rock",
	"red_rock": "rock", "scree": "rock", "gravel": "rock", "sand": "sand", "wash": "sand", "dirt": "soil",
}
## Materials whose colour is no measured ground's albedo: the sea floor seen through the water, a
## crystal that stands out by glowing, and snow, which the measurements have none of.
const NOT_GROUND := ["deep", "crystal", "snow"]

var paths: PackedStringArray
var index := -1
var scene: Node3D
var stages: Node
var started_usec := 0
## Each target's products on the frame before, by name.
var last_products := {}

func _initialize() -> void:
	paths = Presets.paths()

func _process(_delta: float) -> bool:
	# Checked here rather than in `_initialize`: a quit there takes effect at the end of the frame,
	# and this frame's quit(0) below would overwrite its code.
	if paths.is_empty():
		return _fail("no preset in %s" % Presets.DIRECTORY)
	if stages == null:
		index += 1
		if index >= paths.size():
			print("verify_presets: %d presets each take, start, and stand a lit ground with bodies, navigation and props, warning of nothing" % paths.size())
			quit(0)
			return true
		_take(paths[index])
		return false
	if (Time.get_ticks_usec() - started_usec) / 1e6 > TIMEOUT_S:
		return _fail("%s: not settled after %.0f s: %s" % [paths[index], TIMEOUT_S, stages.stats()])
	var stats: Dictionary = stages.stats()
	if not Generated.all_generated(stages, stats, last_products) or _drawn().is_empty() or stats["pending_grounds"] > 0 or stats["pending_volumes"] > 0 or stats["pending_colliders"] > 0 or stats["pending_placements"] > 0 or stages.navigation_chunks().is_empty():
		return false
	var problem = _settled(paths[index], stats)
	if problem != "ok":
		return _fail(problem)
	print("verify_presets: %s: %d grounds, %d bodies, %d navigation regions, %d props" % [paths[index].get_file(), _drawn().size(), stages.collider_chunks().size(), stages.navigation_chunks().size(), stats["placed_instances"]])
	scene.queue_free()
	stages = null
	return false

## A fresh node given the preset at `path`, in a lit scene, started as on a first play.
func _take(path: String) -> void:
	scene = Node3D.new()
	scene.add_child(DirectionalLight3D.new())
	scene.add_child(WorldEnvironment.new())
	stages = ClassDB.instantiate("WaveForgeStages")
	var settings := Presets.settings(path)
	for property: String in settings:
		stages.set(property, settings[property])
	stages.generation_failed.connect(func(reason: String) -> void: _fail("%s: %s" % [path, reason]))
	scene.add_child(stages)
	root.add_child(scene)
	stages.follow(AT)
	started_usec = Time.get_ticks_usec()
	last_products = {}

## What is wrong with the settled preset at `path`, or "ok". A script error gives null.
func _settled(path: String, stats: Dictionary) -> String:
	var warned: PackedStringArray = stages.configuration_warnings()
	if not warned.is_empty():
		return "%s warns: %s" % [path, warned]
	# The ground fills the view: every chunk within its radius, the outer ring too, whose ground
	# reads its materials and channels from the chunks beyond.
	var view: int = (2 * stages.view_radius + 1) * (2 * stages.view_radius + 1)
	if not stages.ground_stage.is_empty() and stages.ground_chunks().size() != view:
		return "%s draws ground on %d chunks of the view's %d" % [path, stages.ground_chunks().size(), view]
	if is_nan(stages.ground_height(AT)):
		return "%s stands no ground at %s" % [path, AT]
	if stages.collider_chunks().is_empty() or stages.navigation_chunks().is_empty():
		return "%s has %d bodies and %d navigation regions" % [path, stages.collider_chunks().size(), stages.navigation_chunks().size()]
	if stages.sea_material != null and not stages.water().is_empty() and not stats["sea_drawn"]:
		return "%s has a sea and water but draws no sea" % path
	# With a water stage the chunks around the player draw the sea as water, by its depth, and the
	# sea's plane leaves them to it: a hole the size of the chunks with ground, all the way round.
	if not String(stages.water_stage).is_empty() and stats["sea_drawn"]:
		var across: float = 2 * stages.view_radius + 1
		var hole := Vector2(across * stages.chunk_cells.x * stages.cell_size.x, across * stages.chunk_cells.y * stages.cell_size.z)
		if not stats["sea_hole"].is_equal_approx(hole):
			return "%s's sea leaves a hole of %s for the chunks' water, not %s" % [path, stats["sea_hole"], hole]
		if stages.water_chunks().is_empty():
			return "%s draws no water in its chunks" % path
	if not String(stages.far_ground_stage).is_empty() and stages.far_ground_chunks().is_empty():
		return "%s draws no far ground" % path
	if stats["placed_instances"] == 0:
		return "%s draws no props as MultiMesh instances: %s" % [path, stats]
	var volume: bool = stages.ground_stage.is_empty()
	var materials: PackedStringArray = stages.category_names(stages.volume_stage if volume else stages.ground_material_stage)
	var palette: PackedColorArray = stages.volume_palette if volume else stages.ground_palette
	if materials.size() != palette.size():
		return "%s has %d palette colours for the materials %s" % [path, palette.size(), materials]
	# What the ground is drawn in: its palette, a textured material taking its set's mean colour.
	if not volume:
		var material: ShaderMaterial = stages.ground_material_of(stages.ground_chunks()[0])
		var drawn: Image = material.get_shader_parameter("wave_forge_palette").get_image()
		for index in materials.size():
			palette[index] = drawn.get_pixel(index, 0)
	for index in materials.size():
		if materials[index] in NOT_GROUND:
			continue
		if not CLASSES.has(materials[index]):
			return "%s names %s, a material of no class of ground" % [path, materials[index]]
		var linear := palette[index].srgb_to_linear()
		var luminance := 0.2126 * linear.r + 0.7152 * linear.g + 0.0722 * linear.b
		var range: Vector2 = ALBEDO[CLASSES[materials[index]]]
		if luminance < range.x or luminance > range.y:
			return "%s colours %s %s, a luminance of %.3f outside the measured %s" % [path, materials[index], palette[index], luminance, range]
	return "ok"

## The chunks the preset draws its ground in: its ground's, or its volume's surface's for a preset
## drawn from a volume alone.
func _drawn() -> Array:
	return stages.volume_chunks() if stages.ground_stage.is_empty() else stages.ground_chunks()

func _fail(problem) -> bool:
	printerr("verify_presets: %s" % [problem])
	quit(1)
	return true
