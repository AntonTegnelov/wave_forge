## Looks out over a plain and over a sea on a planet and checks each one's horizon lies as far below
## the eye as the planet's radius has it (developer tool).
##
## Run through `../render_ground.sh`. Seen from `EYE` over a planet of radius r, the horizon dips by
## sqrt(2 EYE / r) for a slope; on a flat world it lies where what is drawn ends. The world is
## `curvature.world.ron`, its plain first over the sea and then under it, and the background is
## magenta, so the horizon is the highest row that is not.
extends SceneTree

const PLANET := 1000000.0
const EYE := 500.0
const FOV := 10.0
## The far ground's levels: each scale and how far it is generated, in chunks of 8 m.
const LEVELS := {8: 150, 64: 800, 512: 8192}
const TIMEOUT_S := 60.0
const BACKGROUND := Color(1, 0, 1)
## How far a horizon may lie from where it should, in pixels.
const OFF := 3.0
## The plain's height over the sea, and the planet's radius.
const CASES := [[20.0, 0.0], [20.0, PLANET], [-20.0, PLANET]]

var world: Node
var camera: Camera3D
var case := -1
var settled := 0
var started_usec := 0

func _initialize() -> void:
	camera = Camera3D.new()
	camera.far = 120000.0
	camera.near = 1.0
	camera.fov = FOV
	root.add_child(camera)
	var environment := WorldEnvironment.new()
	environment.environment = Environment.new()
	environment.environment.background_mode = Environment.BG_COLOR
	environment.environment.background_color = BACKGROUND
	# Not the background's own light, which would colour the sea as the background.
	environment.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.environment.ambient_light_color = Color(0.5, 0.5, 0.5)
	environment.environment.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	root.add_child(environment)
	_next()

func _next() -> void:
	if world != null:
		world.free()
	case += 1
	settled = 0
	started_usec = Time.get_ticks_usec()
	if case == CASES.size():
		return
	world = ClassDB.instantiate("WaveForgeStages")
	world.pack_file = "res://curvature.world.ron"
	var targets := PackedStringArray(["height", "surface"])
	var radii: Dictionary[StringName, int] = {}
	for scale: int in LEVELS:
		for stage: String in ["far%d" % scale, "far%d_surface" % scale]:
			targets.append(stage)
			radii[StringName(stage)] = LEVELS[scale]
	world.targets = targets
	world.target_radii = radii
	world.params = {"plain": CASES[case][0]}
	world.chunk_cells = Vector3i(8, 8, 8)
	world.view_radius = 3
	world.collider_radius = -1
	world.ground_stage = "height"
	world.ground_material_stage = "surface"
	world.far_ground_stage = "far8"
	world.far_ground_material_stage = "far8_surface"
	world.far_ground_coarser_stages = PackedStringArray(["far64", "far512"])
	world.far_ground_coarser_material_stages = PackedStringArray(["far64_surface", "far512_surface"])
	if CASES[case][0] < 0.0:
		world.sea_material = load("res://addons/wave_forge/sea.tres")
	world.planet_radius = CASES[case][1]
	root.add_child(world)
	if not world.start():
		printerr("render_curvature: the stages did not start")
		quit(1)
	world.follow(Vector3(4, 0, 4))
	camera.position = Vector3(4, maxf(CASES[case][0], 0.0) + EYE, 4)

func _process(_delta: float) -> bool:
	if case >= CASES.size():
		return true
	if (Time.get_ticks_usec() - started_usec) / 1e6 > TIMEOUT_S:
		printerr("render_curvature: the ground had not arrived: %s" % world.stats())
		quit(1)
		return true
	var stats: Dictionary = world.stats()
	if stats["pending_far_grounds"] > 0 or world.far_ground_level_chunks(2).size() < 200:
		settled = 0
		return false
	settled += 1
	if settled < 20:
		return false
	var image := root.get_viewport().get_texture().get_image()
	image.save_png("user://curvature_%d.png" % case)
	var planet: float = CASES[case][1]
	# The far ground ends a coarse chunk short of its radius.
	var slope := sqrt(2.0 * EYE / planet) if planet > 0.0 else EYE / ((LEVELS[512] - 512) * 8.0)
	var expected := image.get_height() / 2.0 * (1.0 + slope / tan(deg_to_rad(FOV / 2.0)))
	var row := _horizon(image)
	print("render_curvature: a plain at %.0f on a planet of radius %.0f has its horizon in row %d, %.1f expected" % [CASES[case][0], planet, row, expected])
	if absf(row - expected) > OFF:
		printerr("render_curvature: FAILED")
		quit(1)
		return true
	_next()
	if case == CASES.size():
		quit(0)
		return true
	return false

## The highest row whose middle pixel is not the background's.
func _horizon(image: Image) -> int:
	for y in image.get_height():
		var pixel := image.get_pixel(image.get_width() / 2, y)
		if absf(pixel.r - BACKGROUND.r) + absf(pixel.g - BACKGROUND.g) + absf(pixel.b - BACKGROUND.b) > 0.1:
			return y
	return image.get_height()
