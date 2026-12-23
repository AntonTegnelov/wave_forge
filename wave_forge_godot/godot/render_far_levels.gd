## Draws a far ground of three levels and checks no crack opens between them (developer tool).
##
## Run through `../render_ground.sh`. The world is `far_levels.gd`'s. Each view is filled with ground
## over a magenta background, so a magenta pixel is a gap: over each level's end from low down and
## from above. The player then walks two of the first level's chunks, and every view is checked again
## where the levels have moved on, part of the way through a step. Given `-- forest`, a canopy 12 m
## high rises from the high ground beyond 24 m, in blue, and has to show in every view as well: each
## level draws it from its own categories, so it would tear where two levels disagree.
extends SceneTree

const Levels := preload("res://far_levels.gd")
const TIMEOUT_S := 120.0
const GAP := Color(1, 0, 1)
## Where each view looks from and at, from the player, and its vertical field of view: the first
## level ends 128 to 160 m away and the second 256 to 512 m.
const VIEWS := [
	[Vector3(0, 90, 60), Vector3(0, 0, 170), 50.0],
	[Vector3(90, 60, 90), Vector3(170, 0, 170), 50.0],
	[Vector3(-150, 160, 0), Vector3(-400, 0, 0), 40.0],
	[Vector3(0, 900, 0), Vector3(1, 0, 0), 60.0],
]
const STOPS := [Vector3(4, 0, 4), Vector3(37, 0, 13), Vector3(68, 0, 27)]

var world: Node
var camera: Camera3D
var started_usec := 0
var waited_frames := 0
var stop := 0
var view_at := 0
var gaps := PackedInt32Array()
var primitives := 0
var forest := "forest" in OS.get_cmdline_user_args()

func _initialize() -> void:
	world = Levels.world()
	if forest:
		Levels.grow_forest(world, Levels.RADIUS)
		var material := ShaderMaterial.new()
		material.shader = load("res://addons/wave_forge/shaders/ground.gdshader")
		material.set_shader_parameter("canopy_colour", Color.BLUE)
		world.ground_material = material
	root.add_child(world)
	camera = Camera3D.new()
	camera.far = 3000
	root.add_child(camera)
	var sun := DirectionalLight3D.new()
	root.add_child(sun)
	sun.rotation_degrees = Vector3(-50, 30, 0)
	var environment := WorldEnvironment.new()
	environment.environment = Environment.new()
	environment.environment.background_mode = Environment.BG_COLOR
	environment.environment.background_color = GAP
	environment.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.environment.ambient_light_color = Color(0.5, 0.5, 0.5)
	root.add_child(environment)
	if not world.start():
		printerr("render_far_levels: the stages did not start")
		quit(1)
		return
	_go()

func _go() -> void:
	world.follow(STOPS[stop])
	started_usec = Time.get_ticks_usec()
	view_at = 0
	waited_frames = 0
	_look()

func _look() -> void:
	camera.fov = VIEWS[view_at][2]
	camera.look_at_from_position(STOPS[stop] + VIEWS[view_at][0], STOPS[stop] + VIEWS[view_at][1])

func _process(_delta: float) -> bool:
	if (Time.get_ticks_usec() - started_usec) / 1e6 > TIMEOUT_S:
		printerr("render_far_levels: the ground had not arrived")
		quit(1)
		return true
	var focus := Vector2i((Vector2(STOPS[stop].x, STOPS[stop].z) / Levels.CELLS).floor())
	if waited_frames == 0 and not Levels.settled(world, focus):
		return false
	# A few frames for the renderer to draw the view.
	waited_frames += 1
	if waited_frames < 10:
		return false
	waited_frames = 1
	var image := root.get_viewport().get_texture().get_image()
	gaps.append(_gaps(image))
	if forest and not _shows_canopy(image):
		printerr("render_far_levels: no canopy at stop %d, view %d" % [stop, view_at])
		quit(1)
		return true
	primitives = maxi(primitives, RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME))
	image.save_png("user://far_levels_%d_%d.png" % [stop, view_at])
	view_at += 1
	if view_at < VIEWS.size():
		_look()
		return false
	stop += 1
	if stop < STOPS.size():
		_go()
		return false
	var total: int = Array(gaps).reduce(func(sum: int, count: int) -> int: return sum + count, 0)
	print("render_far_levels: gap pixels per view at each stop %s, at most %d primitives a frame; pictures in %s" % [gaps, primitives, ProjectSettings.globalize_path("user://")])
	quit(1 if total > 0 else 0)
	return true

## Whether a hundredth of the picture or more is canopy.
func _shows_canopy(image: Image) -> bool:
	var count := 0
	for y in range(0, image.get_height(), 4):
		for x in range(0, image.get_width(), 4):
			var pixel := image.get_pixel(x, y)
			if pixel.b > 2.0 * maxf(pixel.r, pixel.g):
				count += 1
	return count * 16 * 100 >= image.get_width() * image.get_height()

## How many pixels show the background, which the ground fills unless it has a gap.
func _gaps(image: Image) -> int:
	var count := 0
	for y in image.get_height():
		for x in image.get_width():
			var pixel := image.get_pixel(x, y)
			if pixel.r > 0.8 and pixel.g < 0.2 and pixel.b > 0.8:
				count += 1
				if count <= 3:
					print("render_far_levels: a gap at %s of stop %d, view %d" % [Vector2i(x, y), stop, view_at])
	return count
