## Scatters trees far out and checks that few MultiMeshes draw every one of them.
##
## Run by `../verify.sh`. The pack (`blocks.world.ron`) scatters trees on level ground, kept 20
## chunks out, where a stage is drawn in blocks of chunks, and at the last of four stops, its radius
## raised on the running node, 28. At each the MultiMeshes
## hold as many trees as the stage has points in reach, no more and no fewer, in at most as many
## draws as blocks touch the reach. With a real renderer, seen from above, the trees also shrink
## into the ground before the stage ends: they cover less than half as much in the middle of the
## band they shrink over as they do nearer, and nothing past its end. `../render_ground.sh` runs it
## so.
extends SceneTree

const CELLS := 8
const TIMEOUT_S := 50.0
## The followed cell at each stop: a start, a step within its blocks, and a jump over most of them.
const STOPS: Array[Vector2] = [Vector2(4, 4), Vector2(28, 4), Vector2(-150, 90), Vector2(-130, 90)]
## The trees' radius in chunks at each stop: the last is changed on the running node.
const RADII := [20, 20, 20, 28]

var world: Node
var camera: Camera3D
var stop := 0
var started_usec := 0
var settled := 0

func _initialize() -> void:
	world = ClassDB.instantiate("WaveForgeStages")
	world.pack_file = "res://blocks.world.ron"
	world.targets = PackedStringArray(["trees"])
	world.chunk_cells = Vector3i(CELLS, CELLS, CELLS)
	world.view_radius = 1
	world.collider_radius = -1
	world.scenes = {"tree": _tree()}
	world.generation_failed.connect(func(reason: String) -> void: _fail(reason))
	root.add_child(world)
	camera = Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.far = 200.0
	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color.BLACK
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color.WHITE
	camera.environment = environment
	root.add_child(camera)
	var first: Dictionary[StringName, int] = {&"trees": RADII[0]}
	world.target_radii = first
	if not world.start():
		_fail("the stages did not start")
		return
	_go()

## A wide, low plant with the reference vegetation shader.
func _tree() -> PackedScene:
	var material := ShaderMaterial.new()
	var shader := Shader.new()
	shader.code = world.vegetation_shader_code()
	material.shader = shader
	material.set_shader_parameter("albedo", Color.WHITE)
	var box := BoxMesh.new()
	box.size = Vector3(2, 1, 2)
	box.material = material
	var instance := MeshInstance3D.new()
	instance.mesh = box
	var scene := PackedScene.new()
	scene.pack(instance)
	instance.free()
	return scene

func _go() -> void:
	var at := STOPS[stop]
	var radii: Dictionary[StringName, int] = {&"trees": RADII[stop]}
	world.target_radii = radii
	camera.size = CELLS * RADII[stop] * 2.5
	world.follow(Vector3(at.x, 0, at.y))
	camera.look_at_from_position(Vector3(at.x, 100, at.y), Vector3(at.x, 0, at.y), Vector3.FORWARD)
	settled = 0
	started_usec = Time.get_ticks_usec()

## How many trees the stage has in reach of the followed chunk, or -1 while a chunk is missing.
func _points() -> int:
	var centre := Vector2i((STOPS[stop] / CELLS).floor())
	var count := 0
	var radius: int = RADII[stop]
	for y in range(-radius, radius + 1):
		for x in range(-radius, radius + 1):
			var sets: Array = world.point_sets("trees", Vector3i(centre.x + x, centre.y + y, 0))
			if sets.is_empty():
				return -1
			for set: Dictionary in sets:
				count += set["ids"].size()
	return count

func _process(_delta: float) -> bool:
	var stats: Dictionary = world.stats()
	if (Time.get_ticks_usec() - started_usec) / 1e6 > TIMEOUT_S:
		_fail("the trees had not arrived at stop %d: %s" % [stop, stats])
		return true
	if stats["pending_placements"] > 0:
		settled = 0
		return false
	settled += 1
	if settled < 10:
		return false
	var points := _points()
	if points < 0 or stats["placed_instances"] != points:
		if settled < 300:
			return false
		_fail("%d trees drawn for %d points at stop %d" % [stats["placed_instances"], points, stop])
		return true
	# The most blocks of 8 chunks that the chunks in reach touch along an axis.
	var across := ceili((2 * RADII[stop] + 1) / 8.0) + 1
	if points == 0 or stats["placed_draws"] > across * across:
		_fail("%d trees in %d draws" % [points, stats["placed_draws"]])
		return true
	if DisplayServer.get_name() != "headless" and not _shrinks():
		return true
	print("verify_blocks: stop %d: %d trees in %d draws" % [stop, points, stats["placed_draws"]])
	stop += 1
	if stop == STOPS.size():
		quit(0)
		return true
	_go()
	return false

## Whether the trees cover less where they shrink and nothing beyond, failing the check if not.
func _shrinks() -> bool:
	var picture := root.get_viewport().get_texture().get_image()
	var near := _covered(picture, 0.3, 0.7)
	var shrinking := _covered(picture, 0.86, 0.9)
	var beyond := _covered(picture, 1.0, 1.2)
	print("verify_blocks: trees cover %.3f near, %.3f where they shrink, %.3f beyond" % [near, shrinking, beyond])
	if near == 0.0 or shrinking == 0.0 or shrinking > near * 0.5 or beyond > 0.0:
		_fail("the trees do not shrink into the ground where their stage ends")
		return false
	return true

## The share of the picture trees cover between two distances from its middle, in reaches.
func _covered(picture: Image, from: float, to: float) -> float:
	var middle := Vector2(picture.get_size()) / 2.0
	var reach := picture.get_height() / 2.5
	var covered := 0
	var seen := 0
	for y in picture.get_height():
		for x in picture.get_width():
			var distance := Vector2(x + 0.5, y + 0.5).distance_to(middle) / reach
			if distance < from or distance >= to:
				continue
			seen += 1
			if picture.get_pixel(x, y).get_luminance() > 0.1:
				covered += 1
	return float(covered) / seen

func _fail(reason: String) -> void:
	printerr("verify_blocks: " + reason)
	quit(1)
