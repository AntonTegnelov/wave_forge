## What a far ground out to 71 km costs (developer tool; docs/research/measurements.md): nine levels,
## a column of 8 m near the player and of 2 048 m at the end, each reaching 35 of its columns.
##
## Run with a display: `godot --path . --script measure_far_levels.gd`. It times how long the world
## takes to stand from nothing, then flies over it at 30 m/s for `SECONDS` with vsync off, and prints
## the frame times, the node's own time a frame, the GPU's time and the primitives, and how many
## chunks each level draws. It saves a picture from the end of the flight.
extends SceneTree

const Look := preload("res://reference_look.gd")
const CELLS := 8
const LEVELS := 9
const SPEED := 30.0
const SECONDS := 30.0
const TIMEOUT_S := 240.0

var world: Node
var camera: Camera3D
var started_usec := 0
var flying := false
var flown := 0.0
var frames := PackedFloat32Array()
var node_ms := PackedFloat32Array()
var gpu_ms := PackedFloat32Array()

func _initialize() -> void:
	var scene := Node3D.new()
	root.add_child(scene)
	Look.add_to(scene)
	scene.get_child(0).get_node("WorldEnvironment").environment.fog_density = 0.00001
	world = ClassDB.instantiate("WaveForgeStages")
	world.pack_file = "res://far_50km.world.ron"
	var targets := PackedStringArray(["height", "height_surface"])
	var radii: Dictionary[StringName, int] = {}
	var coarser := PackedStringArray()
	var coarser_surfaces := PackedStringArray()
	for level in LEVELS:
		var name := "far%d" % (CELLS << level)
		for stage: String in [name, name + "_surface"]:
			targets.append(stage)
			# 35 columns out, and the chunk of its own and of the next level's it ends short of it.
			radii[StringName(stage)] = (35 + 8 + 16) << level
		if level > 0:
			coarser.append(name)
			coarser_surfaces.append(name + "_surface")
	world.targets = targets
	world.target_radii = radii
	world.chunk_cells = Vector3i(CELLS, CELLS, CELLS)
	world.view_radius = 6
	world.collider_radius = -1
	world.ground_stage = "height"
	world.ground_material_stage = "height_surface"
	world.ground_palette = PackedColorArray([Color(0.9, 0.92, 0.95), Color(0.4, 0.38, 0.36), Color(0.27, 0.36, 0.16)])
	world.far_ground_stage = "far8"
	world.far_ground_material_stage = "far8_surface"
	world.far_ground_coarser_stages = coarser
	world.far_ground_coarser_material_stages = coarser_surfaces
	scene.add_child(world)
	camera = Camera3D.new()
	camera.far = 90000.0
	camera.near = 0.5
	scene.add_child(camera)
	if not world.start():
		quit(1)
		return
	started_usec = Time.get_ticks_usec()
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	Engine.max_fps = 0
	RenderingServer.viewport_set_measure_render_time(root.get_viewport_rid(), true)

func _process(delta: float) -> bool:
	if (Time.get_ticks_usec() - started_usec) / 1e6 > TIMEOUT_S:
		printerr("measure_far_levels: timed out: ", world.stats())
		quit(1)
		return true
	var at := Vector3(4, 0, 4) + Vector3(1, 0, -1).normalized() * flown
	world.follow(at)
	var ground: float = world.ground_height(at)
	at.y = maxf(camera.position.y, 0.0) if is_nan(ground) else lerpf(camera.position.y, ground + 150.0, 0.02 if flying else 1.0)
	camera.look_at_from_position(at, at + Vector3(1, -0.08, -1))
	var stats: Dictionary = world.stats()
	if not flying:
		var last: int = world.far_ground_level_chunks(LEVELS - 1).size()
		if stats["pending_far_grounds"] > 0 or stats["pending_grounds"] > 0 or world.far_ground_chunks().is_empty() or last < 40:
			return false
		print("measure_far_levels: stands after %.2f s" % ((Time.get_ticks_usec() - started_usec) / 1e6))
		flying = true
		return false
	flown += SPEED * delta
	frames.append(delta * 1000.0)
	node_ms.append(stats["last_frame_ms"])
	gpu_ms.append(RenderingServer.viewport_get_measured_render_time_gpu(root.get_viewport_rid()))
	if flown < SPEED * SECONDS:
		return false
	var drawn := range(LEVELS).map(func(level: int) -> int: return world.far_ground_level_chunks(level).size())
	print("measure_far_levels: %d frames; frame %s ms; node %s ms; GPU %s ms (p50, p99, slowest); %d primitives in %d draws; chunks by level %s; %s, %s" % [
		frames.size(), _spread(frames), _spread(node_ms), _spread(gpu_ms),
		RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME),
		RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME),
		drawn, RenderingServer.get_video_adapter_name(), RenderingServer.get_current_rendering_method()])
	root.get_texture().get_image().save_png("user://far_50km.png")
	quit(0)
	return true

func _spread(values: PackedFloat32Array) -> String:
	var sorted := values.duplicate()
	sorted.sort()
	return "%.2f, %.2f, %.2f" % [sorted[sorted.size() / 2], sorted[int(sorted.size() * 0.99)], sorted[-1]]
