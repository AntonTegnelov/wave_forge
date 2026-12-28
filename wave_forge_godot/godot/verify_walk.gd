## N1: a scene of each preset, with no code, stands a world a player can walk.
##
## Run by `../verify.sh` after `verify_presets.gd`, which also fails if this prints an error or a
## warning. For each preset the plugin ships, in turn, the scene holds a sun, an environment, a
## WaveForgeStages node given the preset and the checks' own walker (`walker.tscn`, a stand-in for a
## game's player); nothing calls `follow`, so the node follows the walker's camera. The walker
## starts over the origin, or the nearest point to it on rings 4 units apart; with a sea, over land
## with a path of land on some heading, sampled before any chunk generates. The node warns
## of nothing; the walker stands on the ground once its body is there, faces the first of eight
## headings whose path is clear of the scattered trees and rocks, which block a player too, above
## the sea and of a slope it climbs, or else starts again at the next such point, and walks forward
## for three seconds, travelling at least half its speed's distance and never falling below the
## ground. A volume's ground there is its top, which caves run under, so on a volume the walker
## falls no more than FALL_LIMIT below where it started and ends on a floor.
extends SceneTree

const Presets := preload("res://addons/wave_forge/presets.gd")
const TIMEOUT_S := 90.0
const WALK_S := 3.0
## How far ahead a heading's path is checked, in units, a unit at a time: more than the walk must
## cover.
const PATH_UNITS := 8
## The most the path's height may change in a unit, which the walker climbs.
const STEEPEST := 0.8
## How near the path a scattered point may stand.
const CLEARANCE := 1.5
## How far below its start a walker on a volume may go: into a hollow, not through the world.
const FALL_LIMIT := 20.0

var presets := Presets.paths()
var preset := -1
var scene: Node3D
var stages: Node
var walker: CharacterBody3D
var started_usec := 0
var walk_usec := 0
var from := Vector3.ZERO
var lowest := INF
var placed := false
## The points the walker may start over, nearest the origin first, and the one it is trying. One is
## sampled for land only when its turn comes, since most presets start at the first.
var starts := _rings()
var start := 0
## Whether the last look for a clear heading met ground not built yet, so it looks again.
var unbuilt := false

func _initialize() -> void:
	_next()

## Frees the last preset's scene and builds the next one's; quits when every preset has walked.
func _next() -> void:
	if scene != null:
		scene.free()
	preset += 1
	if preset == presets.size():
		print("verify_walk: every preset (%d) walked with no code" % presets.size())
		quit(0)
		return
	scene = Node3D.new()
	scene.add_child(DirectionalLight3D.new())
	scene.add_child(WorldEnvironment.new())
	stages = ClassDB.instantiate("WaveForgeStages")
	var settings := Presets.settings(presets[preset])
	for property: String in settings:
		stages.set(property, settings[property])
	scene.add_child(stages)
	walker = (load("res://walker.tscn") as PackedScene).instantiate()
	scene.add_child(walker)
	root.add_child(scene)
	start = 0
	placed = false
	walk_usec = 0
	lowest = INF
	started_usec = Time.get_ticks_usec()

func _process(_delta: float) -> bool:
	if preset == presets.size():
		return true
	var name := presets[preset].get_file().get_basename()
	if (Time.get_ticks_usec() - started_usec) / 1e6 > TIMEOUT_S:
		return _fail("%s: the walker did not stand and walk within %.0f s: standing %s, %s" % [name, TIMEOUT_S, walker.standing(), stages.stats()])
	if stages.stage_names().is_empty():
		return false
	if not placed:
		if not _find_start():
			return _fail("%s: no point within 200 units of the origin has land and a clear, walkable heading" % name)
		walker.position = starts[start] + Vector3(0, 20, 0)
		placed = true
		return false
	if not walker.standing():
		return false
	if walk_usec == 0:
		var warned: PackedStringArray = stages.configuration_warnings()
		if not warned.is_empty():
			return _fail("%s: the scene warns: %s" % [name, warned])
		var heading = _clear_heading()
		if heading == null and unbuilt:
			return false
		if heading == null:
			# A fresh walker, which stands again where it is put.
			start += 1
			walker.free()
			walker = (load("res://walker.tscn") as PackedScene).instantiate()
			scene.add_child(walker)
			placed = false
			return false
		walker.rotation.y = heading
		from = walker.global_position
		walk_usec = Time.get_ticks_usec()
		Input.action_press("wave_forge_forward")
		return false
	if String(stages.ground_stage).is_empty():
		lowest = minf(lowest, walker.global_position.y - from.y + FALL_LIMIT)
	else:
		var ground: float = stages.ground_height(walker.global_position)
		if not is_nan(ground):
			lowest = minf(lowest, walker.global_position.y - ground)
	if (Time.get_ticks_usec() - walk_usec) / 1e6 < WALK_S:
		return false
	Input.action_release("wave_forge_forward")
	var travelled := Vector2(walker.global_position.x - from.x, walker.global_position.z - from.z).length()
	if travelled < walker.speed * WALK_S * 0.5:
		return _fail("%s: the walker travelled %.1f units in %.0f s" % [name, travelled, WALK_S])
	if lowest < -0.5:
		return _fail("%s: the walker fell %.2f units below the ground, or below its limit on a volume" % [name, -lowest])
	if not walker.is_on_floor():
		return _fail("%s: the walker ended its walk on no floor" % name)
	print("verify_walk: %s with the walker, with no code: the node followed the walker's camera, the walker stood on the ground and walked %.1f units in %.0f s, never below it" % [name, travelled, WALK_S])
	_next()
	return false

## The origin and points on rings 4 units apart around it, out to 200 units.
func _rings() -> Array[Vector3]:
	var points: Array[Vector3] = [Vector3.ZERO]
	for ring in range(1, 50):
		for step in range(0, 8 * ring):
			var angle := TAU * step / (8 * ring)
			points.append(Vector3(cos(angle) * ring * 4.0, 0, sin(angle) * ring * 4.0))
	return points

## Moves `start` on to the first point from it that the walker may start over: any, or with a sea,
## one on land with a path of land. False if none is left.
func _find_start() -> bool:
	var ground := String(stages.ground_stage)
	var sea := not String(stages.water_stage).is_empty()
	while start < starts.size() and sea and not _land_path(ground, starts[start]):
		start += 1
	return start < starts.size()

## Whether `at` is land with land every unit along PATH_UNITS on one of the eight headings.
func _land_path(ground: String, at: Vector3) -> bool:
	for turn in 8:
		var angle := TAU * turn / 8.0
		var ahead := Vector3(-sin(angle), 0, -cos(angle))
		var land := true
		for unit in range(0, PATH_UNITS + 1):
			if stages.sample(ground, at + ahead * unit) <= 2.0:
				land = false
				break
		if land:
			return true
	return false

## The first of eight turns about +Y, from none, that faces the walker, walking along its -z, down
## a path of PATH_UNITS with no scattered point within CLEARANCE, its ground above the sea, if the
## preset has water, and changing at most STEEPEST a unit; null if none does, with `unbuilt` set if
## one met ground not built yet.
func _clear_heading() -> Variant:
	unbuilt = false
	var points := _points_near(walker.global_position)
	for turn in 8:
		var angle := TAU * turn / 8.0
		var ahead := Vector3(-sin(angle), 0, -cos(angle))
		var last: float = stages.ground_height(walker.global_position)
		var clear := true
		for unit in range(1, PATH_UNITS + 1):
			var at := walker.global_position + ahead * unit
			var height: float = stages.ground_height(at)
			if is_nan(height):
				unbuilt = true
				clear = false
				break
			var sea := not String(stages.water_stage).is_empty() and height < 0.5
			if sea or absf(height - last) > STEEPEST:
				clear = false
				break
			last = height
			for point: Vector2 in points:
				if point.distance_to(Vector2(at.x, at.z)) < CLEARANCE:
					clear = false
					break
			if not clear:
				break
		if clear:
			return angle
	return null

## The scattered points of every target in the chunks around `position`, on the ground plane.
func _points_near(position: Vector3) -> Array[Vector2]:
	var size := Vector2(stages.chunk_cells.x * stages.cell_size.x, stages.chunk_cells.y * stages.cell_size.z)
	var centre := Vector2i(floori(position.x / size.x), floori(position.z / size.y))
	var found: Array[Vector2] = []
	for target: String in stages.targets:
		for dy in range(-1, 2):
			for dx in range(-1, 2):
				for point_set: Dictionary in stages.point_sets(target, Vector3i(centre.x + dx, centre.y + dy, 0)):
					var transforms: PackedFloat32Array = point_set["transforms"]
					for at in range(0, transforms.size(), 12):
						found.append(Vector2(transforms[at + 3], transforms[at + 11]))
	return found

func _fail(message: String) -> bool:
	printerr("verify_walk: " + message)
	quit(1)
	return true
