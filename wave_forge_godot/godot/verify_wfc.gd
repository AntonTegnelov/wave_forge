## Lays out rooms with a Wfc stage from a template image and checks every window of a region is one
## of the template's.
##
## Run by `../verify.sh` after `verify_painted.gd`. This is the path a game takes for stories G4 and
## G5: `learn_module_set` learns a module set from an image as WFC's overlapping model does, the
## text is saved to a file `rules_files` names, and the pack's Wfc stage solves it a region at a
## time on the node's town solver, its legend naming each colour. The stage is also the ground's
## material stage, which the node takes.
extends SceneTree

const CELLS := 8
const TIMEOUT_S := 60.0
const RULES := "user://verify_wfc_rooms.ron"
## Rooms of floor (1) in walls (0), with doors between them: a template that tiles.
const ROOMS := [
	0, 0, 0, 0, 0, 0, 0, 0,
	0, 1, 1, 1, 0, 1, 1, 0,
	0, 1, 1, 1, 1, 1, 1, 0,
	0, 1, 1, 1, 0, 1, 1, 0,
	0, 0, 1, 0, 0, 0, 0, 0,
	0, 1, 1, 0, 1, 1, 1, 0,
	0, 1, 1, 1, 1, 1, 1, 0,
	0, 0, 0, 0, 0, 0, 0, 0,
]
## The chunks of the region at the origin, two chunks a side.
const REGION := [Vector3i(0, 0, 0), Vector3i(1, 0, 0), Vector3i(0, 1, 0), Vector3i(1, 1, 0)]

var world: Node
var started_usec := 0

func _initialize() -> void:
	var image := Image.create_empty(8, 8, false, Image.FORMAT_RGBA8)
	for i in ROOMS.size():
		image.set_pixel(i % 8, i / 8, Color.WHITE if ROOMS[i] == 1 else Color.BLACK)
	var text: String = ClassDB.class_call_static("WaveForgeWorld", "learn_module_set", image, 2, true)
	if text.is_empty():
		_fail("the template was not learnt")
		return
	var file := FileAccess.open(RULES, FileAccess.WRITE)
	file.store_string(text)
	file.close()
	world = ClassDB.instantiate("WaveForgeStages")
	world.pack_file = "res://wfc.world.ron"
	world.rules_files = {"rooms": RULES}
	world.targets = PackedStringArray(["rooms", "height"])
	world.ground_stage = "height"
	world.ground_material_stage = "rooms"
	world.seed = 3
	world.chunk_cells = Vector3i(CELLS, CELLS, CELLS)
	world.view_radius = 1
	world.collider_radius = -1
	root.add_child(world)
	world.generation_failed.connect(func(reason: String) -> void: _fail(reason))
	if not world.start():
		_fail("the stages did not start")
		return
	world.follow(Vector3(4, 0, 4))
	started_usec = Time.get_ticks_usec()

func _process(_delta: float) -> bool:
	var waited := (Time.get_ticks_usec() - started_usec) / 1e6
	if waited > TIMEOUT_S:
		_fail("the region's rooms had not arrived after %.0f s" % waited)
		return true
	for chunk: Vector3i in REGION:
		if world.categories("rooms", chunk).is_empty():
			return false
	var plane := _plane()
	var windows := _template_windows()
	var side := 2 * CELLS
	for y in side - 1:
		for x in side - 1:
			var window := [plane[y * side + x], plane[y * side + x + 1],
				plane[(y + 1) * side + x], plane[(y + 1) * side + x + 1]]
			if not windows.has(window):
				_fail("window %s at (%d, %d) is none of the template's" % [window, x, y])
				return true
	print("verify_wfc: every window of a region laid out by the Wfc stage is one of the template's")
	quit(0)
	return true

## The region's columns as the template's values, 1 for floor, row by row with x fastest.
func _plane() -> Array:
	var names: PackedStringArray = world.category_names("rooms")
	var side := 2 * CELLS
	var plane := []
	plane.resize(side * side)
	for chunk: Vector3i in REGION:
		var values: PackedByteArray = world.categories("rooms", chunk)
		for i in values.size():
			var x := chunk.x * CELLS + i % CELLS
			var y := chunk.y * CELLS + i / CELLS
			plane[y * side + x] = 1 if names[values[i]] == "floor" else 0
	return plane

## Every two by two window of the template, wrapping across its edges.
func _template_windows() -> Dictionary:
	var windows := {}
	for y in 8:
		for x in 8:
			var at := func(dx: int, dy: int) -> int: return ROOMS[(y + dy) % 8 * 8 + (x + dx) % 8]
			windows[[at.call(0, 0), at.call(1, 0), at.call(0, 1), at.call(1, 1)]] = true
	return windows

func _fail(message: String) -> void:
	printerr("verify_wfc: " + message)
	quit(1)
