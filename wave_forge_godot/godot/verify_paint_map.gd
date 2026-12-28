## Paints a Painted stage's map with strokes, as the editor plugin's map brush does.
##
## Run by `../verify.sh` after `verify_painted.gd`. The pack has a bound and no map, so the first
## stroke makes one of the bound's size in the colour of the stage's `otherwise`, sea, and paints
## forest along y = 3 cells: the columns within the brush's reach of the stroke turn forest in the
## chunks, the others stay sea, and `paintings` holds the map in the legend's exact colours. A
## category the legend does not name is refused. A sea stroke over the same path takes the forest
## away, and setting `paintings` back to what it was before it, as an undo does, brings the forest
## back. A second node given the painted `paintings` before it starts has the forest from its
## start, and taking its map away, as undoing a map's first stroke does, starts it again without
## one, which its Painted stage reports.
extends SceneTree

const CELLS := 8
const TIMEOUT_S := 30.0
const STROKE := [Vector3(1, 0, 3), Vector3(15, 0, 3)]
## The stroke's reach, in cells: the columns whose centres lie within it of y = 3.
const RADIUS := 2.0

var world: Node
var ready := {}
var started_usec := 0
var phase := "painted"
var painted: Dictionary
## Whether the world was started again without its map, whose Painted stage then fails.
var expect_failure := false

func _initialize() -> void:
	world = _world()
	if not world.start():
		_fail("the stages did not start")
		return
	if world.paint_map("biome", "lava", RADIUS, PackedVector3Array(STROKE)):
		_fail("a category the legend does not name was painted")
		return
	print("verify_paint_map: a category the legend does not name is refused")
	if not world.paint_map("biome", "forest", RADIUS, PackedVector3Array(STROKE)):
		_fail("the stroke was refused")
		return
	painted = world.paintings
	var image: Image = painted["map"]
	if image.get_size() != Vector2i(8, 8):
		_fail("the map is %s pixels, not the bound's 8 by 8" % image.get_size())
		return
	for y in 8:
		for x in 8:
			var colour := image.get_pixel(x, y)
			if colour != Color8(0, 128, 0) and colour != Color8(0, 0, 255):
				_fail("pixel %d %d is %s, which the legend does not name" % [x, y, colour])
				return
	print("verify_paint_map: the stroke made the bound's map in the legend's colours")
	world.follow(Vector3(8, 0, 8))
	started_usec = Time.get_ticks_usec()

func _world() -> Node:
	var node: Node = ClassDB.instantiate("WaveForgeStages")
	node.pack_file = "res://paint_map.world.ron"
	node.targets = PackedStringArray(["biome"])
	node.seed = 1
	node.chunk_cells = Vector3i(CELLS, CELLS, CELLS)
	node.view_radius = 1
	node.collider_radius = -1
	root.add_child(node)
	node.stage_ready.connect(func(stage: String, chunk: Vector3i) -> void: ready[[node, chunk]] = true)
	node.generation_failed.connect(_failed)
	return node

## Whether every column of the bound's four chunks has arrived in `node` and is forest where it
## lies within the stroke's reach, if `forest`, and sea everywhere else.
func _holds(node: Node, forest: bool) -> bool:
	var names: PackedStringArray = node.category_names("biome")
	for chunk: Vector3i in [Vector3i(0, 0, 0), Vector3i(1, 0, 0), Vector3i(0, 1, 0), Vector3i(1, 1, 0)]:
		var values: PackedByteArray = node.categories("biome", chunk)
		if not ready.has([node, chunk]) or values.is_empty():
			return false
		for index in values.size():
			var y: int = chunk.y * CELLS + index / CELLS
			# A column takes its pixel's category, two cells a pixel; the pixel's centre is
			# painted when it lies within the radius, in pixels, of the stroke at y = 1.5 pixels.
			var pixel_centre := floorf(y / 2.0) + 0.5
			var reached := forest and absf(pixel_centre - 1.5) <= RADIUS / 2.0
			if names[values[index]] != ("forest" if reached else "sea"):
				return false
	return true

func _process(_delta: float) -> bool:
	var waited := (Time.get_ticks_usec() - started_usec) / 1e6
	if started_usec > 0 and waited > TIMEOUT_S:
		_fail("%s: the chunks had not arrived as painted after %.0f s" % [phase, waited])
		return true
	match phase:
		"painted":
			if not _holds(world, true):
				return false
			print("verify_paint_map: the columns within the stroke's reach are forest, the others sea")
			phase = "erased"
			ready.clear()
			if not world.paint_map("biome", "sea", RADIUS, PackedVector3Array(STROKE)):
				_fail("the sea stroke was refused")
				return true
			started_usec = Time.get_ticks_usec()
		"erased":
			if not _holds(world, false):
				return false
			print("verify_paint_map: a sea stroke over the path took the forest away")
			phase = "undone"
			ready.clear()
			world.paintings = painted
			started_usec = Time.get_ticks_usec()
		"undone":
			if not _holds(world, true):
				return false
			print("verify_paint_map: setting paintings back to before the sea stroke brought the forest back")
			phase = "saved"
			ready.clear()
			world.queue_free()
			world = _world()
			world.paintings = painted
			if not world.start():
				_fail("a node given the painted map did not start")
				return true
			world.follow(Vector3(8, 0, 8))
			started_usec = Time.get_ticks_usec()
		"saved":
			if not _holds(world, true):
				return false
			print("verify_paint_map: a node given the painted map has the forest from its start")
			phase = "taken"
			expect_failure = true
			world.paintings = {}
			world.follow(Vector3(8, 0, 8))
			started_usec = Time.get_ticks_usec()
		"taken":
			return false
	return false

## A generation failure fails the check, unless the world was started again without its map,
## when it is the one that says so.
func _failed(reason: String) -> void:
	if not expect_failure:
		_fail(reason)
		return
	if not reason.contains("map"):
		_fail("the world without its map failed for another reason: " + reason)
		return
	print("verify_paint_map: taking the map away started the world again without it")
	quit(0)

func _fail(message: String) -> void:
	printerr("verify_paint_map: " + message)
	quit(1)
