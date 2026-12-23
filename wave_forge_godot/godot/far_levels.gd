## The world of the far levels checks (`far_levels.world.ron`): near ground, then a far ground of
## three levels at scales of 4, 8 and 32, each drawn as far as its radius less a chunk of its own and
## one of the next level's.

const CELLS := 8
const RADIUS := 3
const SCALES := [4, 8, 32]
## Each level's radius in `target_radii`, and how far that has it drawn.
const RADII := [28, 72, 232]
const REACHES := [16, 32, 200]
const HEIGHTS := ["far", "farther", "farthest"]
const SURFACES := ["far_surface", "farther_surface", "farthest_surface"]

static func world() -> Node:
	var node: Node = ClassDB.instantiate("WaveForgeStages")
	node.pack_file = "res://far_levels.world.ron"
	node.targets = PackedStringArray(["height", "surface"] + HEIGHTS + SURFACES)
	var radii: Dictionary[StringName, int] = {}
	for level in SCALES.size():
		radii[StringName(HEIGHTS[level])] = RADII[level]
		radii[StringName(SURFACES[level])] = RADII[level]
	node.target_radii = radii
	node.seed = 3
	node.chunk_cells = Vector3i(CELLS, CELLS, CELLS)
	node.view_radius = RADIUS
	node.collider_radius = -1
	node.ground_stage = "height"
	node.ground_material_stage = "surface"
	node.far_ground_stage = HEIGHTS[0]
	node.far_ground_material_stage = SURFACES[0]
	node.far_ground_coarser_stages = PackedStringArray(HEIGHTS.slice(1))
	node.far_ground_coarser_material_stages = PackedStringArray(SURFACES.slice(1))
	return node

## Whether everything `node` was asked for around the lattice chunk `focus` is drawn.
static func settled(node: Node, focus: Vector2i) -> bool:
	var stats: Dictionary = node.stats()
	if stats["pending_grounds"] > 0 or stats["pending_far_grounds"] > 0:
		return false
	return wrong_cover(node, focus).is_empty()

## Why the lattice chunks around `focus` are not each under exactly one chunk of near ground or of one
## level, sampled out to the last level's reach, or near ground reaches past its radius; empty if
## neither.
static func wrong_cover(node: Node, focus: Vector2i) -> String:
	var near := {}
	for chunk: Vector3i in node.ground_chunks():
		near[Vector2i(chunk.x, chunk.y)] = true
		if maxi(absi(chunk.x - focus.x), absi(chunk.y - focus.y)) > RADIUS:
			return "near ground is drawn at %s, beyond its radius" % chunk
	var levels: Array[Dictionary] = []
	for level in SCALES.size():
		var drawn := {}
		for chunk: Vector3i in node.far_ground_level_chunks(level):
			drawn[Vector2i(chunk.x, chunk.y)] = true
		levels.append(drawn)
	var reach: int = REACHES[-1]
	for y in range(-reach, reach + 1, 3):
		for x in range(-reach, reach + 1, 3):
			var at := focus + Vector2i(x, y)
			var over := PackedInt32Array()
			for level in SCALES.size():
				if levels[level].has(Vector2i(floori(float(at.x) / SCALES[level]), floori(float(at.y) / SCALES[level]))):
					over.append(level)
			# The finest level's chunks leave out the near ground's.
			if near.has(at) and over.is_empty():
				continue
			if over.size() != 1:
				return "the chunk %s, %d from the focus, is under the levels %s" % [at, maxi(absi(x), absi(y)), over]
			if maxi(absi(x), absi(y)) <= REACHES[0] and over[0] != 0:
				return "the chunk %s, within the first level's reach, is under level %d" % [at, over[0]]
	return ""

## Has `node` grow trees on the high ground out to `radius` chunks, and their canopy, 12 m high, on the
## far ground from where they end. The trees have no scene, so they are not drawn.
static func grow_forest(node: Node, radius: int) -> void:
	node.targets += PackedStringArray(["trees"])
	var radii: Dictionary[StringName, int] = node.target_radii
	radii[&"trees"] = radius
	node.target_radii = radii
	var heights: Dictionary[StringName, float] = {&"high": 12.0}
	node.canopy_heights = heights
	node.canopy_stage = "trees"
