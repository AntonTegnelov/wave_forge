## Gives the nature kit's meshes their levels of detail, which Godot draws by how large an error is
## on screen, so a tree far away costs a fraction of its triangles.
##
## Trunks, boughs and rocks are simplified as Godot's importer does it. Leaves are loose cards, which
## a simplifier only deletes, leaving a bare tree: each of their levels keeps half the cards of the
## one before and enlarges them, so the crown covers what it did, each moved toward the crown's middle
## by as much as it grew, so the crown keeps its outline. The cards kept are spread over the crown by a
## hash of their number. A crown of a few large cards, a pine's boughs, would lose its
## shape that way, and keeps them all.
##
## Run from `wave_forge_godot/godot` after `make_nature_kit.gd`, whose meshes it rewrites:
## `godot --headless --path . --script tools/level_nature_kit.gd`. It refuses meshes that have
## levels already.
extends SceneTree

const NATURE := "res://addons/wave_forge/nature"
## The error of each level of leaves, in metres: a card gone or a larger one in its place. Godot
## draws a level once its error is under a pixel, which on a 1080p screen is from about 55, 110 and
## 280 metres on.
const LEAF_ERRORS := [0.08, 0.16, 0.4]
## The fewest cards a crown has for some of them to stand for the others.
const MANY_CARDS := 300
## The most triangles a part of a surface has, on average, for it to be loose cards.
const CARD_TRIANGLES := 8
## The simplifier's angles, as Godot's importer has them by default.
const NORMAL_MERGE := 60.0
const NORMAL_SPLIT := 25.0

func _initialize() -> void:
	for file in DirAccess.get_files_at(NATURE):
		if file.get_extension() == "res" and not _level(NATURE.path_join(file)):
			return
	quit()

## Rewrites the mesh at `path` with its levels.
func _level(path: String) -> bool:
	var mesh: ArrayMesh = load(path)
	var levelled := ArrayMesh.new()
	var report := []
	for surface in mesh.get_surface_count():
		if not RenderingServer.mesh_get_surface(mesh.get_rid(), surface).get("lods", []).is_empty():
			return _fail("%s has levels already" % path)
		var arrays := mesh.surface_get_arrays(surface)
		var parts := _parts(arrays)
		var triangles: int = arrays[Mesh.ARRAY_INDEX].size() / 3
		var cards := triangles <= parts.size() * CARD_TRIANGLES
		var levels := {}
		if not cards:
			levels = _simplified(arrays)
		elif parts.size() >= MANY_CARDS:
			levels = _thinned(arrays, parts)
		levelled.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], levels)
		levelled.surface_set_material(surface, mesh.surface_get_material(surface))
		var counts := levels.values().map(func(indices: PackedInt32Array) -> int: return indices.size() / 3)
		report.append("%d %s" % [triangles, counts])
	if ResourceSaver.save(levelled, path, ResourceSaver.FLAG_COMPRESS) != OK:
		return _fail("%s could not be saved" % path)
	print("level_nature_kit: %s: %s" % [path.get_file(), ", ".join(report)])
	return true

## The levels Godot's importer would make of a surface: the triangles left by the error they make.
func _simplified(arrays: Array) -> Dictionary:
	var importer := ImporterMesh.new()
	importer.add_surface(Mesh.PRIMITIVE_TRIANGLES, arrays)
	importer.generate_lods(NORMAL_MERGE, NORMAL_SPLIT, [])
	var levels := {}
	for level in importer.get_surface_lod_count(0):
		levels[importer.get_surface_lod_size(0, level)] = importer.get_surface_lod_indices(0, level)
	return levels

## The levels of a surface of loose cards, `parts`, whose enlarged cards are added to `arrays`.
func _thinned(arrays: Array, parts: Array) -> Dictionary:
	parts.sort_custom(func(a: PackedInt32Array, b: PackedInt32Array) -> bool: return hash(a[0]) < hash(b[0]))
	var levels := {}
	var crown := _bounds(arrays[Mesh.ARRAY_VERTEX]).get_center()
	var kept := parts.size()
	for error: float in LEAF_ERRORS:
		kept = ceili(kept / 2.0)
		var larger := sqrt(float(parts.size()) / kept)
		var indices := PackedInt32Array()
		for part: PackedInt32Array in parts.slice(0, kept):
			indices.append_array(_enlarged(arrays, part, larger, crown))
		levels[error] = indices
	return levels

## Adds the vertices of `part` to `arrays`, `larger` times as far from its middle, which moves toward
## `crown` by as much as they do from it, and returns the part's triangles of them.
func _enlarged(arrays: Array, part: PackedInt32Array, larger: float, crown: Vector3) -> PackedInt32Array:
	var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var before := vertices.size()
	var added := {}
	var middle := Vector3.ZERO
	for index in part:
		if not added.has(index):
			added[index] = before + added.size()
			middle += vertices[index]
	middle /= added.size()
	var radius := 0.0
	for index: int in added:
		radius = maxf(radius, middle.distance_to(vertices[index]))
	var placed := middle.move_toward(crown, (larger - 1.0) * radius)
	for kind in arrays.size():
		if arrays[kind] == null or kind == Mesh.ARRAY_INDEX:
			continue
		var values: Variant = arrays[kind]
		var each: int = values.size() / before
		for index: int in added:
			for k in each:
				var value: Variant = values[index * each + k]
				values.append(placed + (value - middle) * larger if kind == Mesh.ARRAY_VERTEX else value)
		arrays[kind] = values
	var indices := PackedInt32Array()
	for index in part:
		indices.append(added[index])
	return indices

func _bounds(vertices: PackedVector3Array) -> AABB:
	var bounds := AABB(vertices[0], Vector3.ZERO)
	for vertex in vertices:
		bounds = bounds.expand(vertex)
	return bounds

## The triangles of each connected part of a surface.
func _parts(arrays: Array) -> Array:
	var indices: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
	var parent := PackedInt32Array(range(arrays[Mesh.ARRAY_VERTEX].size()))
	for i in range(0, indices.size(), 3):
		for k in [1, 2]:
			parent[_root(parent, indices[i + k])] = _root(parent, indices[i])
	var parts := {}
	for index in indices:
		parts.get_or_add(_root(parent, index), []).append(index)
	return parts.values().map(func(part: Array) -> PackedInt32Array: return PackedInt32Array(part))

func _root(parent: PackedInt32Array, index: int) -> int:
	while parent[index] != index:
		index = parent[index]
	return index

func _fail(message: String) -> bool:
	printerr("level_nature_kit: " + message)
	quit(1)
	return false
