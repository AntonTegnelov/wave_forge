## Follows a player across a far ground of three levels and checks every place out to the last one's
## reach is under exactly one of them, wherever the player stands.
##
## Run by `../verify.sh` after `verify_far.gd`. Levels without a ground material to move them onto
## each other, without a stage to colour each, or with a radius that leaves no room between two, are
## warned of and refused.
extends SceneTree

const Levels := preload("res://far_levels.gd")
const TIMEOUT_S := 120.0
## Where the player goes, in lattice chunks: a few steps, across the first level's edge, and far away.
const STOPS := [Vector2i(0, 0), Vector2i(3, 1), Vector2i(20, -9), Vector2i(-150, 90)]

var world: Node
var at := 0
var started_usec := 0

func _initialize() -> void:
	var refused := [
		["ground_material_stage", "", "needs ground_material_stage"],
		["far_ground_coarser_material_stages", PackedStringArray(["farther_surface"]), "each level needs one of either"],
		["far_ground_coarser_stages", PackedStringArray(["farthest", "farther"]), "is no Rules stage of the pack at its level's scale"],
	]
	for case: Array in refused:
		var wrong: Node = Levels.world()
		wrong.set(case[0], case[1])
		if not _refuses(wrong, case[2]):
			return
	var short: Node = Levels.world()
	var radii: Dictionary[StringName, int] = short.target_radii
	radii[&"farther"] = 50
	radii[&"farther_surface"] = 50
	short.target_radii = radii
	if not _refuses(short, "the level of scale 8 needs a radius of at least 65"):
		return
	var planet: Node = Levels.world()
	planet.planet_radius = 1000000.0
	planet.ground_material_stage = ""
	if not _refuses(planet, "planet_radius needs ground_material_stage"):
		return
	for case: Array in [
		["canopy_stage", "far_surface", "needs canopy_stage to be a Scatter stage"],
		["canopy_heights", {"meadow": 3.0}, "canopy_heights names \"meadow\""],
	]:
		var wood: Node = Levels.world()
		Levels.grow_forest(wood, Levels.RADIUS)
		wood.set(case[0], case[1] if case[1] is String else Dictionary(case[1], TYPE_STRING_NAME, &"", null, TYPE_FLOAT, &"", null))
		if not _refuses(wood, case[2]):
			return
	world = Levels.world()
	# The trees hold the heights under them, so near ground has to end by its own radius.
	Levels.grow_forest(world, 3 * Levels.RADIUS)
	root.add_child(world)
	if not world.start():
		_fail("the stages did not start")
		return
	_go()

## Whether `wrong` warns of `reason` and does not start, failing the check if not.
func _refuses(wrong: Node, reason: String) -> bool:
	root.add_child(wrong)
	var warned := " ".join(wrong.configuration_warnings())
	if not warned.contains(reason):
		_fail("no warning that it %s: %s" % [reason, warned])
		return false
	if wrong.start():
		_fail("the node started though it %s" % reason)
		return false
	wrong.free()
	return true

func _go() -> void:
	var stop: Vector2i = STOPS[at]
	world.follow(Vector3(stop.x + 0.5, 0, stop.y + 0.5) * Levels.CELLS)
	started_usec = Time.get_ticks_usec()

func _process(_delta: float) -> bool:
	if world == null:
		return true
	if (Time.get_ticks_usec() - started_usec) / 1e6 > TIMEOUT_S:
		_fail("around %s, %s: %s" % [STOPS[at], Levels.wrong_cover(world, STOPS[at]), world.stats()])
		return true
	if not Levels.settled(world, STOPS[at]):
		return false
	at += 1
	if at < STOPS.size():
		_go()
		return false
	var counts := range(Levels.SCALES.size()).map(func(level: int) -> int: return world.far_ground_level_chunks(level).size())
	print("verify_far_levels: every chunk out to %d is under one of 3 levels at %d places, %s far grounds in them at the last" % [Levels.REACHES[-1], STOPS.size(), counts])
	quit(0)
	return true

func _fail(reason: String) -> void:
	printerr("verify_far_levels: ", reason)
	quit(1)
