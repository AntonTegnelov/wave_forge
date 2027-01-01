## How long the islands preset's 3 by 3 preview takes to show a changed parameter, for P6
## (docs/product/user-stories.md, docs/guides/measuring.md). Run with a display
## and the renderer to measure, or headless:
##     godot --path . --rendering-driver vulkan --script measure_preview.gd -- --out results.txt
## It instances the addon's `presets/islands.tscn` at a view of one chunk around the origin, its
## near stages alone, P6's 3 by 3 preview; with `--far` its far ground too, out to about 1 km as the
## preset has it, which is what the editor's preview of the preset generates. Once everything has
## generated it changes each of the preset's parameters five times, between
## two values in its range, through `update_params`, as the inspector's sliders do. A change is
## shown once every chunk it dropped is generated again and nothing it changed waits to be drawn: no
## ground, volume or far ground to build and no placement to make. It prints
## one line per parameter of `key=value` fields: whether the far ground was there, the parameter, the
## chunks a change dropped, and the
## milliseconds until it was shown at the median and at most; appended to `--out` as well when it
## is given. `arrived_ms` is the median until the last dropped chunk had arrived, the rest being
## drawing, and `stages` the milliseconds the costliest stages took per change, over every thread.
## `--threads` generates on that many, where the default is every core, as in the editor.
extends SceneTree

const Generated := preload("res://generated.gd")
const TIMEOUT_S := 300.0
## Frames everything has to stay generated for before the first change.
const SETTLE := 30
const CHANGES := 5
## Each parameter's two values, both in its range.
const VALUES := {"land": [0.45, 0.6], "roughness": [0.4, 0.7], "trees": [0.5, 0.8]}

var stages: Node
var out := ""
var far := false
var started_usec := 0
var settled := 0
var last := {}
## The parameter being changed, how many changes it has had, and when the last was made.
var param := ""
var changes := 0
var changed_usec := 0
## What the last change dropped, and what of that has arrived since.
var dropped := {}
var arrived := {}
var timings := {}
## The products generated so far, when the last of them arrived, and when nothing was left to draw.
var products := 0
var arrived_usec := 0
var shown_usec := 0
var was_drawing := false
## Each parameter's milliseconds until then, and what each stage had cost before its first change.
var arrivals := {}
var costs := {}
var stage_ms := {}
var threads := 0

func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	var i := 0
	while i < args.size():
		if args[i] == "--far":
			far = true
			i += 1
			continue
		if i + 1 >= args.size():
			_fail("%s needs a value" % args[i])
			return
		match args[i]:
			"--out": out = args[i + 1]
			"--threads": threads = args[i + 1].to_int()
			_:
				_fail("unknown option %s" % args[i])
				return
		i += 2
	stages = (load("res://addons/wave_forge/presets/islands.tscn") as PackedScene).instantiate()
	stages.follow_camera = false
	stages.view_radius = 1
	stages.collider_radius = -1
	stages.navigation_radius = -1
	# The editor's own default, which this run outside it has to ask for.
	stages.generation_threads = threads if threads > 0 else OS.get_processor_count()
	if not far:
		# The targets with a radius of their own are the far ground's.
		var near := PackedStringArray()
		for target: String in stages.targets:
			if not stages.target_radii.has(target):
				near.append(target)
		stages.targets = near
		var none: Dictionary[StringName, int] = {}
		stages.target_radii = none
		stages.far_ground_stage = ""
		stages.far_ground_material_stage = ""
		stages.far_ground_cavity_stage = ""
	stages.generation_failed.connect(func(reason: String) -> void: _fail(reason))
	stages.stage_dropped.connect(func(stage: String, chunk: Vector3i) -> void:
		if changed_usec > 0:
			dropped[[stage, chunk]] = true)
	stages.stage_ready.connect(func(stage: String, chunk: Vector3i) -> void:
		if changed_usec > 0:
			arrived[[stage, chunk]] = true)
	started_usec = Time.get_ticks_usec()

func _process(_delta: float) -> bool:
	# Added on the first frame, as a scene's node is, so it starts on ready.
	if not stages.is_inside_tree():
		root.add_child(stages)
		stages.follow(Vector3.ZERO)
		return false
	var now := Time.get_ticks_usec()
	if (now - started_usec) / 1e6 > TIMEOUT_S:
		_fail("the preview had not settled after %d s, changing %s" % [TIMEOUT_S, param])
		return true
	if changed_usec == 0:
		var stats: Dictionary = stages.stats()
		if not Generated.all_generated(stages, stats, last) or _drawing(stats):
			settled = 0
			return false
		settled += 1
		if settled < SETTLE:
			return false
		return _change()
	var stats: Dictionary = stages.stats()
	var made := 0
	for stage: String in stats["stages"]:
		made += stats["stages"][stage]["products"]
	if made != products:
		products = made
		arrived_usec = now
		shown_usec = now
	if _drawing(stats):
		was_drawing = true
		return false
	if was_drawing:
		was_drawing = false
		shown_usec = now
	# The signals of a change take frames of their own, which the picture does not wait for, so they
	# say that it is over and not when.
	if dropped.is_empty():
		return false
	for key: Array in dropped:
		if not arrived.has(key):
			return false
	arrivals[param].append((arrived_usec - changed_usec) / 1000.0)
	timings[param].append((shown_usec - changed_usec) / 1000.0)
	timings[param + " dropped"] = dropped.size()
	return _change()

## Whether anything that has arrived waits to be drawn.
func _drawing(stats: Dictionary) -> bool:
	return stats["pending_grounds"] > 0 or stats["pending_volumes"] > 0 or stats["pending_far_grounds"] > 0 or stats["pending_placements"] > 0

## Makes the next change, or reports and quits after the last; returns whether the run is over.
func _change() -> bool:
	if param == "" or changes == CHANGES:
		var now := _stage_costs()
		if param != "":
			for stage: String in now:
				now[stage] -= costs[stage]
			stage_ms[param] = now
		costs = _stage_costs()
		var names := VALUES.keys()
		var next := names.find(param) + 1
		if next == names.size():
			_report()
			quit(0)
			return true
		param = names[next]
		changes = 0
		timings[param] = PackedFloat64Array()
		arrivals[param] = PackedFloat64Array()
	changes += 1
	dropped.clear()
	arrived.clear()
	arrived_usec = 0
	shown_usec = 0
	changed_usec = Time.get_ticks_usec()
	var value: float = VALUES[param][changes % 2]
	if not stages.update_params({param: value}):
		_fail("%s = %s was refused" % [param, value])
		return true
	return false

## The milliseconds each stage has cost so far.
func _stage_costs() -> Dictionary:
	var out := {}
	var stats: Dictionary = stages.stats()["stages"]
	for stage: String in stats:
		out[stage] = stats[stage]["ms"]
	return out

## The four costliest stages of a change of `name`, each with its milliseconds.
func _costliest(name: String) -> String:
	var spent: Dictionary = stage_ms[name]
	var order := spent.keys()
	order.sort_custom(func(a: String, b: String) -> bool: return spent[a] > spent[b])
	return ",".join(order.slice(0, 4).map(func(stage: String) -> String: return "%s:%.0f" % [stage, spent[stage] / CHANGES]))

func _report() -> void:
	var lines := PackedStringArray()
	for name: String in VALUES:
		var sorted: PackedFloat64Array = timings[name].duplicate()
		sorted.sort()
		arrivals[name].sort()
		lines.append("measure_preview far=%s param=%s changes=%d dropped=%d p50_ms=%.1f max_ms=%.1f arrived_ms=%.1f stages=%s" % [
			far, name, sorted.size(), timings[name + " dropped"], sorted[sorted.size() / 2], sorted[sorted.size() - 1],
			arrivals[name][CHANGES / 2], _costliest(name)])
	for line in lines:
		print(line)
	if out != "":
		var file := FileAccess.open(out, FileAccess.READ_WRITE) if FileAccess.file_exists(out) else FileAccess.open(out, FileAccess.WRITE)
		if file == null:
			_fail("%s cannot be written" % out)
			return
		file.seek_end()
		for line in lines:
			file.store_line(line)

func _fail(message: String) -> void:
	printerr("measure_preview: " + message)
	quit(1)
