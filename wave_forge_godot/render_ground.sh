#!/usr/bin/env bash
# Renders a pack's ground with a material per category and grass and saves pictures, to look at,
# timing grass, and again with the plugin's texture sets; then draws trees with the vegetation shader and checks they move in the wind; then
# draws a wide view at the ground's levels of detail and checks no gap opens between chunks; then
# draws the far ground beyond the near ground and checks no view sees between them, at a coarse
# scale of 8 and of 4, and between a far ground's levels; then draws a valley's lakes and river and checks the water shows with no gap
# against its banks, and draws them again under the reference look, with the reference water shader
# and wet banks, on both renderers; then checks each scattered point is drawn with its variant's mesh and its look
# in the MultiMesh's custom data, which only a real renderer keeps; then checks the vegetation
# shader tints a plant by its random and dryness, on Forward+; then draws a road's decals and checks
# they cover it with no hairline between pieces, on Forward+; then draws the continent's far ground
# toward a mountain range 1 to 2 km away (developer tool).
#
# Needs a Godot 4 binary (GODOT, or `godot` on PATH) and a display; without one, run it under
# `xvfb-run`. It uses the Compatibility renderer, which runs wherever OpenGL 3.3 does, but for the
# tint check, which needs Forward+ and so a Vulkan driver. The pictures land in Godot's user
# directory, and the script prints where.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$here/prepare.sh" "${1:-release}"
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_ground.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_ground.gd -- textured
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_wind.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_lods.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_far.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_far.gd -- far4
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_far_levels.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_far_levels.gd -- forest
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_curvature.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_water.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script render_water.gd -- look
"${GODOT:-godot}" --rendering-method forward_plus --rendering-driver vulkan --path "$here/godot" --script render_water.gd -- look
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script verify_variants.gd
"${GODOT:-godot}" --rendering-driver opengl3 --path "$here/godot" --script verify_blocks.gd
"${GODOT:-godot}" --rendering-method forward_plus --rendering-driver vulkan --path "$here/godot" --script verify_blocks.gd
"${GODOT:-godot}" --rendering-method forward_plus --rendering-driver vulkan --path "$here/godot" --script render_tint.gd
"${GODOT:-godot}" --rendering-method forward_plus --rendering-driver vulkan --path "$here/godot" --script render_decals.gd
exec "${GODOT:-godot}" --rendering-driver opengl3 --resolution 1600x900 --path "$here/godot" --script render_continent_far.gd
