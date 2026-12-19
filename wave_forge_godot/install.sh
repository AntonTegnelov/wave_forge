#!/usr/bin/env bash
# Builds the Wave Forge extension and installs it in a Godot project as a game would: the extension
# library in its bin/ with the wave_forge.gdextension that loads it and its node icon, and the Wave
# Forge addon, with its presets and city kit, in its addons/. The project has to exist already
# (a project.godot). The example projects' prepare.sh run it.
#
# Usage: install.sh <project folder> [debug|release]. Needs Rust (https://rustup.rs); the first build
# takes a few minutes.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$1"
profile="${2:-release}"
if [ ! -e "$project/project.godot" ]; then
	echo "install.sh: $project has no project.godot; make the project in Godot first" >&2
	exit 1
fi

# The extension's own project puts the library and the addon's presets and city kit in place.
"$here/prepare.sh" "$profile"
mkdir -p "$project/bin" "$project/addons"
cp "$here/godot/bin/libwave_forge_godot.so" "$project/bin/"
# A project that has its own, as the examples do, keeps it, and so does one installed into before:
# delete it to take the extension's again.
if [ ! -e "$project/wave_forge.gdextension" ]; then
	cp "$here/godot/wave_forge.gdextension" "$here/godot/wave_forge_world.svg" "$project/"
fi
rm -rf "$project/addons/wave_forge"
cp -r "$here/godot/addons/wave_forge" "$project/addons/"
# Godot writes this list only when the editor opens the project; a run without it needs it too.
mkdir -p "$project/.godot"
echo "res://wave_forge.gdextension" > "$project/.godot/extension_list.cfg"
