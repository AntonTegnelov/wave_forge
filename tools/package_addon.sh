#!/usr/bin/env bash
# Assembles the Wave Forge addon as a game installs it, from the extension libraries given: in
# <out folder>, `addons/wave_forge` filled with its presets and city kit, `bin/` with the libraries,
# and the `wave_forge.gdextension` that loads them with its node icon. Every library given has to be
# one the .gdextension names. A release candidate is this folder with every platform's library,
# zipped; it is never uploaded by an agent (docs/guides/contributing.md, "Publishing is
# human-only").
#
# Usage: package_addon.sh <out folder> <library>...
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$1"
shift
godot="$repo/wave_forge_godot/godot"

rm -rf "$out"
mkdir -p "$out/addons" "$out/bin"
cp -r "$godot/addons/wave_forge" "$out/addons/"
"$repo/wave_forge_godot/fill_addon.sh" "$out/addons/wave_forge"
cp "$repo/LICENSE" "$out/addons/wave_forge/LICENSE"
cp "$godot/wave_forge.gdextension" "$godot/wave_forge_world.svg" "$out/"
for library in "$@"; do
	name="$(basename "$library")"
	if ! grep -q "\"res://bin/$name\"" "$out/wave_forge.gdextension"; then
		echo "package_addon.sh: wave_forge.gdextension names no res://bin/$name" >&2
		exit 1
	fi
	cp "$library" "$out/bin/"
done
echo "package_addon.sh: $out holds the addon and $# libraries"
