#!/usr/bin/env bash
# Copies into a Wave Forge addon folder what it ships but the repository keeps elsewhere: the presets
# the editor plugin lists (each preset's pack from examples/presets and its scene from presets/), and
# the module set of the city kit the small city preset draws. prepare.sh fills the extension's own
# project with it, and tools/package_addon.sh a release candidate's addon.
#
# Usage: fill_addon.sh <addon folder>
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
addon="$1"

mkdir -p "$addon/presets"
cp "$here/../examples/presets/"*.world.ron "$addon/presets/"
cp "$here/presets/"*.tscn "$addon/presets/"
cp "$here/../examples/city.ron" "$addon/city/city.ron"
