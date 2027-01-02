#!/usr/bin/env bash
# Runs a build, a test run or a measurement on the development machine: one at a time across every
# checkout and session, with its build output and its temporary files on the build disk.
#
# Usage: tools/heavy.sh <command> [argument...], for example
#   tools/heavy.sh cargo test --workspace
#   tools/heavy.sh bash wave_forge_godot/verify.sh release
#
# Do not put it inside itself: the inner one would wait for the outer one without end.
set -euo pipefail

if (($# == 0)); then
	echo "usage: tools/heavy.sh <command> [argument...]" >&2
	exit 2
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="$HOME/.cache/build"

if [ -d "$repo/.git" ]; then
	# The main checkout has a folder per workspace.
	case "$PWD $*" in
		*wave_forge_bevy*) CARGO_TARGET_DIR="$build/cargo-target-bevy" ;;
		*wave_forge_godot*) CARGO_TARGET_DIR="$build/cargo-target-godot" ;;
		*) CARGO_TARGET_DIR="$build/cargo-target" ;;
	esac
else
	# A worktree has one folder for its three workspaces, which then share the dependencies they
	# have in common. Worktrees never share one: Cargo tells a changed source file by its time, and
	# would take another worktree's build of it for this one's.
	CARGO_TARGET_DIR="$build/target-$(basename "$repo")"
fi
export CARGO_TARGET_DIR

# The command inherits the lock, so it is held until the last process of the run has ended, also
# when this script is killed.
exec 9>/var/lock/heavy-build
if ! flock --nonblock 9; then
	echo "heavy.sh: waiting for another heavy run to end" >&2
	flock 9
fi

# /tmp is memory on the development machine. Holding the lock means no run uses this folder, so what
# is in it was left by one that was killed.
export TMPDIR="$CARGO_TARGET_DIR/run-tmp"
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR"

echo "heavy.sh: building into $CARGO_TARGET_DIR" >&2
exec "$@"
