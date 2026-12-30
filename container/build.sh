#!/usr/bin/env bash
# Build the StRegA image:   container/build.sh /path/to/MIRTO
# MIRTO is a copy of github.com/soumickmj/MIRTO with the HD-BET weights in weights/hdbet and the StRegA weights in
# weights/mirto/strega (mirto weights fetch --method strega --folder weights/mirto). Its base image (Python, FSL, HD-BET) is
# built first if it is not there. Output: dist/strega-<version>.sif in that folder.
# Needs apptainer (or singularity) and uv. SIF_BUILD_FLAGS=--fakeroot builds as a normal user.
set -euo pipefail
recipe=$(realpath "$(dirname "$0")")/strega.def
cd "${1:?usage: build.sh /path/to/MIRTO}"
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/mirto/__init__.py)
sing=$(command -v apptainer || command -v singularity) || { echo "apptainer or singularity is needed" >&2; exit 1; }
base=dist/mirto-base-$version.sif
[ -f "$base" ] || containers/build.sh base
rm -f dist/mirto_uad-*.whl
uv build --wheel
def=$(mktemp); trap 'rm -f "$def"' EXIT
sed "s#^From: {{ BASE }}#From: $base#" "$recipe" > "$def"  # a relative path, because the image keeps this line
"$sing" build --force ${SIF_BUILD_FLAGS:-} "dist/strega-$version.sif" "$def"
