#!/usr/bin/env bash
# AIST++ annotations for experiment 7: cameras + 3D keypoints (Ballet Jazz only by default).
# Videos are fetched per sequence by the viewer from the AIST Dance Video DB.
set -euo pipefail
cd "$(dirname "$0")/.."
GENRE="${1:-gJB}"
REL=https://github.com/google/aistplusplus_dataset/releases/download/v1.0
mkdir -p .cache/aist && cd .cache/aist
[ -f cameras/mapping.txt ] || { curl -L -o cameras.zip "$REL/cameras.zip" && unzip -oq cameras.zip -x "__MACOSX/*" && rm cameras.zip; }
curl -L -o keypoints3d.zip "$REL/keypoints3d.zip"           # 834 MB, all genres
unzip -oq keypoints3d.zip "keypoints3d/${GENRE}*" && rm keypoints3d.zip
[ -d motions ] || { curl -L -o motions.zip "$REL/motions.zip" && unzip -oq motions.zip "motions/${GENRE}*" && rm motions.zip; }   # SMPL fits, 79 MB
echo "ready: uv run python exp7_aist.py"
