#!/usr/bin/env bash
# Night Run - 1970 Nova SS: one-command Linux GPU render (Colab VM, Kaggle, RunPod, vast.ai, bare Ubuntu).
# Run from a checkout of the repo:  bash cloud/render_linux_gpu.sh
# Defaults: 1600 wide, 32 spp. Overrides: SPP=48 WIDTH=1920 H3D_PY=/path/to/python3 CAR_TEST_CLOUD_CACHE=/big/cache
# Optional quick look test before the final: STILL=1 bash cloud/render_linux_gpu.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
H3D="cloud/hyperreal-3d/scripts/h3d.mjs"
BLENDER_VER="4.5.18"
BLENDER_SERIES="Blender4.5"
NODE_VER="22.12.0"
SPP="${SPP:-32}"
WIDTH="${WIDTH:-1600}"
STILL="${STILL:-0}"
CACHE="${CAR_TEST_CLOUD_CACHE:-$HOME/.cache/car-test-cloud}"
H3D_HOME="${H3D_HOME:-$HOME/.cache/car-test-h3d}"
PY="${H3D_PY:-$(command -v python3 || true)}"
mkdir -p "$CACHE" "$H3D_HOME"

if [ -z "$PY" ]; then
  echo "python3 not found. Install Python 3.10-3.12, then re-run." >&2
  exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  echo "git not found. Install git, then re-run." >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "curl not found. Install curl, then re-run." >&2
  exit 1
fi
if [ ! -f "$H3D" ]; then
  echo "missing $H3D - run this script from the car-test checkout." >&2
  exit 1
fi

echo "== Python packages =="
if ! "$PY" -c 'import numpy, PIL, cv2, onnxruntime' >/dev/null 2>&1; then
  "$PY" -m pip install -q --disable-pip-version-check numpy pillow opencv-python-headless onnxruntime
fi

echo "== ffmpeg =="
if ! command -v ffmpeg >/dev/null 2>&1; then
  "$PY" -m pip install -q --disable-pip-version-check imageio-ffmpeg
  FF_EXE="$("$PY" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
  mkdir -p "$CACHE/bin"
  ln -sf "$FF_EXE" "$CACHE/bin/ffmpeg"
  export PATH="$CACHE/bin:$PATH"
fi
ffmpeg -version | sed -n '1p'

echo "== Node 18+ =="
node_major() { node --version 2>/dev/null | sed 's/^v//' | cut -d. -f1; }
if ! command -v node >/dev/null 2>&1 || [ "$(node_major || echo 0)" -lt 18 ]; then
  if [ ! -x "$CACHE/node-v$NODE_VER-linux-x64/bin/node" ]; then
    [ -f "$CACHE/node-v$NODE_VER-linux-x64.tar.xz" ] || curl -L --fail --retry 3 -sS -o "$CACHE/node-v$NODE_VER-linux-x64.tar.xz" "https://nodejs.org/dist/v$NODE_VER/node-v$NODE_VER-linux-x64.tar.xz"
    tar -xJf "$CACHE/node-v$NODE_VER-linux-x64.tar.xz" -C "$CACHE"
  fi
  export PATH="$CACHE/node-v$NODE_VER-linux-x64/bin:$PATH"
fi
node --version

echo "== Blender $BLENDER_VER LTS (Linux x64) =="
BLENDER="$CACHE/blender-$BLENDER_VER-linux-x64/blender"
if [ ! -x "$BLENDER" ]; then
  [ -f "$CACHE/blender-$BLENDER_VER-linux-x64.tar.xz" ] || curl -L --fail --retry 3 -sS -o "$CACHE/blender-$BLENDER_VER-linux-x64.tar.xz" "https://download.blender.org/release/$BLENDER_SERIES/blender-$BLENDER_VER-linux-x64.tar.xz"
  echo "extracting Blender..."
  tar -xJf "$CACHE/blender-$BLENDER_VER-linux-x64.tar.xz" -C "$CACHE"
fi
"$BLENDER" -b --factory-startup --version | sed -n '1p'

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "NOTE: nvidia-smi not found; Cycles will fall back to CPU and take far longer." >&2
fi

export H3D_HOME H3D_BLENDER="$BLENDER" H3D_PY="$PY"
echo "== Hyperreal 3D setup =="
node "$H3D" setup --engine blender

if [ "$STILL" = "1" ]; then
  echo "== Quick look test: stills 0.5,5,9.5 (960 wide, 24 spp) -> checks/still_car.jpg =="
  node "$H3D" still "$ROOT" car "0.5,5,9.5" --w 960 --spp 24
fi

echo "== Render: ${WIDTH} wide, ${SPP} spp, resumable =="
node "$H3D" make "$ROOT" final --w "$WIDTH" --spp "$SPP"

echo "DONE"
echo "video: $ROOT/out/final.mp4"
echo "sheet: $ROOT/checks/final_sheet.jpg"
