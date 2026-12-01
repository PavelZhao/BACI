#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/third_party"

clone_or_update() {
  local url="$1"
  local dst="$2"
  if [[ -d "$dst/.git" ]]; then
    git -C "$dst" fetch --all --tags
  else
    git clone "$url" "$dst"
  fi
}

clone_or_update https://github.com/Simple-Robotics/guided-flow-policy.git "$ROOT/third_party/guided-flow-policy"
clone_or_update https://github.com/JongseongChae/FAC.git "$ROOT/third_party/FAC"

echo "Fetched public GFP and FAC backbones."
