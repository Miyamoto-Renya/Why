#!/usr/bin/env sh
# Why? Isolated Installer for Linux (Ubuntu/Debian/Fedora/Arch) & macOS
# Installs strictly into ~/.why/ without modifying system Python.
set -eu

WHY_HOME="${WHY_HOME:-$HOME/.why}"
WHY_REPO="${WHY_REPO:-https://github.com/Miyamoto-Renya/Why.git}"
WHY_REF="${WHY_REF:-main}"

echo "[Why?] Installing into isolated directory: $WHY_HOME"
mkdir -p "$WHY_HOME"

if command -v uv >/dev/null 2>&1; then
  echo "[Why?] Using uv for fast isolated environment setup..."
  uv venv "$WHY_HOME/venv" --quiet
  uv pip install --python "$WHY_HOME/venv/bin/python" --quiet "git+${WHY_REPO}@${WHY_REF}"
else
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[Why?] Error: python3 or uv is required." >&2
    exit 1
  fi
  echo "[Why?] Using python3 -m venv..."
  python3 -m venv "$WHY_HOME/venv"
  "$WHY_HOME/venv/bin/pip" install --quiet --upgrade pip
  "$WHY_HOME/venv/bin/pip" install --quiet "git+${WHY_REPO}@${WHY_REF}"
fi

echo ""
echo "[Why?] Installation complete!"
echo "  Run:       $WHY_HOME/venv/bin/why join"
echo "  Dry-run:   $WHY_HOME/venv/bin/why join --dry-run"
echo "  Uninstall: rm -rf \"$WHY_HOME\""
