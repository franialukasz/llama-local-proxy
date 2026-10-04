#!/usr/bin/env bash
# One-time setup for a fresh clone (idempotent - safe to re-run):
#   1. .venv + proxy dependencies (mlflow)
#   2. mcp_venv + MCP server dependencies
#   3. config.json from the example (if missing)
#   4. global CLI commands: llama-proxy, llama-bench (symlinks in ~/.local/bin)
set -e
DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cd "$DIR"

# 1. proxy venv
if [ ! -x .venv/bin/python3 ]; then
    echo "[setup] Creating .venv..."
    python3 -m venv .venv
fi
echo "[setup] Installing proxy requirements (mlflow)..."
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt

# 2. MCP venv
if [ ! -x mcp_venv/bin/python3 ]; then
    echo "[setup] Creating mcp_venv..."
    python3 -m venv mcp_venv
fi
echo "[setup] Installing MCP requirements..."
mcp_venv/bin/pip install --quiet --upgrade pip
mcp_venv/bin/pip install --quiet -r requirements-mcp.txt

# 3. config
if [ ! -f config.json ]; then
    cp example.config.json config.json
    echo "[setup] Created config.json - EDIT IT (model_dir, defaults.model, ports)!"
fi

# 4. global CLI commands
mkdir -p "$HOME/.local/bin"
ln -sf "$DIR/llama-proxy" "$HOME/.local/bin/llama-proxy"
ln -sf "$DIR/llama-bench" "$HOME/.local/bin/llama-bench"
echo "[setup] Global commands installed: llama-proxy, llama-bench"
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) echo "[setup] WARNING: ~/.local/bin is NOT in PATH - add: export PATH=\"$HOME/.local/bin:\$PATH\" to ~/.bashrc" ;;
esac

echo "[setup] Done. Start with: llama-proxy"
