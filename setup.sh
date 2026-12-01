#!/usr/bin/env bash
# Entry point. Makes sure `uv` exists, then runs agentic.py.
#   ./setup.sh fetch      online, once: download everything
#   ./setup.sh <command>  everything else (works with the network off)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HERE/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$HERE/cache/python}"
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"

[ -x "$HERE/bin/uv" ] && export PATH="$HERE/bin:$PATH"   # uv shipped inside a bundle
if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo "uv not found. Installing it (needs internet)."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

cmd="${1:-fetch}"; [ $# -gt 0 ] && shift
offline=(--offline)
if [ "$cmd" = "fetch" ] && [[ " $* " != *" --offline "* ]]; then offline=(); fi
exec uv run "${offline[@]}" --no-project --python 3.12 "$HERE/agentic.py" "$cmd" "$@"
