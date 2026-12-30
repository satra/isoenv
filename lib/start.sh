#!/usr/bin/env bash
# Shared first steps of assistant.sh, ml.sh, clef.sh and bundle.sh:
#   start.sh <part> <command> [args]
# checks the connection, makes sure `uv` exists, then runs lib/<part>.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
part="$1"; shift

# Help only prints text, so it is the one thing that skips the connection check.
help=0
case "${1:-}" in ""|help) set -- --help ;; esac
case "$1" in -h|--help) help=1 ;; esac
case "${2:-}" in -h|--help) help=1 ;; esac

needs=()
if [ "${1:-}" = "install" ] && [[ " $* " != *" --offline "* ]]; then
  needs=(--needs-internet)
fi
if [ $help = 0 ]; then
  what="./$part.sh ${1:-}"
  [ ${#needs[@]} -gt 0 ] && what="$what (downloads programs, packages or models)"
  state="$("$ROOT/lib/online-check.sh" "${needs[@]}" "$what")" || exit $?
  if [ "$state" = "online-accepted" ]; then export ISOENV_ACCEPT_ONLINE=1; fi
  export ISOENV_CHECK_DONE="$state"   # for the Python program started below only; it removes this again
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/cache/python}"
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"
[ -x "$ROOT/bin/uv" ] && export PATH="$ROOT/bin:$PATH"   # uv shipped inside a bundle
[ -x "$HOME/.local/bin/uv" ] && export PATH="$PATH:$HOME/.local/bin"

if [ $help = 1 ]; then   # needs no environment: any Python 3 can print it, else show the file's header
  if command -v python3 >/dev/null 2>&1; then exec python3 "$ROOT/lib/$part.py" "$@"; fi
  sed -n '2,/^"""/p' "$ROOT/lib/$part.py"; exit 0
fi
if ! command -v uv >/dev/null 2>&1; then
  if [ ${#needs[@]} -eq 0 ]; then
    echo "[isoenv] uv is not installed yet; run ./$part.sh install first" >&2; exit 1
  fi
  echo "[isoenv] uv (the Python installer) not found; installing it from astral.sh into bin/"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/bin" UV_NO_MODIFY_PATH=1 sh
  export PATH="$ROOT/bin:$PATH"
fi
offline=(--offline)
[ ${#needs[@]} -gt 0 ] && offline=()
if [ ${#needs[@]} -eq 0 ] && ! uv python find --offline 3.12 >/dev/null 2>&1; then
  echo "[isoenv] nothing is installed yet; run ./$part.sh install first" >&2; exit 1
fi
exec uv run "${offline[@]}" --no-project --python 3.12 "$ROOT/lib/$part.py" "$@"
