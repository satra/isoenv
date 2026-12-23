#!/usr/bin/env bash
# The old single script. Its commands now live in assistant.sh, ml.sh, clef.sh and bundle.sh; this
# passes an old command on to the script that has it (which does the internet check).
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cmd="${1:-}"; [ $# -gt 0 ] && shift
to() { echo "[isoenv] setup.sh is now split up; running: ./$*" >&2; exec "$HERE/$1" "${@:2}"; }
case "$cmd" in
  serve|stop)  to assistant.sh "$cmd" "$@" ;;
  agent)       to assistant.sh aider "$@" ;;
  convert)     to ml.sh convert "$@" ;;
  run)         # the old default environment was the maedbhk fork
    fork=(--fork); args=()
    while [ $# -gt 0 ]; do case "$1" in
      --upstream) fork=(); shift ;; --stop-llm|--restore) args+=("$1"); shift ;; *) break ;;
    esac; done
    to ml.sh run "${fork[@]}" "${args[@]}" "$@" ;;
  kernel)      if [ "${1:-}" = "--upstream" ]; then to ml.sh kernel; else to ml.sh kernel --fork; fi ;;
  decide)      to clef.sh decide "$@" ;;
  clef-serve)  to clef.sh serve "$@" ;;
  clef-stop)   to clef.sh stop ;;
  bundle)      to bundle.sh pack "$@" ;;
  *) cat >&2 <<'T'
isoenv is now separate scripts; install only the parts you need:
  ./assistant.sh install [--model glimmer]   coding assistant (aider, opencode) and its model
  ./ml.sh install [--with-fork]              scikit-learn, skrub, pydra-ml (--with-fork: the maedbhk fork too)
  ./clef.sh install                          the Clef decision model
Each has its own doctor command. See README.md.
T
     exit 2 ;;
esac
