#!/usr/bin/env bash
# ./container.sh check: show, from inside the container, what it can and cannot reach.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; bad=0
row() { if [ "$1" = 0 ]; then echo "  [ok] $2"; else echo "  [!!] $2"; bad=1; fi; }
echo "Network"
row "$(tail -n +2 /proc/net/route | grep -c .)" "no route to any other machine"
[ "$("$ROOT/lib/online-check.sh" test 2>/dev/null)" = offline ]; row $? "internet addresses do not answer"
echo "Folders"
echo "${ISOENV_FOLDERS:-}" | sed 's/^/  /'
probe="$ROOT/lib/.probe"; ! touch "$probe" 2>/dev/null; row $? "isoenv's own code cannot be changed"; rm -f "$probe" 2>/dev/null
touch "$ROOT/workspace/.probe" 2>/dev/null; row $? "workspace/ can be changed"; rm -f "$ROOT/workspace/.probe"
echo "  your home folder looks like this from inside: $(ls -A "$ISOENV_HOST_HOME" 2>/dev/null | tr '\n' ' ')"
echo "  top-level folders: $(ls / | tr '\n' ' ')"
echo "Programs and settings"
row "$(ps -eo args= | grep -v -E 'container-check|in-container|ps -eo|appinit|grep|wc|sed|tr |ls ' | grep -c .)" "no program outside the container is visible"
echo "  environment: $(compgen -e | grep -v -E '^(APPTAINER|SINGULARITY)' | tr '\n' ' ')"
echo "GPU"
if [ -e /dev/nvidiactl ]; then nvidia-smi -L 2>&1 | sed 's/^/  /'; else echo "  none"; fi
exit $bad
