#!/usr/bin/env bash
# Is this machine connected to the internet? If it is, ask before going on.
#
#   lib/online-check.sh [--needs-internet] "<what is about to happen>"
#
# Prints "offline" or "online-accepted" and exits 0 when the caller may go on; exits 3 when it may not.
# Every isoenv script calls this first. The answer must come from a person:
#   - the question is asked on the terminal, and only "y" or "yes" goes on;
#   - with no terminal (batch jobs, cron), or inside the coding assistant, it refuses;
#   - ISOENV_ACCEPT_ONLINE=1 is the answer given in advance, for batch jobs. Scripts set it for the
#     commands they start, so one accepted command asks once.
set -u

connected() {
  # 1. through the proxy or DNS this machine normally uses; 2. straight to two public addresses, in
  # case names do not resolve. All at the same time, so a firewall that drops packets costs 3 seconds.
  local pids=() p rc=1
  if command -v curl >/dev/null 2>&1; then
    for url in https://huggingface.co https://pypi.org https://github.com; do
      curl -s -o /dev/null --connect-timeout 3 --max-time 4 -I "$url" >/dev/null 2>&1 & pids+=($!)
    done
  fi
  for addr in 1.1.1.1/443 8.8.8.8/53; do
    timeout 3 bash -c "exec 3<>/dev/tcp/$addr" >/dev/null 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" && rc=0; done
  return $rc
}

needs=0
if [ "${1:-}" = "--needs-internet" ]; then needs=1; shift; fi
what="${1:-run this command}"

if ! connected; then
  if [ $needs = 1 ]; then
    echo "[isoenv] No internet connection, and this step needs one: $what" >&2
    exit 3
  fi
  echo offline
  exit 0
fi

if [ "${ISOENV_ACCEPT_ONLINE:-}" = "1" ]; then echo online-accepted; exit 0; fi

{
  echo "[isoenv] This machine is connected to the internet."
  if [ $needs = 1 ]; then
    echo "[isoenv] This step uses the connection: $what"
  else
    echo "[isoenv] This step does not need it: $what"
    echo "[isoenv] To be sure nothing leaves the machine, answer no, disconnect, and run it again."
  fi
} >&2

if [ "${ISOENV_NO_PROMPT:-}" = "1" ] || ! { : </dev/tty; } 2>/dev/null; then
  echo "[isoenv] Stopped: nobody can answer here. A person can run the command in a terminal, or set" >&2
  echo "[isoenv] ISOENV_ACCEPT_ONLINE=1 for a batch job to accept the connection in advance." >&2
  exit 3
fi
printf '[isoenv] Go on while connected? [y/N] ' >/dev/tty
read -r answer </dev/tty || answer=""
case "$answer" in
  [yY]|[yY][eE][sS]) echo online-accepted ;;
  *) echo "[isoenv] Stopped; nothing was run." >&2; exit 3 ;;
esac
