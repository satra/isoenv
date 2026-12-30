#!/usr/bin/env bash
# First program inside the container (started by container.sh): stop if the network is not really off.
if [ "${ISOENV_NETWORK:-}" != open ]; then
  # with the network off there is no route to anywhere, and only the machine's own loopback has an address
  if [ -n "$(tail -n +2 /proc/net/route)" ] || grep -qv ' lo$' /proc/net/if_inet6 2>/dev/null; then
    echo "[isoenv] Stopped: the container still has a network connection, so it is not isolated." >&2
    exit 4
  fi
  unset http_proxy https_proxy ftp_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY NO_PROXY  # Apptainer passes these in; they can hold a password
fi
export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd):$PATH"
exec "$@"
