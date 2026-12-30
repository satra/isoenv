#!/usr/bin/env bash
# Run any isoenv command inside an Apptainer container that has no network and sees only the folders you
# give it. Works on any Linux machine with Apptainer, and inside a Slurm job.
#
#   ./container.sh assistant.sh install                     online: the one kind of command with a network
#   ./container.sh check                                    show what the container can and cannot reach
#   ./container.sh assistant.sh doctor --smoke              ask the model one question
#   ./container.sh assistant.sh opencode                    work on the project in workspace/
#   ./container.sh assistant.sh aider --dir ~/code/project  work on another project (this also shares it)
#   ./container.sh --read ~/data --share ~/results ml.sh run -- python analysis.py
#   ./container.sh bash                                     look around inside
#
# --read DIR    let the container read one more folder (repeat for more)
# --share DIR   let it read and change one more folder
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
# Ubuntu 24.04 with git, curl and a compiler, pinned; the ready-made llama.cpp needs a system this new
IMAGE_URL="docker://buildpack-deps@sha256:a0d10ee2f90330d0edd3cd4031828cae6c68b40b1b735b015e99481dcf91a2bb"
IMAGE="$ROOT/cache/container/ubuntu24-a0d10ee2.sif"
say() { echo "[isoenv] $*" >&2; }
die() { say "$*"; exit 1; }
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

# ---- what to share ----------------------------------------------------------------
read_only=() writable=()
add_folder() {  # add_folder read|share DIR
  local d; d="$(cd "$2" 2>/dev/null && pwd -P)" || die "no such folder: $2"
  case "$ROOT/" in "$d"/*) die "$d holds isoenv itself; choose a project folder instead" ;; esac
  case "$d/" in
    "$ROOT"/workspace/*) return ;;  # already shared
    "$ROOT"/*) die "$d is part of isoenv, which the container must not change" ;;
  esac
  [ "$d" != "$(cd ~ && pwd -P)" ] && [ "$d" != / ] || die "that would open up everything in $d; choose a folder inside it"
  if [ "$1" = read ]; then read_only+=("$d"); else writable+=("$d"); fi
}
while [ $# -gt 0 ]; do case "$1" in
  --read|--share) [ $# -ge 2 ] || die "$1 needs a folder"; add_folder "${1#--}" "$2"; shift 2 ;;
  --) shift; break ;;
  -h|--help|help) usage; exit 0 ;;
  -*) die "unknown option $1; see ./container.sh --help" ;;
  *) break ;;
esac; done
[ $# -gt 0 ] || { usage; exit 0; }

cmd=("$@"); name="$(basename "$1")"
case "$name" in
  check) cmd=("$ROOT/lib/container-check.sh") ;;
  assistant.sh|ml.sh|clef.sh|bundle.sh|setup.sh|run-ml|run-upstream) cmd[0]="$ROOT/$name" ;;
esac
network=none
if [ "${2:-}" = install ] && [[ " $* " != *" --offline "* ]]; then
  case "$name" in assistant.sh|ml.sh|clef.sh) network=open ;; esac
fi
if [ "$name" = assistant.sh ]; then
  case "${2:-}" in
    serve) die "a server started here could not be reached from outside. Use opencode, aider or doctor, which start it themselves" ;;
    aider|opencode)
      for ((i = 2; i < ${#cmd[@]}; i++)); do
        case "${cmd[i]}" in
          --) break ;;
          --web) die "the browser version needs a network connection to the container; use the terminal version" ;;
          --dir=*) d="${cmd[i]#--dir=}"; k=$i; p="--dir=" ;;
          --dir) d="${cmd[i+1]:-}"; k=$((i + 1)); p="" ;;
          *) continue ;;
        esac
        d="$(cd "$d" 2>/dev/null && pwd -P)" || die "no such folder: ${cmd[k]#--dir=}"
        cmd[k]="$p$d"
        # share the whole git repository the folder belongs to, as the assistants work on that
        add_folder share "$(git -C "$d" rev-parse --show-toplevel 2>/dev/null || echo "$d")"
      done ;;
  esac
fi

# ---- the internet question ------------------------------------------------------------
command -v apptainer >/dev/null 2>&1 || die "Apptainer is not installed; see https://apptainer.org/docs/admin/main/installation.html"
if [ "$network" = open ] || [ ! -e "$IMAGE" ]; then
  what="./container.sh $name ${2:-}"
  [ -e "$IMAGE" ] || what="$what (downloads the container's Ubuntu image, 260 MB)"
  "$ROOT/lib/online-check.sh" --needs-internet "$what" >/dev/null || exit $?
fi

# Settings for Apptainer in the caller's environment could add folders or variables; start clean.
for v in $(compgen -e | grep -E '^(APPTAINER|SINGULARITY)' || true); do unset "$v"; done
T="$(mktemp -d "${TMPDIR:-/tmp}/isoenv.XXXXXXXX")"   # private: the container's home, /tmp and run/
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/home" "$T/tmp" "$T/run"
export APPTAINER_CACHEDIR="$T/layers" APPTAINER_TMPDIR="$T"

if [ ! -e "$IMAGE" ]; then
  mkdir -p "$(dirname "$IMAGE")"
  part="$(dirname "$IMAGE")/.new-$$"
  # Some systems cannot write or mount image files (inside Slurm jobs, or without FUSE); a plain folder works there.
  if ! { apptainer pull --name "$part" "$IMAGE_URL" && apptainer exec --containall "$part" true; }; then
    say "an image file does not work here; unpacking the image into a folder instead"
    rm -rf "$part"
    apptainer build --sandbox "$part" "$IMAGE_URL" || die "could not download the container image"
  fi
  mv -T "$part" "$IMAGE"
fi

# ---- run ------------------------------------------------------------------------------------
mkdir -p "$ROOT/run" "$ROOT/workspace"
binds=(--bind "$T/tmp:/tmp")
case "$name ${2:-}" in
  assistant.sh\ install|ml.sh\ install|clef.sh\ install)
    # An install writes into isoenv's folder, but never to the scripts, which you also run outside the container.
    binds+=(--bind "$ROOT:$ROOT")
    for f in "$ROOT"/{.git,lib,tools,patches,conventions,*.sh,run-ml,run-upstream}; do
      [ ! -e "$f" ] || binds+=(--bind "$f:$f:ro")
    done ;;
  *) binds+=(--bind "$ROOT:$ROOT:ro" --bind "$ROOT/workspace:$ROOT/workspace") ;;
esac
binds+=(--bind "$T/run:$ROOT/run")
for d in ${read_only[@]+"${read_only[@]}"}; do binds+=(--bind "$d:$d:ro"); done
for d in ${writable[@]+"${writable[@]}"}; do binds+=(--bind "$d:$d"); done
for d in "$ROOT" ${read_only[@]+"${read_only[@]}"} ${writable[@]+"${writable[@]}"}; do   # folders to mount them on
  case "$d" in "$HOME"/*) mkdir -p "$T/home/${d#"$HOME"/}" ;; /tmp/*) mkdir -p "$T/tmp/${d#/tmp/}" ;; esac
done

# The container starts with an empty environment. These are passed in.
pass() { local v; for v in "$@"; do if [ -n "${!v:-}" ]; then export "APPTAINERENV_$v=${!v}"; fi; done; }
pass TERM COLORTERM CUDA_VISIBLE_DEVICES LLM_PROFILE LLM_CTX LLM_REASONING LLM_BACKEND LLM_PORT VLLM_REPO VLLM_GPU_UTIL VLLM_KV_DTYPE \
  CLEF_VARIANT CLEF_PORT
who="$(git config user.name 2>/dev/null || true)"; mail="$(git config user.email 2>/dev/null || true)"
if [ -n "$who" ] && [ -n "$mail" ]; then   # so the assistants' commits carry your name
  export APPTAINERENV_GIT_AUTHOR_NAME="$who" APPTAINERENV_GIT_COMMITTER_NAME="$who"
  export APPTAINERENV_GIT_AUTHOR_EMAIL="$mail" APPTAINERENV_GIT_COMMITTER_EMAIL="$mail"
fi
export APPTAINERENV_ISOENV_NETWORK="$network" APPTAINERENV_ISOENV_HOST_HOME="$HOME"
export APPTAINERENV_ISOENV_FOLDERS="can read: $ROOT${read_only[*]+ ${read_only[*]}}
can change: $ROOT/workspace${writable[*]+ ${writable[*]}}"
isolate=(--net --network none)
if [ "$network" = open ]; then
  isolate=()
  export APPTAINERENV_ISOENV_ACCEPT_ONLINE=1   # accepted above
  pass HF_TOKEN TORCH_BACKEND LLAMA_CPP_TAG LLAMA_CPP_CUDA OPENCODE_VERSION PYDRA_ML_UPSTREAM_REPO PYDRA_ML_UPSTREAM_REF \
    PYDRA_ML_REPO PYDRA_ML_REF PYDRA_ML_PATCH MEDPFN_REPO MEDPFN_REF
  ca="${SSL_CERT_FILE:-${CURL_CA_BUNDLE:-}}"   # networks with their own certificate
  if [ -f "$ca" ]; then
    binds+=(--bind "$ca:/etc/isoenv-ca.pem:ro")
    export APPTAINERENV_SSL_CERT_FILE=/etc/isoenv-ca.pem APPTAINERENV_CURL_CA_BUNDLE=/etc/isoenv-ca.pem \
      APPTAINERENV_REQUESTS_CA_BUNDLE=/etc/isoenv-ca.pem APPTAINERENV_GIT_SSL_CAINFO=/etc/isoenv-ca.pem
  fi
elif [ "${2:-}" != install ]; then
  export APPTAINERENV_UV_CACHE_DIR=/tmp/uv   # the real one is read-only here
fi
gpu=()
if [ -e /dev/nvidiactl ] || command -v nvidia-smi >/dev/null 2>&1; then gpu=(--nv); fi
here="$(pwd -P)"; start="$ROOT"
for d in "$ROOT" ${read_only[@]+"${read_only[@]}"} ${writable[@]+"${writable[@]}"}; do
  case "$here/" in "$d"/*) start="$here" ;; esac
done

installing=""; [ "$network" = open ] && installing=" and isoenv's downloads; network on for this install"
say "container: can change only $ROOT/workspace${writable[*]+ ${writable[*]}}${installing:-; network off}"
rc=0
apptainer exec --containall --cleanenv --no-mount hostfs,bind-paths --home "$T/home:$HOME" --pwd "$start" \
  ${isolate[@]+"${isolate[@]}"} ${gpu[@]+"${gpu[@]}"} "${binds[@]}" \
  "$IMAGE" "$ROOT/lib/in-container.sh" "${cmd[@]}" || rc=$?
exit $rc
