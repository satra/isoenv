#!/bin/bash
# Run the installed model for real on a GPU, inside the container with no network. From the isoenv folder:
#   sbatch slurm/glimmer-test.sh
# It checks the isolation, loads the model, asks one question, has opencode write and fix a small program,
# and reports the GPU memory used. The settings below are for MIT ORCD; sbatch options override them, e.g.
#   sbatch -p mit_preemptable --gres=gpu:h100:1 slurm/glimmer-test.sh
#SBATCH --job-name=isoenv-glimmer
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=%x-%j.out
# ORCD's compute nodes have Apptainer only as a module.
if ! command -v apptainer >/dev/null; then
  type -t module >/dev/null || . /etc/profile
  module load "${APPTAINER_MODULE:-apptainer/1.4.2}"
fi
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# ORCD's advice: stop if the job sees GPUs it was not given. The guard comes with the orcd-remote skill.
guard="${ORCD_ALLOC_GUARD:-$HOME/.orcd-jobs/orcd_alloc_guard.py}"
if [ -f "$guard" ]; then python3 "$guard" || exit 1
else echo "note: $guard not found, so the GPU allocation was not checked"; fi

./container.sh check
project="workspace/glimmer-test-${SLURM_JOB_ID:-$$}"
mkdir -p "$project" && git -C "$project" init -q
rc=0
LLM_PROFILE="${LLM_PROFILE:-glimmer}" ./container.sh bash -s "$PWD/$project" <<'INSIDE' || rc=$?
fail=0
step() { echo; echo "== $1"; shift; "$@" </dev/null || { echo "FAILED (exit $?)"; fail=1; }; }
step "load the model" assistant.sh serve || exit 1
[ $fail = 0 ] || exit 1
step "GPU memory with the model loaded" nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
step "one question" assistant.sh doctor --require-offline --smoke
step "opencode writes a program" timeout 600 assistant.sh opencode --dir "$1" -- run \
  "Write primes.py with a function primes(n) that returns a list of all primes below n, and test_primes.py that checks primes(20) with a plain assert. Do not run anything."
step "the program works" bash -c 'cd "$1" && python3 -c "from primes import primes; assert primes(20) == [2, 3, 5, 7, 11, 13, 17, 19]; print(\"correct\")"' _ "$1"
step "GPU memory after use" nvidia-smi --query-gpu=memory.used --format=csv
echo; echo "== speed"; grep -E "eval time|tokens per second" run/llm.log | tail -6
assistant.sh stop
exit $fail
INSIDE
echo
if [ $rc = 0 ]; then echo "PASSED. The files opencode wrote are in $project"; else echo "FAILED; see the messages above"; fi
exit $rc
