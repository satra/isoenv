#!/bin/bash
# Install the assistant and Muse Glimmer in the container, in a CPU job. From the isoenv folder:
#   ISOENV_ACCEPT_ONLINE=1 sbatch slurm/install.sh
# A job has nobody to ask, so that setting is your yes to using the internet. Options for assistant.sh install
# can follow, e.g. --model coder30b. The settings below are for MIT ORCD; sbatch options override them.
#SBATCH --job-name=isoenv-install
#SBATCH --partition=mit_normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ $# -gt 0 ] || set -- --model glimmer
./container.sh assistant.sh install "$@"
