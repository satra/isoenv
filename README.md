# isoenv: AI coding and machine learning on a machine with no internet

isoenv downloads what you need once, while online. After that, everything runs on your own Linux machine
with the network off. It comes in separate parts; install only the ones you want.

| Script | What it gives you | Needs |
|---|---|---|
| `./assistant.sh` | A coding assistant: an open model on your GPU, used through **aider** or **opencode** | NVIDIA GPU, 24 GB (16 GB for the smallest model); about 25 GB of disk |
| `./ml.sh` | Python environments for tabular machine learning: scikit-learn, skrub, pydra-ml, TabICLv2 | about 15 GB of disk; a GPU helps |
| `./clef.sh` | **Clef**, a model that answers multiple-choice questions with probabilities | NVIDIA GPU; about 30 GB of disk |
| `./container.sh` | Runs any of these in an **Apptainer** container with no network, where only the folders you name are visible (section 5) | Apptainer; 260 MB of disk |
| `./bundle.sh` | Packs whatever you installed for a machine that never goes online | |

`ml.sh` and `clef.sh` are described in [docs/machine-learning.md](docs/machine-learning.md). The rest of this page is
about the assistant and what all the scripts share.

## Step by step: opencode in a terminal, with no network

This sets up the assistant in an Apptainer container and opens opencode on your project. Section 5 explains what the container
can and cannot see.

**1. Get isoenv**, on a disk with about 25 GB free (add 15 GB for `ml.sh`, 30 GB for `clef.sh`):

```bash
git clone https://github.com/satra/isoenv.git
cd isoenv
```

**2. Check that Apptainer is there.** On many clusters it is a module, and only works inside a job:

```bash
apptainer --version || module load apptainer
```

**3. Optional: give a Hugging Face token.** No model here needs one. It helps on shared networks, where Hugging Face may slow
down or block downloads without a login. Make a read-only token at <https://huggingface.co/settings/tokens>, then type:

```bash
read -rs HF_TOKEN && export HF_TOKEN      # paste the token and press Enter; it is not shown or kept in the shell history
```

An earlier `hf auth login` is not used. The container gives the token to `install` only, never to the assistant.

**4. Install, while online.** Each command asks before it uses the network:

```bash
./container.sh assistant.sh install                   # the assistant and Muse Glimmer
TORCH_BACKEND=cu128 ./container.sh ml.sh install      # optional: machine learning tools
TORCH_BACKEND=cu128 ./container.sh clef.sh install    # optional: Clef
unset HF_TOKEN
```

This step needs no GPU. `TORCH_BACKEND` names the CUDA version for PyTorch; without it, an install on a machine with no GPU gets
a PyTorch that cannot use one. In a batch job, set `ISOENV_ACCEPT_ONLINE=1`, as nobody can answer the question.

**5. Check, on the GPU machine.** From here on the container has no network. Every line should say `[ok]`:

```bash
./container.sh check
./container.sh assistant.sh doctor --require-offline --smoke
```

**6. Open opencode on your project**, in the same terminal:

```bash
./container.sh assistant.sh opencode --dir /path/to/project
```

The model loads first, then opencode fills the terminal. Type what you want in plain English and press Enter. opencode edits files
directly and asks before it runs a command. Type `/exit` to leave; this also stops the model and frees the GPU. Then look at what
changed with `git diff`, and commit what you want to keep: opencode does not commit, and its session history is not kept.

On a cluster, do steps 5 and 6 in an interactive GPU job. "On a Slurm cluster" in section 5 has the commands for MIT ORCD.

## 1. Get it

```bash
git clone https://github.com/satra/isoenv.git
cd isoenv
```

You need x86-64 Linux, `git`, `curl`, and the NVIDIA driver. Everything else is installed for you, inside
this folder, by **uv** (a Python installer, itself placed in `bin/` if missing).

## 2. The internet check

Every script first checks whether the machine is connected to the internet. If it is, the script says so and
asks before doing anything:

```
[isoenv] This machine is connected to the internet.
[isoenv] This step does not need it: ./assistant.sh aider
[isoenv] To be sure nothing leaves the machine, answer no, disconnect, and run it again.
[isoenv] Go on while connected? [y/N]
```

- Only `y` or `yes` goes on. Anything else stops, and nothing is run.
- With no connection there is no question. `install` is the exception: it needs a connection, says so, and asks.
- One command asks once. Scripts started by an accepted command do not ask again.
- With no terminal to ask on (a batch job, cron), the script stops. To accept in advance, set
  `ISOENV_ACCEPT_ONLINE=1` for that job.
- The assistant is never asked. If the network comes on during a session, the scripts it starts stop, and it is
  told to tell you.
- Printing help is the one thing that skips the check.

To find out, the check contacts huggingface.co, pypi.org, github.com, 1.1.1.1 and 8.8.8.8. It sends nothing about you or your
code. It cannot cover programs started outside these scripts, such as a Jupyter kernel or
`envs/<name>/bin/python`.

> The programs are also told to stay offline and to send no usage statistics. All of this is a safety rail,
> not a wall. For a guarantee, use the container (section 5), or block outgoing traffic at the machine or network level.

## 3. Install the assistant

On the GPU machine, while online:

```bash
./assistant.sh install                      # Muse Glimmer 1.5, the default model
./assistant.sh install --model coder30b     # or Qwen3-Coder
```

This downloads llama.cpp (the program that runs the model), aider, opencode and the model. Then disconnect and check:

```bash
./assistant.sh doctor --require-offline --smoke
```

Every line should say `[ok]`. `--smoke` asks the model one question.

### Models

| `--model` | Model | File | GPU memory (estimate) | Context |
|---|---|---|---|---|
| `glimmer` (default) | Meta Muse Glimmer 1.5 30B, 4-bit | 16 GB | 20 GB | 128K tokens |
| `coder30b` | Qwen3-Coder 30B, 4-bit | 19 GB | 22 GB | 32K tokens |
| `coder30b-lite` | the same, 3-bit | 14 GB | 16 GB | 32K tokens |

The model you install last is the one used from then on. To switch between installed models, stop the server and run
`install --model <name> --only weights` again (nothing is downloaded twice), or set `LLM_PROFILE=<name>` for one command.

**Muse Glimmer** thinks before it answers, so it is slower per answer. `LLM_REASONING` sets how much: `low`, `medium`,
`high` (the default here) or `xhigh`. Meta publishes three kinds of weights, and isoenv uses the first:

| Weights | GPUs they suit |
|---|---|
| 4-bit GGUF (`Muse-Glimmer-1.5-30B-GGUF`) | NVIDIA GPUs with 24 GB or more, including those older than Blackwell (RTX 3090, 4090, A5000, L4) |
| NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4`) | Blackwell only (RTX 50 series, RTX Pro 6000, B200) |
| Full precision (`Muse-Glimmer-1.5-30B`, 60 GB) | 80 GB or more (H100, H200, B200) |

The last two need test versions of SGLang or vLLM, usually from a container image, so isoenv does not install them.
A larger or newer GPU runs the 4-bit file too.

### Older Linux

The ready-made llama.cpp needs glibc 2.38 or newer (Ubuntu 24.04 or later; `ldd --version` shows yours). On an older
system, `install` compiles it instead, which needs the CUDA toolkit (`nvcc`) and `cmake`.

## 4. Daily use

Put your code in `workspace/`, ideally as a git repository, or point `--dir` at any project folder:

```bash
cp -r /path/to/my-project workspace/
./assistant.sh aider                              # edits files, commits every change
./assistant.sh opencode                           # agent with a full-screen terminal interface
./assistant.sh opencode --web                     # the same in a browser on this machine
./assistant.sh aider --dir ~/code/other-project
```

- **aider** changes the files you talk about and saves each change as a git commit, so you can review it (`git log -p`)
  or undo it (`git revert`).
- **opencode** works more on its own: it searches the project, edits files, and asks before it runs a command. It
  does not commit. Its web search and page reading are switched off. The browser version asks for a login: user name
  `opencode`, password in `run/api_key`.
- Arguments after `--` go to the program itself: `./assistant.sh opencode -- run "add a test for load_table"`.

The model server starts when needed and keeps running. `./assistant.sh stop` frees the GPU, and `./assistant.sh serve`
starts it again. It answers only on this machine, with a password (`run/api_key`), and speaks the OpenAI protocol, so other
local tools can use it too.

The assistant reads `conventions/general.md`. Where `ml.sh` is installed, it also reads the machine learning notes and can
run code in those environments.

## 5. Run it in a container

`./container.sh` goes in front of any isoenv command. It needs Linux with
[Apptainer](https://apptainer.org/docs/admin/main/installation.html), but no administrator rights.

```bash
./container.sh assistant.sh install                      # once, online; asks first
./container.sh check                                     # shows what the container can and cannot reach
./container.sh assistant.sh doctor --require-offline --smoke
./container.sh assistant.sh opencode                     # work in workspace/
./container.sh assistant.sh aider --dir ~/code/project   # work on another project
```

| | Inside the container |
|---|---|
| Network | None. Only `install` has a connection, and it asks first. |
| Can change | `workspace/`, and the project given with `--dir` (its whole git repository) |
| Can read | this isoenv folder |
| Cannot see | the rest of your home folder, other disks, SSH keys, running programs, your environment variables |

The network is off because the container has no connection of its own, so there is no question to answer. The first program
inside checks this and stops if it finds a connection. If Apptainer cannot turn the network off on your machine, the
command fails instead of running open.

**Give it one more folder** with `--read` (look only) or `--share` (look and change), before the command:

```bash
./container.sh --read ~/data --share ~/results assistant.sh opencode --dir ~/code/project
```

Your home folder, `/`, and folders that hold isoenv are refused.

Good to know:
- During `install` the network is on, and the container can write downloads into this folder, but not change the scripts.
- Each command starts its own model server and stops it at the end, so the model loads each time. `serve` and
  `opencode --web` are refused, because nothing outside could reach them. opencode's session history is not kept.
- The assistant can change any file in a project you share, including tests and `.git/hooks`. Read its changes before you run
  that project outside the container.
- The container shares the Linux kernel and the GPU driver with your machine. It is a strong fence against accidents and a
  misled assistant, not a virtual machine.
- If the machine cannot use image files, the image is unpacked into a folder instead. If it was downloaded on one machine and
  fails on another, delete `cache/container/` and run it again.

### On a Slurm cluster (MIT ORCD)

Clone isoenv onto scratch or project storage, not the home folder: it needs about 25 GB. Then, from the isoenv folder:

```bash
ISOENV_ACCEPT_ONLINE=1 sbatch slurm/install.sh     # CPU job: downloads the programs and Muse Glimmer
sbatch slurm/glimmer-test.sh                       # GPU job, after the first has finished
```

A job has nobody to ask, so `ISOENV_ACCEPT_ONLINE=1` is your yes. The second job checks the isolation, loads the model, asks one
question, has opencode write a small program and runs it, and reports speed and GPU memory. The last line of
`isoenv-glimmer-<job>.out` is `PASSED` or `FAILED`. Both use ORCD's partitions; `sbatch` options override them, e.g.
`sbatch -p mit_preemptable --gres=gpu:h100:1 slurm/glimmer-test.sh`.

To work interactively, start a job with a GPU, load Apptainer, and use the same commands:

```bash
srun --pty -p mit_normal_gpu --gres=gpu:l40s:1 -c 8 --mem=48G -t 2:00:00 bash
module load apptainer/1.4.2
./container.sh assistant.sh opencode --dir /path/to/project
```

The container also gets around the older Linux on ORCD, where llama.cpp would have to be compiled.

## 6. Move everything to a machine with no internet

On the online machine, after installing:

```bash
./bundle.sh pack /data/isoenv-offline.tar
```

Copy the file over. On the other machine:

```bash
mkdir isoenv && tar -xf isoenv-offline.tar -C isoenv && cd isoenv
./assistant.sh install --offline          # the same for ml.sh and clef.sh, if you installed them
./assistant.sh doctor --smoke
```

The bundle leaves out `workspace/` (your code) and pydra-ml results. It includes `uv` and Python, so the other machine
needs only its NVIDIA driver. Both machines need x86-64 Linux.

## 7. Settings

Set these as environment variables, e.g. `LLM_REASONING=xhigh ./assistant.sh aider`.

| Setting | Default | Meaning |
|---|---|---|
| `ISOENV_ACCEPT_ONLINE` | not set | `1` accepts an internet connection in advance (section 2) |
| `HF_TOKEN` | not set | Hugging Face token, used by `install` only. No model here needs one; it avoids limits on downloads without a login |
| `LLM_PROFILE` | the model installed last | which model to use for this command |
| `LLM_REASONING` | `high` | how much Muse Glimmer thinks: `low`, `medium`, `high`, `xhigh` |
| `LLM_PORT`, `CLEF_PORT` | `8080`, `8090` | local ports; the next free one is used if taken |
| `LLAMA_CPP_TAG`, `LLAMA_CPP_CUDA` | `b13660`, `12.8` | llama.cpp release and its CUDA version |
| `OPENCODE_VERSION` | `1.19.6` | opencode release |
| `LLM_BACKEND` | `llamacpp` | `vllm` serves Qwen3-Coder with vLLM instead: slower to start, faster for several assistants at once (`VLLM_GPU_UTIL`, `VLLM_KV_DTYPE`) |
| `CLEF_VARIANT` | `flash` | `flash` (small) or `full` |
| `PYDRA_ML_UPSTREAM_REPO`, `PYDRA_ML_UPSTREAM_REF` | nipype/pydra-ml, `master` | which pydra-ml to install |
| `PYDRA_ML_REPO`, `PYDRA_ML_REF`, `PYDRA_ML_PATCH` | maedbhk fork, `master`, `1` | the fork, and whether to apply isoenv's fixes |
| `MEDPFN_REPO`, `MEDPFN_REF` | huthvincent/MedPFN, `v0.1.0` | which MedPFN |
| `TORCH_BACKEND` | chosen automatically | force a PyTorch build, e.g. `cu128` |

Downloaded programs are checked against known checksums, and Muse Glimmer is pinned to one commit. `locks/` records the exact
version of everything else.

## 8. If you used `setup.sh`

`setup.sh` still accepts its old commands and passes them to the new scripts, except `fetch` and `doctor`, which each script now
has for itself. After `git pull`, run `./assistant.sh install --only programs` once: the model server is now llama.cpp's own
program, not its Python version. The default model is now Muse Glimmer. To keep using the Qwen3-Coder weights you already have,
run `./assistant.sh install --model coder30b --only programs` instead.

## 9. What has and has not been tested

Tested on a machine without a GPU, with the network blocked except for `install`:
- the internet check in every script: online and offline, with and without a terminal, and each answer
  (`python3 -m unittest discover tests` repeats this, with a pretend connection);
- `./assistant.sh install` for the programs, then serving a tiny stand-in model that has Muse Glimmer 1.5's structure and chat
  format, with the real llama.cpp release and isoenv's settings;
- aider, and opencode in the terminal, the browser and as a single command, each editing a file through a stand-in server;
- `./ml.sh install` with pydra-ml from December 23, 2026 (commit `7c58ed7`), also with `--with-tabpfn`: all tests of pydra-ml and `pydra_ext` pass with
  scikit-learn 1.10 and 1.9, a spec with categories runs to the end, and converted fork specs give the fork's scores.
  TabICL's code works with scikit-learn 1.10;
- `./container.sh` with Apptainer 1.4.2 as an ordinary user: installing the assistant's programs and `ml.sh`, whose pydra-ml tests
  also pass inside; no route to the internet from inside; files
  outside the shared folders and isoenv's own scripts out of reach; aider and opencode editing a project; a machine that
  cannot use image files; and the guard, by starting the container with a network on purpose;
- packing a bundle, and rebuilding everything from it with no network and no `uv`.

Not tested, because it needs a GPU: Muse Glimmer or Qwen3-Coder answering, the GPU memory figures, compiling
llama.cpp on older Linux, the vLLM backend, Clef, and the GPU inside the container. The two Slurm jobs have not been run on a
cluster, and `clef.sh` has not been installed through the container. The Hugging Face downloads were not run in this round either. Run each `doctor` first; it checks
most of this.

## Folder layout

| Folder | Contents |
|---|---|
| `workspace/` | your code |
| `slurm/` | the two cluster jobs |
| `lib/`, `tools/`, `conventions/`, `extensions/`, `patches/` | isoenv itself: the scripts' code, helpers, notes for the assistant, `pydra_ext`, the fork's fixes |
| `apps/`, `bin/` | llama.cpp and opencode; uv |
| `envs/` | Python environments: `agent` (aider), `ml-upstream` and `ml` (machine learning), `clef`, `hf` (downloads) |
| `models/` | model files |
| `vendor/` | source code of pydra-ml and MedPFN |
| `locks/` | exact versions of everything downloaded |
| `cache/` | saved downloads, so environments can be rebuilt offline, and the container image |
| `run/` | logs, ports, the password and settings of running servers |
