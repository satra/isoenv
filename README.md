# isoenv: AI coding and machine learning on a machine with no internet

isoenv downloads what you need once, while online. After that, everything runs on your own Linux machine
with the network off. It comes in separate parts; install only the ones you want.

| Script | What it gives you | Needs |
|---|---|---|
| `./assistant.sh` | A coding assistant: an open model on your GPU, used through **aider** or **opencode** | NVIDIA GPU, 24 GB (16 GB for the smallest model); about 25 GB of disk |
| `./ml.sh` | Python environments for tabular machine learning: scikit-learn, skrub, statsmodels, pydra-ml, TabICLv2 | about 15 GB of disk; a GPU helps |
| `./clef.sh` | **Clef**, a model that answers multiple-choice questions with probabilities | NVIDIA GPU; about 30 GB of disk |
| `./container.sh` | Runs any of these in an **Apptainer** container with no network, where only the folders you name are visible (section 5) | Apptainer; 260 MB of disk |
| `./bundle.sh` | Packs whatever you installed for a machine that never goes online | |

`ml.sh` and `clef.sh` are described in [docs/machine-learning.md](docs/machine-learning.md). The rest of this page is
about the assistant and what all the scripts share.

## Step by step: opencode in a terminal, with no network

First, for both ways below, **get isoenv** on a disk with about 25 GB free (add 15 GB for `ml.sh`, 30 GB for `clef.sh`):

```bash
git clone https://github.com/satra/isoenv.git
cd isoenv
```

**Optional: give a Hugging Face token.** No model here needs one. It helps on shared networks, where Hugging Face may slow down
or block downloads without a login. Make a read-only token at <https://huggingface.co/settings/tokens>, then type:

```bash
read -rs HF_TOKEN && export HF_TOKEN      # paste the token and press Enter; it is not shown or kept in the shell history
```

An earlier `hf auth login` is not used. Only `install` uses the token; run `unset HF_TOKEN` after installing.

Then choose:
- **A.** You are already inside an isolated environment, such as a container, a virtual machine or a machine you disconnect.
- **B.** You are on an ordinary machine or cluster, and want isoenv to make the isolated environment with Apptainer.

### A. Already inside an isolated environment (no Apptainer)

The environment needs x86-64 Linux, `git`, `curl`, and access to the NVIDIA GPU. On Linux older than Ubuntu 24.04 (glibc below 2.38;
`ldd --version` shows yours), follow [Older Linux](#older-linux) in place of the first command in step 1.
If it is itself a container, the GPU has to be passed in when it is started, e.g. `docker run --gpus all` or `apptainer shell --nv`.

**1. Install, while the environment has a network.** Each command asks before it uses it:

```bash
./assistant.sh install          # the assistant and Muse Glimmer
./ml.sh install                 # optional: machine learning tools
./clef.sh install               # optional: Clef
```

If it never has a network, install on another machine and copy everything over as in section 6.

**2. Turn the network off and check.** Every line should say `[ok]`:

```bash
./assistant.sh doctor --require-offline --smoke
```

**3. Open opencode on your project:**

```bash
./assistant.sh opencode --dir /path/to/project
```

**4. When you are done**, free the GPU. The model keeps running after you leave opencode, so that it opens faster next time:

```bash
./assistant.sh stop
```

Here isoenv does not isolate anything itself: opencode can reach whatever the environment can.

### B. With Apptainer

isoenv starts a container with no network that sees only isoenv and your project. Section 5 has the details.

**1. Check that Apptainer is there.** On many clusters it is a module, and only works inside a job:

```bash
apptainer --version || module load apptainer
```

**2. Install, while online.** Each command asks before it uses the network:

```bash
./container.sh assistant.sh install      # the assistant and Muse Glimmer
./container.sh ml.sh install             # optional: machine learning tools
./container.sh clef.sh install           # optional: Clef
```

**3. Check, on the GPU machine.** From here on the container has no network. Every line should say `[ok]`:

```bash
./container.sh check
./container.sh assistant.sh doctor --require-offline --smoke
```

**4. Open opencode on your project:**

```bash
./container.sh assistant.sh opencode --dir /path/to/project
```

Leaving opencode also stops the model and frees the GPU.

On a cluster, do steps 3 and 4 in an interactive GPU job. "On a Slurm cluster" in section 5 has the commands for MIT ORCD.

### Good to know for both

- The model loads first, then opencode fills the terminal. Type what you want in plain English and press Enter. opencode edits
  files directly and asks before it runs a command. Type `/exit` to leave.
- opencode does not commit. Look at what changed with `git diff`, and commit what you want to keep.
- **To use aider instead**, write `aider` where the commands say `opencode`; `install` sets up both, with the same model. aider
  saves each change as a git commit, so you can undo it with `git revert`. It also leaves with `/exit`. Section 4 compares the two.
- Installing needs no GPU, but on a machine without one, put `TORCH_BACKEND=cu128` in front of the `ml.sh` and `clef.sh` installs.
  Otherwise they get a PyTorch that cannot use a GPU.
- In a batch job, set `ISOENV_ACCEPT_ONLINE=1` for the install, as nobody can answer the question.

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
| `glimmer` (default) | Meta Muse Glimmer 1.5 30B, 4-bit | 18 GB | 19 GB, measured | 128K tokens; up to 1M (below) |
| `coder30b` | Qwen3-Coder 30B, 4-bit | 19 GB | 22 GB | 32K tokens |
| `coder30b-lite` | the same, 3-bit | 14 GB | 16 GB | 32K tokens |

The model you install last is the one used from then on. To switch between installed models, stop the server and run
`install --model <name> --only weights` again (nothing is downloaded twice), or set `LLM_PROFILE=<name>` for one command.

**Images.** Muse Glimmer reads images; Qwen3-Coder does not. In opencode, name the file with `@`, such as `@plots/roc.png`, or
drag it into the terminal. In aider, use `/add plots/roc.png`. If you installed Muse Glimmer before this was added, run
`./assistant.sh install --only weights` online, which fetches the missing 1.7 GB file, then `./assistant.sh stop`.

**More context.** `LLM_CTX` sets how much the model can keep in view. `max` takes all the GPU memory that is free, leaving 1 GB:

```bash
./assistant.sh stop                                   # if the model is already running
LLM_CTX=max ./assistant.sh opencode --dir /path/to/project
```

A size works too, such as `LLM_CTX=256K`. The context in use is printed at the start. Muse Glimmer, with images, measured:

| Context | 128K (default) | 256K | 512K | 1M (its limit) |
|---|---|---|---|---|
| GPU memory | 19 GB | 20 GB | 24 GB | 31 GB |

With `max`, stop the assistant before using the GPU for `ml.sh` or `clef.sh`. A long conversation also takes longer to read: about
1,500 tokens per second on an A100.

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
system, such as Ubuntu 22.04, `install` compiles it instead, which needs NVIDIA's CUDA compiler (`nvcc`), its libraries, and
`cmake`. These commands put them in `build-tools/` (about 4 GB), without administrator rights. Run them in the isoenv
folder, online, on the machine with the GPU:

```bash
export MAMBA_ROOT_PREFIX=$PWD/cache/mamba
mkdir -p bin
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C . bin/micromamba
bin/micromamba create -y -p $PWD/build-tools -c conda-forge \
    cuda-version=12.8 cuda-nvcc cuda-nvml-dev cuda-libraries-dev cmake make cxx-compiler
bin/micromamba run -p $PWD/build-tools env CUDAARCHS=native ./assistant.sh install
```

- **Keep `build-tools/`, and do not move or rename the isoenv folder.** The compiled llama.cpp loads its CUDA libraries from there;
  without them it cannot use the GPU. After installing, use `./assistant.sh` as usual, without micromamba.
- `CUDAARCHS=native` compiles for the GPU in this machine only. Without it, the compiler builds for 13 kinds of GPU, which takes
  much more time and space.
- "No space left on device" means `/tmp` is too small: run `mkdir -p cache/tmp && export TMPDIR=$PWD/cache/tmp`, then the last
  command again.
- With Apptainer, `./container.sh` avoids all this (section 5).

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

A bundle does not work for the assistant on Linux older than Ubuntu 24.04: there, `install --offline` has to compile llama.cpp, which
needs a network. Use `./container.sh` on that machine instead (section 5), or compile there while it is online ("Older Linux" in section 3).

## 7. Settings

Set these as environment variables, e.g. `LLM_REASONING=xhigh ./assistant.sh aider`.

| Setting | Default | Meaning |
|---|---|---|
| `ISOENV_ACCEPT_ONLINE` | not set | `1` accepts an internet connection in advance (section 2) |
| `HF_TOKEN` | not set | Hugging Face token, used by `install` only. No model here needs one; it avoids limits on downloads without a login |
| `LLM_PROFILE` | the model installed last | which model to use for this command |
| `LLM_CTX` | the model's default | context length: tokens (`262144`, `256K`) or `max`, all that fits on the GPU (section 3) |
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

Tested on MIT ORCD on December 29, 2026, on an NVIDIA A100 (80 GB) with the network off:
- `slurm/install.sh` and `slurm/glimmer-test.sh`, and installing `ml.sh` and `clef.sh` through the container, with their Hugging Face
  downloads;
- Muse Glimmer through opencode and aider, each fixing a bug and adding a function in a small project. It used 17 GB of GPU memory
  with its full 128K context, loaded in about 50 to 75 seconds, and wrote about 50 tokens per second;
- opencode's terminal interface, both ways described at the top of this page. For way A, that was a plain Apptainer container in which
  `./assistant.sh` ran directly;
- Clef-flash with `decide` and `serve` (about 8 GB of GPU memory), TabICLv2, and a small pydra-ml run on the GPU.

Also tested there, in an Ubuntu 22.04 container: compiling llama.cpp as described under "Older Linux", then Muse Glimmer through
opencode with the network off.

Tested on December 30, 2026, in the same Ubuntu 22.04 container, with the network off: a picture read through opencode and aider;
`LLM_CTX=max`, which gave 1M tokens on the empty A100 and 331K with about 22 GB free; there, a prompt of over 100,000 tokens with
a large picture; and statsmodels in the `ml.sh` environment.

Not tested: a GPU with 24 GB, Qwen3-Coder, the vLLM backend, the full Clef model, installing with
`HF_TOKEN` set, and aider's interactive terminal use with a real model. Run each `doctor` first; it checks most of this.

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
