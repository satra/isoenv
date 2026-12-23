# isoenv: AI coding and machine learning on a machine with no internet

isoenv downloads what you need once, while online. After that, everything runs on your own Linux machine
with the network off. It comes in separate parts; install only the ones you want.

| Script | What it gives you | Needs |
|---|---|---|
| `./assistant.sh` | A coding assistant: an open model on your GPU, used through **aider** or **opencode** | NVIDIA GPU, 24 GB (16 GB for the smallest model); about 25 GB of disk |
| `./ml.sh` | Python environments for tabular machine learning: scikit-learn, skrub, pydra-ml, TabICLv2 | about 15 GB of disk; a GPU helps |
| `./clef.sh` | **Clef**, a model that answers multiple-choice questions with probabilities | NVIDIA GPU; about 30 GB of disk |
| `./bundle.sh` | Packs whatever you installed for a machine that never goes online | |

`ml.sh` and `clef.sh` are described in [docs/machine-learning.md](docs/machine-learning.md). The rest of this page is
about the assistant and what all the scripts share.

## 1. Get it

```bash
git clone https://github.com/satra/isoenv.git
cd isoenv
```

You need x86-64 Linux, `git`, `curl`, and the NVIDIA driver. Everything else is installed for you, inside
this folder, by **uv** (a Python installer, which is itself installed if missing).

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
> not a wall. For a guarantee, block outgoing traffic at the machine or network level.

## 3. Install the assistant

On the GPU machine, while online:

```bash
./assistant.sh install                     # Qwen3-Coder, the default model
./assistant.sh install --model glimmer     # or Muse Glimmer 1.5
```

This downloads llama.cpp (the program that runs the model), aider, opencode and the model. Then disconnect and check:

```bash
./assistant.sh doctor --require-offline --smoke
```

Every line should say `[ok]`. `--smoke` asks the model one question.

### Models

| `--model` | Model | File | GPU memory (estimate) | Context |
|---|---|---|---|---|
| `coder30b` (default) | Qwen3-Coder 30B, 4-bit | 19 GB | 22 GB | 32K tokens |
| `coder30b-lite` | the same, 3-bit | 14 GB | 16 GB | 32K tokens |
| `glimmer` | Meta Muse Glimmer 1.5 30B, 4-bit | 16 GB | 20 GB | 128K tokens |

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

## 5. Move everything to a machine with no internet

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

## 6. Settings

Set these as environment variables, e.g. `LLM_REASONING=xhigh ./assistant.sh aider`.

| Setting | Default | Meaning |
|---|---|---|
| `ISOENV_ACCEPT_ONLINE` | not set | `1` accepts an internet connection in advance (section 2) |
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

## 7. If you used `setup.sh`

`setup.sh` still accepts its old commands and passes them to the new scripts, except `fetch` and `doctor`, which each script now
has for itself. After `git pull`, run `./assistant.sh install --only programs` once: the model server is now llama.cpp's own
program, not its Python version. Weights you already have are used as they are.

## 8. What has and has not been tested

Tested on a machine without a GPU, with the network blocked except for `install`:
- the internet check in every script: online and offline, with and without a terminal, and each answer
  (`python3 -m unittest discover tests` repeats this, with a pretend connection);
- `./assistant.sh install` for the programs, then serving a tiny stand-in model that has Muse Glimmer 1.5's structure and chat
  format, with the real llama.cpp release and isoenv's settings;
- aider, and opencode in the terminal, the browser and as a single command, each editing a file through a stand-in server;
- `./ml.sh install` with and without the fork, the tests of pydra-ml and `pydra_ext`, and TabICL and skrub's handling of
  categorical columns with scikit-learn 1.10;
- packing a bundle, and rebuilding everything from it with no network and no `uv`.

Not tested, because it needs a GPU: Muse Glimmer or Qwen3-Coder answering, the GPU memory figures, compiling
llama.cpp on older Linux, the vLLM backend, and Clef. The Hugging Face downloads were not run in this round either. Run each `doctor` first; it checks
most of this.

## Folder layout

| Folder | Contents |
|---|---|
| `workspace/` | your code |
| `lib/`, `tools/`, `conventions/`, `extensions/`, `patches/` | isoenv itself: the scripts' code, helpers, notes for the assistant, `pydra_ext`, the fork's fixes |
| `apps/` | llama.cpp and opencode |
| `envs/` | Python environments: `agent` (aider), `ml-upstream` and `ml` (machine learning), `clef`, `hf` (downloads) |
| `models/` | model files |
| `vendor/` | source code of pydra-ml and MedPFN |
| `locks/` | exact versions of everything downloaded |
| `cache/` | saved downloads, so environments can be rebuilt offline |
| `run/` | logs, ports, the password and settings of running servers |
