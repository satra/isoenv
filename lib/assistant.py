"""assistant.sh: a coding assistant that runs on this machine (standard library only).

  ./assistant.sh install [--model coder30b]  online, once: programs and model weights
  ./assistant.sh aider                       terminal assistant that edits files and commits each change
  ./assistant.sh opencode [--web]            agent with a full-screen terminal interface, or in a browser
  ./assistant.sh serve | stop | doctor       the model server on its own, and a check of the setup

It needs nothing from ml.sh or clef.sh.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.request
import zlib
from pathlib import Path

from common import (APPS, CACHE, CODE, ENVS, LOCKS, MODELS, ROOT, RUN, WORK, Report, api_key, base_env,
                    check_online, choose_port, freeze, gpu_info, hf_get, make_env, pip, port, py, run, say,
                    server_running, start_background, stop_server)

# ---- coding models (GGUF files served by llama.cpp) ----------------------------
# gpu_gb: total GPU memory the model needs with its default context (weights + context + work space).
# These are estimates from file sizes; `serve` stops early on a smaller GPU.
QWEN = dict(repo="unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", ctx=32768, max_output=8192,
            # q8_0 context memory needs flash attention
            server=["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
            sampling={"temperature": 0.3, "top_p": 0.8, "top_k": 20})
MODELS_AVAILABLE = {
    "coder30b": dict(QWEN, file="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", gpu_gb=22,
                     about="Qwen3-Coder 30B, 4-bit, 19 GB file"),
    "coder30b-lite": dict(QWEN, file="Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf", gpu_gb=16,
                          about="Qwen3-Coder 30B, 3-bit, 14 GB file; leaves room for small GPU jobs"),
    # Muse Glimmer 1.5 30B. Meta trained these 4-bit weights for 24/32 GB GPUs older than Blackwell
    # (their NVFP4 files need a Blackwell GPU, and the full-precision ones are 60 GB). Only 13 of its
    # 52 layers keep the whole context, so 128K tokens take under 2 GB.
    "glimmer": dict(repo="meta-models/Muse-Glimmer-1.5-30B-GGUF",
                    revision="916bf4e6737f6e99751310a7d4c569f21da516aa",
                    file="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                    images="mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",  # the part that reads images
                    ctx=131072, max_output=32768, gpu_gb=20,
                    server=[], reasoning=True,
                    sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64},  # from the model card
                    about="Meta Muse Glimmer 1.5 30B, 4-bit, 18 GB of files; reads images, thinks before it answers"),
}
CHOICE = MODELS / "llm" / "default-model"  # written by install, read by every later command
CTX = os.environ.get("LLM_CTX")  # context length: a number of tokens, such as 262144 or 256K, or "max"
REASONING = os.environ.get("LLM_REASONING", "high")  # glimmer only: low, medium, high or xhigh

# vLLM instead of llama.cpp: LLM_BACKEND=vllm (Qwen3-Coder only)
LLM_BACKEND = os.environ.get("LLM_BACKEND", "llamacpp")
DEFAULT_MODEL = "coder30b" if LLM_BACKEND == "vllm" else "glimmer"
VLLM_REPO = os.environ.get("VLLM_REPO", "cyankiwi/Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit")
VLLM_GPU_UTIL = os.environ.get("VLLM_GPU_UTIL", "0.90")  # fraction of VRAM vLLM reserves
VLLM_KV_DTYPE = os.environ.get("VLLM_KV_DTYPE", "auto")  # "fp8" saves VRAM; check your GPU supports it

# ---- programs --------------------------------------------------------------------
# Official llama.cpp release: understands Muse Glimmer 1.5's tool calls (added Dec 21, 2026).
LLAMA_TAG = os.environ.get("LLAMA_CPP_TAG", "b13660")
LLAMA_CUDA = os.environ.get("LLAMA_CPP_CUDA", "12.8")
LLAMA_URL = "https://github.com/ggml-org/llama.cpp/releases/download"
OPENCODE_VERSION = os.environ.get("OPENCODE_VERSION", "1.19.6")
RIPGREP_VERSION = "16.0.0"  # opencode searches files with it, and would otherwise download it on first use
OPENCODE_URL = "https://registry.npmjs.org/opencode-linux-x64/-"
SHA256 = {
    "llama-b13660-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "0dc07122a65218c7504208da84296efd4064bbd0e80d8707796e278a18646f02",
    "cudart-llama-b13660-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "50bd0e91d214972765beb92081e73f31416be468e3bdf5448407197efa6a2577",
    "ripgrep-16.0.0-x86_64-unknown-linux-musl.tar.gz":
        "54268ab4643c00a290a29b0086066d64b3f56236dd805ec64629a86f9bd29fd0",
    "opencode-linux-x64-1.19.6.tgz": "378f7ba827c63e61390e35b9b26336c56b202bfe71a531cd10b488da771321ff",
}
LLAMA_SERVER = APPS / "llama.cpp" / "llama-server"
OPENCODE = APPS / "opencode" / "opencode"

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local server: never via a proxy


def model_name() -> str:
    name = os.environ.get("LLM_PROFILE") or (CHOICE.read_text().strip() if CHOICE.exists() else DEFAULT_MODEL)
    if name not in MODELS_AVAILABLE:
        sys.exit(f"unknown model '{name}'; choose one of: {', '.join(MODELS_AVAILABLE)}")
    return name


def model() -> dict:
    return MODELS_AVAILABLE[model_name()]


def weights() -> Path:
    if LLM_BACKEND == "vllm":
        if model().get("reasoning"):
            sys.exit("LLM_BACKEND=vllm serves Qwen3-Coder only; use the default backend for glimmer")
        return MODELS / "vllm-coder"
    return MODELS / "llm" / model()["file"]


def images_file() -> Path | None:
    """The file that lets the model read images, if this model has one and it is installed."""
    f = MODELS / "llm" / model().get("images", "-")
    return f if LLM_BACKEND != "vllm" and f.exists() else None


def weights_ready() -> bool:
    w = weights()
    return (w / "config.json").exists() if LLM_BACKEND == "vllm" else w.exists()


def installed() -> bool:
    return weights_ready() and (LLAMA_SERVER.exists() or LLM_BACKEND == "vllm")


# ---- install -----------------------------------------------------------------------
def download(url: str) -> Path:
    """Fetch a file into cache/downloads (kept, so installs can be repeated offline) and check it."""
    name = url.rsplit("/", 1)[1]
    dest = CACHE / "downloads" / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(name + ".part")
        run(["curl", "-fL", "--retry", "5", "--retry-all-errors", "-C", "-", "-o", part, url])  # resumes
        part.rename(dest)
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    want = SHA256.get(name)
    if want and h.hexdigest() != want:
        dest.unlink()
        sys.exit(f"{name} does not match its expected checksum; deleted it. Run install again.")
    if not want:
        say(f"note: no checksum on file for {name}; got sha256 {h.hexdigest()}")
    LOCKS.mkdir(exist_ok=True)
    lock = LOCKS / "programs.txt"
    old = [l for l in lock.read_text().splitlines() if f"  {name}" not in l] if lock.exists() else []
    lock.write_text("\n".join(old + [f"{h.hexdigest()}  {name}"]) + "\n")
    return dest


def unpack(archive: Path, dest: Path, strip: int = 1) -> None:
    """Extract an archive into dest without its top folder(s)."""
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            parts = Path(m.name).parts[strip:]
            if parts:
                m.name = str(Path(*parts))
                t.extract(m, dest, filter="data")


def llama_works() -> tuple[bool, str]:
    r = subprocess.run([str(LLAMA_SERVER), "--version"], capture_output=True, text=True)
    return r.returncode == 0, (r.stderr + r.stdout).strip()


def install_llama() -> None:
    d = APPS / "llama.cpp"
    names = [f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-{LLAMA_CUDA}-x64.tar.gz",
             f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-{LLAMA_CUDA}-x64.tar.gz"]  # CUDA libraries
    archives = [download(f"{LLAMA_URL}/{LLAMA_TAG}/{n}") for n in names]
    shutil.rmtree(d, ignore_errors=True)
    for a in archives:
        unpack(a, d)
    ok, out = llama_works()
    if ok:
        say(f"llama.cpp: {out.splitlines()[0]}")
        return
    say(f"the ready-made llama.cpp does not run here: {out.splitlines()[-1] if out else 'no message'}")
    if not (shutil.which("nvcc") and shutil.which("cmake")):
        sys.exit("It needs glibc 2.38 or newer (Ubuntu 24.04 or later). On an older system, llama.cpp has to be "
                 "compiled, which needs the CUDA compiler (nvcc) and cmake. README.md, under 'Older Linux', has the "
                 "commands to get them without administrator rights.")
    say("compiling llama.cpp with CUDA instead (several minutes)")
    src = CACHE / "llama.cpp-src"
    shutil.rmtree(src, ignore_errors=True)
    run(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG,
         "https://github.com/ggml-org/llama.cpp", src])
    run(["cmake", "-S", src, "-B", src / "build", "-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release",
         "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON"])
    run(["cmake", "--build", src / "build", "--target", "llama-server", "-j", os.cpu_count() or 4])
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(src / "build" / "bin", d, symlinks=True)
    ok, out = llama_works()
    if not ok:
        sys.exit(f"the compiled llama.cpp does not run either: {out[-300:]}")


def install_opencode() -> None:
    a = download(f"{OPENCODE_URL}/opencode-linux-x64-{OPENCODE_VERSION}.tgz")
    rg = download("https://github.com/BurntSushi/ripgrep/releases/download/"
                  f"{RIPGREP_VERSION}/ripgrep-{RIPGREP_VERSION}-x86_64-unknown-linux-musl.tar.gz")
    shutil.rmtree(OPENCODE.parent, ignore_errors=True)
    unpack(a, OPENCODE.parent, strip=2)
    unpack(rg, OPENCODE.parent / "ripgrep")
    r = subprocess.run([str(OPENCODE), "--version"], capture_output=True, text=True, env=opencode_env())
    if r.returncode != 0:
        sys.exit(f"opencode does not run here: {(r.stderr + r.stdout).strip()[-300:]}")
    say(f"opencode {r.stdout.strip()}")


def install_aider(offline: bool) -> None:
    make_env("agent", "3.12", offline)  # aider needs Python 3.12 or older
    pip("agent", "aider-chat", offline=offline)
    freeze("agent")


def cmd_install(a) -> None:
    if a.model:
        os.environ["LLM_PROFILE"] = a.model
    m = model()
    want = set(a.only or ["programs", "weights"])
    if a.offline:
        want.discard("weights")  # weights are plain files; there is nothing to rebuild
        # repeat what was installed online
        a.tools = ["aider"] * (LOCKS / "agent.txt").exists() + ["opencode"] * OPENCODE.exists()
    if "programs" in want:
        if LLM_BACKEND == "vllm":
            make_env("vllm", "3.12", a.offline)
            pip("vllm", "vllm", offline=a.offline)  # vLLM pins its own matching torch
            freeze("vllm")
        else:
            install_llama()
        for tool in a.tools:
            install_aider(a.offline) if tool == "aider" else install_opencode()
    if "weights" in want:
        check_gpu(m, stop=False)
        if LLM_BACKEND == "vllm":
            weights()  # refuses glimmer
            hf_get(VLLM_REPO, local_dir=MODELS / "vllm-coder")
        else:
            say(f"{model_name()}: {m['about']}")
            hf_get(m["repo"], [m["file"]] + [m["images"]] * ("images" in m), MODELS / "llm", revision=m.get("revision"))
    if a.model or "weights" in want:
        CHOICE.parent.mkdir(parents=True, exist_ok=True)
        CHOICE.write_text(model_name() + "\n")
    WORK.mkdir(exist_ok=True)
    say("done. Disconnect the network, then run: ./assistant.sh doctor --smoke")


def gpus() -> list[tuple[str, float]]:
    """(name, total GB) of the GPUs llama.cpp can use; works in containers without nvidia-smi."""
    out = subprocess.run([str(LLAMA_SERVER), "--list-devices"], capture_output=True, text=True).stdout
    return [(m[1], int(m[2]) / 1024) for m in re.finditer(r"CUDA\d+: (.+?) \((\d+) MiB", out)]


def check_gpu(m: dict, stop: bool) -> None:
    """Compare the GPU with what the model needs, before a long download or a slow failure."""
    if LLM_BACKEND == "vllm" or not LLAMA_SERVER.exists():
        return
    found = gpus()
    total = sum(gb for _, gb in found)
    if total >= m["gpu_gb"] - 0.5:
        return
    have = f"{total:.0f} GB of GPU memory ({', '.join(n for n, _ in found)})" if found else "no NVIDIA GPU that llama.cpp can use"
    msg = f"{model_name()} needs about {m['gpu_gb']} GB of GPU memory; this machine has {have}."
    if stop:
        sys.exit(f"{msg} Choose a smaller model, or run ./assistant.sh serve --gpu-layers N to keep only N "
                 "layers on the GPU (slow; 0 uses the CPU alone).")
    say("WARNING: " + msg)


# ---- serve ----------------------------------------------------------------------------
def api() -> str:
    return f"http://127.0.0.1:{port('llm')}/v1"


def healthy() -> bool:
    """Our own server is running and has finished loading. The process check matters: another user's
    llama.cpp server on the same port would answer too."""
    if not server_running("llm"):
        return False
    try:
        req = urllib.request.Request(f"{api()}/models", headers={"Authorization": f"Bearer {api_key()}"})
        with _OPENER.open(req, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def context_size(text: str) -> int | str:
    """262144, 256K, 1M or max."""
    t = text.strip().lower()
    if t == "max":
        return t
    m = re.fullmatch(r"(\d+)([km]?)", t)
    if not m or int(m[1]) == 0:
        raise argparse.ArgumentTypeError(f"context length '{text}': give a number of tokens, such as 262144 or 256K, or max")
    return int(m[1]) * {"": 1, "k": 1024, "m": 1024 * 1024}[m[2]]


def server_facts() -> tuple[int, bool]:
    """(context length, reads images) of the running server; the model's defaults if it does not say."""
    try:
        req = urllib.request.Request(api().removesuffix("/v1") + "/props", headers={"Authorization": f"Bearer {api_key()}"})
        with _OPENER.open(req, timeout=10) as r:
            d = json.load(r)
        return int(d["default_generation_settings"]["n_ctx"]), bool(d.get("modalities", {}).get("vision"))
    except Exception:
        return model()["ctx"], False


def server_command(p: int, ctx: int | str | None, gpu_layers: int) -> list:
    m = model()
    if LLM_BACKEND == "vllm":
        if ctx == "max":
            sys.exit("LLM_CTX=max works with llama.cpp only; give vLLM a number")
        return [ENVS / "vllm" / "bin" / "vllm", "serve", weights(), "--served-model-name", "local-coder",
                "--host", "127.0.0.1", "--port", p, "--max-model-len", ctx or m["ctx"],
                "--gpu-memory-utilization", VLLM_GPU_UTIL, "--kv-cache-dtype", VLLM_KV_DTYPE,
                "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
                "--enable-prefix-caching"]
    s = m["sampling"]
    cmd = [LLAMA_SERVER, "--model", weights(), "--alias", "local-coder", "--offline",
           "--host", "127.0.0.1", "--port", p, "--api-key-file", RUN / "api_key",
           "--n-gpu-layers", "all" if gpu_layers < 0 else gpu_layers,
           "--flash-attn", "on", "--jinja", "--no-ui",
           "--temp", s["temperature"], "--top-p", s["top_p"], "--top-k", s["top_k"], *m["server"]]
    if ctx == "max":  # the longest context that fits in the free GPU memory, leaving 1 GB
        cmd += ["--fit", "on", "--fit-target", 1024, "--fit-ctx", 32768]
    else:  # do not quietly shrink the context or move layers to the CPU
        cmd += ["--ctx-size", ctx or m["ctx"], "--fit", "off"]
    if images_file():
        cmd += ["--mmproj", images_file()]
    if m.get("reasoning"):
        cmd += ["--reasoning-effort", REASONING]
    return cmd


def serve(ctx: int | str | None = None, gpu_layers: int = -1, foreground: bool = False) -> None:
    running, asked = RUN / "llm.model", RUN / "llm.ctx"
    if ctx is None and CTX:
        try:
            ctx = context_size(CTX)
        except argparse.ArgumentTypeError as e:
            sys.exit(f"LLM_CTX: {e}")
    if healthy():
        if running.exists() and running.read_text().strip() != model_name():
            sys.exit(f"the server is running {running.read_text().strip()}, not {model_name()}; "
                     "run ./assistant.sh stop first")
        if ctx and (asked.read_text().strip() if asked.exists() else "") != str(ctx):
            sys.exit(f"the server is already running with a context of {server_facts()[0]:,} tokens; "
                     "run ./assistant.sh stop first to change it")
        say(f"server already up at {api()}")
        return
    if server_running("llm"):
        sys.exit("the model server is running but not answering yet; see run/llm.log, or run ./assistant.sh stop")
    if not weights_ready():
        sys.exit(f"the weights of {model_name()} are missing; run ./assistant.sh install --model {model_name()}")
    if LLM_BACKEND != "vllm" and not LLAMA_SERVER.exists():
        sys.exit("llama.cpp is missing; run ./assistant.sh install --only programs")
    if gpu_layers < 0:
        check_gpu(model(), stop=True)
    env = base_env(True)
    env["VLLM_API_KEY"] = api_key()  # also creates the key file that llama-server reads
    p = choose_port("llm")
    (RUN / "llm.port").write_text(f"{p}\n")  # the assistants and doctor read it via port()
    running.write_text(model_name() + "\n")
    asked.write_text(f"{ctx or model()['ctx']}\n")
    cmd = server_command(p, ctx, gpu_layers)
    if foreground:
        (RUN / "llm.pid").write_text(str(os.getpid()))
        os.execvpe(str(cmd[0]), [str(c) for c in cmd], env)
    start_background("llm", cmd, env, healthy, 600, f"{model_name()} ({weights().name})",
                     "If it mentions memory, try a smaller context (LLM_CTX), or another model (coder30b-lite is the smallest).")
    n, images = server_facts()
    say(f"coding model at {api()} (model name 'local-coder', key in run/api_key)")
    say(f"context: {n:,} tokens; images: {'yes' if images else 'no'}")


def stop() -> None:
    stop_server("llm", "coding model server")


# ---- the assistants -----------------------------------------------------------------------
def instructions() -> list[str]:
    """Notes for the model: general ones, plus the machine learning ones where ml.sh is installed."""
    have = ml_envs()
    names = ["general.md"] + ["ml.md"] * bool(have) + ["ml-fork.md"] * ("ml" in have)
    return [str(CODE / "conventions" / n) for n in names]


def ml_envs() -> list[str]:
    return [n for n in ("ml-upstream", "ml") if Path(py(n)).exists()]


def agent_env() -> dict:
    env = base_env(True)
    env.update(OPENAI_API_BASE=api(), OPENAI_API_KEY=api_key(),
               ISOENV_NO_PROMPT="1",  # scripts the model starts must not ask it whether going online is fine
               PATH=":".join([str(CODE), *(str(ENVS / n / "bin") for n in ml_envs()), os.environ["PATH"]]))
    return env


def pick_project(explicit: str | None) -> Path:
    """The folder an assistant works in must be the top of a git repository."""
    if explicit:
        d = Path(explicit).resolve()
    else:
        WORK.mkdir(exist_ok=True)
        repos = [p for p in sorted(WORK.iterdir()) if (p / ".git").exists()]
        if (WORK / ".git").exists() or not repos:
            d = WORK
        elif len(repos) == 1:
            d = repos[0]
        else:
            sys.exit("several projects in workspace/: choose one with --dir workspace/<name>\n  "
                     + "\n  ".join(p.name for p in repos))
    if d == ROOT or d in ROOT.parents:
        sys.exit(f"{d} is (or contains) the isoenv folder itself; point --dir at a project, "
                 "e.g. workspace/<name>")
    d.mkdir(parents=True, exist_ok=True)
    top = subprocess.run(["git", "-C", str(d), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode == 0:
        t = Path(top.stdout.strip()).resolve()
        # Use the enclosing repository, unless it is the isoenv folder's own repository (or one
        # containing it): a project in workspace/ must never be edited as part of isoenv.
        in_work = d == WORK or WORK in d.parents
        if not (t == ROOT or t in ROOT.parents) and (not in_work or t == WORK or WORK in t.parents):
            return t
    say(f"{d} is not a git repository of its own; creating one so every agent edit is recorded")
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    return d


def write_aider_config() -> Path:
    """aider settings live in run/ and are passed explicitly, so any project folder works."""
    RUN.mkdir(exist_ok=True)
    m = model()
    ctx, images = server_facts()
    meta, settings, conf = RUN / "aider.model.metadata.json", RUN / "aider.model.settings.yml", RUN / "aider.conf.yml"
    meta.write_text(json.dumps({"openai/local-coder": {
        "max_input_tokens": ctx, "supports_vision": images, "max_output_tokens": m["max_output"], "input_cost_per_token": 0,
        "output_cost_per_token": 0, "litellm_provider": "openai", "mode": "chat"}}, indent=2))
    # top_k is set on the server: the OpenAI client library aider uses rejects it
    settings.write_text(
        "- name: openai/local-coder\n  edit_format: diff\n  use_repo_map: true\n"
        f"  use_temperature: {m['sampling']['temperature']}\n"
        f"  extra_params:\n    top_p: {m['sampling']['top_p']}\n    max_tokens: {m['max_output']}\n")
    conf.write_text(
        "model: openai/local-coder\nanalytics-disable: true\ncheck-update: false\n"
        "show-release-notes: false\nshow-model-warnings: false\nauto-commits: true\n"
        f"map-tokens: 2048\nread: {json.dumps(instructions())}\n"
        f"model-metadata-file: {meta}\nmodel-settings-file: {settings}\n")
    return conf


def cmd_aider(a) -> None:
    aider = ENVS / "agent" / "bin" / "aider"
    if not aider.exists():
        sys.exit("aider is not installed; run ./assistant.sh install --only programs")
    cwd = pick_project(a.dir)
    serve()
    conf = write_aider_config()
    say(f"aider in {cwd}")
    os.chdir(cwd)
    os.execvpe(str(aider), ["aider", "--config", str(conf), "--model", "openai/local-coder", *a.extra], agent_env())


def opencode_env() -> dict:
    env = agent_env() if OPENCODE.exists() and (RUN / "api_key").exists() else base_env(True)
    env.update(OPENCODE_CONFIG=str(RUN / "opencode.json"), OPENCODE_DISABLE_AUTOUPDATE="1",
               OPENCODE_DISABLE_MODELS_FETCH="1", OPENCODE_DISABLE_LSP_DOWNLOAD="1", OPENCODE_DISABLE_SHARE="1",
               PATH=f"{env['PATH']}:{OPENCODE.parent / 'ripgrep'}")
    return env


def write_opencode_config() -> None:
    """opencode sees one provider, the local server, and has its web tools switched off."""
    m = model()
    ctx, images = server_facts()
    name = "isoenv"
    RUN.mkdir(exist_ok=True)
    (RUN / "opencode.json").write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False, "share": "disabled",
        "enabled_providers": [name],
        "model": f"{name}/local-coder", "small_model": f"{name}/local-coder",
        "instructions": instructions(),
        "permission": {"webfetch": "deny", "websearch": "deny", "bash": "ask"},
        "provider": {name: {
            "npm": "@ai-sdk/openai-compatible", "name": "This machine",
            "options": {"baseURL": api(), "apiKey": "{env:OPENAI_API_KEY}"},
            "models": {"local-coder": {
                "name": model_name(), "tool_call": True, "reasoning": bool(m.get("reasoning")),
                "attachment": images,
                "modalities": {"input": ["text"] + ["image"] * images, "output": ["text"]},
                "limit": {"context": ctx, "output": m["max_output"]}}}}},
    }, indent=2))


def cmd_opencode(a) -> None:
    if not OPENCODE.exists():
        sys.exit("opencode is not installed; run ./assistant.sh install --only programs")
    cwd = pick_project(a.dir)
    serve()
    write_opencode_config()
    env = opencode_env()
    args = ["opencode", *a.extra]
    if a.web:
        env["OPENCODE_SERVER_PASSWORD"] = api_key()  # other users of this machine could open the page
        args = ["opencode", "web", "--hostname", "127.0.0.1", *a.extra]
        say("the browser page asks for a login: user name 'opencode', password in run/api_key")
    say(f"opencode in {cwd}")
    os.chdir(cwd)
    env["PWD"] = str(cwd)  # opencode takes its project folder from here, not from the real one
    os.execvpe(str(OPENCODE), args, env)


# ---- doctor ------------------------------------------------------------------------------------
def ask(content) -> str:
    req = urllib.request.Request(f"{api()}/chat/completions", json.dumps({
        "model": "local-coder", "max_tokens": 2048, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": content}]}).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key()}"})
    return json.load(_OPENER.open(req, timeout=300))["choices"][0]["message"]["content"].strip()


def red_png(size: int = 224) -> bytes:
    """A plain red picture, made here so that the check needs no file or image library."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + b"\xff\0\0" * size) * size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def smoke_questions(images: bool) -> list:
    """(what is checked, question, whether the answer is right)"""
    out = [("the model answers", "Reply with the single word OK.", bool)]
    if images:
        url = "data:image/png;base64," + base64.b64encode(red_png()).decode()
        out.append(("the model reads images", [
            {"type": "text", "text": "What color is this picture? Reply with one word."},
            {"type": "image_url", "image_url": {"url": url}}], lambda t: "red" in t.lower()))
    return out


def cmd_doctor(a) -> None:
    rep = Report()
    rep.row("GPU", *gpu_info())
    rep.network(a.require_offline)
    rep.row(f"weights of {model_name()}", weights_ready())
    if "images" in model() and LLM_BACKEND != "vllm" and not images_file():
        print("  [..] image input: not installed (run ./assistant.sh install --only weights)")
    if LLM_BACKEND == "vllm":
        rep.row("vLLM", Path(py("vllm")).exists())
    elif LLAMA_SERVER.exists():
        rep.row("llama.cpp can use the GPU", gpus(), ", ".join(f"{n}, {gb:.0f} GB" for n, gb in gpus()))
    else:
        rep.row("llama.cpp", False)
    rep.row("aider", (ENVS / "agent" / "bin" / "aider").exists())
    rep.row("opencode", OPENCODE.exists())
    if a.smoke:
        was_up = healthy()
        if not was_up:
            serve()
        for row, content, good in smoke_questions(server_facts()[1]):
            try:
                txt = ask(content)
                rep.row(row, good(txt), repr(txt[:80]))
            except Exception as e:
                rep.row(row, False, str(e))
        if not was_up:
            stop()
    sys.exit(0 if rep.ok else 1)


def main() -> None:
    p = argparse.ArgumentParser(prog="./assistant.sh", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="sub", required=True)
    i = sp.add_parser("install", help="ONLINE: llama.cpp, aider, opencode and the model weights")
    i.add_argument("--model", choices=list(MODELS_AVAILABLE),
                   help=f"model to download and use from now on (default: {DEFAULT_MODEL})")
    i.add_argument("--tools", nargs="+", choices=["aider", "opencode"], default=["aider", "opencode"])
    i.add_argument("--only", nargs="+", choices=["programs", "weights"])
    i.add_argument("--offline", action="store_true", help="rebuild from cache/ only (after unpacking a bundle)")
    i.set_defaults(fn=cmd_install)
    s = sp.add_parser("serve", help="start the model server on 127.0.0.1 (OpenAI-compatible)")
    s.add_argument("--ctx", type=context_size, help="context length in tokens, such as 256K, or max: all that fits "
                   "(LLM_CTX does the same for every command)")
    s.add_argument("--gpu-layers", type=int, default=-1, help="fewer layers on the GPU, the rest on the CPU")
    s.add_argument("--foreground", action="store_true")
    s.set_defaults(fn=lambda a: serve(a.ctx, a.gpu_layers, a.foreground))
    sp.add_parser("stop", help="stop the model server, free GPU memory").set_defaults(fn=lambda a: stop())
    g = sp.add_parser("aider", help="start the server if needed, then aider")
    g.add_argument("--dir", help="project folder (default: the single git repo in workspace/)")
    g.add_argument("extra", nargs=argparse.REMAINDER, help="after --: arguments for aider")
    g.set_defaults(fn=cmd_aider)
    o = sp.add_parser("opencode", help="start the server if needed, then opencode")
    o.add_argument("--dir", help="project folder (default: the single git repo in workspace/)")
    o.add_argument("--web", action="store_true", help="use it in a browser instead of the terminal")
    o.add_argument("extra", nargs=argparse.REMAINDER, help="after --: arguments for opencode")
    o.set_defaults(fn=cmd_opencode)
    c = sp.add_parser("doctor", help="check the setup")
    c.add_argument("--smoke", action="store_true", help="also ask the model one question")
    c.add_argument("--require-offline", action="store_true")
    c.set_defaults(fn=cmd_doctor)
    a = p.parse_args()
    check_online(f"./assistant.sh {a.sub}", a.sub == "install" and not a.offline)
    if getattr(a, "extra", None) and a.extra[0] == "--":
        a.extra = a.extra[1:]
    a.fn(a)


if __name__ == "__main__":
    main()
