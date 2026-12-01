#!/usr/bin/env python3
"""Offline agentic-coding environment driver (stdlib only; run via ./setup.sh).

Phases
  online : fetch      build uv envs, clone repos, download model weights
  offline: serve / agent / run / decide / doctor / stop   (never touch the network)

Layout (everything lives under $AGENTIC_HOME, default = this directory)
  envs/{llm,ml,agent,clef}   one uv venv each (their dependency pins conflict)
  vendor/                    git clones installed editable (pydra-ml, MedPFN)
  models/                    GGUF, TabPFN/TabICL/Clef weights, HF cache
  cache/                     uv wheel cache + uv-managed Pythons (lets envs rebuild offline)
  workspace/                 YOUR private code; the agent edits only here
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import secrets
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("AGENTIC_HOME", Path(__file__).resolve().parent)).resolve()
ENVS, MODELS, VENDOR, CACHE = ROOT / "envs", ROOT / "models", ROOT / "vendor", ROOT / "cache"
WORK, RUN, LOCKS, TOOLS = ROOT / "workspace", ROOT / "run", ROOT / "locks", ROOT / "tools"
DEFAULT_PORT = 8080  # LLM_PORT overrides; if 8080 is taken, serve picks a free port and remembers it

# ---- knobs (override with env vars) ---------------------------------------
PYDRA_ML_REPO = os.environ.get("PYDRA_ML_REPO", "https://github.com/maedbhk/pydra-ml")
# NOTE: the fork currently has a single branch (master, tip "new custom pipelines").
# Point PYDRA_ML_REF at your spec-generator branch/tag/sha when it exists.
PYDRA_ML_REF = os.environ.get("PYDRA_ML_REF", "master")
# Upstream pydra-ml (pydra 1.0) in its own env "ml-upstream"; fork specs move there with `convert`.
UPSTREAM_REPO = os.environ.get("PYDRA_ML_UPSTREAM_REPO", "https://github.com/nipype/pydra-ml")
UPSTREAM_REF = os.environ.get("PYDRA_ML_UPSTREAM_REF", "master")
WITH_UPSTREAM = os.environ.get("PYDRA_ML_UPSTREAM", "1") == "1"
MEDPFN_REPO = os.environ.get("MEDPFN_REPO", "https://github.com/huthvincent/MedPFN")
MEDPFN_REF = os.environ.get("MEDPFN_REF", "v0.1.0")
LLAMA_CPP_CUDA_TAG = os.environ.get("LLAMA_CPP_CUDA_TAG", "cu124")  # prebuilt wheel index
CUDA_RUNTIME_PKGS = ["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"]  # libs the prebuilt wheel needs

# Coder LLM profiles, GGUF on a 24 GB card. KV cache is q8_0 + flash attention.
LLM_REPO = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"
LLM_PROFILES = {
    # ~18.6 GB weights + ~1.7 GB KV @32k: uses almost the whole card.
    "coder30b": dict(file="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", ctx=32768),
    # ~13.8 GB weights: leaves ~7-8 GB so Clef-flash / TabICL can share the GPU.
    "coder30b-lite": dict(file="Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf", ctx=32768),
}
LLM_PROFILE = os.environ.get("LLM_PROFILE", "coder30b")
# Serving backend: llamacpp (default, GGUF) or vllm (AWQ 4-bit, compressed-tensors)
LLM_BACKEND = os.environ.get("LLM_BACKEND", "llamacpp")
VLLM_REPO = os.environ.get("VLLM_REPO", "cyankiwi/Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit")
VLLM_GPU_UTIL = os.environ.get("VLLM_GPU_UTIL", "0.90")  # fraction of VRAM vLLM reserves
VLLM_KV_DTYPE = os.environ.get("VLLM_KV_DTYPE", "auto")  # "fp8" saves VRAM; check your GPU supports it

# Clef decision model, quantized to 4-bit NF4 at load time (CUDA; the mlx-community
# "clef-4bit" repos are Apple-MLX only and will not run here).
CLEF_VARIANTS = {"flash": "Cloudflare/clef-flash", "full": "Cloudflare/clef"}  # ~9B / ~27B
CLEF_VARIANT = os.environ.get("CLEF_VARIANT", "flash")

TABICL_REPO = "jingang/TabICL"
TABICL_FILES = ["tabicl-classifier-v2-20260212.ckpt", "tabicl-regressor-v2-20260212.ckpt"]
TABPFN_REPO = "Prior-Labs/tabpfn_2_5"  # downloads anonymously; we load by explicit file path
TABPFN_FILES = ["tabpfn-v2.5-classifier-v2.5_default.ckpt", "tabpfn-v2.5-regressor-v2.5_default.ckpt"]

ML_PACKAGES = [
    "numpy", "pandas", "scikit-learn", "imbalanced-learn", "skrub", "shap", "seaborn",
    "pytest", "ipykernel", "jupytext",
    "pydra>=0.23,<1", "torch", "tabicl>=2.0", "tabpfn==9.2.0",
]
CLEF_PACKAGES = ["torch", "torchvision", "transformers>=5.10", "bitsandbytes", "accelerate",
                 "safetensors", "huggingface_hub", "pillow"]  # torchvision: Clef's image/video processor


# ---- helpers ----------------------------------------------------------------
def say(msg: str) -> None:
    print(f"[agentic] {msg}", flush=True)


def py(name: str) -> str:
    return str(ENVS / name / "bin" / "python")


def base_env(offline: bool) -> dict:
    e = os.environ.copy()
    e.update(
        HF_HOME=str(MODELS / "hf"),
        UV_CACHE_DIR=str(CACHE / "uv"),
        UV_PYTHON_INSTALL_DIR=str(CACHE / "python"),
        UV_PYTHON_PREFERENCE="only-managed",  # Pythons live in cache/python, so bundles carry them
        TABPFN_MODEL_CACHE_DIR=str(MODELS / "tabpfn"),
        TABPFN_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        AIDER_ANALYTICS_DISABLE="true",
        AIDER_CHECK_UPDATE="false",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        WANDB_MODE="offline",
        AGENTIC_HOME=str(ROOT),
        NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
    )
    if offline:
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            e.pop(k, None)  # offline commands (agent, jobs) never need the token
        e.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                 UV_OFFLINE="1")
    return e


def run(cmd, env=None, check=True, cwd=None):
    say("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], env=env, check=check, cwd=cwd)


def have_net(host="huggingface.co", port=443, timeout=3.0) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


SERVICES = {  # name: (port env var, usual port)
    "llm": ("LLM_PORT", DEFAULT_PORT),
    "clef": ("CLEF_PORT", 8090),
}


def port(name: str = "llm") -> int:
    """Port of a local server: its env var if set, else the one last chosen, else the usual one."""
    var, default = SERVICES[name]
    if os.environ.get(var):
        return int(os.environ[var])
    f = RUN / f"{name}.port"
    if f.exists():
        return int(f.read_text().strip())
    return default


def api() -> str:
    return f"http://127.0.0.1:{port()}/v1"


def port_busy(p: int) -> bool:
    """True if another program is listening on the port. SO_REUSEADDR (which the servers also use)
    makes recently closed connections that the system still remembers not count as busy."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", p))
            return False
        except OSError:
            return True


def choose_port(name: str = "llm") -> int:
    """Use the usual port if free; otherwise (unless its env var was set) the next free one."""
    var, default = SERVICES[name]
    p = port(name)
    if not port_busy(p):
        return p
    if os.environ.get(var):
        sys.exit(f"port {p} ({var}) is already used by another program. Find it with "
                 f"`ss -ltnp | grep :{p}`, or choose another {var}.")
    for q in range(default, default + 50):
        if not port_busy(q):
            say(f"port {p} is used by another program; using port {q} instead")
            return q
    sys.exit(f"no free port between {default} and {default + 49}; set {var}")


def start_background(name: str, cmd: list, env: dict, ready, timeout_s: int, what: str,
                     fail_hint: str = "") -> None:
    """Start a server process in the background, log to run/<name>.log, wait until ready()."""
    RUN.mkdir(exist_ok=True)
    key = api_key()
    log = open(RUN / f"{name}.log", "ab")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} starting: {' '.join(map(str, cmd))}\n"
              .replace(key, "<api-key>").encode())
    log.flush()
    start = log.tell()
    p = subprocess.Popen([str(c) for c in cmd], env=env, stdout=log, stderr=log,
                         start_new_session=True)
    (RUN / f"{name}.pid").write_text(str(p.pid))
    say(f"starting {what} (pid {p.pid}, log run/{name}.log) ...")
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if ready():
            say(f"ready after {time.time() - t0:.0f} s")
            return
        if p.poll() is not None:
            log.close()
            with open(RUN / f"{name}.log", "rb") as fh:
                fh.seek(start)
                tail = fh.read().decode(errors="replace").strip().splitlines()[-30:]
            print("\n".join([f"----- end of run/{name}.log -----", *tail, "-" * 31]))
            sys.exit(f"{what} exited early (exit code {p.returncode}); the log above says why. "
                     + fail_hint)
        if int(time.time() - t0) % 60 == 59:
            say(f"still loading ({time.time() - t0:.0f} s) ...")
        time.sleep(1)
    sys.exit(f"{what} did not become ready within {timeout_s} s; see run/{name}.log")


def api_key() -> str:
    """Random key for the local server (so other local users/processes can't use it)."""
    f = RUN / "api_key"
    if not f.exists():
        RUN.mkdir(exist_ok=True)
        f.write_text(secrets.token_urlsafe(24))
        f.chmod(0o600)
    return f.read_text().strip()


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy


def healthy() -> bool:
    try:
        req = urllib.request.Request(f"{api()}/models", headers={"Authorization": f"Bearer {api_key()}"})
        with _OPENER.open(req, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def env_names() -> list[str]:
    return [hf_env(), "ml", "agent", "clef"] + (["ml-upstream"] if WITH_UPSTREAM else [])


def ml_env(upstream: bool) -> str:
    name = "ml-upstream" if upstream else "ml"
    if not Path(py(name)).exists():
        sys.exit(f"envs/{name} is missing; run `./setup.sh fetch --only repos envs`"
                 + (" (with PYDRA_ML_UPSTREAM=1)" if upstream else ""))
    return name


def hf_env() -> str:
    return "vllm" if LLM_BACKEND == "vllm" else "llm"


def vllm_dir() -> Path:
    return MODELS / "vllm-coder"


def coder_ready() -> bool:
    return (vllm_dir() / "config.json").exists() if LLM_BACKEND == "vllm" else gguf_path().exists()


def gguf_path() -> Path:
    return MODELS / "llm" / LLM_PROFILES[LLM_PROFILE]["file"]


# ---- fetch (online) ---------------------------------------------------------
def make_env(name: str, python: str, offline: bool = False) -> None:
    # --clear: always start from an empty env, so an interrupted earlier install cannot leave it broken
    cmd = ["uv", "venv", ENVS / name, "--python", python, "--clear"]
    run(cmd, base_env(offline))


def torch_backend(offline: bool) -> str:
    """Which torch build to install: TORCH_BACKEND if set; offline, the one recorded at fetch
    time (so the cached wheels match); otherwise 'auto' = match this machine's NVIDIA driver."""
    if os.environ.get("TORCH_BACKEND"):
        return os.environ["TORCH_BACKEND"]
    rec = LOCKS / "torch_backend.txt"
    if offline and rec.exists():
        return rec.read_text().strip()
    return "auto"


def record_torch_backend() -> None:
    for line in (LOCKS / "ml.txt").read_text().splitlines():
        if line.startswith("torch=="):
            tag = line.split("+", 1)[1] if "+" in line else "cpu"
            (LOCKS / "torch_backend.txt").write_text(tag + "\n")
            if tag == "cpu":
                say("WARNING: installed CPU-only torch (no NVIDIA GPU/driver found). Run fetch on the "
                    "GPU machine, or set TORCH_BACKEND (e.g. cu128) to match its driver.")


def lock_constraints(name: str) -> list[str]:
    """Offline rebuilds reuse the exact versions recorded at fetch time (locks/<env>.txt)."""
    lock = LOCKS / f"{name}.txt"
    if not lock.exists():
        return []
    RUN.mkdir(exist_ok=True)
    pins = [l for l in lock.read_text().splitlines() if l and not l.startswith("-e ") and "@ file:" not in l]
    c = RUN / f"constraints-{name}.txt"
    c.write_text("\n".join(pins) + "\n")
    return ["-c", str(c)]


def pip(name: str, *args: str, offline: bool, extra_env: dict | None = None, check=True,
        torch: bool = False):
    env = base_env(offline)
    env.update(extra_env or {})
    cmd = ["uv", "pip", "install", "--python", py(name), *args]
    if torch:
        cmd.append(f"--torch-backend={torch_backend(offline)}")
    if offline:
        cmd += lock_constraints(name)
    if offline:
        cmd.insert(3, "--offline")
    return run(cmd, env, check=check)


def freeze(name: str) -> None:
    LOCKS.mkdir(exist_ok=True)
    out = subprocess.run(["uv", "pip", "freeze", "--python", py(name)], capture_output=True,
                         text=True, env=base_env(True))
    (LOCKS / f"{name}.txt").write_text(out.stdout)


def stage_envs(offline: bool) -> None:
    """Create the four venvs. With --offline everything is resolved from cache/uv."""
    if LLM_BACKEND == "vllm":
        make_env("vllm", "3.12", offline)
        pip("vllm", "vllm", "huggingface_hub", offline=offline)  # vLLM pins its own matching torch
    else:
        stage_llamacpp(offline)
    stage_rest(offline)


def stage_llamacpp(offline: bool) -> None:
    # llama.cpp python server. Try a prebuilt CUDA wheel first, then a source build.
    make_env("llm", "3.12", offline)
    wheel_index = f"https://abetlen.github.io/llama-cpp-python/whl/{LLAMA_CPP_CUDA_TAG}"
    r = pip("llm", "llama-cpp-python[server]", "huggingface_hub", *CUDA_RUNTIME_PKGS,
            "--extra-index-url", wheel_index, offline=offline, check=False)
    if r.returncode != 0:
        if not shutil.which("nvcc"):
            sys.exit("llama-cpp-python: no prebuilt wheel for this setup and no nvcc to build one. "
                     "Install the CUDA toolkit or set LLAMA_CPP_CUDA_TAG (cu121..cu125).")
        say("prebuilt wheel unavailable -> compiling llama-cpp-python with CUDA (several minutes)")
        pip("llm", "llama-cpp-python[server]", "huggingface_hub", *CUDA_RUNTIME_PKGS,
            "--no-binary", "llama-cpp-python",
            offline=offline, extra_env={"CMAKE_ARGS": "-DGGML_CUDA=on", "FORCE_CMAKE": "1"})



def stage_rest(offline: bool) -> None:
    # ml: pydra-ml + tabular FMs + imbalance + skrub, plus our local extensions package.
    make_env("ml", "3.11", offline)
    pip("ml", *ML_PACKAGES, offline=offline, torch=True)
    for name in ("pydra-ml", "MedPFN"):
        if not (VENDOR / name).exists():
            sys.exit(f"vendor/{name} missing: run `./setup.sh fetch --only repos` first")
    pip("ml", "-e", VENDOR / "pydra-ml", "-e", VENDOR / "MedPFN", "-e", ROOT / "extensions",
        offline=offline)

    # agent: aider (needs Python <= 3.12)
    make_env("agent", "3.12", offline)
    pip("agent", "aider-chat", offline=offline)

    # clef: transformers 5.x + bitsandbytes, isolated from the others
    make_env("clef", "3.12", offline)
    pip("clef", *CLEF_PACKAGES, offline=offline, torch=True)
    # ml-upstream: upstream pydra-ml (needs pydra 1.0) with the same ML packages
    if WITH_UPSTREAM:
        if not (VENDOR / "pydra-ml-upstream").exists():
            sys.exit("vendor/pydra-ml-upstream missing: run `./setup.sh fetch --only repos` first")
        make_env("ml-upstream", "3.12", offline)
        pip("ml-upstream", *[p for p in ML_PACKAGES if not p.startswith("pydra")],
            offline=offline, torch=True)
        pip("ml-upstream", "-e", VENDOR / "pydra-ml-upstream", "-e", VENDOR / "MedPFN",
            "-e", ROOT / "extensions", offline=offline)
    for n in env_names():
        freeze(n)
    if not offline:
        record_torch_backend()


def clone(url: str, dest: Path, ref: str) -> None:
    if not dest.exists():
        run(["git", "clone", url, dest])
    else:
        g = ["git", "-C", str(dest)]
        if subprocess.run(g + ["status", "--porcelain"], capture_output=True, text=True).stdout.strip():
            sys.exit(f"{dest} has uncommitted edits; commit or stash them before re-running fetch")
        mine = subprocess.run(g + ["log", "--format=%s", "HEAD", "--not", "--remotes", "--branches"],
                              capture_output=True, text=True).stdout.split("\n")
        mine = [m for m in mine if m and not m.startswith("Local fixes from isoenv")]
        if mine:
            sys.exit(f"{dest} has your own commits not on the remote ({len(mine)}), e.g. "
                     f"'{mine[0]}'. Keep them with `git -C {dest} switch -c my-work` before re-running fetch.")
        run(g + ["fetch", "--all", "--tags"])
    # detached checkout of the remote ref, so re-running fetch always starts clean
    remote_ref = f"origin/{ref}" if subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "-q", "--verify", f"origin/{ref}"],
        capture_output=True).returncode == 0 else ref
    run(["git", "-C", dest, "checkout", "-q", "--detach", remote_ref])
    sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    LOCKS.mkdir(exist_ok=True)
    (LOCKS / f"{dest.name}.rev").write_text(f"{url} {ref} {sha}\n")


def apply_patch(repo: Path, patch: Path) -> None:
    """Apply our bug fixes as ONE separate local commit, so they are easy to review or drop."""
    g = ["git", "-C", str(repo)]
    if subprocess.run(g + ["apply", "--reverse", "--check", str(patch)], capture_output=True).returncode == 0:
        say(f"{patch.name} already applied")
        return
    if subprocess.run(g + ["apply", "--check", str(patch)], capture_output=True).returncode != 0:
        say(f"WARNING: {patch.name} does not apply to {repo.name}@{PYDRA_ML_REF} (code changed); "
            "skipping it. Ask the coding agent to port the fixes listed in the patch.")
        return
    run(g + ["apply", str(patch)])
    run(g + ["-c", "user.name=agentic-setup", "-c", "user.email=agentic-setup@localhost",
             "commit", "-qam", "Local fixes from isoenv (patches/pydra-ml-fixes.patch)"])


def stage_repos() -> None:
    VENDOR.mkdir(exist_ok=True)
    clone(PYDRA_ML_REPO, VENDOR / "pydra-ml", PYDRA_ML_REF)  # full clone: versioneer needs tags
    if os.environ.get("PYDRA_ML_PATCH", "1") == "1":
        apply_patch(VENDOR / "pydra-ml", ROOT / "patches" / "pydra-ml-fixes.patch")
    clone(MEDPFN_REPO, VENDOR / "MedPFN", MEDPFN_REF)
    if WITH_UPSTREAM:
        clone(UPSTREAM_REPO, VENDOR / "pydra-ml-upstream", UPSTREAM_REF)  # used unmodified


def hf_get(repo: str, files=(), local_dir: Path | None = None, required=True) -> None:
    cmd = [py(hf_env()), str(TOOLS / "hf_get.py"), repo]
    for f in files:
        cmd += ["--file", f]
    if local_dir:
        cmd += ["--local-dir", str(local_dir)]
    r = run(cmd, base_env(False), check=False)
    if r.returncode != 0 and required:
        sys.exit(f"download failed for {repo}")
    if r.returncode != 0:
        say(f"WARNING: {repo} not downloaded (see message above); continuing")


def stage_models(skip_clef: bool, skip_llm: bool) -> None:
    if not skip_llm and LLM_BACKEND == "vllm":
        say(f"coder (vLLM AWQ) {VLLM_REPO}")
        hf_get(VLLM_REPO, local_dir=vllm_dir())
    elif not skip_llm:
        say(f"coder LLM profile '{LLM_PROFILE}' (large download)")
        hf_get(LLM_REPO, [LLM_PROFILES[LLM_PROFILE]["file"]], MODELS / "llm")
    hf_get(TABICL_REPO, TABICL_FILES)  # into HF cache: tabicl looks there when offline
    hf_get(TABPFN_REPO, TABPFN_FILES, MODELS / "tabpfn", required=False)
    if not skip_clef:
        hf_get(CLEF_VARIANTS[CLEF_VARIANT], local_dir=MODELS / f"clef-{CLEF_VARIANT}")


def cmd_fetch(a) -> None:
    only = set(a.only or ["repos", "envs", "models"])
    if "envs" in only and a.offline:
        stage_envs(offline=True)
        return
    if not a.offline and not have_net():
        sys.exit("No network. `fetch` is the online phase (use `fetch --offline --only envs` "
                 "to rebuild venvs from the local uv cache).")
    for d in (MODELS, CACHE, WORK, RUN):
        d.mkdir(parents=True, exist_ok=True)
    if "repos" in only:
        stage_repos()
    if "envs" in only:
        stage_envs(offline=False)
    if "models" in only:
        stage_models(a.skip_clef, a.skip_llm)
    WORK.mkdir(exist_ok=True)
    say("fetch done. Now disconnect the network and run: ./setup.sh doctor --smoke")


# ---- offline: serve / agent -------------------------------------------------
def cuda_lib_path() -> str:
    """Folders holding the CUDA runtime libs pip installed into envs/llm (for the prebuilt wheel)."""
    libs = sorted((ENVS / "llm").glob("lib/python*/site-packages/nvidia/*/lib"))
    return ":".join(str(p) for p in libs)


def cmd_serve(a) -> None:
    if healthy():
        say(f"server already up at {api()}")
        return
    if not coder_ready():
        sys.exit(f"coder weights missing for backend {LLM_BACKEND}; run fetch")
    key = api_key()
    env = base_env(True)
    PORT = choose_port("llm")
    RUN.mkdir(exist_ok=True)
    (RUN / "llm.port").write_text(f"{PORT}\n")  # agent/doctor/healthy read it via port()
    if LLM_BACKEND == "vllm":
        g = vllm_dir()
        cmd = [ENVS / "vllm" / "bin" / "vllm", "serve", g, "--served-model-name", "local-coder",
               "--host", "127.0.0.1", "--port", PORT, "--api-key", key,
               "--max-model-len", a.ctx or LLM_PROFILES[LLM_PROFILE]["ctx"],
               "--gpu-memory-utilization", VLLM_GPU_UTIL, "--kv-cache-dtype", VLLM_KV_DTYPE,
               "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
               "--enable-prefix-caching"]
    else:
        g = gguf_path()
        prof = LLM_PROFILES[LLM_PROFILE]
        cmd = [py("llm"), "-m", "llama_cpp.server", "--model", g, "--model_alias", "local-coder",
               "--host", "127.0.0.1", "--port", PORT, "--api_key", key,
               "--n_ctx", a.ctx or prof["ctx"], "--n_gpu_layers", a.gpu_layers,
               "--flash_attn", "True",
               "--type_k", 8, "--type_v", 8]  # 8 = ggml q8_0 KV cache (needs flash attn)
        libs = cuda_lib_path()
        if libs:
            env["LD_LIBRARY_PATH"] = libs + ":" + env.get("LD_LIBRARY_PATH", "")
    if a.foreground:
        os.execvpe(str(cmd[0]), [str(c) for c in cmd], env)
    start_background("llm", cmd, env, healthy, 600 if LLM_BACKEND == "vllm" else 300,
                     f"{Path(g).name} via {LLM_BACKEND}",
                     "If it mentions memory (out of memory / cudaMalloc failed), try --ctx 16384 or "
                     "LLM_PROFILE=coder30b-lite.")
    say(f"coding model at {api()} (model alias 'local-coder')")


SERVER_MARKERS = {"llm": ("llama_cpp.server", "vllm"), "clef": ("clef_server.py",)}


def _is_our_server(pid: int, name: str = "llm") -> bool:
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return False
    return any(m in cmdline for m in SERVER_MARKERS[name])


def _alive(pid: int) -> bool:
    """True while the process exists and is not a zombie (exited, waiting for its parent)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def stop_server(name: str, label: str) -> None:
    """Stop a background server and wait until the process (and its GPU memory) is really gone."""
    pidf = RUN / f"{name}.pid"
    if not pidf.exists():
        say(f"{label}: not running")
        return
    pid = int(pidf.read_text())
    if not _is_our_server(pid, name):  # stale pidfile, possibly reused by another program
        pidf.unlink(missing_ok=True)
        say(f"{label}: not running")
        return
    os.killpg(pid, signal.SIGTERM)
    for _ in range(60):
        if not _alive(pid):
            break
        time.sleep(1)
    else:
        say(f"{label} ignored SIGTERM for 60 s; killing it")
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(3)
    pidf.unlink(missing_ok=True)
    say(f"{label} stopped (GPU memory freed)")


def cmd_stop(_a=None) -> None:
    stop_server("llm", "coding model server")


def write_aider_config() -> Path:
    """aider settings live in run/ and are passed explicitly, so any project folder works."""
    RUN.mkdir(exist_ok=True)
    ctx = LLM_PROFILES[LLM_PROFILE]["ctx"]
    meta, settings, conf = RUN / "aider.model.metadata.json", RUN / "aider.model.settings.yml", RUN / "aider.conf.yml"
    meta.write_text(json.dumps({"openai/local-coder": {
        "max_input_tokens": ctx, "max_output_tokens": 8192, "input_cost_per_token": 0,
        "output_cost_per_token": 0, "litellm_provider": "openai", "mode": "chat"}}, indent=2))
    settings.write_text(
        "- name: openai/local-coder\n  edit_format: diff\n  use_repo_map: true\n"
        "  extra_params:\n    temperature: 0.3\n    top_p: 0.8\n    max_tokens: 8192\n")
    conf.write_text(
        "model: openai/local-coder\nanalytics-disable: true\ncheck-update: false\n"
        "show-release-notes: false\nshow-model-warnings: false\nauto-commits: true\n"
        f"map-tokens: 2048\nread: [{ROOT / 'CONVENTIONS.md'}]\n"
        f"model-metadata-file: {meta}\nmodel-settings-file: {settings}\n")
    return conf


def pick_project(explicit: str | None) -> Path:
    """The folder aider works in must be the top of a git repository."""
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


def cmd_agent(a) -> None:
    cwd = pick_project(a.dir)
    conf = write_aider_config()
    cmd_serve(argparse.Namespace(ctx=None, gpu_layers=-1, foreground=False))
    env = base_env(True)
    env.update(OPENAI_API_BASE=api(), OPENAI_API_KEY=api_key(),
               PATH=f"{ROOT}:{ENVS/'ml'/'bin'}:{os.environ['PATH']}")
    say(f"aider in {cwd}; inside aider, run code with `/run run-ml pytest -q`")
    os.chdir(cwd)
    os.execvpe(str(ENVS / "agent" / "bin" / "aider"),
               ["aider", "--config", str(conf), "--model", "openai/local-coder", *a.extra], env)


def ml_run_env(name: str) -> dict:
    env = base_env(True)
    env["PATH"] = f"{ENVS / name / 'bin'}:{env['PATH']}"
    return env


def cmd_run(a) -> None:
    name = ml_env(a.upstream)
    if a.stop_llm:
        cmd_stop()
    rc = subprocess.run(a.cmd, env=ml_run_env(name)).returncode
    if a.restore:
        cmd_serve(argparse.Namespace(ctx=None, gpu_layers=-1, foreground=False))
    sys.exit(rc)


def clef_dir() -> Path:
    d = MODELS / f"clef-{CLEF_VARIANT}"
    if not d.exists():
        sys.exit(f"{d} missing; run fetch (CLEF_VARIANT={CLEF_VARIANT})")
    return d


def clef_request(path: str, body: bytes | None = None, timeout: float = 2):
    req = urllib.request.Request(f"http://127.0.0.1:{port('clef')}{path}", data=body,
                                 headers={"Authorization": f"Bearer {api_key()}",
                                          "Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.load(r)


def clef_healthy() -> bool:
    try:
        return clef_request("/health").get("status") == "ok"
    except Exception:
        return False


def cmd_clef_serve(a) -> None:
    """Load Clef once and keep it answering on 127.0.0.1 (decide then skips the slow load)."""
    if clef_healthy():
        say(f"Clef already running on port {port('clef')}")
        return
    if a.stop_llm:
        cmd_stop()
    d = clef_dir()
    p = choose_port("clef")
    RUN.mkdir(exist_ok=True)
    (RUN / "clef.port").write_text(f"{p}\n")
    api_key()  # make sure the key file exists; the server reads it from the file
    cmd = [py("clef"), TOOLS / "clef_server.py", "--model-dir", d, "--port", p,
           "--api-key-file", RUN / "api_key"]
    start_background("clef", cmd, base_env(True), clef_healthy, 3600, f"Clef-{CLEF_VARIANT} server",
                     "If it mentions memory, stop the coding model first (--stop-llm).")
    say(f"Clef is loaded; `./setup.sh decide <request.json>` now answers without loading. "
        "Stop it with `./setup.sh clef-stop`.")


def cmd_clef_stop(_a=None) -> None:
    stop_server("clef", "Clef server")


def cmd_decide(a) -> None:
    for r in a.requests:
        if r != "-" and not Path(r).is_file():
            sys.exit(f"{r}: no such file")
    if clef_healthy():  # Clef already loaded: just ask it
        rc = 0
        for r in a.requests:
            body = sys.stdin.buffer.read() if r == "-" else Path(r).read_bytes()
            try:
                out = clef_request("/v1/systemone", body, timeout=600)
            except urllib.error.HTTPError as e:
                print(f"{r}: {json.loads(e.read() or b'{}').get('error', e)}", file=sys.stderr)
                rc = 1
                continue
            if len(a.requests) > 1:
                print(f"== {r}")
            print(json.dumps(out, indent=2))
        sys.exit(rc)
    if a.stop_llm:
        cmd_stop()
    say("loading Clef for this command (tip: `./setup.sh clef-serve` keeps it loaded between questions)")
    rc = subprocess.run([py("clef"), str(TOOLS / "clef_decide.py"), *a.requests, "--model-dir",
                         str(clef_dir())], env=base_env(True)).returncode
    if a.restore:
        cmd_serve(argparse.Namespace(ctx=None, gpu_layers=-1, foreground=False))
    sys.exit(rc)


def cmd_convert(a) -> None:
    """Convert a fork spec to an upstream spec (and optionally run it in envs/ml-upstream)."""
    name = ml_env(upstream=True)
    spec = Path(a.spec).resolve()
    out = Path(a.output).resolve() if a.output else spec.with_name(spec.stem + "_upstream.json")
    env = ml_run_env(name)
    cmd = [py(name), "-m", "pydra_ext.convert_spec", str(spec), "-o", str(out)]
    if a.data:
        cmd += ["--data", a.data]
    rc = subprocess.run(cmd, env=env).returncode
    if rc != 0 or not a.run:
        sys.exit(rc)
    # pydraml looks for the data file relative to the folder it runs in: use the current folder
    # if the file is there, otherwise the spec's folder (the converter checks the same places)
    data_name = json.loads(spec.read_text())["filename"]
    cwd = Path.cwd() if (Path.cwd() / data_name).exists() else spec.parent
    if a.stop_llm:
        cmd_stop()
    say(f"running upstream pydra-ml in {cwd}")
    rc = subprocess.run([str(ENVS / name / "bin" / "pydraml"), "--specfile", str(out)],
                        env=env, cwd=cwd).returncode
    if a.restore:
        cmd_serve(argparse.Namespace(ctx=None, gpu_layers=-1, foreground=False))
    sys.exit(rc)


def cmd_kernel(a) -> None:
    """Register envs/ml (or envs/ml-upstream) as a Jupyter kernel with the offline settings."""
    name = ml_env(a.upstream)
    e = base_env(True)
    keys = ["HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TABPFN_MODEL_CACHE_DIR",
            "TABPFN_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK", "AGENTIC_HOME"]
    label = "agentic-ml-upstream" if a.upstream else "agentic-ml"
    cmd = [py(name), "-m", "ipykernel", "install", "--user", "--name", label,
           "--display-name", f"Python ({label}, offline)"]
    for k in keys:
        cmd += ["--env", k, e[k]]
    run(cmd, e)


# ---- doctor -----------------------------------------------------------------
def gpu_info() -> tuple[bool, str]:
    """GPU name and memory. Uses nvidia-smi if present; containers often lack it, so fall back
    to asking PyTorch in the ml env."""
    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run([smi, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        if out:
            return True, out
    if Path(py("ml")).exists():
        code = ("import torch\n"
                "if torch.cuda.is_available():\n"
                "    f, t = torch.cuda.mem_get_info()\n"
                "    print(f'{torch.cuda.get_device_name(0)}, {t/2**20:.0f} MiB total, {(t-f)/2**20:.0f} MiB used (via PyTorch)')\n"
                "else:\n"
                "    print('PyTorch sees no CUDA GPU (torch', torch.__version__, ')')")
        r = subprocess.run([py("ml"), "-I", "-c", code], env=base_env(True), capture_output=True, text=True)
        out = (r.stdout.strip() or r.stderr.strip()[-200:])
        return "via PyTorch" in out, out
    return False, "nvidia-smi not found and envs/ml missing"



def cmd_doctor(a) -> None:
    ok = True

    def row(label, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else '!!'}] {label} {detail}")

    row("GPU", *gpu_info())
    online = have_net() or have_net("1.1.1.1")
    print(f"  [..] network: {'ONLINE' if online else 'isolated'}")
    if a.require_offline:
        row("network is off", not online)
    for n in env_names():
        row(f"env {n}", Path(py(n)).exists())
    row(f"coder weights ({LLM_BACKEND})", coder_ready())
    row("TabICLv2 ckpt", any((MODELS / "hf").glob("**/tabicl-classifier-v2-*.ckpt")))
    row("TabPFN 2.5 ckpt", (MODELS / "tabpfn" / TABPFN_FILES[0]).exists(), "(needed by MedPFN)")
    row(f"Clef-{CLEF_VARIANT}", (MODELS / f"clef-{CLEF_VARIANT}" / "joint_head.safetensors").exists())
    for n in ("pydra-ml", "MedPFN"):
        row(f"vendor/{n}", (VENDOR / n / ".git").exists())
    if LLM_BACKEND == "llamacpp" and Path(py("llm")).exists():
        e = base_env(True)
        e["LD_LIBRARY_PATH"] = cuda_lib_path() + ":" + e.get("LD_LIBRARY_PATH", "")
        r = subprocess.run([py("llm"), "-I", "-c", "import llama_cpp;print(llama_cpp.llama_supports_gpu_offload())"],
                           env=e, capture_output=True, text=True)
        row("llama.cpp can use the GPU", r.stdout.strip() == "True", (r.stdout + r.stderr).strip()[-200:])
    if Path(py("ml")).exists():
        code = ("import pydra_ml, imblearn, skrub, tabicl, tabpfn, medpfn, pydra_ext, jupytext;"
                "print('imports ok')")
        r = subprocess.run([py("ml"), "-I", "-c", code], env=base_env(True), capture_output=True, text=True)
        row("ml imports", r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
    if WITH_UPSTREAM and Path(py("ml-upstream")).exists():
        code = ("import pydra.compose.python, pydra_ml.classifier, imblearn, skrub, tabicl, tabpfn, medpfn, "
                "pydra_ext.convert_spec;print('imports ok')")
        r = subprocess.run([py("ml-upstream"), "-I", "-c", code], env=base_env(True), capture_output=True, text=True)
        row("ml-upstream imports", r.returncode == 0, ((r.stdout + r.stderr).strip().splitlines() or [""])[-1])
    if a.smoke:
        smoke = ("import numpy as np;from pydra_ext.models import tabicl_v2 as C;"
                 "r=np.random.RandomState(0);X=r.randn(200,5);y=(X[:,0]>0.8).astype(int);"
                 "m=C().fit(X[:150],y[:150]);print('TabICLv2 acc',(m.predict(X[150:])==y[150:]).mean())")
        r = subprocess.run([py("ml"), "-I", "-c", smoke], env=base_env(True), capture_output=True, text=True)
        row("TabICLv2 offline fit/predict", r.returncode == 0, ((r.stdout + r.stderr).strip().splitlines() or [""])[-1])
        was_up = healthy()
        if not was_up:
            cmd_serve(argparse.Namespace(ctx=None, gpu_layers=-1, foreground=False))
        req = urllib.request.Request(f"{api()}/chat/completions", json.dumps({
            "model": "local-coder", "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with the single word OK."}]}).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {api_key()}"})
        try:
            txt = json.load(_OPENER.open(req, timeout=120))["choices"][0]["message"]["content"]
            row("local LLM chat", True, repr(txt.strip()))
        except Exception as e:
            row("local LLM chat", False, str(e))
        if not was_up:
            cmd_stop()
    sys.exit(0 if ok else 1)


def cmd_bundle(a) -> None:
    """One archive with everything needed offline (code, repos, models, package cache)."""
    out = Path(a.output).resolve()
    uv = shutil.which("uv")
    dest = ROOT / "bin" / "uv"
    if uv and not (dest.exists() and Path(uv).resolve() == dest.resolve()):
        dest.parent.mkdir(exist_ok=True)  # ship the uv program itself: the offline machine needs nothing else
        shutil.copy2(uv, dest)
    say(f"writing {out} (models are large; this can take a while)")
    # never ship your code or results: workspace/ and any pydra-ml output folders stay behind
    run(["tar", "-cf", out, "--exclude=./envs", "--exclude=./run", "--exclude=./workspace",
         "--exclude=./out-*", "--exclude=./cache-wf", "--exclude=./messages",
         "--exclude=*/__pycache__", "--exclude=./.git", "-C", ROOT, "."])
    say("on the offline machine: tar -xf <file> -C <folder> && cd <folder> && "
        "./setup.sh fetch --offline --only envs && ./setup.sh doctor --smoke")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="sub", required=True)
    f = sp.add_parser("fetch", help="ONLINE phase: repos + envs + models")
    f.add_argument("--only", nargs="+", choices=["repos", "envs", "models"])
    f.add_argument("--offline", action="store_true", help="rebuild envs from cache/uv only")
    f.add_argument("--skip-clef", action="store_true")
    f.add_argument("--skip-llm", action="store_true")
    f.set_defaults(fn=cmd_fetch)
    s = sp.add_parser("serve", help="start local OpenAI-compatible LLM server on 127.0.0.1")
    s.add_argument("--ctx", type=int)
    s.add_argument("--gpu-layers", type=int, default=-1, help="lower to spill layers to CPU RAM")
    s.add_argument("--foreground", action="store_true")
    s.set_defaults(fn=cmd_serve)
    sp.add_parser("stop", help="stop LLM server, free VRAM").set_defaults(fn=cmd_stop)
    g = sp.add_parser("agent", help="start server if needed, then aider in workspace/")
    g.add_argument("--dir", help="project folder (default: the single git repo in workspace/)")
    g.add_argument("extra", nargs=argparse.REMAINDER, help="args passed to aider")
    g.set_defaults(fn=cmd_agent)
    r = sp.add_parser("run", help="run a command inside the ml env, offline")
    r.add_argument("--upstream", action="store_true", help="use envs/ml-upstream (upstream pydra-ml)")
    r.add_argument("--stop-llm", action="store_true", help="free VRAM first")
    r.add_argument("--restore", action="store_true", help="restart the coder LLM afterwards")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_run)
    d = sp.add_parser("decide", help="ask Clef (4-bit) typed decision questions")
    d.add_argument("requests", nargs="+", help="JSON file(s), see tools/example_decision.json")
    d.add_argument("--stop-llm", action="store_true")
    d.add_argument("--restore", action="store_true", help="restart the coder LLM afterwards")
    d.set_defaults(fn=cmd_decide)
    cs = sp.add_parser("clef-serve", help="load Clef once and keep it ready for decide")
    cs.add_argument("--stop-llm", action="store_true", help="free GPU memory first")
    cs.set_defaults(fn=cmd_clef_serve)
    sp.add_parser("clef-stop", help="stop the Clef server, free GPU memory").set_defaults(fn=cmd_clef_stop)
    k = sp.add_parser("kernel", help="register envs/ml as an offline Jupyter kernel")
    k.add_argument("--upstream", action="store_true", help="register envs/ml-upstream instead")
    k.set_defaults(fn=cmd_kernel)
    v = sp.add_parser("convert", help="convert a fork pydra-ml spec to upstream (optionally run it)")
    v.add_argument("spec", help="spec JSON written for the maedbhk fork")
    v.add_argument("-o", "--output", help="default: <spec>_upstream.json next to the spec")
    v.add_argument("--data", help="CSV to inspect, if not the spec's filename")
    v.add_argument("--run", action="store_true", help="then run it with upstream pydraml")
    v.add_argument("--stop-llm", action="store_true", help="free GPU memory before running")
    v.add_argument("--restore", action="store_true", help="restart the coder LLM afterwards")
    v.set_defaults(fn=cmd_convert)
    b = sp.add_parser("bundle", help="pack everything into one .tar for an offline machine")
    b.add_argument("output", help="e.g. /data/agentic-offline.tar")
    b.set_defaults(fn=cmd_bundle)
    c = sp.add_parser("doctor", help="verify install and isolation")
    c.add_argument("--smoke", action="store_true", help="also run model smoke tests")
    c.add_argument("--require-offline", action="store_true")
    c.set_defaults(fn=cmd_doctor)
    a = p.parse_args()
    if a.sub == "run":
        a.cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
        if not a.cmd:
            sys.exit("usage: run [--stop-llm] -- COMMAND ...")
    if a.sub == "agent":
        a.extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    a.fn(a)


if __name__ == "__main__":
    main()
