"""Helpers shared by the isoenv parts (standard library only).

Layout (everything lives under $ISOENV_HOME, default = the isoenv folder)
  apps/        programs: llama.cpp (serves the coding model), opencode
  envs/        one Python environment per job (their packages conflict)
  vendor/      git clones installed editable (pydra-ml, MedPFN)
  models/      model files
  cache/       saved downloads, so environments can be rebuilt offline
  locks/       exact versions of everything downloaded
  workspace/   YOUR private code; never committed or bundled
  run/         logs, ports, keys and settings of running servers
"""
from __future__ import annotations

import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("ISOENV_HOME") or os.environ.get("AGENTIC_HOME") or CODE).resolve()
ENVS, MODELS, VENDOR, CACHE = ROOT / "envs", ROOT / "models", ROOT / "vendor", ROOT / "cache"
WORK, RUN, LOCKS, APPS = ROOT / "workspace", ROOT / "run", ROOT / "locks", ROOT / "apps"
TOOLS = CODE / "tools"


def say(msg: str) -> None:
    print(f"[isoenv] {msg}", flush=True)


NETWORK = "not checked"  # "offline" or "online-accepted" once check_online has run


def check_online(what: str, needs_internet: bool = False) -> None:
    """Ask before running while connected (lib/online-check.sh). start.sh has already done this for
    the command it starts; a program started by hand does it here."""
    global NETWORK
    done = os.environ.pop("ISOENV_CHECK_DONE", None)
    if done:
        NETWORK = done
        return
    cmd = ["bash", str(CODE / "lib" / "online-check.sh")] + ["--needs-internet"] * needs_internet + [what]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(r.returncode)
    NETWORK = r.stdout.strip()
    if NETWORK == "online-accepted":
        os.environ["ISOENV_ACCEPT_ONLINE"] = "1"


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
        NO_ET="1",  # pydra's version check, which contacts rig.mit.edu
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_HUB_KERNELS="0",  # transformers would fetch GPU code from Hugging Face when a model loads
        AIDER_ANALYTICS_DISABLE="true",
        AIDER_CHECK_UPDATE="false",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        WANDB_MODE="offline",
        ISOENV_HOME=str(ROOT),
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
    r = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd)
    if check and r.returncode != 0:
        sys.exit(f"[isoenv] stopped: the command above failed (exit code {r.returncode})")
    return r


SERVICES = {  # name: (port env var, usual port)
    "llm": ("LLM_PORT", 8080),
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
    log = open(RUN / f"{name}.log", "ab")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} starting: {' '.join(map(str, cmd))}\n".encode())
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


SERVER_MARKERS = {"llm": ("llama-server", "llama_cpp.server", "vllm"), "clef": ("clef_server.py",)}


def server_running(name: str) -> bool:
    """True if the server this folder last started is still running."""
    f = RUN / f"{name}.pid"
    return f.exists() and _is_our_server(int(f.read_text()), name)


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
    # background servers lead their own process group; one started with --foreground does not
    kill = os.killpg if os.getpgid(pid) == pid else os.kill
    kill(pid, signal.SIGTERM)
    for _ in range(60):
        if not _alive(pid):
            break
        time.sleep(1)
    else:
        say(f"{label} ignored SIGTERM for 60 s; killing it")
        try:
            kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(3)
    pidf.unlink(missing_ok=True)
    say(f"{label} stopped (GPU memory freed)")


def gpu_info() -> tuple[bool, str]:
    """GPU name and memory. Uses nvidia-smi if present; containers often lack it, so fall back
    to asking PyTorch in one of the installed environments."""
    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run([smi, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        if out:
            return True, out
    code = ("import torch\n"
            "if torch.cuda.is_available():\n"
            "    f, t = torch.cuda.mem_get_info()\n"
            "    print(f'{torch.cuda.get_device_name(0)}, {t/2**20:.0f} MiB total, {(t-f)/2**20:.0f} MiB used (via PyTorch)')\n"
            "else:\n"
            "    print('PyTorch sees no CUDA GPU (torch', torch.__version__, ')')")
    for name in ("ml-upstream", "ml", "clef"):
        if Path(py(name)).exists():
            r = subprocess.run([py(name), "-I", "-c", code], env=base_env(True), capture_output=True, text=True)
            out = ((r.stdout.strip() or r.stderr.strip()).splitlines() or [""])[-1]
            return "via PyTorch" in out, out
    return False, "nvidia-smi not found, and no environment with PyTorch to ask instead"


class Report:
    """The [ok] / [!!] lines printed by the doctor commands."""

    def __init__(self):
        self.ok = True

    def row(self, label, good, detail="") -> None:
        self.ok &= bool(good)
        print(f"  [{'ok' if good else '!!'}] {label} {detail}")

    def network(self, require_offline: bool) -> None:
        print(f"  [..] network: {NETWORK}")
        if require_offline:
            self.row("network is off", NETWORK == "offline")

    def python(self, label: str, name: str, code: str, env: dict | None = None) -> None:
        r = subprocess.run([py(name), "-I", "-c", code], env=env or base_env(True), capture_output=True, text=True)
        self.row(label, r.returncode == 0, ((r.stdout + r.stderr).strip().splitlines() or [""])[-1])


# ---- installing (online, or offline from cache/) ------------------------------
def make_env(name: str, python: str, offline: bool = False) -> None:
    # --clear: always start from an empty env, so an interrupted earlier install cannot leave it broken
    cmd = ["uv", "venv", ENVS / name, "--python", python, "--clear"]
    run(cmd, base_env(offline))


def torch_backend(offline: bool) -> str:
    """Which torch build to install: TORCH_BACKEND if set; offline, the one recorded at install
    time (so the cached wheels match); otherwise 'auto' = match this machine's NVIDIA driver."""
    if os.environ.get("TORCH_BACKEND"):
        return os.environ["TORCH_BACKEND"]
    rec = LOCKS / "torch_backend.txt"
    if offline and rec.exists():
        return rec.read_text().strip()
    return "auto"


def record_torch_backend(name: str) -> None:
    for line in (LOCKS / f"{name}.txt").read_text().splitlines():
        if line.startswith("torch=="):
            tag = line.split("+", 1)[1] if "+" in line else "cpu"
            (LOCKS / "torch_backend.txt").write_text(tag + "\n")
            if tag == "cpu":
                say("WARNING: installed CPU-only torch (no NVIDIA GPU/driver found). Run install on the "
                    "GPU machine, or set TORCH_BACKEND (e.g. cu128) to match its driver.")


def lock_constraints(name: str) -> list[str]:
    """Offline rebuilds reuse the exact versions recorded at install time (locks/<env>.txt)."""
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


def clone(url: str, dest: Path, ref: str) -> None:
    if not dest.exists():
        run(["git", "clone", url, dest])
    else:
        g = ["git", "-C", str(dest)]
        if subprocess.run(g + ["status", "--porcelain"], capture_output=True, text=True).stdout.strip():
            sys.exit(f"{dest} has uncommitted edits; commit or stash them before re-running install")
        mine = subprocess.run(g + ["log", "--format=%s", "HEAD", "--not", "--remotes", "--branches"],
                              capture_output=True, text=True).stdout.split("\n")
        mine = [m for m in mine if m and not m.startswith("Local fixes from isoenv")]
        if mine:
            sys.exit(f"{dest} has your own commits not on the remote ({len(mine)}), e.g. "
                     f"'{mine[0]}'. Keep them with `git -C {dest} switch -c my-work` before re-running install.")
        run(g + ["remote", "set-url", "origin", url])  # the repository setting may have changed
        run(g + ["fetch", "--prune", "--tags", "origin"])
    # detached checkout of the remote ref, so re-running install always starts clean
    remote_ref = f"origin/{ref}" if subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "-q", "--verify", f"origin/{ref}"],
        capture_output=True).returncode == 0 else ref
    run(["git", "-C", dest, "checkout", "-q", "--detach", remote_ref])
    sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    LOCKS.mkdir(exist_ok=True)
    (LOCKS / f"{dest.name}.rev").write_text(f"{url} {ref} {sha}\n")


def hf_get(repo: str, files=(), local_dir: Path | None = None, required=True,
           revision: str | None = None) -> None:
    """Download from Hugging Face with a small environment of its own, so every part can use it."""
    if not Path(py("hf")).exists():
        make_env("hf", "3.12")
        pip("hf", "huggingface_hub", offline=False)
    cmd = [py("hf"), str(TOOLS / "hf_get.py"), repo]
    for f in files:
        cmd += ["--file", f]
    if local_dir:
        cmd += ["--local-dir", str(local_dir)]
    if revision:
        cmd += ["--revision", revision]
    r = run(cmd, base_env(False), check=False)
    if r.returncode != 0 and required:
        sys.exit(f"download failed for {repo}")
    if r.returncode != 0:
        say(f"WARNING: {repo} not downloaded (see message above); continuing")
