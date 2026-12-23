"""ml.sh: environments for tabular machine learning (standard library only).

  ./ml.sh install                    online, once: pydra-ml, scikit-learn, skrub, tabular models
  ./ml.sh run -- <command>           run anything in that environment (./run-upstream is the short form)
  ./ml.sh kernel                     offer the environment in Jupyter
  ./ml.sh doctor [--smoke]           check the setup

  ./ml.sh install --with-tabpfn      also TabPFN 2.5 and MedPFN (these need older scikit-learn and skrub)
  ./ml.sh install --with-fork        also the older maedbhk fork of pydra-ml, in its own environment
  ./ml.sh run --fork -- <command>    run in the fork's environment (./run-ml is the short form)
  ./ml.sh convert <spec.json>        turn a fork spec into one for current pydra-ml

It needs nothing from assistant.sh or clef.sh.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from common import (CODE, ENVS, LOCKS, MODELS, VENDOR, WORK, Report, base_env, check_online, clone, freeze,
                    gpu_info, hf_get, make_env, pip, py, record_torch_backend, run, say)

# Current pydra-ml. Its own pyproject.toml may point uv at commits of other repositories
# ([tool.uv.sources]); the install follows that. This branch adds current scikit-learn, categorical columns and
# the pydra version senselab uses; change the name here once it is merged.
UPSTREAM_REPO = os.environ.get("PYDRA_ML_UPSTREAM_REPO", "https://github.com/nipype/pydra-ml")
UPSTREAM_REF = os.environ.get("PYDRA_ML_UPSTREAM_REF", "claude/pydra-r31-skrub-categorical")
# The maedbhk fork (pydra before 1.0), with the fixes in patches/. Installed only with --with-fork.
FORK_REPO = os.environ.get("PYDRA_ML_REPO", "https://github.com/maedbhk/pydra-ml")
FORK_REF = os.environ.get("PYDRA_ML_REF", "master")
MEDPFN_REPO = os.environ.get("MEDPFN_REPO", "https://github.com/huthvincent/MedPFN")
MEDPFN_REF = os.environ.get("MEDPFN_REF", "v0.1.0")

TABICL_REPO = "jingang/TabICL"
TABICL_FILES = ["tabicl-classifier-v2-20260212.ckpt", "tabicl-regressor-v2-20260212.ckpt"]
TABPFN_REPO = "Prior-Labs/tabpfn_2_5"  # downloads anonymously; we load by explicit file path
TABPFN_FILES = ["tabpfn-v2.5-classifier-v2.5_default.ckpt", "tabpfn-v2.5-regressor-v2.5_default.ckpt"]

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "imbalanced-learn", "skrub", "shap", "seaborn",
    "pytest", "ipykernel", "jupytext", "torch", "tabicl>=2.0",
]
# TabPFN and MedPFN (which needs exactly this TabPFN) hold other packages back: this TabPFN does not
# load with scikit-learn 1.10, and accepts skrub only up to 0.10. So they are an extra, not a default.
TABPFN_PACKAGES = ["tabpfn==9.2.0", "scikit-learn<1.10"]
# environment: (Python version, pydra-ml checkout, extra packages, what doctor imports)
NEW, FORK = "ml-upstream", "ml"
ENVIRONMENTS = {
    NEW: ("3.12", "pydra-ml-upstream", [], "import pydra.compose.python, pydra_ml.classifier"),
    FORK: ("3.11", "pydra-ml", ["pydra>=0.23,<1"], "import pydra_ml"),
}


# ---- install ------------------------------------------------------------------
def apply_patch(repo: Path, patch: Path) -> None:
    """Apply our bug fixes as ONE separate local commit, so they are easy to review or drop."""
    g = ["git", "-C", str(repo)]
    if subprocess.run(g + ["apply", "--reverse", "--check", str(patch)], capture_output=True).returncode == 0:
        say(f"{patch.name} already applied")
        return
    if subprocess.run(g + ["apply", "--check", str(patch)], capture_output=True).returncode != 0:
        say(f"WARNING: {patch.name} does not apply to {repo.name}@{FORK_REF} (code changed); "
            "skipping it. Ask the coding agent to port the fixes listed in the patch.")
        return
    run(g + ["apply", str(patch)])
    run(g + ["-c", "user.name=agentic-setup", "-c", "user.email=agentic-setup@localhost",
             "commit", "-qam", "Local fixes from isoenv (patches/pydra-ml-fixes.patch)"])


def stage_repos(names: list[str], tabpfn: bool) -> None:
    VENDOR.mkdir(exist_ok=True)
    if tabpfn:
        clone(MEDPFN_REPO, VENDOR / "MedPFN", MEDPFN_REF)
    if NEW in names:
        clone(UPSTREAM_REPO, VENDOR / "pydra-ml-upstream", UPSTREAM_REF)  # used unmodified
    if FORK in names:
        clone(FORK_REPO, VENDOR / "pydra-ml", FORK_REF)  # full clone: versioneer needs tags
        if os.environ.get("PYDRA_ML_PATCH", "1") == "1":
            apply_patch(VENDOR / "pydra-ml", CODE / "patches" / "pydra-ml-fixes.patch")


def has_tabpfn(name: str) -> bool:
    lock = LOCKS / f"{name}.txt"
    return lock.exists() and "\ntabpfn==" in lock.read_text()


def stage_env(name: str, offline: bool, tabpfn: bool) -> None:
    python, checkout, extra, _ = ENVIRONMENTS[name]
    repos = [checkout] + ["MedPFN"] * tabpfn
    for repo in repos:
        if not (VENDOR / repo).exists():
            sys.exit(f"vendor/{repo} is missing; run ./ml.sh install --only repos first")
    make_env(name, python, offline)
    # one resolution for everything, so no package is swapped for another version halfway
    editable = [x for d in (*(VENDOR / r for r in repos), CODE / "extensions") for x in ("-e", d)]
    pip(name, *PACKAGES, *extra, *(TABPFN_PACKAGES if tabpfn else []), *editable, offline=offline, torch=True)
    freeze(name)
    if not offline:
        record_torch_backend(name)


def cmd_install(a) -> None:
    only = set(a.only or ["repos", "envs", "models"])
    if a.offline:
        only = {"envs"}  # repositories and models are plain files; only environments are rebuilt
    names = [NEW] + ([FORK] if a.with_fork else [])
    if a.offline:
        names = [n for n in ENVIRONMENTS if (LOCKS / f"{n}.txt").exists()]  # whatever was installed online
        if not names:
            sys.exit("locks/ lists no machine learning environment; run ./ml.sh install while online first")
    # the fork's environment always has TabPFN and MedPFN; an offline rebuild repeats what was installed
    tabpfn = {n: n == FORK or a.with_tabpfn or (a.offline and has_tabpfn(n)) for n in names}
    if "repos" in only:
        stage_repos(names, any(tabpfn.values()))
    if "envs" in only:
        for n in names:
            stage_env(n, a.offline, tabpfn[n])
    if "models" in only:
        hf_get(TABICL_REPO, TABICL_FILES)  # into the HF cache: tabicl looks there when offline
        if any(tabpfn.values()):
            hf_get(TABPFN_REPO, TABPFN_FILES, MODELS / "tabpfn")
    WORK.mkdir(exist_ok=True)
    say("done. Disconnect the network, then run: ./ml.sh doctor --smoke")


# ---- use -----------------------------------------------------------------------
def env_name(fork: bool) -> str:
    name = FORK if fork else NEW
    if not Path(py(name)).exists():
        sys.exit(f"envs/{name} is not installed; run ./ml.sh install" + (" --with-fork" if fork else ""))
    return name


def run_env(name: str) -> dict:
    env = base_env(True)
    env["PATH"] = f"{ENVS / name / 'bin'}:{env['PATH']}"
    return env


def with_gpu(a, job) -> int:
    """Run job(); --stop-llm frees the GPU from the coding model first, --restore starts it again."""
    import assistant
    if a.stop_llm:
        assistant.stop()
    rc = job()
    if a.restore:
        if assistant.installed():
            try:
                assistant.serve()
            except SystemExit as e:  # the job is done; report its result, not the server's
                say(f"the coding model did not start again: {e}")
        else:
            say("--restore: no coding model is installed here, nothing to start")
    return rc


def cmd_run(a) -> None:
    name = env_name(a.fork)
    sys.exit(with_gpu(a, lambda: subprocess.run(a.cmd, env=run_env(name)).returncode))


def cmd_convert(a) -> None:
    """Convert a fork spec for current pydra-ml (and optionally run it)."""
    name = env_name(fork=False)
    spec = Path(a.spec).resolve()
    out = Path(a.output).resolve() if a.output else spec.with_name(spec.stem + "_upstream.json")
    env = run_env(name)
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
    say(f"running pydra-ml in {cwd}")
    sys.exit(with_gpu(a, lambda: subprocess.run(
        [str(ENVS / name / "bin" / "pydraml"), "--specfile", str(out)], env=env, cwd=cwd).returncode))


def cmd_kernel(a) -> None:
    """Register an environment as a Jupyter kernel with the offline settings."""
    name = env_name(a.fork)
    e = base_env(True)
    keys = ["HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TABPFN_MODEL_CACHE_DIR",
            "TABPFN_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK", "NO_ET", "ISOENV_HOME"]
    label = f"agentic-{name}"
    cmd = [py(name), "-m", "ipykernel", "install", "--user", "--name", label,
           "--display-name", f"Python ({label}, offline)"]
    for k in keys:
        cmd += ["--env", k, e[k]]
    run(cmd, e)
    say("note: Jupyter starts this kernel by itself, without isoenv's internet check")


def cmd_doctor(a) -> None:
    rep = Report()
    rep.row("GPU", *gpu_info())
    rep.network(a.require_offline)
    rep.row("TabICLv2 weights", any((MODELS / "hf").glob("**/tabicl-classifier-v2-*.ckpt")))
    if any(has_tabpfn(n) for n in ENVIRONMENTS):
        rep.row("TabPFN 2.5 weights", (MODELS / "tabpfn" / TABPFN_FILES[0]).exists(), "(needed by MedPFN)")
    else:
        print("  [..] TabPFN and MedPFN: not installed (optional, install --with-tabpfn)")
    for name, (_, checkout, _, imports) in ENVIRONMENTS.items():
        if name == FORK and not Path(py(name)).exists():
            print("  [..] maedbhk fork: not installed (optional, install --with-fork)")
            continue
        rep.row(f"vendor/{checkout}", (VENDOR / checkout / ".git").exists())
        if not Path(py(name)).exists():
            rep.row(f"environment {name}", False)
            continue
        rep.python(f"environment {name}", name, imports + ", tabpfn, medpfn" * has_tabpfn(name) +
                   ", imblearn, skrub, tabicl, pydra_ext, jupytext, sklearn; print('scikit-learn', "
                   "sklearn.__version__, 'skrub', skrub.__version__)")
        if a.smoke:
            rep.python(f"TabICLv2 fit and predict in {name}", name,
                       "import numpy as np;from pydra_ext.models import tabicl_v2 as C;"
                       "r=np.random.RandomState(0);X=r.randn(200,5);y=(X[:,0]>0.8).astype(int);"
                       "m=C().fit(X[:150],y[:150]);print('accuracy',(m.predict(X[150:])==y[150:]).mean())")
    sys.exit(0 if rep.ok else 1)


def main() -> None:
    p = argparse.ArgumentParser(prog="./ml.sh", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="sub", required=True)
    i = sp.add_parser("install", help="ONLINE: pydra-ml, scikit-learn, skrub, tabular foundation models")
    i.add_argument("--only", nargs="+", choices=["repos", "envs", "models"])
    i.add_argument("--with-tabpfn", action="store_true",
                   help="also TabPFN 2.5 and MedPFN; they need scikit-learn 1.9 and skrub 0.10")
    i.add_argument("--with-fork", action="store_true", help="also the maedbhk fork (envs/ml)")
    i.add_argument("--offline", action="store_true", help="rebuild environments from cache/ only")
    i.set_defaults(fn=cmd_install)

    def gpu_flags(sub):
        sub.add_argument("--stop-llm", action="store_true", help="stop the coding model first, to free the GPU")
        sub.add_argument("--restore", action="store_true", help="start the coding model again afterwards")

    r = sp.add_parser("run", help="run a command in the environment")
    r.add_argument("--fork", action="store_true", help="use the maedbhk fork's environment")
    gpu_flags(r)
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_run)
    v = sp.add_parser("convert", help="convert a fork spec for current pydra-ml (optionally run it)")
    v.add_argument("spec", help="spec JSON written for the maedbhk fork")
    v.add_argument("-o", "--output", help="default: <spec>_upstream.json next to the spec")
    v.add_argument("--data", help="CSV to inspect, if not the spec's filename")
    v.add_argument("--run", action="store_true", help="then run it")
    gpu_flags(v)
    v.set_defaults(fn=cmd_convert)
    k = sp.add_parser("kernel", help="register the environment as a Jupyter kernel")
    k.add_argument("--fork", action="store_true", help="register the maedbhk fork's environment instead")
    k.set_defaults(fn=cmd_kernel)
    c = sp.add_parser("doctor", help="check the setup")
    c.add_argument("--smoke", action="store_true", help="also fit a small model")
    c.add_argument("--require-offline", action="store_true")
    c.set_defaults(fn=cmd_doctor)
    a = p.parse_args()
    if a.sub == "run":
        a.cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
        if not a.cmd:
            sys.exit("usage: ./ml.sh run [--fork] [--stop-llm] [--restore] -- COMMAND ...")
    check_online(f"./ml.sh {a.sub}", a.sub == "install" and not a.offline)
    a.fn(a)


if __name__ == "__main__":
    main()
