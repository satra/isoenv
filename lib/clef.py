"""clef.sh: the Clef decision model, which answers multiple-choice questions with probabilities.

  ./clef.sh install                  online, once
  ./clef.sh serve | stop             keep it loaded between questions, or free the GPU
  ./clef.sh decide <request.json>    ask (see tools/example_decision.json)

It needs nothing from assistant.sh or ml.sh. (Standard library only.)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from common import (MODELS, RUN, TOOLS, Report, api_key, base_env, check_online, choose_port, freeze, gpu_info,
                    hf_get, make_env, pip, port, py, record_torch_backend, say, start_background, stop_server)

# Quantized to 4-bit NF4 at load time (CUDA; the mlx-community "clef-4bit" repos are Apple-MLX
# only and will not run here).
VARIANTS = {"flash": "Cloudflare/clef-flash", "full": "Cloudflare/clef"}  # ~9B / ~27B
VARIANT = os.environ.get("CLEF_VARIANT", "flash")
PACKAGES = ["torch", "torchvision", "transformers>=5.10", "bitsandbytes", "accelerate",
            "safetensors", "huggingface_hub", "pillow"]  # torchvision: Clef's image/video processor

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local server: never via a proxy


def cmd_install(a) -> None:
    only = {"envs"} if a.offline else set(a.only or ["envs", "models"])
    if "envs" in only:
        make_env("clef", "3.12", a.offline)
        pip("clef", *PACKAGES, offline=a.offline, torch=True)
        freeze("clef")
        if not a.offline:
            record_torch_backend("clef")
    if "models" in only:
        hf_get(VARIANTS[VARIANT], local_dir=MODELS / f"clef-{VARIANT}")
    say("done. Disconnect the network, then run: ./clef.sh doctor")


def tool_env() -> dict:
    """The scripts in tools/ check the connection too when started by hand; here it is already done."""
    return dict(base_env(True), ISOENV_CHECK_DONE="checked by clef.sh")


def with_gpu(a, job) -> int:
    import ml
    return ml.with_gpu(a, job)


def clef_dir() -> Path:
    d = MODELS / f"clef-{VARIANT}"
    if not d.exists():
        sys.exit(f"{d} missing; run CLEF_VARIANT={VARIANT} ./clef.sh install")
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


def cmd_serve(a) -> None:
    """Load Clef once and keep it answering on 127.0.0.1 (decide then skips the slow load)."""
    if clef_healthy():
        say(f"Clef already running on port {port('clef')}")
        return
    if a.stop_llm:
        import assistant
        assistant.stop()
    d = clef_dir()
    p = choose_port("clef")
    RUN.mkdir(exist_ok=True)
    (RUN / "clef.port").write_text(f"{p}\n")
    api_key()  # make sure the key file exists; the server reads it from the file
    cmd = [py("clef"), TOOLS / "clef_server.py", "--model-dir", d, "--port", p,
           "--api-key-file", RUN / "api_key"]
    start_background("clef", cmd, tool_env(), clef_healthy, 3600, f"Clef-{VARIANT} server",
                     "If it mentions memory, stop the coding model first (--stop-llm).")
    say("Clef is loaded; ./clef.sh decide <request.json> now answers without loading. "
        "Stop it with ./clef.sh stop.")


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
    say("loading Clef for this command (tip: ./clef.sh serve keeps it loaded between questions)")
    cmd = [py("clef"), str(TOOLS / "clef_decide.py"), *a.requests, "--model-dir", str(clef_dir())]
    sys.exit(with_gpu(a, lambda: subprocess.run(cmd, env=tool_env()).returncode))


def cmd_doctor(a) -> None:
    rep = Report()
    rep.row("GPU", *gpu_info())
    rep.network(a.require_offline)
    rep.row(f"Clef-{VARIANT} weights", (MODELS / f"clef-{VARIANT}" / "joint_head.safetensors").exists())
    if Path(py("clef")).exists():
        rep.python("environment clef", "clef", "import torch, transformers, bitsandbytes; print('imports ok')")
    else:
        rep.row("environment clef", False)
    sys.exit(0 if rep.ok else 1)


def main() -> None:
    p = argparse.ArgumentParser(prog="./clef.sh", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="sub", required=True)
    i = sp.add_parser("install", help="ONLINE: Clef's environment and weights")
    i.add_argument("--only", nargs="+", choices=["envs", "models"])
    i.add_argument("--offline", action="store_true", help="rebuild the environment from cache/ only")
    i.set_defaults(fn=cmd_install)
    s = sp.add_parser("serve", help="load Clef once and keep it ready for decide")
    s.add_argument("--stop-llm", action="store_true", help="stop the coding model first, to free the GPU")
    s.set_defaults(fn=cmd_serve)
    sp.add_parser("stop", help="stop Clef, free GPU memory").set_defaults(
        fn=lambda a: stop_server("clef", "Clef server"))
    d = sp.add_parser("decide", help="ask typed decision questions")
    d.add_argument("requests", nargs="+", help="JSON file(s), or - for standard input")
    d.add_argument("--stop-llm", action="store_true", help="stop the coding model first, to free the GPU")
    d.add_argument("--restore", action="store_true", help="start the coding model again afterwards")
    d.set_defaults(fn=cmd_decide)
    c = sp.add_parser("doctor", help="check the setup")
    c.add_argument("--require-offline", action="store_true")
    c.set_defaults(fn=cmd_doctor)
    a = p.parse_args()
    check_online(f"./clef.sh {a.sub}", a.sub == "install" and not a.offline)
    a.fn(a)


if __name__ == "__main__":
    main()
