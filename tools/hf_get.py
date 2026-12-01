"""Download helper run inside the llm/vllm env (has huggingface_hub). Online phase only.

usage: hf_get.py REPO [--file NAME ...] [--local-dir DIR]
Records the exact commit of every download in $AGENTIC_HOME/locks/models.txt.
(Downloads use the default branch so offline look-ups by name keep working.)
"""
import argparse, os, re, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("--file", action="append", default=[])
ap.add_argument("--local-dir")
a = ap.parse_args()
tok = os.environ.get("HF_TOKEN") or None
try:
    paths = ([hf_hub_download(a.repo, f, local_dir=a.local_dir, token=tok) for f in a.file]
             if a.file else [snapshot_download(a.repo, local_dir=a.local_dir, token=tok)])
    for p in paths:
        print("OK", p)
    m = re.search(r"/snapshots/([0-9a-f]{40})", paths[0])
    sha = m.group(1) if m else HfApi().model_info(a.repo, token=tok).sha
    locks = Path(os.environ.get("AGENTIC_HOME", ".")) / "locks"
    locks.mkdir(exist_ok=True)
    with open(locks / "models.txt", "a") as fh:
        fh.write(f"{a.repo} {sha} {' '.join(a.file) or '(whole repo)'}\n")
except Exception as e:  # bad name, no network ...
    print(f"FAILED {a.repo}: {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(2)
