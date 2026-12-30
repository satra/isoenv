"""Download helper, run inside envs/hf (which has huggingface_hub). Online phase only.

usage: hf_get.py REPO [--file NAME ...] [--local-dir DIR] [--revision SHA]
Records the exact commit of every download in locks/models.txt.
Without --revision, downloads use the default branch, so offline look-ups by name keep working.
"""
import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from common import LOCKS, check_online  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("--file", action="append", default=[])
ap.add_argument("--local-dir")
ap.add_argument("--revision", help="exact commit to download")
a = ap.parse_args()
check_online(f"download {a.repo} from Hugging Face", needs_internet=True)
from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402

tok = os.environ.get("HF_TOKEN") or None
try:
    paths = ([hf_hub_download(a.repo, f, revision=a.revision, local_dir=a.local_dir, token=tok) for f in a.file]
             if a.file else [snapshot_download(a.repo, revision=a.revision, local_dir=a.local_dir, token=tok)])
    for p in paths:
        print("OK", p)
    m = re.search(r"/snapshots/([0-9a-f]{40})", paths[0])
    sha = a.revision or (m.group(1) if m else HfApi().model_info(a.repo, token=tok).sha)
    LOCKS.mkdir(exist_ok=True)
    with open(LOCKS / "models.txt", "a") as fh:
        fh.write(f"{a.repo} {sha} {' '.join(a.file) or '(whole repo)'}\n")
except Exception as e:  # bad name, no network ...
    print(f"FAILED {a.repo}: {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(2)
