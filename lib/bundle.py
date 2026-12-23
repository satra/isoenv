"""bundle.sh: pack everything installed here into one .tar for a machine with no internet.

  ./bundle.sh pack /data/isoenv-offline.tar

On the other machine:
  mkdir isoenv && tar -xf isoenv-offline.tar -C isoenv && cd isoenv
  ./assistant.sh install --offline     and the same for ml.sh and clef.sh, for the parts you installed
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import ROOT, check_online, run, say


def cmd_pack(a) -> None:
    out = Path(a.output).resolve()
    uv = shutil.which("uv")
    dest = ROOT / "bin" / "uv"
    if uv and not (dest.exists() and Path(uv).resolve() == dest.resolve()):
        dest.parent.mkdir(exist_ok=True)  # ship the uv program itself: the other machine needs nothing else
        shutil.copy2(uv, dest)
    say(f"writing {out} (models are large; this can take a while)")
    # never ship your code or results: workspace/ and any pydra-ml output folders stay behind.
    # The bundle being written is excluded too, in case it is inside this folder.
    run(["tar", "-cf", out, "--exclude=./envs", "--exclude=./run", "--exclude=./workspace",
         "--exclude=./out-*", "--exclude=./cache-wf", "--exclude=./messages",
         "--exclude=*/__pycache__", "--exclude=./.git", f"--exclude=./{out.name}", "-C", ROOT, "."])
    say("on the other machine: tar -xf <file> -C <folder>, cd <folder>, then ./assistant.sh install --offline "
        "(and ./ml.sh or ./clef.sh, for the parts you use)")


def main() -> None:
    p = argparse.ArgumentParser(prog="./bundle.sh", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="sub", required=True)
    b = sp.add_parser("pack", help="write the bundle")
    b.add_argument("output", help="e.g. /data/isoenv-offline.tar")
    b.set_defaults(fn=cmd_pack)
    a = p.parse_args()
    check_online(f"./bundle.sh {a.sub}")
    a.fn(a)


if __name__ == "__main__":
    main()
