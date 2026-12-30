"""Ask the local Clef decision model typed questions (choice / score / noul).

Clef does not generate text: it returns a probability for every option of every
question in one forward pass. It is loaded in 4-bit NF4 (bitsandbytes) so it fits
the GPU. Run via `./clef.sh decide ...` (uses envs/clef, fully offline).

  request.json = {"state": <str|json>, "questions": {id: {type, instructions, criteria}}}

Loading takes a while; `./clef.sh serve` keeps Clef loaded (see clef_server.py).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from common import check_online  # noqa: E402


def load_clef(model_dir, device="cuda"):
    """Load Clef once (4-bit NF4). Returns (model, processor, systemone)."""
    import torch
    from transformers import BitsAndBytesConfig

    # joint_schema_model.py ships with the checkpoint; its commit is recorded in locks/models.txt
    sys.path.insert(0, str(model_dir))
    from joint_schema_model import load_release_model, systemone

    q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    try:
        import torchvision  # noqa: F401  (Clef's image/video processor needs it)
        model, processor = load_release_model(Path(model_dir), device=device, quantization_config=q4)
    except ImportError:
        # Text-only questions use just the processor's tokenizer; the full processor is only
        # needed for images/videos. Load the tokenizer alone so text questions still work.
        print("[clef] torchvision not installed: text questions only (re-run `./clef.sh install "
              "--only envs` while online to enable images/videos)", file=sys.stderr, flush=True)
        from transformers import AutoProcessor
        original = AutoProcessor.from_pretrained
        AutoProcessor.from_pretrained = classmethod(lambda cls, path, *a, **k: TextOnlyProcessor(path))
        try:
            model, processor = load_release_model(Path(model_dir), device=device, quantization_config=q4)
        finally:
            AutoProcessor.from_pretrained = original
    return model, processor, systemone


class TextOnlyProcessor:
    """Stands in for Clef's processor when torchvision is missing: tokenizer only."""

    def __init__(self, path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path)

    def __call__(self, *args, **kwargs):
        raise ValueError("this request has images or videos, which need torchvision: run "
                         "`./clef.sh install --only envs` while online")


def read_request(path):
    req = json.load(sys.stdin if path == "-" else open(path))
    if not isinstance(req, dict) or "state" not in req or "questions" not in req:
        raise ValueError(f"{path}: a request needs 'state' and 'questions'")
    req.setdefault("model", "clef")
    return req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("requests", nargs="+", help="JSON files (or - for stdin)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    check_online("tools/clef_decide.py")
    reqs = [(p, read_request(p)) for p in a.requests]  # check all files before the slow load
    model, processor, systemone = load_clef(a.model_dir, a.device)
    for path, req in reqs:
        if len(reqs) > 1:
            print(f"== {path}")
        print(json.dumps(systemone(model, processor, req), indent=2))
    import torch
    if torch.cuda.is_available():
        print(f"[clef] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()
