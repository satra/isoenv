"""Ask the local Clef decision model typed questions (choice / score / noul).

Clef does not generate text: it returns a probability for every option of every
question in one forward pass. It is loaded in 4-bit NF4 (bitsandbytes) so it fits
a 24 GB GPU. Run via `./setup.sh decide ...` (uses envs/clef, fully offline).

  request.json = {"state": <str|json>, "questions": {id: {type, instructions, criteria}}}
"""
import argparse, json, sys
from pathlib import Path

import torch
from transformers import BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("request", help="JSON file (or - for stdin)")
ap.add_argument("--model-dir", required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

# joint_schema_model.py ships with the downloaded checkpoint; its commit is recorded in locks/models.txt
sys.path.insert(0, a.model_dir)
from joint_schema_model import load_release_model, systemone  # shipped with the checkpoint

req = json.load(sys.stdin if a.request == "-" else open(a.request))
req.setdefault("model", "clef")
q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model, processor = load_release_model(Path(a.model_dir), device=a.device,
                                      quantization_config=q4)
print(json.dumps(systemone(model, processor, req), indent=2))
print(f"[clef] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", file=sys.stderr)
