"""Score one ACGT sequence with CreatiPhage-1.5."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from creatiphage import CreatiPhage, DNATokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="dinghhhhhhhhhhhhhhh/CreatiPhage-1.5")
    parser.add_argument("--sequence", required=True, help="One ACGT sequence")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "autocast"), default="fp32")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.precision == "autocast" and args.device != "cuda":
        raise ValueError("--precision autocast requires --device cuda")

    ids = DNATokenizer().encode(args.sequence, add_eos=True)
    tokens = torch.tensor([ids], dtype=torch.long, device=args.device)
    model = CreatiPhage.from_pretrained(args.checkpoint).to(args.device).eval()
    context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if args.precision == "autocast"
        else nullcontext()
    )
    with torch.no_grad(), context:
        loss = model(tokens).float().item()
    print(json.dumps({
        "sequence_tokens": len(ids),
        "scored_tokens": len(ids) - 1,
        "cross_entropy": loss,
        "perplexity": math.exp(loss),
    }, indent=2))


if __name__ == "__main__":
    main()
