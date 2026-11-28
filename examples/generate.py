"""Generate DNA sequences with CreatiPhage-1.5."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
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
    parser.add_argument("--primer", default="ATGCGT", help="ACGT primer; BOS is added automatically")
    parser.add_argument("--length", type=int, default=1024, help="Total tokens, including BOS and primer")
    parser.add_argument("--num-seqs", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=4, help="Use 0 to disable top-k filtering")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "autocast"), default="fp32")
    parser.add_argument("--output", type=Path, help="FASTA output; stdout when omitted")
    args = parser.parse_args()

    if args.num_seqs < 1:
        raise ValueError("--num-seqs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.precision == "autocast" and args.device != "cuda":
        raise ValueError("--precision autocast requires --device cuda")

    tokenizer = DNATokenizer()
    primer = tokenizer.encode(args.primer)
    if args.length <= len(primer):
        raise ValueError("--length must exceed BOS plus the primer length")

    model = CreatiPhage.from_pretrained(args.checkpoint).to(args.device).eval()
    prime = torch.tensor([primer] * args.num_seqs, dtype=torch.long, device=args.device)
    torch.manual_seed(args.seed)
    context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if args.precision == "autocast"
        else nullcontext()
    )
    with context:
        generated = model.generate(
            prime=prime,
            seq_len=args.length,
            temperature=args.temperature,
            top_k=args.top_k,
            use_cache=True,
            eos_id=tokenizer.eos_id,
        )

    records = []
    for index, row in enumerate(generated, start=1):
        sequence = tokenizer.decode(row)
        records.append(f">creatiphage_1.5_{index} length_bp={len(sequence)}\n{sequence}")
    text = "\n".join(records) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.num_seqs} sequence(s) to {args.output}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
