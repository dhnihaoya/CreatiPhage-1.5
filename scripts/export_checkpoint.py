"""Export the original CreatiPhage-1.5 training checkpoint for release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from creatiphage.config import ModelConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original ckpt_final.pt")
    parser.add_argument("output", type=Path, help="Release directory")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    weights_path = args.output / "model.safetensors"
    if weights_path.exists():
        raise FileExistsError(f"Refusing to overwrite {weights_path}")

    state = torch.load(args.source, map_location="cpu", weights_only=True)
    if state["model_config"].get("name") != "phageseek_145m_engram2_swa_fragment":
        raise ValueError("The source is not the CreatiPhage-1.5 base checkpoint")
    weights = {name: tensor.detach().cpu() for name, tensor in state["model_state"].items()}
    if any(tensor.dtype != torch.float32 for tensor in weights.values()):
        raise ValueError("Expected FP32 source weights")
    save_file(weights, str(weights_path), metadata={"format": "pt"})
    weights_path.chmod(0o644)

    config = ModelConfig.from_dict(state["model_config"]).to_dict()
    config["name"] = "creatiphage-1.5"
    config["attnres_impl"] = "loop"
    metadata = {
        "model_name": "CreatiPhage-1.5",
        "step": state["step"],
        "parameter_count": sum(tensor.numel() for tensor in weights.values()),
        "model_config": config,
    }
    (args.output / "config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "tokenizer.json").write_text(json.dumps({
        "bos_id": 0,
        "base_to_id": {"A": 1, "T": 2, "C": 3, "G": 4},
        "eos_id": 5,
        "fragment_id": 6,
    }, indent=2) + "\n", encoding="utf-8")
    (args.output / "generation_config.json").write_text(json.dumps({
        "bos_id": 0,
        "eos_id": 5,
        "max_seq_len": config["max_seq_len"],
        "temperature": 0.95,
        "top_k": 4,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {metadata['parameter_count']:,} parameters at step {state['step']} to {args.output}")


if __name__ == "__main__":
    main()
