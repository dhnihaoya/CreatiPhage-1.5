# CreatiPhage-1.5

CreatiPhage-1.5 is a 140.27M-parameter autoregressive DNA language model for bacteriophages. It reads one nucleotide per token, with a context window of up to 131,072 tokens.

[Model weights and card](https://huggingface.co/dinghhhhhhhhhhhhhhh/CreatiPhage-1.5) · [Technical report](paper/CreatiPhage-1.5.pdf) · [Installation](#installation) · [Evaluation](#evaluation)

![An illustrated phage walks through the history of life and science, ending in a computational biology laboratory.](assets/phage-odyssey.gif)

## Model overview

![A phage DNA prefix enters CreatiPhage-1.5, which predicts the next nucleotide.](assets/next-base.png)

*Figure 1a from the technical report. Gray boxes show the observed prefix and blue marks the next base to predict. Layout and phage artwork adapted from CPDD, as credited in the report.*

The model combines local and global causal attention, Engram sequence memory, block attention residuals and SwiGLU feed-forward layers. This repository provides the base-model interface for checkpoint loading, tokenization, generation, likelihood scoring, frozen representations and export.

## Installation

Python 3.12 and PyTorch 2.12.1 were used for the release.

```bash
git clone https://github.com/dhnihaoya/CreatiPhage-1.5.git
cd CreatiPhage-1.5
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the examples from the repository root. `--checkpoint` accepts a Hugging Face model ID, a directory containing `model.safetensors` and `config.json`, a SafeTensors file, or the original PyTorch checkpoint.

## Generate DNA

A short CPU example (`--length` includes BOS and the primer):

```bash
python examples/generate.py \
  --checkpoint dinghhhhhhhhhhhhhhh/CreatiPhage-1.5 \
  --primer ATGCGT --length 32 --device cpu
```

For longer GPU generation, keep the weights in FP32 and use BF16 autocast:

```bash
python examples/generate.py \
  --checkpoint dinghhhhhhhhhhhhhhh/CreatiPhage-1.5 \
  --primer ATGCGT --length 65536 --num-seqs 4 \
  --temperature 0.95 --top-k 4 --seed 42 \
  --device cuda --precision autocast \
  --output generated.fasta
```

Generation stops at the first EOS. BOS, EOS, FRAGMENT, and padding are omitted from FASTA output. Inputs must contain ACGT only.

## Score a sequence

```bash
python examples/perplexity.py \
  --checkpoint dinghhhhhhhhhhhhhhh/CreatiPhage-1.5 \
  --sequence ATGCGTACGTTAGGCTAACCGATCGT \
  --device cuda --precision autocast
```

This computes next-token cross-entropy and perplexity for one sequence, including its EOS target. For the technical report's benchmark numbers, use the frozen evaluation splits and chunking protocol described there.

## Python API

```python
import torch
from creatiphage import CreatiPhage, DNATokenizer

model = CreatiPhage.from_pretrained(
    "dinghhhhhhhhhhhhhhh/CreatiPhage-1.5"
).to("cuda").eval()
tokenizer = DNATokenizer()
ids = tokenizer.encode("ATGCGTACGT", add_eos=True)
tokens = torch.tensor([ids], device="cuda")

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    logits = model(tokens, return_value="logits")
    hidden = model(tokens, return_value="embedding")

# Raw post-block states from layers 3, 7, and 12 (zero-based).
print([tensor.shape for tensor in hidden])
```

The primary language-model head shares the input embedding weights. The separately trained 64-class three-base auxiliary head is included in the weights but is not used for generation or likelihood scoring.

## Evaluation

![Held-out genome perplexity and five bacterial assay correlations for CreatiPhage-1.5, CreatiPhage-1 and megaDNA.](assets/predictive-benchmarks.png)

*Figure 3a–b from the technical report. Lower perplexity is better in panel a. Panel b shows mean Spearman correlation on five bacterial assays, with whiskers spanning one standard deviation across five folds.*

On the shared 7,500-genome test split, perplexity was **2.9753** for CreatiPhage-1.5, **3.3550** for CreatiPhage-1 and **3.5491** for megaDNA. CreatiPhage-1.5 also had the highest mean correlation on all five assays in panel b. On a separate 62-gene phage λ essentiality panel, CreatiPhage-1 had the highest AUROC for all three perturbation scores. [Full results and protocols](paper/CreatiPhage-1.5.pdf)

## Tokenization

| Token | ID |
|---|---:|
| BOS / PAD | 0 |
| A | 1 |
| T | 2 |
| C | 3 |
| G | 4 |
| EOS | 5 |
| FRAGMENT | 6 |

Complete records use `[BOS, bases, EOS]`. Incomplete training fragments use `[FRAGMENT, BOS, bases, EOS]`. Use `DNATokenizer.encode(..., fragment=True)` when scoring an explicitly marked fragment.

## Export the original checkpoint

The release weights contain only FP32 model tensors; optimizer state and local training paths are not exported.

```bash
python scripts/export_checkpoint.py /path/to/ckpt_final.pt /path/to/release-directory
```

The export writes `model.safetensors`, `config.json`, `tokenizer.json`, and `generation_config.json`.

## Repository map

- `creatiphage/`: model configuration, architecture, checkpoint loading, and tokenizer.
- `examples/generate.py`: cached autoregressive generation to FASTA.
- `examples/perplexity.py`: single-sequence likelihood scoring.
- `scripts/export_checkpoint.py`: inference-only SafeTensors export.
- `paper/CreatiPhage-1.5.pdf`: model architecture, training recipe, evaluations, and limitations.

Generated sequences and computational annotations do not establish biological activity. Experimental validation is required before interpreting generated DNA as a functional bacteriophage.

## License

Code: [Apache License 2.0](LICENSE). Model weights: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
