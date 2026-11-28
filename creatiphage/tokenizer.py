"""Single-nucleotide tokenizer used by CreatiPhage-1.5."""
from __future__ import annotations

from collections.abc import Iterable


class DNATokenizer:
    bos_id = 0
    eos_id = 5
    fragment_id = 6
    base_to_id = {"A": 1, "T": 2, "C": 3, "G": 4}
    id_to_token = {
        0: "<bos>",
        1: "A",
        2: "T",
        3: "C",
        4: "G",
        5: "<eos>",
        6: "<fragment>",
    }

    def encode(
        self,
        sequence: str,
        *,
        add_bos: bool = True,
        add_eos: bool = False,
        fragment: bool = False,
    ) -> list[int]:
        sequence = "".join(sequence.split()).upper()
        invalid = sorted(set(sequence) - set(self.base_to_id))
        if invalid:
            raise ValueError(f"Only ACGT input is supported; found: {', '.join(invalid)}")
        ids = [self.base_to_id[base] for base in sequence]
        prefix = ([self.fragment_id] if fragment else []) + ([self.bos_id] if add_bos else [])
        return prefix + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "detach"):
            ids = ids.detach().cpu().reshape(-1).tolist()
        tokens = [self.id_to_token.get(int(token), "") for token in ids]
        if skip_special_tokens:
            return "".join(token for token in tokens if len(token) == 1)
        return " ".join(tokens)
