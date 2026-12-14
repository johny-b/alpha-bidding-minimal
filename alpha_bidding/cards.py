"""Hands as 52-bit vectors, PBN strings and suit relabelling.

Card ``suit * 13 + rank`` with suits C, D, H, S (0..3) and ranks 2..A (0..12).
A PBN hand lists the suits as ``S.H.D.C``, e.g. ``"AKT9.KT87532.Q4."``.
"""

import itertools

import numpy as np
import torch

RANKS = "23456789TJQKA"


def pbn_to_bits(pbn: str) -> np.ndarray:
    bits = np.zeros(52, dtype=bool)
    holdings = pbn.split(".")
    if len(holdings) != 4:
        raise ValueError(f"a PBN hand has 4 suits: {pbn!r}")
    for i, holding in enumerate(holdings):
        for card in holding:
            bits[(3 - i) * 13 + RANKS.index(card)] = True
    return bits


def bits_to_pbn(bits) -> str:
    return ".".join("".join(RANKS[r] for r in range(12, -1, -1) if bits[s * 13 + r]) for s in (3, 2, 1, 0))


# Relabelling the suits of a deal (and the matching trick columns) gives another valid deal with exact tricks.
# For each of the 24 permutations: new_hand[:, c] = old_hand[:, CARD_GATHER[j, c]] and
# new_probs[:, col] = old_probs[:, COLUMN_GATHER[j, col]].
_INVERSES = [np.argsort(sigma) for sigma in itertools.permutations(range(4))]
CARD_GATHER = np.stack([(inv[:, None] * 13 + np.arange(13)).reshape(-1) for inv in _INVERSES])
COLUMN_GATHER = np.stack([[d * 5 + (s if s == 4 else inv[s]) for d in range(2) for s in range(5)] for inv in _INVERSES])


def permute_hands(hands: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Apply suit permutation ``perm[i]`` (0..23) to ``hands[i]`` (``(B, 52)``)."""
    return hands.gather(1, torch.as_tensor(CARD_GATHER, device=hands.device)[perm])


def permute_tricks(probs: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Apply suit permutation ``perm[i]`` to the trick columns of ``probs[i]`` (``(B, 10, 14)``)."""
    return probs.gather(1, torch.as_tensor(COLUMN_GATHER, device=probs.device)[perm][:, :, None].expand(-1, -1, 14))
