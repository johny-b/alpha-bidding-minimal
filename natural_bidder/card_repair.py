"""Card repair: make a sampled hand card-disjoint from a reference hand without changing its shape.

The rules bidder pairs a hand with "hands the other player could have" drawn from
its history of independent deals, so the two hands usually share cards (a pair
that cannot exist, on which the trick predictor was never trained). The repair
moves every card of the sampled hand that the reference hand also holds to the
nearest *free* rank of the same suit (held by neither hand, earlier moves taken
into account):

* clashes of a suit are processed from the highest rank down;
* if two free ranks are equally near, the LOWER one is taken;
* if a suit has fewer free ranks than clashes (the two hands would hold more
  than 13 cards of it) the hand cannot be repaired without changing its shape:
  it is returned unchanged and flagged, and callers leave it out of their
  averages (:func:`masked_mean`).

No random numbers are used. Hands without a clash are returned unchanged.

The batched version looks every suit up in a table over the 3^13 patterns of a
suit (per rank: held by one hand only / clash / free), built once by the same
greedy rule.
"""

from __future__ import annotations

import numpy as np
import torch

from alpha_bidding.hand_encoder import HandEncoder

N_RANKS = 13
PACKED_BYTES = 7  # 52 bits per hand, np.packbits order


def nearest_free(free: np.ndarray, rank: int) -> int:
    """Index of the free rank nearest ``rank`` (lower one on ties); -1 if none is free."""
    ranks = np.flatnonzero(free)
    if len(ranks) == 0:
        return -1
    return int(ranks[np.lexsort((ranks, np.abs(ranks - rank)))[0]])


def _build_table() -> np.ndarray:
    """``(3**13,)`` int32: bitmask (bit r = rank r) of the ranks the clashes move to; -1 if the suit overflows.

    Pattern index ``sum_r state_r * 3**r`` with state 0 = held by exactly one hand, 1 = held by both (clash),
    2 = held by neither (free).
    """
    n = 3**N_RANKS
    states = (np.arange(n, dtype=np.int64)[:, None] // 3 ** np.arange(N_RANKS)) % 3
    clash, free = states == 1, states == 2
    out = np.zeros(n, dtype=np.int32)
    overflow = clash.sum(1) > free.sum(1)
    ranks = np.arange(N_RANKS)
    for r in range(N_RANKS - 1, -1, -1):  # clashes from the highest rank down
        rows = np.flatnonzero(clash[:, r] & ~overflow)
        if len(rows) == 0:
            continue
        # distance key: 2 * |f - r| (+1 if f is above r, so the lower rank wins ties); 99 = not free
        key = np.where(free[rows], 2 * np.abs(ranks - r) + (ranks > r), 99)
        target = key.argmin(axis=1)
        free[rows, target] = False
        out[rows] |= (1 << target).astype(np.int32)
    out[overflow] = -1
    return out


_TABLE: np.ndarray | None = None


def repair_table() -> np.ndarray:
    global _TABLE
    if _TABLE is None:
        _TABLE = _build_table()
    return _TABLE


def pack_cards(cards: np.ndarray) -> np.ndarray:
    """``(..., 52)`` bool -> ``(..., 7)`` uint8."""
    return np.packbits(np.asarray(cards, dtype=bool), axis=-1)


def unpack_cards(packed: torch.Tensor) -> torch.Tensor:
    """``(..., 7)`` uint8 (np.packbits order) -> ``(..., 52)`` bool, on ``packed``'s device."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = (packed[..., None] >> shifts) & 1
    return bits.flatten(-2)[..., :52].bool()


class CardRepairer:
    """Batched repair on a device (table lookup per suit)."""

    def __init__(self, device: torch.device | str) -> None:
        self.table = torch.from_numpy(repair_table()).to(device)
        self.pow3 = torch.from_numpy(3 ** np.arange(N_RANKS)).to(device)
        self.bit_of_rank = torch.from_numpy(1 << np.arange(N_RANKS)).to(device)

    @torch.no_grad()
    def repair(self, ref: torch.Tensor, other: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Repair ``other`` ``(M, 52)`` against ``ref`` ``(M, 52)`` (bool or 0/1). Returns the repaired hands
        ``(M, 52)`` (unchanged where not ok), ``ok`` ``(M,)`` (False = some suit overflows) and the number of
        clashing cards ``(M,)``."""
        ref4, oth4 = ref.bool().view(-1, 4, N_RANKS), other.bool().view(-1, 4, N_RANKS)
        clash = ref4 & oth4
        free = ~(ref4 | oth4)
        # sum, not ``@``: integer matmul is not implemented on CUDA
        idx = ((clash.long() + 2 * free.long()) * self.pow3).sum(dim=-1)  # (M, 4)
        moved = self.table[idx]  # (M, 4)
        ok = (moved >= 0).all(dim=1)
        moved_bits = (moved.clamp(min=0).long()[..., None] & self.bit_of_rank) != 0  # (M, 4, 13)
        repaired = (oth4 & ~clash) | moved_bits
        repaired = torch.where(ok[:, None, None], repaired, oth4).view(-1, 52)
        return repaired, ok, clash.sum(dim=(1, 2))


class PairRepair:
    """Card repair of sampled hands + re-encoding with the bidder's encoder."""

    def __init__(self, encoder: HandEncoder, device: torch.device | str) -> None:
        self.encoder = encoder
        self.repairer = CardRepairer(device)

    @torch.no_grad()
    def apply(self, ref: torch.Tensor, other: torch.Tensor, other_emb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``(M, 52)`` reference hands, ``(M, 52)`` sampled hands and their ``(M, E)`` embeddings ->
        (embeddings of the repaired hands, ``(M,)`` bool: usable). Samples without a clash keep their stored
        embedding; samples that cannot be repaired keep theirs too and are flagged unusable."""
        cards, ok, n_clash = self.repairer.repair(ref, other)
        changed = ok & (n_clash > 0)
        emb = other_emb.clone()
        rows = changed.nonzero(as_tuple=True)[0]
        if len(rows):
            emb[rows] = self.encoder(cards[rows].float()).to(emb.dtype)
        return emb, ok


def masked_mean(x: torch.Tensor, mask: torch.Tensor | None, dim: int) -> torch.Tensor:
    """Mean of ``x`` over ``dim`` counting only ``mask`` entries (``mask`` broadcasts against ``x``).

    A group whose mask is all False is averaged over all its entries. ``mask=None``: plain ``x.mean(dim)``.
    """
    if mask is None:
        return x.mean(dim=dim)
    mask = mask | ~mask.any(dim=dim, keepdim=True)
    mask = mask.expand_as(x)
    return torch.where(mask, x, torch.zeros_like(x)).sum(dim=dim) / mask.sum(dim=dim)
