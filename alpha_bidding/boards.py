"""Boards: North and South hands, their double-dummy trick distributions and (optionally) a reference auction.

A board file (``.npz``) holds, for N deals:

* ``north``, ``south``: PBN hands (``S.H.D.C``);
* ``tricks`` (optional): ``(N, 10, 14)`` uint8. East-West's cards were dealt at random 100 times (100 layouts)
  and each layout was solved double dummy. ``tricks[i, declarer * 5 + strain, k]`` = in how many layouts the declarer
  (0 = North, 1 = South) takes ``k`` tricks in ``strain`` (C, D, H, S, NT);
* ``auction`` (optional): the auction of the natural rule-based bidder, e.g. ``"1H 1S 2S P"``.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .auction import auction_to_bits, best_score, bits_to_calls, call_name, parse_call
from .cards import bits_to_pbn, pbn_to_bits, permute_hands, permute_tricks

N_LAYOUTS = 100


@dataclass
class Boards:
    north: np.ndarray  # (N, 52) bool
    south: np.ndarray  # (N, 52) bool
    tricks: np.ndarray | None  # (N, 10, 14) uint8 layout counts
    auctions: np.ndarray | None = None  # (N, 36) bool auction bits

    def __len__(self):
        return len(self.north)

    @property
    def probs(self) -> np.ndarray:
        """``(N, 10, 14)`` float32 trick distributions."""
        p = self.tricks.astype(np.float32)
        p /= p.sum(axis=-1, keepdims=True)
        return p

    @classmethod
    def load(cls, path) -> "Boards":
        d = np.load(path)
        auctions = None
        if "auction" in d:
            auctions = np.stack([auction_to_bits([parse_call(c) for c in a.split()]) for a in d["auction"]])
        return cls(np.stack([pbn_to_bits(h) for h in d["north"]]), np.stack([pbn_to_bits(h) for h in d["south"]]),
                   d["tricks"] if "tricks" in d else None, auctions)

    def save(self, path) -> None:
        data = {"north": [bits_to_pbn(h) for h in self.north], "south": [bits_to_pbn(h) for h in self.south]}
        if self.tricks is not None:
            data["tricks"] = self.tricks
        if self.auctions is not None:
            data["auction"] = [auction_string(a) for a in self.auctions]
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in data.items()})


def auction_string(bits) -> str:
    return " ".join(call_name(c) for c in bits_to_calls(bits))


class BoardTensors:
    """Boards as tensors, with hands already embedded, for training and evaluation."""

    def __init__(self, boards: Boards, encoder, device="cpu"):
        self.encoder = encoder.to(device)
        self.north = torch.from_numpy(boards.north).to(device)
        self.south = torch.from_numpy(boards.south).to(device)
        self.probs = torch.from_numpy(boards.probs).to(device)

    @torch.no_grad()
    def batch(self, rows=None, perms=None):
        """(north embedding, south embedding, probs, best score) of the given rows (default: all),
        each relabelled by suit permutation ``perms[i]`` if given."""
        rows = torch.as_tensor(np.arange(len(self.probs)) if rows is None else rows, device=self.probs.device)
        north, south, probs = self.north[rows], self.south[rows], self.probs[rows]
        if perms is not None:
            perms = torch.as_tensor(perms, device=self.probs.device)
            north, south, probs = permute_hands(north, perms), permute_hands(south, perms), permute_tricks(probs, perms)
        return self.encoder(north), self.encoder(south), probs, best_score(probs)

    def sample(self, batch_size: int, rng: np.random.Generator):
        """Random boards (with replacement), each under a random suit relabelling."""
        return self.batch(rng.integers(len(self.probs), size=batch_size), rng.integers(24, size=batch_size))


def solve_deals(north: np.ndarray, south: np.ndarray, n_layouts: int = N_LAYOUTS, seed: int = 0) -> np.ndarray:
    """Trick counts ``(N, 10, 14)`` for given North and South hands: East-West's 26 cards are dealt at random
    ``n_layouts`` times and every layout is solved double dummy (needs the ``endplay`` package)."""
    from endplay.dds import calc_all_tables
    from endplay.types import Deal, Denom, Player

    strains = (Denom.clubs, Denom.diamonds, Denom.hearts, Denom.spades, Denom.nt)
    rng = np.random.default_rng(seed)
    out = np.zeros((len(north), 10, 14), dtype=np.uint8)
    for i, (n, s) in enumerate(zip(north, south)):
        rest = np.flatnonzero(~(n | s))
        deals = []
        for _ in range(n_layouts):
            east = np.zeros(52, dtype=bool)
            east[rng.choice(rest, 13, replace=False)] = True
            west = ~(n | s | east)
            deals.append(Deal("N:" + " ".join(bits_to_pbn(h) for h in (n, east, s, west))))
        tables = [t for start in range(0, n_layouts, 32) for t in calc_all_tables(deals[start : start + 32])]
        for table in tables:
            for d, player in enumerate((Player.north, Player.south)):
                for j, strain in enumerate(strains):
                    out[i, d * 5 + j, table[strain, player]] += 1
    return out


def random_hands(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``n`` random (North, South) pairs of 13-card hands."""
    rng = np.random.default_rng(seed)
    north, south = np.zeros((n, 52), dtype=bool), np.zeros((n, 52), dtype=bool)
    for i in range(n):
        cards = rng.permutation(52)
        north[i, cards[:13]] = True
        south[i, cards[13:26]] = True
    return north, south
