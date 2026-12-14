"""The two-player (North-South) bidding game: calls, auction state, contract scoring and IMPs.

Calls are numbered 0..35: 0 is Pass, ``1 + 5 * (level - 1) + strain`` is a bid, strains C, D, H, S, NT.
An auction is a 36-bit vector: bit 0 is North's opening pass, bit ``a`` is set once bid ``a`` was made.
Bids only go up, so the bits give the whole sequence. North calls first and the players alternate.
The auction ends on the first pass after a bid, or on two opening passes (the final pass is not stored).

Scoring is non-vulnerable and undoubled. A trick distribution ``probs`` has shape ``(B, 10, 14)``:
column ``declarer * 5 + strain`` (declarer 0 = North, 1 = South) holds P(declarer takes k tricks).
"""

import numpy as np
import torch

STRAINS = ("C", "D", "H", "S", "NT")
N_CALLS = 36
PASS = 0
NT = 4
MAX_CALLS = 37  # opening pass + 35 bids + final pass


def call_name(call: int) -> str:
    if call == PASS:
        return "P"
    return f"{(call - 1) // 5 + 1}{STRAINS[(call - 1) % 5]}"


def parse_call(name: str) -> int:
    name = name.strip().upper()
    if name in ("P", "PASS"):
        return PASS
    return 1 + 5 * (int(name[0]) - 1) + STRAINS.index(name[1:])


def auction_to_bits(calls: list[int]) -> np.ndarray:
    """A full auction (final pass included) -> 36 bits."""
    bits = np.zeros(N_CALLS, dtype=bool)
    for i, call in enumerate(calls):
        if call != PASS or i == 0:
            bits[call] = True
    return bits


def bits_to_calls(bits) -> list[int]:
    """36 bits -> the full auction, final pass included."""
    bits = np.asarray(bits, dtype=bool)
    calls = [int(a) for a in np.flatnonzero(bits)]  # bit 0 (opening pass) comes first, as it should
    return calls + [PASS]


def highest_bid(bits: torch.Tensor) -> torch.Tensor:
    """Highest bid so far (0 if none), ``(B, 36) -> (B,)``."""
    return ((bits > 0).long() * torch.arange(N_CALLS, device=bits.device)).amax(dim=1)


def legal_calls(bits: torch.Tensor) -> torch.Tensor:
    """``(B, 36)`` bool: Pass and every bid above the highest bid."""
    ids = torch.arange(N_CALLS, device=bits.device)
    return (ids[None, :] > highest_bid(bits)[:, None]) | (ids[None, :] == PASS)


def bidder(bits: torch.Tensor) -> torch.Tensor:
    """Player to call next: 0 = North, 1 = South."""
    return (bits > 0).long().sum(dim=1) % 2


def bid_owners(bits: torch.Tensor) -> torch.Tensor:
    """``(B, 35)``: the player (0/1) who made bid ``k + 1``, or -1 if it was not made."""
    made = (bits > 0).long()
    owners = (made[:, :1] + made[:, 1:].cumsum(dim=1) - 1) % 2
    return torch.where(made[:, 1:].bool(), owners, torch.full_like(owners, -1))


def declarer(bits: torch.Tensor) -> torch.Tensor:
    """The player (0 = North, 1 = South) who first bid the strain of the final contract (0 if passed out)."""
    high = highest_bid(bits)
    strain = (high - 1).clamp(min=0) % 5
    same_strain = bid_owners(bits).gather(1, strain[:, None] + 5 * torch.arange(7, device=bits.device)[None, :])
    first = (same_strain >= 0).float().argmax(dim=1)  # lowest level of that strain that was bid
    out = same_strain.gather(1, first[:, None]).squeeze(1)
    return torch.where(high == PASS, torch.zeros_like(out), out)


class Auctions:
    """A batch of auctions: ``bits`` ``(B, 36)`` float, ``done`` ``(B,)`` bool."""

    def __init__(self, batch_size: int, device="cpu"):
        self.bits = torch.zeros(batch_size, N_CALLS, device=device)
        self.done = torch.zeros(batch_size, dtype=torch.bool, device=device)

    @torch.no_grad()
    def step(self, call: torch.Tensor, active: torch.Tensor) -> None:
        """Make ``call`` on the rows where ``active``."""
        high = highest_bid(self.bits)
        is_pass = call == PASS
        self.done = self.done | (active & is_pass & ((high != PASS) | (self.bits[:, PASS] > 0)))
        sets = active & (~is_pass | (high == PASS))  # a bid, or North's opening pass, sets its bit
        hit = torch.nn.functional.one_hot(call, N_CALLS).bool() & sets[:, None]
        self.bits = self.bits.masked_fill(hit, 1.0)


def contract_score(level: int, strain: int, tricks: int) -> int:
    """Declarer's score for a contract of ``level`` in ``strain`` taking ``tricks`` tricks."""
    needed = 6 + level
    if tricks < needed:
        return -50 * (needed - tricks)
    per_trick = 20 if strain in (0, 1) else 30
    trick_points = per_trick * level + (10 if strain == NT else 0)
    bonus = 300 if trick_points >= 100 else 50
    bonus += {6: 500, 7: 1000}.get(level, 0)
    return trick_points + per_trick * (tricks - needed) + bonus


# SCORE_TABLE[level - 1, strain, tricks]
SCORE_TABLE = np.array(
    [[[contract_score(lv, s, k) for k in range(14)] for s in range(5)] for lv in range(1, 8)], dtype=np.float32
)
IMP_THRESHOLDS = (20, 50, 90, 130, 170, 220, 270, 320, 370, 430, 500, 600, 750, 900, 1100, 1300, 1500, 1750, 2000,
                  2250, 2500, 3000, 3500, 4000)  # fmt: skip


def imps(diff: torch.Tensor) -> torch.Tensor:
    """IMPs for a score difference (negative differences give 0)."""
    thresholds = torch.tensor(IMP_THRESHOLDS, dtype=diff.dtype, device=diff.device)
    return (diff.clamp(min=0.0).unsqueeze(-1) >= thresholds).sum(dim=-1)


def expected_score(bits: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Expected score of each finished auction's contract (0 when passed out)."""
    contract = highest_bid(bits)
    level, strain = (contract - 1).clamp(min=0) // 5, (contract - 1).clamp(min=0) % 5
    pmf = probs[torch.arange(len(probs), device=probs.device), declarer(bits) * 5 + strain]
    score = (torch.from_numpy(SCORE_TABLE).to(probs.device)[level, strain] * pmf).sum(dim=-1)
    return torch.where(contract == PASS, torch.zeros_like(score), score)


def best_score(probs: torch.Tensor) -> torch.Tensor:
    """Best expected score over all 70 contracts (either declarer) and passing out (= 0).

    Computed with numpy on the CPU so that rounding at exact IMP thresholds never depends on the device.
    """
    p = probs.detach().cpu().numpy().reshape(len(probs), 2, 5, 14)
    values = np.einsum("bdsk,lsk->bdsl", p, SCORE_TABLE).reshape(len(p), -1)
    return torch.from_numpy(np.maximum(values.max(axis=1), 0.0)).to(probs.device)
