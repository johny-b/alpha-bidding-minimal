"""Expected contract scores from BridgeHand2Vec trick predictions (used by the natural bidder).

The trick head of BridgeHand2Vec gives the expected number of tricks for a (declarer, dummy) pair of hand
embeddings in each strain. A mean is turned into a trick PMF by a mean-preserving discretised split normal
(narrow near 0 and 13 tricks, wider toward the middle, fatter tail toward 6.5) and into an expected score per
contract. The scores are tabulated on a grid of means (step 0.05) and interpolated linearly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from alpha_bidding.auction import PASS, SCORE_TABLE, bid_owners, bidder, declarer, highest_bid
from alpha_bidding.hand_encoder import WEIGHTS, HandEncoder

N_STRAINS, N_LEVELS = 5, 7


class TrickPredictor(nn.Module):
    """BridgeHand2Vec trick head: (declarer, dummy) embeddings -> expected tricks in C, D, H, S, NT."""

    def __init__(self, embedding_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hid1 = nn.Linear(2 * embedding_dim, hidden_dim)
        self.hid2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, N_STRAINS)
        self.act = nn.ELU()

    def forward(self, declarer: torch.Tensor, dummy: torch.Tensor) -> torch.Tensor:
        x = self.act(self.hid1(torch.cat((declarer, dummy), dim=1)))
        return self.out(self.act(self.hid2(x)))


def load_trick_predictor(device: torch.device | str = "cpu", path: Path | str = WEIGHTS) -> TrickPredictor:
    """The frozen trick head of a BridgeHand2Vec weights file, in eval mode."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    module = TrickPredictor(state["emb3.weight"].shape[0], state["hid1.weight"].shape[0])
    module.load_state_dict({k: v for k, v in state.items() if k.startswith(("hid", "out"))})
    return module.requires_grad_(False).to(device).eval()


@torch.no_grad()
def encode_hands(encoder: HandEncoder, hands: np.ndarray, chunk: int = 65_536) -> np.ndarray:
    """``(N, 52)`` bool -> ``(N, E)`` float32 embeddings, in chunks of ``chunk``."""
    device = next(encoder.parameters()).device
    out = np.empty((len(hands), encoder.emb3.out_features), dtype=np.float32)
    for start in range(0, len(hands), chunk):
        out[start : start + chunk] = encoder(torch.from_numpy(hands[start : start + chunk]).to(device)).cpu().numpy()
    return out


TRICKS = np.arange(14, dtype=np.float64)


def _split_normal_pmf(mu: np.ndarray, alpha: float, skew: float, eps: float) -> np.ndarray:
    mu = np.clip(mu, 0.0, 13.0)[..., None]
    sigma = alpha * np.sqrt(mu * (13.0 - mu) + eps)
    rel = (mu - 6.5) / 6.5
    diff = TRICKS - mu
    sigma = np.where(diff < 0, sigma * np.maximum(eps, 1.0 + skew * rel), sigma * np.maximum(eps, 1.0 - skew * rel))
    log_p = -0.5 * (diff / sigma) ** 2
    p = np.exp(log_p - log_p.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def trick_distribution(
    means: np.ndarray, alpha: float = 0.2, skew: float = 0.5, eps: float = 1e-3, n_iter: int = 25
) -> np.ndarray:
    """``(...,)`` mean tricks -> ``(..., 14)`` float32 PMF with that mean (bisection on the centre)."""
    means = np.asarray(means, dtype=np.float64)
    lo, hi = np.zeros_like(means), np.full_like(means, 13.0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        too_low = (_split_normal_pmf(mid, alpha, skew, eps) * TRICKS).sum(axis=-1) < means
        lo, hi = np.where(too_low, mid, lo), np.where(too_low, hi, mid)
    return _split_normal_pmf(0.5 * (lo + hi), alpha, skew, eps).astype(np.float32)


def first_bidders(bits: torch.Tensor) -> torch.Tensor:
    """``(B, 5)``: player who first bid each strain, -1 if nobody has."""
    owners = bid_owners(bits).view(-1, N_LEVELS, N_STRAINS)
    made = owners >= 0
    first = owners.gather(1, made.float().argmax(dim=1, keepdim=True)).squeeze(1)
    return torch.where(made.any(dim=1), first, torch.full_like(first, -1))


def bidder_declares(bits: torch.Tensor) -> torch.Tensor:
    """``(B, 5)`` bool: would the player to act declare a contract in each strain?"""
    first = first_bidders(bits)
    return (first < 0) | (first == bidder(bits)[:, None])


def closest_skipping_candidates(bits: torch.Tensor) -> torch.Tensor:
    """``(B, 5)``: lowest bid in each strain above the highest bid, skipping the next bid up; -1 above 7NT."""
    high = highest_bid(bits)[:, None]
    strains = torch.arange(N_STRAINS, device=bits.device)[None, :]
    cand = 5 * torch.div(high + 4 - strains, 5, rounding_mode="floor") + 1 + strains
    cand = torch.where(cand == high + 1, cand + N_STRAINS, cand)
    return torch.where(cand <= 35, cand, torch.full_like(cand, -1))


class ContractValuer:
    """Expected scores of contracts for pairs of hand embeddings (mean tricks -> assumed PMF -> E[score])."""

    def __init__(self, predictor: TrickPredictor, grid_step: float = 0.05) -> None:
        self.predictor = predictor
        device = next(predictor.parameters()).device
        grid = np.arange(0.0, 13.0 + 1e-9, grid_step, dtype=np.float32)
        if grid[-1] < 13.0:
            grid = np.append(grid, np.float32(13.0))
        pmf = trick_distribution(grid.astype(np.float64))
        lookup = np.einsum("gk,lsk->lsg", pmf, SCORE_TABLE).astype(np.float32)
        self.step = float(grid[1] - grid[0])
        self.grid_size = len(grid)
        self.lookup = torch.from_numpy(lookup).to(device)  # (7, 5, G) E[score | level, strain, mean]
        self.levels = torch.arange(N_LEVELS, device=device)
        self.strains = torch.arange(N_STRAINS, device=device)

    def scores(self, means: torch.Tensor, levels: torch.Tensor, strains: torch.Tensor) -> torch.Tensor:
        """E[score] at mean tricks ``means``; ``levels`` (0-based) and ``strains`` broadcast against it."""
        pos = means.clamp(0.0, 13.0) / self.step
        lo = pos.floor().long().clamp(min=0, max=self.grid_size - 1)
        hi = (lo + 1).clamp(max=self.grid_size - 1)
        w = (pos - lo.float()).clamp(0.0, 1.0)
        s_lo = self.lookup[levels, strains, lo]
        return s_lo + (self.lookup[levels, strains, hi] - s_lo) * w

    @torch.no_grad()
    def strain_tricks(self, own: torch.Tensor, partner: torch.Tensor, own_declares: torch.Tensor) -> torch.Tensor:
        """``(M, 5)`` expected tricks per strain, played by whoever of own/partner declares it (``own_declares``)."""
        return torch.where(own_declares, self.predictor(own, partner), self.predictor(partner, own))

    def all_contracts(self, tricks: torch.Tensor) -> torch.Tensor:
        """``(M, 5)`` strain predictions -> ``(M, 35)`` E[score] of every bid ``1 + 5 * level + strain``."""
        return self.scores(tricks[:, None], self.levels[None, :, None], self.strains[None, None, :]).flatten(1)

    def best_candidate(self, tricks: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """``(M,)`` best E[score] among the candidate bids ``(M, 5)`` (one per strain, -1 = none)."""
        valid = candidates > 0
        levels = (torch.where(valid, candidates, torch.ones_like(candidates)) - 1) // N_STRAINS
        values = self.scores(tricks, levels, self.strains[None, :])
        return torch.where(valid, values, torch.full_like(values, float("-inf"))).max(dim=1).values

    @torch.no_grad()
    def final_scores(self, n_emb: torch.Tensor, s_emb: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        """``(B,)`` E[score] of each finished auction's contract by this valuation (0 when passed out)."""
        high = highest_bid(bits)
        played = high != PASS
        level, strain = ((high - 1).clamp(min=0) // N_STRAINS), (high - 1).clamp(min=0) % N_STRAINS
        tricks = self.strain_tricks(n_emb, s_emb, (declarer(bits) == 0)[:, None].expand(-1, N_STRAINS))
        score = self.scores(tricks[torch.arange(len(strain), device=strain.device), strain], level, strain)
        return torch.where(played, score, torch.zeros_like(score))
