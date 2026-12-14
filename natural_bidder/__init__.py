"""The natural bidder: a rule-based bidding system whose auctions the policy first learns to imitate.

The rules in plain words: RULES.md. Code: :mod:`.rules` (the decision rules), :mod:`.valuation` (expected scores
from the BridgeHand2Vec trick head), :mod:`.card_repair` (making sampled partner hands card-disjoint).
"""

import numpy as np
import torch

from alpha_bidding.hand_encoder import HandEncoder

from .card_repair import PairRepair
from .rules import TAG_LETTERS, HandHistory, RulesContext, SuitLengthDecoder, SupportRule, bid_boards, random_deals
from .valuation import ContractValuer, encode_hands, load_trick_predictor

# The constants of the system (RULES.md explains each one).
A_OWN_SAMPLES = 128  # own-hand samples for the STRONG threshold
B_PARTNER_SAMPLES = 16  # partner samples per own-hand sample (STRONG threshold)
C_PARTNER_SAMPLES = 256  # partner samples for the hand's own strength
D_PARTNER_SAMPLES = 256  # partner samples for contract values (NATURAL, PASS, slam probability, support)
THRESHOLD_Q = 0.70  # STRONG if the hand beats this quantile of hands consistent with its own bidding
PASS_SLACK = 30.0  # no PASS if a non-STRONG bid's value beats PASS by at least this
HEIGHT_PENALTY = 10.0  # points per bid index, when choosing the NATURAL bid
PD_OWN_SAMPLES = 200  # own-hand samples for the mean hand of the PD rule
PD_K_NEIGHBORS = 10  # corpus hands averaged when decoding the PD deviation
DECODER_CORPUS_SIZE = 5_000_000  # random hands in the PD decoder corpus
DECODER_CORPUS_SEED = 12345
CUE_SLAM_PROB = 0.30  # min share of partner samples whose best contract is a slam, to cue-bid
FALLBACK_POOL_SIZE = 50_000  # random hands used while the history is empty
SUPPORT_STRAIN_SHARE = 0.90
SUPPORT_UP_SHARE = 0.10
SUPPORT_MAX_COST = 40.0


def build_context(encoder: HandEncoder, history_size: int, seed: int, device="cpu") -> RulesContext:
    """The bidder with an empty history."""
    fallback_cards = np.concatenate(random_deals(FALLBACK_POOL_SIZE // 2, np.random.default_rng(seed + 1)))
    return RulesContext(
        history=HandHistory(history_size, encode_hands(encoder, fallback_cards), fallback_cards),
        valuer=ContractValuer(load_trick_predictor(device)),
        decoder=SuitLengthDecoder.build(encoder, DECODER_CORPUS_SIZE, DECODER_CORPUS_SEED),
        a=A_OWN_SAMPLES,
        b=B_PARTNER_SAMPLES,
        c=C_PARTNER_SAMPLES,
        d=D_PARTNER_SAMPLES,
        threshold_q=THRESHOLD_Q,
        pass_slack=PASS_SLACK,
        height_penalty=HEIGHT_PENALTY,
        pd_own_samples=PD_OWN_SAMPLES,
        pd_k_neighbors=PD_K_NEIGHBORS,
        cue_slam_prob_threshold=CUE_SLAM_PROB,
        repair=PairRepair(encoder, device),
        support=SupportRule(SUPPORT_STRAIN_SHARE, SUPPORT_UP_SHARE, SUPPORT_MAX_COST),
    )


def bid_round(ctx: RulesContext, encoder: HandEncoder, n_cards: np.ndarray, s_cards: np.ndarray,
              rng: np.random.Generator, batch_size: int = 512, device="cpu"):
    """Bid the deals (in batches of ``batch_size``), then add them to the history.
    Returns the auctions ``(N, 36)`` uint8 and the tags ``(N, 37)`` (-1 after the end)."""
    n_emb, s_emb = encode_hands(encoder, n_cards), encode_hands(encoder, s_cards)
    bits, tags = [], []
    for start in range(0, len(n_cards), batch_size):
        rows = slice(start, start + batch_size)
        tensors = [torch.from_numpy(x[rows]).to(device) for x in (n_emb, s_emb, n_cards, s_cards)]
        b, _, t = bid_boards(*tensors, ctx, rng)
        bits.append(b.cpu())
        tags.append(torch.nn.functional.pad(t.cpu(), (0, 37 - t.size(1)), value=-1))
    auctions = (torch.cat(bits) > 0).numpy().astype(np.uint8)
    ctx.history.add(n_emb, s_emb, auctions, n_cards, s_cards)
    return auctions, torch.cat(tags).numpy()


__all__ = ["TAG_LETTERS", "bid_round", "build_context", "random_deals"]
