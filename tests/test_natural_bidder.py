"""Smoke test of the natural bidder: two small rounds (a small decoder corpus to keep it fast)."""
import numpy as np

import natural_bidder
from alpha_bidding.auction import bits_to_calls
from alpha_bidding.hand_encoder import load_hand_encoder
from natural_bidder.card_repair import CardRepairer


def test_two_rounds(monkeypatch):
    monkeypatch.setattr(natural_bidder, "DECODER_CORPUS_SIZE", 20_000)
    encoder = load_hand_encoder()
    ctx = natural_bidder.build_context(encoder, history_size=1000, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(2):
        north, south = natural_bidder.random_deals(16, rng)
        auctions, tags = natural_bidder.bid_round(ctx, encoder, north, south, rng, batch_size=8)
        for bits, t in zip(auctions, tags):
            calls = bits_to_calls(bits)
            assert calls[-1] == 0 and (t >= 0).sum() == len(calls)
    assert len(ctx.history) == 32


def test_card_repair():
    import torch

    ref = torch.zeros(1, 52, dtype=torch.bool)
    other = torch.zeros(1, 52, dtype=torch.bool)
    ref[0, [12, 11]] = True  # club A K
    other[0, [12, 0]] = True  # club A 2 -> the ace clashes and moves to the nearest free club rank: Q
    cards, ok, n_clash = CardRepairer("cpu").repair(ref, other)
    assert ok.item() and n_clash.item() == 1 and torch.nonzero(cards[0]).flatten().tolist() == [0, 10]
