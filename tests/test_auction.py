import numpy as np
import torch

from alpha_bidding.auction import (
    Auctions,
    auction_to_bits,
    best_score,
    bits_to_calls,
    contract_score,
    declarer,
    expected_score,
    imps,
    legal_calls,
    parse_call,
)


def bits_of(text):
    return torch.from_numpy(auction_to_bits([parse_call(c) for c in text.split()])).float()[None]


def test_scores():
    assert contract_score(3, 4, 9) == 400  # 3NT making
    assert contract_score(4, 2, 11) == 450  # 4H +1
    assert contract_score(2, 0, 8) == 90  # 2C made exactly
    assert contract_score(5, 1, 11) == 400  # 5D
    assert contract_score(6, 3, 12) == 980  # 6S
    assert contract_score(7, 4, 13) == 1520  # 7NT
    assert contract_score(4, 3, 8) == -100  # two down


def test_imps():
    assert imps(torch.tensor([0.0, 19.0, 20.0, 450.0, 5000.0, -300.0])).tolist() == [0, 0, 1, 10, 24, 0]


def test_declarer_is_first_to_bid_the_strain():
    assert declarer(bits_of("1H 1S 2H 4H P")).item() == 0  # North bid hearts first
    assert declarer(bits_of("P 1H 2NT 3NT P")).item() == 0  # North opened Pass; North bid 2NT first
    assert declarer(bits_of("1C 1S 4S P")).item() == 1


def test_auction_flow_and_legal_calls():
    state = Auctions(1)
    for call, done in (("P", False), ("1H", False), ("2C", False), ("P", True)):
        state.step(torch.tensor([parse_call(call)]), ~state.done)
        assert state.done.item() == done
    assert bits_to_calls(state.bits[0].numpy() > 0) == [parse_call(c) for c in "P 1H 2C P".split()]
    legal = legal_calls(bits_of("1H 2C P"))[0]
    assert legal[0] and not legal[parse_call("2C")] and legal[parse_call("2D")]
    passed_out = Auctions(1)
    for _ in range(2):
        passed_out.step(torch.tensor([0]), ~passed_out.done)
    assert passed_out.done.item() and bits_to_calls(passed_out.bits[0].numpy() > 0) == [0, 0]


def test_expected_and_best_score():
    probs = torch.zeros(1, 10, 14)
    probs[0, :, 7] = 1.0  # everybody takes exactly 7 tricks
    assert expected_score(bits_of("1NT P"), probs).item() == 90
    assert expected_score(bits_of("P P"), probs).item() == 0
    assert best_score(probs).item() == 90  # 1NT is the best contract
    probs[0, 5 + 3] = 0
    probs[0, 5 + 3, 10] = 1.0  # South takes 10 tricks in spades
    assert expected_score(bits_of("1C 1S 4S P"), probs).item() == 420
    assert expected_score(bits_of("1S 4S P"), probs).item() == -150  # North declares: 7 tricks
    assert np.isclose(best_score(probs).item(), 420)
