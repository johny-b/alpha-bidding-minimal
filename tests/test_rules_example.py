"""The worked examples in RULES.md are real rows of the shipped held-out file."""
import re
from pathlib import Path

import torch

from alpha_bidding.auction import call_name, declarer, highest_bid
from alpha_bidding.boards import Boards, auction_string
from alpha_bidding.cards import bits_to_pbn

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = re.compile(r"Row (\d+) of `data/boards_test_2k.npz`: North `([^`]+)`, South `([^`]+)`; "
                     r"auction `([^`]+)`; contract (\w+) by ([NS])")


def test_examples_match_the_data():
    examples = EXAMPLE.findall((ROOT / "RULES.md").read_text())
    assert len(examples) == 2
    test = Boards.load(ROOT / "data" / "boards_test_2k.npz")
    for row, north, south, auction, contract, by in examples:
        row = int(row)
        assert (bits_to_pbn(test.north[row]), bits_to_pbn(test.south[row])) == (north, south)
        assert auction_string(test.auctions[row]) == auction
        bits = torch.from_numpy(test.auctions[row : row + 1]).float()
        assert call_name(int(highest_bid(bits)[0])) == contract and "NS"[int(declarer(bits)[0])] == by
