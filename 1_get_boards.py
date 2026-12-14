"""Step 1: the boards. Show what is in a board file, or make new boards with a double-dummy solver.

    python 1_get_boards.py                       # show a few shipped boards
    python 1_get_boards.py --generate 100        # 100 new random boards -> data/new_boards.npz (needs endplay)
    python 1_get_boards.py --check 5             # re-solve 5 shipped boards and compare with the stored tricks
"""

import argparse

import numpy as np
import torch

from alpha_bidding.auction import SCORE_TABLE, STRAINS, expected_score, imps
from alpha_bidding.boards import Boards, auction_string, random_hands, solve_deals
from alpha_bidding.cards import bits_to_pbn

parser = argparse.ArgumentParser()
parser.add_argument("--boards", default="data/boards_10k.npz")
parser.add_argument("--show", type=int, default=3, help="number of boards to print")
parser.add_argument("--generate", type=int, default=0, help="make this many new boards")
parser.add_argument("--out", default="data/new_boards.npz")
parser.add_argument("--check", type=int, default=0, help="re-solve this many shipped boards")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()


def best_contract(probs: np.ndarray) -> tuple[str, float]:
    """Name and expected score of the best contract (or passing out) for one board's ``(10, 14)`` distributions."""
    values = np.einsum("dsk,lsk->dsl", probs.reshape(2, 5, 14), SCORE_TABLE)  # declarer, strain, level
    d, s, level = np.unravel_index(values.argmax(), values.shape)
    if values.max() <= 0:
        return "passed out", 0.0
    return f"{level + 1}{STRAINS[s]} by {'NS'[d]}", float(values.max())


if args.generate:
    north, south = random_hands(args.generate, args.seed)
    boards = Boards(north, south, solve_deals(north, south, seed=args.seed))
    boards.save(args.out)
    print(f"{len(boards)} boards solved -> {args.out}")
    args.boards = args.out

boards = Boards.load(args.boards)
probs = boards.probs
print(f"{args.boards}: {len(boards)} boards, natural auctions: {'yes' if boards.auctions is not None else 'no'}")
for i in range(min(args.show, len(boards))):
    print(f"\nboard {i}   North {bits_to_pbn(boards.north[i])}   South {bits_to_pbn(boards.south[i])}")
    mean = (probs[i] * np.arange(14)).sum(-1).reshape(2, 5)
    for d in range(2):
        print(f"  mean tricks by {'NS'[d]}: " + "  ".join(f"{s} {m:.2f}" for s, m in zip(STRAINS, mean[d])))
    name, value = best_contract(probs[i])
    print(f"  best contract: {name} (expected score {value:+.0f})")
    if boards.auctions is not None:
        bits = torch.from_numpy(boards.auctions[i : i + 1]).float()
        score = float(expected_score(bits, torch.from_numpy(probs[i : i + 1]))[0])
        loss = int(imps(torch.tensor([value - score]))[0])
        print(f"  natural auction: {auction_string(boards.auctions[i])}  "
              f"(expected score {score:+.0f}, {loss} IMPs lost)")

if args.check:
    rows = np.arange(args.check)
    fresh = solve_deals(boards.north[rows], boards.south[rows], seed=args.seed + 1).astype(np.float32) / 100
    print(f"\nre-solving {args.check} boards with new random East-West layouts (mean tricks, stored vs new):")
    k = np.arange(14)
    for i in rows:
        m_old, m_new = (probs[i] * k).sum(-1), (fresh[i] * k).sum(-1)
        sd = np.sqrt(((probs[i] * k**2).sum(-1) - m_old**2 + (fresh[i] * k**2).sum(-1) - m_new**2) / 100)
        z = (m_old - m_new) / np.maximum(sd, 1e-6)
        print(f"  board {i}: largest difference {np.abs(m_old - m_new).max():.2f} tricks, "
              f"largest |z| {np.abs(z).max():.1f}")
    print("(|z| = difference / its standard error; with 10 numbers per board, values up to about 2.5 are normal)")
