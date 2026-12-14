"""Step 2: the natural bidder bids random deals, round after round, learning what its own calls show.

Each round deals new random North-South hands and bids them; the finished auctions join the history from which
the bidder draws "hands partner could hold" in later rounds (RULES.md). The auctions of the rounds after the
first --skip-rounds are saved for imitation (step 3: python 3_imitation.py --auctions data/natural_auctions.npz).

    python 2_natural_bidding.py      # tiny run: 3 rounds x 200 deals -> data/natural_auctions.npz

The shipped data/boards_10k.npz auctions come from the full-size run: 34 rounds x 20,000 deals, a history of
300,000 auctions (--rounds 34 --deals 20000 --history 300000 --skip-rounds 10; days on a CPU, hours on a GPU).
"""

import argparse
import time

import numpy as np
import torch

from alpha_bidding.auction import PASS, highest_bid
from alpha_bidding.boards import Boards, auction_string
from alpha_bidding.hand_encoder import load_hand_encoder
from natural_bidder import TAG_LETTERS, bid_round, build_context, random_deals

parser = argparse.ArgumentParser()
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--deals", type=int, default=200, help="deals per round")
parser.add_argument("--history", type=int, default=300_000, help="auctions kept in the history")
parser.add_argument("--skip-rounds", type=int, default=1, help="rounds not saved (bid against a young history)")
parser.add_argument("--batch-size", type=int, default=64, help="deals bid together (memory grows with it)")
parser.add_argument("--out", default="data/natural_auctions.npz")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--device", default="cpu")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(args.threads)

t0 = time.time()
encoder = load_hand_encoder().to(args.device)
ctx = build_context(encoder, args.history, args.seed, args.device)
print(f"bidder ready ({time.time() - t0:.0f}s)")
rng = np.random.default_rng(args.seed)
saved = []
for r in range(args.rounds):
    t0 = time.time()
    north, south = random_deals(args.deals, rng)
    auctions, tags = bid_round(ctx, encoder, north, south, rng, args.batch_size, args.device)
    if r >= args.skip_rounds:
        saved.append((north, south, auctions))
    shares = np.bincount(tags[tags >= 0], minlength=4) / (tags >= 0).sum()
    passed_out = float((highest_bid(torch.from_numpy(auctions)) == PASS).float().mean())
    print(f"round {r}: {time.time() - t0:.0f}s  calls per auction {(tags >= 0).sum(1).mean():.2f}  "
          f"passed out {passed_out:.3f}  tags " + " ".join(f"{t}={s:.3f}" for t, s in zip(TAG_LETTERS, shares)) +
          f"  e.g. {auction_string(auctions[0])}")

north, south, auctions = (np.concatenate(x) for x in zip(*saved))
Boards(north, south, None, auctions.astype(bool)).save(args.out)
print(f"{len(auctions)} auctions -> {args.out}")
