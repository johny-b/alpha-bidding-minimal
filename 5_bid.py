"""Bid a deal with a trained policy, or evaluate a policy on the held-out boards.

    python 5_bid.py checkpoints/selfplay.pt AKT9.KT87532.Q4. QJ.A9.AKJ32.KQJ8
    python 5_bid.py checkpoints/selfplay.pt --evaluate
"""

import argparse

import torch

from alpha_bidding.auction import PASS, call_name, declarer, highest_bid
from alpha_bidding.boards import Boards, BoardTensors, auction_string
from alpha_bidding.cards import pbn_to_bits
from alpha_bidding.hand_encoder import embed, load_hand_encoder
from alpha_bidding.policy import load_policy
from alpha_bidding.rollout import evaluate, greedy_auctions, imp_loss

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("north", nargs="?", help="PBN hand, suits S.H.D.C")
parser.add_argument("south", nargs="?")
parser.add_argument("--evaluate", action="store_true", help="IMP loss on the held-out boards")
parser.add_argument("--test", default="data/boards_test_2k.npz")
args = parser.parse_args()

encoder, policy = load_hand_encoder(), load_policy(args.checkpoint)
if args.evaluate:
    boards = Boards.load(args.test)
    tensors = BoardTensors(boards, encoder)
    result = evaluate(policy, tensors)
    print(f"{args.checkpoint}: IMP loss {result['imp_loss']:.3f}  expected score {result['score']:+.1f}  "
          f"passed out {result['passed_out']:.3f}  ({len(boards)} boards)")
    if boards.auctions is not None:
        _, _, probs, best = tensors.batch()
        natural = imp_loss(torch.from_numpy(boards.auctions).float(), probs, best).mean()
        print(f"natural rule-based bidder on the same boards: IMP loss {natural:.3f}")
if args.north:
    north, south = pbn_to_bits(args.north), pbn_to_bits(args.south)
    if north.sum() != 13 or south.sum() != 13 or (north & south).any():
        raise SystemExit("need two 13-card hands without common cards")
    bits = greedy_auctions(policy, embed(encoder, north[None]), embed(encoder, south[None]))
    contract = int(highest_bid(bits)[0])
    print(f"North {args.north}   South {args.south}")
    print(f"auction: {auction_string(bits[0].numpy() > 0)}")
    by = "NS"[int(declarer(bits)[0])]
    print("contract: " + ("passed out" if contract == PASS else f"{call_name(contract)} by {by}"))
