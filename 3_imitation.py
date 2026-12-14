"""Step 3: imitation. Train the policy to reproduce the natural bidder's auctions.

    python 3_imitation.py                                        # the shipped auctions -> checkpoints/imitation.pt
    python 3_imitation.py --auctions data/natural_auctions.npz   # the auctions of your own step 2 run
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from alpha_bidding.auction import N_CALLS, bits_to_calls
from alpha_bidding.boards import Boards, BoardTensors
from alpha_bidding.hand_encoder import embed, load_hand_encoder
from alpha_bidding.policy import BiddingTransformer, PolicyConfig, save_policy
from alpha_bidding.rollout import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("--boards", default="data/boards_10k.npz")
parser.add_argument("--auctions", help="train on the auctions of this file instead (output of step 2)")
parser.add_argument("--test", default="data/boards_test_2k.npz")
parser.add_argument("--out", default="checkpoints/imitation.pt")
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--d-model", type=int, default=128)  # the full-size runs: 256, with 8 heads and 6 layers
parser.add_argument("--layers", type=int, default=5)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--device", default="cpu")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)


def decisions(boards: Boards, encoder):
    """Every call of every auction as (bidder's hand embedding, auction bits before the call, call)."""
    n_emb, s_emb = embed(encoder, boards.north), embed(encoder, boards.south)
    hands, states, calls = [], [], []
    for i, auction in enumerate(boards.auctions):
        bits = np.zeros(N_CALLS, dtype=np.float32)
        for turn, call in enumerate(bits_to_calls(auction)):
            hands.append((n_emb if turn % 2 == 0 else s_emb)[i])
            states.append(bits.copy())
            calls.append(call)
            bits[call] = 1.0  # the final pass sets nothing that is used later
    states = torch.from_numpy(np.stack(states)).to(args.device)
    return torch.stack(hands), states, torch.tensor(calls, device=args.device)


encoder = load_hand_encoder().to(args.device)
train, test = Boards.load(args.auctions or args.boards), Boards.load(args.test)
hands, states, calls = decisions(train, encoder)
test_hands, test_states, test_calls = decisions(test, encoder)
test_boards = BoardTensors(test, encoder, args.device)
print(f"{len(train)} training auctions -> {len(calls)} calls to imitate")

config = PolicyConfig(d_model=args.d_model, nhead=args.d_model // 32, num_layers=args.layers,
                      dim_feedforward=4 * args.d_model)
policy = BiddingTransformer(config, hand_dim=hands.size(1)).to(args.device)
print(f"policy: {sum(p.numel() for p in policy.parameters()):,} parameters")
optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
for epoch in range(1, args.epochs + 1):
    policy.train()
    total = 0.0
    for idx in torch.randperm(len(calls), device=args.device).split(args.batch_size):
        loss = F.cross_entropy(policy(hands[idx], states[idx]), calls[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    policy.eval()
    with torch.no_grad():
        accuracy = float((policy(test_hands, test_states).argmax(-1) == test_calls).float().mean())
    result = evaluate(policy, test_boards)
    print(f"epoch {epoch}: train loss {total / len(calls):.3f}  held-out call accuracy {accuracy:.3f}  "
          f"held-out IMP loss {result['imp_loss']:.3f}")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
save_policy(args.out, policy)
print(f"saved {args.out}")
